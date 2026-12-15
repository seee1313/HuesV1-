"""Paired CPU experiment: static Top-P, budgeted transfers, random transfers, BaselineGPT.

Run with ``python -m hues_v2.bench_elastic --help``. No checkpoints are downloaded
or written. See the experiment notes for the two pinned source archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from .apollo import ApolloOptimizer, clip_grad_norm_safe
from .baseline import BaselineConfig, BaselineGPT
from .benchmark import (
    RU_GENERATION_PROMPTS,
    RUST_COMPLETION_TASKS,
    evaluate_model_benchmarks,
    get_benchmark_forbidden_texts,
)
from .config import HuesV2Config
from .datasets import BUILTIN_RU_DOCS, BUILTIN_RUST_DOCS
from .model import HuesV2Model
from .sleep import run_elastic_phase
from .tags import TAG_TO_ID
from .tokenizer import ByteBPETokenizer

ARMS = ("static", "elastic", "random", "baseline")
DOMAINS = ("ru", "rust")
CURRICULUM = ("ru", "rust", "ru")


def _documents(directory: Path | None):
    """Split at source boundaries, before tokenizer training or packing."""
    if directory is None:
        for domain, builtin in zip(DOMAINS, (BUILTIN_RU_DOCS, BUILTIN_RUST_DOCS), strict=True):
            for index, doc in enumerate(builtin):
                yield domain, {0: "test", 1: "dev"}.get(index % 7, "train"), doc["text"]
        return
    with ZipFile(directory / "ru.zip") as archive:
        for split in ("train", "dev", "test"):
            (name,) = (n for n in archive.namelist() if n.endswith(f"/ru_gsd-ud-{split}.conllu"))
            for line in archive.read(name).decode().splitlines():
                if line.startswith("# text = "):
                    yield "ru", split, line[9:]
    with ZipFile(directory / "rust.zip") as archive:
        for name in sorted(archive.namelist()):
            path = name.partition("/")[2]
            if path.startswith("tokio/src/") and path.endswith(".rs"):
                bucket = int(hashlib.sha256(path.encode()).hexdigest(), 16) % 10
                yield "rust", {0: "test", 1: "dev"}.get(bucket, "train"), archive.read(name).decode()


def prepare_data(directory: Path | None, vocab_size: int, length: int):
    splits = ("train", "dev", "test")
    docs = {s: {d: [] for d in DOMAINS} for s in splits}
    forbidden = get_benchmark_forbidden_texts()
    prompts = [p["prompt"] for p in RU_GENERATION_PROMPTS] + [p["prefix"] for p in RUST_COMPLETION_TASKS]
    forbidden.update(" ".join(p.split()).lower() for p in prompts)
    seen = set()
    digest = hashlib.sha256()
    for domain, split, text in _documents(directory):
        key = " ".join(text.split()).lower()
        if not key or key in seen or any(f in key for f in forbidden):
            continue
        seen.add(key)
        digest.update(f"{domain}\0{split}\0{text}\0".encode())
        docs[split][domain].append(text)

    tok = ByteBPETokenizer()
    tok.train((text for d in DOMAINS for text in docs["train"][d]), vocab_size=vocab_size)
    rng = random.Random(178)
    # Pack only inside a split/domain. Deduplicate exact windows as a second
    # guard against repeated source templates. Every row scores `length` targets.
    windows = {s: {} for s in splits}
    unique = set()
    for split in splits:
        for domain in DOMAINS:
            texts = docs[split][domain]
            rng.shuffle(texts)
            ids = [idx for text in texts for idx in tok.encode(text, add_bos=True, add_eos=True)]
            rows = []
            for start in range(0, len(ids) - length, length):
                row = tuple(ids[start : start + length + 1])
                if row not in unique:
                    rows.append(row)
                    unique.add(row)
            if not rows:
                raise ValueError(f"No {split}/{domain} windows; reduce --seq-len")
            rng.shuffle(rows)
            windows[split][domain] = torch.tensor(rows, dtype=torch.long)
    for split, limit in (("dev", 16), ("test", 96)):
        for domain in DOMAINS:
            windows[split][domain] = windows[split][domain][:limit].clone()
    metadata = {
        "source": "UD_Russian-GSD + Tokio" if directory else "builtin smoke fixture",
        "sha256": digest.hexdigest(),
        "tokenizer": tok.signature(),
        "vocab_size": tok.vocab_size,
        "documents": {s: {d: len(docs[s][d]) for d in DOMAINS} for s in splits},
        "windows": {s: {d: len(windows[s][d]) for d in DOMAINS} for s in splits},
    }
    return tok, windows, metadata


def make_schedule(train: dict[str, torch.Tensor], steps: int) -> list[torch.Tensor]:
    """Fixed order across all seeds and arms. Replay only previously seen rows."""
    gen = torch.Generator().manual_seed(178)
    schedule = []
    previous = None
    for domain in CURRICULUM:
        pool = train[domain]
        size = 4 if previous is None else 3
        count = steps * size
        order = torch.cat(
            [torch.randperm(len(pool), generator=gen) for _ in range(math.ceil(count / len(pool)))]
        )
        fresh = pool[order[:count]]
        batch = fresh.view(steps, size, -1)
        if previous is not None:
            replay = previous[torch.randint(len(previous), (steps,), generator=gen)]
            batch = torch.cat([batch, replay[:, None]], dim=1)
        schedule.append(batch)
        previous = fresh
    return schedule


@torch.no_grad()
def _evaluate(model, test) -> dict[str, float]:
    """Per-domain token-mean NLL. These results never feed the transfer gate."""
    model.eval()
    scores = {}
    for domain, rows in test.items():
        total = 0.0
        for batch in rows.split(8):
            logits = model(batch[:, :-1])["logits"]
            total += float(
                F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="sum")
            )
        scores[domain] = total / (len(rows) * (rows.size(1) - 1))
    if not all(math.isfinite(v) for v in scores.values()):
        raise FloatingPointError("Non-finite test NLL")
    return scores


@torch.no_grad()
def _generation_speed(model, prompt) -> float:
    """Greedy end-to-end tokens/s including prefill, same fixed length, no MTP."""
    kwargs = {"speculative": False} if isinstance(model, HuesV2Model) else {}
    times = []
    for _ in range(4):
        start = time.perf_counter()
        model.generate(prompt, max_new_tokens=24, eos_id=None, **kwargs)
        times.append(time.perf_counter() - start)
    return 24 / median(times[1:])


def _final_evaluation(model, test):
    # Observe *physical* FFNs (after coalescing), not logical router counts.
    # The probes live only on the final test pass, never in the timed loop.
    counts = []
    with ExitStack() as stack:
        if isinstance(model, HuesV2Model):
            for layer in model.cortex.layers:
                loads = [0] * len(layer.moe.experts)
                counts.append(loads)
                for i, expert in enumerate(layer.moe.experts):

                    def record(_, inputs, counter=loads, index=i):
                        counter[index] += len(inputs[0])

                    stack.callback(expert.register_forward_pre_hook(record).remove)
        return _evaluate(model, test), counts


def run_arm(arm, seed, cfg, schedule, data, tok, lr, suite=True):
    torch.manual_seed(seed)
    random.seed(seed)
    hues = arm != "baseline"
    model = (
        HuesV2Model(cfg) if hues else BaselineGPT(BaselineConfig.from_hues_config(cfg, match="active"))
    )
    optimizer = ApolloOptimizer(model.parameters(), lr=lr)
    params = model.parameter_report()
    initial = _evaluate(model, data["test"])
    steps = len(schedule[0])
    # Two within-domain splits and two new-domain interventions. No search
    # over candidate timings, gates, or checkpoints on the test sets.
    events = {
        (0, steps // 2): "merge_split",
        (1, steps // 4): "prune_spawn",
        (1, 3 * steps // 4): "merge_split",
        (2, steps // 4): "prune_spawn",
    }
    timing = gate_time = ept_sum = 0.0
    transfers, scores = [], []
    tokens = 0
    for phase, batches in enumerate(schedule):
        model.train()
        start = time.perf_counter()
        tags = torch.zeros(4, cfg.num_tags)
        domains = [CURRICULUM[phase]] * 3 + [CURRICULUM[max(0, phase - 1)]]
        for i, domain in enumerate(domains):
            if domain == "ru":
                tags[i, TAG_TO_ID["#russian"]] = 1
            else:
                tags[i, [TAG_TO_ID["#rust"], TAG_TO_ID["#code"]]] = 1
        for index, batch in enumerate(batches, 1):
            step = phase * steps + index
            optimizer.param_groups[0]["lr"] = lr * min(1.0, step / 10)
            optimizer.zero_grad(set_to_none=True)
            x, y = batch[:, :-1], batch[:, 1:]
            tokens += y.numel()
            if hues:
                model.cortex.begin_bias_window()
                out = model(x, targets=y, tag_targets=tags, stem_loops=2, compute_mtp=step % 3 == 0)
            else:
                out = model(x, targets=y)
            if not torch.isfinite(out["loss"]):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            out["loss"].backward()
            clip_grad_norm_safe(model.parameters(), 1.0)
            optimizer.step()
            if hues:
                model.apply_pending_bias_update()
                ept_sum += mean(float(layer.moe.last_experts_per_token) for layer in model.cortex.layers)
            if arm in ("elastic", "random") and (phase, index) in events:
                t0 = time.perf_counter()
                recent = batches[max(0, index - 4) : index].flatten(0, 1)
                gate = data["dev"] if phase else {"ru": data["dev"]["ru"]}
                result = run_elastic_phase(
                    model,
                    optimizer,
                    recent,
                    gate,
                    events[phase, index],
                    random_seed=seed * 10000 + step if arm == "random" else None,
                )
                if model.parameter_report()["total"] != params["total"]:
                    raise RuntimeError("Fixed parameter budget changed")
                transfers.append({"step": step, **result})
                gate_time += time.perf_counter() - t0
        timing += time.perf_counter() - start
        if phase == len(schedule) - 1:
            final, counts = _final_evaluation(model, data["test"])
            scores.append(final)
        else:
            scores.append(_evaluate(model, data["test"]))

    # Look up the original slot only at the end. Later deletions in the same
    # bank can shift both physical indices, but cannot retarget this split.
    for event in transfers:
        if event["accepted"]:
            dst = event["destination"]
            mapping = model.cortex.layers[dst].moe.expert_map
            parent, child = mapping.targets[event["parent_slot"]].tolist()
            event.update(test_parent_hits=counts[dst][parent], test_child_hits=counts[dst][child])

    result = {
        "arm": arm,
        "seed": seed,
        "total": params["total"],
        "nominal_active": int(params["active_stem_plus_cortex"]),
        "tokens": tokens,
        "train_s": timing,
        "elastic_s": gate_time,
        "train_tps": tokens / timing,
        "ept": ept_sum / (steps * len(schedule)) if hues else None,
        "generate_tps": _generation_speed(model, data["test"]["ru"][:1, :24]),
        "initial_nll": initial,
        "phase_nll": scores,
        "macro_nll": mean(scores[-1].values()),
        "ru_forgetting": scores[1]["ru"] - scores[0]["ru"],
        "rust_forgetting": scores[2]["rust"] - scores[1]["rust"],
        "transfers": transfers,
        "test_physical_loads": counts,
        "physical_experts": [len(layer.moe.experts) for layer in model.cortex.layers] if hues else [],
    }
    if suite:
        result["suite"] = evaluate_model_benchmarks(model, tok)
    return result


def summarize(runs: list[dict]) -> dict:
    """Aggregate in NLL space; never average PPLs, batches or ranks."""
    arms = {}
    for arm in dict.fromkeys(r["arm"] for r in runs):
        group = [r for r in runs if r["arm"] == arm]
        final = {d: math.exp(mean(r["phase_nll"][-1][d] for r in group)) for d in DOMAINS}
        arms[arm] = {
            "macro_ppl": math.exp(mean(r["macro_nll"] for r in group)),
            "final_ppl": final,
            "train_tps": sum(r["tokens"] for r in group) / sum(r["train_s"] for r in group),
            "generate_tps": median(r["generate_tps"] for r in group),
            "mean_ept": mean(r["ept"] for r in group) if arm != "baseline" else None,
            "accepted": sum(e["accepted"] for r in group for e in r["transfers"]),
            "forgetting": {d: mean(r[d + "_forgetting"] for r in group) for d in DOMAINS},
        }
    paired = {}
    elastic = {r["seed"]: r for r in runs if r["arm"] == "elastic"}
    for control in arms:
        if control == "elastic" or not elastic:
            continue
        ref = {r["seed"]: r for r in runs if r["arm"] == control}
        if ref.keys() != elastic.keys():
            raise ValueError(f"Unpaired seeds in the {control} and elastic arms")
        delta = [elastic[s]["macro_nll"] - ref[s]["macro_nll"] for s in sorted(ref)]
        paired[control] = {
            "wins": sum(x < 0 for x in delta),
            "seeds": sorted(ref),
            "delta_nll": delta,
            "ppl_change_pct": 100 * math.expm1(mean(delta)),
            "extra_forgetting": {
                d: arms["elastic"]["forgetting"][d] - arms[control]["forgetting"][d] for d in DOMAINS
            },
            "train_time_change_pct": 100
            * (arms[control]["train_tps"] / arms["elastic"]["train_tps"] - 1),
            "ept_change_pct": (
                100 * (arms["elastic"]["mean_ept"] / arms[control]["mean_ept"] - 1)
                if control != "baseline"
                else None
            ),
        }
    return {"arms": arms, "paired": paired}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory with ru.zip and rust.zip (default: tiny builtin fixture)",
    )
    parser.add_argument("--preset", choices=("tiny", "small"), default="tiny")
    parser.add_argument("--seeds", type=int, nargs="+", help="Default: 0–4 on real data; 0 for smoke")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--steps-per-phase", type=int, help="Default: 128 on real data; 8 for smoke")
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--no-suite", action="store_true", help="Skip the additional standard RU and Rust benchmarks"
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = list(range(5)) if args.data_dir else [0]
    if args.steps_per_phase is None:
        args.steps_per_phase = 128 if args.data_dir else 8
    if args.steps_per_phase < 4 or args.seq_len < 2 or args.threads < 1:
        parser.error("Need >=4 steps per phase, >=2 tokens and >=1 thread")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Duplicate seeds or arms would invalidate paired comparisons")
    torch.set_num_threads(args.threads)
    cfg = HuesV2Config.tiny_debug() if args.preset == "tiny" else HuesV2Config.small_30m()
    cfg.moe_routing = "top_p"
    cfg.max_seq_len = max(512, args.seq_len)  # do not truncate the standard held-out texts
    lr = 0.002 if args.preset == "tiny" else 0.0008
    tok, data, metadata = prepare_data(args.data_dir, cfg.vocab_size, args.seq_len)
    cfg.vocab_size = tok.vocab_size
    schedule = make_schedule(data["train"], args.steps_per_phase)
    rows = []
    report = {
        "torch": str(torch.__version__),
        "preset": args.preset,
        "threads": args.threads,
        "steps_per_phase": args.steps_per_phase,
        "seq_len": args.seq_len,
        "lr": lr,
        "data": metadata,
        "runs": rows,
    }
    print(json.dumps(metadata), flush=True)
    for i, seed in enumerate(args.seeds):
        shift = i % len(args.arms)  # rotate order to reduce timing bias
        for arm in args.arms[shift:] + args.arms[:shift]:
            row = run_arm(arm, seed, cfg, schedule, data, tok, lr, not args.no_suite)
            rows.append(row)
            accepted = sum(event["accepted"] for event in row["transfers"])
            print(
                f"seed={seed} {arm:>8}  macro_ppl={math.exp(row['macro_nll']):.3f}  "
                f"train={row['train_tps']:.0f} tok/s  transfers={accepted}  "
                f"banks={row['physical_experts']}",
                flush=True,
            )
            if len(rows) == len(args.arms) * len(args.seeds):
                report["summary"] = summarize(rows)
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                tmp = args.json_out.with_suffix(args.json_out.suffix + ".tmp")
                tmp.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
                )
                tmp.replace(args.json_out)
    summary = report["summary"]
    print("     arm   RU PPL  Rust PPL  Macro PPL   train/s   gen/s   EPT")
    for arm, metrics in summary["arms"].items():
        ppl = metrics["final_ppl"]
        ept = "-" if arm == "baseline" else f"{metrics['mean_ept']:.3f}"
        print(
            f"{arm:>8} {ppl['ru']:8.2f} {ppl['rust']:9.2f} {metrics['macro_ppl']:10.3f} "
            f"{metrics['train_tps']:9.0f} {metrics['generate_tps']:7.1f} {ept:>5}"
        )
    for control, paired in summary["paired"].items():
        print(
            f"Elastic vs {control}: {paired['wins']}/{len(paired['seeds'])} wins, "
            f"macro PPL {paired['ppl_change_pct']:+.2f}%"
        )


if __name__ == "__main__":
    main()
