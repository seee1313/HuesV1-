"""Train the shared, pre-sleep checkpoint. No night lessons or test scores here."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .baseline import BaselineGPT
from .config import HuesV2Config
from .layers import apply_rope
from .model import HuesV2Model
from .sleep_curriculum import Card, make_course
from .tags import TAG_TO_ID
from .tokenizer import ByteBPETokenizer
from .trainer import _ensure_dense_embeddings_for_adamw


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def prose_windows(docs: list[str], tok: ByteBPETokenizer, length: int = 64) -> torch.Tensor:
    ids = torch.tensor([i for doc in docs for i in tok.encode(doc, add_bos=True, add_eos=True)])
    return ids.unfold(0, length + 1, length).contiguous()


def card_rows(cards: list[Card], tok: ByteBPETokenizer) -> torch.Tensor:
    return pad_sequence([torch.tensor(c.ids(tok)) for c in cards], batch_first=True)


def answer_mask(rows: torch.Tensor, tok: ByteBPETokenizer) -> torch.Tensor:
    # Mask in shifted target coordinates: first answer token through EOS.
    mark = rows[:, :-1] == tok.token_to_id["<assistant>"]
    if not (mark.sum(1) == 1).all():
        raise ValueError("Expected one assistant turn per row")
    return (mark.cumsum(1) > 0) & (rows[:, 1:] != tok.pad_id)


@torch.no_grad()
def prose_nll(model: HuesV2Model | BaselineGPT, rows: torch.Tensor) -> float:
    model.eval()
    total = 0.0
    for batch in rows.split(8):
        logits = model(batch[:, :-1])["logits"]
        total += float(
            F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="sum")
        )
    return total / (rows[:, 1:].numel())


@torch.no_grad()
def score_cards(model: HuesV2Model | BaselineGPT, tok: ByteBPETokenizer, cards: list[Card]):
    """Score the entire answer, not next-token accuracy; group by length to exclude pad traffic.

    If *every* argmax on the gold path matches through EOS, greedy decoding
    starting from the prompt follows that path. Also run free generation in
    the final exam. No archive retrieval or state carried between questions.
    """
    model.eval()
    buckets = defaultdict(list)
    for i, card in enumerate(cards):
        ids = card.ids(tok)
        buckets[len(ids)].append((i, ids))
    matches = [False] * len(cards)
    loss, targets = 0.0, 0
    loads = 0
    for group in buckets.values():
        for begin in range(0, len(group), 24):
            batch = group[begin : begin + 24]
            rows = torch.tensor([ids for _, ids in batch])
            out = model(rows[:, :-1])
            logits = out["logits"]
            mask = answer_mask(rows, tok)
            gold = rows[:, 1:]
            loss += float(F.cross_entropy(logits[mask], gold[mask], reduction="sum"))
            targets += int(mask.sum())
            correct = ((logits.argmax(-1) == gold) | ~mask).all(1).tolist()
            for (idx, _), ok in zip(batch, correct, strict=True):
                matches[idx] = ok
            if "expert_loads" in out:
                loads = loads + torch.stack(out["expert_loads"])
    return {"correct": sum(matches), "n": len(cards), "answer_nll": loss / targets}, matches, loads


def ready(history: list[dict]) -> bool:
    """A local skill gate, not a maturity claim about a general LM."""
    if len(history) < 2:
        return False
    for check in history[-2:]:
        for task in ("old", "reading"):
            if check[task]["correct"] / check[task]["n"] < 0.80:
                return False
    return history[-1]["load_tv"] <= 0.10


def _attention_loss(attn, x, queries, evidence):
    """Auxiliary CE on head zero's real, causal QK scores. No intervention in its forward."""
    d = attn.head_dim
    q = attn.q_proj(x)[:, None, :, :d]
    k = attn.k_proj(x)[:, None, :, :d]
    q, k = apply_rope(q, k, *attn.rope(x.size(1)))
    batch = torch.arange(len(x))[:, None]
    logits = (q[batch, 0, queries] @ k[:, 0].transpose(1, 2)) / math.sqrt(d)
    future = torch.arange(x.size(1)) > queries.unsqueeze(-1)
    if (evidence >= queries).any():
        raise ValueError("Evidence must precede the query")
    return F.cross_entropy(logits.masked_fill(future, -torch.inf).flatten(0, 1), evidence.flatten())


def evidence_positions(rows, tok, cities, reading):
    """Annotate positions in warm-up prompts only, never in the answer or in dev/test.

    Teach one early head to connect each value to its city and <assistant>
    to the queried city. A later head should look at the corresponding value
    (or the city itself for knowledge questions). No marked-up text at inference.
    """
    marker = (rows == tok.token_to_id["<assistant>"]).int().argmax(1, keepdim=True)
    before = torch.arange(rows.size(1)) < marker
    names = torch.isin(rows, cities) & before
    if not (names.sum(1) == (3 if reading else 1)).all():
        raise ValueError("Unexpected number of city names")
    locations = names.nonzero()[:, 1].view(len(rows), -1)
    if not reading:
        return [(marker, locations), (marker, locations)]
    # Both entries are '<city> — <weather>' in this training set and vocabulary.
    source = locations[:, :2]
    wanted = locations[:, 2:]
    match = rows.gather(1, source) == rows.gather(1, wanted)
    if not (match.sum(1) == 1).all():
        raise ValueError("Ambiguous forecast")
    values = source + 2
    return [(torch.cat((values, marker), dim=1), locations), (marker, values[match].view(-1, 1))]


def city_tokens(course, tok):
    names = {c.city for c in course.reading}
    city_ids = [tok.encode(" " + name) for name in sorted(names)]
    if any(len(ids) != 1 for ids in city_ids):
        raise ValueError("Expected one token per warm-up city")
    return torch.tensor(city_ids).flatten()


def warm_batches(course, tok, seed: int, refine: bool):
    """Shared stream for all architectures. Only training rows go into the queues."""
    rng = random.Random(seed + 1)
    prose = prose_windows(course.prose["train"], tok)
    pools = {
        "prose": list(prose.unbind()),
        "facts": [torch.tensor(c.ids(tok)) for c in course.facts],
        "reading": [torch.tensor(c.ids(tok)) for c in course.reading],
    }
    indices = {name: [] for name in pools}

    def next_rows(kind, count):
        queue = indices[kind]
        if len(queue) < count:
            # In the optional refinement, balance both queries and both
            # counterfactual assignments in the same training batch.
            block = 4 if refine and kind == "reading" else 1
            shuffled = list(range(0, len(pools[kind]), block))
            rng.shuffle(shuffled)
            queue.extend(i + j for i in shuffled for j in range(block))
        rows = pad_sequence([pools[kind][i] for i in queue[:count]], batch_first=True)
        del queue[:count]
        return rows

    def batches():
        schedule = ("facts", "reading", "facts", "reading", "facts", "prose", "facts", "reading")
        lesson = 0 if refine else -256
        while True:
            kind = "prose" if lesson < 0 else schedule[lesson % len(schedule)]
            yield kind, next_rows(kind, 6 if kind == "prose" else 16)
            lesson += 1

    return {k: len(v) for k, v in pools.items()}, batches()


def make_adamw(model):
    # Same dense embedding gradients as Trainer's AdamW path. Checkpoint
    # reload restores normal sparse Engram embeddings for sleeping APOLLO.
    if isinstance(model, HuesV2Model):
        _ensure_dense_embeddings_for_adamw(model)
    router, rest = [], []
    for name, param in model.named_parameters():
        (router if ".moe.router." in name or ".moe.tag_prior_proj." in name else rest).append(param)
    return torch.optim.AdamW(
        [{"params": rest}, {"params": router}], lr=6e-4, betas=(0.9, 0.98), fused=True
    )


def warm_lr(local_step: int, refine: bool) -> float:
    lesson = local_step if refine else local_step - 256
    # Warm up, then taper over the supervised stage. A slower router
    # avoids a large jump in admission at every gradient update.
    decay = 0.2 + 0.8 * (1 + math.cos(math.pi * min(1, max(0, lesson) / 1800))) / 2
    peak = 6e-4 if not refine else 3e-4
    return peak * min(1, (local_step + 1) / 64) * decay


def warm_loss(model, rows, tok, kind, step, cities=None):
    """Optional prompt-only QK supervision, identical for Hues and the dense control."""
    labels = rows[:, 1:]
    hues = isinstance(model, HuesV2Model)
    if hues:
        tags = torch.zeros(len(rows), model.cfg.num_tags)
        tags[:, TAG_TO_ID["#russian"]] = 1
        if kind != "prose":
            tags[:, [TAG_TO_ID["#question"], TAG_TO_ID["#dialogue"], TAG_TO_ID["#fact_recall"]]] = 1
        model.cortex.begin_bias_window()
    hints, captures = [], []
    with ExitStack() as stack:
        if cities is not None and kind != "prose":
            hints = evidence_positions(rows, tok, cities, kind == "reading")
            layers = model.cortex.layers if hues else model.layers
            for idx in (0, 2):
                stack.enter_context(
                    layers[idx].attn.register_forward_pre_hook(
                        lambda layer, args, stash=captures: stash.append((layer, args[0]))
                    )
                )
        options = {"tag_targets": tags, "compute_mtp": step % 4 == 3} if hues else {}
        out = model(rows[:, :-1], targets=labels, **options)
    loss = out["loss"]
    if kind != "prose":
        mask = answer_mask(rows, tok)
        loss = 0.5 * loss + F.cross_entropy(out["logits"][mask], labels[mask])
    for (attention, x), (query, evidence) in zip(captures, hints, strict=True):
        loss = loss + 0.1 * _attention_loss(attention, x, query, evidence)
    return loss


def warmup(
    directory: Path, output: Path, seed: int, threads: int, refine_from: Path | None = None
) -> None:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random.seed(seed)
    course = make_course(directory)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "warm.pt").exists():
        raise FileExistsError("Use a fresh training directory; warm.pt already exists")
    if refine_from is None:
        tok = course.train_tokenizer(2048)
        cfg = HuesV2Config.small_30m()
        cfg.vocab_size = tok.vocab_size
        cfg.moe_routing = "top_p"
        cfg.loss_chunk_tokens = 0  # need per-token logits to weight answers
        model = HuesV2Model(cfg)
        report = {
            "seed": seed,
            "threads": threads,
            "torch": str(torch.__version__),
            "tokenizer": tok.signature(),
            "params": model.parameter_report(),
            "history": [],
        }
        start_step, pretrain, duration, interval = 0, 256, 1600, 200
        last, elapsed, totals = None, 0.0, Counter()
    else:
        report = json.loads((refine_from / "warm.json").read_text(encoding="utf-8"))
        tok = ByteBPETokenizer.load(refine_from / "hues_v2_tokenizer.json")
        model, meta = HuesV2Model.load_checkpoint(refine_from / "warm.pt")
        check = report["history"][-1]
        if (
            check["step"] != meta["step"]
            or meta["tokenizer"] != tok.signature()
            or ready(report["history"])
        ):
            raise ValueError("Expected a matching checkpoint that has NOT passed the gate")
        start_step, pretrain, duration, interval = check["step"], 0, 1800, 100
        last = torch.tensor(check["load_counts"], dtype=torch.float32)
        last /= last.sum(1, keepdim=True)
        elapsed, totals = check["seconds"], Counter(check["targets"])
        report["refine"] = {"from": start_step, "seed": seed, "threads": threads}
    cities = city_tokens(course, tok) if refine_from is not None else None
    tok.save(output / "hues_v2_tokenizer.json")
    dev = prose_windows(course.prose["dev"], tok)[:32]
    report["train_examples"], batches = warm_batches(course, tok, seed, refine_from is not None)
    optimizer = make_adamw(model)
    history = report["history"]
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)
    start = time.perf_counter()
    for step in range(start_step, start_step + pretrain + duration + 1):
        lesson = step - start_step - pretrain
        if step == 0 or (step > start_step and lesson >= 0 and lesson % interval == 0):
            metrics = {"step": step, "targets": dict(totals), "prose_nll": prose_nll(model, dev)}
            counts = 0
            for task, cards in course.dev.items():
                metrics[task], _, calls = score_cards(model, tok, cards)
                counts = counts + calls
            dist = counts / counts.sum(-1, keepdim=True)
            metrics["load_tv"] = (
                None if last is None else float((dist - last).abs().sum(1).mean() / 2)
            )
            metrics["load_counts"] = counts.int().tolist()
            metrics["seconds"] = elapsed + time.perf_counter() - start
            last = dist
            history.append(metrics)
            report["ready"] = ready(history)
            print(json.dumps({k: v for k, v in metrics.items() if k != "load_counts"}), flush=True)
            write_json(output / "warm.json", report)
            if lesson >= 0:
                model.save_checkpoint(
                    output / "warm.pt", extra_meta={"step": step, "tokenizer": tok.signature()}
                )
            if lesson == duration or (step >= 1856 and report["ready"]):
                break
        kind, rows = next(batches)
        totals[kind] += int((rows[:, 1:] != 0).sum())
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lr = warm_lr(step - start_step, refine_from is not None)
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = lr, lr / 4
        loss = warm_loss(model, rows, tok, kind, step, cities)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite warm loss at {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        model.apply_pending_bias_update()
        if (step + 1) % 100 == 0:
            print(
                f"step={step + 1} {kind} loss={float(loss.detach()):.4f} seconds={time.perf_counter() - start:.1f}",
                flush=True,
            )
    print(f"Warm checkpoint: {output / 'warm.pt'}; ready={report['ready']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--refine-from", type=Path, help="Continue ordinary warm-up only if the skill gate failed"
    )
    args = parser.parse_args()
    warmup(args.data_dir, args.out, args.seed, args.threads, args.refine_from)
