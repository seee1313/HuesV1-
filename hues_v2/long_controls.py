"""Reproduce the pre-sleep *data* budget from scratch for the two extra controls.

The main two Hues branches instead share one and the same ready FP32 warm.pt.
The dense and half-width controls never see those weights or train to a
model-specific stopping point. No sleep material or final tests are used here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from .baseline import BaselineConfig, BaselineGPT
from .config import HuesV2Config
from .model import HuesV2Model
from .sleep_curriculum import make_course
from .sleep_warmup import (
    city_tokens,
    make_adamw,
    prose_nll,
    prose_windows,
    ready,
    score_cards,
    warm_batches,
    warm_loss,
    warm_lr,
    write_json,
)
from .tokenizer import ByteBPETokenizer


def warm_spec(base: Path):
    spec = json.loads((base / "warm.json").read_text(encoding="utf-8"))
    tok = ByteBPETokenizer.load(base / "hues_v2_tokenizer.json")
    if (
        tok.signature() != spec["tokenizer"]
        or spec["history"][-1]["step"] < 1856
        or not ready(spec["history"])
    ):
        raise ValueError("Need a ready warm-up and matching tokenizer")
    return spec, tok


def control(arm: str, vocab_size: int):
    cfg = replace(
        HuesV2Config.small_30m(), vocab_size=vocab_size, moe_routing="top_p", loss_chunk_tokens=0
    )
    if arm == "dense":
        return BaselineGPT(BaselineConfig.from_hues_config(cfg, match="active"))
    if arm != "narrow":
        raise ValueError(arm)
    # Width only: same depth, heads, slots, experts, routing, vocabulary and steps.
    fields = (
        "d_emb",
        "d_stem",
        "stem_d_ff",
        "d_cortex",
        "cortex_shared_d_ff",
        "cortex_expert_d_ff",
        "engram_dim",
        "titans_dim",
        "titans_ff",
    )
    return HuesV2Model(replace(cfg, **{k: getattr(cfg, k) // 2 for k in fields}))


def adam_step(model, optimizer, loss) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if isinstance(model, HuesV2Model):
        model.apply_pending_bias_update()


def run(base: Path, directory: Path, output: Path, arm: str) -> None:
    torch.set_num_threads(1)
    spec, tok = warm_spec(base)
    course = make_course(directory)
    output.mkdir(parents=True, exist_ok=False)
    checks = {r["step"]: r["targets"] for r in spec["history"]}
    stop = spec["history"][-1]["step"]
    phases = [(0, spec["seed"])]
    if "refine" in spec:
        phases.append((spec["refine"]["from"], spec["refine"]["seed"]))
    ends = [s for s, _ in phases[1:]] + [stop]
    counts = Counter()
    digest = hashlib.sha256()
    prose = prose_windows(course.prose["dev"], tok)[:32]
    history = []
    start = time.perf_counter()
    for (begin, seed), end in zip(phases, ends, strict=True):
        random.seed(seed)
        torch.manual_seed(seed)
        refine = begin != 0
        if not refine:
            model = control(arm, tok.vocab_size)
            print(arm, model.parameter_report(), flush=True)
        sizes, batches = warm_batches(course, tok, seed, refine)
        if sizes != spec["train_examples"]:
            raise ValueError("Source examples differ from warm-up")
        cities = city_tokens(course, tok) if refine else None
        optimizer = make_adamw(model)
        for step in range(begin, end):
            kind, rows = next(batches)
            digest.update(json.dumps(rows.tolist()).encode())
            counts[kind] += int((rows[:, 1:] != tok.pad_id).sum())
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr = warm_lr(step - begin, refine)
            optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = lr, lr / 4
            loss = warm_loss(model, rows, tok, kind, step, cities)
            adam_step(model, optimizer, loss)
            if step + 1 in checks:
                if counts != checks[step + 1]:
                    raise RuntimeError("Exposure mismatch with Hues warm-up")
                metrics = {
                    "step": step + 1,
                    "targets": dict(counts),
                    "prose_nll": prose_nll(model, prose),
                    **{k: score_cards(model, tok, v)[0] for k, v in course.dev.items()},
                    "seconds": time.perf_counter() - start,
                    "stream_sha256": digest.hexdigest(),
                }
                print(json.dumps(metrics), flush=True)
                history.append(metrics)
                write_json(output / "control.json", {"arm": arm, "history": history})
    model.save_checkpoint(
        output / "warm.pt",
        {
            "arm": arm,
            "tokenizer": tok.signature(),
            "step": stop,
            "stream_sha256": digest.hexdigest(),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("narrow", "dense"), required=True)
    args = parser.parse_args()
    run(args.base, args.data_dir, args.out, args.arm)
