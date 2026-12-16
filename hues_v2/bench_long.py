"""Fifty real sleep cycles vs three uninterrupted, ordinary AdamW streams.

See experiments/long-sleep.md. The only shared replay policy is a data schedule:
only the sleep arm owns an archive, fast weights, rollback gate or elastic bank.
No evaluation on the test set and no selection between checkpoints here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from contextlib import ExitStack, closing
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .baseline import BaselineGPT
from .bench_sleep import PairedArchive, _sleep
from .long_controls import adam_step, warm_spec
from .long_curriculum import make_syllabus
from .model import HuesV2Model
from .sleep import SleepConsolidator, run_elastic_phase
from .sleep_curriculum import checkpoint_digest, make_course
from .sleep_warmup import (
    answer_mask,
    card_rows,
    make_adamw,
    prose_windows,
    score_cards,
    write_json,
)

PASSES = 8
BATCH = 8
SEED = 351
PEAK = 1e-4
TOLERANCE = 0.10


class SpacedArchive(PairedArchive):
    """Exact deduplication and scheduled reads, not random draws by importance.

    Read *tokens* from the archive for BOTH replay and the final ten reviews.
    Treat an absent or incompatible row as an error, never fall back to a
    teaching copy or to a shorter, unmatched training pool.
    """

    def __init__(self):
        super().__init__()
        self.due = []

    def fetch(self, text, tok_sig):
        key = hashlib.sha256(f"{tok_sig}\x00{text}".encode()).hexdigest()
        row = self.conn.execute(
            "SELECT token_ids_zlib FROM episodes WHERE sha256=? AND tok_sig=?", (key, tok_sig)
        ).fetchone()
        if not row:
            raise ValueError("A scheduled episode is not in this archive")
        return self._unpack_ids(row[0])

    def sample_replay(self, k, tok_sig=None, max_vocab_size=None):
        if k != len(self.due) or not tok_sig or max_vocab_size is None:
            raise ValueError("Unpaired replay request")
        replay = [self.fetch(text, tok_sig) for text in self.due]
        if any(not ids or max(ids) >= max_vocab_size for ids in replay):
            raise ValueError("Invalid archived tokens")
        return replay


def _prime(sleeper, tok, cards):
    for c in cards:
        ids = c.ids(tok)
        loss, embedding, _ = sleeper._compute_loss_and_embed(ids, torch.device("cpu"))
        sleeper.archive.add_or_dedup(c.text, ids, embedding, loss, tok_sig=sleeper.tok_sig)
    if sleeper.archive.count() != len(cards):
        raise RuntimeError("Incomplete starting archive")


def _pack(rows):
    return pad_sequence([torch.tensor(row) for row in rows], batch_first=True)


def _ordered(block, tok):
    # Reduce padding independently in both halves, never move a replay example
    # to the incoming half. The schedule already randomizes equal-length ties.
    def ordered(cards):
        return sorted([(c.text, c.ids(tok)) for c in cards], key=lambda r: len(r[1]))

    return ordered(block.lesson), ordered(block.replay)


class BatchAudit:
    """Same weighted answer objective and strict input audit on all four runs."""

    def __init__(self, tok, pool, sleep: bool):
        if len(pool) != 64 or tok.pad_id != 0:
            raise ValueError("Expected a complete 32+32 pool and zero pad")
        self.tok = tok
        self.sleep = sleep
        self.batches = [_pack(pool[i : i + BATCH]) for i in range(0, len(pool), BATCH)]
        self.stream = hashlib.sha256()
        self.loops = []
        self.targets = self.padded = self.steps = self.calls = 0
        self.first = self.last = None

    def train_forward(self, model, args, kwargs, out):
        if not model.training:
            return  # Surprise, validation and gate losses stay unmodified.
        rows = self.batches[self.calls % len(self.batches)]
        x, y = args[0], kwargs["targets"]
        if (
            not torch.equal(x, rows[:, :-1])
            or not torch.equal(y, rows[:, 1:])
            or bool(kwargs.get("update_titans")) != self.sleep
            or self.calls != self.steps
        ):
            raise RuntimeError("Training stream diverged from the paired schedule")
        # Like the warm-up, add CE on the answer alone (including EOS). This
        # changes the gradient only, not inputs or logits. The normal Hues
        # multi-token loss remains enabled in both Hues training regimes.
        mask = answer_mask(rows, self.tok)
        loss = 0.5 * out["loss"] + F.cross_entropy(out["logits"][mask], y[mask])
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        out["loss"] = loss
        self.stream.update(json.dumps(rows.tolist()).encode())
        if "stem_loops" in out:
            self.loops.append(out["stem_loops"])
        self.calls += 1
        self.targets += int((y != 0).sum())
        self.padded += y.numel()
        self.last = float(loss.detach())
        if self.first is None:
            self.first = self.last

    def step(self, optimizer, args, kwargs):
        self.steps += 1

    def summary(self):
        if not self.steps == self.calls == PASSES * len(self.batches):
            raise RuntimeError("Missing forward or optimizer update")
        return {
            "steps": self.steps,
            "targets": self.targets,
            "padded_targets": self.padded,
            "stream_sha256": self.stream.hexdigest(),
            "loops_sha256": hashlib.sha256(json.dumps(self.loops).encode()).hexdigest()
            if self.loops
            else None,
            "first_batch_loss": self.first,
            "last_batch_loss": self.last,
        }


def _rate(n: int) -> float:
    # Medium APOLLO group = ordinary AdamW LR. Ramp across four blocks, taper
    # to one quarter by the last review. No dev-dependent LR or early stopping.
    tail = max(0, n - 40) / 10
    return PEAK * min(1, n / 4) * (0.625 + 0.375 * math.cos(math.pi * tail))


def _classic(model, optimizer, batches, lr):
    optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = lr, lr / 4
    model.train()
    for _ in range(PASSES):
        for rows in batches:
            optimizer.zero_grad(set_to_none=True)
            if isinstance(model, HuesV2Model):
                model.cortex.begin_bias_window()
            out = model(rows[:, :-1], targets=rows[:, 1:])
            adam_step(model, optimizer, out["loss"])


def _consolidate(sleeper, lesson, replay, anchors, lr, n):
    # Preserve nested 0.1/0.5/1.0 ratios even after a topology change or veto.
    for group in sleeper.optimizer.param_groups:
        group["lr"] = group["initial_sleep_lr"] * lr / PEAK
    archive = sleeper.archive
    archive.due = [text for text, _ in replay]
    if n > 40:
        lesson = [(text, archive.fetch(text, sleeper.tok_sig)) for text, _ in lesson]
    result, _ = _sleep(sleeper, lesson, anchors, PASSES)
    if (
        result["sleep_index"] != n
        or result["archive_size"] != 640 + 32 * min(n, 40)
        or result["dedup_merged"] != (32 if n > 40 else 0)
    ):
        raise RuntimeError("Unexpected sleep or archive state")
    return result


def _dev(model, tok, groups):
    return {k: score_cards(model, tok, cards)[0] for k, cards in groups.items() if cards}


def train(model, tok, course, plan, sleeper):
    optimizer = sleeper.optimizer if sleeper else make_adamw(model)
    if sleeper:
        for group in optimizer.param_groups:
            group["initial_sleep_lr"] = group["lr"]
        _prime(sleeper, tok, plan.prime)
    old = random.Random(833).sample(course.dev["old"], 36)
    reading = course.dev["reading"]
    prose = prose_windows(course.prose["dev"], tok)
    anchors = [c.ids(tok) for c in old[:4] + reading[:4]] + prose[32:36].tolist()
    validation = {
        "old": card_rows(old[4:], tok),
        "reading": card_rows(reading[4:20], tok),
        "prose": prose[36:44],
        **{k: card_rows(v, tok) for k, v in plan.skills_dev.items()},
    }
    params = model.parameter_report()["total"]
    for n, block in enumerate(plan.blocks, 1):
        start, cpu = time.perf_counter(), time.process_time()
        lr = _rate(n)
        lesson, replay = _ordered(block, tok)
        pool = [ids for _, ids in lesson + replay]
        audit = BatchAudit(tok, pool, bool(sleeper))
        seen = plan.fact_dev[: 4 * n]
        result = {"block": n, "lr": lr}
        with (
            model.register_forward_hook(audit.train_forward, with_kwargs=True),
            optimizer.register_step_post_hook(audit.step),
        ):
            if sleeper:
                # The extra four anchors are dev phrasings of this block's
                # subjects. For reviews take one from each reviewed lesson.
                recent = seen[-4:] if n <= 40 else seen[16 * (n - 41) : 16 * (n - 40) : 4]
                guard = anchors + [c.ids(tok) for c in recent]
                result["sleep"] = _consolidate(sleeper, lesson, replay, guard, lr, n)
            else:
                _classic(model, optimizer, audit.batches, lr)
        result.update(audit.summary())
        if sleeper and n % 5 == 0 and not result["sleep"]["rolled_back"]:
            # Calibrate on the already consumed pool only. A transfer veto
            # does not undo an accepted night. No growth of the parameter budget.
            result["transfer"] = run_elastic_phase(
                model,
                optimizer,
                _pack(pool),
                {**validation, "seen": card_rows(seen, tok)},
                "merge_split" if n % 10 else "prune_spawn",
            )
        result.update(seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu)
        if model.parameter_report()["total"] != params:
            raise RuntimeError("The parameter budget changed")
        if isinstance(model, HuesV2Model):
            result["banks"] = [len(layer.moe.experts) for layer in model.cortex.layers]
        if n % 5 == 0:
            result["dev"] = _dev(model, tok, {**course.dev, **plan.skills_dev, "seen": seen})
        yield result


def run(base: Path, directory: Path, control: Path | None, output: Path, arm: str):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    spec, tok = warm_spec(base)
    if (control is not None) != (arm in ("dense", "narrow")):
        raise ValueError("--control required only for dense/narrow")
    source = (control or base) / "warm.pt"
    cls = BaselineGPT if arm == "dense" else HuesV2Model
    model, meta = cls.load_checkpoint(source)
    if (
        meta["step"] != spec["history"][-1]["step"]
        or meta["tokenizer"] != tok.signature()
        or model.cfg.vocab_size != tok.vocab_size
        or meta.get("arm") != (arm if control else None)
        or (isinstance(model, HuesV2Model) and model.cfg.moe_routing != "top_p")
    ):
        raise ValueError("Wrong pre-sleep checkpoint")
    course = make_course(directory)
    plan = make_syllabus(course)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "arm": arm,
        "params": model.parameter_report(),
        "warm_sha256": checkpoint_digest(source),
        "warm_steps": meta["step"],
        "tokenizer": tok.signature(),
        "seed": SEED,
        "torch": str(torch.__version__),
        "passes": PASSES,
        "batch": BATCH,
        "peak": PEAK,
    }
    history = []
    report = {
        **metadata,
        "before": _dev(model, tok, {**course.dev, **plan.skills_dev}),
        "history": history,
    }
    print(json.dumps(report), flush=True)
    # The reference can have been trained with more than one CPU thread;
    # check the skill verdicts, not exact floating-point reductions.
    if not control and any(
        report["before"][k]["correct"] != spec["history"][-1][k]["correct"] for k in course.dev
    ):
        raise ValueError("Re-loaded warm-up does not match its reported skills")
    start = time.perf_counter()
    with ExitStack() as stack:
        sleeper = None
        if arm == "sleep":
            sleeper = SleepConsolidator(
                model,
                archive=stack.enter_context(closing(SpacedArchive())),
                base_lr=2 * PEAK,
                freeze_stem=True,
                min_surprise=0.0,
                eval_tolerance=TOLERANCE,
                tok_sig=tok.signature(),
            )
        for record in train(model, tok, course, plan, sleeper):
            history.append(record)
            n = record["block"]
            gate = record.get("sleep", {})
            print(
                arm,
                n,
                round(record["seconds"], 1),
                "loss",
                round(record["last_batch_loss"], 3),
                "gate",
                gate.get("pre_eval_loss"),
                gate.get("post_eval_loss"),
                "veto",
                gate.get("rolled_back"),
                "transfer",
                record.get("transfer", {}).get("accepted"),
                "dev",
                {k: v["correct"] for k, v in record.get("dev", {}).items()},
                flush=True,
            )
            if n in (40, 50):
                model.save_checkpoint(
                    output / f"block{n}.pt",
                    {
                        **metadata,
                        "blocks": n,
                        "sleep_cycles": sleeper.sleep_count if sleeper else 0,
                    },
                )
            report["elapsed"] = time.perf_counter() - start
            write_json(output / "progress.json", report)
    if len(history) != 50:
        raise RuntimeError("Incomplete run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="Output of long_controls (dense or narrow)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=("sleep", "classic", "narrow", "dense"), required=True)
    args = parser.parse_args()
    run(args.base, args.data_dir, args.control, args.out, args.arm)
