"""Controlled sleep-only learning from a common, already capable Top-P checkpoint.

This is NOT another trainer. All gradient updates happen inside the repository's
SleepConsolidator. The test sets aren't evaluated here, even between nights.
See experiments/sleep-learning.md for the protocol and data sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
import zlib
from collections import defaultdict
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .model import HuesV2Model
from .sleep import EpisodeArchive, SleepConsolidator, run_elastic_phase
from .sleep_curriculum import Card, Course, checkpoint_digest, make_course
from .sleep_warmup import card_rows, prose_windows, ready, score_cards, write_json
from .tokenizer import ByteBPETokenizer

TRANSFERS = {2: "merge_split", 4: "prune_spawn", 6: "merge_split", 8: "prune_spawn"}


class PairedArchive(EpisodeArchive):
    """Keep the actual SQLite importance/replay query, seed its random tiebreaker.

    In this curriculum two highly similar strings can carry different facts.
    Use exact (text + tokenizer) deduplication, not cosine merging at punctuation.
    """

    def __init__(self):
        super().__init__(":memory:")
        rng = random.Random(919)
        self.conn.create_function("random", 0, lambda: rng.getrandbits(63))

    def add_or_dedup(self, text, token_ids, embedding, surprise, dedup_threshold=1.01, tok_sig=""):
        return super().add_or_dedup(text, token_ids, embedding, surprise, dedup_threshold, tok_sig)

    def reviews(self, cards: list[Card]):
        """One already-archived phrasing per taught fact per review. No new labels."""
        keys = {c.text: (c.city, c.kind) for c in cards}
        groups = defaultdict(list)
        for text_blob, ids_blob in self.conn.execute(
            "SELECT text_zlib, token_ids_zlib FROM episodes ORDER BY id"
        ):
            text = zlib.decompress(text_blob).decode()
            if text in keys:
                groups[keys[text]].append((text, self._unpack_ids(ids_blob)))
        if sum(map(len, groups.values())) != len(cards):
            raise ValueError("Review requires a complete archive of the previous nights")
        rng = random.Random(928)
        for wave in zip(*groups.values(), strict=True):
            batch = list(wave)
            rng.shuffle(batch)
            yield batch


def _prime(sleeper: SleepConsolidator, tok: ByteBPETokenizer, course: Course) -> None:
    # One of the six training forms of each old fact and 16 weather quartets.
    # Both pools have completed at least one epoch before the warm-up gate.
    for card in course.facts[::6] + course.reading[:64]:
        ids = card.ids(tok)
        loss, embedding, _ = sleeper._compute_loss_and_embed(ids, torch.device("cpu"))
        sleeper.archive.add_or_dedup(card.text, ids, embedding, loss, tok_sig=sleeper.tok_sig)


def _blocks(course: Course, tok: ByteBPETokenizer, archive: PairedArchive):
    for cards in course.nights:
        yield [(c.text, c.ids(tok)) for c in cards], 8
    for review in archive.reviews([c for night in course.nights for c in night]):
        yield review, 4


def _lexical_group(sleeper: SleepConsolidator, lr: float) -> None:
    """Optional second experiment: use APOLLO's row-wise update for the tied table.

    Only the table changes group. All experts still participate in the ordinary
    nested sleep optimizer and remain eligible for transfer.
    """
    weight = sleeper.model.embed.weight
    for group in sleeper.optimizer.param_groups:
        group["params"] = [p for p in group["params"] if p is not weight]
    # Row statistics start only on first use, but bias correction uses the
    # table-wide clock. Bound a late word's first RMS multiplier by sqrt(20).
    sleeper.optimizer.add_param_group(
        {"params": [weight], "lr": lr, "max_dense_rows": 1, "betas": (0.9, 0.95)}
    )


@contextmanager
def _lexical_gradients(table: torch.nn.Embedding, allowed: torch.Tensor, input_only: bool):
    """Restrict the tied table, not the forward pass or the rest of the model.

    A direct softmax gradient also rewards predicting the *names* in repeated
    questions. The input-only variant keeps just the embedding lookup gradient,
    summed over occurrences as in dense nn.Embedding.backward. APOLLO still
    performs the update and clipping still includes this gradient.
    """
    active = torch.zeros_like(allowed)
    lookup_grad = None

    def track(module, args, output):
        nonlocal lookup_grad
        if not module.training or not torch.is_grad_enabled():
            return
        ids = args[0]
        if not input_only:
            active.zero_()
            active[ids] = True
            active.logical_and_(allowed)
            return
        keep = allowed[ids]
        lookup_grad = None

        def collect(grad):
            nonlocal lookup_grad
            lookup_grad = torch.zeros_like(module.weight)
            lookup_grad.index_add_(0, ids[keep], grad[keep])

        output.register_hook(collect)

    def select(grad):
        if not input_only:
            return grad * active[:, None]
        if lookup_grad is None:
            raise RuntimeError("No input embedding gradient for this sleep batch")
        return lookup_grad

    with table.register_forward_hook(track), table.weight.register_hook(select):
        yield


def _sleep(
    sleeper: SleepConsolidator,
    episodes,
    anchors,
    passes: int,
    lexical: torch.Tensor | None = None,
    input_only: bool = False,
) -> tuple[dict, list]:
    """Run one real night and audit every input batch, including the replay half."""
    batch_size = 8
    pool_size = 2 * len(episodes)
    if not episodes or pool_size % batch_size:
        raise ValueError("Expected whole 50:50 passes")
    expected_steps = passes * pool_size // batch_size
    batches, loops = [], []
    slots = torch.zeros(len(sleeper.model.cortex.layers), sleeper.model.cfg.cortex_n_experts)
    calls = positions = 0

    def observe(model, args, kw, out):
        nonlocal calls, positions
        if not model.training:
            return
        if not kw.get("update_titans") or not torch.isfinite(out["loss"]):
            raise RuntimeError("Invalid sleep update")
        rows = torch.cat((args[0][:, :1], kw["targets"]), dim=1)
        loops.append(out["stem_loops"])
        slots.add_(torch.stack(out["expert_loads"]))
        batches.extend([row[row != 0].tolist() for row in rows])
        for layer in model.cortex.layers:
            moe = layer.moe
            positions += moe.last_n_tokens
            calls += round(float(moe.last_experts_per_token) * moe.last_n_tokens)

    # The core gate restores the model and fast memory, but not APOLLO.
    # Do not let rejected gradients leak into a future night's moments.
    previous = deepcopy(sleeper.optimizer.state_dict())
    with ExitStack() as stack:
        stack.enter_context(sleeper.model.register_forward_hook(observe, with_kwargs=True))
        if lexical is not None:
            stack.enter_context(_lexical_gradients(sleeper.model.embed, lexical, input_only))
        report = sleeper.run_sleep_cycle(
            episodes,
            eval_sequences=anchors,
            steps_per_cycle=expected_steps,
            batch_size=batch_size,
            allow_growth=False,
        )
    if report.rolled_back:
        sleeper.optimizer.load_state_dict(previous)
    if not all(math.isfinite(v) for v in (report.pre_eval_loss, report.post_eval_loss)):
        raise FloatingPointError("Invalid sleep gate")
    pool = batches[:pool_size]
    if (
        len(pool) != pool_size
        or pool[: len(episodes)] != [ids for _, ids in episodes]
        or batches != pool * passes
    ):
        raise RuntimeError("Incomplete or unpaired sleep schedule")
    return {
        **asdict(report),
        "steps": expected_steps,
        "targets": sum(len(row) - 1 for row in batches),
        "layer_positions": positions,
        "ffn_calls": calls,
        "slot_hits": slots.long().tolist(),
        "lexical_rows": int(lexical.sum()) if lexical is not None else None,
        "archive_size": sleeper.archive.count(),
        "batch_sha256": hashlib.sha256(json.dumps([batches, loops]).encode()).hexdigest(),
    }, pool


def run_nights(model, tok, course, arm, archive, base_lr, lexical_lr, input_only):
    sleeper = SleepConsolidator(
        model,
        archive=archive,
        base_lr=base_lr,
        tok_sig=tok.signature(),
        freeze_stem=True,
        min_surprise=0.0,  # curated lessons: retain even easy ones in both arms
    )
    _prime(sleeper, tok, course)
    lexical = None
    if lexical_lr is not None:
        _lexical_group(sleeper, lexical_lr)
        # A word can be familiar from a reading exercise, but new to fact QA.
        # Compare only prompts, not answers, city IDs, or any evaluation rows.
        known = {i for c in course.facts for i in tok.encode(c.prompt, add_bos=True)}
        lexical = torch.zeros(tok.vocab_size, dtype=torch.bool)
    dev_prose = prose_windows(course.prose["dev"], tok)
    rng = random.Random(833)
    old = rng.sample(course.dev["old"], 48)
    reading = course.dev["reading"]
    anchors = [c.ids(tok) for c in old[:8] + reading[:4]] + dev_prose[32:36].tolist()
    validation = {
        "prose": dev_prose[36:44],
        "old": card_rows(old[8:], tok),
        "reading": card_rows(reading[4:20], tok),
    }
    seen_dev, recent = [], []
    params = model.parameter_report()["total"]
    for night, (episodes, passes) in enumerate(_blocks(course, tok, archive), 1):
        start = time.perf_counter()
        if lexical is not None:
            for _, ids in episodes:
                prompt = ids[: ids.index(tok.token_to_id["<assistant>"])]
                lexical[list(set(prompt) - known)] = True
        result, pool = _sleep(sleeper, episodes, anchors, passes, lexical, input_only)
        if night <= len(course.nights):
            seen_dev.extend(course.night_dev[night - 1])
        if arm == "elastic" and night in TRANSFERS and not result["rolled_back"]:
            # Calibrate on actual training rows from the last two nights, not
            # dev questions, never on future cities or on any final test row.
            calibration = pad_sequence([torch.tensor(r) for r in recent + pool], batch_first=True)
            result["transfer"] = run_elastic_phase(
                model,
                sleeper.optimizer,
                calibration,
                {**validation, "seen": card_rows(seen_dev, tok)},
                TRANSFERS[night],
            )
        result["seconds"] = time.perf_counter() - start
        recent = [] if result["rolled_back"] else pool
        if model.parameter_report()["total"] != params:
            raise RuntimeError("Parameter budget changed")
        result["banks"] = [len(layer.moe.experts) for layer in model.cortex.layers]
        dev = {}
        for task, cards in {**course.dev, "seen": seen_dev}.items():
            dev[task], correct, _ = score_cards(model, tok, cards)
            if task == "seen":
                dev["by_night"] = [sum(correct[i : i + 8]) for i in range(0, len(correct), 8)]
        result["dev"] = dev
        progress = {k: result[k] for k in ("rolled_back", "banks", "dev", "seconds")}
        print(f"{arm} night {night}: {json.dumps(progress)}", flush=True)
        yield result


def run(
    base: Path,
    directory: Path,
    output: Path,
    arm: str,
    base_lr: float,
    pilot: bool,
    lexical_lr: float | None,
    input_only: bool,
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(73)
    random.seed(73)  # training-mode Stem samples its loop count with Python's RNG
    if arm not in ("elastic", "static") or (pilot and arm != "static"):
        raise ValueError("Use the static arm for the two-night pilot")
    if input_only and lexical_lr is None:
        raise ValueError("--input-only requires --lexical-lr")
    for lr in (base_lr, lexical_lr):
        if lr is not None and (not math.isfinite(lr) or lr <= 0):
            raise ValueError("Expected a positive finite sleep learning rate")
    warm = json.loads((base / "warm.json").read_text(encoding="utf-8"))
    last = warm["history"][-1]
    if last["step"] < 1856 or not ready(warm["history"]):
        raise ValueError("Insufficient pre-sleep skills or routing stability")
    tok = ByteBPETokenizer.load(base / "hues_v2_tokenizer.json")
    model, meta = HuesV2Model.load_checkpoint(base / "warm.pt")
    if (
        meta["step"] != last["step"]
        or meta["tokenizer"] != tok.signature()
        or warm["tokenizer"] != tok.signature()
        or model.cfg.moe_routing != "top_p"
    ):
        raise ValueError("Warm checkpoint, tokenizer and metadata must match")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "arm": arm,
        "base_lr": base_lr,
        "lexical_lr": lexical_lr,
        "input_only": input_only,
        "warm_sha256": checkpoint_digest(base / "warm.pt"),
        "tokenizer": tok.signature(),
    }
    history = []
    report = {**metadata, "pilot": pilot, "history": history}
    course = make_course(directory)
    with closing(PairedArchive()) as archive:
        for result in run_nights(model, tok, course, arm, archive, base_lr, lexical_lr, input_only):
            history.append(result)
            write_json(output / "nights.json", report)
            if pilot and len(history) == 2:
                return  # no pilot checkpoint can feed the paired experiment
            if len(history) == len(course.nights):
                model.save_checkpoint(output / "acquired.pt", {**metadata, "sleep_cycles": len(history)})
    model.save_checkpoint(output / "final.pt", {**metadata, "sleep_cycles": len(history)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=["elastic", "static"], required=True)
    parser.add_argument("--base-lr", type=float, default=5e-4)
    parser.add_argument(
        "--lexical-lr", type=float, help="Opt in to faster row-wise sleep on new prompt tokens"
    )
    parser.add_argument(
        "--pilot", action="store_true", help="Two disposable nights with dev scores only"
    )
    parser.add_argument(
        "--input-only", action="store_true", help="Keep only lookup gradients on the fast rows"
    )
    args = parser.parse_args()
    run(
        args.base,
        args.data_dir,
        args.out,
        args.arm,
        args.base_lr,
        args.pilot,
        args.lexical_lr,
        args.input_only,
    )
