"""Audit the matched streams and rebuild the long-sleep CSVs from local runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .long_facts import FORMS
from .sleep_curriculum import checkpoint_digest

ARMS = ("sleep", "classic", "dense", "narrow")
# The panel is fixed; comparing runs with the same missing test group is invalid.
QUARTETS = ("compare", "compare_far", "orders", "orders_far", "reading", "reading_first")
SIZES = {
    "facts": 160,
    "facts_far": 160,
    "control": 80,
    "control_far": 80,
    "chat": 40,
    "explain": 40,
    "old": 192,
    **{k: 128 if k.startswith("reading") else 80 for k in QUARTETS},
    "rehearsed": 240,
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_pairing(runs: dict) -> None:
    if runs["sleep"]["warm_sha256"] != runs["classic"]["warm_sha256"]:
        raise ValueError("The main Hues branches must start from the same FP32 file")
    for arm in ARMS:
        run = runs[arm]
        if (
            run["arm"] != arm
            or len(run["history"]) != 50
            or (arm == "classic" and run["params"]["total"] != runs["sleep"]["params"]["total"])
            or run["tokenizer"] != runs["sleep"]["tokenizer"]
            or run["warm_steps"] != runs["sleep"]["warm_steps"]
        ):
            raise ValueError(f"Unmatched run: {arm}")
        for n, (ref, row) in enumerate(
            zip(runs["sleep"]["history"], run["history"], strict=True), 1
        ):
            keys = ["targets", "padded_targets", "stream_sha256", "lr"]
            if arm != "dense":
                keys.append("loops_sha256")
            if (
                any(row[k] != ref[k] for k in keys)
                or row["steps"] != 64
                or not row["stream_sha256"]
                or row["block"] != n
                or bool(row["loops_sha256"]) != (arm != "dense")
                or ("sleep" in row) != (arm == "sleep")
                or ("transfer" in row and arm != "sleep")
            ):
                raise ValueError(f"Schedule mismatch: {arm} block {n}")
            if arm == "sleep":
                gate = row["sleep"]
                if (
                    gate["sleep_index"] != n
                    or gate["steps"] != row["steps"]
                    or gate["targets"] != row["targets"]
                    or gate["total_params_after"] != run["params"]["total"]
                    or gate["archive_size"] != 640 + 32 * min(n, 40)
                    or gate["dedup_merged"] != (32 if n > 40 else 0)
                    or ("transfer" in row) != (n % 5 == 0 and not gate["rolled_back"])
                ):
                    raise ValueError(f"Sleep audit mismatch: block {n}")


def _warm_controls(base, work):
    warm = _read(base / "warm.json")["history"][1:]
    controls = {k: _read(work / k / "control.json") for k in ("dense", "narrow")}
    if any(v["arm"] != k for k, v in controls.items()):
        raise ValueError("Swapped warm-up controls")
    for ref, dense, narrow in zip(
        warm, controls["dense"]["history"], controls["narrow"]["history"], strict=True
    ):
        if dense["stream_sha256"] != narrow["stream_sha256"]:
            raise ValueError("Control warm-up streams differ")
        for arm, data in (("dense", dense), ("narrow", narrow)):
            if data["targets"] != ref["targets"] or data["step"] != ref["step"]:
                raise ValueError("Control warm-up differs from original budget")
            yield {
                "arm": arm,
                "step": data["step"],
                "targets": sum(data["targets"].values()),
                "stream_sha256": data["stream_sha256"],
                "dev_old": data["old"]["correct"],
                "dev_reading": data["reading"]["correct"],
                "dev_prose_ppl": math.exp(data["prose_nll"]),
            }


def _progress(runs):
    for arm, run in runs.items():
        for row in run["history"]:
            gate, op, dev = (row.get(k, {}) for k in ("sleep", "transfer", "dev"))
            deltas = {k: v - op["gate_before"][k] for k, v in op.get("gate_after", {}).items()}
            worst = max(deltas, key=deltas.get) if deltas else None
            yield {
                "arm": arm,
                **{
                    k: row[k]
                    for k in (
                        "block",
                        "lr",
                        "steps",
                        "targets",
                        "padded_targets",
                        "stream_sha256",
                        "loops_sha256",
                    )
                },
                "seconds": round(row["seconds"], 3),
                "cpu_seconds": round(row["cpu_seconds"], 3),
                "banks": "/".join(map(str, row.get("banks", []))),
                **{
                    k: gate.get(k)
                    for k in (
                        "archive_size",
                        "dedup_merged",
                        "train_loss_before",
                        "train_loss_after",
                        "pre_eval_loss",
                        "post_eval_loss",
                        "rolled_back",
                        "layer_positions",
                        "ffn_calls",
                    )
                },
                "transfer": op.get("operation"),
                "accepted": op.get("accepted"),
                "source": op.get("source"),
                "destination": op.get("destination"),
                "pre_transfer_prose_nll": op.get("gate_before", {}).get("prose"),
                "worst_domain": worst,
                "worst_delta": deltas.get(worst),
                "dev_seen_n": dev.get("seen", {}).get("n"),
                **{
                    "dev_" + k: dev.get(k, {}).get("correct")
                    for k in ("seen", "compare", "orders", "old", "reading")
                },
            }


def _tables(exams):
    rows, checkpoints = [], []
    questions = None
    for label, exam in exams.items():
        prompts = {
            k: [(a["question"], a["expected"]) for a in v] for k, v in exam["answers"].items()
        }
        if questions is None:
            if {k: len(v) for k, v in prompts.items()} != SIZES:
                raise ValueError("Use the --long exam on every checkpoint")
            questions = prompts
        if prompts != questions or set(prompts) != set(exam["scores"]) or exam["split"] != "test":
            raise ValueError(f"Different test: {label}")
        for task, score in exam["scores"].items():
            answers = exam["answers"][task]
            flags = [a["correct"] for a in answers]
            if len(flags) != score["n"] or sum(flags) != score["correct"]:
                raise ValueError(f"Invalid tally: {label} {task}")
            if task in QUARTETS:
                complete = sum(all(flags[i : i + 4]) for i in range(0, len(flags), 4))
                if score["complete_quartets"] != complete:
                    raise ValueError(f"Invalid quartet tally: {label} {task}")
            fields = (
                "correct",
                "n",
                "answer_nll",
                "complete_quartets",
                "eos",
                "full_forward_disagreements",
                "spec_checks",
                "spec_mismatches",
                *FORMS,
                "chat",
                "explain",
            )
            rows.append(
                {
                    "model": label,
                    "task": task,
                    **{k: score.get(k) for k in fields},
                    "correct_bitmap": "b" + "".join(str(int(v)) for v in flags),
                }
            )
        ru = exam["general_ru"]
        hits = [n for layer in exam.get("qa_ffn_hits", []) for n in layer]
        checkpoints.append(
            {
                "model": label,
                "sha256": exam["checkpoint_sha256"],
                "gsd_targets": exam["prose_targets"],
                "gsd_ppl": math.exp(exam["prose_nll"]),
                "ru_heldout_ppl": ru["heldout"]["ppl"],
                "minimal_pairs": ru["minimal_pairs"]["correct"],
                "qa_silent_ffns": hits.count(0) if hits else None,
                "keyword_hits": round(
                    ru["generation"]["keyword_rate"] * len(ru["generation"]["samples"])
                ),
            }
        )
    return rows, checkpoints


def run(
    base: Path, work: Path, output: Path, compact: Path | None, choice_data: Path | None = None
) -> None:
    runs = {arm: _read(work / f"run-{arm}" / "progress.json") for arm in ARMS}
    verify_pairing(runs)
    weights = {
        "hues0": base / "warm.pt",
        **{f"{k}0": work / k / "warm.pt" for k in ("dense", "narrow")},
    }
    for step in (40, 50):
        for arm in ARMS:
            weights[f"{arm}{step}"] = work / f"run-{arm}" / f"block{step}.pt"
    if compact:
        weights["compact"] = compact
    exams = {}
    for label, path in weights.items():
        exam = _read(work / "exams" / f"{label}.json")
        if (
            exam["checkpoint_sha256"] != checkpoint_digest(path)
            or exam["tokenizer"] != runs["sleep"]["tokenizer"]
        ):
            raise ValueError(f"Wrong checkpoint or BPE: {label}")
        exams[label] = exam
    for arm in ARMS:
        start = "hues0" if arm in ("sleep", "classic") else f"{arm}0"
        initial = exams[start]
        if (
            runs[arm]["warm_sha256"] != initial["checkpoint_sha256"]
            or runs[arm]["warm_steps"] != initial["checkpoint"]["step"]
        ):
            raise ValueError(f"Wrong initial weights: {arm}")
        if arm in ("dense", "narrow"):
            last = _read(work / arm / "control.json")["history"][-1]
            if (
                initial["checkpoint"]["arm"] != arm
                or last["stream_sha256"] != initial["checkpoint"]["stream_sha256"]
                or last["step"] != runs[arm]["warm_steps"]
            ):
                raise ValueError(f"Wrong warm-up metadata: {arm}")
        for step in (40, 50):
            meta = exams[f"{arm}{step}"]["checkpoint"]
            if (
                meta["blocks"] != step
                or meta["arm"] != arm
                or meta["warm_sha256"] != runs[arm]["warm_sha256"]
                or meta["sleep_cycles"] != (step if arm == "sleep" else 0)
            ):
                raise ValueError(f"Wrong exam metadata: {arm} {step}")
    if (
        compact
        and exams["compact"]["checkpoint"]["source_sha256"] != exams["sleep50"]["checkpoint_sha256"]
    ):
        raise ValueError("Compact copy must come from sleep50")
    scores, checkpoints = _tables(exams)
    tables = {
        "controls": list(_warm_controls(base, work)),
        "progress": list(_progress(runs)),
        "exam": scores,
        "checkpoints": checkpoints,
    }
    if choice_data:
        from .long_choice import measure

        tables["choice"] = list(measure(base, choice_data, weights, exams))
    output.mkdir(parents=True, exist_ok=True)
    for stem, rows in tables.items():
        with (output / f"long-{stem}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compact", type=Path)
    parser.add_argument(
        "--choice-data",
        type=Path,
        help="Also measure five-way recognition; directory with both ZIPs",
    )
    args = parser.parse_args()
    run(args.base, args.work, args.out, args.compact, args.choice_data)
