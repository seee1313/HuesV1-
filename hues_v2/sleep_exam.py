"""Cold, archive-free answers from a saved sleep experiment checkpoint."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch

from .benchmark import run_ru_grammar_benchmark
from .model import HuesV2Model
from .sleep_curriculum import checkpoint_digest, make_course
from .sleep_warmup import prose_nll, prose_windows, score_cards, write_json
from .tokenizer import ByteBPETokenizer


def generate(
    model: HuesV2Model, tok: ByteBPETokenizer, prompt: str, speculative: bool = False
) -> list[int]:
    # Only the question. Never provide a gold continuation, archive snippet,
    # chat history, allowed answer list, or a previous question's fast memory.
    inputs = torch.tensor([tok.encode(prompt, add_bos=True)])
    tokens, _ = model.generate(
        inputs,
        max_new_tokens=12,
        temperature=0,
        eos_id=tok.eos_id,
        speculative=speculative,
        titans_states=None,
        update_titans=False,
    )
    return tokens[0, inputs.size(1) :].tolist()


def _track_experts(model, stack):
    counts = []
    for layer in model.cortex.layers:
        bank = [0] * len(layer.moe.experts)
        counts.append(bank)
        for i, expert in enumerate(layer.moe.experts):

            def record(_, inputs, hits=bank, index=i):
                hits[index] += len(inputs[0])

            stack.enter_context(expert.register_forward_pre_hook(record))
    return counts


def examine(model, tok, course, split: str) -> dict:
    """Use free, complete exact-match including EOS as the score of record."""
    model.eval()
    held_out = course.dev if split == "dev" else course.test
    groups = dict(held_out)
    if split == "test":
        # Distinguish rote recall on the exact training questions from transfer.
        groups["rehearsed"] = [c for night in course.nights for c in night]
    # Finish free generation for every prompt before even scoring the key.
    predictions = {}
    for task, cards in groups.items():
        predictions[task] = [generate(model, tok, c.prompt) for c in cards]
        print(f"Generated {task}: {len(cards)}", flush=True)
    rows = prose_windows(course.prose[split], tok)
    if split == "dev":
        rows = rows[:32]
    result = {
        "split": split,
        "tokenizer": tok.signature(),
        "prose_targets": rows[:, 1:].numel(),
        "prose_nll": prose_nll(model, rows),
        "scores": {},
        "answers": {},
    }
    # Count physical FFN hits only on a single unpadded reference pass over
    # held-out QA. The diagnostic and the generation runs remain separate.
    with ExitStack() as stack:
        result["qa_ffn_hits"] = _track_experts(model, stack)
        diagnostics = {task: score_cards(model, tok, cards) for task, cards in held_out.items()}
    if "rehearsed" in groups:
        diagnostics["rehearsed"] = score_cards(model, tok, groups["rehearsed"])
    for task, cards in groups.items():
        metrics, teacher, _ = diagnostics[task]
        predicted = predictions[task]
        gold = [tok.encode(" " + c.answer, add_eos=True) for c in cards]
        for card, reply in zip(cards, gold, strict=True):
            if card.ids(tok) != tok.encode(card.prompt, add_bos=True) + reply or len(reply) > 12:
                raise ValueError("Inconsistent tokenization or answer exceeds generation budget")
        exact = [a == b for a, b in zip(predicted, gold, strict=True)]
        result["answers"][task] = [
            {
                "question": c.question,
                "expected": c.answer,
                "got": tok.decode(ids, skip_special=False),
                "correct": ok,
            }
            for c, ids, ok in zip(cards, predicted, exact, strict=True)
        ]
        metrics.update(
            correct=sum(exact),
            full_forward_disagreements=sum(a != b for a, b in zip(exact, teacher, strict=True)),
            eos=sum(ids[-1] == tok.eos_id for ids in predicted),
        )
        if task in ("reading", "reading_first"):
            # All four answers must change properly when either the queried
            # city or the assignment changes; always taking the first gives 0.
            metrics["complete_quartets"] = sum(all(exact[i : i + 4]) for i in range(0, len(exact), 4))
        else:
            for kind in sorted({c.kind for c in cards}):
                metrics[kind] = sum(ok for c, ok in zip(cards, exact, strict=True) if c.kind == kind)
        result["scores"][task] = metrics
        print(task, metrics, flush=True)
    if split == "test":
        result["general_ru"] = run_ru_grammar_benchmark(model, tok)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tok", type=Path, help="Optional for exported checkpoints with embedded BPE")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ask", action="append", help="Ask without creating a chat session; repeatable")
    mode.add_argument("--split", choices=["test", "dev"])
    mode.add_argument(
        "--export-half", type=Path, help="Save a compact checkpoint including the tokenizer"
    )
    args = parser.parse_args()
    if args.split and not (args.out and args.data_dir):
        parser.error("--split requires --out and --data-dir")
    destination = args.export_half or (args.out if args.split else None)
    if destination:
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model, meta = HuesV2Model.load_checkpoint(args.ckpt)
    embedded = meta.pop("bpe", None)
    if args.tok is None and embedded is None:
        parser.error("This checkpoint requires a separate --tok")
    tok = ByteBPETokenizer.load(args.tok) if args.tok else ByteBPETokenizer.from_dict(embedded)
    if meta.get("tokenizer") != tok.signature() or model.cfg.vocab_size != tok.vocab_size:
        raise ValueError("Tokenizer does not match the experiment checkpoint")
    if args.export_half:
        # Storage only. The normal checkpoint loader copies into FP32 tensors.
        meta.update(storage="fp16", bpe=tok.to_dict(), source_sha256=checkpoint_digest(args.ckpt))
        model.half().save_checkpoint(args.export_half, meta)
        return
    if args.ask:
        for question in args.ask:
            ids = generate(model, tok, f"<user> {question.strip()} <assistant>")
            print(tok.decode(ids, skip_special=False).strip())
        return
    digest = checkpoint_digest(args.ckpt)
    result = examine(model, tok, make_course(args.data_dir), args.split)
    result["checkpoint"] = meta
    result["checkpoint_sha256"] = digest
    write_json(args.out, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("answers", "scores", "qa_ffn_hits")}))


if __name__ == "__main__":
    main()
