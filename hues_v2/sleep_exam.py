"""Cold, archive-free answers from a saved sleep experiment checkpoint."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch

from .baseline import BaselineGPT, load_any_checkpoint
from .benchmark import run_ru_grammar_benchmark
from .model import HuesV2Model
from .sleep_curriculum import checkpoint_digest, make_course
from .sleep_storage import export_q8, load_q8
from .sleep_warmup import prose_nll, prose_windows, score_cards, write_json
from .tokenizer import ByteBPETokenizer


def generate(
    model: HuesV2Model | BaselineGPT,
    tok: ByteBPETokenizer,
    prompt: str,
    speculative: bool = False,
    *,
    limit: int = 12,
) -> list[int]:
    # Only the question. Never provide a gold continuation, archive snippet,
    # chat history, allowed answer list, or a previous question's fast memory.
    inputs = torch.tensor([tok.encode(prompt, add_bos=True)])
    if inputs.size(1) + limit > model.cfg.max_seq_len:
        raise ValueError("Question and response budget exceed the context window")
    options = {}
    if isinstance(model, HuesV2Model):
        options = {"speculative": speculative, "titans_states": None, "update_titans": False}
    tokens, _ = model.generate(
        inputs,
        max_new_tokens=limit,
        temperature=0,
        eos_id=tok.eos_id,
        **options,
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


def examine(model, tok, course, split: str, *, long: bool = False) -> dict:
    """Use free, complete exact-match including EOS as the score of record."""
    model.eval()
    limit = 32 if long else 12
    if long:
        from .long_curriculum import make_syllabus

        plan = make_syllabus(course)
        dev = {**course.dev, **plan.skills_dev, "facts": plan.fact_dev}
        held_out = dev if split == "dev" else plan.test
        rehearsed = plan.rehearsed
    else:
        held_out = course.dev if split == "dev" else course.test
        rehearsed = [c for night in course.nights for c in night]
    groups = dict(held_out)
    if split == "test":
        # Distinguish rote recall on the exact training questions from transfer.
        groups["rehearsed"] = rehearsed
    # Finish free generation for every prompt before even scoring the key.
    predictions = {}
    for task, cards in groups.items():
        predictions[task] = [generate(model, tok, c.prompt, limit=limit) for c in cards]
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
        if isinstance(model, HuesV2Model):
            result["qa_ffn_hits"] = _track_experts(model, stack)
        diagnostics = {task: score_cards(model, tok, cards) for task, cards in held_out.items()}
    if "rehearsed" in groups:
        diagnostics["rehearsed"] = score_cards(model, tok, groups["rehearsed"])
    for task, cards in groups.items():
        metrics, teacher, _ = diagnostics[task]
        predicted = predictions[task]
        gold = [tok.encode(" " + c.answer, add_eos=True) for c in cards]
        for card, reply in zip(cards, gold, strict=True):
            if card.ids(tok) != tok.encode(card.prompt, add_bos=True) + reply or len(reply) > limit:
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
        if long and isinstance(model, HuesV2Model):
            # Fixed check of all generated token IDs (including wrong ones).
            metrics["spec_checks"] = 2
            metrics["spec_mismatches"] = sum(
                generate(model, tok, cards[i].prompt, speculative=True, limit=limit) != predicted[i]
                for i in (0, -1)
            )
        if task in ("reading", "reading_first", "orders", "orders_far", "compare", "compare_far"):
            # Always taking the first value cannot pass a whole quartet.
            metrics["complete_quartets"] = sum(
                all(exact[i : i + 4]) for i in range(0, len(exact), 4)
            )
        else:
            for kind in sorted({c.kind for c in cards}):
                metrics[kind] = sum(
                    ok for c, ok in zip(cards, exact, strict=True) if c.kind == kind
                )
        result["scores"][task] = metrics
        print(task, metrics, flush=True)
    if split == "test":
        result["general_ru"] = run_ru_grammar_benchmark(model, tok)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--tok", type=Path, help="Optional for exported checkpoints with embedded BPE"
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--long", action="store_true", help="50-block curriculum and 32-token answer budget"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--ask", action="append", help="Ask without creating a chat session; repeatable"
    )
    mode.add_argument("--split", choices=["test", "dev"])
    mode.add_argument(
        "--export-half", type=Path, help="Save a compact checkpoint including the tokenizer"
    )
    mode.add_argument(
        "--export-q8", type=Path, help="Pack a Hues checkpoint and BPE in a row-Q8 .pt.gz file"
    )
    args = parser.parse_args()
    if args.split and not (args.out and args.data_dir):
        parser.error("--split requires --out and --data-dir")
    destination = args.export_half or args.export_q8 or (args.out if args.split else None)
    if destination:
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    packed = args.ckpt.name.endswith(".pt.gz")
    if args.export_q8 and packed:
        parser.error("Use an uncompressed source checkpoint for --export-q8")
    model, meta = load_q8(args.ckpt) if packed else load_any_checkpoint(args.ckpt)
    embedded = meta.pop("bpe", None)
    if args.tok is None and embedded is None:
        parser.error("This checkpoint requires a separate --tok")
    tok = ByteBPETokenizer.load(args.tok) if args.tok else ByteBPETokenizer.from_dict(embedded)
    if meta.get("tokenizer") != tok.signature() or model.cfg.vocab_size != tok.vocab_size:
        raise ValueError("Tokenizer does not match the experiment checkpoint")
    if args.export_q8:
        export_q8(args.ckpt, tok, args.export_q8)
        return
    if args.export_half:
        # Storage only. The normal checkpoint loader copies into FP32 tensors.
        meta.update(storage="fp16", bpe=tok.to_dict(), source_sha256=checkpoint_digest(args.ckpt))
        model.half().save_checkpoint(args.export_half, meta)
        return
    if args.ask:
        for question in args.ask:
            ids = generate(
                model, tok, f"<user> {question.strip()} <assistant>", limit=32 if args.long else 12
            )
            print(tok.decode(ids, skip_special=False).strip())
        return
    digest = checkpoint_digest(args.ckpt)
    result = examine(model, tok, make_course(args.data_dir), args.split, long=args.long)
    result["checkpoint"] = meta
    result["checkpoint_sha256"] = digest
    write_json(args.out, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("answers", "scores", "qa_ffn_hits")}
        )
    )


if __name__ == "__main__":
    main()
