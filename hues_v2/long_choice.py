"""Supplementary five-way recognition probe, separate from free generation.

Score all five continuations per prompt, not a new prompt containing a list.
The supplied topic and the finite answer set make this an easier task. No
predictions or data from this diagnostic feed training or checkpoint selection.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import torch
import torch.nn.functional as F

from .baseline import load_any_checkpoint
from .long_curriculum import make_syllabus
from .long_facts import MATCHED
from .sleep_curriculum import make_course
from .sleep_warmup import answer_mask, card_rows
from .tokenizer import ByteBPETokenizer


@torch.no_grad()
def answer_costs(model, tok, cards):
    """Total negative log probability of each answer including EOS, not per-token CE."""
    model.eval()
    costs = []
    for start in range(0, len(cards), 20):
        rows = card_rows(cards[start : start + 20], tok)
        logits = model(rows[:, :-1])["logits"]
        labels = rows[:, 1:].masked_fill(~answer_mask(rows, tok), -100)
        nll = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        costs.append(nll.sum(dim=1))
    costs = torch.cat(costs)
    if not torch.isfinite(costs).all():
        raise FloatingPointError("Non-finite recognition score")
    return costs


def measure(base, directory, weights, exams):
    torch.set_num_threads(1)
    tok = ByteBPETokenizer.load(base / "hues_v2_tokenizer.json")
    plan = make_syllabus(make_course(directory))
    train = [c for b in plan.blocks[:40] for c in b.lesson]
    choices = {k: sorted({c.answer for c in train if c.kind == k}) for k in MATCHED}
    if any(len(values) != 5 for values in choices.values()):
        raise ValueError("Expected five teaching labels per topic")
    expected = Counter({(k, a): 4 for k, values in choices.items() for a in values})
    for label, path in weights.items():
        if label == "compact" or label.endswith("40"):
            continue  # Only FP32 before lessons and at the fixed endpoint.
        model, meta = load_any_checkpoint(path)
        if meta["tokenizer"] != tok.signature() or model.cfg.vocab_size != tok.vocab_size:
            raise ValueError("Wrong tokenizer for choice probe")
        for task in ("facts", "control", "facts_far", "control_far"):
            probes = [c for c in plan.test[task] if c.kind in choices]
            if len(probes) != 80 or Counter((c.kind, c.answer) for c in probes) != expected:
                raise ValueError("Unbalanced choices")
            variants = [replace(c, answer=a) for c in probes for a in choices[c.kind]]
            winners = answer_costs(model, tok, variants).view(80, 5).argmin(dim=1).tolist()
            correct = [choices[c.kind][i] == c.answer for c, i in zip(probes, winners, strict=True)]
            generated = {
                (a["question"], a["expected"]): a["correct"] for a in exams[label]["answers"][task]
            }
            free = [generated[c.question, c.answer] for c in probes]
            yield {
                "model": label,
                "task": task,
                "n": len(probes),
                "free": sum(free),
                "five_way": sum(correct),
                "free_bitmap": "b" + "".join(str(int(v)) for v in free),
                "five_way_bitmap": "b" + "".join(str(int(v)) for v in correct),
            }
        del model
