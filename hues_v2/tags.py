"""Interpretable Brainstem intent/domain tags and automatic anchor tag extraction."""

from __future__ import annotations

import re

try:
    import torch
except ModuleNotFoundError:  # Tag inference remains usable in data-preparation-only installs.
    torch = None


CORE_TAGS: tuple[str, ...] = (
    "#rust",
    "#huesos",
    "#russian",
    "#english",
    "#code",
    "#docs",
    "#math",
    "#explain",
    "#debug",
    "#fact_recall",
    "#dialogue",
    "#system",
    "#memory",
    "#hardware",
    "#question",
    "#command",
)

TAG_TO_ID: dict[str, int] = {tag: i for i, tag in enumerate(CORE_TAGS)}

_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CODE_HINT_RE = re.compile(
    r"\b(fn|pub|struct|impl|enum|trait|let|match|def|class|return|import|crate)\b|->|=>|::|\{\}"
)


def tag_name(tag_id: int) -> str:
    if 0 <= tag_id < len(CORE_TAGS):
        return CORE_TAGS[tag_id]
    return f"#latent_{tag_id:02d}"


def infer_tags_from_text(
    text: str,
    rel_path: str = "",
    kind: str = "",
) -> list[int]:
    """Infer anchor tag IDs (0..15) for weakly-supervised Brainstem tag grounding."""
    lower = text.lower()
    rel_l = rel_path.lower()
    active: set[int] = set()

    if kind == "rust" or rel_l.endswith(".rs") or "rust" in lower or "cargo" in lower:
        active.add(TAG_TO_ID["#rust"])
        active.add(TAG_TO_ID["#code"])
    if kind == "markdown" or rel_l.endswith(".md") or rel_l.startswith("docs/"):
        active.add(TAG_TO_ID["#docs"])
    if (
        "huesos" in lower
        or "hxfs" in lower
        or "uacpi" in lower
        or "huesos" in rel_l
        or rel_l.startswith("crates/")
    ):
        active.add(TAG_TO_ID["#huesos"])
        active.add(TAG_TO_ID["#system"])
    if _CYRILLIC_RE.search(text):
        active.add(TAG_TO_ID["#russian"])
    if _LATIN_RE.search(text):
        active.add(TAG_TO_ID["#english"])
    if _CODE_HINT_RE.search(text):
        active.add(TAG_TO_ID["#code"])
    if "?" in text or lower.startswith(("что ", "как ", "почему ", "зачем ", "what ", "how ", "why ")):
        active.add(TAG_TO_ID["#question"])
        active.add(TAG_TO_ID["#fact_recall"])
    if any(w in lower for w in ("объясни", "расскажи", "explain", "describe", "архитектур")):
        active.add(TAG_TO_ID["#explain"])
    if any(w in lower for w in ("баг", "ошибка", "panic", "error", "debug", "fix", "не работает")):
        active.add(TAG_TO_ID["#debug"])
    if any(w in lower for w in ("память", "ram", "ddr4", "l3", "кэш", "ryzen", "cpu", "gpu", "iommu", "pci", "nvme")):
        active.add(TAG_TO_ID["#hardware"])
        active.add(TAG_TO_ID["#memory"])
    if any(w in lower for w in ("привет", "бро", "<user>", "<assistant>")):
        active.add(TAG_TO_ID["#dialogue"])
    if any(w in lower for w in ("считай", "формула", "параметр", "размер", "байт", "entropy", "loss")):
        active.add(TAG_TO_ID["#math"])

    return sorted(active)


def tags_to_multihot(
    tag_ids: list[int],
    num_tags: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required to create tag tensors")
    vec = torch.zeros(num_tags, dtype=torch.float32, device=device)
    for tid in tag_ids:
        if 0 <= tid < num_tags:
            vec[tid] = 1.0
    return vec


def format_top_tags(
    tag_probs: torch.Tensor,
    top_k: int = 5,
    threshold: float = 0.35,
    anchor_only: bool = False,
) -> list[tuple[str, float]]:
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required to format tensor tag probabilities")
    probs = tag_probs.detach().float().flatten()
    if anchor_only:
        probs = probs[: len(CORE_TAGS)]
    vals, idxs = torch.topk(probs, k=min(top_k, probs.numel()))
    out: list[tuple[str, float]] = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        if v >= threshold or not out:
            out.append((tag_name(int(i)), float(v)))
    return out
