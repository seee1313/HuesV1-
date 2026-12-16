"""Small, standalone *storage* copy of a Hues experiment, not int8 inference.

Keep the original model checkpoint format, including any Elastic maps, inside
an explicitly labelled wrapper. Dequantize before the normal FP32 loader.
"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from tempfile import TemporaryFile

import torch

from .model import HuesV2Model
from .sleep_curriculum import checkpoint_digest
from .tokenizer import ByteBPETokenizer

PACKING = "hues-v2-row-q8-v1"


def export_q8(src: Path, tok: ByteBPETokenizer, dst: Path) -> None:
    if not dst.name.endswith(".pt.gz"):
        raise ValueError("Expected a .pt.gz destination")
    payload = torch.load(src, map_location="cpu", weights_only=True)
    if (
        payload.get("format_version") != 2
        or payload["extra_meta"].get("tokenizer") != tok.signature()
        or payload["config"]["vocab_size"] != tok.vocab_size
    ):
        raise ValueError("Expected a Hues checkpoint and matching tokenizer")
    scales = {}
    state = payload["model_state"]
    for key, weight in state.items():
        # Keep small projections, norms, subrouters and bookkeeping intact.
        if not key.endswith(".weight") or weight.ndim != 2 or weight.numel() < 16384:
            continue
        if not torch.isfinite(weight).all():
            raise ValueError("Non-finite checkpoint")
        scale = weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        state[key] = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
        scales[key] = scale
    payload["extra_meta"].update(
        storage=PACKING, source_sha256=checkpoint_digest(src), bpe=tok.to_dict()
    )
    wrapper = {"packing": PACKING, "scales": scales, "checkpoint": payload}
    with dst.open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as stream:
        torch.save(wrapper, stream)


def load_q8(src: Path) -> tuple[HuesV2Model, dict]:
    with gzip.open(src, "rb") as stream:
        wrapper = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=True)
    if wrapper.get("packing") != PACKING:
        raise ValueError("Not a Hues row-Q8 export")
    payload = wrapper["checkpoint"]
    state = payload["model_state"]
    scales = wrapper["scales"]
    if set(scales) != {key for key, weight in state.items() if weight.dtype == torch.int8}:
        raise ValueError("Missing or extra row scales")
    for key, scale in scales.items():
        weight = state[key]
        if (
            weight.ndim != 2
            or scale.shape != (len(weight), 1)
            or not (scale > 0).all()
            or not torch.isfinite(scale).all()
        ):
            raise ValueError("Invalid row scale")
        state[key] = weight.float() * scale
    # Reuse strict structural checks and physical FFN bank reconstruction.
    with TemporaryFile() as stream:
        torch.save(payload, stream)
        stream.seek(0)
        return HuesV2Model.load_checkpoint(stream)
