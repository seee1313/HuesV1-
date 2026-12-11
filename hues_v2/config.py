"""Configuration presets and validation for HuesV2."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass
class HuesV2Config:
    # Tokenizer & shared factorized embedding
    vocab_size: int = 32768
    d_emb: int = 512
    max_seq_len: int = 2048

    # Part 1: Associative & Tag-Guided Brainstem (NO text vocab softmax)
    d_stem: int = 512
    stem_heads: int = 8
    stem_kv_heads: int = 2
    stem_d_ff: int = 1536
    stem_prelude_layers: int = 2
    stem_core_layers: int = 4
    stem_coda_layers: int = 2
    stem_max_loops: int = 4
    stem_bptt_loops: int = 2
    num_tags: int = 64
    latent_cot_steps: int = 4
    mor_exit_threshold: float = 0.85

    # Part 2: Cortex (sparse MoE + Engram + Titans LTM + Cortex MTP)
    d_cortex: int = 768
    cortex_layers: int = 12
    cortex_heads: int = 12
    cortex_kv_heads: int = 2
    cortex_shared_d_ff: int = 1024
    cortex_n_experts: int = 22
    cortex_expert_d_ff: int = 512
    cortex_top_k: int = 2
    cortex_mtp_steps: int = 2
    moe_bias_lr: float = 1e-3
    tag_prior_scale: float = 0.5

    # HuesV2.1 routing. "topk_softmax" = HuesV2.0 (fixed k experts per token, bit-for-bit
    # compatible with pre-2.1 checkpoints). "sigmoid_threshold" = HuesV2.1 "фейсконтроль":
    # every expert admits a token on its own sigmoid against its own threshold b_e, so the
    # number of active experts per token follows the data.
    moe_routing: str = "topk_softmax"
    # Average number of experts that should execute per token in threshold mode. Only used
    # to calibrate the initial thresholds (`b_e = -logit(target / n_experts)`) and for the
    # FLOPs report; afterwards the per-expert controller owns `b_e`.
    moe_target_experts: float = 1.5
    # Hard ceiling per token in threshold mode: bounds pathological rows only.
    moe_gate_k_max: int = 4
    # The controller never lets an expert fall below this admission rate (anti-death) or
    # above `1 - 1e-3`.
    moe_min_admit_rate: float = 0.02
    # Controller gain for the threshold router (`b_e += gain * (load_e - target)`), in logit
    # units per optimizer step, applied to the smoothed admission rate. Measured on
    # `bench_routing --preset small`: 1e-3 (DeepSeek's value, tuned for million-token batches)
    # cannot track a router that is specialising - the model runs at 2-3x the requested expert
    # count; 0.3 tracks it (1.42 measured vs 1.5 requested); >=0.5 over-corrects. Separate
    # from `moe_bias_lr` so the top-k default stays bit-for-bit what HuesV2.0 shipped.
    moe_gate_bias_lr: float = 0.3
    # Mixing weights over the admitted experts: forward is `softmax(z)` restricted to the
    # admitted set (same numbers as before), backward treats the normaliser as a constant.
    # Forward-identical, so it only changes what the router learns - plain masked softmax
    # saturates at w=1 for single-expert tokens and teaches the router nothing there.
    moe_gate_st_weight: bool = True
    # Admit the best-scoring expert for tokens no threshold admits. Costs ~0.2 experts/token
    # and removes the ~25% of tokens that otherwise run with the shared expert only.
    moe_gate_cover_floor: bool = False
    # Per-token difficulty head: `b_eff_e = b_e - scale * tanh(g(x_t))`. Raises the expert count
    # on hard tokens ("консилиум") and lowers it on easy ones, while the `b_e` controller keeps
    # the *average* budget at `moe_target_experts`. The head is zero-initialised, so a checkpoint
    # trained without it routes exactly as before.
    moe_gate_difficulty: bool = False
    moe_difficulty_scale: float = 2.0
    # HuesV2.2 nucleus routing (`moe_routing="top_p"`): keep experts until their cumulative
    # router mass reaches `moe_top_p` ("Harder Task Needs More Experts", ACL 2024).
    moe_top_p: float = 0.4
    # "Dynamic loss" of the same paper: penalise a flat router so extra experts cannot be
    # bought by being uniformly unsure. Coefficient on the normalised entropy.
    moe_dynamic_loss_weight: float = 0.0
    # MoxE-style auxiliary difficulty loss: MSE(d_t, normalized router entropy). Trains the
    # difficulty head without ever routing gradient through the admission mask.
    moe_difficulty_loss_weight: float = 0.05

    # Conditional Memory (Engram)
    engram_layers: tuple[int, ...] = (2, 7)
    engram_slots: int = 98304
    engram_dim: int = 256
    engram_conv_kernel: int = 4

    # Test-Time Neural Memory (Titans LTM)
    titans_layers: tuple[int, ...] = (4, 9)
    titans_dim: int = 512
    titans_ff: int = 1024
    titans_base_lr: float = 0.05
    titans_momentum: float = 0.75
    titans_forget: float = 0.02

    # Numerics
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    # Runtime / Memory optimizations (preserve checkpoint state_dict compatibility)
    engram_sparse: bool = True
    use_grad_checkpoint: bool = False
    # Tokens per chunk when projecting the final [B*T, vocab] logits during training.
    # Keeps the biggest single activation (32K-vocab logits + their backward buffer) small,
    # which is what previously forced batch_size=1..2 on a 15GB T4.
    loss_chunk_tokens: int = 512

    def __post_init__(self) -> None:
        self.engram_layers = tuple(self.engram_layers)
        self.titans_layers = tuple(self.titans_layers)

        if self.vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 for byte-level BPE")
        if self.num_tags < 16:
            raise ValueError("num_tags must be >= 16 to cover core anchor tags")
        if self.d_stem % self.stem_heads != 0:
            raise ValueError("d_stem must be divisible by stem_heads")
        if self.stem_heads % self.stem_kv_heads != 0:
            raise ValueError("stem_heads must be divisible by stem_kv_heads")
        if self.d_cortex % self.cortex_heads != 0:
            raise ValueError("d_cortex must be divisible by cortex_heads")
        if self.cortex_heads % self.cortex_kv_heads != 0:
            raise ValueError("cortex_heads must be divisible by cortex_kv_heads")
        if self.cortex_top_k < 1 or self.cortex_top_k > self.cortex_n_experts:
            raise ValueError("cortex_top_k must satisfy 1 <= top_k <= cortex_n_experts")
        if self.moe_routing not in ("topk_softmax", "sigmoid_threshold", "top_p"):
            raise ValueError(
                "moe_routing must be 'topk_softmax' (2.0), 'sigmoid_threshold' (2.1) "
                "or 'top_p' (2.2)"
            )
        if not 0.0 < self.moe_top_p <= 1.0:
            raise ValueError("moe_top_p must be in (0, 1]")
        if not 1.0 <= self.moe_target_experts <= float(self.cortex_n_experts):
            raise ValueError("moe_target_experts must be within [1, cortex_n_experts]")
        if not 1 <= self.moe_gate_k_max <= self.cortex_n_experts:
            raise ValueError("moe_gate_k_max must be within [1, cortex_n_experts]")
        if self.stem_max_loops < 1:
            raise ValueError("stem_max_loops must be >= 1")
        for idx in self.engram_layers:
            if not 0 <= idx < self.cortex_layers:
                raise ValueError(f"engram layer index {idx} out of range")
        for idx in self.titans_layers:
            if not 0 <= idx < self.cortex_layers:
                raise ValueError(f"titans layer index {idx} out of range")

    @classmethod
    def prototype_500m(cls) -> "HuesV2Config":
        """Target ~511M architecture for Ryzen 5 7430U + 16GB DDR4."""
        return cls()

    @classmethod
    def small_30m(cls) -> "HuesV2Config":
        """~30M realistic validation preset for rapid CPU pretraining experiments."""
        return cls(
            vocab_size=8192,
            d_emb=256,
            max_seq_len=512,
            d_stem=256,
            stem_heads=4,
            stem_kv_heads=2,
            stem_d_ff=640,
            stem_prelude_layers=1,
            stem_core_layers=2,
            stem_coda_layers=1,
            stem_max_loops=3,
            stem_bptt_loops=2,
            num_tags=64,
            latent_cot_steps=3,
            d_cortex=384,
            cortex_layers=6,
            cortex_heads=6,
            cortex_kv_heads=2,
            cortex_shared_d_ff=512,
            cortex_n_experts=12,
            cortex_expert_d_ff=256,
            cortex_top_k=2,
            cortex_mtp_steps=2,
            engram_layers=(1, 4),
            engram_slots=16384,
            engram_dim=128,
            engram_conv_kernel=4,
            titans_layers=(3,),
            titans_dim=192,
            titans_ff=384,
        )

    @classmethod
    def scale_1b(cls) -> "HuesV2Config":
        """Scaled ~1.3B configuration keeping active compute bounded."""
        return cls(
            d_cortex=896,
            cortex_layers=16,
            cortex_heads=14,
            cortex_kv_heads=2,
            cortex_shared_d_ff=1280,
            cortex_n_experts=48,
            cortex_expert_d_ff=512,
            engram_layers=(3, 8, 13),
            engram_slots=163840,
            engram_dim=256,
            titans_layers=(5, 11),
        )

    @classmethod
    def tiny_debug(cls) -> "HuesV2Config":
        """Fast ~1M-3M configuration for unit tests and quick smoke checks."""
        return cls(
            vocab_size=512,
            d_emb=64,
            max_seq_len=128,
            d_stem=64,
            stem_heads=4,
            stem_kv_heads=2,
            stem_d_ff=128,
            stem_prelude_layers=1,
            stem_core_layers=2,
            stem_coda_layers=1,
            stem_max_loops=3,
            stem_bptt_loops=2,
            num_tags=32,
            latent_cot_steps=2,
            d_cortex=96,
            cortex_layers=3,
            cortex_heads=4,
            cortex_kv_heads=2,
            cortex_shared_d_ff=128,
            cortex_n_experts=6,
            cortex_expert_d_ff=96,
            cortex_top_k=2,
            cortex_mtp_steps=2,
            engram_layers=(1,),
            engram_slots=512,
            engram_dim=32,
            engram_conv_kernel=3,
            titans_layers=(2,),
            titans_dim=48,
            titans_ff=96,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["engram_layers"] = list(self.engram_layers)
        data["titans_layers"] = list(self.titans_layers)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HuesV2Config":
        # Tolerate configs written by an older build (extra/renamed fields) so that old
        # checkpoints keep loading: only known dataclass fields are forwarded.
        clean = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "engram_layers" in clean:
            clean["engram_layers"] = tuple(clean["engram_layers"])
        if "titans_layers" in clean:
            clean["titans_layers"] = tuple(clean["titans_layers"])
        return cls(**clean)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "HuesV2Config":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
