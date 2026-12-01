"""Standard Llama-style dense Transformer baseline for fair A/B benchmarking against HuesV2."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HuesV2Config
from .cortex import apply_decoding_penalties
from .layers import GroupedQueryAttention, RMSNorm, SwiGLU


@dataclass
class BaselineConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 9
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 1024
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    use_grad_checkpoint: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BaselineConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_hues_config(
        cls,
        hues_cfg: HuesV2Config,
        match: str = "active",
    ) -> "BaselineConfig":
        """
        Construct a dense Llama-style baseline whose parameter count matches
        either HuesV2 active compute parameters ('active') or total parameters ('total').
        """
        from .model import HuesV2Model

        with torch.device("meta"):
            h_model = HuesV2Model(hues_cfg)
        rep = h_model.parameter_report()
        target_params = (
            int(rep["total"]) if match == "total" else int(rep["active_stem_plus_cortex"])
        )

        d_model = hues_cfg.d_cortex
        n_heads = hues_cfg.cortex_heads
        n_kv_heads = hues_cfg.cortex_kv_heads
        raw_ff = max(64, int(round(d_model * 8.0 / 3.0)))
        d_ff = max(64, ((raw_ff + 31) // 32) * 32)

        emb_params = hues_cfg.vocab_size * d_model
        kv_dim = (d_model // n_heads) * n_kv_heads
        per_layer = (
            2 * d_model * d_model
            + 2 * d_model * kv_dim
            + 3 * d_model * d_ff
            + 2 * d_model
        )
        rem = max(per_layer, target_params - emb_params - d_model)
        n_layers = max(2, round(rem / max(1, per_layer)))
        return cls(
            vocab_size=hues_cfg.vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_ff=d_ff,
            max_seq_len=hues_cfg.max_seq_len,
            rope_theta=hues_cfg.rope_theta,
            norm_eps=hues_cfg.norm_eps,
            use_grad_checkpoint=hues_cfg.use_grad_checkpoint,
        )


class BaselineBlock(nn.Module):
    """Standard Pre-Norm Llama-style Transformer block (RMSNorm + GQA-RoPE + SwiGLU)."""

    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(
            dim=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            max_seq_len=cfg.max_seq_len,
            rope_theta=cfg.rope_theta,
        )
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_kv = self.attn(
            self.attn_norm(x),
            past_kv=past_kv,
            use_cache=use_cache,
            key_padding_mask=key_padding_mask,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


class BaselineGPT(nn.Module):
    """Dense Llama-style causal LM sharing the exact same ByteBPETokenizer and SDPA kernels."""

    def __init__(self, cfg: BaselineConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(
            [BaselineBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.out_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        pad_id: int = 0,
        past_kvs: list | None = None,
        use_cache: bool = False,
    ) -> dict:
        x = self.embed(input_ids)
        key_padding_mask = (
            (input_ids != pad_id)
            if (past_kvs is None and (input_ids == pad_id).any())
            else None
        )

        can_ckpt = (
            self.cfg.use_grad_checkpoint
            and self.training
            and not use_cache
            and torch.is_grad_enabled()
        )
        next_kvs = [] if use_cache else None
        for idx, layer in enumerate(self.layers):
            pkv = past_kvs[idx] if past_kvs is not None else None
            if can_ckpt:
                def _run_blk(
                    h_in: torch.Tensor,
                    _blk: BaselineBlock = layer,
                ) -> torch.Tensor:
                    h_out, _ = _blk(
                        h_in,
                        past_kv=None,
                        use_cache=False,
                        key_padding_mask=key_padding_mask,
                    )
                    return h_out

                x = torch.utils.checkpoint.checkpoint(_run_blk, x, use_reentrant=False)
                nkv = None
            else:
                x, nkv = layer(
                    x,
                    past_kv=pkv,
                    use_cache=use_cache,
                    key_padding_mask=key_padding_mask,
                )
            if use_cache and next_kvs is not None:
                next_kvs.append(nkv)

        h = self.out_norm(x)
        logits = F.linear(h, self.embed.weight)
        out: dict = {
            "logits": logits,
            "hidden": h,
            "kv_caches": next_kvs,
            "router_entropy": 0.0,
        }
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=pad_id,
            )
            out["loss"] = loss
            out["cortex_loss"] = loss
        return out

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
        eos_id: int | None = 2,
        return_info: bool = False,
    ):
        if prompt_ids.shape[0] != 1:
            raise ValueError("generate() expects batch_size=1")
        was_training = self.training
        self.eval()
        try:
            out = self.forward(prompt_ids, use_cache=True)
            kv_caches = out["kv_caches"]
            token_counts: dict[int, int] = {}
            history: list[int] = [int(t) for t in prompt_ids[0].tolist()]
            for tid in history[-64:]:
                token_counts[tid] = token_counts.get(tid, 0) + 1

            all_tokens = prompt_ids
            logits = out["logits"][:, -1, :]
            for _ in range(max_new_tokens):
                penalized = apply_decoding_penalties(
                    logits,
                    token_counts=token_counts,
                    history=history,
                    repetition_penalty=repetition_penalty,
                    frequency_penalty=frequency_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )
                if temperature <= 0.0:
                    nxt = int(torch.argmax(penalized, dim=-1).item())
                else:
                    scaled = penalized / temperature
                    if 0 < top_k < scaled.shape[-1]:
                        vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                        scaled = scaled.masked_fill(scaled < vals[:, -1:], float("-inf"))
                    nxt = int(torch.multinomial(F.softmax(scaled.float(), dim=-1), 1).item())

                history.append(nxt)
                token_counts[nxt] = token_counts.get(nxt, 0) + 1
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=prompt_ids.device)
                all_tokens = torch.cat((all_tokens, nxt_t), dim=1)
                if eos_id is not None and nxt == eos_id:
                    break
                step_out = self.forward(nxt_t, past_kvs=kv_caches, use_cache=True)
                kv_caches = step_out["kv_caches"]
                logits = step_out["logits"][:, -1, :]

            info = {"top_tags": [], "loops_used": 0, "spec_accepted": 0, "spec_drafted": 0}
            return (all_tokens, None, info) if return_info else (all_tokens, None)
        finally:
            if was_training:
                self.train()

    def parameter_report(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = sum(p.numel() for p in self.embed.parameters())
        return {
            "total": total,
            "embed": emb,
            "active_stem_plus_cortex": total,
            "active_cortex_step": total,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        extra_meta: dict | None = None,
        optimizer_state: dict | None = None,
        scaler_state: dict | None = None,
        optimizer_type: str = "apollo",
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch": "baseline_gpt",
            "format_version": 1,
            "config": self.cfg.to_dict(),
            "model_state": self.state_dict(),
            "extra_meta": extra_meta or {},
        }
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

        if optimizer_state is not None:
            opt_payload: dict = {
                "optimizer_type": optimizer_type,
                "train_step": (extra_meta or {}).get("train_step", 0),
                "optimizer_state": optimizer_state,
            }
            if scaler_state is not None:
                opt_payload["scaler_state"] = scaler_state
            opt_path = Path(f"{path}.opt.pt")
            opt_tmp = opt_path.with_suffix(opt_path.suffix + ".tmp")
            torch.save(opt_payload, opt_tmp)
            os.replace(opt_tmp, opt_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["BaselineGPT", dict]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict) or payload.get("arch") != "baseline_gpt":
            raise ValueError("Invalid BaselineGPT checkpoint")
        cfg = BaselineConfig.from_dict(payload["config"])
        model = cls(cfg).to(map_location)
        model.load_state_dict(payload["model_state"], strict=True)
        return model, payload.get("extra_meta", {})


def load_any_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
):
    """Load either a HuesV2Model or BaselineGPT checkpoint transparently."""
    from .model import HuesV2Model

    payload = torch.load(path, map_location=map_location, weights_only=True)
    if isinstance(payload, dict) and payload.get("arch") == "baseline_gpt":
        cfg = BaselineConfig.from_dict(payload["config"])
        model = BaselineGPT(cfg).to(map_location)
        model.load_state_dict(payload["model_state"], strict=True)
        return model, payload.get("extra_meta", {})
    return HuesV2Model.load_checkpoint(path, map_location=map_location)
