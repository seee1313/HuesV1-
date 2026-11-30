"""Core neural network primitives for HuesV2 (RMSNorm, RoPE, GQA, SwiGLU, Ouro block)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_F_RMS_NORM = hasattr(F, "rms_norm")


def _detect_sdpa_enable_gqa() -> bool:
    try:
        q = torch.empty(1, 2, 1, 2)
        k = torch.empty(1, 1, 1, 2)
        v = torch.empty(1, 1, 1, 2)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except (TypeError, RuntimeError):
        return False


_SDPA_HAS_ENABLE_GQA = _detect_sdpa_enable_gqa()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_F_RMS_NORM:
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (self.dim,), w, self.eps)
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) with dynamic sequence extension."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=self.inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        if seq_len <= self.max_seq_cached and self.cos_cached.device == device:
            return
        self.max_seq_cached = max(seq_len, self.max_seq_cached)
        t = torch.arange(self.max_seq_cached, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def forward(
        self, seq_len: int, offset: int = 0, device: torch.device | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.inv_freq.device
        need = offset + seq_len
        if need > self.max_seq_cached or self.cos_cached.device != dev:
            self._build_cache(need, dev)
        return (
            self.cos_cached[offset:need],
            self.sin_cached[offset:need],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: [B, H, T, D], k: [B, H_kv, T, D], cos/sin: [T, D]
    cos_u = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin_u = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_rot = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_rot = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    def __init__(self, dim: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, d_ff, bias=False)
        self.w_up = nn.Linear(dim, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, dim, bias=False)
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.015)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class GroupedQueryAttention(nn.Module):
    """Causal Grouped-Query Attention with RoPE and multi-token KV-cache support."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("Invalid head configuration for GQA")
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.rope = RotaryEmbedding(
            self.head_dim, max_seq_len=max_seq_len, theta=rope_theta
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, t_new, _ = x.shape
        q = self.q_proj(x).view(bsz, t_new, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(x)
            .view(bsz, t_new, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(bsz, t_new, self.n_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        seq_offset = past_kv[0].shape[2] if past_kv is not None else 0
        cos, sin = self.rope(t_new, offset=seq_offset, device=x.device)
        q, k = apply_rope(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        new_cache = (k, v) if use_cache else None

        t_total = k.shape[2]
        use_gqa_arg = self.n_rep > 1 and _SDPA_HAS_ENABLE_GQA
        if self.n_rep > 1 and not _SDPA_HAS_ENABLE_GQA:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn = k
            v_attn = v

        if key_padding_mask is None and (t_new == 1 or past_kv is None):
            if use_gqa_arg:
                out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, is_causal=(t_new > 1), enable_gqa=True
                )
            else:
                out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, is_causal=(t_new > 1)
                )
        else:
            attn_mask: torch.Tensor | None = None
            if t_new > 1:
                q_pos = torch.arange(
                    seq_offset, seq_offset + t_new, device=x.device
                ).unsqueeze(1)
                k_pos = torch.arange(0, t_total, device=x.device).unsqueeze(0)
                attn_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            if key_padding_mask is not None:
                # key_padding_mask: [B, t_total] where True = valid token, False = pad
                km = key_padding_mask[:, None, None, :].bool()
                if attn_mask is not None:
                    attn_mask = attn_mask & km
                else:
                    attn_mask = km.expand(bsz, 1, t_new, t_total)
                has_any = attn_mask.any(dim=-1, keepdim=True)
                if not bool(has_any.all()):
                    attn_mask = torch.where(
                        has_any, attn_mask, torch.ones_like(attn_mask)
                    )

            if use_gqa_arg:
                out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask, enable_gqa=True
                )
            else:
                out = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask
                )

        out = out.transpose(1, 2).contiguous().view(bsz, t_new, self.dim)
        return self.o_proj(out), new_cache


class OuroTransformerBlock(nn.Module):
    """Transformer block using Ouro pre+post sublayer normalization with unnormalized residual stream."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.attn_in_norm = RMSNorm(dim, eps=norm_eps)
        self.attn = GroupedQueryAttention(
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
        )
        self.attn_out_norm = RMSNorm(dim, eps=norm_eps)

        self.ffn_in_norm = RMSNorm(dim, eps=norm_eps)
        self.ffn = SwiGLU(dim, d_ff)
        self.ffn_out_norm = RMSNorm(dim, eps=norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, new_kv = self.attn(
            self.attn_in_norm(x),
            past_kv=past_kv,
            use_cache=use_cache,
            key_padding_mask=key_padding_mask,
        )
        x = x + self.attn_out_norm(attn_out)
        ffn_out = self.ffn(self.ffn_in_norm(x))
        x = x + self.ffn_out_norm(ffn_out)
        return x, new_kv
