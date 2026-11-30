"""Engram Conditional Memory: O(1) N-gram lookup with context-aware gating."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm


class EngramMemory(nn.Module):
    """
    DeepSeek-Engram style conditional memory module.
    Retrieves static 2-gram and 3-gram embeddings in O(1) via deterministic hashing
    and filters hash collisions using a context-dependent dot-product gate.
    """

    def __init__(
        self,
        d_model: int,
        num_slots: int = 98304,
        d_engram: int = 256,
        conv_kernel: int = 4,
        norm_eps: float = 1e-6,
        seed_offset: int = 0,
        sparse: bool = False,
    ) -> None:
        super().__init__()
        if num_slots < 16:
            raise ValueError("num_slots must be >= 16")
        self.d_model = d_model
        self.num_slots = num_slots
        self.d_engram = d_engram
        self.seed_offset = seed_offset
        self.sparse = sparse

        self.table_2gram = nn.Embedding(num_slots, d_engram, sparse=sparse)
        self.table_3gram = nn.Embedding(num_slots, d_engram, sparse=sparse)
        nn.init.normal_(self.table_2gram.weight, std=0.02)
        nn.init.normal_(self.table_3gram.weight, std=0.02)

        # Optional secondary expansion tables added during Phase 3 growth
        # so base N-gram hash mappings are never invalidated.
        self.overflow_2gram: nn.Embedding | None = None
        self.overflow_3gram: nn.Embedding | None = None
        self.overflow_slots: int = 0

        self.key_proj = nn.Linear(d_engram * 2, d_model, bias=False)
        self.val_proj = nn.Linear(d_engram * 2, d_model, bias=False)
        self.key_norm = RMSNorm(d_model, eps=norm_eps)
        self.hidden_norm = RMSNorm(d_model, eps=norm_eps)

        self.conv_kernel = max(1, conv_kernel)
        if self.conv_kernel > 1:
            self.causal_conv = nn.Conv1d(
                d_model,
                d_model,
                kernel_size=self.conv_kernel,
                groups=d_model,
                bias=False,
            )
            nn.init.zeros_(self.causal_conv.weight)
        else:
            self.causal_conv = None

    def _compute_ngram_hashes(
        self,
        token_ids: torch.Tensor,
        prev_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute deterministic 2-gram and 3-gram indices for token_ids [B, T].
        prev_tokens (optional [B, >=2]) supplies trailing context during cached decode.
        """
        bsz, seq_len = token_ids.shape
        device = token_ids.device
        ids = token_ids.long()

        if prev_tokens is not None and prev_tokens.shape[1] >= 2:
            prefix = prev_tokens[:, -2:].long()
        elif prev_tokens is not None and prev_tokens.shape[1] == 1:
            pad = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            prefix = torch.cat((pad, prev_tokens.long()), dim=1)
        else:
            prefix = torch.zeros((bsz, 2), dtype=torch.long, device=device)

        extended = torch.cat((prefix, ids), dim=1)  # [B, T + 2]
        t_m2 = extended[:, :seq_len]
        t_m1 = extended[:, 1 : seq_len + 1]
        t_0 = extended[:, 2 : seq_len + 2]

        s = self.seed_offset + 1
        p1 = 2654435761 + s * 97
        p2 = 2246822519 + s * 193
        p3 = 3266489917 + s * 389

        h2 = (t_m1 * p1 + t_0 * p2) & 0x7FFFFFFF
        h3 = (t_m2 * p1 + t_m1 * p2 + t_0 * p3) & 0x7FFFFFFF
        return h2, h3

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
        prev_tokens: torch.Tensor | None = None,
        past_conv: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """
        Return gated conditional memory update of shape [B, T, d_model].
        When use_cache=True, returns (gated, next_conv_cache) so conv_kernel > 1
        matches full-sequence causal convolution exactly across incremental decode steps.
        """
        h2_raw, h3_raw = self._compute_ngram_hashes(token_ids, prev_tokens=prev_tokens)
        idx2 = h2_raw % self.num_slots
        idx3 = h3_raw % self.num_slots

        e2 = self.table_2gram(idx2)
        e3 = self.table_3gram(idx3)

        if self.overflow_2gram is not None and self.overflow_3gram is not None:
            o2_idx = ((h2_raw * 668265263) & 0x7FFFFFFF) % self.overflow_slots
            o3_idx = ((h3_raw * 374761393) & 0x7FFFFFFF) % self.overflow_slots
            e2 = e2 + self.overflow_2gram(o2_idx)
            e3 = e3 + self.overflow_3gram(o3_idx)

        e_cat = torch.cat((e2, e3), dim=-1)  # [B, T, 2 * d_engram]
        k = self.key_norm(self.key_proj(e_cat))
        q = self.hidden_norm(hidden_states)

        gate = torch.sigmoid(
            (q.float() * k.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)
        ).to(hidden_states.dtype)

        val = self.val_proj(e_cat)
        gated = gate * val

        next_conv: torch.Tensor | None = None
        if self.causal_conv is not None:
            need_pad = self.conv_kernel - 1
            gated_t = gated.transpose(1, 2)  # [B, d_model, T]
            raw_cat = (
                torch.cat((past_conv, gated_t), dim=2)
                if past_conv is not None
                else gated_t
            )
            need_in = gated_t.shape[2] + need_pad
            if raw_cat.shape[2] < need_in:
                conv_in = F.pad(raw_cat, (need_in - raw_cat.shape[2], 0))
            else:
                conv_in = raw_cat[:, :, -need_in:]

            if use_cache:
                keep = (
                    need_pad
                    if (past_conv is None or gated_t.shape[2] == 1)
                    else (need_pad + gated_t.shape[2])
                )
                next_conv = raw_cat[:, :, -keep:].detach()

            conv_out = self.causal_conv(conv_in).transpose(1, 2)
            gated = gated + F.silu(conv_out)

        if use_cache:
            return gated, next_conv
        return gated

    @torch.no_grad()
    def expand_capacity(self, extra_slots: int) -> int:
        """
        Grow Engram capacity cleanly via overflow hash banks without invalidating base indices.
        """
        if extra_slots < 16:
            raise ValueError("extra_slots must be >= 16")
        device = self.table_2gram.weight.device
        dtype = self.table_2gram.weight.dtype

        if self.overflow_2gram is None or self.overflow_3gram is None:
            self.overflow_slots = extra_slots
            self.overflow_2gram = nn.Embedding(
                extra_slots, self.d_engram, sparse=self.sparse
            ).to(device=device, dtype=dtype)
            self.overflow_3gram = nn.Embedding(
                extra_slots, self.d_engram, sparse=self.sparse
            ).to(device=device, dtype=dtype)
            nn.init.normal_(self.overflow_2gram.weight, std=0.005)
            nn.init.normal_(self.overflow_3gram.weight, std=0.005)
        else:
            old_slots = self.overflow_slots
            new_slots = old_slots + extra_slots
            new_o2 = nn.Embedding(new_slots, self.d_engram, sparse=self.sparse).to(
                device=device, dtype=dtype
            )
            new_o3 = nn.Embedding(new_slots, self.d_engram, sparse=self.sparse).to(
                device=device, dtype=dtype
            )
            nn.init.normal_(new_o2.weight, std=0.005)
            nn.init.normal_(new_o3.weight, std=0.005)
            new_o2.weight[:old_slots].copy_(self.overflow_2gram.weight)
            new_o3.weight[:old_slots].copy_(self.overflow_3gram.weight)
            self.overflow_2gram = new_o2
            self.overflow_3gram = new_o3
            self.overflow_slots = new_slots

        return self.num_slots + self.overflow_slots
