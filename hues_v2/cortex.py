"""Part 2: HuesV2 Cortex (GQA + Tag-Guided DeepSeekMoE + Engram + Titans LTM + Cortex MTP)."""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HuesV2Config
from .engram import EngramMemory
from .layers import GroupedQueryAttention, OuroTransformerBlock, RMSNorm, SwiGLU
from .titans import TitansLTM, TitansState


@dataclass
class CortexOutput:
    logits: torch.Tensor | None
    hidden: torch.Tensor
    mtp_logits: list[torch.Tensor] | None = None
    kv_caches: list | None = None
    engram_convs: list[torch.Tensor | None] | None = None
    titans_states: dict[int, TitansState] | None = None
    expert_loads: list[torch.Tensor] | None = None
    router_entropy: float = 0.0
    router_entropy_t: torch.Tensor | None = None


def apply_decoding_penalties(
    logits: torch.Tensor,
    token_counts: dict[int, int] | None = None,
    history: list[int] | None = None,
    repetition_penalty: float = 1.0,
    frequency_penalty: float = 0.0,
    no_repeat_ngram_size: int = 0,
) -> torch.Tensor:
    need_pen = bool(token_counts) and (
        repetition_penalty != 1.0 or frequency_penalty != 0.0
    )
    need_ngram = (
        no_repeat_ngram_size >= 2
        and history is not None
        and len(history) >= no_repeat_ngram_size - 1
    )
    if not need_pen and not need_ngram:
        return logits

    out = logits.clone()
    if need_pen and token_counts:
        items = sorted(token_counts.items())
        idx_t = torch.tensor([k for k, _ in items], dtype=torch.long, device=out.device)
        if repetition_penalty != 1.0:
            vals = out[:, idx_t]
            out[:, idx_t] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )
        if frequency_penalty != 0.0:
            cnt_t = torch.tensor(
                [v for _, v in items], dtype=out.dtype, device=out.device
            ).unsqueeze(0)
            out[:, idx_t] = out[:, idx_t] - frequency_penalty * cnt_t

    if need_ngram and history is not None:
        n = no_repeat_ngram_size
        prefix = history[-(n - 1) :]
        banned: set[int] = set()
        for i in range(len(history) - n + 1):
            if history[i : i + n - 1] == prefix:
                banned.add(history[i + n - 1])
        if banned and len(banned) < out.shape[-1]:
            b_idx = torch.tensor(sorted(banned), dtype=torch.long, device=out.device)
            out[:, b_idx] = float("-inf")
    return out


class DeepSeekMoELayer(nn.Module):
    """
    Fine-grained Mixture-of-Experts with 1 always-active Shared Expert,
    Aux-Loss-Free bias load balancing (DeepSeek-V3 style), and optional
    Brainstem Tag Router Prior for domain-guided expert selection.
    """

    def __init__(
        self,
        d_model: int,
        shared_d_ff: int,
        n_experts: int,
        expert_d_ff: int,
        num_tags: int = 64,
        top_k: int = 2,
        bias_lr: float = 1e-3,
        tag_prior_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.shared_d_ff = shared_d_ff
        self.n_experts = n_experts
        self.expert_d_ff = expert_d_ff
        self.num_tags = num_tags
        self.top_k = top_k
        self.bias_lr = bias_lr
        self.tag_prior_scale = tag_prior_scale

        self.shared_expert = SwiGLU(d_model, shared_d_ff)
        self.experts = nn.ModuleList(
            [SwiGLU(d_model, expert_d_ff) for _ in range(n_experts)]
        )
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.orthogonal_(self.router.weight)

        self.tag_prior_proj = nn.Linear(num_tags, n_experts, bias=False)
        nn.init.normal_(self.tag_prior_proj.weight, std=0.01)

        self.register_buffer("expert_bias", torch.zeros(n_experts))
        self.register_buffer(
            "expert_load_ema", torch.full((n_experts,), 1.0 / max(1, n_experts))
        )

    def forward(
        self,
        x: torch.Tensor,
        tag_prior: torch.Tensor | None = None,
        update_balance_bias: bool = False,
        bias_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tokens = x_flat.shape[0]

        shared_out = self.shared_expert(x_flat)

        logits = self.router(x_flat).float()
        raw_probs = F.softmax(logits, dim=-1)
        cur_bias = self.expert_bias if bias_override is None else bias_override
        biased_scores = raw_probs + cur_bias.unsqueeze(0)

        if tag_prior is not None:
            if tag_prior.shape[1] == 1 and seq_len > 1:
                tp = tag_prior.expand(bsz, seq_len, self.num_tags)
            else:
                tp = tag_prior
            tp_flat = tp.reshape(-1, self.num_tags)
            prior_shift = self.tag_prior_scale * torch.tanh(
                self.tag_prior_proj(tp_flat).float()
            )
            biased_scores = biased_scores + prior_shift

        k = min(self.top_k, self.n_experts)
        _, top_idx = torch.topk(biased_scores, k=k, dim=-1)

        top_weights = raw_probs.gather(1, top_idx)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        routed_out = torch.zeros_like(x_flat)
        if n_tokens == 0:
            counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.float32)
            return shared_out.view(bsz, seq_len, dim), counts, counts.new_zeros(())

        flat_e = top_idx.reshape(-1)
        flat_w = top_weights.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        counts_int = torch.bincount(flat_e, minlength=self.n_experts)
        tok_ord = torch.div(order, k, rounding_mode="floor")
        x_sorted = x_flat[tok_ord]
        w_sorted = flat_w[order].unsqueeze(-1).to(x_flat.dtype)

        # One host round-trip per MoE layer (22 tiny ints) is unavoidable for the
        # dynamic expert loop; keep everything else on-device: no per-group casts, one cat,
        # and the router entropy stays a tensor so no extra sync is added.
        counts_list = counts_int.tolist()
        x_blocks = torch.split(x_sorted, counts_list)
        w_blocks = torch.split(w_sorted, counts_list)
        outs: list[torch.Tensor] = [
            self.experts[exp_id](xb) * wb
            for exp_id, (xb, wb) in enumerate(zip(x_blocks, w_blocks))
            if xb.shape[0] > 0
        ]
        if outs:
            merged = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
            # Cast once: fp16 AMP previously produced a Half/Float index_add_ mismatch.
            routed_out.index_add_(0, tok_ord, merged.to(routed_out.dtype))

        counts = counts_int.float()
        if update_balance_bias and n_tokens > 0:
            self.update_load_balance_bias(counts)

        load_dist = counts / counts.sum().clamp(min=1.0)
        nz = load_dist[load_dist > 0]
        # Keep entropy on-device: calling .item() here forced a CUDA sync in every layer.
        entropy = -(nz * nz.log()).sum() / max(1e-6, math.log(self.n_experts))

        out = (shared_out + routed_out).view(bsz, seq_len, dim)
        return out, counts, entropy

    @torch.no_grad()
    def update_load_balance_bias(
        self, counts: torch.Tensor, grad_accum: int = 1, tokens: int = 0
    ) -> None:
        """
        DeepSeek-V3 aux-loss-free balancing: move the router bias one `bias_lr` step toward
        the target load.

        `counts` must be summed over ALL micro-batches of the optimizer step and
        `grad_accum` scaled so the per-step delta is identical whether the batch ran as one
        pass or as several accumulated/micro-batched passes.
        """
        counts = counts.float()
        total = counts.sum().clamp(min=1.0)
        target = total / float(self.n_experts)
        # `counts` is already summed over every micro-batch of this optimizer step, so the
        # step is exactly one `bias_lr` move - no division by grad_accum.
        delta = torch.sign(target - counts) * self.bias_lr
        self.expert_bias.add_(delta)
        self.expert_bias.sub_(self.expert_bias.mean())
        self.expert_bias.clamp_(-3.0, 3.0)

        frac = counts / total
        self.expert_load_ema.mul_(0.95).add_(0.05 * frac)

    @torch.no_grad()
    def grow_expert_from_residual(
        self,
        residual_samples: torch.Tensor | None = None,
    ) -> int:
        """
        Phase-3 Residual SVD Mitosis:
        Adds 1 new expert initialized from SVD principal directions of residual errors
        (or orthogonal complement to existing router directions) without scrambling old experts.
        """
        device = self.router.weight.device
        dtype = self.router.weight.dtype
        new_exp = SwiGLU(self.d_model, self.expert_d_ff).to(device=device, dtype=dtype)

        if residual_samples is not None and residual_samples.numel() >= self.d_model:
            mat = residual_samples.detach().float().reshape(-1, self.d_model)
            mat = mat - mat.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(mat, full_matrices=False)
            r_dir = F.normalize(vh[0:1], dim=-1)
            k_basis = min(self.expert_d_ff, vh.shape[0])
            new_exp.w_gate.weight[:k_basis].copy_(vh[:k_basis].to(dtype) * 0.05)
            new_exp.w_up.weight[:k_basis].copy_(vh[:k_basis].to(dtype) * 0.05)
            new_exp.w_down.weight[:, :k_basis].copy_(vh[:k_basis].t().to(dtype) * 0.03)
        else:
            w_norm = F.normalize(self.router.weight.float(), dim=-1)
            cand = F.normalize(torch.randn(8, self.d_model, device=device), dim=-1)
            sim = (cand @ w_norm.t()).abs().max(dim=-1).values
            best_idx = int(torch.argmin(sim).item())
            r_dir = cand[best_idx : best_idx + 1]

        self.experts.append(new_exp)
        old_n = self.n_experts
        self.n_experts = old_n + 1

        new_router = nn.Linear(self.d_model, self.n_experts, bias=False).to(
            device=device, dtype=dtype
        )
        new_router.weight[:old_n].copy_(self.router.weight)
        new_router.weight[old_n:].copy_(r_dir.to(dtype))
        self.router = new_router

        new_tag_proj = nn.Linear(self.num_tags, self.n_experts, bias=False).to(
            device=device, dtype=dtype
        )
        nn.init.normal_(new_tag_proj.weight, std=0.01)
        new_tag_proj.weight[:old_n].copy_(self.tag_prior_proj.weight)
        self.tag_prior_proj = new_tag_proj

        new_bias = torch.zeros(self.n_experts, device=device, dtype=self.expert_bias.dtype)
        new_bias[:old_n].copy_(self.expert_bias)
        self.expert_bias = new_bias

        new_ema = torch.full(
            (self.n_experts,),
            1.0 / self.n_experts,
            device=device,
            dtype=self.expert_load_ema.dtype,
        )
        new_ema[:old_n].copy_(self.expert_load_ema)
        self.expert_load_ema = new_ema
        return self.n_experts


class HuesV2CortexLayer(nn.Module):
    def __init__(self, cfg: HuesV2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(cfg.d_cortex, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(
            dim=cfg.d_cortex,
            n_heads=cfg.cortex_heads,
            n_kv_heads=cfg.cortex_kv_heads,
            max_seq_len=cfg.max_seq_len,
            rope_theta=cfg.rope_theta,
        )

        self.engram = (
            EngramMemory(
                d_model=cfg.d_cortex,
                num_slots=cfg.engram_slots,
                d_engram=cfg.engram_dim,
                conv_kernel=cfg.engram_conv_kernel,
                norm_eps=cfg.norm_eps,
                seed_offset=layer_idx,
                sparse=cfg.engram_sparse,
            )
            if layer_idx in cfg.engram_layers
            else None
        )

        self.titans = (
            TitansLTM(
                d_model=cfg.d_cortex,
                d_mem=cfg.titans_dim,
                d_ff=cfg.titans_ff,
                base_lr=cfg.titans_base_lr,
                norm_eps=cfg.norm_eps,
            )
            if layer_idx in cfg.titans_layers
            else None
        )

        self.moe_norm = RMSNorm(cfg.d_cortex, eps=cfg.norm_eps)
        self.moe = DeepSeekMoELayer(
            d_model=cfg.d_cortex,
            shared_d_ff=cfg.cortex_shared_d_ff,
            n_experts=cfg.cortex_n_experts,
            expert_d_ff=cfg.cortex_expert_d_ff,
            num_tags=cfg.num_tags,
            top_k=cfg.cortex_top_k,
            bias_lr=cfg.moe_bias_lr,
            tag_prior_scale=cfg.tag_prior_scale,
        )

    def forward(
        self,
        x: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        prev_tokens: torch.Tensor | None = None,
        tag_prior: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_engram_conv: torch.Tensor | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        titans_state: TitansState | None = None,
        update_titans: bool = False,
        update_moe_bias: bool = False,
        bias_override: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
        TitansState | None,
        torch.Tensor,
        float,
    ]:
        attn_out, next_kv = self.attn(
            self.attn_norm(x),
            past_kv=past_kv,
            use_cache=use_cache,
            key_padding_mask=key_padding_mask,
        )
        x = x + attn_out

        next_engram_conv: torch.Tensor | None = None
        if self.engram is not None and token_ids is not None:
            if use_cache:
                engram_out, next_engram_conv = self.engram(
                    x,
                    token_ids=token_ids,
                    prev_tokens=prev_tokens,
                    past_conv=past_engram_conv,
                    use_cache=True,
                )
            else:
                engram_out = self.engram(x, token_ids=token_ids, prev_tokens=prev_tokens)
            x = x + engram_out

        next_titans = titans_state
        if self.titans is not None:
            mem_out, next_titans = self.titans(
                x, state=titans_state, update_memory=update_titans
            )
            x = x + mem_out

        moe_out, counts, entropy = self.moe(
            self.moe_norm(x),
            tag_prior=tag_prior,
            update_balance_bias=False,  # applied AFTER backward, once per optimizer step
            bias_override=bias_override,
        )
        x = x + moe_out
        return x, next_kv, next_engram_conv, next_titans, counts, entropy


class HuesV2Cortex(nn.Module):
    """
    Large sparse Cortex (~469.3M in 500M preset):
    12 layers of GQA + Tag-Guided DeepSeekMoE + O(1) Engram + Titans LTM + Cortex MTP.
    """

    def __init__(self, cfg: HuesV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = (
            nn.Identity()
            if cfg.d_emb == cfg.d_cortex
            else nn.Linear(cfg.d_emb, cfg.d_cortex, bias=False)
        )
        self.bridge_gate = nn.Parameter(torch.tensor(-0.5))

        self.layers = nn.ModuleList(
            [HuesV2CortexLayer(cfg, idx) for idx in range(cfg.cortex_layers)]
        )
        self.out_norm = RMSNorm(cfg.d_cortex, eps=cfg.norm_eps)
        self.cortex_to_emb = (
            nn.Identity()
            if cfg.d_cortex == cfg.d_emb
            else nn.Linear(cfg.d_cortex, cfg.d_emb, bias=False)
        )

        # Lightweight Cortex Multi-Token Prediction (MTP) for sample efficiency & Speculative Decoding
        self.mtp_block = OuroTransformerBlock(
            dim=cfg.d_cortex,
            n_heads=cfg.cortex_heads,
            n_kv_heads=cfg.cortex_kv_heads,
            d_ff=cfg.cortex_shared_d_ff,
            max_seq_len=cfg.max_seq_len,
            rope_theta=cfg.rope_theta,
            norm_eps=cfg.norm_eps,
        )
        self.mtp_hidden_norm = RMSNorm(cfg.d_cortex, eps=cfg.norm_eps)
        self.mtp_emb_norm = RMSNorm(cfg.d_cortex, eps=cfg.norm_eps)
        self.mtp_combine = nn.Linear(cfg.d_cortex * 2, cfg.d_cortex, bias=False)
        # Per-layer routing counts collected until apply_pending_bias_update() runs.
        self._pending_counts: list[torch.Tensor | None] | None = None

    def init_titans_states(self) -> dict[int, TitansState]:
        states: dict[int, TitansState] = {}
        for idx, layer in enumerate(self.layers):
            if layer.titans is not None:
                states[idx] = layer.titans.init_state()
        return states

    def _project_logits(self, hidden: torch.Tensor, embed_weight: torch.Tensor) -> torch.Tensor:
        return F.linear(self.cortex_to_emb(self.out_norm(hidden)), embed_weight)

    def project_logits_chunked(
        self,
        hidden: torch.Tensor,
        embed_weight: torch.Tensor,
        chunk_tokens: int = 512,
    ) -> torch.Tensor:
        """Project the final hidden state into logits in token chunks (lower peak activation)."""
        bsz, seq_len, _ = hidden.shape
        if chunk_tokens <= 0 or bsz * seq_len <= chunk_tokens:
            return self._project_logits(hidden, embed_weight)
        flat = hidden.reshape(bsz * seq_len, -1)
        outs = [
            self._project_logits(flat[i : i + chunk_tokens].unsqueeze(0), embed_weight)[0]
            for i in range(0, flat.shape[0], chunk_tokens)
        ]
        return torch.cat(outs, dim=0).reshape(bsz, seq_len, -1)

    def chunked_ce_loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        embed_weight: torch.Tensor,
        pad_id: int = 0,
        chunk_tokens: int = 512,
        ignore_prefix: int = 0,
    ) -> torch.Tensor:
        """
        Token-mean cross entropy computed chunk-by-chunk straight from hidden states.

        The [B*T, vocab] logits tensor is NEVER materialized in full: with vocab=32768 and
        B*T=4096 the float32 logits + their backward buffer alone are ~1 GB, which is what
        capped Colab batch size at 1-2. Here only `chunk_tokens x vocab` exists at a time.
        `ignore_prefix` shifts targets by k (used by the MTP heads).
        """
        bsz, seq_len, d_model = hidden.shape
        keep = seq_len - int(ignore_prefix)
        if keep <= 0:
            return hidden.new_zeros(())
        # Slice per row (never across the batch boundary) then flatten, exactly matching
        # `logits[:, :-k]` vs `targets[:, k:]`.
        flat_h = hidden[:, :keep].reshape(bsz * keep, d_model)
        flat_t = targets[:, ignore_prefix:].reshape(bsz * keep)
        n_tok = flat_h.shape[0]
        step = max(1, min(int(chunk_tokens), n_tok))
        sum_loss = flat_h.new_zeros(())
        n_valid = 0
        for i in range(0, n_tok, step):
            h_chunk = flat_h[i : i + step]
            t_chunk = flat_t[i : i + step]
            logits = F.linear(self.cortex_to_emb(self.out_norm(h_chunk)), embed_weight)
            n_valid += int((t_chunk != pad_id).sum().item())
            sum_loss = sum_loss + F.cross_entropy(
                logits.float(), t_chunk, ignore_index=pad_id, reduction="sum"
            )
        return sum_loss / max(1, n_valid)

    def forward(
        self,
        token_embeds: torch.Tensor,
        embed_weight: torch.Tensor,
        bridge: torch.Tensor | None = None,
        tag_prior: torch.Tensor | None = None,
        token_ids: torch.Tensor | None = None,
        prev_tokens: torch.Tensor | None = None,
        future_embeds: list[torch.Tensor] | None = None,
        past_kvs: list | None = None,
        past_engram_convs: list[torch.Tensor | None] | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
        update_moe_bias: bool = False,
        grad_checkpoint: bool = False,
        return_logits: bool = True,
        grad_accum: int = 1,
    ) -> CortexOutput:
        x = self.in_proj(token_embeds)
        if bridge is not None:
            g = torch.sigmoid(self.bridge_gate).to(x.dtype)
            x = x + g * bridge.to(x.dtype)

        next_kvs = [] if use_cache else None
        next_engram_convs = [] if use_cache else None
        next_titans: dict[int, TitansState] = {}
        loads: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        # Aux-loss-free balancing is applied after backward: mutating expert_bias during
        # forward made a batch of N differ from N single-row passes, silently breaking
        # gradient accumulation / micro-batching equivalence. Per-layer counts are
        # accumulated across all micro-batches of one step by
        # begin_bias_window() -> apply_pending_bias_update().
        if not update_moe_bias:
            self._pending_counts = None
        can_ckpt = (
            grad_checkpoint
            and self.training
            and not use_cache
            and torch.is_grad_enabled()
        )

        for idx, layer in enumerate(self.layers):
            pkv = past_kvs[idx] if past_kvs is not None else None
            pec = past_engram_convs[idx] if past_engram_convs is not None else None
            t_state = titans_states.get(idx) if titans_states is not None else None
            if can_ckpt and not (layer.titans is not None and update_titans):
                bias_snap = layer.moe.expert_bias.detach().clone()

                def _run_layer(
                    h_in: torch.Tensor,
                    b_snap: torch.Tensor,
                    tp_in: torch.Tensor | None,
                    _layer: HuesV2CortexLayer = layer,
                    _t_state: TitansState | None = t_state,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    h_out, _, _, _, l_counts, l_ent = _layer(
                        h_in,
                        token_ids=token_ids,
                        prev_tokens=prev_tokens,
                        tag_prior=tp_in,
                        past_kv=None,
                        past_engram_conv=None,
                        use_cache=False,
                        key_padding_mask=key_padding_mask,
                        titans_state=_t_state,
                        update_titans=False,
                        update_moe_bias=False,
                        bias_override=b_snap,
                    )
                    return h_out, l_counts, h_out.new_tensor(l_ent)

                x, counts, ent_t = torch.utils.checkpoint.checkpoint(
                    _run_layer, x, bias_snap, tag_prior, use_reentrant=False
                )
                ent = ent_t.detach()
                nkv = None
                nec = None
                nt_state = t_state
            else:
                x, nkv, nec, nt_state, counts, ent = layer(
                    x,
                    token_ids=token_ids,
                    prev_tokens=prev_tokens,
                    tag_prior=tag_prior,
                    past_kv=pkv,
                    past_engram_conv=pec,
                    use_cache=use_cache,
                    key_padding_mask=key_padding_mask,
                    titans_state=t_state,
                    update_titans=update_titans,
                    update_moe_bias=update_moe_bias,
                )
            if use_cache and next_kvs is not None:
                next_kvs.append(nkv)
            if use_cache and next_engram_convs is not None:
                next_engram_convs.append(nec)
            if nt_state is not None:
                next_titans[idx] = nt_state
            loads.append(counts)
            entropies.append(ent)
            if self._pending_counts is not None:
                prev = self._pending_counts[idx]
                det = counts.detach()
                self._pending_counts[idx] = det if prev is None else prev + det

        logits = (
            self.project_logits_chunked(
                x, embed_weight, chunk_tokens=self.cfg.loss_chunk_tokens
            )
            if return_logits
            else None
        )

        mtp_logits: list[torch.Tensor] | None = None
        if future_embeds:
            mtp_logits = []
            h_mtp = x
            for tok_emb_future in future_embeds:
                e_proj = self.in_proj(tok_emb_future)
                combined = self.mtp_combine(
                    torch.cat(
                        (self.mtp_hidden_norm(h_mtp), self.mtp_emb_norm(e_proj)),
                        dim=-1,
                    )
                )
                h_mtp, _ = self.mtp_block(
                    combined,
                    use_cache=False,
                    key_padding_mask=key_padding_mask,
                )
                mtp_logits.append(
                    self.project_logits_chunked(
                        h_mtp, embed_weight, chunk_tokens=self.cfg.loss_chunk_tokens
                    )
                    if return_logits
                    else h_mtp
                )

        if entropies:
            # One stacked reduction instead of one host sync per Cortex layer.
            ent_t_all = torch.stack([e.reshape(()) for e in entropies])
            mean_entropy_t = ent_t_all.mean().detach()
            mean_entropy = float(mean_entropy_t.item())
        else:
            mean_entropy_t = None
            mean_entropy = 0.0

        return CortexOutput(
            logits=logits,
            hidden=x,
            mtp_logits=mtp_logits,
            kv_caches=next_kvs,
            engram_convs=next_engram_convs,
            titans_states=next_titans or None,
            expert_loads=loads,
            router_entropy=mean_entropy,
            router_entropy_t=mean_entropy_t,
        )

    def begin_bias_window(self) -> None:
        """Open a fresh accumulator for one optimizer step's per-layer routing counts."""
        self._pending_counts = [None] * len(self.layers)

    @torch.no_grad()
    def apply_pending_bias_update(self) -> None:
        """Apply the DeepSeek-style aux-loss-free router bias update for the last forward."""
        pending = getattr(self, "_pending_counts", None)
        if not pending:
            self._pending_counts = None
            return
        for layer, counts in zip(self.layers, pending):
            if counts is not None and counts.numel() > 0:
                layer.moe.update_load_balance_bias(counts)
        self._pending_counts = None

    @torch.no_grad()
    def draft_mtp(
        self,
        last_hidden: torch.Tensor,
        cur_tok_embed: torch.Tensor,
        embed_weight: torch.Tensor,
        n_draft: int = 2,
        token_counts: dict[int, int] | None = None,
        history: list[int] | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
    ) -> list[int]:
        """
        Fast multi-token draft from Cortex's single MTP block (no full 12-layer MoE traversal).
        last_hidden: [1, 1, d_cortex] hidden state after consuming the previous token
        cur_tok_embed: [1, 1, d_emb] embedding of the current unverified token
        """
        drafts: list[int] = []
        use_pen = bool(token_counts) and (
            repetition_penalty != 1.0 or frequency_penalty != 0.0
        )
        cur_counts = dict(token_counts) if use_pen else None
        cur_hist = list(history) if (history is not None and no_repeat_ngram_size >= 2) else None
        h_mtp = last_hidden
        tok_emb = cur_tok_embed
        for _ in range(n_draft):
            e_proj = self.in_proj(tok_emb)
            combined = self.mtp_combine(
                torch.cat(
                    (self.mtp_hidden_norm(h_mtp), self.mtp_emb_norm(e_proj)),
                    dim=-1,
                )
            )
            h_mtp, _ = self.mtp_block(combined, use_cache=False)
            logits = self._project_logits(h_mtp, embed_weight)[:, -1, :]
            logits = apply_decoding_penalties(
                logits,
                token_counts=cur_counts,
                history=cur_hist,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
            tok = int(torch.argmax(logits, dim=-1).item())
            drafts.append(tok)
            if cur_counts is not None:
                cur_counts[tok] = cur_counts.get(tok, 0) + 1
            if cur_hist is not None:
                cur_hist.append(tok)
            tok_emb = F.embedding(
                torch.tensor([[tok]], device=last_hidden.device), embed_weight
            )
        return drafts
