"""Part 2: HuesV2 Cortex (GQA + Tag-Guided DeepSeekMoE + Engram + Titans LTM + Cortex MTP)."""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HuesV2Config
from .moe import DeepSeekMoELayer
from .engram import EngramMemory
from .layers import GroupedQueryAttention, OuroTransformerBlock, RMSNorm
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
    # Unweighted auxiliary scalars from the MoE layers (the trainer owns the coefficients).
    moe_entropy_aux: torch.Tensor | None = None
    moe_difficulty_aux: torch.Tensor | None = None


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
            routing=cfg.moe_routing,
            target_experts_per_token=cfg.moe_target_experts,
            gate_k_max=cfg.moe_gate_k_max,
            min_admit_rate=cfg.moe_min_admit_rate,
            gate_bias_lr=cfg.moe_gate_bias_lr,
            straight_through_weights=cfg.moe_gate_st_weight,
            cover_floor=cfg.moe_gate_cover_floor,
            difficulty_gate=cfg.moe_gate_difficulty,
            difficulty_scale=cfg.moe_difficulty_scale,
            top_p=cfg.moe_top_p,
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

        moe_in = self.moe_norm(x)
        self.moe.last_n_tokens = int(moe_in.shape[0] * moe_in.shape[1])
        moe_out, counts, entropy = self.moe(
            moe_in,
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
        self._pending_tokens = 0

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
        moe_entropy_aux: torch.Tensor | None = None
        moe_difficulty_aux: torch.Tensor | None = None
        # Tokens processed by this forward. In threshold mode the controller converts its
        # accumulated routing counts into per-expert admission rates, and that needs the
        # denominator.
        tok_count = int(token_embeds.shape[0] * token_embeds.shape[1])
        # Aux-loss-free balancing is applied after backward: mutating expert_bias during
        # forward made a batch of N differ from N single-row passes, silently breaking
        # gradient accumulation / micro-batching equivalence. Per-layer counts are
        # accumulated across all micro-batches of one step by
        # begin_bias_window() -> apply_pending_bias_update().
        # Only forwards that belong to an open deferred-update window contribute. Clearing the
        # window on `update_moe_bias=False` used to erase the accumulator that
        # begin_bias_window() had just opened, so the trainer's every apply_pending_bias_update()
        # was a no-op: neither `expert_bias` (2.0) nor `expert_gate_b` (2.1) ever moved during
        # real training, while bench_routing.py (which calls the model directly) showed a working
        # controller. Eval/chat/generate forwards simply do not accumulate now.
        accumulate = bool(update_moe_bias) and self._pending_counts is not None
        if accumulate:
            # Counted ONCE per forward, not per layer: the controller turns routing counts
            # into per-expert admission rates, so the denominator must be the token count,
            # not tokens x layers.
            self._pending_tokens = getattr(self, "_pending_tokens", 0) + tok_count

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
                # Snapshot whichever scalar the router controller owns (expert_bias in
                # top-k mode, expert_gate_b in threshold mode) so the recomputed pass sees
                # exactly the router the first pass saw.
                bias_snap = layer.moe.controller_bias.detach().clone()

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
            if layer.moe.aux_entropy is not None:
                ent_aux = layer.moe.aux_entropy
                moe_entropy_aux = ent_aux if moe_entropy_aux is None else moe_entropy_aux + ent_aux
            if layer.moe.aux_difficulty_loss is not None:
                dif_aux = layer.moe.aux_difficulty_loss
                moe_difficulty_aux = (
                    dif_aux if moe_difficulty_aux is None else moe_difficulty_aux + dif_aux
                )
            if accumulate:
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
            moe_entropy_aux=moe_entropy_aux,
            moe_difficulty_aux=moe_difficulty_aux,
        )

    def begin_bias_window(self, calibrate: bool = False) -> None:
        """Open a fresh accumulator for one optimizer step's per-layer routing counts.

        `calibrate=True` re-fits the HuesV2.1 thresholds on that step's data (see
        `DeepSeekMoELayer.calibrate_thresholds`). The trainer asks for this during the
        warm-up phase only, because the admission rate of a fresh router drifts by a factor
        of ~2 between batches - a proportional controller alone needs tens of steps to catch
        up, and until it does the model would run at 2-3x the requested expert count.
        """
        self._pending_counts = [None] * len(self.layers)
        self._pending_tokens = 0
        if calibrate:
            for layer in self.layers:
                if layer.moe.routing == "sigmoid_threshold":
                    layer.moe._needs_calibration = True

    @torch.no_grad()
    def apply_pending_bias_update(self) -> None:
        """Apply the DeepSeek-style aux-loss-free router bias update for the last forward."""
        pending = getattr(self, "_pending_counts", None)
        if not pending:
            self._pending_counts = None
            return
        tokens = int(getattr(self, "_pending_tokens", 0))
        for layer, counts in zip(self.layers, pending):
            if counts is not None and counts.numel() > 0:
                layer.moe.update_load_balance_bias(counts, tokens=tokens)
        self._pending_counts = None
        self._pending_tokens = 0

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
