"""Full HuesV2 two-stage architecture: Associative Brainstem + Sparse Cortex + MTP Speculative Decoding."""

import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HuesV2Config
from .cortex import CortexOutput, HuesV2Cortex, apply_decoding_penalties
from .elastic import ExpertMap
from .layers import SwiGLU
from .moe import NEW_ROUTER_BUFFERS, ROUTING_THRESHOLD, ROUTING_TOPP, active_experts_per_token
from .stem import HuesV2Brainstem, StemOutput
from .tags import CORE_TAGS, format_top_tags
from .titans import TitansState


class HuesV2Model(nn.Module):
    """
    HuesV2 hybrid architecture:
    - Shared factorized Byte-BPE embedding
    - Associative & Tag-Guided Brainstem (no text vocabulary head)
    - Sparse Cortex (GQA + Tag-Guided DeepSeekMoE + Engram + Titans LTM + Cortex MTP)
    """

    def __init__(self, cfg: HuesV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_emb)
        nn.init.normal_(self.embed.weight, std=0.02)

        self.stem = HuesV2Brainstem(cfg)
        self.cortex = HuesV2Cortex(cfg)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        tag_targets: torch.Tensor | None = None,
        pad_id: int = 0,
        stem_loops: int | None = None,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
        update_moe_bias: bool = True,
        compute_mtp: bool = True,
        grad_accum: int = 1,
    ) -> dict:
        token_embeds = self.embed(input_ids)
        bsz, seq_len = input_ids.shape
        loss_chunk = max(0, int(getattr(self.cfg, "loss_chunk_tokens", 0) or 0))

        # Future shifted embeddings for Cortex Multi-Token Prediction (MTP)
        # Reuses token_embeds without an extra embedding table lookup.
        future_embeds: list[torch.Tensor] = []
        max_mtp = max(0, self.cfg.cortex_mtp_steps - 1) if compute_mtp else 0
        if targets is not None and max_mtp > 0 and seq_len > 1:
            pad_vec = self.embed.weight[pad_id].view(1, 1, -1)
            for offset in range(1, max_mtp + 1):
                if seq_len <= offset:
                    break
                pad_tail = pad_vec.expand(bsz, offset, -1)
                future_embeds.append(
                    torch.cat((token_embeds[:, offset:, :], pad_tail), dim=1)
                )

        key_padding_mask = (input_ids != pad_id) if (input_ids == pad_id).any() else None

        stem_out: StemOutput = self.stem(
            token_embeds,
            num_loops=stem_loops,
            key_padding_mask=key_padding_mask,
        )

        cortex_out: CortexOutput = self.cortex(
            token_embeds,
            self.embed.weight,
            bridge=stem_out.bridge,
            tag_prior=stem_out.tag_probs,
            token_ids=input_ids,
            future_embeds=future_embeds or None,
            key_padding_mask=key_padding_mask,
            titans_states=titans_states,
            update_titans=update_titans,
            update_moe_bias=update_moe_bias and self.training,
            grad_checkpoint=self.cfg.use_grad_checkpoint,
            # While training we only need the hidden state: projecting 32K logits for the whole
            # batch at once is the single largest activation and caps Colab batch size.
            return_logits=not (self.training and targets is not None and loss_chunk > 0),
            grad_accum=grad_accum,
        )

        result: dict = {
            "logits": cortex_out.logits,
            "tag_logits": stem_out.tag_logits,
            "tag_probs": stem_out.tag_probs,
            "assoc_query": stem_out.assoc_query,
            "stem_loops": stem_out.loops_used,
            "router_entropy": cortex_out.router_entropy,
            "router_entropy_t": cortex_out.router_entropy_t,
            "expert_loads": cortex_out.expert_loads,
            "titans_states": cortex_out.titans_states,
            "hidden": cortex_out.hidden,
        }

        if targets is not None:
            vocab_sz = self.cfg.vocab_size
            chunk = loss_chunk
            if cortex_out.logits is None and chunk > 0:
                # Fused path: hidden states -> chunked CE, full logits never exist.
                cortex_loss = self.cortex.chunked_ce_loss(
                    cortex_out.hidden,
                    targets,
                    self.embed.weight,
                    pad_id=pad_id,
                    chunk_tokens=chunk,
                )
                mtp_loss = cortex_loss.new_zeros(())
                if cortex_out.mtp_logits:
                    for step_i, m_hidden in enumerate(cortex_out.mtp_logits, start=1):
                        if seq_len <= step_i:
                            continue
                        mtp_loss = mtp_loss + self.cortex.chunked_ce_loss(
                            m_hidden,
                            targets,
                            self.embed.weight,
                            pad_id=pad_id,
                            chunk_tokens=chunk,
                            ignore_prefix=step_i,
                        )
                    mtp_loss = mtp_loss / max(1, len(cortex_out.mtp_logits))
            else:
                loss_logits = cortex_out.logits
                if loss_logits is None:
                    loss_logits = self.cortex.project_logits_chunked(
                        cortex_out.hidden, self.embed.weight, chunk_tokens=512
                    )
                    cortex_out.logits = loss_logits
                cortex_loss = F.cross_entropy(
                    loss_logits.float().reshape(-1, vocab_sz),
                    targets.reshape(-1),
                    ignore_index=pad_id,
                )
                mtp_loss = cortex_loss.new_zeros(())
                if cortex_out.mtp_logits:
                    for step_i, m_logits in enumerate(cortex_out.mtp_logits, start=1):
                        if seq_len <= step_i:
                            continue
                        t_shifted = targets[:, step_i:].reshape(-1)
                        l_shifted = m_logits[:, :-step_i, :].float().reshape(-1, vocab_sz)
                        mtp_loss = mtp_loss + F.cross_entropy(
                            l_shifted, t_shifted, ignore_index=pad_id
                        )
                    mtp_loss = mtp_loss / max(1, len(cortex_out.mtp_logits))

            tag_loss = cortex_loss.new_zeros(())
            if tag_targets is not None:
                n_anchor = min(len(CORE_TAGS), self.cfg.num_tags)
                if tag_targets.ndim == 2:
                    # Sequence-level tag target [B, num_tags] supervised at final non-pad position
                    if key_padding_mask is not None:
                        lengths = key_padding_mask.long().sum(dim=1).clamp(min=1) - 1
                        b_idx = torch.arange(input_ids.shape[0], device=input_ids.device)
                        pred_tag_logits = stem_out.tag_logits[b_idx, lengths, :n_anchor].float()
                    else:
                        pred_tag_logits = stem_out.tag_logits[:, -1, :n_anchor].float()
                    tgt_anchor = tag_targets[:, :n_anchor].float()
                    tag_loss = F.binary_cross_entropy_with_logits(pred_tag_logits, tgt_anchor)
                else:
                    pred_tag_logits = stem_out.tag_logits[..., :n_anchor].float()
                    tgt_anchor = tag_targets[..., :n_anchor].float()
                    if key_padding_mask is not None:
                        mask = key_padding_mask.unsqueeze(-1).expand_as(pred_tag_logits)
                        if bool(mask.any()):
                            tag_loss = F.binary_cross_entropy_with_logits(
                                pred_tag_logits[mask], tgt_anchor[mask]
                            )
                    else:
                        tag_loss = F.binary_cross_entropy_with_logits(
                            pred_tag_logits, tgt_anchor
                        )

            ponder = stem_out.ponder_loss.float() if stem_out.ponder_loss is not None else 0.0
            total_loss = cortex_loss + 0.25 * mtp_loss + 0.20 * tag_loss + 0.01 * ponder
            # Auxiliary heads live here, not inside the router forward, so a coefficient of 0
            # is exactly the previous behaviour.
            if cortex_out.moe_entropy_aux is not None:
                w = float(getattr(self.cfg, "moe_dynamic_loss_weight", 0.0) or 0.0)
                if w:
                    total_loss = total_loss + w * cortex_out.moe_entropy_aux
            if cortex_out.moe_difficulty_aux is not None:
                w = float(getattr(self.cfg, "moe_difficulty_loss_weight", 0.0) or 0.0)
                if w:
                    total_loss = total_loss + w * cortex_out.moe_difficulty_aux

            result["loss"] = total_loss
            result["cortex_loss"] = cortex_loss
            result["mtp_loss"] = mtp_loss
            result["tag_loss"] = tag_loss

        return result

    @torch.no_grad()
    def apply_pending_bias_update(self) -> None:
        """Call once after the optimizer step: applies the MoE load-balancing bias delta."""
        self.cortex.apply_pending_bias_update()

    @torch.no_grad()
    def analyze_prompt(
        self,
        prompt_ids: torch.Tensor,
        latent_steps: int | None = None,
    ) -> dict:
        """Run Brainstem associative + tag planning without generating text."""
        was_training = self.training
        self.eval()
        try:
            prompt_embeds = self.embed(prompt_ids)
            thought_bridges, stem_out = self.stem.think_associations(
                prompt_embeds, n_thoughts=latent_steps
            )
            tag_probs = stem_out.tag_probs[:, -1:, :]
            return {
                "thought_bridges": thought_bridges,
                "prompt_bridge": stem_out.bridge[:, : prompt_ids.shape[1], :],
                "tag_probs": tag_probs,
                "top_tags": format_top_tags(tag_probs[0, 0], top_k=5),
                "assoc_query": stem_out.assoc_query[:, -1, :],
                "loops_used": stem_out.loops_used,
            }
        finally:
            if was_training:
                self.train()

    @staticmethod
    def _trim_stem_caches(caches: dict, keep_len: int) -> dict:
        return {
            "prelude": [
                (k[:, :, :keep_len, :], v[:, :, :keep_len, :])
                for (k, v) in caches["prelude"]
            ],
            "core": [
                [
                    (k[:, :, :keep_len, :], v[:, :, :keep_len, :])
                    for (k, v) in step_kvs
                ]
                for step_kvs in caches["core"]
            ],
            "coda": [
                (k[:, :, :keep_len, :], v[:, :, :keep_len, :])
                for (k, v) in caches["coda"]
            ],
        }

    @staticmethod
    def _trim_engram_convs(
        convs: list[torch.Tensor | None] | None,
        rollback: int,
        need_pad: int,
    ) -> list[torch.Tensor | None] | None:
        if convs is None or need_pad <= 0:
            return convs
        trimmed: list[torch.Tensor | None] = []
        for c in convs:
            if c is None:
                trimmed.append(None)
            else:
                keep = max(0, c.shape[2] - max(0, rollback))
                if keep == 0:
                    trimmed.append(None)
                else:
                    trimmed.append(c[:, :, :keep][:, :, -need_pad:])
        return trimmed

    @torch.no_grad()
    def _prefill_with_stem_bridge(
        self,
        prompt_ids: torch.Tensor,
        latent_steps: int | None = None,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
    ) -> tuple[CortexOutput, dict[int, TitansState] | None, dict]:
        del latent_steps
        prompt_embeds = self.embed(prompt_ids)
        stem_out: StemOutput = self.stem(
            prompt_embeds,
            num_loops=self.cfg.stem_max_loops,
            use_cache=True,
        )
        analysis = {
            "stem_caches": stem_out.kv_caches,
            "tag_probs": stem_out.tag_probs[:, -1:, :],
            "top_tags": format_top_tags(stem_out.tag_probs[0, -1], top_k=5),
            "assoc_query": stem_out.assoc_query[:, -1, :],
            "loops_used": stem_out.loops_used,
        }

        cortex_out = self.cortex(
            prompt_embeds,
            self.embed.weight,
            bridge=stem_out.bridge,
            tag_prior=stem_out.tag_probs,
            token_ids=prompt_ids,
            use_cache=True,
            titans_states=titans_states,
            update_titans=update_titans,
            update_moe_bias=False,
        )
        return cortex_out, cortex_out.titans_states, analysis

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
        latent_steps: int | None = None,
        speculative: bool = True,
        draft_steps: int = 2,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
        return_info: bool = False,
    ):
        """
        Autoregressive decoding guided by causal Brainstem KV-cache, Engram Conv-cache,
        Cortex KV-cache, and Cortex-MTP Speculative Decoding.
        """
        if prompt_ids.shape[0] != 1:
            raise ValueError("generate() currently expects batch_size=1")
        was_training = self.training
        self.eval()

        try:
            prefill_out, cur_titans, analysis = self._prefill_with_stem_bridge(
                prompt_ids,
                latent_steps=latent_steps,
                titans_states=titans_states,
                update_titans=update_titans,
            )
            stem_caches = analysis["stem_caches"]
            kv_caches = prefill_out.kv_caches
            engram_convs = prefill_out.engram_convs
            need_engram_pad = max(0, self.cfg.engram_conv_kernel - 1)
            last_hidden = prefill_out.hidden[:, -1:, :]
            token_counts: dict[int, int] = {}
            history: list[int] = [int(t) for t in prompt_ids[0].tolist()]
            for tid in history[-64:]:
                token_counts[tid] = token_counts.get(tid, 0) + 1
            first_tok = self._sample_from_logits(
                prefill_out.logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                token_counts=token_counts,
                history=history,
                repetition_penalty=repetition_penalty,
                frequency_penalty=frequency_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )

            generated: list[int] = [first_tok]
            history.append(first_tok)
            token_counts[first_tok] = token_counts.get(first_tok, 0) + 1
            all_tokens = torch.cat(
                (prompt_ids, torch.tensor([[first_tok]], device=prompt_ids.device)), dim=1
            )
            spec_accepted = 0
            spec_drafted = 0

            if eos_id is not None and first_tok == eos_id:
                info = {
                    "top_tags": analysis["top_tags"],
                    "loops_used": analysis["loops_used"],
                    "spec_accepted": 0,
                    "spec_drafted": 0,
                }
                return (all_tokens, cur_titans, info) if return_info else (all_tokens, cur_titans)

            while len(generated) < max_new_tokens:
                cur_tok = all_tokens[:, -1:]
                prev_toks = all_tokens[:, :-1]

                if not speculative or draft_steps < 1 or temperature > 0.0:
                    cur_emb = self.embed(cur_tok)
                    cur_stem: StemOutput = self.stem(
                        cur_emb,
                        num_loops=self.cfg.stem_max_loops,
                        past_caches=stem_caches,
                        use_cache=True,
                    )
                    stem_caches = cur_stem.kv_caches
                    step_out = self.cortex(
                        cur_emb,
                        self.embed.weight,
                        bridge=cur_stem.bridge,
                        tag_prior=cur_stem.tag_probs,
                        token_ids=cur_tok,
                        prev_tokens=prev_toks,
                        past_kvs=kv_caches,
                        past_engram_convs=engram_convs,
                        use_cache=True,
                        titans_states=cur_titans,
                        update_titans=False,
                        update_moe_bias=False,
                    )
                    kv_caches = step_out.kv_caches
                    engram_convs = step_out.engram_convs
                    cur_titans = step_out.titans_states
                    last_hidden = step_out.hidden[:, -1:, :]
                    nxt = self._sample_from_logits(
                        step_out.logits[:, -1, :],
                        temperature=temperature,
                        top_k=top_k,
                        token_counts=token_counts,
                        history=history,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                    )
                    generated.append(nxt)
                    history.append(nxt)
                    token_counts[nxt] = token_counts.get(nxt, 0) + 1
                    all_tokens = torch.cat(
                        (all_tokens, torch.tensor([[nxt]], device=prompt_ids.device)),
                        dim=1,
                    )
                    if eos_id is not None and nxt == eos_id:
                        break
                else:
                    remaining_budget = max_new_tokens - len(generated)
                    k_draft = min(draft_steps, remaining_budget)
                    drafted = self.cortex.draft_mtp(
                        last_hidden,
                        self.embed(cur_tok),
                        self.embed.weight,
                        n_draft=k_draft,
                        token_counts=token_counts,
                        history=history,
                        repetition_penalty=repetition_penalty,
                        frequency_penalty=frequency_penalty,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                    )
                    spec_drafted += len(drafted)

                    verify_ids = torch.tensor(
                        [[int(cur_tok.item()), *drafted]],
                        device=prompt_ids.device,
                        dtype=torch.long,
                    )
                    past_len = kv_caches[0][0].shape[2]
                    verify_emb = self.embed(verify_ids)
                    verify_stem: StemOutput = self.stem(
                        verify_emb,
                        num_loops=self.cfg.stem_max_loops,
                        past_caches=stem_caches,
                        use_cache=True,
                    )
                    verify_out = self.cortex(
                        verify_emb,
                        self.embed.weight,
                        bridge=verify_stem.bridge,
                        tag_prior=verify_stem.tag_probs,
                        token_ids=verify_ids,
                        prev_tokens=prev_toks,
                        past_kvs=kv_caches,
                        past_engram_convs=engram_convs,
                        use_cache=True,
                        titans_states=cur_titans,
                        update_titans=False,
                        update_moe_bias=False,
                    )
                    cur_titans = verify_out.titans_states

                    accepted: list[int] = []
                    hit_eos = False
                    for i, d_tok in enumerate(drafted):
                        c_logits = apply_decoding_penalties(
                            verify_out.logits[:, i, :],
                            token_counts=token_counts,
                            history=history,
                            repetition_penalty=repetition_penalty,
                            frequency_penalty=frequency_penalty,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                        )
                        c_tok = int(torch.argmax(c_logits, dim=-1).item())
                        accepted.append(c_tok)
                        history.append(c_tok)
                        token_counts[c_tok] = token_counts.get(c_tok, 0) + 1
                        if c_tok == d_tok:
                            spec_accepted += 1
                        if eos_id is not None and c_tok == eos_id:
                            hit_eos = True
                            break
                        if c_tok != d_tok:
                            break
                    else:
                        if len(generated) + len(accepted) < max_new_tokens:
                            b_logits = apply_decoding_penalties(
                                verify_out.logits[:, len(drafted), :],
                                token_counts=token_counts,
                                history=history,
                                repetition_penalty=repetition_penalty,
                                frequency_penalty=frequency_penalty,
                                no_repeat_ngram_size=no_repeat_ngram_size,
                            )
                            bonus = int(torch.argmax(b_logits, dim=-1).item())
                            accepted.append(bonus)
                            history.append(bonus)
                            token_counts[bonus] = token_counts.get(bonus, 0) + 1
                            if eos_id is not None and bonus == eos_id:
                                hit_eos = True

                    n_acc = len(accepted)
                    keep_kv_len = past_len + n_acc
                    kv_caches = [
                        (k[:, :, :keep_kv_len, :], v[:, :, :keep_kv_len, :])
                        for (k, v) in verify_out.kv_caches
                    ]
                    stem_caches = self._trim_stem_caches(
                        verify_stem.kv_caches, keep_kv_len
                    )
                    engram_convs = self._trim_engram_convs(
                        verify_out.engram_convs,
                        rollback=verify_ids.shape[1] - n_acc,
                        need_pad=need_engram_pad,
                    )
                    last_hidden = verify_out.hidden[:, n_acc - 1 : n_acc, :]

                    generated.extend(accepted)
                    acc_tensor = torch.tensor(
                        [accepted], device=prompt_ids.device, dtype=torch.long
                    )
                    all_tokens = torch.cat((all_tokens, acc_tensor), dim=1)
                    if hit_eos:
                        break

            info = {
                "top_tags": analysis["top_tags"],
                "loops_used": analysis["loops_used"],
                "spec_accepted": spec_accepted,
                "spec_drafted": spec_drafted,
            }
            return (all_tokens, cur_titans, info) if return_info else (all_tokens, cur_titans)
        finally:
            if was_training:
                self.train()

    @staticmethod
    def _sample_from_logits(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_k: int = 40,
        token_counts: dict[int, int] | None = None,
        history: list[int] | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 0,
    ) -> int:
        logits = apply_decoding_penalties(
            logits,
            token_counts=token_counts,
            history=history,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if temperature <= 0.0:
            return int(torch.argmax(logits, dim=-1).item())
        scaled = logits / temperature
        if 0 < top_k < scaled.shape[-1]:
            vals, _ = torch.topk(scaled, k=top_k, dim=-1)
            cutoff = vals[:, -1:]
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = F.softmax(scaled.float(), dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def parameter_report(self) -> dict[str, int | float]:
        emb_params = sum(p.numel() for p in self.embed.parameters())
        stem_params = sum(p.numel() for p in self.stem.parameters())
        cortex_params = sum(p.numel() for p in self.cortex.parameters())
        total_params = sum(p.numel() for p in self.parameters())

        engram_params = 0
        titans_params = 0
        moe_routed_params = 0
        moe_active_routed = 0
        cortex_attn_params = 0
        cortex_shared_params = 0

        for layer in self.cortex.layers:
            cortex_attn_params += sum(p.numel() for p in layer.attn.parameters()) + sum(
                p.numel() for p in layer.attn_norm.parameters()
            )
            cortex_shared_params += sum(
                p.numel() for p in layer.moe.shared_expert.parameters()
            ) + sum(p.numel() for p in layer.moe_norm.parameters())
            layer_routed = (
                sum(p.numel() for p in layer.moe.experts.parameters())
                + sum(p.numel() for p in layer.moe.router.parameters())
                + sum(p.numel() for p in layer.moe.tag_prior_proj.parameters())
            )
            moe_routed_params += layer_routed
            k = min(active_experts_per_token(layer.moe), len(layer.moe.experts))
            if len(layer.moe.experts) > 0:
                per_exp = sum(p.numel() for p in layer.moe.experts[0].parameters())
                moe_active_routed += (
                    k * per_exp
                    + sum(p.numel() for p in layer.moe.router.parameters())
                    + sum(p.numel() for p in layer.moe.tag_prior_proj.parameters())
                )
            if layer.engram is not None:
                engram_params += sum(p.numel() for p in layer.engram.parameters())
            if layer.titans is not None:
                titans_params += sum(p.numel() for p in layer.titans.parameters())

        engram_active = 0
        for layer in self.cortex.layers:
            if layer.engram is not None:
                engram_active += (
                    sum(p.numel() for p in layer.engram.key_proj.parameters())
                    + sum(p.numel() for p in layer.engram.val_proj.parameters())
                    + sum(p.numel() for p in layer.engram.key_norm.parameters())
                    + sum(p.numel() for p in layer.engram.hidden_norm.parameters())
                    + (
                        sum(p.numel() for p in layer.engram.causal_conv.parameters())
                        if layer.engram.causal_conv is not None
                        else 0
                    )
                    + 4 * layer.engram.d_engram
                )

        cortex_mtp_params = (
            sum(p.numel() for p in self.cortex.mtp_block.parameters())
            + sum(p.numel() for p in self.cortex.mtp_hidden_norm.parameters())
            + sum(p.numel() for p in self.cortex.mtp_emb_norm.parameters())
            + sum(p.numel() for p in self.cortex.mtp_combine.parameters())
        )
        cortex_head_params = (
            sum(p.numel() for p in self.cortex.in_proj.parameters())
            + sum(p.numel() for p in self.cortex.out_norm.parameters())
            + sum(p.numel() for p in self.cortex.cortex_to_emb.parameters())
            + 1
        )
        active_cortex_step = (
            emb_params
            + cortex_attn_params
            + cortex_shared_params
            + moe_active_routed
            + engram_active
            + titans_params
            + cortex_head_params
            + cortex_mtp_params
        )
        active_stem_plus_cortex = active_cortex_step + stem_params

        return {
            "total": total_params,
            "embed": emb_params,
            "stem": stem_params,
            "cortex": cortex_params,
            "cortex_attn": cortex_attn_params,
            "cortex_shared": cortex_shared_params,
            "cortex_moe_routed": moe_routed_params,
            "cortex_mtp": cortex_mtp_params,
            "engram": engram_params,
            "titans": titans_params,
            "active_cortex_step": active_cortex_step,
            "active_stem_plus_cortex": active_stem_plus_cortex,
        }

    def optimizer_sidecar_path(self, path: str | Path) -> Path:
        return Path(f"{path}.opt.pt")

    def save_checkpoint(
        self,
        path: str | Path,
        extra_meta: dict | None = None,
        optimizer_state: dict | None = None,
        scaler_state: dict | None = None,
        optimizer_type: str = "apollo",
    ) -> None:
        """
        Write the model checkpoint, and - when `optimizer_state` is given - a sibling
        `<ckpt>.opt.pt`. Both are written atomically. Keeping them as two files makes an
        interrupted Colab copy non-destructive: the 2 GB model never waits on the optimizer.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        experts_per_layer = [len(layer.moe.experts) for layer in self.cortex.layers]
        engram_overflow = {
            int(idx): int(layer.engram.overflow_slots)
            for idx, layer in enumerate(self.cortex.layers)
            if layer.engram is not None and layer.engram.overflow_slots > 0
        }
        payload = {
            "format_version": 2,
            "config": self.cfg.to_dict(),
            "experts_per_layer": experts_per_layer,
            "engram_overflow": engram_overflow,
            "model_state": self.state_dict(),
            "extra_meta": extra_meta or {},
        }
        # Store physical bank sizes separately from the original Top-P slots.
        # Non-elastic v2 checkpoints retain exactly their old format.
        elastic_slots = {
            i: layer.moe.n_experts
            for i, layer in enumerate(self.cortex.layers)
            if layer.moe.expert_map is not None
        }
        if elastic_slots:
            payload["elastic_slots"] = elastic_slots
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
            opt_path = self.optimizer_sidecar_path(path)
            opt_tmp = opt_path.with_suffix(opt_path.suffix + ".tmp")
            torch.save(opt_payload, opt_tmp)
            os.replace(opt_tmp, opt_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["HuesV2Model", dict]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != 2:
            raise ValueError("Invalid or unsupported HuesV2 checkpoint format")
        cfg = HuesV2Config.from_dict(payload["config"])
        model = cls(cfg).to(map_location)

        experts_per_layer = payload.get("experts_per_layer", [])
        elastic_slots = payload.get("elastic_slots", {})
        if elastic_slots:
            # Validate before growing any modules, including when a legacy
            # sleep cycle increased the number of slots before the first edit.
            if cfg.moe_routing != ROUTING_TOPP or len(experts_per_layer) != len(model.cortex.layers):
                raise ValueError("Invalid elastic checkpoint configuration")
            for idx, slots in elastic_slots.items():
                router = payload["model_state"].get(f"cortex.layers.{idx}.moe.router.weight")
                if router is None or router.shape[0] != slots or slots < cfg.cortex_n_experts:
                    raise ValueError("Invalid elastic checkpoint slot count")
                if not 1 <= experts_per_layer[idx] <= 2 * slots:
                    raise ValueError("Invalid elastic checkpoint bank size")
            if sum(experts_per_layer[i] for i in elastic_slots) != sum(elastic_slots.values()):
                raise ValueError("Elastic checkpoint violates the fixed FFN budget")
        for idx, target_n in enumerate(experts_per_layer):
            moe = model.cortex.layers[idx].moe
            slots = int(elastic_slots.get(idx, target_n))
            while moe.n_experts < slots:
                moe.grow_expert_from_residual(None)
            if idx in elastic_slots:
                moe.expert_map = ExpertMap(slots, moe.d_model, moe.router.weight.device)
                del moe.experts[target_n:]
                while len(moe.experts) < target_n:
                    moe.experts.append(SwiGLU(moe.d_model, moe.expert_d_ff).to(map_location))

        engram_overflow = payload.get("engram_overflow", {})
        for idx_key, ov_slots in engram_overflow.items():
            layer = model.cortex.layers[int(idx_key)]
            if layer.engram is not None and int(ov_slots) > 0:
                layer.engram.expand_capacity(int(ov_slots))

        state = payload["model_state"]
        # HuesV2.1 added router buffers that HuesV2.0 checkpoints cannot contain. They are
        # pure bookkeeping (calibrated threshold + diagnostics) and are initialised from the
        # config, so their absence is not an error. Every OTHER missing or unexpected key is
        # still a hard failure - a silently half-loaded 500M checkpoint is much worse than a
        # crash. This keeps old `hues_500m.pt` usable without weakening the loader.
        mine = model.state_dict()
        missing = [k for k in mine if k not in state]
        unexpected = [k for k in state if k not in mine]
        # `difficulty_proj` is an optional HuesV2.1 head, zero-initialised: a checkpoint that
        # predates it must still load (the head then stays neutral instead of breaking routing).
        optional_prefixes = tuple(NEW_ROUTER_BUFFERS) + (".difficulty_proj.",)
        bad_missing = [
            k for k in missing if not any(k.endswith(p) or p in k for p in optional_prefixes)
        ]
        if bad_missing or unexpected:
            raise RuntimeError(
                "checkpoint does not match the model: "
                f"missing={bad_missing[:5]} unexpected={unexpected[:5]}"
            )
        model.load_state_dict(state, strict=False)
        for idx in elastic_slots:
            moe = model.cortex.layers[idx].moe
            moe.expert_map.validate(len(moe.experts))
        if missing:
            print(f"[ckpt] {len(missing)} new router buffer(s) initialised from config")
        # The threshold router's `b_e` in the checkpoint was fitted by the training run. The
        # constructor arms calibration (`_needs_calibration`), and that flag is not part of the
        # state dict, so without this a loaded 2.1 checkpoint would silently re-calibrate its
        # thresholds on the first chat/eval batch and route like a different model.
        if cfg.moe_routing == ROUTING_THRESHOLD:
            for layer in model.cortex.layers:
                layer.moe._needs_calibration = False
        return model, payload.get("extra_meta", {})
