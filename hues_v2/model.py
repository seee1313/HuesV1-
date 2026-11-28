"""Full HuesV2 two-stage architecture: Brainstem + Large Sparse Cortex + Speculative Decoding."""

import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HuesV2Config
from .cortex import CortexOutput, HuesV2Cortex
from .stem import HuesV2Brainstem, StemOutput
from .titans import TitansState


class HuesV2Model(nn.Module):
    """
    HuesV2 hybrid architecture:
    - Shared factorized Byte-BPE embedding
    - Brainstem (looped MoR + Coconut CoT + MTP + Cortex Bridge)
    - Cortex (GQA + DeepSeekMoE Aux-Loss-Free + Engram O(1) memory + Titans LTM)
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
        pad_id: int = 0,
        stem_loops: int | None = None,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
        update_moe_bias: bool = True,
    ) -> dict:
        token_embeds = self.embed(input_ids)
        seq_len = input_ids.shape[1]

        # Prepare future embeddings for Stem Multi-Token Prediction (MTP)
        future_embeds: list[torch.Tensor] = []
        max_mtp = max(0, self.cfg.stem_mtp_steps - 1)
        if targets is not None and max_mtp > 0 and seq_len > 1:
            for offset in range(1, max_mtp + 1):
                if seq_len <= offset:
                    break
                shifted_ids = torch.zeros_like(input_ids)
                shifted_ids[:, :-offset] = input_ids[:, offset:]
                future_embeds.append(self.embed(shifted_ids))

        key_padding_mask = (input_ids != pad_id) if (input_ids == pad_id).any() else None

        stem_out: StemOutput = self.stem(
            token_embeds,
            self.embed.weight,
            num_loops=stem_loops,
            future_embeds=future_embeds or None,
            key_padding_mask=key_padding_mask,
        )

        cortex_out: CortexOutput = self.cortex(
            token_embeds,
            self.embed.weight,
            bridge=stem_out.bridge,
            token_ids=input_ids,
            key_padding_mask=key_padding_mask,
            titans_states=titans_states,
            update_titans=update_titans,
            update_moe_bias=update_moe_bias and self.training,
        )

        result: dict = {
            "logits": cortex_out.logits,
            "stem_logits": stem_out.logits,
            "stem_loops": stem_out.loops_used,
            "router_entropy": cortex_out.router_entropy,
            "expert_loads": cortex_out.expert_loads,
            "titans_states": cortex_out.titans_states,
            "hidden": cortex_out.hidden,
        }

        if targets is not None:
            vocab_sz = self.cfg.vocab_size
            cortex_loss = F.cross_entropy(
                cortex_out.logits.reshape(-1, vocab_sz),
                targets.reshape(-1),
                ignore_index=pad_id,
            )
            stem_loss = F.cross_entropy(
                stem_out.logits.reshape(-1, vocab_sz),
                targets.reshape(-1),
                ignore_index=pad_id,
            )

            mtp_loss = cortex_loss.new_zeros(())
            if stem_out.mtp_logits:
                for step_i, m_logits in enumerate(stem_out.mtp_logits, start=1):
                    if seq_len <= step_i:
                        continue
                    t_shifted = targets[:, step_i:].reshape(-1)
                    l_shifted = m_logits[:, :-step_i, :].reshape(-1, vocab_sz)
                    mtp_loss = mtp_loss + F.cross_entropy(
                        l_shifted, t_shifted, ignore_index=pad_id
                    )
                mtp_loss = mtp_loss / max(1, len(stem_out.mtp_logits))

            ponder = stem_out.ponder_loss if stem_out.ponder_loss is not None else 0.0
            total_loss = cortex_loss + 0.35 * stem_loss + 0.25 * mtp_loss + 0.01 * ponder

            result["loss"] = total_loss
            result["cortex_loss"] = cortex_loss
            result["stem_loss"] = stem_loss
            result["mtp_loss"] = mtp_loss

        return result

    @torch.no_grad()
    def _prefill_with_stem_bridge(
        self,
        prompt_ids: torch.Tensor,
        latent_steps: int | None = None,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
    ) -> tuple[CortexOutput, dict[int, TitansState] | None]:
        prompt_embeds = self.embed(prompt_ids)
        t_prompt = prompt_ids.shape[1]

        _, thought_bridges, stem_out = self.stem.think_latents(
            prompt_embeds,
            self.embed.weight,
            n_thoughts=latent_steps,
        )
        bridge = stem_out.bridge[:, :t_prompt, :].clone()
        if thought_bridges.numel() > 0:
            bridge[:, -1:, :] = bridge[:, -1:, :] + 0.5 * thought_bridges.mean(
                dim=1, keepdim=True
            )

        cortex_out = self.cortex(
            prompt_embeds,
            self.embed.weight,
            bridge=bridge,
            token_ids=prompt_ids,
            use_cache=True,
            titans_states=titans_states,
            update_titans=update_titans,
            update_moe_bias=False,
        )
        return cortex_out, cortex_out.titans_states

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        eos_id: int | None = 2,
        latent_steps: int | None = None,
        speculative: bool = True,
        draft_steps: int = 3,
        titans_states: dict[int, TitansState] | None = None,
        update_titans: bool = False,
    ) -> tuple[torch.Tensor, dict[int, TitansState] | None]:
        """
        Autoregressive decoding with Cortex KV-cache and optional Stem->Cortex Speculative Decoding.
        Note: for temperature == 0.0 (greedy), speculative=True guarantees identical output to speculative=False.
        """
        if prompt_ids.shape[0] != 1:
            raise ValueError("generate() currently expects batch_size=1")
        was_training = self.training
        self.eval()

        try:
            prefill_out, cur_titans = self._prefill_with_stem_bridge(
                prompt_ids,
                latent_steps=latent_steps,
                titans_states=titans_states,
                update_titans=update_titans,
            )
            kv_caches = prefill_out.kv_caches
            first_tok = self._sample_from_logits(
                prefill_out.logits[:, -1, :], temperature=temperature, top_k=top_k
            )

            generated: list[int] = [first_tok]
            all_tokens = torch.cat(
                (prompt_ids, torch.tensor([[first_tok]], device=prompt_ids.device)), dim=1
            )

            if eos_id is not None and first_tok == eos_id:
                return all_tokens, cur_titans

            while len(generated) < max_new_tokens:
                cur_tok = all_tokens[:, -1:]
                prev_toks = all_tokens[:, :-1]

                if not speculative or draft_steps < 1 or temperature > 0.0:
                    # Standard single-token cached Cortex step
                    step_out = self.cortex(
                        self.embed(cur_tok),
                        self.embed.weight,
                        bridge=None,
                        token_ids=cur_tok,
                        prev_tokens=prev_toks,
                        past_kvs=kv_caches,
                        use_cache=True,
                        titans_states=cur_titans,
                        update_titans=update_titans,
                        update_moe_bias=False,
                    )
                    kv_caches = step_out.kv_caches
                    cur_titans = step_out.titans_states
                    nxt = self._sample_from_logits(
                        step_out.logits[:, -1, :],
                        temperature=temperature,
                        top_k=top_k,
                    )
                    generated.append(nxt)
                    all_tokens = torch.cat(
                        (all_tokens, torch.tensor([[nxt]], device=prompt_ids.device)),
                        dim=1,
                    )
                    if eos_id is not None and nxt == eos_id:
                        break
                else:
                    # Speculative Decoding (greedy exact): Stem drafts K tokens, Cortex verifies in 1 batch
                    remaining_budget = max_new_tokens - len(generated)
                    k_draft = min(draft_steps, remaining_budget)
                    ctx_tail = all_tokens[:, -min(64, all_tokens.shape[1]) :]
                    drafted = self.stem.draft_tokens(
                        self.embed(ctx_tail),
                        self.embed.weight,
                        n_draft=k_draft,
                        temperature=0.0,
                    )

                    verify_ids = torch.tensor(
                        [[int(cur_tok.item()), *drafted]],
                        device=prompt_ids.device,
                        dtype=torch.long,
                    )
                    past_len = kv_caches[0][0].shape[2]
                    verify_out = self.cortex(
                        self.embed(verify_ids),
                        self.embed.weight,
                        bridge=None,
                        token_ids=verify_ids,
                        prev_tokens=prev_toks,
                        past_kvs=kv_caches,
                        use_cache=True,
                        titans_states=cur_titans,
                        update_titans=update_titans,
                        update_moe_bias=False,
                    )
                    cur_titans = verify_out.titans_states

                    accepted: list[int] = []
                    hit_eos = False
                    for i, d_tok in enumerate(drafted):
                        c_tok = int(torch.argmax(verify_out.logits[:, i, :], dim=-1).item())
                        accepted.append(c_tok)
                        if eos_id is not None and c_tok == eos_id:
                            hit_eos = True
                            break
                        if c_tok != d_tok:
                            break
                    else:
                        # All k_draft tokens matched! Bonus token from final verify position
                        if len(generated) + len(accepted) < max_new_tokens:
                            bonus = int(
                                torch.argmax(verify_out.logits[:, len(drafted), :], dim=-1).item()
                            )
                            accepted.append(bonus)
                            if eos_id is not None and bonus == eos_id:
                                hit_eos = True

                    # Keep KV entries corresponding to tokens fed as inputs so far:
                    # before next loop iteration, last accepted token hasn't been consumed by Cortex yet
                    # unless all draft tokens were consumed and bonus was emitted (then last consumed is drafted[-1])
                    n_acc = len(accepted)
                    # Tokens processed in verify_ids: [cur_tok, drafted[0], ..., drafted[k-1]]
                    # Tokens that stay in KV cache before next step's cur_tok (= accepted[-1]):
                    # We consumed cur_tok + accepted[:-1] = n_acc positions!
                    keep_kv_len = past_len + n_acc
                    kv_caches = [
                        (k[:, :, :keep_kv_len, :], v[:, :, :keep_kv_len, :])
                        for (k, v) in verify_out.kv_caches
                    ]

                    generated.extend(accepted)
                    acc_tensor = torch.tensor([accepted], device=prompt_ids.device, dtype=torch.long)
                    all_tokens = torch.cat((all_tokens, acc_tensor), dim=1)
                    if hit_eos:
                        break

            return all_tokens, cur_titans
        finally:
            if was_training:
                self.train()

    @staticmethod
    def _sample_from_logits(
        logits: torch.Tensor, temperature: float = 0.0, top_k: int = 40
    ) -> int:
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
            layer_routed = sum(p.numel() for p in layer.moe.experts.parameters()) + sum(
                p.numel() for p in layer.moe.router.parameters()
            )
            moe_routed_params += layer_routed
            k = min(layer.moe.top_k, len(layer.moe.experts))
            if len(layer.moe.experts) > 0:
                per_exp = sum(p.numel() for p in layer.moe.experts[0].parameters())
                moe_active_routed += k * per_exp + sum(
                    p.numel() for p in layer.moe.router.parameters()
                )
            if layer.engram is not None:
                engram_params += sum(p.numel() for p in layer.engram.parameters())
            if layer.titans is not None:
                titans_params += sum(p.numel() for p in layer.titans.parameters())

        # Active Engram per token = projections/norms/conv + tiny lookup (not entire table)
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

        cortex_head_params = (
            sum(p.numel() for p in self.cortex.in_proj.parameters())
            + sum(p.numel() for p in self.cortex.out_norm.parameters())
            + sum(p.numel() for p in self.cortex.cortex_to_emb.parameters())
            + 1  # bridge_gate
        )
        active_cortex_step = (
            emb_params
            + cortex_attn_params
            + cortex_shared_params
            + moe_active_routed
            + engram_active
            + titans_params
            + cortex_head_params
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
            "engram": engram_params,
            "titans": titans_params,
            "active_cortex_step": active_cortex_step,
            "active_stem_plus_cortex": active_stem_plus_cortex,
        }

    def save_checkpoint(self, path: str | Path, extra_meta: dict | None = None) -> None:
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
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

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

        # Reconstruct any grown MoE experts or Engram overflow tables before strict load
        experts_per_layer = payload.get("experts_per_layer", [])
        for idx, target_n in enumerate(experts_per_layer):
            layer = model.cortex.layers[idx]
            while len(layer.moe.experts) < int(target_n):
                layer.moe.grow_expert_from_residual(None)

        engram_overflow = payload.get("engram_overflow", {})
        for idx_key, ov_slots in engram_overflow.items():
            layer = model.cortex.layers[int(idx_key)]
            if layer.engram is not None and int(ov_slots) > 0:
                layer.engram.expand_capacity(int(ov_slots))

        model.load_state_dict(payload["model_state"], strict=True)
        return model, payload.get("extra_meta", {})
