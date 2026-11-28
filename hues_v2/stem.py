"""Part 1: HuesV2 Brainstem (Recurrent Looped Core + MoR + Coconut CoT + MTP + Bridge)."""

from dataclasses import dataclass
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HuesV2Config
from .layers import OuroTransformerBlock, RMSNorm


@dataclass
class StemOutput:
    hidden: torch.Tensor                  # [B, T, d_stem]
    bridge: torch.Tensor                  # [B, T, d_cortex]
    logits: torch.Tensor | None = None    # [B, T, vocab_size]
    mtp_logits: list[torch.Tensor] | None = None
    loops_used: int = 1
    ponder_loss: torch.Tensor | None = None
    kv_caches: dict | None = None


class HuesV2Brainstem(nn.Module):
    """
    Compact L3-resident recurrent planner (~27.5M non-embedding weights in 500M preset).
    Combines Prelude -> MoR Recurrent Core -> Coda -> Coconut Latent CoT -> MTP -> Cortex Bridge.
    """

    def __init__(self, cfg: HuesV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_stem = cfg.d_stem

        self.in_proj = (
            nn.Identity()
            if cfg.d_emb == cfg.d_stem
            else nn.Linear(cfg.d_emb, cfg.d_stem, bias=False)
        )

        self.prelude = nn.ModuleList(
            [
                OuroTransformerBlock(
                    dim=cfg.d_stem,
                    n_heads=cfg.stem_heads,
                    n_kv_heads=cfg.stem_kv_heads,
                    d_ff=cfg.stem_d_ff,
                    max_seq_len=cfg.max_seq_len,
                    rope_theta=cfg.rope_theta,
                    norm_eps=cfg.norm_eps,
                )
                for _ in range(cfg.stem_prelude_layers)
            ]
        )
        self.core = nn.ModuleList(
            [
                OuroTransformerBlock(
                    dim=cfg.d_stem,
                    n_heads=cfg.stem_heads,
                    n_kv_heads=cfg.stem_kv_heads,
                    d_ff=cfg.stem_d_ff,
                    max_seq_len=cfg.max_seq_len,
                    rope_theta=cfg.rope_theta,
                    norm_eps=cfg.norm_eps,
                )
                for _ in range(cfg.stem_core_layers)
            ]
        )
        self.coda = nn.ModuleList(
            [
                OuroTransformerBlock(
                    dim=cfg.d_stem,
                    n_heads=cfg.stem_heads,
                    n_kv_heads=cfg.stem_kv_heads,
                    d_ff=cfg.stem_d_ff,
                    max_seq_len=cfg.max_seq_len,
                    rope_theta=cfg.rope_theta,
                    norm_eps=cfg.norm_eps,
                )
                for _ in range(cfg.stem_coda_layers)
            ]
        )

        # Mixture-of-Recursions (MoR) per-token exit router + loop step conditioning
        self.loop_step_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.exit_gate = nn.Linear(cfg.d_stem, 1)
        nn.init.zeros_(self.exit_gate.bias)

        # Coconut continuous latent thought transition
        self.thought_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.thought_proj = nn.Linear(cfg.d_stem, cfg.d_stem, bias=False)

        # Multi-Token Prediction (MTP): 1 shared lightweight block + step projections
        self.mtp_block = OuroTransformerBlock(
            dim=cfg.d_stem,
            n_heads=cfg.stem_heads,
            n_kv_heads=cfg.stem_kv_heads,
            d_ff=cfg.stem_d_ff,
            max_seq_len=cfg.max_seq_len,
            rope_theta=cfg.rope_theta,
            norm_eps=cfg.norm_eps,
        )
        self.mtp_hidden_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.mtp_emb_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.mtp_combine = nn.Linear(cfg.d_stem * 2, cfg.d_stem, bias=False)

        # Output norms and Cortex bridge
        self.out_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.stem_to_emb = (
            nn.Identity()
            if cfg.d_stem == cfg.d_emb
            else nn.Linear(cfg.d_stem, cfg.d_emb, bias=False)
        )
        self.bridge_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.bridge_proj = nn.Linear(cfg.d_stem, cfg.d_cortex, bias=False)

    def _run_block_list(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        past_kvs: list | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list | None]:
        next_kvs = [] if use_cache else None
        for i, block in enumerate(blocks):
            pkv = past_kvs[i] if past_kvs is not None else None
            x, nkv = block(
                x,
                past_kv=pkv,
                use_cache=use_cache,
                key_padding_mask=key_padding_mask,
            )
            if use_cache and next_kvs is not None:
                next_kvs.append(nkv)
        return x, next_kvs

    def forward(
        self,
        token_embeds: torch.Tensor,
        embed_weight: torch.Tensor,
        num_loops: int | None = None,
        future_embeds: list[torch.Tensor] | None = None,
        past_caches: dict | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> StemOutput:
        """
        Forward pass through Prelude -> Adaptive MoR Core -> Coda -> MTP & Bridge.
        token_embeds: [B, T, d_emb]
        embed_weight: [vocab_size, d_emb] tied projection weight
        """
        x = self.in_proj(token_embeds)
        bsz, seq_len, _ = x.shape

        # Choose loop depth: random depth during training for recurrent-depth robustness
        if num_loops is None:
            if self.training and self.cfg.stem_max_loops > 1:
                loops = random.randint(1, self.cfg.stem_max_loops)
            else:
                loops = self.cfg.stem_max_loops
        else:
            loops = max(1, min(num_loops, self.cfg.stem_max_loops))

        prelude_past = past_caches.get("prelude") if past_caches else None
        x, prelude_next = self._run_block_list(
            self.prelude,
            x,
            past_kvs=prelude_past,
            use_cache=use_cache,
            key_padding_mask=key_padding_mask,
        )

        # Recurrent Core with Mixture-of-Recursions (MoR) soft/early exit
        accum = torch.zeros_like(x)
        remaining = torch.ones((bsz, seq_len, 1), device=x.device, dtype=x.dtype)
        ponder_cost = x.new_zeros(())
        detach_before = max(0, loops - self.cfg.stem_bptt_loops)
        loops_executed = 0

        core_caches_in = past_caches.get("core") if past_caches else None
        core_caches_out = [] if use_cache else None

        for step in range(loops):
            if self.training and step == detach_before and step > 0:
                x = x.detach()
                accum = accum.detach()
                remaining = remaining.detach()

            # During MoR, core KV caches are tracked per loop step if caching is enabled
            step_past = (
                core_caches_in[step]
                if (core_caches_in is not None and step < len(core_caches_in))
                else None
            )
            x_step, step_next = self._run_block_list(
                self.core,
                x,
                past_kvs=step_past,
                use_cache=use_cache,
                key_padding_mask=key_padding_mask,
            )
            if use_cache and core_caches_out is not None:
                core_caches_out.append(step_next)

            loops_executed += 1
            halt_prob = torch.sigmoid(self.exit_gate(self.loop_step_norm(x_step)))

            if step == loops - 1:
                accum = accum + remaining * x_step
                ponder_cost = ponder_cost + remaining.mean()
                x = accum
                break

            step_weight = remaining * halt_prob
            accum = accum + step_weight * x_step
            remaining = remaining * (1.0 - halt_prob)
            ponder_cost = ponder_cost + remaining.mean()
            x = x_step

            # Real early exit at inference when all tokens have converged
            if (
                not self.training
                and not use_cache
                and float(remaining.max().item()) < (1.0 - self.cfg.mor_exit_threshold)
            ):
                x = accum + remaining * x_step
                break

        coda_past = past_caches.get("coda") if past_caches else None
        x, coda_next = self._run_block_list(
            self.coda,
            x,
            past_kvs=coda_past,
            use_cache=use_cache,
            key_padding_mask=key_padding_mask,
        )

        normed = self.out_norm(x)
        logits = F.linear(self.stem_to_emb(normed), embed_weight)
        bridge = self.bridge_proj(self.bridge_norm(x))

        # Multi-Token Prediction (MTP) auxiliary heads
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
                    F.linear(self.stem_to_emb(self.out_norm(h_mtp)), embed_weight)
                )

        next_caches = (
            {"prelude": prelude_next, "core": core_caches_out, "coda": coda_next}
            if use_cache
            else None
        )

        return StemOutput(
            hidden=x,
            bridge=bridge,
            logits=logits,
            mtp_logits=mtp_logits,
            loops_used=loops_executed,
            ponder_loss=ponder_cost,
            kv_caches=next_caches,
        )

    @torch.no_grad()
    def think_latents(
        self,
        prompt_embeds: torch.Tensor,
        embed_weight: torch.Tensor,
        n_thoughts: int | None = None,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, StemOutput]:
        """
        Coconut-style continuous latent reasoning:
        Feeds the last hidden state back as continuous thought embeddings without token decoding.
        Returns (augmented_stem_embeds, thought_bridge_vectors, final_stem_out).
        """
        steps = self.cfg.latent_cot_steps if n_thoughts is None else n_thoughts
        cur_embeds = prompt_embeds
        out = self.forward(cur_embeds, embed_weight, num_loops=num_loops)

        if steps <= 0:
            return cur_embeds, out.bridge[:, -1:, :], out

        thought_bridges = []
        for _ in range(steps):
            last_h = out.hidden[:, -1:, :]
            thought_vec = self.thought_proj(self.thought_norm(last_h))
            if self.cfg.d_emb != self.cfg.d_stem:
                thought_emb = self.stem_to_emb(thought_vec)
            else:
                thought_emb = thought_vec
            cur_embeds = torch.cat((cur_embeds, thought_emb), dim=1)
            out = self.forward(cur_embeds, embed_weight, num_loops=num_loops)
            thought_bridges.append(out.bridge[:, -1:, :])

        return cur_embeds, torch.cat(thought_bridges, dim=1), out

    @torch.no_grad()
    def draft_tokens(
        self,
        prefix_embeds: torch.Tensor,
        embed_weight: torch.Tensor,
        n_draft: int = 3,
        temperature: float = 0.0,
    ) -> list[int]:
        """Fast autoregressive + MTP draft generation in L3-sized Stem for Speculative Decoding."""
        drafted: list[int] = []
        cur_embeds = prefix_embeds
        out = self.forward(cur_embeds, embed_weight, num_loops=min(2, self.cfg.stem_max_loops))
        next_logits = out.logits[:, -1, :]

        for _ in range(n_draft):
            if temperature <= 0.0:
                tok = int(torch.argmax(next_logits, dim=-1).item())
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                tok = int(torch.multinomial(probs, num_samples=1).item())
            drafted.append(tok)

            tok_emb = F.embedding(
                torch.tensor([[tok]], device=prefix_embeds.device), embed_weight
            )
            if len(drafted) < n_draft:
                # Fast MTP step without re-running full Stem stack when n_draft > 1
                h_mtp = out.hidden[:, -1:, :]
                e_proj = self.in_proj(tok_emb)
                combined = self.mtp_combine(
                    torch.cat(
                        (self.mtp_hidden_norm(h_mtp), self.mtp_emb_norm(e_proj)),
                        dim=-1,
                    )
                )
                h_next, _ = self.mtp_block(combined, use_cache=False)
                out = StemOutput(hidden=h_next, bridge=out.bridge)
                next_logits = F.linear(
                    self.stem_to_emb(self.out_norm(h_next)), embed_weight
                )[:, -1, :]
        return drafted
