"""Part 1: Associative & Tag-Guided HuesV2 Brainstem (no text vocabulary head)."""

from dataclasses import dataclass
import random
import torch
import torch.nn as nn

from .config import HuesV2Config
from .layers import OuroTransformerBlock, RMSNorm


@dataclass
class StemOutput:
    hidden: torch.Tensor                  # [B, T, d_stem]
    bridge: torch.Tensor                  # [B, T, d_cortex]
    tag_logits: torch.Tensor              # [B, T, num_tags]
    tag_probs: torch.Tensor               # [B, T, num_tags]
    assoc_query: torch.Tensor             # [B, T, d_emb]
    loops_used: int = 1
    ponder_loss: torch.Tensor | None = None
    kv_caches: dict | None = None


class HuesV2Brainstem(nn.Module):
    """
    Non-verbal associative & tag-guided Brainstem (~25.1M weights in 500M preset).
    Never emits words directly; instead outputs:
      1. Causal Bridge conditioning into Cortex
      2. Multi-label intent/domain tags + Router Prior for MoE expert selection
      3. Associative retrieval query vector for EpisodeArchive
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

        # Mixture-of-Recursions (MoR) per-token exit router
        self.loop_step_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.exit_gate = nn.Linear(cfg.d_stem, 1)
        nn.init.zeros_(self.exit_gate.bias)

        # Continuous latent association steps (Coconut-style)
        self.thought_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.thought_proj = nn.Linear(cfg.d_stem, cfg.d_stem, bias=False)

        # Non-verbal output heads: tags, Cortex Bridge, and Archive associative query
        self.tag_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.tag_head = nn.Linear(cfg.d_stem, cfg.num_tags, bias=True)
        nn.init.normal_(self.tag_head.weight, std=0.02)
        nn.init.constant_(self.tag_head.bias, -1.0)

        self.bridge_norm = RMSNorm(cfg.d_stem, eps=cfg.norm_eps)
        self.bridge_proj = nn.Linear(cfg.d_stem, cfg.d_cortex, bias=False)

        self.assoc_query_proj = nn.Linear(cfg.d_stem, cfg.d_emb, bias=False)

    def _run_block_list(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        past_kvs: list | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list | None]:
        next_kvs = [] if use_cache else None
        can_ckpt = (
            self.cfg.use_grad_checkpoint
            and self.training
            and not use_cache
            and torch.is_grad_enabled()
        )
        for i, block in enumerate(blocks):
            pkv = past_kvs[i] if past_kvs is not None else None
            if can_ckpt:
                def _run_blk(
                    h_in: torch.Tensor,
                    _blk: OuroTransformerBlock = block,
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
                x, nkv = block(
                    x,
                    past_kv=pkv,
                    use_cache=use_cache,
                    key_padding_mask=key_padding_mask,
                )
            if use_cache and next_kvs is not None:
                next_kvs.append(nkv)
        return x, next_kvs

    def _forward_stem_vecs(
        self,
        stem_vecs: torch.Tensor,
        num_loops: int | None = None,
        past_caches: dict | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> StemOutput:
        x = stem_vecs
        bsz, seq_len, _ = x.shape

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

            if (
                not self.training
                and not use_cache
                and num_loops is None
                and seq_len == 1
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

        tag_logits = self.tag_head(self.tag_norm(x))
        tag_probs = torch.sigmoid(tag_logits)
        bridge = self.bridge_proj(self.bridge_norm(x))
        assoc_query = self.assoc_query_proj(self.tag_norm(x))

        next_caches = (
            {"prelude": prelude_next, "core": core_caches_out, "coda": coda_next}
            if use_cache
            else None
        )

        return StemOutput(
            hidden=x,
            bridge=bridge,
            tag_logits=tag_logits,
            tag_probs=tag_probs,
            assoc_query=assoc_query,
            loops_used=loops_executed,
            ponder_loss=ponder_cost,
            kv_caches=next_caches,
        )

    def forward(
        self,
        token_embeds: torch.Tensor,
        num_loops: int | None = None,
        past_caches: dict | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> StemOutput:
        """
        Compute causal Brainstem Bridge, Tag probabilities, and Associative Query.
        """
        stem_vecs = self.in_proj(token_embeds)
        return self._forward_stem_vecs(
            stem_vecs,
            num_loops=num_loops,
            past_caches=past_caches,
            use_cache=use_cache,
            key_padding_mask=key_padding_mask,
        )

    @torch.no_grad()
    def think_associations(
        self,
        prompt_embeds: torch.Tensor,
        n_thoughts: int | None = None,
        num_loops: int | None = None,
    ) -> tuple[torch.Tensor, StemOutput]:
        """
        Run continuous latent association steps on prompt_embeds without generating words.
        Returns (thought_bridges [B, n_thoughts, d_cortex], final_stem_out).
        """
        steps = self.cfg.latent_cot_steps if n_thoughts is None else n_thoughts
        cur_vecs = self.in_proj(prompt_embeds)
        out = self._forward_stem_vecs(cur_vecs, num_loops=num_loops)

        if steps <= 0:
            return out.bridge[:, -1:, :], out

        thought_bridges: list[torch.Tensor] = []
        for _ in range(steps):
            last_h = out.hidden[:, -1:, :]
            thought_vec = self.thought_proj(self.thought_norm(last_h))
            cur_vecs = torch.cat((cur_vecs, thought_vec), dim=1)
            out = self._forward_stem_vecs(cur_vecs, num_loops=num_loops)
            thought_bridges.append(out.bridge[:, -1:, :])

        return torch.cat(thought_bridges, dim=1), out
