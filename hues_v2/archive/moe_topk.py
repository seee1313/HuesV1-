"""ARCHIVE: HuesV2.0 routing (top-k softmax MoE), kept verbatim, frozen.

HuesV2.1 moved to `hues_v2/moe.py` (per-expert sigmoid "фейсконтроль"). This module is
kept unmodified so that:

* pre-2.1 checkpoints can still be inspected / explained with `HuesV2.0` semantics;
* the old and the new router can be benchmarked against each other on identical weights
  (`scripts/ab_moe.py`);
* no design decision is lost - the code below is literally what shipped in PR #13.

Do not add features here. New routing work goes to `hues_v2/moe.py`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import SwiGLU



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


