"""APOLLO-style memory-efficient optimizer for 16GB RAM LLM training."""

import math
import torch
from torch.optim import Optimizer


class ApolloOptimizer(Optimizer):
    """
    Approximated Gradient Scaling for Memory-Efficient LLM Optimization (APOLLO).
    Maintains Adam moments only inside a low-rank random-projected subspace for large
    2D matrices, cutting optimizer state RAM dramatically while retaining AdamW-like convergence.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        rank: int = 16,
        proj_update_interval: int = 200,
        scale_clip: float = 10.0,
        min_dim_for_proj: int = 32,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if rank < 1:
            raise ValueError(f"Invalid projection rank: {rank}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            rank=rank,
            proj_update_interval=proj_update_interval,
            scale_clip=scale_clip,
            min_dim_for_proj=min_dim_for_proj,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _make_projection(
        in_dim: int,
        rank: int,
        seed: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        proj = torch.randn((in_dim, rank), generator=gen, dtype=torch.float32)
        proj = proj / math.sqrt(rank)
        return proj.to(device=device, dtype=dtype)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            rank_cfg = group["rank"]
            interval = group["proj_update_interval"]
            scale_clip = group["scale_clip"]
            min_dim = group["min_dim_for_proj"]

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("ApolloOptimizer does not support sparse gradients")

                state = self.state[p]
                use_apollo = p.ndim == 2 and min(p.shape) >= min_dim and max(p.shape) > rank_cfg

                if len(state) == 0:
                    state["step"] = 0
                    if use_apollo:
                        m, n = p.shape
                        eff_rank = min(rank_cfg, min(m, n))
                        # Project along the smaller axis to keep subspace state minimal
                        proj_left = m <= n
                        outer_dim = m if proj_left else n
                        inner_dim = n if proj_left else m
                        state["proj_left"] = proj_left
                        state["eff_rank"] = eff_rank
                        state["proj_seed"] = 1337 + p_idx * 7919
                        state["exp_avg"] = torch.zeros(
                            (outer_dim, eff_rank), device=p.device, dtype=torch.float32
                        )
                        state["exp_avg_sq"] = torch.zeros(
                            (outer_dim, eff_rank), device=p.device, dtype=torch.float32
                        )
                        state["inner_dim"] = inner_dim
                    else:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_num = state["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                grad_f = grad.float()
                bc1 = 1.0 - beta1 ** step_num
                bc2 = 1.0 - beta2 ** step_num

                if not use_apollo:
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_f, grad_f, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)
                    continue

                # Periodic refresh of random projection seed
                if interval > 0 and step_num % interval == 1:
                    state["proj_seed"] = (state["proj_seed"] * 1103515245 + 12345) & 0x7FFFFFFF

                proj_left = state["proj_left"]
                eff_rank = state["eff_rank"]
                inner_dim = state["inner_dim"]
                proj = self._make_projection(
                    inner_dim, eff_rank, state["proj_seed"], p.device, torch.float32
                )

                g_mat = grad_f if proj_left else grad_f.t()  # [outer_dim, inner_dim]
                g_sub = g_mat @ proj  # [outer_dim, eff_rank]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(g_sub, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g_sub, g_sub, value=1.0 - beta2)

                m_hat = exp_avg / bc1
                v_hat = exp_avg_sq / bc2
                u_sub = m_hat / (v_hat.sqrt() + eps)

                if eff_rank == 1:
                    # APOLLO-Mini tensor-wise scaling
                    scale_factor = (
                        u_sub.norm() / (g_sub.norm() + eps)
                    ).clamp(max=scale_clip)
                    scaled_grad = g_mat * scale_factor
                else:
                    # Channel-wise adaptive gradient scaling
                    ch_scale = (
                        u_sub.norm(dim=1, keepdim=True)
                        / (g_sub.norm(dim=1, keepdim=True) + eps)
                    ).clamp(max=scale_clip)
                    scaled_grad = g_mat * ch_scale

                update = scaled_grad if proj_left else scaled_grad.t()
                p.add_(update.to(p.dtype), alpha=-lr)

        return loss
