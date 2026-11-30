"""APOLLO-style memory-efficient optimizer for 16GB RAM LLM training."""

import math
from typing import Iterable
import torch
from torch.optim import Optimizer


@torch.no_grad()
def clip_grad_norm_safe(
    parameters: Iterable[torch.Tensor],
    max_norm: float = 1.0,
) -> float:
    """
    Clip gradient L2 norm safely across both dense and sparse gradients
    regardless of PyTorch version.
    """
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0
    try:
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
        return float(norm)
    except RuntimeError:
        sq_total = 0.0
        coalesced_sparse: dict[int, torch.Tensor] = {}
        for p in params:
            g = p.grad
            if g is None:
                continue
            if g.is_sparse:
                g_sp = g.coalesce()
                coalesced_sparse[id(p)] = g_sp
                p.grad = g_sp
                vals = g_sp.values()
                sq_total += float(vals.float().pow(2).sum().item())
            else:
                sq_total += float(g.float().pow(2).sum().item())
        total_norm = math.sqrt(sq_total)
        if max_norm > 0 and total_norm > max_norm:
            coef = max_norm / (total_norm + 1e-6)
            for p in params:
                g = p.grad
                if g is not None:
                    g.mul_(coef)
        return total_norm


class ApolloOptimizer(Optimizer):
    """
    Approximated Gradient Scaling for Memory-Efficient LLM Optimization (APOLLO).
    - Dense 2D matrices: maintains Adam moments inside a cached low-rank subspace and
      scales gradients per channel so update RMS matches full AdamW.
    - Large sparse tables (vocab embeddings / Engram banks, dense or grad.is_sparse):
      uses 1D row-wise RMS scaling over active rows only, keeping optimizer memory tiny
      and avoiding dense gradient scans.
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
        scale_clip: float = 1e4,
        min_dim_for_proj: int = 32,
        max_dense_rows: int = 4096,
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
            max_dense_rows=max_dense_rows,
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
            max_dense_rows = group["max_dense_rows"]

            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if grad.is_sparse:
                    g_sp = grad.coalesce()
                    idx = g_sp.indices()[0]
                    vals = g_sp.values()
                    g_act = vals if vals.dtype == torch.float32 else vals.float()

                    if "row_sq" not in state:
                        state.clear()
                        state["step"] = 0
                        state["row_sq"] = torch.zeros(
                            (p.shape[0], 1), device=p.device, dtype=torch.float32
                        )

                    state["step"] += 1
                    if idx.numel() > 0:
                        bc2 = 1.0 - beta2 ** state["step"]
                        row_mean_sq = (g_act * g_act).mean(dim=1, keepdim=True)
                        row_sq = state["row_sq"]
                        row_sq_act = row_sq[idx].mul_(beta2).add_(row_mean_sq, alpha=1.0 - beta2)
                        row_sq[idx] = row_sq_act
                        denom = (row_sq_act / bc2).sqrt_().add_(eps)
                        p_sub = p[idx]
                        if wd != 0.0:
                            p_sub = p_sub * (1.0 - lr * wd)
                        p[idx] = p_sub - (lr * (g_act / denom)).to(p.dtype)
                    continue

                is_sparse_table = p.ndim == 2 and p.shape[0] > max_dense_rows
                use_apollo = (
                    (not is_sparse_table)
                    and p.ndim == 2
                    and min(p.shape) >= min_dim
                    and max(p.shape) > rank_cfg
                )

                if is_sparse_table:
                    if "row_sq" not in state:
                        state.clear()
                        state["step"] = 0
                        state["row_sq"] = torch.zeros(
                            (p.shape[0], 1), device=p.device, dtype=torch.float32
                        )
                elif use_apollo:
                    if "inner_dim" not in state or state.get("eff_rank") != min(rank_cfg, min(p.shape)):
                        state.clear()
                        state["step"] = 0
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
                        state["proj"] = None
                else:
                    if "exp_avg" not in state or "inner_dim" in state:
                        state.clear()
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                state["step"] += 1
                step_num = state["step"]

                grad_f = grad if grad.dtype == torch.float32 else grad.float()
                bc1 = 1.0 - beta1 ** step_num
                bc2 = 1.0 - beta2 ** step_num

                if is_sparse_table:
                    # Row-wise RMSProp only over rows with non-zero gradient
                    active_mask = (grad_f != 0).any(dim=1)
                    if active_mask.any():
                        g_act = grad_f[active_mask]
                        row_mean_sq = (g_act * g_act).mean(dim=1, keepdim=True)
                        row_sq = state["row_sq"]
                        row_sq_act = row_sq[active_mask].mul_(beta2).add_(
                            row_mean_sq, alpha=1.0 - beta2
                        )
                        row_sq[active_mask] = row_sq_act
                        denom = (row_sq_act / bc2).sqrt_().add_(eps)
                        p_sub = p[active_mask]
                        if wd != 0.0:
                            p_sub = p_sub * (1.0 - lr * wd)
                        p[active_mask] = p_sub - (lr * (g_act / denom)).to(p.dtype)
                    continue

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                if not use_apollo:
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad_f, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_f, grad_f, value=1.0 - beta2)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_size = lr / bc1
                    p.add_((exp_avg / denom).to(p.dtype), alpha=-step_size)
                    continue

                # Periodic refresh of random projection matrix (cached between intervals)
                should_refresh = (
                    state.get("proj") is None
                    or state["proj"].device != p.device
                    or (interval > 0 and step_num % interval == 1)
                )
                if should_refresh:
                    if interval > 0 and step_num % interval == 1:
                        state["proj_seed"] = (
                            state["proj_seed"] * 1103515245 + 12345
                        ) & 0x7FFFFFFF
                    state["proj"] = self._make_projection(
                        state["inner_dim"],
                        state["eff_rank"],
                        state["proj_seed"],
                        p.device,
                        torch.float32,
                    )

                proj_left = state["proj_left"]
                eff_rank = state["eff_rank"]
                inner_dim = state["inner_dim"]
                proj = state["proj"]

                g_mat = grad_f if proj_left else grad_f.t()  # [outer_dim, inner_dim]
                g_sub = g_mat @ proj  # [outer_dim, eff_rank]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.mul_(beta1).add_(g_sub, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g_sub, g_sub, value=1.0 - beta2)

                m_hat = exp_avg / bc1
                v_hat = exp_avg_sq / bc2
                u_sub = m_hat / (v_hat.sqrt_() + eps)

                if eff_rank == 1:
                    u_rms = torch.linalg.vector_norm(u_sub) / math.sqrt(max(1, u_sub.numel()))
                    g_rms = torch.linalg.vector_norm(g_mat) / math.sqrt(max(1, g_mat.numel()))
                    scale_factor = (u_rms / (g_rms + eps)).clamp(max=scale_clip)
                    scaled_grad = g_mat * scale_factor
                else:
                    # Match AdamW step RMS along the inner dimension: rms(g_mat * scale) == rms(u_sub)
                    u_rms = torch.linalg.vector_norm(u_sub, dim=1, keepdim=True) / math.sqrt(
                        eff_rank
                    )
                    g_rms = torch.linalg.vector_norm(g_mat, dim=1, keepdim=True) / math.sqrt(
                        inner_dim
                    )
                    ch_scale = (u_rms / (g_rms + eps)).clamp(max=scale_clip)
                    scaled_grad = g_mat * ch_scale

                update = scaled_grad if proj_left else scaled_grad.t()
                p.add_(update.to(p.dtype), alpha=-lr)

        return loss
