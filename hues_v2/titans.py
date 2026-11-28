"""Titans Neural Long-Term Memory (causal chunked test-time surprise-driven MLP)."""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm


@dataclass
class TitansState:
    w1: torch.Tensor
    w2: torch.Tensor
    s1: torch.Tensor
    s2: torch.Tensor
    last_surprise: float = 0.0

    def clone(self) -> "TitansState":
        return TitansState(
            w1=self.w1.detach().clone(),
            w2=self.w2.detach().clone(),
            s1=self.s1.detach().clone(),
            s2=self.s2.detach().clone(),
            last_surprise=self.last_surprise,
        )


def _silu_grad(h: torch.Tensor) -> torch.Tensor:
    sig = torch.sigmoid(h)
    return sig * (1.0 + h * (1.0 - sig))


class TitansLTM(nn.Module):
    """
    Titans Neural Long-Term Memory module (Behrouz et al., 2024/2025).
    Processes sequences in causal chunks: each chunk retrieves from the memory built
    by previous chunks (strictly causal) and then updates fast weights (W1, W2)
    using surprise gradients, momentum, and adaptive forgetting.
    """

    def __init__(
        self,
        d_model: int,
        d_mem: int = 512,
        d_ff: int = 1024,
        base_lr: float = 0.05,
        chunk_size: int = 16,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.d_ff = d_ff
        self.base_lr = base_lr
        self.chunk_size = max(1, chunk_size)

        self.in_norm = RMSNorm(d_model, eps=norm_eps)
        self.k_proj = nn.Linear(d_model, d_mem, bias=False)
        self.v_proj = nn.Linear(d_model, d_mem, bias=False)
        self.q_proj = nn.Linear(d_model, d_mem, bias=False)
        self.out_proj = nn.Linear(d_mem, d_model, bias=False)

        # Data-dependent controls: [alpha (forget), eta (momentum), theta (surprise lr)]
        self.control_proj = nn.Linear(d_model, 3, bias=True)
        nn.init.constant_(self.control_proj.bias, -2.0)

        # Learned meta-initial fast memory weights
        self.w1_init = nn.Parameter(torch.randn(d_mem, d_ff) * 0.02)
        self.w2_init = nn.Parameter(torch.randn(d_ff, d_mem) * 0.015)

        self.mem_norm = RMSNorm(d_mem, eps=norm_eps)
        self.mix_gate = nn.Linear(d_model, 1, bias=True)
        nn.init.constant_(self.mix_gate.bias, -1.0)

    def init_state(self) -> TitansState:
        return TitansState(
            w1=self.w1_init.detach().clone(),
            w2=self.w2_init.detach().clone(),
            s1=torch.zeros_like(self.w1_init),
            s2=torch.zeros_like(self.w2_init),
            last_surprise=0.0,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: TitansState | None = None,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, TitansState]:
        """
        Causal chunked retrieval and surprise-driven online memory update.
        Returned TitansState is always detached so multi-step training never leaks graphs.
        """
        if state is None:
            cur_w1 = self.w1_init.float()
            cur_w2 = self.w2_init.float()
            cur_s1 = torch.zeros_like(cur_w1)
            cur_s2 = torch.zeros_like(cur_w2)
            surprise_val = 0.0
        else:
            cur_w1 = state.w1.detach().float()
            cur_w2 = state.w2.detach().float()
            cur_s1 = state.s1.detach().float()
            cur_s2 = state.s2.detach().float()
            surprise_val = state.last_surprise

        xn = self.in_norm(x)
        q_all = F.normalize(F.silu(self.q_proj(xn)).float(), dim=-1)
        gate_all = torch.sigmoid(self.mix_gate(xn))
        seq_len = x.shape[1]

        if not update_memory:
            h_q = torch.matmul(q_all, cur_w1)
            mem_val = torch.matmul(F.silu(h_q), cur_w2)
            mem_out = self.out_proj(self.mem_norm(mem_val.to(x.dtype)))
            out = gate_all * mem_out
            next_state = TitansState(
                w1=cur_w1.detach().to(self.w1_init.dtype),
                w2=cur_w2.detach().to(self.w2_init.dtype),
                s1=cur_s1.detach().to(self.w1_init.dtype),
                s2=cur_s2.detach().to(self.w2_init.dtype),
                last_surprise=surprise_val,
            )
            return out, next_state

        k_all = F.normalize(F.silu(self.k_proj(xn)).float(), dim=-1)
        v_all = self.v_proj(xn).float()
        ctrl_all = torch.sigmoid(self.control_proj(xn)).float()

        chunk_outputs: list[torch.Tensor] = []
        for start in range(0, seq_len, self.chunk_size):
            end = min(seq_len, start + self.chunk_size)

            # 1. Strictly causal retrieve using memory built from chunks < start
            q_c = q_all[:, start:end, :]
            h_q = torch.matmul(q_c, cur_w1)
            mem_val = torch.matmul(F.silu(h_q), cur_w2)
            mem_out = self.out_proj(self.mem_norm(mem_val.to(x.dtype)))
            chunk_outputs.append(gate_all[:, start:end, :] * mem_out)

            # 2. Update fast memory with this chunk's surprise gradient
            k_c = k_all[:, start:end, :].reshape(-1, self.d_mem)
            v_c = v_all[:, start:end, :].reshape(-1, self.d_mem)

            h_k = k_c @ cur_w1
            act_k = F.silu(h_k)
            pred = act_k @ cur_w2
            err = pred - v_c
            surprise_val = float(err.detach().pow(2).mean().item())

            n_tok = max(1, k_c.shape[0])
            grad_w2 = (act_k.t() @ err) / n_tok
            da = err @ cur_w2.t()
            dh = da * _silu_grad(h_k)
            grad_w1 = (k_c.t() @ dh) / n_tok

            g_norm = torch.sqrt(
                grad_w1.detach().pow(2).sum() + grad_w2.detach().pow(2).sum() + 1e-12
            )
            if g_norm > 1.0:
                scale = 1.0 / g_norm
                grad_w1 = grad_w1 * scale
                grad_w2 = grad_w2 * scale

            ctrl_c = ctrl_all[:, start:end, :].mean(dim=(0, 1))
            alpha = ctrl_c[0] * 0.10
            eta = ctrl_c[1] * 0.90
            theta = ctrl_c[2] * self.base_lr

            cur_s1 = eta * cur_s1 - theta * grad_w1
            cur_s2 = eta * cur_s2 - theta * grad_w2
            cur_w1 = torch.clamp((1.0 - alpha) * cur_w1 + cur_s1, -2.0, 2.0)
            cur_w2 = torch.clamp((1.0 - alpha) * cur_w2 + cur_s2, -2.0, 2.0)

        out = torch.cat(chunk_outputs, dim=1) if len(chunk_outputs) > 1 else chunk_outputs[0]
        next_state = TitansState(
            w1=cur_w1.detach().to(self.w1_init.dtype),
            w2=cur_w2.detach().to(self.w2_init.dtype),
            s1=cur_s1.detach().to(self.w1_init.dtype),
            s2=cur_s2.detach().to(self.w2_init.dtype),
            last_surprise=surprise_val,
        )
        return out, next_state
