"""HuesV2.1 Tag-Guided Mixture-of-Experts with per-expert "фейсконтроль" routing.

What changed vs HuesV2.0 (`hues_v2/archive/moe_topk.py`, kept verbatim):

HuesV2.0                top-k softmax. Every token gets exactly `top_k` experts, the compute
                        per token is constant, and experts have no say in it.
HuesV2.1 (this file)    every expert scores every token on its own sigmoid and *admits* the
                        token only if its score crosses its own threshold. A token may be
                        taken by 1, 2 or up to `gate_k_max` experts, so the compute follows
                        the data instead of a fixed budget, and an expert that rejects a
                        token is never executed for it.

The score is

    z_{t,e} = Gate_e(x_t) + TagPrior_e(tag_t)        (router affinity + brainstem tag prior)
    s_{t,e} = sigmoid(z_{t,e} - b_e)                 (the expert's verdict)
    admit   iff s_{t,e} > 0.5    <=>    z_{t,e} > b_e

so `b_e` *is* the admission threshold: the user's "порог 0.5" and "саморегуляция b_e" are one
scalar, which is the point of the design. It plays three roles at once:

1. threshold - `sigma(z - b) > 0.5` is exactly `z > b`;
2. controller - overloaded expert: `b_e` goes up (harder to admit, it already works too much);
   starved expert: `b_e` goes down (easier for it to fire again, cheaper than for everyone
   else). This is the DeepSeek-V3 aux-loss-free update generalised from "target count" to
   "target admission rate";
3. calibration - a symmetric random router produces `z ~ N(0, 1)`, so `b_e = 0` would admit
   ~50% of the tokens for *every* expert (~11 of 22). We initialise `b_e = b_init` so that
   `sigmoid(-b_init) = target_experts_per_token / n_experts`, i.e. the model starts at the
   requested average number of experts per token instead of ~5x the compute of top-2.

Three failure modes of the naive "sigma > 0.5" formulation are handled explicitly:

* **Batch-dependent routing is forbidden.** The verdict is per token and per expert only: no
  capacity factor, no batch quantile, no Expert-Choice assignment. A 512-token prefill and a
  1-token decode step therefore route identically, which is what keeps KV-cache generation
  consistent with training.
* **The bias stays out of the weights.** `b_e` decides admission only; the output weight is
  `softmax(z)` over the admitted set. Letting a non-differentiable controller scale the expert
  output would inject it straight into the loss (DeepSeek keeps its bias out of the gate for
  the same reason).
* **No silent dead experts.** A rejected expert gets no gradient from that token, so the only
  thing keeping it alive is the controller. That is why `b_e` is initialised at the target
  rate, updated proportionally (the sign rule oscillates on 1-2k-token batches), and clamped
  so an expert can be neither shut off permanently nor allowed to swallow tokens.
  `gate_k_max` bounds pathological rows only; it is not the compute budget in the normal
  regime, the threshold is.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elastic import ExpertMap
from .layers import SwiGLU

# Admission modes.
ROUTING_TOPK = "topk_softmax"  # HuesV2.0 behaviour, state-dict and numerically compatible
ROUTING_THRESHOLD = "sigmoid_threshold"  # HuesV2.1 "фейсконтроль"
# HuesV2.2: nucleus / top-p routing - take experts in decreasing router weight until their
# cumulative mass reaches `top_p` ("Harder Task Needs More Experts", ACL 2024). No controller,
# no calibration: the number of experts is read off the router's own confidence per token.
ROUTING_TOPP = "top_p"
ROUTING_MODES = (ROUTING_TOPK, ROUTING_THRESHOLD, ROUTING_TOPP)

# Buffers introduced by HuesV2.1. A pre-2.1 checkpoint cannot contain them; the loader treats
# exactly these as "initialise from config" instead of "corrupt checkpoint".
NEW_ROUTER_BUFFERS = (
    "expert_gate_b",
    "expert_admit_rate_ema",
    "last_experts_per_token",
    "last_token_coverage",
)


def sigmoid_b_for_rate(rate: float) -> float:
    """`b` such that `sigmoid(z - b) == rate` for a unit-variance `z` centred at 0."""
    rate = min(max(float(rate), 1e-4), 1.0 - 1e-4)
    return -math.log(rate / (1.0 - rate))


class DeepSeekMoELayer(nn.Module):
    """Tag-guided MoE shared by HuesV2.0 (top-k softmax) and HuesV2.1 (threshold gate).

    The module keeps the HuesV2.0 parameter layout (`shared_expert`, `experts`, `router`,
    `tag_prior_proj`, buffers `expert_bias` / `expert_load_ema`) so every checkpoint written
    before 2.1 keeps loading; the only additional buffers are `expert_gate_b` and the
    diagnostics, which `HuesV2Model.load_checkpoint` tolerates as missing.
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
        routing: str = ROUTING_TOPK,
        target_experts_per_token: float = 1.5,
        gate_k_max: int = 4,
        min_admit_rate: float = 0.02,
        gate_bias_lr: float | None = None,
        straight_through_weights: bool = True,
        cover_floor: bool = False,
        difficulty_gate: bool = False,
        difficulty_scale: float = 2.0,
        top_p: float = 0.4,
    ) -> None:
        super().__init__()
        if routing not in ROUTING_MODES:
            raise ValueError(f"routing must be one of {ROUTING_MODES}, got {routing!r}")
        self.d_model = d_model
        self.shared_d_ff = shared_d_ff
        # n_experts counts logical router slots. Only the opt-in elastic
        # experiment decouples these from len(experts), the physical FFNs.
        self.n_experts = n_experts
        self.expert_map: ExpertMap | None = None
        self.expert_d_ff = expert_d_ff
        self.num_tags = num_tags
        self.top_k = top_k
        self.bias_lr = bias_lr
        # Proportional controller gain for the threshold router. `bias_lr` (1e-3, DeepSeek's
        # value for million-token batches) is far too slow at 1-2k tokens per step.
        self.gate_bias_lr = float(gate_bias_lr if gate_bias_lr is not None else bias_lr)
        self.tag_prior_scale = tag_prior_scale

        self.routing = routing
        self.target_experts_per_token = float(target_experts_per_token)
        self.gate_k_max = max(1, min(int(gate_k_max), n_experts))
        self.min_admit_rate = float(min_admit_rate)
        # Forward-identical, backward-different weighting (see `_masked_softmax`). Masked
        # softmax saturates at w=1 for a token with a single admitted expert, which kills the
        # router gradient for ~40-70% of tokens; the straight-through form keeps the exact same
        # forward value and restores that signal.
        self.straight_through_weights = bool(straight_through_weights)
        # Optional floor: a token no threshold admits still runs its best expert. Costs ~0.2
        # extra experts per token, gives the ~25% uncovered tokens a routed branch at all.
        self.cover_floor = bool(cover_floor)
        # Per-token "консилиум": a small head g(x_t) in (-1, 1) shifts *every* expert's
        # threshold for that token, `b_eff_e = b_e - difficulty_scale * g(x_t)`. A hard
        # semantic node lowers the bar for the whole panel (more experts), an easy one raises
        # it (0-1 experts). The head starts at exactly zero, so a fresh model routes exactly
        # like the plain threshold router; the `b_e` controller still owns the average budget.
        self.difficulty_gate = bool(difficulty_gate)
        self.difficulty_scale = float(difficulty_scale)
        self.top_p = float(top_p)
        self.difficulty_proj: nn.Module | None = None
        if self.difficulty_gate:
            # A single linear head, `d = sigmoid(w . h + b) in (0, 1)`, initialised at exactly
            # 0.5 (zero weights) so a fresh model routes like the plain threshold router.
            # It is NOT trained through the admission mask (that variant was measured to cost
            # ~27 val_ppl and taught nothing); it is regressed onto the router's own normalised
            # entropy, the "auxiliary difficulty loss" of MoxE (arXiv 2505.01459):
            #     L_d = MSE(d_t, H_norm(p_t)),  H_norm in [0, 1]
            # i.e. the head learns "how unsure is the router about this token", which is the
            # published per-token difficulty signal.
            self.difficulty_proj = nn.Linear(d_model, 1)
            nn.init.zeros_(self.difficulty_proj.weight)
            nn.init.zeros_(self.difficulty_proj.bias)
        # Auxiliary losses produced by this layer for the current forward (unweighted scalars;
        # the trainer owns the coefficients).
        self.aux_difficulty_loss: torch.Tensor | None = None
        self.aux_entropy: torch.Tensor | None = None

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
        # Admission threshold: `admit iff z_e > expert_gate_b[e]`. Unused in top-k mode but
        # always present, so both modes serialise exactly the same buffer set.
        init_rate = self.target_rate
        self.register_buffer(
            "expert_gate_b", torch.full((n_experts,), sigmoid_b_for_rate(init_rate))
        )
        # Threshold mode starts from the analytic guess and is re-fitted on the first real
        # batch (see `calibrate_thresholds`): the analytic value assumes unit-variance `z`,
        # and the real router output is not unit-variance, so it overshoots the target rate.
        self._needs_calibration = routing == ROUTING_THRESHOLD
        # Diagnostics, all buffers: no extra host sync in the hot path.
        self.register_buffer("expert_admit_rate_ema", torch.full((n_experts,), init_rate))
        self.register_buffer("last_experts_per_token", torch.zeros(()))
        self.register_buffer("last_token_coverage", torch.ones(()))
        # Tokens seen by the last forward (plain int, not part of state_dict). The cortex
        # accumulates it per optimizer step next to the routing counts.
        self.last_n_tokens = 0

    # ------------------------------------------------------------------ helpers

    def _admit(self, z: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The admission rule, shared by routing and calibration (no duplication drift).

        `b` is [n_experts] or broadcastable; returns a [n_tokens, n_experts] bool mask.

        A token that *no* expert admits is deliberately left with no expert at all - it is
        still served by the shared expert, so the loss is fine, but the routed branch
        contributes nothing for it. This is what threshold routing buys and what makes the
        expert count follow the data: forcing a fallback expert for every rejected token
        (measured: 1.5 -> 3.4 experts per token as the router specialised) throws the whole
        compute saving away. `last_token_coverage` reports how often it happens, and the
        controller reacts to it automatically - an expert that never fires gets a lower
        `b_e`, so a genuinely under-served region of the input pulls its expert back in.
        """
        return self._mask_from_scores(torch.sigmoid(z - b))

    def _mask_from_scores(self, s: torch.Tensor) -> torch.Tensor:
        """Threshold + `gate_k_max` bound + optional coverage floor, applied to `s = sigma(z-b)`."""
        admitted = s > 0.5
        k = min(self.gate_k_max, self.n_experts)
        if k < self.n_experts:
            keep = torch.topk(s, k=k, dim=-1).indices
            bounded = torch.zeros_like(admitted)
            bounded.scatter_(1, keep, True)
            admitted = admitted & bounded
        if self.cover_floor:
            # "Фейсконтроль" without a floor leaves ~25% of tokens with no routed branch at all
            # (shared expert only). The floor admits the single most confident expert for those
            # tokens, so every token gets exactly the same treatment at train and decode time.
            empty = ~admitted.any(dim=-1)
            if bool(empty.any()):
                best = s.argmax(dim=-1)
                admitted = admitted.clone()
                admitted[empty, best[empty]] = True
        return admitted

    def _masked_softmax(self, z: torch.Tensor, admitted: torch.Tensor) -> torch.Tensor:
        """Mixing weights over the admitted experts, normalised to sum to 1.

        The forward value is exactly `softmax(z)` restricted to the admitted experts (so cache /
        decode behaviour and every checkpoint stay identical). The *backward* is deliberately
        straight-through: the normaliser is treated as a constant.

        Why: plain masked softmax saturates for a token admitted by one expert - `w == 1`
        everywhere, so `dL/dz == 0` for that token - and a token admitted by none contributes
        nothing at all. Measured on the 2.1 router at target 1.5: 39% of tokens had exactly one
        expert and 28% had none, i.e. two thirds of the data taught the router nothing, and the
        router's total |grad| was 0.076 vs 0.129 for top-2. With the normaliser detached the same
        forward value is produced from `u = softmax(z)` over *all* experts, so the rejected
        experts still get gradient through the softmax denominator (they learn to stay rejected)
        and a single admitted expert gets `1 - u_e` instead of 0.
        """
        has_admission = admitted.any(dim=-1, keepdim=True)
        dense = torch.softmax(z, dim=-1)
        masked = dense.masked_fill(~admitted, 0.0)
        denom = masked.sum(dim=-1, keepdim=True)
        if self.straight_through_weights:
            probs = masked / denom.clamp_min(1e-9).detach()
        else:
            probs = masked / denom.clamp_min(1e-9)
        # Uncovered rows have denom == 0; they produce no routed pairs, so zero them out.
        return probs.masked_fill(~has_admission, 0.0)

    @torch.no_grad()
    def calibrate_thresholds(self, z: torch.Tensor) -> None:
        """Fit `b_e` once so the first batch runs at `target_experts_per_token`.

        The analytic initialisation (`sigmoid(-b) = target_rate`) assumes `z ~ N(0, 1)`; the
        real router output is neither centred nor unit-variance (and the tag prior shifts it
        per domain), so it landed ~25-30% off target. Two steps instead:

        1. per-expert `1 - target_rate` quantile as the starting point (LTE-style "take the
           threshold from data");
        2. one scalar bisection on a global offset, evaluated with the *actual* admission
           rule, so the `gate_k_max` bound is accounted for.

        Runs ONCE, on the first forward, as initialisation: never during training, never
        during generation, so prefill and single-token decode still agree afterwards.
        """
        self._needs_calibration = False
        if z.shape[0] < max(8, self.n_experts):
            return

        b = torch.nanquantile(z, 1.0 - self.target_rate, dim=0)
        n_tokens = z.shape[0]

        def rate_at(offset: float) -> float:
            admitted = self._admit(z, (b - offset).unsqueeze(0))
            return float(admitted.sum()) / float(n_tokens)

        lo, hi = -4.0, 4.0  # offset > 0 makes admission easier
        if rate_at(lo) > self.target_experts_per_token:
            offset = lo
        elif rate_at(hi) < self.target_experts_per_token:
            offset = hi
        else:
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if rate_at(mid) < self.target_experts_per_token:
                    lo = mid
                else:
                    hi = mid
            offset = 0.5 * (lo + hi)
        self.expert_gate_b.copy_((b - offset).to(self.expert_gate_b.dtype))

    @property
    def target_rate(self) -> float:
        """Desired admission rate per expert (== share of tokens it takes)."""
        return min(
            0.95,
            max(self.min_admit_rate, self.target_experts_per_token / max(1, self.n_experts)),
        )

    @property
    def controller_bias(self) -> torch.Tensor:
        """The buffer the router controller mutates.

        `HuesV2Cortex` snapshots this for gradient checkpointing so a re-forward replays the
        exact router the original pass saw.
        """
        if self.routing == ROUTING_THRESHOLD:
            return self.expert_gate_b
        return self.expert_bias

    # ------------------------------------------------------------------ forward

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
        device = x.device

        shared_out = self.shared_expert(x_flat)
        if n_tokens == 0:
            counts = torch.zeros(self.n_experts, device=device, dtype=torch.float32)
            return shared_out.view(bsz, seq_len, dim), counts, counts.new_zeros(())

        logits = self.router(x_flat).float()
        prior_shift = self._tag_shift(tag_prior, bsz, seq_len, device)
        z = logits if prior_shift is None else logits + prior_shift

        # Router confidence = the published per-token difficulty signal: normalised entropy of
        # the dense softmax in [0, 1] (0 = one expert dominates, 1 = uniform).
        probs_dense = torch.softmax(z, dim=-1)
        entropy_norm = -(
            probs_dense * probs_dense.clamp_min(1e-9).log()
        ).sum(dim=-1, keepdim=True) / math.log(max(2, self.n_experts))

        difficulty: torch.Tensor | None = None
        self.aux_difficulty_loss = None
        self.aux_entropy = None
        if self.difficulty_proj is not None:
            # d in (0, 1), 0.5 at init; the shift lowers every threshold for a token the router
            # is unsure about, so the "консилиум" grows exactly where the model hesitates.
            d = torch.sigmoid(self.difficulty_proj(x_flat)).to(z.dtype)
            difficulty = (2.0 * self.difficulty_scale) * (d - 0.5)
            if self.training:
                self.aux_difficulty_loss = F.mse_loss(d, entropy_norm.detach())
        if self.routing == ROUTING_TOPP and self.training:
            # Optional "dynamic loss" of MoE-Dynamic: penalise a flat router, so a token cannot
            # buy extra experts just by being uniformly unsure of everything.
            self.aux_entropy = entropy_norm.mean()

        # Calibration is an initialisation step for *training*. A freshly loaded checkpoint
        # carries its own fitted thresholds, and an eval/chat pass must never overwrite them
        # with values re-fitted on one prompt batch (that made identical prompts route
        # differently after every reload).
        if self._needs_calibration and self.training:
            self.calibrate_thresholds(z.detach())

        if self.routing == ROUTING_TOPK:
            counts, tok_idx, exp_idx, weights = self._route_topk(z, logits, bias_override)
        elif self.routing == ROUTING_TOPP:
            counts, tok_idx, exp_idx, weights = self._route_topp(probs_dense)
        else:
            counts, tok_idx, exp_idx, weights = self._route_threshold(
                z, bias_override, difficulty
            )

        if self.expert_map is not None:
            tok_idx, exp_idx, weights = self.expert_map(
                x_flat, tok_idx, exp_idx, weights, len(self.experts)
            )
            # Keep counts in slot space for the router. Report physical work.
            self.last_experts_per_token.fill_(tok_idx.numel() / n_tokens)
        routed_out = self._run_experts(x_flat, tok_idx, exp_idx, weights)

        self.last_n_tokens = n_tokens

        if update_balance_bias:
            self.update_load_balance_bias(counts)

        load_dist = counts / counts.sum().clamp(min=1.0)
        nz = load_dist[load_dist > 0]
        # Keep entropy on-device: an `.item()` here forced a CUDA sync in every layer.
        entropy = -(nz * nz.log()).sum() / max(1e-6, math.log(self.n_experts))

        out = (shared_out + routed_out).view(bsz, seq_len, dim)
        return out, counts, entropy

    def _tag_shift(
        self,
        tag_prior: torch.Tensor | None,
        bsz: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if tag_prior is None:
            return None
        if tag_prior.shape[1] == 1 and seq_len > 1:
            tp = tag_prior.expand(bsz, seq_len, self.num_tags)
        else:
            tp = tag_prior
        tp_flat = tp.reshape(-1, self.num_tags).to(device)
        return self.tag_prior_scale * torch.tanh(self.tag_prior_proj(tp_flat).float())

    def _route_topk(
        self,
        z: torch.Tensor,
        logits: torch.Tensor,
        bias_override: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """HuesV2.0: bias-shifted softmax top-k. Identical to `archive/moe_topk.py`."""
        n_tokens = z.shape[0]
        raw_probs = F.softmax(logits, dim=-1)
        cur_bias = self.expert_bias if bias_override is None else bias_override
        biased_scores = raw_probs + cur_bias.unsqueeze(0)
        if z is not logits:
            biased_scores = biased_scores + (z - logits)

        k = min(self.top_k, self.n_experts)
        _, top_idx = torch.topk(biased_scores, k=k, dim=-1)
        top_w = raw_probs.gather(1, top_idx)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        counts = torch.bincount(top_idx.reshape(-1), minlength=self.n_experts).float()
        tok_idx = (
            torch.arange(n_tokens, device=z.device)
            .unsqueeze(1)
            .expand(n_tokens, k)
            .reshape(-1)
        )
        self.last_experts_per_token = counts.new_tensor(float(k))
        self.last_token_coverage = counts.new_tensor(1.0)
        return counts, tok_idx, top_idx.reshape(-1), top_w.reshape(-1)

    def _route_threshold(
        self,
        z: torch.Tensor,
        bias_override: torch.Tensor | None,
        difficulty: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """HuesV2.1: per-expert admission with a genuinely variable number of experts.

        1. `s = sigmoid(z - b_e)` - each expert's own verdict; the threshold is `b_e`.
        2. `admit = s > 0.5` - hard 0/1, this is what actually skips the work.
        3. weights = `softmax(z)` over the admitted set only, `b_e` excluded from weights.
        4. the admitted (token, expert) pairs are compacted, so a rejecting expert is never
           executed for that token - that is where the FLOPs/bandwidth saving comes from.
        """
        n_tokens = z.shape[0]
        b = (self.expert_gate_b if bias_override is None else bias_override).to(z.dtype)
        b_eff = b.unsqueeze(0)
        if difficulty is not None:
            # "Консилиум" on hard tokens: one shared shift lowers every expert's bar for this
            # token, so the panel grows exactly where the model needs capacity.
            b_eff = b_eff - difficulty
        s = torch.sigmoid(z - b_eff)
        admitted = self._mask_from_scores(s)
        self.last_token_coverage = admitted.any(dim=-1).float().mean().detach()
        self.last_experts_per_token = admitted.sum().float() / float(n_tokens)

        # Weights: softmax over the admitted experts only. Gradients flow into `router` and
        # `tag_prior_proj` through these weights; a rejected expert contributes nothing to
        # this token (its revival is the controller's job, not the gradient's).
        top_w = self._masked_softmax(z, admitted)
        sel_tok, sel_e = admitted.nonzero(as_tuple=True)
        weights = top_w[sel_tok, sel_e]

        counts = torch.bincount(sel_e, minlength=self.n_experts).float()
        return counts, sel_tok, sel_e, weights

    def _route_topp(
        self, probs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Nucleus routing: smallest set of experts whose cumulative mass reaches `top_p`.

        "Harder Task Needs More Experts" (arXiv 2403.07652, ACL 2024) in its simplest form:
        a confident token needs one expert, an ambiguous one needs several, and the count is
        read per token from the router distribution itself - no controller, no calibration, no
        batch statistics, so prefill and single-token decode decide identically. `gate_k_max`
        still bounds the pathological tail.
        """
        n_tokens = probs.shape[0]
        sorted_p, order = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        # First index where the cumulative mass reaches top_p, i.e. how many experts to keep.
        k = (cum < self.top_p).sum(dim=-1) + 1
        k = k.clamp(min=1, max=min(self.gate_k_max, self.n_experts))

        ranks = torch.arange(probs.shape[-1], device=probs.device).unsqueeze(0)
        keep_sorted = ranks < k.unsqueeze(-1)
        mask = torch.zeros_like(keep_sorted)
        mask.scatter_(1, order, keep_sorted)

        weights_dense = probs * mask.to(probs.dtype)
        weights_dense = weights_dense / weights_dense.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        sel_tok, sel_e = mask.nonzero(as_tuple=True)
        counts = torch.bincount(sel_e, minlength=self.n_experts).float()
        self.last_experts_per_token = counts.sum().float() / float(n_tokens)
        self.last_token_coverage = counts.new_tensor(1.0)
        return counts, sel_tok, sel_e, weights_dense[sel_tok, sel_e]

    def _run_experts(
        self,
        x_flat: torch.Tensor,
        tok_idx: torch.Tensor,
        exp_idx: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Sort (token, expert) pairs by expert, run only non-empty groups, scatter-add."""
        routed_out = torch.zeros_like(x_flat)
        if tok_idx.numel() == 0:
            return routed_out

        order = torch.argsort(exp_idx, stable=False)
        tok_ord = tok_idx[order]
        x_sorted = x_flat[tok_ord]
        w_sorted = weights[order].unsqueeze(-1).to(x_flat.dtype)

        # One host round-trip per MoE layer (n_experts tiny ints) is unavoidable for the
        # dynamic expert loop; keep everything else on-device: no per-group casts, one cat.
        counts_list = torch.bincount(
            exp_idx[order], minlength=len(self.experts)
        ).tolist()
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
        return routed_out

    # --------------------------------------------------------------- controller

    @torch.no_grad()
    def update_load_balance_bias(
        self, counts: torch.Tensor, grad_accum: int = 1, tokens: int = 0
    ) -> None:
        """One controller step per optimizer step (never inside a forward).

        top-k (HuesV2.0): DeepSeek-V3 sign rule on absolute counts.

        threshold (HuesV2.1): proportional rule on the measured admission rate,

            load_e = count_e / n_tokens
            b_e   += bias_lr * (load_e - target_rate)

        An expert above target gets a harder threshold, one below target gets an easier one.
        Unlike the sign rule this settles instead of oscillating when the counts are small
        (our batches are 1-2k tokens, not DeepSeek's millions), and it self-centres: if every
        expert is over target, every `b_e` rises - which is exactly right.

        `counts` must be summed over ALL micro-batches of the optimizer step, so the move is
        identical whether a step ran as one pass or as N accumulated ones.
        """
        # Top-P has no controller, but sleep still needs measured slot loads.
        counts = counts.float()
        total = counts.sum()
        if self.routing == ROUTING_THRESHOLD:
            if tokens > 0:
                n_tokens = float(tokens)
            else:
                # Single un-accumulated forward (e.g. the sleep pass): recover the token
                # count from the mean experts-per-token of that same forward.
                n_tokens = float(total / max(1e-6, float(self.last_experts_per_token)))
            load = counts / max(1.0, n_tokens)
            # Update on the *smoothed* rate, not the instantaneous one. A single 192-token
            # step measures the admission rate with a standard error of several points, and
            # reacting to it at full gain oscillates (measured: the controller bounced the
            # expert count between 1.1 and 3.4). Smoothing first lets the gain be high enough
            # to actually track a router that is specialising, without chasing the noise.
            ema_beta = 0.2
            self.expert_admit_rate_ema.mul_(1.0 - ema_beta).add_(ema_beta * load)
            err = self.expert_admit_rate_ema - self.target_rate
            self.expert_gate_b.add_(self.gate_bias_lr * err)
            # Never let the controller run away into "admit nobody" or "admit everything".
            self.expert_gate_b.clamp_(
                sigmoid_b_for_rate(1.0 - 1e-3), sigmoid_b_for_rate(1e-3)
            )
        elif self.routing == ROUTING_TOPK:
            target = total / float(self.n_experts)
            # `counts` is already summed over every micro-batch of this optimizer step, so
            # the step is exactly one `bias_lr` move - no division by grad_accum.
            delta = torch.sign(target - counts) * self.bias_lr
            self.expert_bias.add_(delta)
            self.expert_bias.sub_(self.expert_bias.mean())
            self.expert_bias.clamp_(-3.0, 3.0)

        frac = counts / total.clamp(min=1.0)
        self.expert_load_ema.mul_(0.95).add_(0.05 * frac)

    # ------------------------------------------------------------- growth / SVD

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
        if self.expert_map is not None:
            raise ValueError("Cannot grow logical slots inside a fixed-budget elastic layer")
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

        # A freshly grown expert has never fired: give it a slightly easier threshold so the
        # controller can discover it, then let `update_load_balance_bias` take over.
        rate = self.target_rate
        new_gate = torch.full(
            (self.n_experts,),
            sigmoid_b_for_rate(rate) - 1.0,
            device=device,
            dtype=self.expert_gate_b.dtype,
        )
        new_gate[:old_n].copy_(self.expert_gate_b)
        self.expert_gate_b = new_gate

        new_rate_ema = torch.full(
            (self.n_experts,), rate, device=device, dtype=self.expert_admit_rate_ema.dtype
        )
        new_rate_ema[:old_n].copy_(self.expert_admit_rate_ema)
        self.expert_admit_rate_ema = new_rate_ema
        return self.n_experts


def active_experts_per_token(layer: "DeepSeekMoELayer") -> float:
    """Expected experts executed per token, for the parameter/FLOPs report."""
    if layer.routing == ROUTING_THRESHOLD:
        return float(layer.target_experts_per_token)
    if layer.routing == ROUTING_TOPP:
        # Nominal value for the parameter report; the real count is per token.
        return float(layer.top_k)
    return float(layer.top_k)
