"""Opt-in, fixed-budget expert transfers for the Top-P experiment.

The router still votes on its original slots. Two slots can share one physical
FFN; a slot can also send its traffic to either of two FFNs. Never re-normalise
Top-P over a different population as a side effect of a transfer.
"""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from .layers import SwiGLU

if TYPE_CHECKING:
    from .model import HuesV2Model
    from .moe import DeepSeekMoELayer


class ExpertMap(nn.Module):
    """One level of token-local subrouting. No new trainable parameters."""

    def __init__(self, slots: int, dim: int, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("targets", torch.arange(slots, device=device)[:, None].repeat(1, 2))
        self.register_buffer("normal", torch.zeros(slots, dim, device=device))
        self.register_buffer("cut", torch.zeros(slots, device=device))

    def validate(self, physical: int) -> None:
        if sorted(self.targets.unique().tolist()) != list(range(physical)):
            raise ValueError("Elastic map must reference exactly the physical experts")
        if not torch.isfinite(self.normal).all() or not torch.isfinite(self.cut).all():
            raise ValueError("Non-finite elastic subrouter")

    def forward(self, x, tokens, slots, weights, physical: int):
        left, right = self.targets[slots].unbind(1)
        scores = (x.detach()[tokens] * self.normal[slots]).sum(-1)
        experts = torch.where(scores > self.cut[slots], right, left)
        # Two admitted slots pointing to the same FFN cost just one invocation.
        # The scatter must be differentiable w.r.t. *both* original gate weights.
        flat = weights.new_zeros(len(x) * physical)
        flat.index_add_(0, tokens * physical + experts, weights)
        mass = flat.view(len(x), physical)
        rows, cols = mass.nonzero(as_tuple=True)
        return rows, cols, mass[rows, cols]

    def available(self) -> dict[int, int]:
        """Slot -> FFN for untouched one-to-one links only (no nested surgery)."""
        counts = self.targets.flatten().bincount().tolist()
        return {s: a for s, (a, b) in enumerate(self.targets.tolist()) if a == b and counts[a] == 2}


@dataclass
class Traffic:
    x: torch.Tensor  # actual local MoE inputs, not final Cortex hidden states
    weights: torch.Tensor  # [tokens, logical slots], post-nucleus
    available: dict[int, int]  # untouched slots and their current physical indices


@torch.no_grad()
def _measure(model: HuesV2Model, rows: torch.Tensor) -> tuple[list[Traffic], torch.Tensor]:
    """One calibration forward on already trained examples. No hooks left on the model."""
    traffic = []
    valid = (rows[:, :-1] != 0) & (rows[:, 1:] != 0)

    def capture(moe, args, kwargs):
        hidden = args[0]
        shift = moe._tag_shift(kwargs.get("tag_prior"), *hidden.shape[:2], hidden.device)
        z = moe.router(hidden.flatten(0, 1)).float()
        z = (z if shift is None else z + shift)[valid.flatten()]
        _, tokens, slots, weights = moe._route_topp(z.softmax(-1))
        mass = torch.zeros_like(z)
        mass[tokens, slots] = weights
        available = (
            moe.expert_map.available()
            if moe.expert_map is not None
            else {i: i for i in range(moe.n_experts)}
        )
        traffic.append(Traffic(hidden[valid], mass, available))

    hooks = [
        layer.moe.register_forward_pre_hook(capture, with_kwargs=True) for layer in model.cortex.layers
    ]
    try:
        logits = model(rows[:, :-1], update_moe_bias=False)["logits"]
    finally:
        for hook in hooks:
            hook.remove()
    errors = F.cross_entropy(logits[valid].float(), rows[:, 1:][valid], reduction="none")
    return traffic, errors


def _fit_down(expert: SwiGLU, x: torch.Tensor, residual: torch.Tensor, mass: torch.Tensor) -> None:
    """Ridge fit ΔW_down against the desired change in the weighted mixture."""
    features = (F.silu(expert.w_gate(x)) * expert.w_up(x)).float() * mass[:, None]
    gram = features.T @ features
    gram.diagonal().add_(0.1 * gram.diagonal().mean().clamp_min(1e-6))
    delta = torch.linalg.solve(gram, features.T @ residual.float())
    expert.w_down.weight.add_(delta.T.to(expert.w_down.weight))


def _fuse(dst: SwiGLU, src: SwiGLU, data: Traffic, keep: int, drop: int) -> SwiGLU:
    # w_a A + w_b B -> (w_a + w_b) B'. Fit only the surviving down projection.
    mass = data.weights[:, keep] + data.weights[:, drop]
    active = mass > 0
    x = data.x[active]
    residual = data.weights[active, drop, None] * (src(x) - dst(x))
    candidate = deepcopy(dst)
    candidate.w_gate, candidate.w_up = dst.w_gate, dst.w_up
    _fit_down(candidate, x, residual, mass[active])
    return candidate


def _spawn(parent: SwiGLU, x: torch.Tensor, mass: torch.Tensor) -> SwiGLU:
    """New features from local principal directions, distilled on the new traffic."""
    child = deepcopy(parent)
    _, _, basis = torch.linalg.svd((x - x.mean(0)).float(), full_matrices=len(x) < x.shape[1])
    # For widths greater than d_model use both signs of the available directions.
    width = child.w_up.out_features
    indices = torch.arange(width, device=x.device)
    signs = 1 - 2 * ((indices // len(basis)) % 2)
    features = signs[:, None] * basis[indices % len(basis)]
    child.w_gate.weight.copy_(0.15 * features)
    child.w_up.weight.copy_(0.15 * features)
    child.w_down.weight.zero_()
    _fit_down(child, x, mass[:, None] * parent(x), mass)
    return child


def _map_copy(moe: DeepSeekMoELayer) -> ExpertMap:
    if moe.expert_map is not None:
        return deepcopy(moe.expert_map)
    return ExpertMap(moe.n_experts, moe.d_model, moe.router.weight.device)


@dataclass
class Proposal:
    # A candidate only owns new parameters. All untouched FFNs keep object identity.
    edits: dict[int, tuple[nn.ModuleList, ExpertMap]]
    replacements: dict[nn.Parameter, nn.Parameter]
    details: dict


@torch.no_grad()
def propose_transfer(
    model: HuesV2Model,
    rows: torch.Tensor,
    operation: str,
    random_seed: int | None = None,
) -> Proposal | None:
    """Choose one donor and one *different* recipient from training traffic.

    The random control uses the same eligible slots, fits, budget and gate, but
    randomly picks the parent, donor and surviving FFN instead of ranking them.
    """
    if operation not in ("merge_split", "prune_spawn"):
        raise ValueError("Unknown elastic operation")
    rng = random.Random(random_seed) if random_seed is not None else None
    layers = [layer.moe for layer in model.cortex.layers]
    traffic, errors = _measure(model, rows)
    if not torch.isfinite(errors).all():
        raise ValueError("Non-finite calibration loss")
    # Fusion needs actual examples from *both* experts, unlike pruning.
    donors = {}
    for i, t in enumerate(traffic):
        slots = [
            s for s in t.available if operation == "prune_spawn" or (t.weights[:, s] > 0).sum() >= 8
        ]
        if len(slots) >= 2:
            donors[i] = slots
    parents = []
    for i, t in enumerate(traffic):
        if not any(d != i for d in donors):
            continue
        pressure = t.weights.T @ errors
        counts = (t.weights > 0).sum(0)
        for slot in t.available:
            if counts[slot] >= 32:
                parents.append((float(pressure[slot]), i, slot))
    if not parents:
        return None
    _, dst, parent = rng.choice(parents) if rng else max(parents)
    t = traffic[dst]
    mask = t.weights[:, parent] > 0
    x = t.x[mask]
    # Split along the principal axis of the overloaded traffic. On domain
    # transitions, favour the half resembling the higher-error tokens instead.
    if operation == "merge_split":
        normal = torch.linalg.svd((x - x.mean(0)).float(), full_matrices=False).Vh[0]
    else:
        err = errors[mask]
        normal = F.normalize((x.float().T @ (err - err.mean())), dim=0)
    projection = (x * normal).sum(-1)
    middle = projection.median()
    branch = projection > middle
    if min(int(branch.sum()), int((~branch).sum())) < 8:
        return None
    # Keep the boundary off the sampled activations themselves: GEMV and
    # batched GEMM can differ in their last bits during cached generation.
    cut = (middle + projection[branch].min()) / 2

    # Low gate-weighted output norm is a *candidate* for removal, not proof
    # of redundancy. The independent old/new validation gate gets a veto.
    candidates = []
    for i in donors:
        if i == dst:
            continue
        data = traffic[i]
        for slot in donors[i]:
            idx = data.available[slot]
            w = data.weights[:, slot]
            active = w > 0
            value = layers[i].experts[idx](data.x[active])
            saliency = (w[active] * value.float().norm(dim=-1)).sum()
            candidates.append((float(saliency), i, slot))
    _, src, drop = rng.choice(candidates) if rng else min(candidates)
    data = traffic[src]
    dropped_idx = data.available[drop]
    old = layers[src].experts[dropped_idx]
    survivors = [s for s in donors[src] if s != drop]
    w = data.weights[:, drop]
    active = w > 0
    sample = data.x[active]
    teacher = old(sample)

    def distance(slot: int) -> float:
        other = layers[src].experts[data.available[slot]]
        return float(((teacher - other(sample)).float() * w[active, None]).square().sum())

    keep = rng.choice(survivors) if rng else min(survivors, key=distance)
    kept_idx = data.available[keep]
    bank = nn.ModuleList(layers[src].experts)
    mapping = _map_copy(layers[src])
    replacements = {}
    if operation == "merge_split":
        fused = _fuse(bank[kept_idx], old, data, keep, drop)
        replacements[bank[kept_idx].w_down.weight] = fused.w_down.weight
        bank[kept_idx] = fused
    del bank[dropped_idx]
    mapping.targets[drop] = kept_idx
    mapping.targets[mapping.targets > dropped_idx] -= 1
    edits = {src: (bank, mapping)}

    bank = nn.ModuleList(layers[dst].experts)
    mapping = _map_copy(layers[dst])
    parent_expert = bank[t.available[parent]]
    if operation == "merge_split":
        child = deepcopy(parent_expert)
    else:
        child = _spawn(parent_expert, x[branch], t.weights[mask, parent][branch])
    mapping.targets[parent, 1] = len(bank)
    mapping.normal[parent].copy_(normal)
    mapping.cut[parent].copy_(cut)
    bank.append(child)
    edits[dst] = (bank, mapping)
    replacements.update(zip(old.parameters(), child.parameters(), strict=True))
    return Proposal(
        edits,
        replacements,
        {
            "source": src,
            "drop_slot": drop,
            "keep_slot": keep,
            "destination": dst,
            "parent_slot": parent,
            "drop_tokens": int(active.sum()),
            "parent_tokens": len(x),
            "child_tokens": int(branch.sum()),
        },
    )
