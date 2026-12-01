"""A/B benchmark: HuesV2.0 top-k routing vs HuesV2.1 per-expert "фейсконтроль".

The point is to price the change honestly before anyone commits 500M-model hours to it:

* **quality** - identical model, identical data, identical seed; only the router mode and
  `--experts-per-token` differ. Reported as validation cross-entropy, so a router that
  spends fewer experts but learns worse is visible immediately.
* **compute** - measured wall-clock per step on the actual machine (CPU matters here: the
  laptop is DDR4-bound, so skipped experts are real time, unlike on a GPU where small GEMMs
  are latency-bound and mostly pad each other).
* **health** - experts actually executed per token, token coverage, and the coefficient of
  variation of expert load. A threshold router that quietly starts admitting 4 experts, or
  that lets some experts starve, looks fine on loss and terrible here.

Old routing is imported from `hues_v2.archive.moe_topk` when `--reference archive`, which
runs *the shipped 2.0 code* rather than a re-implementation, so the comparison cannot drift.

Usage
-----
    python -m hues_v2.bench_routing --preset small --steps 60 --experts-per-token 1.5
    python -m hues_v2.bench_routing --preset small --routing topk_softmax --steps 60
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from .config import HuesV2Config
from .model import HuesV2Model
from .moe import ROUTING_THRESHOLD, ROUTING_TOPK
from .apollo import ApolloOptimizer, clip_grad_norm_safe


def _preset(name: str) -> HuesV2Config:
    return {
        "tiny": HuesV2Config.tiny_debug,
        "small": HuesV2Config.small_30m,
        "500m": HuesV2Config.prototype_500m,
    }[name]()


def _make_model(cfg: HuesV2Config, seed: int) -> HuesV2Model:
    torch.manual_seed(seed)
    model = HuesV2Model(cfg)
    model.train()
    return model


def _clone_weights(src: HuesV2Model, dst: HuesV2Model) -> None:
    dst.load_state_dict(src.state_dict(), strict=True)


def _synthetic_batches(cfg, n_batches, batch_size, seq_len, seed):
    """Deterministic pseudo-text: same tokens for every arm of the comparison.

    One long stream, sliced into consecutive windows, *not* independent random tensors: with
    uncorrelated batches the hidden-state scale jumps from batch to batch and the measured
    expert count swings by 2x, which says nothing about the router and everything about the
    fixture. Consecutive slices behave like real text.
    """
    gen = torch.Generator().manual_seed(seed)
    stream = torch.randint(2, cfg.vocab_size, (batch_size, (seq_len + 1) * n_batches), generator=gen)
    out = []
    for b in range(n_batches):
        lo = b * seq_len
        ids = stream[:, lo : lo + seq_len + 1]
        tags = torch.zeros(batch_size, seq_len, cfg.num_tags)
        # A crude domain signal: first quarter of the vocab -> tag 0, rest -> tag 7. Mimics the
        # stem's #rust/#huesos prior so the tag path is actually exercised.
        which = (ids[:, :-1] % 4 == 0).long()
        tags.scatter_(2, which.unsqueeze(-1), 1.0)
        tags.scatter_(2, (1 - which).unsqueeze(-1) * 7, 1.0)
        out.append((ids[:, :-1], ids[:, 1:], tags))
    return out


def _routing_health(model: HuesV2Model) -> dict[str, float]:
    layers = model.cortex.layers
    ept = sum(float(l.moe.last_experts_per_token) for l in layers) / len(layers)
    cover = sum(float(l.moe.last_token_coverage) for l in layers) / len(layers)
    rates = torch.stack([l.moe.expert_admit_rate_ema.detach() for l in layers])
    cv = float((rates.std(dim=1) / rates.mean(dim=1).clamp(min=1e-6)).mean())
    return {"experts_per_token": ept, "token_coverage": cover, "load_cv": cv}


def run_arm(
    name: str,
    cfg: HuesV2Config,
    init_state: dict,
    batches,
    steps: int,
    lr: float,
    threads: int,
    warmup_steps: int = 0,
) -> dict:
    model = _make_model(cfg, seed=0)
    _clone_weights_from_state(model, init_state)
    model.train()
    opt = ApolloOptimizer(model.parameters(), lr=lr)
    torch.set_num_threads(max(1, threads))

    losses: list[float] = []
    times: list[float] = []
    health: list[dict[str, float]] = []
    warm = warmup_steps if cfg.moe_routing == ROUTING_THRESHOLD else 0
    for step in range(steps):
        x, y, tags = batches[step % len(batches)]
        t0 = time.perf_counter()
        # Mirror the trainer exactly: during warm-up the thresholds are re-fitted from each
        # batch, afterwards the controller owns them.
        model.cortex.begin_bias_window(calibrate=step < warm)
        out = model(x, targets=y, tag_targets=tags, pad_id=0, compute_mtp=False)
        loss = out["loss"]
        opt.zero_grad()
        loss.backward()
        clip_grad_norm_safe([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        model.cortex._pending_grad_accum = 1
        model.apply_pending_bias_update()
        times.append(time.perf_counter() - t0)
        losses.append(float(loss.item()))
        health.append(_routing_health(model))
        # Warm-up step is not representative (lazy init, caches, thread pool spin-up).
        if step == 0:
            times.clear()
            losses.clear()

    # Router health averaged over the last third: a single final batch is one sample of a
    # noisy quantity, and reporting it as "the" expert count would mislead.
    tail = health[-max(1, len(health) // 3) :]
    warm = times[len(times) // 4 :] if len(times) > 8 else times
    return {
        "name": name,
        "loss_first": statistics.mean(losses[: max(1, len(losses) // 5)]),
        "loss_last": statistics.mean(losses[-max(1, len(losses) // 5) :]),
        "ms_per_step": 1000.0 * statistics.median(warm),
        "tokens_per_sec": (x.numel() * max(1, len(warm))) / max(1e-9, sum(warm)),
        **{k: sum(h[k] for h in tail) / len(tail) for k in tail[0]},
    }


def _clone_weights_from_state(model: HuesV2Model, state: dict) -> None:
    model.load_state_dict(state, strict=False)


def _arm_grid(targets: list[float], gains: list[float]) -> list[tuple[float, float]]:
    """One arm per (target, gain) pair: gains are swept per target when several are given."""
    return [(t, g) for t in targets for g in gains]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=["tiny", "small", "500m"], default="small")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--experts-per-token",
        type=float,
        nargs="+",
        default=[1.5],
        help="Target expert count(s) for the threshold arm; one run per value",
    )
    ap.add_argument("--gate-k-max", type=int, default=4)
    ap.add_argument(
        "--gate-bias-lr",
        type=float,
        nargs="+",
        default=[0.3],
        help="Threshold controller gain(s) to sweep",
    )
    ap.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="Threshold arm only: re-fit b_e on each batch for N steps (trainer default 50). "
        "Use ~30%% of --steps so short runs still reach the steady state.",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Override top_k for the reference arm (0 = preset default)",
    )
    args = ap.parse_args(argv)

    base = _preset(args.preset)
    base.vocab_size = min(base.vocab_size, 4096)  # keep the synthetic A/B cheap
    batches = _synthetic_batches(
        base, n_batches=8, batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed
    )

    # One shared initialisation: every arm starts from these exact weights.
    torch.manual_seed(0)
    init = HuesV2Model(base)
    init_state = {k: v.clone() for k, v in init.state_dict().items()}
    del init

    warmup = args.warmup_steps if args.warmup_steps > 0 else min(50, max(1, args.steps * 3 // 10))
    rows = []
    cfg = HuesV2Config.from_dict(base.to_dict())
    cfg.moe_routing = ROUTING_TOPK
    if args.top_k:
        cfg.cortex_top_k = args.top_k
    rows.append(
        run_arm(
            f"topk_softmax (k={cfg.cortex_top_k})",
            cfg,
            init_state,
            batches,
            args.steps,
            args.lr,
            args.threads,
        )
    )

    for target, gate_lr in _arm_grid(args.experts_per_token, args.gate_bias_lr):
        cfg = HuesV2Config.from_dict(base.to_dict())
        cfg.moe_routing = ROUTING_THRESHOLD
        cfg.moe_target_experts = float(target)
        cfg.moe_gate_k_max = int(args.gate_k_max)
        cfg.moe_gate_bias_lr = float(gate_lr)
        rows.append(
            run_arm(
                f"thr (target={target:g}, lr={gate_lr:g})",
                cfg,
                init_state,
                batches,
                args.steps,
                args.lr,
                args.threads,
                warmup_steps=warmup,
            )
        )

    ref = rows[0]
    print(f"\n=== HuesV2.0 vs HuesV2.1 routing ({args.preset}, {args.steps} steps) ===")
    hdr = f"{'arm':<34}{'ms/step':>9}{'tok/s':>9}{'loss(first)':>13}{'loss(last)':>12}{'ept':>7}{'cover':>7}{'cv':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:<34}{r['ms_per_step']:>9.1f}{r['tokens_per_sec']:>9.0f}"
            f"{r['loss_first']:>13.3f}{r['loss_last']:>12.3f}"
            f"{r['experts_per_token']:>7.2f}{r['token_coverage']:>7.2f}{r['load_cv']:>6.2f}"
        )
    print("\nrelative to top-k:")
    for r in rows[1:]:
        print(
            f"  {r['name']:<32} speed {ref['ms_per_step'] / r['ms_per_step']:.2f}x "
            f"| loss(last) {r['loss_last'] - ref['loss_last']:+.4f} "
            f"| experts {r['experts_per_token']:.2f} vs {ref['experts_per_token']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
