"""CLI utilities for inspecting HuesV2 budgets, running smoke runs, and preparing HuesOS data."""

import argparse
import json
import os
from pathlib import Path
import torch

from .apollo import ApolloOptimizer
from .config import HuesV2Config
from .data_huesos import collect_huesos_corpus
from .model import HuesV2Model
from .sleep import EpisodeArchive, SleepConsolidator
from .tokenizer import ByteBPETokenizer


def _get_preset(name: str) -> HuesV2Config:
    if name == "500m":
        return HuesV2Config.prototype_500m()
    if name == "1b":
        return HuesV2Config.scale_1b()
    if name == "tiny":
        return HuesV2Config.tiny_debug()
    raise ValueError(f"Unknown preset: {name}")


def cmd_budget(preset: str) -> None:
    cfg = _get_preset(preset)
    # Build on PyTorch meta device so 500M/1.3B parameter breakdown uses 0 bytes of RAM
    with torch.device("meta"):
        model = HuesV2Model(cfg)
    rep = model.parameter_report()
    tot_m = rep["total"] / 1e6
    act_m = rep["active_stem_plus_cortex"] / 1e6
    print(f"=== HuesV2 Parameter & Memory Budget (preset={preset}) ===")
    print(f"Total parameters:          {rep['total']:,} ({tot_m:.2f}M)")
    print(f"  Shared Embedding:        {rep['embed']:,} ({rep['embed']/1e6:.2f}M)")
    print(f"  Brainstem (non-emb):     {rep['stem']:,} ({rep['stem']/1e6:.2f}M)")
    print(f"  Cortex total:            {rep['cortex']:,} ({rep['cortex']/1e6:.2f}M)")
    print(f"    Attention:             {rep['cortex_attn']:,} ({rep['cortex_attn']/1e6:.2f}M)")
    print(f"    Shared Experts:        {rep['cortex_shared']:,} ({rep['cortex_shared']/1e6:.2f}M)")
    print(f"    Routed MoE Experts:    {rep['cortex_moe_routed']:,} ({rep['cortex_moe_routed']/1e6:.2f}M)")
    print(f"    Engram O(1) Memory:    {rep['engram']:,} ({rep['engram']/1e6:.2f}M)")
    print(f"    Titans Neural LTM:     {rep['titans']:,} ({rep['titans']/1e6:.2f}M)")
    print(f"Active per Cortex step:    {rep['active_cortex_step']:,} ({rep['active_cortex_step']/1e6:.2f}M)")
    print(f"Active (Stem + Cortex):    {rep['active_stem_plus_cortex']:,} ({act_m:.2f}M)")
    print("Memory Footprints:")
    print(f"  BF16 total / active:     {rep['total']*2/1024**2:.1f} MiB / {rep['active_stem_plus_cortex']*2/1024**2:.1f} MiB")
    print(f"  INT4 total / active:     {rep['total']*0.5/1024**2:.1f} MiB / {rep['active_stem_plus_cortex']*0.5/1024**2:.1f} MiB")
    print(f"  1.58-bit total / active: {rep['total']*0.2/1024**2:.1f} MiB / {rep['active_stem_plus_cortex']*0.2/1024**2:.1f} MiB")


def cmd_smoke() -> None:
    torch.set_num_threads(min(6, os.cpu_count() or 6))
    cfg = HuesV2Config.tiny_debug()
    samples = [
        "<user> Привет, расскажи что такое HuesOS? <assistant> <think> HuesOS Rust Ring-3 </think> HuesOS это микроядерная ОС на Rust с IOMMU и HxFS v7.",
        "<user> Как работает HxFS v7? <assistant> <think> HxFS CoW snapshots </think> HxFS v7 поддерживает Copy-on-Write снапшоты и AES-256-XTS.",
        "// file: crates/huesos-kernel/src/main.rs\npub fn kernel_main() -> ! { loop {} }",
    ]
    tok = ByteBPETokenizer()
    tok.train(samples, vocab_size=cfg.vocab_size, min_frequency=1)

    model = HuesV2Model(cfg)
    opt = ApolloOptimizer(model.parameters(), lr=2e-3, rank=8)

    encoded = [tok.encode(s, add_bos=True, add_eos=True) for s in samples]
    max_len = max(len(x) for x in encoded)
    batch = torch.zeros((len(encoded), max_len), dtype=torch.long)
    for i, ids in enumerate(encoded):
        batch[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    model.train()
    for step in range(4):
        opt.zero_grad()
        out = model(batch[:, :-1], targets=batch[:, 1:], pad_id=tok.pad_id)
        out["loss"].backward()
        opt.step()
        print(
            f"[step {step+1}] loss={out['loss'].item():.3f} "
            f"cortex={out['cortex_loss'].item():.3f} "
            f"entropy={out['router_entropy']:.3f}"
        )

    sleep = SleepConsolidator(model, archive=EpisodeArchive(":memory:"), base_lr=1e-3, apollo_rank=8)
    rep = sleep.run_sleep_cycle(
        [(samples[0], encoded[0]), (samples[1], encoded[1])],
        eval_sequences=[encoded[2]],
        steps_per_cycle=2,
        allow_growth=True,
    )
    print(
        f"[sleep #{rep.sleep_index}] kept={rep.kept_episodes} "
        f"rolled_back={rep.rolled_back} params={rep.total_params_before:,}->{rep.total_params_after:,}"
    )

    prompt = torch.tensor([tok.encode("<user> Что такое HuesOS? <assistant>", add_bos=True)], dtype=torch.long)
    gen_ids, _ = model.generate(prompt, max_new_tokens=16, temperature=0.0, speculative=True, eos_id=tok.eos_id)
    print("Generated:", tok.decode(gen_ids[0].tolist(), skip_special=False))


def cmd_prepare_huesos(repo_path: str, out_path: str, max_chars: int) -> None:
    chunks = collect_huesos_corpus(repo_path, max_chars=max_chars)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(
                json.dumps(
                    {"rel_path": ch.rel_path, "kind": ch.kind, "text": ch.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
    rust_n = sum(1 for c in chunks if c.kind == "rust")
    md_n = sum(1 for c in chunks if c.kind == "markdown")
    print(f"Prepared {len(chunks)} chunks (rust={rust_n}, markdown={md_n}) -> {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HuesV2 architecture CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_budget = sub.add_parser("budget", help="Print parameter & memory budget")
    p_budget.add_argument("--preset", choices=["500m", "1b", "tiny"], default="500m")

    sub.add_parser("smoke", help="Run tiny end-to-end training + sleep + speculative decode smoke test")

    p_prep = sub.add_parser("prepare-huesos", help="Filter and structurally chunk HuesOS repo into JSONL")
    p_prep.add_argument("repo_path", help="Local path to HuesOS checkout")
    p_prep.add_argument("--out", default="huesos_corpus.jsonl", help="Output JSONL path")
    p_prep.add_argument("--max-chars", type=int, default=1600)

    args = parser.parse_args(argv)
    if args.command == "budget":
        cmd_budget(args.preset)
    elif args.command == "smoke":
        cmd_smoke()
    elif args.command == "prepare-huesos":
        cmd_prepare_huesos(args.repo_path, args.out, args.max_chars)


if __name__ == "__main__":
    main()
