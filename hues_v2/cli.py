"""CLI utilities for HuesV2: budget, smoke, HuesOS corpus prep, tokenizer, training, and chat."""

import argparse
import json
import os
from pathlib import Path
import torch

from .apollo import ApolloOptimizer
from .chat import run_interactive_chat
from .config import HuesV2Config
from .data_huesos import build_huesos_qa_chunks, collect_huesos_corpus
from .model import HuesV2Model
from .sleep import EpisodeArchive, SleepConsolidator
from .tags import infer_tags_from_text, tags_to_multihot
from .tokenizer import ByteBPETokenizer
from .trainer import HuesV2Trainer, TrainConfig, load_training_samples


def _get_preset(name: str) -> HuesV2Config:
    if name == "small":
        return HuesV2Config.small_30m()
    if name == "500m":
        return HuesV2Config.prototype_500m()
    if name == "1b":
        return HuesV2Config.scale_1b()
    if name == "tiny":
        return HuesV2Config.tiny_debug()
    raise ValueError(f"Unknown preset: {name}")


def cmd_budget(preset: str) -> None:
    cfg = _get_preset(preset)
    # Build on PyTorch meta device so 500M/1B parameter breakdown uses 0 bytes of RAM
    with torch.device("meta"):
        model = HuesV2Model(cfg)
    rep = model.parameter_report()
    tot_m = rep["total"] / 1e6
    act_m = rep["active_stem_plus_cortex"] / 1e6
    print(f"=== HuesV2 Parameter & Memory Budget (preset={preset}) ===")
    print(f"Total parameters:          {rep['total']:,} ({tot_m:.2f}M)")
    print(f"  Shared Embedding:        {rep['embed']:,} ({rep['embed']/1e6:.2f}M)")
    print(f"  Brainstem (non-verbal):  {rep['stem']:,} ({rep['stem']/1e6:.2f}M)")
    print(f"  Cortex total:            {rep['cortex']:,} ({rep['cortex']/1e6:.2f}M)")
    print(f"    Attention:             {rep['cortex_attn']:,} ({rep['cortex_attn']/1e6:.2f}M)")
    print(f"    Shared Experts:        {rep['cortex_shared']:,} ({rep['cortex_shared']/1e6:.2f}M)")
    print(f"    Routed MoE Experts:    {rep['cortex_moe_routed']:,} ({rep['cortex_moe_routed']/1e6:.2f}M)")
    print(f"    Cortex MTP Spec Draft: {rep['cortex_mtp']:,} ({rep['cortex_mtp']/1e6:.2f}M)")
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
        "<user> Привет, расскажи что такое HuesOS? <assistant> HuesOS это микроядерная ОС на Rust с IOMMU и HxFS v7.",
        "<user> Как работает HxFS v7? <assistant> HxFS v7 поддерживает Copy-on-Write снапшоты и AES-256-XTS.",
        "// file: crates/huesos-kernel/src/main.rs\npub fn kernel_main() -> ! { loop {} }",
    ]
    tok = ByteBPETokenizer()
    tok.train(samples, vocab_size=cfg.vocab_size, min_frequency=1)

    model = HuesV2Model(cfg)
    opt = ApolloOptimizer(model.parameters(), lr=2e-3, rank=8)

    encoded = [tok.encode(s, add_bos=True, add_eos=True) for s in samples]
    tag_vecs = torch.stack(
        [
            tags_to_multihot(infer_tags_from_text(s), num_tags=cfg.num_tags)
            for s in samples
        ],
        dim=0,
    )
    max_len = max(len(x) for x in encoded)
    batch = torch.zeros((len(encoded), max_len), dtype=torch.long)
    for i, ids in enumerate(encoded):
        batch[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)

    model.train()
    for step in range(4):
        opt.zero_grad()
        out = model(
            batch[:, :-1],
            targets=batch[:, 1:],
            tag_targets=tag_vecs,
            pad_id=tok.pad_id,
        )
        out["loss"].backward()
        opt.step()
        print(
            f"[step {step+1}] loss={out['loss'].item():.3f} "
            f"cortex={out['cortex_loss'].item():.3f} "
            f"mtp={out['mtp_loss'].item():.3f} "
            f"tag={out['tag_loss'].item():.3f} "
            f"entropy={out['router_entropy']:.3f}"
        )

    sleep = SleepConsolidator(
        model, archive=EpisodeArchive(":memory:"), base_lr=1e-3, apollo_rank=8
    )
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

    prompt = torch.tensor(
        [tok.encode("<user> Что такое HuesOS? <assistant>", add_bos=True)],
        dtype=torch.long,
    )
    gen_ids, _, info = model.generate(
        prompt,
        max_new_tokens=16,
        temperature=0.0,
        speculative=True,
        eos_id=tok.eos_id,
        return_info=True,
    )
    print("Stem tags:", ", ".join(f"{t}:{p:.2f}" for t, p in info["top_tags"]))
    print(
        f"Speculative: {info['spec_accepted']}/{info['spec_drafted']} | Generated:",
        tok.decode(gen_ids[0].tolist(), skip_special=False),
    )


def cmd_prepare_huesos(
    repo_path: str,
    out_path: str,
    max_chars: int,
    with_qa: bool = True,
) -> None:
    chunks = collect_huesos_corpus(repo_path, max_chars=max_chars)
    qa_chunks = build_huesos_qa_chunks(chunks) if with_qa else []
    all_chunks = chunks + qa_chunks
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(
                json.dumps(
                    {"rel_path": ch.rel_path, "kind": ch.kind, "text": ch.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
    rust_n = sum(1 for c in chunks if c.kind == "rust")
    md_n = sum(1 for c in chunks if c.kind == "markdown")
    print(
        f"Prepared {len(all_chunks)} chunks (rust={rust_n}, markdown={md_n}, qa={len(qa_chunks)}) -> {out}"
    )


def cmd_train_tok(corpus_paths: list[str], out_path: str, vocab_size: int, min_freq: int) -> None:
    texts: list[str] = []
    for cp in corpus_paths:
        p = Path(cp)
        if not p.exists():
            raise FileNotFoundError(f"Corpus not found: {cp}")
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                if p.suffix == ".jsonl":
                    try:
                        texts.append(str(json.loads(raw).get("text", "")))
                    except json.JSONDecodeError:
                        texts.append(raw)
                else:
                    texts.append(raw)

    print(f"Training ByteBPETokenizer (target_vocab={vocab_size}) on {len(texts)} docs...", flush=True)
    tok = ByteBPETokenizer()
    tok.train(
        texts,
        vocab_size=vocab_size,
        min_frequency=min_freq,
        progress_fn=lambda done, total, freq: print(
            f"  [train-tok] merges {done}/{total} (top_freq={freq})", flush=True
        ),
    )
    tok.save(out_path)
    print(f"Trained ByteBPETokenizer (vocab={tok.vocab_size}) on {len(texts)} docs -> {out_path}", flush=True)


def cmd_train(args: argparse.Namespace) -> None:
    torch.set_num_threads(min(6, os.cpu_count() or 6))
    cfg = _get_preset(args.preset)
    corpus_paths = args.corpus if isinstance(args.corpus, list) else [args.corpus]

    tok_path = Path(args.tok)
    if tok_path.exists():
        tok = ByteBPETokenizer.load(tok_path)
        if tok.vocab_size != cfg.vocab_size:
            print(f"Adjusting cfg.vocab_size {cfg.vocab_size} -> {tok.vocab_size} to match {tok_path}", flush=True)
            cfg.vocab_size = tok.vocab_size
    else:
        tok = ByteBPETokenizer()
        raw_lines: list[str] = []
        for cp in corpus_paths:
            raw_lines.extend(Path(cp).read_text(encoding="utf-8", errors="ignore").splitlines())
            if len(raw_lines) >= 2000:
                break
        tok.train(raw_lines[:2000], vocab_size=cfg.vocab_size, min_frequency=1)
        tok.save(tok_path)
        print(f"Trained fresh tokenizer ({tok.vocab_size}) -> {tok_path}", flush=True)

    if args.resume and Path(args.resume).exists():
        model, meta = HuesV2Model.load_checkpoint(args.resume)
        print(f"Resumed checkpoint {args.resume} (meta={meta})", flush=True)
    else:
        model = HuesV2Model(cfg)
        print(f"Initialized HuesV2 ({args.preset}: {model.parameter_report()['total']:,} params)", flush=True)

    samples = []
    for cp in corpus_paths:
        print(f"Tokenizing corpus {cp}...", flush=True)
        part = load_training_samples(
            cp,
            tokenizer=tok,
            num_tags=cfg.num_tags,
            seq_len=args.seq_len,
        )
        print(f"  -> {len(part)} chunks from {cp}", flush=True)
        samples.extend(part)
    print(f"Loaded {len(samples)} total training chunks (seq_len<={args.seq_len})", flush=True)

    tcfg = TrainConfig(
        max_steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        apollo_rank=args.apollo_rank,
        freeze_stem=args.freeze_stem,
        use_bfloat16=args.bf16,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
    )
    trainer = HuesV2Trainer(model, tcfg, pad_id=tok.pad_id)

    def _log(rec: dict) -> None:
        msg = (
            f"[step {rec['step']:>4}] loss={rec['loss']:.3f} "
            f"cortex={rec['cortex_loss']:.3f} ent={rec['router_entropy']:.3f}"
        )
        if "val_ppl" in rec:
            msg += f" | val_loss={rec['val_loss']:.3f} val_ppl={rec['val_ppl']:.2f}"
        print(msg, flush=True)

    summary = trainer.train(samples, checkpoint_path=args.out, log_fn=_log)
    print(
        f"Training done: {summary['steps']} steps | {summary['tokens_per_sec']:.1f} tok/s | "
        f"loss {summary['initial_loss']:.3f} -> {summary['final_loss']:.3f} | saved -> {args.out}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="HuesV2 architecture CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_budget = sub.add_parser("budget", help="Print parameter & memory budget")
    p_budget.add_argument("--preset", choices=["tiny", "small", "500m", "1b"], default="500m")

    sub.add_parser("smoke", help="Run tiny end-to-end training + sleep + speculative decode smoke test")

    p_prep = sub.add_parser("prepare-huesos", help="Filter and structurally chunk HuesOS repo into JSONL")
    p_prep.add_argument("repo_path", help="Local path to HuesOS checkout")
    p_prep.add_argument("--out", default="huesos_corpus.jsonl", help="Output JSONL path")
    p_prep.add_argument("--max-chars", type=int, default=1600)
    p_prep.add_argument("--no-qa", action="store_true", help="Skip synthesized <user>/<assistant> Q&A pairs")

    p_tok = sub.add_parser("train-tok", help="Train ByteBPETokenizer on JSONL or text corpus")
    p_tok.add_argument("corpus", nargs="+", help="One or more paths to .jsonl or .txt files")
    p_tok.add_argument("--out", default="hues_v2_tokenizer.json")
    p_tok.add_argument("--vocab-size", type=int, default=32768)
    p_tok.add_argument("--min-freq", type=int, default=2)

    p_train = sub.add_parser("train", help="Train HuesV2 model with APOLLO + Cosine LR")
    p_train.add_argument("corpus", nargs="+", help="One or more paths to .jsonl or .txt files")
    p_train.add_argument("--preset", choices=["tiny", "small", "500m"], default="small")
    p_train.add_argument("--tok", default="hues_v2_tokenizer.json")
    p_train.add_argument("--out", default="hues_v2.pt")
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--steps", type=int, default=100)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument("--seq-len", type=int, default=256)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--apollo-rank", type=int, default=16)
    p_train.add_argument("--freeze-stem", action="store_true")
    p_train.add_argument("--bf16", action="store_true")
    p_train.add_argument("--eval-interval", type=int, default=25)
    p_train.add_argument("--save-interval", type=int, default=50)
    p_train.add_argument("--log-interval", type=int, default=5)

    p_chat = sub.add_parser("chat", help="Launch interactive HuesV2 chat with sleep consolidation")
    p_chat.add_argument("--preset", choices=["tiny", "small", "500m"], default="small")
    p_chat.add_argument("--ckpt", default="hues_v2.pt")
    p_chat.add_argument("--tok", default="hues_v2_tokenizer.json")
    p_chat.add_argument("--archive", default="hues_v2_archive.sqlite3")
    p_chat.add_argument("--temp", type=float, default=0.0)
    p_chat.add_argument("--rep-penalty", type=float, default=1.08)
    p_chat.add_argument("--freq-penalty", type=float, default=0.0)
    p_chat.add_argument("--no-repeat-ngram", type=int, default=3)

    args = parser.parse_args(argv)
    if args.command == "budget":
        cmd_budget(args.preset)
    elif args.command == "smoke":
        cmd_smoke()
    elif args.command == "prepare-huesos":
        cmd_prepare_huesos(args.repo_path, args.out, args.max_chars, with_qa=not args.no_qa)
    elif args.command == "train-tok":
        cmd_train_tok(args.corpus, args.out, args.vocab_size, args.min_freq)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "chat":
        run_interactive_chat(
            preset=args.preset,
            ckpt_path=args.ckpt,
            tok_path=args.tok,
            archive_path=args.archive,
            temperature=args.temp,
            repetition_penalty=args.rep_penalty,
            frequency_penalty=args.freq_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram,
        )


if __name__ == "__main__":
    main()
