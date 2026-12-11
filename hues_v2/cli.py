"""CLI utilities for HuesV2: budget, smoke, datasets, training, benchmarking, arena & chat."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import torch

from .apollo import ApolloOptimizer
from .baseline import BaselineConfig, BaselineGPT, load_any_checkpoint
from .benchmark import evaluate_model_benchmarks, format_benchmark_comparison
from .chat import run_interactive_chat
from .config import HuesV2Config
from .data_huesos import build_huesos_qa_chunks, collect_huesos_corpus
from .datasets import build_balanced_dataset
from .model import HuesV2Model
from .sleep import EpisodeArchive, SleepConsolidator
from .tags import infer_tags_from_text, tags_to_multihot
from .tokenizer import ByteBPETokenizer
from .trainer import HuesV2Trainer, TrainConfig, load_training_samples, resolve_device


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


def _configure_threads(threads: int = 0) -> None:
    """CPU thread count for tokenization/BPE/CPU training.

    Colab notebooks only report 2 logical CPUs; oversubscribing them (or leaving the
    default at all cores) makes the many small GEMMs thrash. The tokenizer work here is
    single-threaded python, so 4 is a safe ceiling.
    """
    if threads and threads > 0:
        torch.set_num_threads(threads)
    else:
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 4)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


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
    _configure_threads(0)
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


def cmd_prepare_dataset(args: argparse.Namespace) -> None:
    stats = build_balanced_dataset(
        out_path=args.out,
        ru_paths=args.ru,
        rust_paths=args.rust,
        huesos_path=args.huesos,
        with_builtin=not args.no_builtin,
        download_ru=args.download_ru,
        download_rust_repos=args.download_rust,
        hf_ru_repo=args.hf_ru_repo,
        hf_ru_count=args.download_hf_ru,
        hf_chat_repo=args.hf_chat_repo,
        hf_chat_count=args.download_hf_chat,
        hf_rust_repo=args.hf_rust_repo,
        hf_rust_count=args.download_hf_rust,
        rust_repo_max_chunks=args.rust_max_chunks,
        dedup_lines=not args.no_dedup_lines,
        ru_ratio=args.ru_ratio,
        max_total_chunks=args.max_chunks,
        seed=args.seed,
    )
    print(
        f"Prepared balanced dataset -> {stats['out_path']} | "
        f"chunks={stats['total_chunks']} (ru={stats['ru_chunks']} [uniq {stats['unique_ru']}], "
        f"rust={stats['rust_chunks']} [uniq {stats['unique_rust']}]) | "
        f"char_share: RU={stats['ru_chars_pct']:.1f}% / Rust={stats['rust_chars_pct']:.1f}% | "
        f"dedup={stats['dropped_duplicates']} leaked_dropped={stats['dropped_benchmark_leaks']}",
        flush=True,
    )


def _read_texts_for_tok(corpus_paths: list[str], max_docs: int = 0) -> list[str]:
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
                if max_docs > 0 and len(texts) >= max_docs:
                    return texts
    return texts


def cmd_train_tok(
    corpus_paths: list[str],
    out_path: str,
    vocab_size: int,
    min_freq: int,
    max_docs: int = 40000,
) -> None:
    texts = _read_texts_for_tok(corpus_paths, max_docs=max_docs)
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


def _load_or_train_tok(
    tok_path: Path,
    corpus_paths: list[str],
    target_vocab_size: int,
    min_freq: int = 2,
) -> ByteBPETokenizer:
    if tok_path.exists():
        return ByteBPETokenizer.load(tok_path)
    texts = _read_texts_for_tok(corpus_paths, max_docs=25000)
    print(f"Training fresh ByteBPETokenizer (target_vocab={target_vocab_size}) on {len(texts)} docs...", flush=True)
    tok = ByteBPETokenizer()
    tok.train(
        texts,
        vocab_size=target_vocab_size,
        min_frequency=min_freq,
        progress_fn=lambda done, total, freq: (
            print(f"  [tok] merges {done}/{total} (top_freq={freq})", flush=True)
            if done % 2000 == 0 or done == total
            else None
        ),
    )
    tok.save(tok_path)
    print(f"Trained fresh tokenizer ({tok.vocab_size}) -> {tok_path}", flush=True)
    return tok


def _load_all_samples(
    corpus_paths: list[str],
    tok: ByteBPETokenizer,
    num_tags: int,
    seq_len: int,
    use_cache: bool,
) -> list:
    samples = []
    for cp in corpus_paths:
        print(f"Tokenizing corpus {cp}...", flush=True)
        part = load_training_samples(
            cp,
            tokenizer=tok,
            num_tags=num_tags,
            seq_len=seq_len,
            use_cache=use_cache,
        )
        print(f"  -> {len(part)} chunks from {cp}", flush=True)
        samples.extend(part)
    print(f"Loaded {len(samples)} total training chunks (seq_len<={seq_len})", flush=True)
    return samples


def cmd_train(args: argparse.Namespace) -> None:
    _configure_threads(args.threads)
    cfg = _get_preset(args.preset)
    cfg.use_grad_checkpoint = bool(args.grad_checkpoint)
    cfg.moe_routing = args.routing
    cfg.moe_target_experts = float(args.experts_per_token)
    cfg.moe_gate_k_max = int(args.gate_k_max)
    cfg.moe_gate_bias_lr = float(args.gate_bias_lr)
    cfg.moe_gate_st_weight = args.gate_weight_mode == "straight_through"
    cfg.moe_gate_cover_floor = bool(args.gate_cover_floor)
    cfg.moe_gate_difficulty = bool(getattr(args, "gate_difficulty", False))
    cfg.moe_difficulty_scale = float(getattr(args, "difficulty_scale", 2.0))
    cfg.moe_top_p = float(getattr(args, "top_p", 0.4))
    cfg.moe_dynamic_loss_weight = float(getattr(args, "dynamic_loss", 0.0))
    cfg.moe_difficulty_loss_weight = float(getattr(args, "difficulty_loss_weight", 0.05))
    if getattr(args, "loss_chunk", -1) is not None and args.loss_chunk >= 0:
        cfg.loss_chunk_tokens = int(args.loss_chunk)
    if args.no_engram_sparse:
        cfg.engram_sparse = False
    corpus_paths = args.corpus if isinstance(args.corpus, list) else [args.corpus]

    pack = bool(args.pack or args.fast)
    cache_tok = bool(args.cache_tok or args.fast)
    mtp_every = args.mtp_every if args.mtp_every is not None else (3 if args.fast else 1)
    stem_loops = args.stem_loops if args.stem_loops is not None else (2 if args.fast else None)

    tok_path = Path(args.tok)
    tok = _load_or_train_tok(tok_path, corpus_paths, cfg.vocab_size, min_freq=1)
    if tok.vocab_size != cfg.vocab_size:
        print(f"Adjusting cfg.vocab_size {cfg.vocab_size} -> {tok.vocab_size} to match {tok_path}", flush=True)
        cfg.vocab_size = tok.vocab_size

    if args.resume and not Path(args.resume).exists():
        raise SystemExit(
            f"--resume path not found: {args.resume}\n"
            "   (Colab wipes /content between sessions - copy the checkpoint back from Drive first)"
        )

    if args.resume and Path(args.resume).exists():
        model, meta = load_any_checkpoint(args.resume)
        if tok.vocab_size > model.cfg.vocab_size:
            raise ValueError(
                f"Tokenizer vocab ({tok.vocab_size}) exceeds checkpoint vocab ({model.cfg.vocab_size})"
            )
        if hasattr(model.cfg, "use_grad_checkpoint"):
            model.cfg.use_grad_checkpoint = bool(args.grad_checkpoint)
        # Keep the memory-saving chunked-logits budget; the checkpoint was saved by a build
        # that already had it, but older files may lack the field entirely.
        if args.loss_chunk >= 0:
            model.cfg.loss_chunk_tokens = int(args.loss_chunk)
        elif not hasattr(model.cfg, "loss_chunk_tokens") or not model.cfg.loss_chunk_tokens:
            model.cfg.loss_chunk_tokens = 512
        if args.no_engram_sparse:
            for mod in model.modules():
                if isinstance(mod, torch.nn.Embedding) and mod.sparse:
                    mod.sparse = False
        print(f"Resumed checkpoint {args.resume} ({model.__class__.__name__}, meta={meta})", flush=True)
    elif args.baseline:
        b_cfg = BaselineConfig.from_hues_config(cfg, match=args.baseline_match)
        model = BaselineGPT(b_cfg)
        print(
            f"Initialized BaselineGPT (match={args.baseline_match}: {model.parameter_report()['total']:,} params, layers={b_cfg.n_layers})",
            flush=True,
        )
    else:
        model = HuesV2Model(cfg)
        rep = model.parameter_report()
        print(
            f"Initialized HuesV2 ({args.preset}: {rep['total']:,} total, {rep['active_stem_plus_cortex']:,} active)",
            flush=True,
        )

    samples = _load_all_samples(
        corpus_paths,
        tok=tok,
        num_tags=cfg.num_tags,
        seq_len=args.seq_len,
        use_cache=cache_tok,
    )

    warmup_steps = (
        args.warmup_steps
        if args.warmup_steps >= 0
        else (10 if args.steps <= 200 else min(100, max(10, args.steps // 20)))
    )

    tcfg = TrainConfig(
        max_steps=args.steps,
        max_seconds=args.max_seconds,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        micro_batch_size=int(getattr(args, "micro_batch", 0) or 0),
        seq_len=args.seq_len,
        lr=args.lr,
        warmup_steps=warmup_steps,
        apollo_rank=args.apollo_rank,
        optimizer_type=args.opt,
        freeze_stem=args.freeze_stem,
        freeze_stem_batches=int(getattr(args, "freeze_stem_batches", 0) or 0),
        use_bfloat16=args.bf16,
        amp_mode=args.amp,
        device=args.device,
        pack_sequences=pack,
        mtp_every=mtp_every,
        stem_loops=stem_loops,
        use_compile=args.compile,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        save_optimizer=bool(args.save_opt),
        val_fraction=float(getattr(args, "val_fraction", 0.1)),
        gate_warmup_steps=int(getattr(args, "gate_warmup_steps", 0)),
        router_lr_scale=float(getattr(args, "router_lr_scale", 1.0)),
    )
    trainer = HuesV2Trainer(model, tcfg, pad_id=tok.pad_id)

    opt_resume_path = args.resume_opt or (f"{args.resume}.opt.pt" if args.resume else None)
    if opt_resume_path:
        if trainer.load_optimizer_state(opt_resume_path):
            print(f"Resumed optimizer state from {opt_resume_path}", flush=True)
        elif args.resume:
            print(
                f"[warn] no optimizer state at {opt_resume_path} - APOLLO moments restart cold "
                "(expect a short val_ppl spike). Use --save-opt to keep them.",
                flush=True,
            )

    def _log(rec: dict) -> None:
        msg = (
            f"[step {rec['step']:>4}] loss={rec['loss']:.3f} "
            f"cortex={rec['cortex_loss']:.3f} ent={rec['router_entropy']:.3f}"
        )
        if "experts_per_token" in rec:
            msg += (
                f" ept={rec['experts_per_token']:.2f}"
                f" cover={rec['token_coverage']:.2f}"
                f" cv={rec['load_cv']:.2f}"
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


def cmd_bench(args: argparse.Namespace) -> None:
    _configure_threads(args.threads)
    dev = resolve_device(args.device)
    tok = ByteBPETokenizer.load(args.tok)

    results = []
    model_a, _ = load_any_checkpoint(args.ckpt, map_location=dev)
    res_a = evaluate_model_benchmarks(model_a, tok, suite=args.suite, device=dev)
    res_a["label"] = Path(args.ckpt).stem
    results.append(res_a)

    if args.baseline:
        model_b, _ = load_any_checkpoint(args.baseline, map_location=dev)
        res_b = evaluate_model_benchmarks(model_b, tok, suite=args.suite, device=dev)
        res_b["label"] = Path(args.baseline).stem
        results.append(res_b)

    print(format_benchmark_comparison(results), flush=True)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report -> {out_p}", flush=True)


def cmd_arena(args: argparse.Namespace) -> None:
    _configure_threads(args.threads)
    cfg = _get_preset(args.preset)
    dev = resolve_device(args.device)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        corpus_paths = list(args.corpus) if args.corpus else []
        if not corpus_paths:
            builtin_jsonl = tmp_path / "builtin_balanced.jsonl"
            st = build_balanced_dataset(builtin_jsonl, with_builtin=True, ru_ratio=0.5)
            print(
                f"Arena auto-corpus: {st['total_chunks']} chunks "
                f"(RU={st['ru_chars_pct']:.1f}% / Rust={st['rust_chars_pct']:.1f}%)",
                flush=True,
            )
            corpus_paths = [str(builtin_jsonl)]

        tok_path = Path(args.tok) if args.tok else (tmp_path / "arena_tok.json")
        tok = _load_or_train_tok(tok_path, corpus_paths, cfg.vocab_size, min_freq=1)
        if tok.vocab_size != cfg.vocab_size:
            cfg.vocab_size = tok.vocab_size

        samples = _load_all_samples(
            corpus_paths,
            tok=tok,
            num_tags=cfg.num_tags,
            seq_len=args.seq_len,
            use_cache=bool(args.cache_tok or args.fast),
        )

        pack = bool(args.pack or args.fast)
        mtp_every = args.mtp_every if args.mtp_every is not None else (3 if args.fast else 1)
        stem_loops = args.stem_loops if args.stem_loops is not None else (2 if args.fast else None)

        torch.manual_seed(args.seed)
        hues_model = HuesV2Model(cfg)
        b_cfg = BaselineConfig.from_hues_config(cfg, match=args.baseline_match)
        torch.manual_seed(args.seed)
        base_model = BaselineGPT(b_cfg)

        out_dir = Path(args.out_dir) if args.out_dir else None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.tok is None:
                tok.save(out_dir / "arena_tok.json")

        print(
            f"\n=== Arena Matchup ({args.preset}) ===\n"
            f"  [1] HuesV2:      {hues_model.parameter_report()['total']:,} total / "
            f"{hues_model.parameter_report()['active_stem_plus_cortex']:,} active\n"
            f"  [2] BaselineGPT: {base_model.parameter_report()['total']:,} dense "
            f"(match={args.baseline_match}, layers={b_cfg.n_layers})",
            flush=True,
        )

        common_tcfg = dict(
            max_steps=args.steps,
            max_seconds=args.budget_seconds,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
        micro_batch_size=int(getattr(args, "micro_batch", 0) or 0),
            seq_len=args.seq_len,
            lr=args.lr,
            apollo_rank=args.apollo_rank,
            amp_mode=args.amp,
            device=args.device,
            pack_sequences=pack,
            use_compile=args.compile,
            eval_interval=max(1, args.steps),
            save_interval=0,
            log_interval=max(1, min(20, args.steps // 5)),
            seed=args.seed,
        )

        print("\n>>> Training HuesV2...", flush=True)
        h_trainer = HuesV2Trainer(
            hues_model,
            TrainConfig(
                **common_tcfg,
                optimizer_type=args.opt,
                mtp_every=mtp_every,
                stem_loops=stem_loops,
            ),
            pad_id=tok.pad_id,
        )
        h_sum = h_trainer.train(
            samples,
            checkpoint_path=(out_dir / "arena_hues_v2.pt") if out_dir else None,
            log_fn=lambda r: print(
                f"  [HuesV2 step {r['step']:>4}] loss={r['loss']:.3f} cortex={r['cortex_loss']:.3f}",
                flush=True,
            ),
        )

        print("\n>>> Training BaselineGPT...", flush=True)
        b_opt = args.baseline_opt or args.opt
        b_trainer = HuesV2Trainer(
            base_model,
            TrainConfig(**common_tcfg, optimizer_type=b_opt),
            pad_id=tok.pad_id,
        )
        b_sum = b_trainer.train(
            samples,
            checkpoint_path=(out_dir / "arena_baseline.pt") if out_dir else None,
            log_fn=lambda r: print(
                f"  [BaseGPT step {r['step']:>4}] loss={r['loss']:.3f}",
                flush=True,
            ),
        )

        h_bench = evaluate_model_benchmarks(hues_model, tok, suite=args.suite, device=dev)
        h_bench["label"] = f"HuesV2 ({args.opt})"
        h_bench["train_summary"] = {k: v for k, v in h_sum.items() if k != "history"}

        b_bench = evaluate_model_benchmarks(base_model, tok, suite=args.suite, device=dev)
        b_bench["label"] = f"BaselineGPT ({b_opt})"
        b_bench["train_summary"] = {k: v for k, v in b_sum.items() if k != "history"}

        results = [h_bench, b_bench]
        print("\n" + format_benchmark_comparison(results), flush=True)
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Saved JSON report -> {out_p}", flush=True)


def cmd_autotune(args: argparse.Namespace) -> None:
    cfg = _get_preset(args.preset)
    dev = resolve_device(args.device)
    n_cpu = os.cpu_count() or 4
    use_ckpt = bool(args.grad_checkpoint or (dev.type == "cuda" and args.preset in ("500m", "1b")))
    cfg.use_grad_checkpoint = use_ckpt

    print(
        f"=== HuesV2 Speed Autotune (preset={args.preset}, device={dev}, cpu_count={n_cpu}, grad_ckpt={use_ckpt}) ===",
        flush=True,
    )
    if dev.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(dev)}", flush=True)
    else:
        gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
        if gov_path.exists():
            gov = gov_path.read_text(encoding="utf-8", errors="ignore").strip()
            print(f"Linux CPU scaling_governor: {gov}", flush=True)
            if gov == "powersave":
                print(
                    "[tip] CPU governor is 'powersave' — laptop may throttle clock speeds & stay cool.\n"
                    "      Plug in AC charger and consider: powerprofilesctl set performance",
                    flush=True,
                )

    model = HuesV2Model(cfg)
    dummy_samples = [
        ([7] * args.seq_len, torch.zeros(cfg.num_tags))
        for _ in range(max(16, args.max_batch * 2))
    ]

    if dev.type == "cpu":
        raw_threads = [1, 2, 4, 6, 8]
        thread_cands = [t for t in raw_threads if t <= max(2, n_cpu)]
        if args.quick:
            thread_cands = [min(2, max(1, n_cpu))]
    else:
        thread_cands = [0]

    if args.quick:
        batch_cands = [min(4, args.max_batch)]
    elif dev.type == "cuda":
        batch_cands = [b for b in (2, 4, 8) if b <= args.max_batch] or [args.max_batch]
    else:
        batch_cands = [4, 8] if args.max_batch >= 8 else [args.max_batch]
    if args.max_batch not in batch_cands:
        batch_cands.append(args.max_batch)

    results: list[tuple[float, int, int, float, float]] = []
    # Quick warmup so first-run allocation overhead doesn't skew first candidate
    if thread_cands[0] > 0:
        torch.set_num_threads(thread_cands[0])
    HuesV2Trainer(
        model,
        TrainConfig(
            max_steps=1,
            batch_size=min(batch_cands),
            seq_len=args.seq_len,
            lr=1e-3,
            device=args.device,
            pack_sequences=False,
            mtp_every=3,
            stem_loops=2,
            val_fraction=0.0,
            eval_interval=0,
            save_interval=0,
            log_interval=100,
        ),
        pad_id=0,
    ).train(dummy_samples)

    steps = max(2, args.steps)
    for n_th in thread_cands:
        if n_th > 0:
            torch.set_num_threads(n_th)
        for bs in sorted(set(batch_cands)):
            tcfg = TrainConfig(
                max_steps=steps,
                batch_size=bs,
                seq_len=args.seq_len,
                lr=1e-3,
                device=args.device,
                pack_sequences=False,
                mtp_every=3,
                stem_loops=2,
                val_fraction=0.0,
                eval_interval=0,
                save_interval=0,
                log_interval=1000,
            )
            try:
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                    torch.cuda.synchronize(dev)
                s = HuesV2Trainer(model, tcfg, pad_id=0).train(dummy_samples)
                vram_mb = (
                    float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
                    if dev.type == "cuda"
                    else 0.0
                )
                tps = float(s["tokens_per_sec"])
                ms = (float(s["elapsed_sec"]) / max(1, steps)) * 1000.0
                results.append((tps, n_th, bs, ms, vram_mb))
                vram_txt = f" | peak_vram={vram_mb:.0f} MiB" if dev.type == "cuda" else ""
                print(
                    f"  threads={n_th or 'auto':>2}  batch={bs:>2}  seq={args.seq_len} -> "
                    f"{tps:7.1f} tok/s ({ms:6.1f} ms/step){vram_txt}",
                    flush=True,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and dev.type == "cuda":
                    torch.cuda.empty_cache()
                    print(f"  threads=auto  batch={bs:>2}  seq={args.seq_len} -> OOM", flush=True)
                else:
                    raise

    if not results:
        print("No batch configuration fit in memory; try smaller --seq-len or --batch-size 1.", flush=True)
        return

    best_tps, best_th, best_bs, best_ms, best_vram = max(results, key=lambda x: x[0])
    th_flag = f" --threads {best_th}" if best_th > 0 else ""
    ckpt_flag = " --grad-checkpoint" if use_ckpt else ""
    dev_flag = f" --device {args.device}" if args.device != "auto" else ""
    print(
        f"\nBest throughput: {best_tps:.1f} tok/s ({best_ms:.1f} ms/step"
        + (f", peak_vram={best_vram:.0f} MiB" if best_vram > 0 else "")
        + f")\nRecommended flags: --fast --batch-size {best_bs} --seq-len {args.seq_len}{ckpt_flag}{th_flag}{dev_flag}",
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

    p_ds = sub.add_parser("prepare-dataset", help="Build balanced RU + Rust JSONL corpus (with optional downloads)")
    p_ds.add_argument("--out", default="hues_v2_dataset.jsonl", help="Output balanced JSONL path")
    p_ds.add_argument("--ru", nargs="*", default=[], help="Local Russian .txt/.jsonl/.md files or dirs")
    p_ds.add_argument("--rust", nargs="*", default=[], help="Local Rust .rs/.jsonl/.md files or dirs")
    p_ds.add_argument("--huesos", default=None, help="Optional local HuesOS repo path")
    p_ds.add_argument("--no-builtin", action="store_true", help="Exclude built-in clean RU + Rust samples")
    p_ds.add_argument("--download-ru", type=int, default=0, help="Fetch N Russian Wikipedia extracts via API")
    p_ds.add_argument("--download-rust", nargs="*", default=[], help="Fetch public GitHub Rust repos (e.g. rust-lang/book rust-lang/rustlings)")
    p_ds.add_argument("--rust-max-chunks", type=int, default=2000, help="Max chunks per GitHub Rust repo (default 2000)")
    p_ds.add_argument("--download-hf-ru", type=int, default=0, help="Stream N RU prose chunks from HuggingFace datasets (Colab)")
    p_ds.add_argument("--hf-ru-repo", default="wikimedia/wikipedia:20231101.ru", help="HF dataset[:config] for RU prose")
    p_ds.add_argument("--download-hf-chat", type=int, default=0, help="Stream N RU dialogue turns (<user>/<assistant>) from HF datasets")
    p_ds.add_argument("--hf-chat-repo", default="IlyaGusev/ru_turbo_saiga", help="HF dataset[:config] for RU dialogues")
    p_ds.add_argument("--download-hf-rust", type=int, default=0, help="Stream N Rust chunks from HF datasets")
    p_ds.add_argument("--hf-rust-repo", default="", help="HF dataset[:config] for Rust code")
    p_ds.add_argument("--no-dedup-lines", action="store_true", help="Disable collapsing repeated lines in local .txt files")
    p_ds.add_argument("--ru-ratio", type=float, default=0.5, help="Target fraction of Russian chunks (default 0.5)")
    p_ds.add_argument("--max-chunks", type=int, default=8000)
    p_ds.add_argument("--seed", type=int, default=42)

    p_tok = sub.add_parser("train-tok", help="Train ByteBPETokenizer on JSONL or text corpus")
    p_tok.add_argument("corpus", nargs="+", help="One or more paths to .jsonl or .txt files")
    p_tok.add_argument("--out", default="hues_v2_tokenizer.json")
    p_tok.add_argument("--vocab-size", type=int, default=32768)
    p_tok.add_argument("--min-freq", type=int, default=2)
    p_tok.add_argument("--max-docs", type=int, default=40000, help="Max docs to scan for BPE vocab training (0 = all)")

    p_train = sub.add_parser("train", help="Train HuesV2 or BaselineGPT with APOLLO/AdamW + Cosine LR")
    p_train.add_argument("corpus", nargs="+", help="One or more paths to .jsonl or .txt files")
    p_train.add_argument("--preset", choices=["tiny", "small", "500m", "1b"], default="small")
    p_train.add_argument("--tok", default="hues_v2_tokenizer.json")
    p_train.add_argument("--out", default="hues_v2.pt")
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--resume-opt", default=None, help="Optional explicit optimizer state path (.opt.pt)")
    p_train.add_argument("--save-opt", action="store_true", help="Save optimizer state (<out>.opt.pt) for smooth resume")
    p_train.add_argument("--steps", type=int, default=100)
    p_train.add_argument("--max-seconds", type=float, default=0.0)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument(
        "--micro-batch",
        type=int,
        default=0,
        help="Split each batch into sub-batches of this many sequences and accumulate grads "
        "(same math, far less activation VRAM; use 1-2 on a 15GB T4)",
    )
    p_train.add_argument("--seq-len", type=int, default=256)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--warmup-steps", type=int, default=-1, help="LR warmup steps (-1 = auto)")
    p_train.add_argument("--apollo-rank", type=int, default=16)
    p_train.add_argument("--opt", choices=["apollo", "adamw"], default="apollo")
    p_train.add_argument("--freeze-stem", action="store_true")
    p_train.add_argument(
        "--freeze-stem-batches",
        type=int,
        default=0,
        help="Freeze the Brainstem for the first N steps, then unfreeze (big warm-start speedup)",
    )
    p_train.add_argument(
        "--loss-chunk",
        type=int,
        default=-1,
        help="Tokens per chunk when projecting 32K-vocab logits during training "
        "(-1 = preset default 512, 0 = full logits tensor, i.e. most VRAM)",
    )
    p_train.add_argument("--bf16", action="store_true")
    p_train.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p_train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_train.add_argument("--threads", type=int, default=0)
    p_train.add_argument("--pack", action="store_true", help="Pack short chunks to eliminate <pad> waste")
    p_train.add_argument("--cache-tok", action="store_true", help="Cache tokenized corpus to disk")
    p_train.add_argument("--mtp-every", type=int, default=None, help="Run MTP head every N steps")
    p_train.add_argument("--stem-loops", type=int, default=None, help="Override Stem loops during train")
    p_train.add_argument("--grad-checkpoint", action="store_true")
    p_train.add_argument(
        "--routing",
        choices=["topk_softmax", "sigmoid_threshold", "top_p"],
        default="topk_softmax",
        help="MoE routing: 'topk_softmax' = HuesV2.0 (fixed k experts, default), "
        "'sigmoid_threshold' = HuesV2.1 per-expert gate (variable experts per token)",
    )
    p_train.add_argument(
        "--experts-per-token",
        type=float,
        default=1.5,
        help="HuesV2.1 only: target average number of active experts per token "
        "(calibrates the initial thresholds and the controller target)",
    )
    p_train.add_argument(
        "--gate-k-max",
        type=int,
        default=4,
        help="HuesV2.1 only: hard ceiling of experts per token (bounds pathological rows)",
    )
    p_train.add_argument("--no-engram-sparse", action="store_true", help="Use dense gradients for Engram tables")
    p_train.add_argument("--compile", action="store_true")
    p_train.add_argument("--fast", action="store_true", help="Enable fast preset (--pack --cache-tok --mtp-every 3 --stem-loops 2)")
    p_train.add_argument("--baseline", action="store_true", help="Train dense BaselineGPT instead of HuesV2")
    p_train.add_argument("--baseline-match", choices=["active", "total"], default="active")
    p_train.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Fraction of chunks held out for validation (0 disables eval entirely)",
    )
    p_train.add_argument(
        "--gate-bias-lr",
        type=float,
        default=0.3,
        help="HuesV2.1 only: threshold controller gain (logit units per step, on the smoothed rate)",
    )
    p_train.add_argument(
        "--top-p",
        type=float,
        default=0.4,
        help="--routing top_p only: keep experts until their cumulative router mass reaches p "
        "(0.4 = the ACL'24 'Harder Task Needs More Experts' default)",
    )
    p_train.add_argument(
        "--dynamic-loss",
        type=float,
        default=0.0,
        help="--routing top_p only: coefficient of the router-entropy penalty (paper's dynamic "
        "loss); prevents buying extra experts with a flat router",
    )
    p_train.add_argument(
        "--difficulty-loss-weight",
        type=float,
        default=0.05,
        help="--gate-difficulty only: coefficient of MSE(difficulty head, router entropy)",
    )
    p_train.add_argument(
        "--gate-weight-mode",
        choices=["straight_through", "normalized"],
        default="straight_through",
        help="HuesV2.1 only: mixing weights over admitted experts. 'straight_through' (default) "
        "keeps the exact same forward as 'normalized' but lets the router learn from tokens "
        "with a single admitted expert; 'normalized' is the old saturating masked softmax",
    )
    p_train.add_argument(
        "--gate-difficulty",
        action="store_true",
        help="HuesV2.1 only: learned per-token difficulty head shifts all thresholds "
        "(more experts on hard tokens, fewer on easy ones); zero-init, so it starts neutral",
    )
    p_train.add_argument(
        "--difficulty-scale",
        type=float,
        default=2.0,
        help="HuesV2.1 only: how many logits the difficulty head may shift the thresholds by",
    )
    p_train.add_argument(
        "--gate-cover-floor",
        action="store_true",
        help="HuesV2.1 only: admit the best expert for tokens no threshold admits "
        "(costs ~0.2 experts/token, gives those tokens a routed branch)",
    )
    p_train.add_argument(
        "--router-lr-scale",
        type=float,
        default=1.0,
        help="HuesV2.1 only: LR multiplier for the router/tag-prior projection. The admission "
        "threshold makes ept a step function of router weights; <1 stabilises it",
    )
    p_train.add_argument(
        "--gate-warmup-steps",
        type=int,
        default=50,
        help="HuesV2.1 only: re-fit the expert thresholds on every batch for this many steps",
    )
    p_train.add_argument("--eval-interval", type=int, default=25)
    p_train.add_argument("--save-interval", type=int, default=50)
    p_train.add_argument("--log-interval", type=int, default=5)

    p_bench = sub.add_parser("bench", help="Evaluate HuesV2 (and optional BaselineGPT) on RU Grammar & Rust Coding")
    p_bench.add_argument("--ckpt", required=True, help="Primary model checkpoint (.pt)")
    p_bench.add_argument("--baseline", default=None, help="Optional second checkpoint to compare side-by-side")
    p_bench.add_argument("--tok", required=True, help="Tokenizer JSON path")
    p_bench.add_argument("--suite", choices=["all", "ru", "rust"], default="all")
    p_bench.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_bench.add_argument("--threads", type=int, default=0)
    p_bench.add_argument("--json-out", default=None)

    p_arena = sub.add_parser("arena", help="Train HuesV2 vs BaselineGPT under identical budget and benchmark both")
    p_arena.add_argument("corpus", nargs="*", help="Optional .jsonl/.txt paths (defaults to built-in balanced RU+Rust)")
    p_arena.add_argument("--preset", choices=["tiny", "small", "500m"], default="small")
    p_arena.add_argument("--tok", default=None, help="Optional tokenizer path (trains fresh if omitted/missing)")
    p_arena.add_argument("--steps", type=int, default=200)
    p_arena.add_argument("--budget-seconds", type=float, default=0.0, help="Optional equal wall-clock cap per model (s)")
    p_arena.add_argument("--batch-size", type=int, default=4)
    p_arena.add_argument("--grad-accum", type=int, default=1)
    p_arena.add_argument("--seq-len", type=int, default=192)
    p_arena.add_argument("--lr", type=float, default=1.2e-3)
    p_arena.add_argument("--apollo-rank", type=int, default=16)
    p_arena.add_argument("--opt", choices=["apollo", "adamw"], default="apollo")
    p_arena.add_argument("--baseline-opt", choices=["apollo", "adamw"], default=None)
    p_arena.add_argument("--baseline-match", choices=["active", "total"], default="active")
    p_arena.add_argument("--suite", choices=["all", "ru", "rust"], default="all")
    p_arena.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    p_arena.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_arena.add_argument("--threads", type=int, default=0)
    p_arena.add_argument("--pack", action="store_true")
    p_arena.add_argument("--cache-tok", action="store_true")
    p_arena.add_argument("--mtp-every", type=int, default=None)
    p_arena.add_argument("--stem-loops", type=int, default=None)
    p_arena.add_argument("--compile", action="store_true")
    p_arena.add_argument("--fast", action="store_true")
    p_arena.add_argument("--out-dir", default=None)
    p_arena.add_argument("--json-out", default=None)
    p_arena.add_argument("--seed", type=int, default=42)

    p_tune = sub.add_parser("autotune", help="Benchmark threads & batch size on this machine to maximize tok/s")
    p_tune.add_argument("--preset", choices=["tiny", "small", "500m"], default="small")
    p_tune.add_argument("--seq-len", type=int, default=256)
    p_tune.add_argument("--max-batch", type=int, default=8)
    p_tune.add_argument("--steps", type=int, default=3)
    p_tune.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_tune.add_argument("--grad-checkpoint", action="store_true")
    p_tune.add_argument("--quick", action="store_true")

    p_chat = sub.add_parser("chat", help="Launch interactive HuesV2 chat with sleep consolidation")
    p_chat.add_argument("--preset", choices=["tiny", "small", "500m"], default="small")
    p_chat.add_argument("--ckpt", default="hues_v2.pt")
    p_chat.add_argument("--tok", default="hues_v2_tokenizer.json")
    p_chat.add_argument("--archive", default="hues_v2_archive.sqlite3")
    p_chat.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_chat.add_argument("--max-new-tokens", type=int, default=128)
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
    elif args.command == "prepare-dataset":
        cmd_prepare_dataset(args)
    elif args.command == "train-tok":
        cmd_train_tok(args.corpus, args.out, args.vocab_size, args.min_freq, max_docs=args.max_docs)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "bench":
        cmd_bench(args)
    elif args.command == "arena":
        cmd_arena(args)
    elif args.command == "autotune":
        cmd_autotune(args)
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
            max_new_tokens=args.max_new_tokens,
            device=args.device,
        )


if __name__ == "__main__":
    main()
