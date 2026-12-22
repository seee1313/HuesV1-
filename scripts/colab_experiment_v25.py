"""Google Colab experiment runner: BaselineGPT vs Hues V2.2 (steps) vs Hues V2.5 (3200 steps + Sleep + Post-train).

Designed for Google Colab T4 (15 GB VRAM, fp16). Run as:
    !python scripts/colab_experiment_v25.py --out-dir /content/hues_v25_exp

Or with a quick smoke budget first:
    !python scripts/colab_experiment_v25.py --out-dir /content/hues_v25_smoke --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from hues_v2.apollo import ApolloOptimizer, clip_grad_norm_safe
from hues_v2.baseline import BaselineConfig, BaselineGPT
from hues_v2.benchmark import evaluate_model_benchmarks, format_benchmark_comparison
from hues_v2.config import HuesV2Config
from hues_v2.datasets import build_balanced_dataset
from hues_v2.model import HuesV2Model
from hues_v2.sleep import EpisodeArchive, SleepConsolidator
from hues_v2.tags import infer_tags_from_text, tags_to_multihot
from hues_v2.tokenizer import ByteBPETokenizer
from hues_v2.trainer import HuesV2Trainer, TrainConfig, load_training_samples, resolve_device


def build_50m_config(top_p: float = 0.4, vocab_size: int = 16384) -> HuesV2Config:
    """~50M-class HuesV2.2/V2.5 config tuned for a single T4 GPU (15 GB VRAM)."""
    return HuesV2Config(
        vocab_size=vocab_size,
        d_emb=256,
        max_seq_len=512,
        d_stem=256,
        stem_heads=4,
        stem_kv_heads=2,
        stem_d_ff=640,
        stem_prelude_layers=1,
        stem_core_layers=2,
        stem_coda_layers=1,
        stem_max_loops=3,
        stem_bptt_loops=2,
        num_tags=64,
        latent_cot_steps=3,
        d_cortex=384,
        cortex_layers=6,
        cortex_heads=6,
        cortex_kv_heads=2,
        cortex_shared_d_ff=512,
        cortex_n_experts=16,
        cortex_expert_d_ff=256,
        cortex_top_k=2,
        cortex_mtp_steps=2,
        moe_routing="top_p",
        moe_top_p=top_p,
        engram_layers=(1, 4),
        engram_slots=24576,
        engram_dim=128,
        engram_conv_kernel=4,
        titans_layers=(3,),
        titans_dim=192,
        titans_ff=384,
        use_grad_checkpoint=True,
        loss_chunk_tokens=512,
    )


def inject_identity_docs(dataset_path: Path, repo_root: Path, repeats: int = 3) -> int:
    """Append CONSTITUTION.md and SOUL.md chunks into the pretraining JSONL."""
    added = 0
    docs = [repo_root / "CONSTITUTION.md", repo_root / "SOUL.md"]
    with dataset_path.open("a", encoding="utf-8") as f:
        for doc in docs:
            if not doc.exists():
                continue
            text = doc.read_text(encoding="utf-8")
            # Split into ~1800-char overlapping paragraphs so they fit max_seq_len=512
            parts = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 80]
            chunks: list[str] = []
            buf: list[str] = []
            buf_len = 0
            for p in parts:
                if buf and buf_len + len(p) > 1600:
                    chunks.append("\n\n".join(buf))
                    buf = [p]
                    buf_len = len(p)
                else:
                    buf.append(p)
                    buf_len += len(p) + 2
            if buf:
                chunks.append("\n\n".join(buf))
            for _ in range(repeats):
                for ch in chunks:
                    f.write(
                        json.dumps(
                            {
                                "rel_path": doc.name,
                                "kind": "identity",
                                "text": ch,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    added += 1
    return added


def make_rlvr_tasks() -> list[tuple[str, str]]:
    """Small verifiable math / logic / Rust syntax tasks for RLVR prototype."""
    return [
        ("<user> Сколько будет 17 + 25? <assistant>", "42"),
        ("<user> Сколько будет 9 * 8? <assistant>", "72"),
        ("<user> Сколько будет 100 - 37? <assistant>", "63"),
        ("<user> Сколько будет 144 / 12? <assistant>", "12"),
        ("<user> Напиши пустую функцию main на Rust. <assistant>", "fn main()"),
        ("<user> Какое ключевое слово в Rust создаёт изменяемую переменную? <assistant>", "mut"),
        ("<user> Какое ключевое слово в Rust объявляет структуру? <assistant>", "struct"),
        ("<user> Какой макрос в Rust печатает строку с переводом строки? <assistant>", "println!"),
    ]


def rlaif_proxy_score(text: str) -> float:
    """Rule-based proxy aligned with CONSTITUTION.md / SOUL.md (no external judge API).

    Rewards: concise clarity, honest uncertainty markers when appropriate, clean punctuation.
    Penalizes: empty output, heavy repetition, broken UTF-8/replacement chars.
    """
    s = text.strip()
    if len(s) < 6:
        return -1.0
    score = 0.0
    if "\ufffd" in s:
        score -= 1.0
    words = s.lower().split()
    if words:
        unique_ratio = len(set(words)) / len(words)
        score += 1.0 * unique_ratio
        if unique_ratio < 0.45:
            score -= 0.8
    if any(p in s for p in (".", "!", "?", ";")):
        score += 0.25
    honesty_markers = ("не знаю", "не уверен", "гипотез", "провер", "оценк", "возможно", "огранич")
    if any(m in s.lower() for m in honesty_markers):
        score += 0.35
    if 12 <= len(words) <= 90:
        score += 0.2
    return score


def generate_text(
    model: HuesV2Model,
    tok: ByteBPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 48,
    temperature: float = 0.7,
) -> tuple[str, list[int]]:
    ids = tok.encode(prompt, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        out_ids, _, _ = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            speculative=False,
            eos_id=tok.eos_id,
            no_repeat_ngram_size=3,
            repetition_penalty=1.08,
        )
    full = out_ids[0].tolist()
    gen_part = full[len(ids):]
    return tok.decode(gen_part, skip_special=True), full


def run_posttrain_pipeline(
    model: HuesV2Model,
    tok: ByteBPETokenizer,
    sleep: SleepConsolidator,
    eval_ids: list[list[int]],
    device: torch.device,
    rounds: int = 2,
) -> dict[str, Any]:
    """Experimental RLVR -> RaR -> RLAIF(proxy) -> CaSP -> Self-Play loop on Hues V2.5."""
    log: dict[str, Any] = {"stages": []}
    tasks = make_rlvr_tasks()
    opt = ApolloOptimizer(model.parameters(), lr=2e-4, rank=16)

    # 1. RLVR (verifiable reward policy-gradient step with baseline)
    rlvr_hits = 0
    rlvr_total = 0
    model.train()
    for _ in range(rounds):
        for prompt, expected in tasks:
            reply, full_ids = generate_text(model, tok, prompt, device, max_new_tokens=24, temperature=0.8)
            reward = 1.0 if expected.lower() in reply.lower() else -0.2
            rlvr_hits += int(reward > 0)
            rlvr_total += 1
            if len(full_ids) < 3:
                continue
            seq = torch.tensor([full_ids[: model.cfg.max_seq_len]], dtype=torch.long, device=device)
            opt.zero_grad()
            out = model(seq[:, :-1], targets=seq[:, 1:], pad_id=tok.pad_id)
            loss = out["loss"] * (-reward if reward < 0 else reward)
            # Keep updates gentle and bounded
            if reward > 0:
                loss.backward()
                clip_grad_norm_safe(model.parameters(), 1.0)
                opt.step()
    log["stages"].append({"stage": "RLVR", "hits": rlvr_hits, "total": rlvr_total})

    # 2. RaR (Rephrase and Respond) -> consolidate into Sleep
    rar_prompts = [
        "Объясни честно, почему маленький эксперимент не доказывает результат на большой модели.",
        "Как в Rust работает заимствование (borrow checker) простыми словами?",
        "Почему иногда лучше сказать 'я не знаю', чем выдумывать ответ?",
    ]
    rar_episodes: list[tuple[str, list[int]]] = []
    for p in rar_prompts:
        rephrased, _ = generate_text(
            model, tok, f"<user> Перефразируй точнее вопрос: {p} <assistant>", device, max_new_tokens=40
        )
        ans, _ = generate_text(
            model, tok, f"<user> {p}\nУточнённый вопрос: {rephrased} <assistant>", device, max_new_tokens=56
        )
        text = f"<user> {p} <assistant> {ans}"
        rar_episodes.append((text, tok.encode(text, add_bos=True, add_eos=True)))
    rep_rar = sleep.run_sleep_cycle(rar_episodes, eval_sequences=eval_ids[:8], steps_per_cycle=2, allow_growth=False)
    log["stages"].append({"stage": "RaR+Sleep", "kept": rep_rar.kept_episodes, "rolled_back": rep_rar.rolled_back})

    # 3. RLAIF (Constitution + Soul rule-based proxy)
    rlaif_episodes: list[tuple[str, list[int]]] = []
    for p in rar_prompts:
        candidates = [
            generate_text(model, tok, f"<user> {p} <assistant>", device, max_new_tokens=56, temperature=0.85)[0]
            for _ in range(3)
        ]
        scored = sorted(((rlaif_proxy_score(c), c) for c in candidates), key=lambda x: x[0], reverse=True)
        best_score, best_text = scored[0]
        if best_score > 0:
            full = f"<user> {p} <assistant> {best_text}"
            rlaif_episodes.append((full, tok.encode(full, add_bos=True, add_eos=True)))
    rep_rlaif = sleep.run_sleep_cycle(
        rlaif_episodes, eval_sequences=eval_ids[:8], steps_per_cycle=2, allow_growth=False
    ) if rlaif_episodes else None
    log["stages"].append(
        {
            "stage": "RLAIF_proxy+Sleep",
            "note": "rule-based proxy, NOT an independent LLM judge",
            "kept": rep_rlaif.kept_episodes if rep_rlaif else 0,
            "rolled_back": rep_rlaif.rolled_back if rep_rlaif else False,
        }
    )

    # 4. CaSP (Context-aware Self-Pruning / selective archive consolidation)
    rep_casp = sleep.run_sleep_cycle(
        rar_episodes + rlaif_episodes,
        eval_sequences=eval_ids[:12],
        steps_per_cycle=2,
        allow_growth=True,
    )
    log["stages"].append(
        {
            "stage": "CaSP+Sleep",
            "kept": rep_casp.kept_episodes,
            "dropped_water": rep_casp.dropped_water,
            "dropped_noise": rep_casp.dropped_noise,
            "rolled_back": rep_casp.rolled_back,
            "experts_grown": rep_casp.experts_grown,
        }
    )

    # 5. Self-Play
    sp_episodes: list[tuple[str, list[int]]] = []
    seeds = [
        "Придумай один короткий вопрос про русскую литературу и ответь на него.",
        "Придумай один короткий вопрос про владение памятью в Rust и ответь на него.",
    ]
    for s in seeds:
        q, _ = generate_text(model, tok, f"<user> {s} <assistant>", device, max_new_tokens=32, temperature=0.9)
        a, _ = generate_text(model, tok, f"<user> {q} <assistant>", device, max_new_tokens=56, temperature=0.75)
        if rlaif_proxy_score(a) > 0:
            full = f"<user> {q} <assistant> {a}"
            sp_episodes.append((full, tok.encode(full, add_bos=True, add_eos=True)))
    rep_sp = sleep.run_sleep_cycle(
        sp_episodes, eval_sequences=eval_ids[:8], steps_per_cycle=2, allow_growth=False
    ) if sp_episodes else None
    log["stages"].append(
        {
            "stage": "Self-Play+Sleep",
            "kept": rep_sp.kept_episodes if rep_sp else 0,
            "rolled_back": rep_sp.rolled_back if rep_sp else False,
        }
    )
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/content/hues_v25_exp")
    ap.add_argument("--dataset", type=str, default="", help="Existing JSONL dataset path; if empty, downloads RU+Rust.")
    ap.add_argument("--max-chunks", type=int, default=45000)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--v22-steps", type=int, default=4500)
    ap.add_argument("--v25-pretrain-steps", type=int, default=3200)
    ap.add_argument("--v25-sleep-cycles", type=int, default=20)
    ap.add_argument("--sleep-episodes-per-cycle", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="Tiny fast sanity run.")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    amp_mode = "fp16" if device.type == "cuda" else "none"
    print(f"=== Device: {device} | AMP: {amp_mode} | Out: {out_dir} ===")

    if args.smoke:
        args.max_chunks = 600
        args.vocab_size = 4096
        args.v22_steps = 40
        args.v25_pretrain_steps = 25
        args.v25_sleep_cycles = 2
        args.sleep_episodes_per_cycle = 8
        args.batch_size = 2
        args.micro_batch = 2

    # 1. Dataset (RU literature/text + Rust + Constitution/Soul)
    if args.dataset:
        ds_path = Path(args.dataset)
    else:
        ds_path = out_dir / "balanced_ru_rust.jsonl"
        if not ds_path.exists():
            print("Preparing balanced RU + Rust dataset (with HF streaming if available)...")
            build_balanced_dataset(
                out_path=ds_path,
                ru_ratio=0.75,
                max_chunks=args.max_chunks,
                download_hf_ru=0 if args.smoke else 25000,
                download_hf_chat=0 if args.smoke else 5000,
                download_ru=200 if args.smoke else 1500,
                download_rust=["seee1313/HuesOS"] if args.smoke else ["seee1313/HuesOS", "rust-lang/rustlings"],
            )
    added_id = inject_identity_docs(ds_path, repo_root, repeats=1 if args.smoke else 3)
    print(f"Identity chunks appended (CONSTITUTION.md + SOUL.md): {added_id}")

    samples = load_training_samples([str(ds_path)])
    texts = [s[0] for s in samples]
    print(f"Loaded {len(texts):,} text chunks.")

    # 2. Shared tokenizer
    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists():
        tok = ByteBPETokenizer.load(tok_path)
    else:
        tok = ByteBPETokenizer()
        tok.train(texts[: min(len(texts), 15000)], vocab_size=args.vocab_size, min_frequency=2)
        tok.save(tok_path)
    print(f"Tokenizer ready: vocab={tok.vocab_size}")

    # 3. Shared config (~50M)
    cfg = build_50m_config(top_p=0.4, vocab_size=tok.vocab_size)
    cfg.save_json(out_dir / "hues_cfg.json")

    def make_train_cfg(steps: int, ckpt: Path) -> TrainConfig:
        return TrainConfig(
            steps=steps,
            batch_size=args.batch_size,
            micro_batch=args.micro_batch,
            lr=args.lr,
            device=str(device),
            amp=amp_mode,
            pack=True,
            cache_tok=True,
            mtp_every=3,
            stem_bptt_loops=2,
            save_opt=True,
            checkpoint_path=str(ckpt),
            seed=args.seed,
        )

    # 4. BaselineGPT (steps only)
    base_ckpt = out_dir / "baseline_gpt.pt"
    if not base_ckpt.exists():
        print(f"\n--- Training BaselineGPT ({args.v22_steps} steps) ---")
        with torch.device("meta"):
            ref_hues = HuesV2Model(cfg)
        base_cfg = BaselineConfig.match_hues(ref_hues, match="active")
        base_model = BaselineGPT(base_cfg)
        trainer_base = HuesV2Trainer(base_model, tok, make_train_cfg(args.v22_steps, base_ckpt))
        trainer_base.train(samples)
    else:
        base_model = BaselineGPT.load_checkpoint(base_ckpt, map_location=device) if hasattr(BaselineGPT, "load_checkpoint") else None

    # 5. Hues V2.2 (steps only, top_p=0.4)
    v22_ckpt = out_dir / "hues_v22.pt"
    print(f"\n--- Training Hues V2.2 ({args.v22_steps} steps, top_p=0.4) ---")
    v22_model = HuesV2Model(cfg)
    trainer_v22 = HuesV2Trainer(v22_model, tok, make_train_cfg(args.v22_steps, v22_ckpt))
    trainer_v22.train(samples)

    # 6. Hues V2.5 (3200 pretrain steps -> Sleep-only -> Post-train)
    v25_ckpt = out_dir / "hues_v25.pt"
    print(f"\n--- Training Hues V2.5 Pretrain ({args.v25_pretrain_steps} steps) ---")
    v25_model = HuesV2Model(cfg)
    trainer_v25 = HuesV2Trainer(v25_model, tok, make_train_cfg(args.v25_pretrain_steps, v25_ckpt))
    trainer_v25.train(samples)

    print(f"\n--- Hues V2.5 Sleep-Only Phase ({args.v25_sleep_cycles} cycles) ---")
    archive = EpisodeArchive(out_dir / "hues_v25_archive.sqlite3")
    sleep = SleepConsolidator(v25_model, archive=archive, base_lr=args.lr * 0.5, apollo_rank=16)

    rng = random.Random(args.seed + 1)
    eval_texts = rng.sample(texts, min(32, len(texts)))
    eval_ids = [tok.encode(t, add_bos=True, add_eos=True)[: cfg.max_seq_len] for t in eval_texts]
    sleep_reports = []
    for cyc in range(args.v25_sleep_cycles):
        batch_texts = rng.sample(texts, min(args.sleep_episodes_per_cycle, len(texts)))
        episodes = [(t, tok.encode(t, add_bos=True, add_eos=True)[: cfg.max_seq_len]) for t in batch_texts]
        rep = sleep.run_sleep_cycle(
            episodes,
            eval_sequences=eval_ids[:16],
            steps_per_cycle=2,
            allow_growth=(cyc % 5 == 4),
        )
        sleep_reports.append(
            {
                "cycle": cyc + 1,
                "kept": rep.kept_episodes,
                "rolled_back": rep.rolled_back,
                "pre_eval": rep.pre_eval_loss,
                "post_eval": rep.post_eval_loss,
                "experts_grown": rep.experts_grown,
            }
        )
        print(
            f"  [sleep {cyc+1}/{args.v25_sleep_cycles}] kept={rep.kept_episodes} "
            f"eval={rep.pre_eval_loss}->{rep.post_eval_loss} rollback={rep.rolled_back}"
        )

    print("\n--- Hues V2.5 Post-Train (RLVR -> RaR -> RLAIF proxy -> CaSP -> Self-Play) ---")
    posttrain_log = run_posttrain_pipeline(v25_model, tok, sleep, eval_ids, device, rounds=1 if args.smoke else 2)
    torch.save({"config": cfg.to_dict(), "state_dict": v25_model.state_dict()}, v25_ckpt)
    archive.close()

    # 7. Benchmarks
    print("\n--- Running RU + Rust Benchmarks ---")
    rep_v22 = evaluate_model_benchmarks(v22_model, tok, device=device)
    rep_v25 = evaluate_model_benchmarks(v25_model, tok, device=device)
    print(format_benchmark_comparison(rep_v25, rep_v22))

    report = {
        "args": vars(args),
        "device": str(device),
        "identity_chunks_added": added_id,
        "num_texts": len(texts),
        "v25_sleep_reports": sleep_reports,
        "v25_posttrain": posttrain_log,
        "bench_v22": rep_v22,
        "bench_v25": rep_v25,
    }
    report_path = out_dir / "colab_v25_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nDONE. Paste or upload: {report_path}")


if __name__ == "__main__":
    main()
