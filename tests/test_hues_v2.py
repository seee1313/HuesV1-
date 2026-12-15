from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


class TokenizerAndDataTests(unittest.TestCase):
    def test_public_pure_python_api_works_without_torch(self):
        script = """
import builtins
original_import = builtins.__import__
def no_torch(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise ModuleNotFoundError('simulated missing optional dependency: torch')
    return original_import(name, *args, **kwargs)
builtins.__import__ = no_torch
from hues_v2 import ByteBPETokenizer, infer_tags_from_text
assert ByteBPETokenizer().decode(ByteBPETokenizer().encode('Привет')) == 'Привет'
assert infer_tags_from_text('Как дела?')
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_byte_bpe_lossless_roundtrip_and_persistence(self):
        from hues_v2.tokenizer import ByteBPETokenizer

        corpus = [
            "Привет бро! HuesOS — микроядро на Rust -> Ring-3 :: HxFS v7 🚀",
            "pub fn schedule_next(cpu: u32) -> Option<TaskId> { None }",
            "<think> Проверка тега </think> Ответ с пунктуацией, цифрами 12345 и \nпереносом.",
        ]
        tok = ByteBPETokenizer()
        tok.train(corpus * 3, vocab_size=400, min_frequency=2)
        self.assertGreater(len(tok.merges), 10)

        for sample in corpus:
            ids = tok.encode(sample, add_bos=True, add_eos=True)
            self.assertEqual(ids[0], tok.bos_id)
            self.assertEqual(ids[-1], tok.eos_id)
            decoded = tok.decode(ids, skip_special=True)
            self.assertEqual(decoded, sample.replace("<think>", "").replace("</think>", ""))
            self.assertEqual(tok.decode(ids, skip_special=False), f"<bos>{sample}<eos>")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tok.json"
            tok.save(p)
            tok2 = ByteBPETokenizer.load(p)
            for sample in corpus:
                self.assertEqual(tok.encode(sample), tok2.encode(sample))

    def test_huesos_corpus_filter_and_structural_chunking(self):
        from hues_v2.data_huesos import collect_huesos_corpus

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "third_party" / "doom").mkdir(parents=True)
            (root / "third_party" / "doom" / "doom.rs").write_text("pub fn doom() {}", encoding="utf-8")

            (root / "crates" / "kernel" / "src").mkdir(parents=True)
            (root / "crates" / "kernel" / "src" / "sched.rs").write_text(
                "/// EEVDF scheduler\npub struct Scheduler {\n    tick: u64,\n}\n\n"
                "pub fn pick_next() -> usize {\n    0\n}\n",
                encoding="utf-8",
            )
            hex_table = "pub static TABLE: &[u32] = &[\n" + ", ".join(["0x1a2b"] * 80) + "\n];\n"
            (root / "crates" / "kernel" / "src" / "tables.rs").write_text(hex_table, encoding="utf-8")

            (root / "docs").mkdir(parents=True)
            (root / "docs" / "SCHED.md").write_text(
                "# Scheduler\nEEVDF design\n\n## Runqueue\nPer-CPU queues\n",
                encoding="utf-8",
            )
            (root / "Cargo.lock").write_text("[[package]]\nname = \"x\"\n", encoding="utf-8")

            chunks = collect_huesos_corpus(root, max_chars=500)
            rel_paths = {c.rel_path for c in chunks}
            self.assertIn("crates/kernel/src/sched.rs", rel_paths)
            self.assertIn("docs/SCHED.md", rel_paths)
            self.assertNotIn("third_party/doom/doom.rs", rel_paths)
            self.assertNotIn("crates/kernel/src/tables.rs", rel_paths)
            self.assertNotIn("Cargo.lock", rel_paths)
            self.assertTrue(any(c.text.startswith("// file: crates/kernel/src/sched.rs") for c in chunks))
            self.assertTrue(any(c.text.startswith("# file: docs/SCHED.md") for c in chunks))

            from hues_v2.data_huesos import build_huesos_qa_chunks

            qa_chunks = build_huesos_qa_chunks(chunks)
            self.assertGreaterEqual(len(qa_chunks), 4)
            self.assertTrue(all("<user>" in c.text and "<assistant>" in c.text for c in qa_chunks))

    def test_core_tag_inference(self):
        from hues_v2.tags import CORE_TAGS, infer_tags_from_text, tags_to_multihot

        tags = infer_tags_from_text(
            "Как работает HxFS v7? pub fn mount() -> Result<(), Err> { todo!() }",
            rel_path="crates/hxfs/src/lib.rs",
            kind="rust",
        )
        self.assertIn(CORE_TAGS.index("#rust"), tags)
        self.assertIn(CORE_TAGS.index("#huesos"), tags)
        self.assertIn(CORE_TAGS.index("#russian"), tags)
        self.assertIn(CORE_TAGS.index("#question"), tags)
        self.assertIn(CORE_TAGS.index("#code"), tags)

        if torch is not None:
            vec = tags_to_multihot(tags, num_tags=64)
            self.assertEqual(tuple(vec.shape), (64,))
            self.assertGreaterEqual(float(vec.sum().item()), 5.0)


@unittest.skipIf(torch is None, "PyTorch is required for HuesV2 model tests")
class HuesV2ModelTests(unittest.TestCase):
    def test_500m_and_small_30m_budgets_on_meta_device(self):
        from hues_v2 import HuesV2Config, HuesV2Model

        cfg_500 = HuesV2Config.prototype_500m()
        with torch.device("meta"):
            model_500 = HuesV2Model(cfg_500)
        rep_500 = model_500.parameter_report()
        self.assertGreater(rep_500["total"], 500_000_000)
        self.assertLess(rep_500["total"], 525_000_000)
        self.assertLess(rep_500["stem"], 26_000_000)
        self.assertGreater(rep_500["cortex_mtp"], 4_000_000)
        self.assertGreater(rep_500["engram"], 95_000_000)
        self.assertLess(rep_500["active_stem_plus_cortex"], 135_000_000)

        cfg_small = HuesV2Config.small_30m()
        with torch.device("meta"):
            model_small = HuesV2Model(cfg_small)
        rep_small = model_small.parameter_report()
        self.assertGreater(rep_small["total"], 25_000_000)
        self.assertLess(rep_small["total"], 45_000_000)
        self.assertLess(rep_small["active_stem_plus_cortex"], 20_000_000)

    def test_nonverbal_brainstem_outputs_tags_bridge_and_assoc(self):
        from hues_v2 import HuesV2Config, HuesV2Model

        cfg = HuesV2Config.tiny_debug()
        model = HuesV2Model(cfg)
        self.assertFalse(hasattr(model.stem, "lm_head"))
        self.assertFalse(hasattr(model.stem, "mtp_proj"))

        x = torch.randint(8, cfg.vocab_size, (2, 10))
        out = model(x, targets=x, pad_id=0)
        self.assertEqual(tuple(out["tag_probs"].shape), (2, 10, cfg.num_tags))
        self.assertTrue(bool((out["tag_probs"] >= 0).all() and (out["tag_probs"] <= 1).all()))
        self.assertEqual(tuple(out["assoc_query"].shape), (2, 10, cfg.d_emb))
        self.assertGreater(float(out["mtp_loss"].item()), 0.0)

        analysis = model.analyze_prompt(x[:1])
        self.assertGreaterEqual(len(analysis["top_tags"]), 1)
        self.assertLessEqual(len(analysis["top_tags"]), 5)
        self.assertEqual(tuple(analysis["assoc_query"].shape), (1, cfg.d_emb))

    def test_engram_cached_decode_matches_full_sequence(self):
        from hues_v2.engram import EngramMemory

        torch.manual_seed(7)
        engram = EngramMemory(d_model=64, num_slots=256, d_engram=16, conv_kernel=4)
        torch.nn.init.normal_(engram.causal_conv.weight, std=0.05)
        engram.eval()
        ids = torch.tensor([[12, 44, 79, 103, 18]], dtype=torch.long)
        hidden = torch.randn(1, 5, 64)

        full_out = engram(hidden, ids)
        _, conv_cache = engram(hidden[:, :3, :], ids[:, :3], use_cache=True)
        step_out, conv_cache = engram(
            hidden[:, 3:4, :],
            ids[:, 3:4],
            prev_tokens=ids[:, :3],
            past_conv=conv_cache,
            use_cache=True,
        )
        step_out_4, _ = engram(
            hidden[:, 4:5, :],
            ids[:, 4:5],
            prev_tokens=ids[:, :4],
            past_conv=conv_cache,
            use_cache=True,
        )
        self.assertTrue(torch.allclose(full_out[:, 3:4, :], step_out, atol=1e-5))
        self.assertTrue(torch.allclose(full_out[:, 4:5, :], step_out_4, atol=1e-5))

        old_p = sum(p.numel() for p in engram.parameters())
        total_slots = engram.expand_capacity(64)
        self.assertEqual(total_slots, 320)
        self.assertGreater(sum(p.numel() for p in engram.parameters()), old_p)

    def test_titans_ltm_is_causal_and_updates_on_surprise(self):
        from hues_v2.titans import TitansLTM

        torch.manual_seed(11)
        ltm = TitansLTM(d_model=48, d_mem=32, d_ff=64, chunk_size=4)
        state0 = ltm.init_state()

        x1 = torch.randn(1, 10, 48)
        x2 = x1.clone()
        x2[:, 6:, :] = torch.randn(1, 4, 48)

        out1, next_state = ltm(x1, state=state0, update_memory=True)
        out2, _ = ltm(x2, state=state0, update_memory=True)

        self.assertTrue(torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-6))
        self.assertFalse(torch.allclose(next_state.w1, state0.w1))
        self.assertGreaterEqual(next_state.last_surprise, 0.0)

        _, frozen_state = ltm(x1, state=state0, update_memory=False)
        self.assertTrue(torch.allclose(frozen_state.w1, state0.w1))

    def test_moe_tag_prior_routing_and_svd_mitosis(self):
        from hues_v2.cortex import DeepSeekMoELayer

        torch.manual_seed(3)
        moe = DeepSeekMoELayer(
            d_model=48,
            shared_d_ff=64,
            n_experts=4,
            expert_d_ff=48,
            top_k=2,
            num_tags=16,
            tag_prior_scale=2.0,
        )
        x = torch.randn(2, 5, 48)
        tag_a = torch.zeros(2, 1, 16)
        tag_a[:, :, 0] = 1.0
        tag_b = torch.zeros(2, 1, 16)
        tag_b[:, :, 7] = 1.0

        out_a, counts_a, entropy = moe(x, tag_prior=tag_a, update_balance_bias=True)
        out_b, _, _ = moe(x, tag_prior=tag_b, update_balance_bias=False)
        self.assertEqual(tuple(out_a.shape), (2, 5, 48))
        self.assertEqual(int(counts_a.sum().item()), 2 * 5 * 2)
        self.assertGreater(entropy, 0.0)
        self.assertFalse(torch.allclose(out_a, out_b))

        residual = torch.randn(16, 48)
        new_n = moe.grow_expert_from_residual(residual)
        self.assertEqual(new_n, 5)
        self.assertEqual(len(moe.experts), 5)
        self.assertEqual(moe.router.out_features, 5)
        self.assertEqual(moe.tag_prior_proj.out_features, 5)
        out_after, _, _ = moe(x, tag_prior=tag_a)
        self.assertEqual(tuple(out_after.shape), (2, 5, 48))

    def test_apollo_optimizer_and_cortex_mtp_speculative_exactness(self):
        from hues_v2 import ApolloOptimizer, HuesV2Config, HuesV2Model

        torch.manual_seed(42)
        cfg = HuesV2Config.tiny_debug()
        model = HuesV2Model(cfg)
        opt = ApolloOptimizer(model.parameters(), lr=3e-3, rank=8)

        batch = torch.randint(8, cfg.vocab_size, (2, 16))
        tags = torch.zeros((2, cfg.num_tags))
        tags[:, 0] = 1.0
        model.train()
        losses = []
        for _ in range(5):
            opt.zero_grad()
            out = model(batch[:, :-1], targets=batch[:, 1:], tag_targets=tags, pad_id=0)
            out["loss"].backward()
            opt.step()
            losses.append(float(out["loss"].item()))
        self.assertLess(losses[-1], losses[0])

        # Exactness check: naive full-sequence forward == greedy Cortex decoding == greedy MTP speculative decoding
        for layer in model.cortex.layers:
            if layer.engram is not None and layer.engram.causal_conv is not None:
                torch.nn.init.normal_(layer.engram.causal_conv.weight, std=0.05)

        prompt = torch.randint(8, cfg.vocab_size, (1, 6))
        model.eval()
        naive_seq = prompt.clone()
        with torch.no_grad():
            for _ in range(10):
                lg = model(naive_seq, stem_loops=cfg.stem_max_loops)["logits"][:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                naive_seq = torch.cat((naive_seq, torch.tensor([[nxt]])), dim=1)

        seq_std, _, info_std = model.generate(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            speculative=False,
            eos_id=None,
            return_info=True,
        )
        seq_spec, _, info_spec = model.generate(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            speculative=True,
            draft_steps=2,
            eos_id=None,
            return_info=True,
        )
        self.assertEqual(naive_seq.tolist(), seq_std.tolist())
        self.assertEqual(seq_std.tolist(), seq_spec.tolist())
        self.assertEqual(info_std["spec_drafted"], 0)
        self.assertGreater(info_spec["spec_drafted"], 0)

        seq_std_rp, _ = model.generate(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            repetition_penalty=1.08,
            frequency_penalty=0.0,
            no_repeat_ngram_size=3,
            speculative=False,
            eos_id=None,
        )
        seq_spec_rp, _ = model.generate(
            prompt,
            max_new_tokens=10,
            temperature=0.0,
            repetition_penalty=1.08,
            frequency_penalty=0.0,
            no_repeat_ngram_size=3,
            speculative=True,
            draft_steps=2,
            eos_id=None,
        )
        self.assertEqual(seq_std_rp.tolist(), seq_spec_rp.tolist())

    def test_sleep_3phase_eval_rollback_growth_and_checkpoint_roundtrip(self):
        from hues_v2 import (
            ByteBPETokenizer,
            EpisodeArchive,
            HuesV2Config,
            HuesV2Model,
            SleepConsolidator,
        )

        torch.manual_seed(19)
        cfg = HuesV2Config.tiny_debug()
        tok = ByteBPETokenizer()
        texts = [
            "HuesOS использует HxFS v7 и Ring-3 uACPI.",
            "PCI менеджер работает через DeviceLease и IOMMU.",
            "Rust микроядро планирует задачи через EEVDF.",
        ]
        tok.train(texts, vocab_size=cfg.vocab_size, min_frequency=1)
        encoded = [tok.encode(t, add_bos=True, add_eos=True) for t in texts]

        model = HuesV2Model(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "episodes.sqlite3"
            ckpt_path = Path(tmp) / "hues_v2_test.pt"
            archive = EpisodeArchive(db_path)
            sleep = SleepConsolidator(
                model,
                archive=archive,
                base_lr=1e-3,
                growth_surprise_threshold=1.0,
                engram_growth_slots=64,
                apollo_rank=8,
            )

            snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
            sleep.eval_tolerance = -10.0
            rep_rb = sleep.run_sleep_cycle(
                [(texts[0], encoded[0])],
                eval_sequences=[encoded[2]],
                steps_per_cycle=2,
                allow_growth=True,
            )
            self.assertTrue(rep_rb.rolled_back)
            self.assertEqual(rep_rb.experts_grown, 0)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.allclose(v, snap[k]))

            sleep.eval_tolerance = 5.0
            rep_ok = sleep.run_sleep_cycle(
                [(texts[0], encoded[0]), (texts[1], encoded[1])],
                eval_sequences=[encoded[2]],
                steps_per_cycle=2,
                allow_growth=True,
            )
            self.assertFalse(rep_ok.rolled_back)
            self.assertGreater(rep_ok.total_params_after, rep_ok.total_params_before)
            self.assertEqual(rep_ok.experts_grown, 1)
            self.assertEqual(rep_ok.engram_slots_added, 64)
            self.assertGreaterEqual(archive.count(), 1)

            model.save_checkpoint(ckpt_path, extra_meta={"sleep_cycles": 2})
            reloaded, meta = HuesV2Model.load_checkpoint(ckpt_path)
            self.assertEqual(meta["sleep_cycles"], 2)
            reloaded.eval()
            model.eval()
            probe = torch.tensor([encoded[0][:6]], dtype=torch.long)
            with torch.no_grad():
                out1 = model(probe)["logits"]
                out2 = reloaded(probe)["logits"]
            self.assertTrue(torch.allclose(out1, out2, atol=1e-6))
            archive.close()

    def test_trainer_and_chat_session_end_to_end(self):
        from hues_v2 import (
            ByteBPETokenizer,
            HuesV2ChatSession,
            HuesV2Config,
            HuesV2Model,
            HuesV2Trainer,
            TrainConfig,
            load_training_samples,
        )

        torch.manual_seed(77)
        cfg = HuesV2Config.tiny_debug()
        docs = [
            "HuesOS использует микроядро на Rust и файловую систему HxFS v7.",
            "EEVDF планировщик управляет задачами в Ring-3 с помощью IOMMU.",
            "uACPI обрабатывает ACPI таблицы и прерывания PCIe.",
            "DeviceLease контролирует DMA буферы драйверов ядра.",
            "Slab allocator выделяет страницы памяти для процессов.",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            corpus_p = Path(tmp) / "corpus.txt"
            corpus_p.write_text("\n".join(docs * 2), encoding="utf-8")
            ckpt_p = Path(tmp) / "trained.pt"
            tok_p = Path(tmp) / "tok.json"
            db_p = Path(tmp) / "archive.sqlite3"

            tok = ByteBPETokenizer()
            tok.train(docs, vocab_size=cfg.vocab_size, min_frequency=1)
            samples = load_training_samples(corpus_p, tok, num_tags=cfg.num_tags, seq_len=48)
            self.assertGreaterEqual(len(samples), 6)

            model = HuesV2Model(cfg)
            tcfg = TrainConfig(
                max_steps=12,
                batch_size=2,
                seq_len=48,
                lr=3e-3,
                warmup_steps=2,
                apollo_rank=8,
                eval_interval=6,
                save_interval=12,
            )
            trainer = HuesV2Trainer(model, tcfg, pad_id=tok.pad_id)
            summary = trainer.train(samples, checkpoint_path=ckpt_p)
            self.assertTrue(ckpt_p.exists())
            self.assertIsNotNone(summary["initial_val_loss"])
            self.assertIsNotNone(summary["final_val_loss"])
            self.assertLess(summary["final_val_loss"], summary["initial_val_loss"])
            self.assertLess(summary["final_val_ppl"], summary["initial_val_ppl"])

            session = HuesV2ChatSession(
                model=model,
                tokenizer=tok,
                archive_path=db_p,
                checkpoint_path=ckpt_p,
                tokenizer_path=tok_p,
                max_new_tokens=10,
            )
            try:
                session.teach("Что такое HxFS?", "HxFS v7 — файловая система HuesOS с CoW.")
                rep = session.run_sleep(allow_growth=True)
                self.assertIsNotNone(rep)
                tag_info = session.inspect_tags("Покажи код HxFS на Rust")
                self.assertGreaterEqual(len(tag_info["top_tags"]), 1)
                self.assertLessEqual(len(tag_info["top_tags"]), 5)

                ans = session.reply("Что такое HxFS?")
                self.assertIn("top_tags", ans)
                self.assertIn("spec_drafted", ans)
                st = session.stats()
                self.assertGreaterEqual(st["sleep_cycles"], 1)
                session.save_all()
                self.assertTrue(tok_p.exists())
            finally:
                session.close()

            from hues_v2.cli import main as cli_main

            corpus2_p = Path(tmp) / "ru_chat.jsonl"
            corpus2_p.write_text(
                '{"text": "<user> Привет! <assistant> Привет! Давай без кода на русском."}\n'
                '{"text": "<user> Расскажи про HxFS. <assistant> HxFS — файловая система HuesOS."}\n',
                encoding="utf-8",
            )
            cli_tok_p = Path(tmp) / "cli_tok.json"
            cli_ckpt_p = Path(tmp) / "cli_ckpt.pt"
            cli_main(
                [
                    "train-tok",
                    str(corpus_p),
                    str(corpus2_p),
                    "--out",
                    str(cli_tok_p),
                    "--vocab-size",
                    "384",
                    "--min-freq",
                    "1",
                ]
            )
            self.assertTrue(cli_tok_p.exists())
            cli_main(
                [
                    "train",
                    str(corpus_p),
                    str(corpus2_p),
                    "--preset",
                    "tiny",
                    "--tok",
                    str(cli_tok_p),
                    "--out",
                    str(cli_ckpt_p),
                    "--steps",
                    "4",
                    "--batch-size",
                    "2",
                    "--seq-len",
                    "48",
                ]
            )
            self.assertTrue(cli_ckpt_p.exists())

    def test_sleep_archive_isolates_mismatched_tokenizer_and_legacy_rows(self):
        import sqlite3
        import zlib
        import struct
        from hues_v2 import (
            ByteBPETokenizer,
            EpisodeArchive,
            HuesV2ChatSession,
            HuesV2Config,
            HuesV2Model,
        )

        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "shared.sqlite3"
            # Legacy table without tok_sig column containing an out-of-vocab token id (900)
            conn = sqlite3.connect(str(db_p))
            conn.execute(
                """
                CREATE TABLE episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sha256 TEXT UNIQUE NOT NULL,
                    text_zlib BLOB NOT NULL,
                    token_ids_zlib BLOB NOT NULL,
                    embed BLOB NOT NULL,
                    embed_dim INTEGER NOT NULL,
                    surprise REAL NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                )
                """
            )
            legacy_ids = [1, 900, 901, 2]
            raw_ids = struct.pack(f"<{len(legacy_ids)}I", *legacy_ids)
            raw_emb = struct.pack("<64f", *([0.1] * 64))
            conn.execute(
                "INSERT INTO episodes (sha256, text_zlib, token_ids_zlib, embed, embed_dim, surprise, importance, created_at) VALUES (?, ?, ?, ?, 64, 5.0, 99, 0.0)",
                ("legacy_sha", zlib.compress(b"legacy row"), zlib.compress(raw_ids), raw_emb),
            )
            conn.commit()
            conn.close()

            # Check migration + max_vocab_size filter directly
            arch = EpisodeArchive(db_p)
            self.assertEqual(arch.sample_replay(4, max_vocab_size=384), [])
            arch.close()

            # Check full HuesV2ChatSession sleep on shared DB with smaller vocab=384
            tok = ByteBPETokenizer()
            tok.train(["Привет бро! HuesOS Rust HxFS."], vocab_size=384, min_frequency=1)
            cfg = HuesV2Config.tiny_debug()
            cfg.vocab_size = tok.vocab_size
            model = HuesV2Model(cfg)
            session = HuesV2ChatSession(
                model=model,
                tokenizer=tok,
                archive_path=db_p,
                checkpoint_path=Path(tmp) / "c.pt",
                tokenizer_path=Path(tmp) / "t.json",
                max_new_tokens=8,
            )
            try:
                session.teach("Кто автор HuesOS?", "Автор HuesOS и HuesV2 — seee1313, микроядро на Rust.")
                rep = session.run_sleep(allow_growth=False)
                self.assertIsNotNone(rep)
                self.assertEqual(rep.kept_episodes, 1)
            finally:
                session.close()

    def test_baseline_gpt_matches_active_budget_and_kv_cache_parity(self):
        from hues_v2 import (
            BaselineConfig,
            BaselineGPT,
            HuesV2Config,
            HuesV2Model,
            load_any_checkpoint,
        )

        h_small = HuesV2Config.small_30m()
        with torch.device("meta"):
            h_meta = HuesV2Model(h_small)
        h_active = h_meta.parameter_report()["active_stem_plus_cortex"]
        b_small_cfg = BaselineConfig.from_hues_config(h_small, match="active")
        with torch.device("meta"):
            b_meta = BaselineGPT(b_small_cfg)
        b_tot = b_meta.parameter_report()["total"]
        self.assertLess(abs(b_tot - h_active) / h_active, 0.25)

        torch.manual_seed(13)
        h_tiny = HuesV2Config.tiny_debug()
        b_tiny_cfg = BaselineConfig.from_hues_config(h_tiny, match="active")
        b_model = BaselineGPT(b_tiny_cfg)
        b_model.eval()
        prompt = torch.randint(8, b_tiny_cfg.vocab_size, (1, 6))
        naive_seq = prompt.clone()
        with torch.no_grad():
            for _ in range(8):
                lg = b_model(naive_seq)["logits"][:, -1, :]
                nxt = int(torch.argmax(lg, dim=-1).item())
                naive_seq = torch.cat((naive_seq, torch.tensor([[nxt]])), dim=1)
        kv_seq, _ = b_model.generate(prompt, max_new_tokens=8, temperature=0.0, eos_id=None)
        self.assertEqual(naive_seq.tolist(), kv_seq.tolist())

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "base.pt"
            b_model.save_checkpoint(ckpt, extra_meta={"tag": "base"})
            loaded, meta = load_any_checkpoint(ckpt)
            self.assertIsInstance(loaded, BaselineGPT)
            self.assertEqual(meta["tag"], "base")

    def test_balanced_dataset_builder_zero_leakage_packing_and_grad_checkpoint(self):
        from hues_v2 import (
            ByteBPETokenizer,
            HuesV2Config,
            HuesV2Model,
            HuesV2Trainer,
            TrainConfig,
            build_balanced_dataset,
            load_training_samples,
            pack_training_samples,
        )
        from hues_v2.benchmark import RU_GRAMMAR_PAIRS, RU_HELDOUT_TEXTS, RUST_SYNTAX_PAIRS

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            leaky_ru = tmp_p / "leaky_ru.txt"
            leaky_ru.write_text(
                "\n\n".join(
                    [
                        RU_HELDOUT_TEXTS[0],
                        RU_GRAMMAR_PAIRS[0][1],
                        "Чистая заметка про алгоритмы поиска и работу кэша процессора в системе.",
                    ]
                ),
                encoding="utf-8",
            )
            skewed_rust = tmp_p / "many_rust.jsonl"
            lines = [
                '{"text": "pub fn sample_item_%d(x: u32) -> u32 { x.wrapping_add(%d) }", "kind": "rust"}'
                % (i, i)
                for i in range(40)
            ]
            lines.append(
                '{"text": ' + __import__("json").dumps(RUST_SYNTAX_PAIRS[0][1]) + ', "kind": "rust"}'
            )
            skewed_rust.write_text("\n".join(lines), encoding="utf-8")

            ds_out = tmp_p / "balanced.jsonl"
            stats = build_balanced_dataset(
                ds_out,
                ru_paths=[leaky_ru],
                rust_paths=[skewed_rust],
                with_builtin=True,
                ru_ratio=0.5,
                max_total_chunks=200,
            )
            self.assertGreaterEqual(stats["dropped_benchmark_leaks"], 2)
            ds_text_all = ds_out.read_text(encoding="utf-8")
            self.assertNotIn(RU_HELDOUT_TEXTS[0], ds_text_all)
            self.assertNotIn(RU_GRAMMAR_PAIRS[0][1], ds_text_all)
            self.assertNotIn(RUST_SYNTAX_PAIRS[0][1], ds_text_all)
            self.assertGreater(stats["ru_chars_pct"], 40.0)
            self.assertLess(stats["ru_chars_pct"], 60.0)

            cfg = HuesV2Config.tiny_debug()
            cfg.use_grad_checkpoint = True
            tok = ByteBPETokenizer()
            texts = [
                __import__("json").loads(ln)["text"]
                for ln in ds_out.read_text(encoding="utf-8").splitlines()
            ]
            tok.train(texts[:80], vocab_size=cfg.vocab_size, min_frequency=1)

            samples = load_training_samples(
                ds_out, tok, num_tags=cfg.num_tags, seq_len=64, use_cache=True
            )
            packed = pack_training_samples(samples, seq_len=64, seed=7)
            self.assertLessEqual(len(packed), len(samples))
            self.assertTrue(any(t.ndim == 2 for _, t in packed))
            if len(samples) >= 16:
                self.assertTrue(all(len(ids) == 64 for ids, _ in packed))
                self.assertTrue(all(tok.pad_id not in ids for ids, _ in packed))

            model = HuesV2Model(cfg)
            tcfg = TrainConfig(
                max_steps=6,
                batch_size=2,
                seq_len=64,
                lr=2e-3,
                warmup_steps=1,
                apollo_rank=8,
                pack_sequences=True,
                mtp_every=2,
                stem_loops=2,
                eval_interval=6,
                save_interval=0,
            )
            trainer = HuesV2Trainer(model, tcfg, pad_id=tok.pad_id)
            summary = trainer.train(samples)
            self.assertEqual(summary["steps"], 6)

    def test_legacy_checkpoint_compat_and_bench_arena_cli(self):
        import json
        from hues_v2 import HuesV2Config, HuesV2Model
        from hues_v2.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Simulate legacy checkpoint config without engram_sparse / use_grad_checkpoint keys
            cfg = HuesV2Config.tiny_debug()
            model = HuesV2Model(cfg)
            ckpt_p = tmp_p / "legacy.pt"
            legacy_cfg = cfg.to_dict()
            legacy_cfg.pop("engram_sparse", None)
            legacy_cfg.pop("use_grad_checkpoint", None)
            torch.save(
                {
                    "format_version": 2,
                    "config": legacy_cfg,
                    "experts_per_layer": [len(l.moe.experts) for l in model.cortex.layers],
                    "engram_overflow": {},
                    "model_state": model.state_dict(),
                    "extra_meta": {"legacy": True},
                },
                ckpt_p,
            )
            reloaded, meta = HuesV2Model.load_checkpoint(ckpt_p)
            self.assertTrue(meta["legacy"])
            self.assertTrue(reloaded.cfg.engram_sparse)

            ds_p = tmp_p / "ds.jsonl"
            tok_p = tmp_p / "tok.json"
            arena_dir = tmp_p / "arena_out"
            json_rep = tmp_p / "report.json"

            cli_main(["prepare-dataset", "--out", str(ds_p), "--ru-ratio", "0.5"])
            self.assertTrue(ds_p.exists())
            cli_main(
                [
                    "arena",
                    str(ds_p),
                    "--preset",
                    "tiny",
                    "--tok",
                    str(tok_p),
                    "--steps",
                    "4",
                    "--batch-size",
                    "2",
                    "--seq-len",
                    "48",
                    "--fast",
                    "--out-dir",
                    str(arena_dir),
                    "--json-out",
                    str(json_rep),
                ]
            )
            self.assertTrue((arena_dir / "arena_hues_v2.pt").exists())
            self.assertTrue((arena_dir / "arena_baseline.pt").exists())
            self.assertTrue(json_rep.exists())
            report = json.loads(json_rep.read_text(encoding="utf-8"))
            self.assertEqual(len(report), 2)
            for item in report:
                self.assertIn("ru_grammar", item)
                self.assertIn("rust_coding", item)
                self.assertGreater(item["ru_grammar"]["heldout"]["ppl"], 1.0)
                self.assertGreater(item["rust_coding"]["heldout"]["ppl"], 1.0)

            bench_rep = tmp_p / "bench_only.json"
            cli_main(
                [
                    "bench",
                    "--ckpt",
                    str(arena_dir / "arena_hues_v2.pt"),
                    "--baseline",
                    str(arena_dir / "arena_baseline.pt"),
                    "--tok",
                    str(tok_p),
                    "--json-out",
                    str(bench_rep),
                ]
            )
            self.assertTrue(bench_rep.exists())
            cli_main(["autotune", "--preset", "tiny", "--seq-len", "32", "--steps", "2", "--quick"])

    def test_fetch_wikipedia_ru_requests_exintro_and_exlimit(self):
        import json
        from unittest.mock import patch
        from hues_v2.datasets import fetch_wikipedia_ru

        seen_urls = []
        fake_payload = {
            "query": {
                "pages": {
                    str(i): {
                        "title": f"Статья_{i}",
                        "extract": (
                            f"Подробное описание темы номер {i} на чистом русском языке. "
                            "Разработка операционных систем и языковых моделей требует аккуратной "
                            "архитектуры, тестирования модулей и точного контроля памяти. "
                        ) * 2,
                    }
                    for i in range(10)
                }
            }
        }

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=15.0):
            seen_urls.append(req.full_url)
            return _FakeResp(json.dumps(fake_payload, ensure_ascii=False).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            chunks = fetch_wikipedia_ru(target_chunks=8, timeout=5.0)

        self.assertEqual(len(chunks), 8)
        self.assertTrue(seen_urls)
        self.assertIn("exintro=1", seen_urls[0])
        self.assertIn("exlimit=20", seen_urls[0])

    def test_grad_checkpoint_stem_cortex_baseline_and_optimizer_resume(self):
        from hues_v2 import (
            BaselineConfig,
            BaselineGPT,
            ByteBPETokenizer,
            HuesV2Config,
            HuesV2Model,
            HuesV2Trainer,
            TrainConfig,
            load_any_checkpoint,
            load_training_samples,
        )

        torch.manual_seed(101)
        cfg = HuesV2Config.tiny_debug()
        cfg.use_grad_checkpoint = True
        cfg.stem_max_loops = 4
        cfg.stem_bptt_loops = 2

        docs = [
            "HuesOS использует микроядро на Rust и файловую систему HxFS v7.",
            "<user> Что такое HxFS? <assistant> Это файловая система с Copy-on-Write.",
            "pub fn init_ring() -> usize { 42 }",
        ] * 4
        tok = ByteBPETokenizer()
        tok.train(docs, vocab_size=cfg.vocab_size, min_frequency=1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            corp = tmp_p / "corp.txt"
            corp.write_text("\n".join(docs), encoding="utf-8")
            ckpt_p = tmp_p / "model.pt"
            samples = load_training_samples(corp, tok, num_tags=cfg.num_tags, seq_len=48)

            m = HuesV2Model(cfg)
            tcfg1 = TrainConfig(
                max_steps=4,
                batch_size=2,
                seq_len=48,
                lr=2e-3,
                warmup_steps=1,
                apollo_rank=8,
                pack_sequences=True,
                save_optimizer=True,
                eval_interval=4,
                save_interval=4,
            )
            tr1 = HuesV2Trainer(m, tcfg1, pad_id=tok.pad_id)
            tr1.train(samples, checkpoint_path=ckpt_p)
            opt_p = Path(f"{ckpt_p}.opt.pt")
            self.assertTrue(ckpt_p.exists())
            self.assertTrue(opt_p.exists())

            m2, _ = load_any_checkpoint(ckpt_p)
            m2.cfg.use_grad_checkpoint = True
            tr2 = HuesV2Trainer(m2, tcfg1, pad_id=tok.pad_id)
            loaded_ok = tr2.load_optimizer_state(opt_p)
            self.assertTrue(loaded_ok)
            self.assertGreater(len(tr2.optimizer.state), 0)
            first_state = next(iter(tr2.optimizer.state.values()))
            self.assertEqual(first_state["step"], 4)
            # Switching Engram sparse->dense mid-resume must not crash ApolloOptimizer
            for mod in m2.modules():
                if isinstance(mod, torch.nn.Embedding) and mod.sparse:
                    mod.sparse = False
            s2 = tr2.train(samples)
            self.assertEqual(s2["steps"], 4)

        b_cfg = BaselineConfig.from_hues_config(cfg, match="active")
        self.assertTrue(b_cfg.use_grad_checkpoint)
        bm = BaselineGPT(b_cfg)
        bm.train()
        x = torch.randint(4, b_cfg.vocab_size, (2, 16))
        out = bm(x, targets=x)
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in bm.layers.parameters()))

    def test_dedup_repeated_lines_and_hf_streaming_parser(self):
        import sys
        import types
        from hues_v2 import build_balanced_dataset, dedup_repeated_lines, fetch_hf_corpus

        song = (
            "Один на Ниве в открытом поле, и ветер дует издалека.\n"
            "Вы не поверите, машина-вездеход едет через лес.\n"
            "Один на Ниве в открытом поле, и ветер дует издалека.\n"
            "Один на Ниве в открытом поле, и ветер дует издалека.\n"
            "pub fn ok() {\n"
            "}\n"
            "}\n"
        )
        cleaned = dedup_repeated_lines(song, max_line_repeats=1)
        self.assertEqual(cleaned.count("Один на Ниве в открытом поле"), 1)
        self.assertEqual(cleaned.count("}"), 2)

        def _fake_load_dataset(repo_id, cfg_name=None, split="train", streaming=True):
            if repo_id == "fake/ru":
                return [
                    {
                        "text": (
                            "Подробный чистый русский текст о науке, истории и проектировании программных систем. "
                            "Регулярное тестирование и аккуратная работа с памятью гарантируют надёжность ядра. "
                        ) * 2
                    }
                ]
            if repo_id == "fake/chat":
                return [
                    {
                        "messages": [
                            {"role": "user", "content": "Привет! Объясни, как устроен кэш процессора?"},
                            {"role": "assistant", "content": "Привет! Кэш процессора хранит часто используемые данные рядом с ядром для быстрого доступа."},
                        ]
                    },
                    {
                        "instruction": "Зачем нужен Borrow Checker в Rust?",
                        "input": "",
                        "output": "Он проверяет права владения и ссылки на этапе компиляции без сборщика мусора.",
                    },
                ]
            return [
                {"content": "pub fn add_pair(a: u64, b: u64) -> u64 {\n    a.saturating_add(b)\n}\n"}
            ]

        fake_mod = types.ModuleType("datasets")
        fake_mod.load_dataset = _fake_load_dataset
        old_mod = sys.modules.get("datasets")
        sys.modules["datasets"] = fake_mod
        try:
            ru_c = fetch_hf_corpus("fake/ru:main", kind="ru", target_chunks=5)
            ch_c = fetch_hf_corpus("fake/chat", kind="chat", target_chunks=5)
            rs_c = fetch_hf_corpus("fake/rust", kind="rust", target_chunks=5)
            self.assertEqual(len(ru_c), 1)
            self.assertEqual(len(ch_c), 2)
            self.assertTrue(all("<user>" in c.text and "<assistant>" in c.text for c in ch_c))
            self.assertEqual(len(rs_c), 1)

            with tempfile.TemporaryDirectory() as tmp:
                ds_p = Path(tmp) / "hf_ds.jsonl"
                st = build_balanced_dataset(
                    ds_p,
                    with_builtin=True,
                    hf_ru_repo="fake/ru",
                    hf_ru_count=2,
                    hf_chat_repo="fake/chat",
                    hf_chat_count=2,
                    hf_rust_repo="fake/rust",
                    hf_rust_count=2,
                    max_total_chunks=200,
                )
                self.assertGreater(st["total_chunks"], 10)
                txt_all = ds_p.read_text(encoding="utf-8")
                self.assertIn("Borrow Checker", txt_all)
        finally:
            if old_mod is None:
                sys.modules.pop("datasets", None)
            else:
                sys.modules["datasets"] = old_mod


    def test_chunked_loss_and_moe_bias_update_equivalence(self):
        """
        Locks the Colab/T4 training levers:
          1. chunked 32K-vocab loss == reference cross entropy on the same hidden states
             (and never materializes [B*T, vocab] logits during training);
          2. the router bias moves exactly one `bias_lr` step per optimizer step, after
             backward, for any micro-batch/grad-accum layout (that mutation used to happen
             inside forward, which silently broke accumulation equivalence);
          3. micro-batching keeps losses and gradients sane.
        """
        import copy
        import torch.nn.functional as F
        from hues_v2 import HuesV2Config, HuesV2Model

        torch.manual_seed(0)
        cfg = HuesV2Config.tiny_debug()
        model = HuesV2Model(cfg)
        model.eval()
        x = torch.randint(3, cfg.vocab_size, (3, 16))
        targets = torch.randint(3, cfg.vocab_size, (3, 16))
        targets[:, -3:] = 0  # exercise <pad> ignoring

        with torch.no_grad():
            out = model(x)  # real stack -> reference hidden states
            hidden = out["hidden"]
            reference = F.cross_entropy(
                model.cortex.project_logits_chunked(
                    hidden, model.embed.weight, chunk_tokens=0
                ).float().reshape(-1, cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=0,
            )
            for chunk in (1, 5, 512, 4096):
                got = model.cortex.chunked_ce_loss(
                    hidden, targets, model.embed.weight, pad_id=0, chunk_tokens=chunk
                )
                self.assertAlmostEqual(float(got), float(reference), places=4)
                # MTP heads shift targets by k
                for k in (1, 2):
                    ref_k = F.cross_entropy(
                        model.cortex.project_logits_chunked(
                            hidden[:, :-k], model.embed.weight, chunk_tokens=0
                        ).float().reshape(-1, cfg.vocab_size),
                        targets[:, k:].reshape(-1),
                        ignore_index=0,
                    )
                    got_k = model.cortex.chunked_ce_loss(
                        hidden,
                        targets,
                        model.embed.weight,
                        pad_id=0,
                        chunk_tokens=chunk,
                        ignore_prefix=k,
                    )
                    self.assertAlmostEqual(float(got_k), float(ref_k), places=4)

        # Training must not build the full [B*T, vocab] tensor.
        train_base = HuesV2Model(cfg)
        train_base.train()
        model_t = copy.deepcopy(train_base)
        model_t.cfg.loss_chunk_tokens = 8
        out = model_t(x, targets=targets, pad_id=0, compute_mtp=True)
        self.assertIsNone(out["logits"])
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()

        # Router bias: unchanged during forward, one bias_lr step per optimizer step.
        for micro in (0, 2):
            model = copy.deepcopy(train_base)
            model.train()
            model.cortex.begin_bias_window()
            before = model.cortex.layers[0].moe.expert_bias.clone()
            step = micro or x.shape[0]
            n_slices = 0
            for i in range(0, x.shape[0], step):
                xs = x[i : i + step]
                model(xs, targets=targets[: xs.shape[0]], pad_id=0, compute_mtp=False)
                n_slices += 1
                self.assertTrue(
                    torch.equal(before, model.cortex.layers[0].moe.expert_bias),
                    "forward must not mutate expert_bias",
                )
            model.apply_pending_bias_update()
            moved = (model.cortex.layers[0].moe.expert_bias - before).abs().max().item()
            bias_lr = model.cortex.layers[0].moe.bias_lr
            # one bias_lr step + up to one more for the mean-centering renormalization,
            # independent of how many micro-batches the step was split into
            self.assertLessEqual(moved, bias_lr * 2.5)
            self.assertGreater(moved, 0.0)


    def test_v21_topk_path_is_bit_identical_to_archive(self):
        """HuesV2.1 must not disturb HuesV2.0: same weights -> same output, bit for bit."""
        from hues_v2.archive.moe_topk import DeepSeekMoELayer as Archived
        from hues_v2.moe import DeepSeekMoELayer as Current

        torch.manual_seed(0)
        common = dict(
            d_model=48, shared_d_ff=64, n_experts=6, expert_d_ff=32, num_tags=16, top_k=2
        )
        old, new = Archived(**common), Current(**common)
        new.load_state_dict(old.state_dict(), strict=False)
        x = torch.randn(2, 7, 48)
        tags = torch.rand(2, 7, 16)
        torch.manual_seed(1)
        o_old, c_old, e_old = old(x, tag_prior=tags)
        torch.manual_seed(1)
        o_new, c_new, e_new = new(x, tag_prior=tags)
        self.assertTrue(torch.equal(o_old, o_new))
        self.assertTrue(torch.equal(c_old, c_new))
        self.assertEqual(float(e_old), float(e_new))

    def test_v21_sigmoid_empty_admission_keeps_backward_finite(self):
        """Tokens rejected by every expert must not create NaNs through masked softmax."""
        from hues_v2.moe import DeepSeekMoELayer, ROUTING_THRESHOLD

        moe = DeepSeekMoELayer(
            d_model=8,
            shared_d_ff=12,
            n_experts=3,
            expert_d_ff=8,
            routing=ROUTING_THRESHOLD,
            target_experts_per_token=1.0,
            gate_k_max=3,
        )
        # Row 0 is admitted by two experts; row 1 is deliberately rejected by all three.
        # The latter must use the shared expert only, without poisoning row 0's router grads.
        z = torch.tensor([[2.0, 1.0, -2.0], [-2.0, -2.0, -2.0]], requires_grad=True)
        admitted = moe._admit(z.detach(), torch.zeros(3))
        probs = moe._masked_softmax(z, admitted)
        self.assertTrue(bool(torch.isfinite(probs).all()))
        self.assertAlmostEqual(float(probs[0].sum().detach()), 1.0, places=6)
        self.assertEqual(float(probs[1].sum().detach()), 0.0)

        counts, tok_idx, exp_idx, weights = moe._route_threshold(z, torch.zeros(3))
        self.assertEqual(int(counts.sum()), 2)
        self.assertEqual(tok_idx.tolist(), [0, 0])
        self.assertEqual(exp_idx.tolist(), [0, 1])
        self.assertTrue(bool(torch.isfinite(weights).all()))

        weights.square().sum().backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(bool(torch.isfinite(z.grad).all()), z.grad)

    def test_v21_threshold_routing_semantics(self):
        """Variable expert count, per-token decision, and calibration to the requested rate."""
        from hues_v2.moe import DeepSeekMoELayer, ROUTING_THRESHOLD

        for target in (1.2, 1.5):
            torch.manual_seed(0)
            moe = DeepSeekMoELayer(
                d_model=48,
                shared_d_ff=64,
                n_experts=6,
                expert_d_ff=32,
                num_tags=16,
                routing=ROUTING_THRESHOLD,
                target_experts_per_token=target,
                gate_k_max=4,
                gate_bias_lr=0.3,
            )
            x = torch.randn(4, 16, 48)
            tags = torch.rand(4, 16, 16)
            out, counts, _ = moe(x, tag_prior=tags)
            self.assertEqual(tuple(out.shape), (4, 16, 48))
            # Calibrated on the first batch: within 15% of the requested average.
            ept = float(moe.last_experts_per_token)
            self.assertLess(abs(ept - target), 0.15 * target, f"{ept} vs {target}")
            self.assertLessEqual(ept, float(moe.gate_k_max))
            self.assertLessEqual(float(moe.last_token_coverage), 1.0)

            # The verdict is per token: the same rows routed alone must give the same output,
            # otherwise prefill and single-token decode would disagree.
            rows = torch.cat(
                [moe(x[i : i + 1], tag_prior=tags[i : i + 1])[0] for i in range(4)], dim=0
            )
            self.assertTrue(torch.allclose(out, rows, atol=1e-6))

            # Gradients must reach the router, the tag projection and the experts.
            out.sum().backward()
            self.assertGreater(float(moe.router.weight.grad.abs().sum()), 0.0)
            self.assertGreater(float(moe.tag_prior_proj.weight.grad.abs().sum()), 0.0)
            self.assertGreater(
                sum(
                    float(p.grad.abs().sum())
                    for p in moe.experts.parameters()
                    if p.grad is not None
                ),
                0.0,
            )

    def test_v21_straight_through_weights_keep_router_gradient(self):
        """Forward-identical weighting, but a single-admitted-expert token must teach the router.

        Plain masked softmax yields `w == 1` for such a token, so `dL/dz == 0` and the router
        learns nothing from it. Measured on the 2.1 router at target 1.5, 39% of tokens had
        exactly one expert and 28% had none, so two thirds of the data carried no router signal
        (total |grad| 0.076 vs 0.129 for top-2). The straight-through form keeps the exact same
        forward value and restores the gradient.
        """
        import copy

        import torch

        from hues_v2.moe import DeepSeekMoELayer, ROUTING_THRESHOLD

        kwargs = dict(
            d_model=16,
            shared_d_ff=8,
            n_experts=6,
            expert_d_ff=8,
            num_tags=8,
            routing=ROUTING_THRESHOLD,
            target_experts_per_token=1.5,
            gate_k_max=4,
        )
        legacy = DeepSeekMoELayer(straight_through_weights=False, **kwargs)
        modern = DeepSeekMoELayer(straight_through_weights=True, **kwargs)
        modern.load_state_dict(copy.deepcopy(legacy.state_dict()))
        for layer in (legacy, modern):
            layer._needs_calibration = False

        def single_expert_grad(layer):
            z = torch.tensor([[3.0, -3.0, -3.0, -3.0, -3.0, -3.0]], requires_grad=True)
            admitted = layer._admit(z.detach(), layer.expert_gate_b.unsqueeze(0))
            self.assertEqual(int(admitted.sum()), 1)
            weights = layer._masked_softmax(z, admitted)
            self.assertAlmostEqual(float(weights.sum().detach()), 1.0, places=6)
            weights.sum().backward()
            return float(z.grad.abs().sum().detach())

        self.assertEqual(single_expert_grad(legacy), 0.0)
        self.assertGreater(single_expert_grad(modern), 0.0)

        # Same weights, same routing: the forward pass must not change by even one ulp.
        x = torch.randn(3, 20, 16)
        tags = torch.rand(3, 20, 8)
        out_l, counts_l, _ = legacy(x, tag_prior=tags)
        out_m, counts_m, _ = modern(x, tag_prior=tags)
        self.assertTrue(torch.equal(out_l, out_m))
        self.assertTrue(torch.equal(counts_l, counts_m))

    def test_v21_cover_floor_admits_one_expert_for_uncovered_tokens(self):
        """The optional floor removes the zero-expert hole without touching covered tokens."""
        import torch

        from hues_v2.moe import DeepSeekMoELayer, ROUTING_THRESHOLD

        kwargs = dict(
            d_model=8,
            shared_d_ff=8,
            n_experts=4,
            expert_d_ff=8,
            num_tags=4,
            routing=ROUTING_THRESHOLD,
            target_experts_per_token=1.0,
            gate_k_max=4,
        )
        strict = DeepSeekMoELayer(cover_floor=False, **kwargs)
        floored = DeepSeekMoELayer(cover_floor=True, **kwargs)
        floored.load_state_dict(strict.state_dict())
        z = torch.tensor([[3.0, -3.0, -3.0, -3.0], [-3.0, -3.0, -3.0, -3.0]])
        b = torch.full((4,), 0.5)
        strict_mask = strict._admit(z, b)
        floor_mask = floored._admit(z, b)
        self.assertEqual(int(strict_mask.sum()), 1)
        # Same admitted expert for the covered row, plus the best one for the uncovered row.
        self.assertTrue(torch.equal(strict_mask[0], floor_mask[0]))
        self.assertEqual(int(floor_mask[1].sum()), 1)
        self.assertEqual(int(floor_mask[1].nonzero()[0]), 0)

    def test_v21_controller_rebalances_starved_experts(self):
        """A deliberately lopsided router must be pulled back by `b_e` alone."""
        from hues_v2.moe import DeepSeekMoELayer, ROUTING_THRESHOLD, sigmoid_b_for_rate

        torch.manual_seed(0)
        moe = DeepSeekMoELayer(
            d_model=48,
            shared_d_ff=64,
            n_experts=6,
            expert_d_ff=32,
            num_tags=16,
            routing=ROUTING_THRESHOLD,
            target_experts_per_token=1.5,
            gate_k_max=4,
            gate_bias_lr=0.3,
        )
        x = torch.randn(2, 24, 48)
        tags = torch.rand(2, 24, 16)
        with torch.no_grad():
            moe.router.weight[0] *= 6.0  # expert 0 dominates
            moe.router.weight[4] *= 0.0  # experts 4 and 5 starve
            moe.router.weight[5] *= 0.0
            before = moe.expert_gate_b.clone()
            for _ in range(120):
                _, counts, _ = moe(x, tag_prior=tags)
                moe.update_load_balance_bias(counts, tokens=x.shape[0] * x.shape[1])
        rates = moe.expert_admit_rate_ema
        cv = float(rates.std() / rates.mean())
        self.assertLess(cv, 0.25, f"controller failed to rebalance: {rates.tolist()}")
        self.assertFalse(torch.equal(before, moe.expert_gate_b))
        # The starvation must push those thresholds DOWN (easier admission), never up.
        self.assertLess(float(moe.expert_gate_b[4]), float(before[4]))
        # Clamp guards: never outside the admissible band.
        lo, hi = sigmoid_b_for_rate(1.0 - 1e-3), sigmoid_b_for_rate(1e-3)
        self.assertTrue(bool((moe.expert_gate_b <= hi + 1e-6).all()))
        self.assertTrue(bool((moe.expert_gate_b >= lo - 1e-6).all()))

    def test_v21_training_config_roundtrip_and_old_checkpoint_load(self):
        """An HuesV2.0 checkpoint must load into HuesV2.1 code, routed as top-k."""
        import tempfile

        from hues_v2 import HuesV2Config, HuesV2Model

        cfg = HuesV2Config.tiny_debug()
        torch.manual_seed(0)
        model = HuesV2Model(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "old.pt")
            model.save_checkpoint(path, extra_meta={"train_step": 7})
            # Simulate a pre-2.1 checkpoint: it cannot contain the new router buffers.
            from hues_v2.moe import NEW_ROUTER_BUFFERS

            payload = torch.load(path, map_location="cpu", weights_only=True)
            for key in list(payload["model_state"]):
                if key.endswith(NEW_ROUTER_BUFFERS):
                    del payload["model_state"][key]
            payload["config"].pop("moe_routing", None)
            torch.save(payload, path)

            loaded, meta = HuesV2Model.load_checkpoint(path)
            self.assertEqual(meta["train_step"], 7)
            self.assertEqual(loaded.cfg.moe_routing, "topk_softmax")
            self.assertEqual(len(loaded.cortex.layers[0].moe.expert_gate_b), cfg.cortex_n_experts)

            # ... but a genuinely corrupt checkpoint must still be rejected.
            payload = torch.load(path, map_location="cpu", weights_only=True)
            victim = next(
                k for k in payload["model_state"] if not k.endswith(NEW_ROUTER_BUFFERS)
            )
            payload["model_state"].pop(victim)
            torch.save(payload, path)
            with self.assertRaises(RuntimeError):
                HuesV2Model.load_checkpoint(path)

    def test_v21_end_to_end_training_smoke(self):
        """Threshold routing must train through the real CLI and report router health."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("fn main() { let x = 1; }\n#rust borrow checker\n" * 80)
            out = Path(tmp) / "m.pt"
            from hues_v2.cli import main as cli_main

            cli_main(
                [
                    "train",
                    str(corpus),
                    "--preset",
                    "tiny",
                    "--out",
                    str(out),
                    "--seq-len",
                    "48",
                    "--steps",
                    "4",
                    "--device",
                    "cpu",
                    "--amp",
                    "none",
                    "--threads",
                    "2",
                    "--val-fraction",
                    "0",
                    "--eval-interval",
                    "0",
                    "--save-interval",
                    "99",
                    "--routing",
                    "sigmoid_threshold",
                    "--experts-per-token",
                    "1.5",
                    "--gate-warmup-steps",
                    "2",
                ]
            )
            self.assertTrue(out.exists())
            # The checkpoint keeps the routing mode, so chat/bench reload the same router.
            from hues_v2 import HuesV2Model

            reloaded, _ = HuesV2Model.load_checkpoint(str(out))
            self.assertEqual(reloaded.cfg.moe_routing, "sigmoid_threshold")
            self.assertAlmostEqual(reloaded.cfg.moe_target_experts, 1.5)

    def test_trainer_bias_window_reaches_the_router(self):
        """Regression: the trainer's deferred-update window must survive the forward.

        `HuesV2Trainer._forward_step` used to pass `update_moe_bias and not _defer_moe_bias`
        (always False) into `HuesV2Cortex.forward`, which *cleared* the accumulator that
        `begin_bias_window()` had just opened. Every post-step `apply_pending_bias_update()`
        was therefore a silent no-op in real training: neither the 2.0 `expert_bias` nor the
        2.1 `expert_gate_b` controller ever moved, while `bench_routing.py` (which calls the
        model directly) measured a working controller. For 2.1 that meant the admission
        thresholds froze after warm-up and the expert count drifted to 2x the target.
        """
        import torch

        from hues_v2 import HuesV2Config, HuesV2Model
        from hues_v2.trainer import HuesV2Trainer, TrainConfig

        for routing, buffer_name in (
            ("topk_softmax", "expert_bias"),
            ("sigmoid_threshold", "expert_gate_b"),
        ):
            cfg = HuesV2Config.tiny_debug()
            cfg.moe_routing = routing
            torch.manual_seed(0)
            model = HuesV2Model(cfg)
            train_cfg = TrainConfig(
                max_steps=1,
                batch_size=2,
                seq_len=16,
                lr=1e-3,
                warmup_steps=1,
                device="cpu",
                val_fraction=0,
                eval_interval=10**9,
                save_interval=10**9,
                log_interval=10**9,
                gate_warmup_steps=0,
                pack_sequences=False,
            )
            trainer = HuesV2Trainer(model, train_cfg, pad_id=0)
            moe = model.cortex.layers[0].moe
            moe._needs_calibration = False  # isolate the controller from calibration
            with torch.no_grad():
                moe.router.weight[0] *= 8.0  # a lopsided router must force a correction
            buffer = getattr(moe, buffer_name)
            before = buffer.clone()

            x = torch.randint(3, cfg.vocab_size, (2, 16))
            y = torch.randint(3, cfg.vocab_size, (2, 16))
            tags = torch.rand(2, 16, cfg.num_tags)

            model.cortex.begin_bias_window(calibrate=False)
            out = trainer._forward_step(
                x, y, tags, compute_mtp=False, update_moe_bias=True
            )
            self.assertIsNotNone(
                model.cortex._pending_counts,
                f"{routing}: the trainer's forward erased the deferred-bias window",
            )
            # An eval pass in the middle of the step must neither wipe the window nor add
            # tokens to the controller's denominator.
            model.eval()
            tokens_before = model.cortex._pending_tokens
            trainer._forward_step(x, y, tags, compute_mtp=False, update_moe_bias=False)
            self.assertIsNotNone(model.cortex._pending_counts)
            self.assertEqual(model.cortex._pending_tokens, tokens_before)
            model.train()

            out["loss"].backward()
            trainer.optimizer.step()
            model.apply_pending_bias_update()

            moved = float((buffer - before).abs().max())
            self.assertGreater(
                moved, 0.0, f"{routing}: the load-balancing controller never moved {buffer_name}"
            )
            self.assertIsNone(model.cortex._pending_counts)
            self.assertEqual(int(model.cortex._pending_tokens), 0)

    def test_v21_difficulty_head_is_neutral_at_init_and_learns_router_entropy(self):
        """The per-token difficulty head starts neutral and is trained on router entropy.

        The straight-through-through-the-mask variant was measured to cost ~27 val_ppl and did
        not make the expert count difficulty-correlated, so the head is instead regressed onto
        the router's normalised entropy (the auxiliary difficulty loss of MoxE, arXiv 2505.01459):
        `L_d = MSE(sigmoid(head(x)), H_norm(softmax(z)))`. The mask never carries its gradient.
        """
        import copy

        import torch

        from hues_v2.config import HuesV2Config
        from hues_v2.moe import DeepSeekMoELayer, ROUTING_THRESHOLD

        kwargs = dict(
            d_model=32,
            shared_d_ff=16,
            n_experts=6,
            expert_d_ff=16,
            num_tags=8,
            routing=ROUTING_THRESHOLD,
            target_experts_per_token=1.5,
            gate_k_max=4,
        )
        torch.manual_seed(0)
        plain = DeepSeekMoELayer(difficulty_gate=False, **kwargs)
        gated = DeepSeekMoELayer(difficulty_gate=True, difficulty_scale=2.0, **kwargs)
        gated.load_state_dict(copy.deepcopy(plain.state_dict()), strict=False)
        for layer in (plain, gated):
            layer._needs_calibration = False

        x = torch.randn(3, 20, 32)
        tags = torch.rand(3, 20, 8)
        out_p, counts_p, _ = plain(x, tag_prior=tags)
        out_g, counts_g, _ = gated(x, tag_prior=tags)
        # sigmoid(0) == 0.5 => zero shift => identical routing.
        self.assertTrue(torch.allclose(out_p, out_g, atol=1e-6))
        self.assertTrue(torch.equal(counts_p, counts_g))

        # Training the head: the auxiliary loss must exist and must produce gradient.
        gated.train()
        out, _, _ = gated(x, tag_prior=tags)
        self.assertIsNotNone(gated.aux_difficulty_loss)
        out.square().mean().add(gated.aux_difficulty_loss).backward()
        grad = gated.difficulty_proj.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

        # A saturated head must actually change how many experts run for a token.
        with torch.no_grad():
            gated.difficulty_proj.bias.fill_(3.0)
            gated(x, tag_prior=tags)
            ept_more = float(gated.last_experts_per_token)
            gated.difficulty_proj.bias.fill_(-3.0)
            gated(x, tag_prior=tags)
            ept_fewer = float(gated.last_experts_per_token)
        self.assertGreater(ept_more, ept_fewer + 0.5)

        # A checkpoint that predates the head must still load with the gate enabled.
        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = "sigmoid_threshold"
        cfg.moe_gate_difficulty = True
        import tempfile
        from pathlib import Path

        from hues_v2 import HuesV2Model

        torch.manual_seed(0)
        model = HuesV2Model(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "diff.pt")
            model.save_checkpoint(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            for key in list(payload["model_state"]):
                if ".difficulty_proj." in key:
                    payload["model_state"].pop(key)
            torch.save(payload, path)
            loaded, _ = HuesV2Model.load_checkpoint(path)
        self.assertIsNotNone(loaded.cortex.layers[0].moe.difficulty_proj)

    def test_v22_top_p_routing_semantics(self):
        """Nucleus routing: per-token expert count follows the router's own cumulative mass."""
        import torch

        from hues_v2.moe import DeepSeekMoELayer, ROUTING_TOPP

        torch.manual_seed(0)
        layer = DeepSeekMoELayer(
            d_model=16,
            shared_d_ff=8,
            n_experts=8,
            expert_d_ff=8,
            num_tags=4,
            routing=ROUTING_TOPP,
            gate_k_max=4,
            top_p=0.7,
        )
        # A peaked row needs one expert, a flat row needs several (capped by gate_k_max).
        z = torch.tensor([[6.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
                          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        probs = torch.softmax(z, dim=-1)
        counts, tok, exp, weights = layer._route_topp(probs)
        per_row = torch.bincount(tok, minlength=2)
        self.assertEqual(int(per_row[0]), 1)          # confident token
        self.assertEqual(int(per_row[1]), 4)          # ambiguous token, bounded by gate_k_max
        self.assertEqual(int(counts.sum()), 5)
        # Weights are renormalised over the admitted set: a lone expert gets all the mass.
        self.assertAlmostEqual(float(weights[0]), 1.0, places=6)
        self.assertAlmostEqual(float(weights[1:].sum()), 1.0, places=6)
        # ... and the flat row's mass is spread evenly over its four experts.
        self.assertTrue(torch.allclose(weights[1:], torch.full((4,), 0.25), atol=1e-6))

        x = torch.randn(2, 12, 16)
        out, counts, _ = layer(x)
        self.assertEqual(tuple(out.shape), (2, 12, 16))
        ept = float(layer.last_experts_per_token)
        self.assertGreaterEqual(ept, 1.0)
        self.assertLessEqual(ept, float(layer.gate_k_max))
        # Sleep observes actual Top-P load; neither routing controller moves.
        load = layer.expert_load_ema.clone()
        bias = layer.expert_bias.clone()
        thresholds = layer.expert_gate_b.clone()
        self.assertIsNone(layer.update_load_balance_bias(counts))
        self.assertTrue(torch.allclose(layer.expert_load_ema, 0.95 * load + 0.05 * counts / counts.sum()))
        self.assertTrue(torch.equal(layer.expert_bias, bias))
        self.assertTrue(torch.equal(layer.expert_gate_b, thresholds))

        # Per-token decision: rows routed alone must match the batch result.
        batch_out, _, _ = layer(x)
        rows = torch.cat([layer(x[i : i + 1])[0] for i in range(2)], dim=0)
        self.assertTrue(torch.allclose(batch_out, rows, atol=1e-6))

    def test_router_lr_scale_moves_router_into_its_own_group(self):
        """The threshold router can be trained slower than the experts, without duplicate params."""
        import torch

        from hues_v2 import HuesV2Config, HuesV2Model
        from hues_v2.trainer import HuesV2Trainer, TrainConfig

        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = "sigmoid_threshold"
        torch.manual_seed(0)
        model = HuesV2Model(cfg)
        train_cfg = TrainConfig(
            max_steps=1, batch_size=1, seq_len=8, lr=1e-3, warmup_steps=0, device="cpu",
            val_fraction=0, eval_interval=10**9, save_interval=10**9, log_interval=10**9,
            router_lr_scale=0.25,
        )
        trainer = HuesV2Trainer(model, train_cfg, pad_id=0)
        groups = trainer.optimizer.param_groups
        router_ids = {
            id(p)
            for layer in model.cortex.layers
            for p in list(layer.moe.router.parameters())
            + list(layer.moe.tag_prior_proj.parameters())
        }
        seen: list[int] = []
        router_group = None
        for grp in groups:
            ids = [id(p) for p in grp["params"]]
            seen.extend(ids)
            if router_ids & set(ids):
                self.assertEqual(set(ids), router_ids, "router group must hold exactly the gates")
                router_group = grp
        self.assertIsNotNone(router_group)
        self.assertAlmostEqual(float(router_group["lr"]), 1e-3 * 0.25, places=9)
        self.assertEqual(len(seen), len(set(seen)), "a parameter landed in two groups")
        self.assertEqual(set(seen), {id(p) for p in model.parameters() if p.requires_grad})

    def test_v21_loaded_checkpoint_keeps_its_fitted_thresholds(self):
        """Regression: reloading or evaluating must not re-fit `b_e` on the incoming batch.

        `_needs_calibration` is armed by the constructor and is not part of the state dict, so
        a freshly loaded 2.1 checkpoint used to calibrate itself on the first chat/eval batch,
        overwriting the thresholds the training run had fitted (measured: |db| up to ~1.0 logit
        and 0.88 -> 1.15 experts/token) and making identical prompts route differently after
        every reload.
        """
        import tempfile

        import torch

        from hues_v2 import HuesV2Config, HuesV2Model
        from hues_v2.moe import ROUTING_THRESHOLD

        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = ROUTING_THRESHOLD
        torch.manual_seed(0)
        model = HuesV2Model(cfg)
        # Pretend the training run fitted these thresholds.
        fitted = torch.linspace(-1.5, 1.5, cfg.cortex_n_experts)
        for layer in model.cortex.layers:
            layer.moe.expert_gate_b.copy_(fitted)
            layer.moe._needs_calibration = False

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "thr.pt")
            model.save_checkpoint(path, extra_meta={"train_step": 3})
            loaded, _ = HuesV2Model.load_checkpoint(path)

        for layer in loaded.cortex.layers:
            self.assertFalse(layer.moe._needs_calibration)
            self.assertTrue(torch.allclose(layer.moe.expert_gate_b, fitted))

        x = torch.randint(3, cfg.vocab_size, (2, 40))
        loaded.train()  # the default mode right after construction/loading
        loaded(x, compute_mtp=False)
        for layer in loaded.cortex.layers:
            self.assertTrue(
                torch.allclose(layer.moe.expert_gate_b, fitted),
                "a loaded checkpoint re-calibrated its thresholds on the first batch",
            )

        # A fresh (untrained) model must also stay put in eval mode: calibration is a
        # training-time initialisation, not something a chat/bench pass triggers.
        fresh_cfg = HuesV2Config.from_dict(cfg.to_dict())
        torch.manual_seed(1)
        fresh = HuesV2Model(fresh_cfg)
        self.assertTrue(fresh.cortex.layers[0].moe._needs_calibration)
        before = fresh.cortex.layers[0].moe.expert_gate_b.clone()
        fresh.eval()
        fresh(x, compute_mtp=False)
        self.assertTrue(torch.allclose(fresh.cortex.layers[0].moe.expert_gate_b, before))
        self.assertTrue(fresh.cortex.layers[0].moe._needs_calibration)


if __name__ == "__main__":
    unittest.main()
