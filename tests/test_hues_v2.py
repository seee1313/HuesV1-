import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


class TokenizerAndDataTests(unittest.TestCase):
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


@unittest.skipIf(torch is None, "PyTorch is required for HuesV2 model tests")
class HuesV2ModelTests(unittest.TestCase):
    def test_500m_parameter_budget_on_meta_device(self):
        from hues_v2 import HuesV2Config, HuesV2Model

        cfg = HuesV2Config.prototype_500m()
        with torch.device("meta"):
            model = HuesV2Model(cfg)
        rep = model.parameter_report()
        self.assertGreater(rep["total"], 495_000_000)
        self.assertLess(rep["total"], 525_000_000)
        self.assertLess(rep["stem"], 32_000_000)
        self.assertGreater(rep["engram"], 95_000_000)
        self.assertLess(rep["active_stem_plus_cortex"], 135_000_000)

    def test_engram_cached_decode_matches_full_sequence(self):
        from hues_v2.engram import EngramMemory

        torch.manual_seed(7)
        engram = EngramMemory(d_model=64, num_slots=256, d_engram=16, conv_kernel=1)
        engram.eval()
        ids = torch.tensor([[12, 44, 79, 103, 18]], dtype=torch.long)
        hidden = torch.randn(1, 5, 64)

        full_out = engram(hidden, ids)
        step_out = engram(hidden[:, 3:4, :], ids[:, 3:4], prev_tokens=ids[:, :3])
        self.assertTrue(torch.allclose(full_out[:, 3:4, :], step_out, atol=1e-6))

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
        x2[:, 6:, :] = torch.randn(1, 4, 48)  # mutate future chunk only

        out1, next_state = ltm(x1, state=state0, update_memory=True)
        out2, _ = ltm(x2, state=state0, update_memory=True)

        # Tokens in chunks < 4..8 must not see future tokens at indices >= 6
        self.assertTrue(torch.allclose(out1[:, :4, :], out2[:, :4, :], atol=1e-6))
        self.assertFalse(torch.allclose(next_state.w1, state0.w1))
        self.assertGreaterEqual(next_state.last_surprise, 0.0)

        # update_memory=False preserves state tensors
        _, frozen_state = ltm(x1, state=state0, update_memory=False)
        self.assertTrue(torch.allclose(frozen_state.w1, state0.w1))

    def test_moe_batched_routing_aux_free_balance_and_svd_mitosis(self):
        from hues_v2.cortex import DeepSeekMoELayer

        torch.manual_seed(3)
        moe = DeepSeekMoELayer(d_model=48, shared_d_ff=64, n_experts=4, expert_d_ff=48, top_k=2)
        x = torch.randn(3, 5, 48)
        out, counts, entropy = moe(x, update_balance_bias=True)
        self.assertEqual(tuple(out.shape), (3, 5, 48))
        self.assertEqual(int(counts.sum().item()), 3 * 5 * 2)
        self.assertGreater(entropy, 0.0)
        self.assertAlmostEqual(float(moe.expert_bias.mean().item()), 0.0, places=5)

        residual = torch.randn(16, 48)
        new_n = moe.grow_expert_from_residual(residual)
        self.assertEqual(new_n, 5)
        self.assertEqual(len(moe.experts), 5)
        self.assertEqual(moe.router.out_features, 5)
        out_after, _, _ = moe(x)
        self.assertEqual(tuple(out_after.shape), (3, 5, 48))

    def test_apollo_optimizer_reduces_loss_and_speculative_matches_greedy(self):
        from hues_v2 import ApolloOptimizer, HuesV2Config, HuesV2Model

        torch.manual_seed(42)
        cfg = HuesV2Config.tiny_debug()
        model = HuesV2Model(cfg)
        opt = ApolloOptimizer(model.parameters(), lr=3e-3, rank=8)

        batch = torch.randint(8, cfg.vocab_size, (2, 16))
        model.train()
        losses = []
        for _ in range(5):
            opt.zero_grad()
            out = model(batch[:, :-1], targets=batch[:, 1:], pad_id=0)
            out["loss"].backward()
            opt.step()
            losses.append(float(out["loss"].item()))
        self.assertLess(losses[-1], losses[0])

        # Exactness check: greedy speculative decoding == greedy standard Cortex decoding
        prompt = torch.randint(8, cfg.vocab_size, (1, 6))
        seq_std, _ = model.generate(
            prompt, max_new_tokens=10, temperature=0.0, speculative=False, eos_id=None
        )
        seq_spec, _ = model.generate(
            prompt, max_new_tokens=10, temperature=0.0, speculative=True, draft_steps=3, eos_id=None
        )
        self.assertEqual(seq_std.tolist(), seq_spec.tolist())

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

            # 1. Forced Eval-Gate rollback when tolerance is negative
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

            # 2. Successful sleep + deduplication + growth + checkpoint roundtrip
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

            # Test checkpoint save & reload after growth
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


if __name__ == "__main__":
    unittest.main()
