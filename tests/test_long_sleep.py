"""Offline checks for the matched ordinary-step and 50-sleep benchmark."""

import random
import unittest
from collections import Counter
from contextlib import closing
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


def _course():
    from hues_v2.sleep_curriculum import Card, Course

    def rows(k, n):
        return [Card(str(i), k, f"{k} {i}?", "A.") for i in range(n)]

    return Course(
        facts=rows("facts", 1152),
        reading=rows("weather", 320),
        nights=[],
        night_dev=[],
        dev={"old": rows("dev", 1)},
        test={k: rows(k, 4) for k in ("old", "old_zone", "reading", "reading_first")},
        prose={"train": ["x" * 1024]},
    )


class SyllabusTests(unittest.TestCase):
    def test_spacing_exposure_and_no_future_or_test_rows(self):
        from hues_v2.long_curriculum import LAGS, make_syllabus

        course = _course()
        plan = make_syllabus(course)
        self.assertEqual(plan, make_syllabus(course))
        self.assertEqual(len(plan.blocks), 50)
        archive = set(plan.prime)
        self.assertEqual(len(archive), 640)
        self.assertLessEqual(archive, set(course.facts + course.reading))
        exposures = Counter()
        for i, b in enumerate(plan.blocks):
            self.assertEqual((len(b.lesson), len(b.replay)), (32, 32))
            self.assertEqual(len(set(b.lesson + b.replay)), 64)
            self.assertLessEqual(set(b.replay), archive)
            if i < 40:
                self.assertTrue(archive.isdisjoint(b.lesson))
                for lag in LAGS:
                    self.assertEqual(len(set(plan.blocks[i + lag].replay) & set(b.lesson)), 8)
            else:
                self.assertLessEqual(set(b.lesson), archive)
            archive.update(b.lesson)
            exposures.update(b.lesson + b.replay)
        self.assertEqual(len(archive), 1920)
        self.assertEqual(exposures, Counter({c: 1 if c in plan.prime else 2 for c in archive}))
        self.assertEqual(len(plan.rehearsed), 240)
        self.assertLessEqual(set(plan.rehearsed), archive - set(plan.prime))
        questions = {c.prompt for c in archive}
        for group in (plan.fact_dev, *plan.skills_dev.values(), *plan.test.values()):
            self.assertTrue(questions.isdisjoint(c.prompt for c in group))
            questions.update(c.prompt for c in group)

    def test_probe_labels_syntax_and_unordered_pairs(self):
        from hues_v2.long_curriculum import FORMS, MATCHED, make_syllabus

        plan = make_syllabus(_course())
        train = [c for b in plan.blocks[:40] for c in b.lesson]
        self.assertEqual(len(plan.test["facts"]), 160)
        self.assertEqual(len(plan.test["control"]), 80)
        seen = {(c.kind, c.city) for c in train}
        for c in plan.test["facts"]:
            self.assertIn((c.kind, c.city), seen)
        for c in plan.test["control"]:
            self.assertNotIn((c.kind, c.city), seen)

        def form(c):
            return next(i for i, f in enumerate(FORMS[c.kind]) if f.format(c.city) == c.question)

        def counts(group):
            return Counter((c.kind, c.answer, form(c)) for c in group if c.kind in MATCHED)

        self.assertEqual(counts(plan.test["facts"]), counts(plan.test["control"]))
        self.assertEqual(counts(plan.test["facts_far"]), counts(plan.test["control_far"]))
        for k in FORMS:
            self.assertEqual({form(c) for c in train if c.kind == k}, set(range(6)))
            self.assertEqual({form(c) for c in plan.test["facts_far"] if c.kind == k}, {6})
        for key in ("orders", "compare"):
            used = set()
            for group, size in ((train, 40), (plan.skills_dev[key], 6), (plan.test[key], 20)):
                pairs = Counter(frozenset(c.city.split("/")) for c in group if c.kind == key)
                self.assertEqual(len(pairs), size)
                self.assertEqual(set(pairs.values()), {4})
                self.assertTrue(used.isdisjoint(pairs))
                used.update(pairs)
            for i in range(0, 80, 4):
                a, b, c, d = plan.test[key][i : i + 4]
                self.assertNotEqual(a.answer, b.answer)
                # Changing the order of the numerals preserves the correct
                # maximum and minimum. Swapping drinks swaps the answers.
                other = (c, d) if key == "compare" else (d, c)
                self.assertEqual((a.answer, b.answer), tuple(x.answer for x in other))


@unittest.skipIf(torch is None, "PyTorch required")
class MatchedTrainingTests(unittest.TestCase):
    def test_dense_warm_loss_and_refinement_stream(self):
        from hues_v2 import BaselineConfig, BaselineGPT, ByteBPETokenizer
        from hues_v2.sleep_curriculum import Card
        from hues_v2.sleep_warmup import (
            card_rows,
            score_cards,
            warm_batches,
            warm_loss,
            warm_lr,
        )

        tok = ByteBPETokenizer()
        course = _course()
        _, start = warm_batches(course, tok, 37, False)
        self.assertTrue(all(next(start)[0] == "prose" for _ in range(256)))
        _, stream = warm_batches(course, tok, 73, True)
        self.assertEqual(next(start)[0], next(stream)[0])
        kind, batch = next(stream)
        self.assertEqual(kind, "reading")
        for rows in batch.split(4):
            texts = [tok.decode(row.tolist(), skip_special=True).strip() for row in rows]
            ids = [int(text.split("?")[0].split()[-1]) for text in texts]
            self.assertEqual(ids, list(range(ids[0], ids[0] + 4)))
            self.assertEqual(ids[0] % 4, 0)
        self.assertAlmostEqual(warm_lr(63, False), 6e-4)
        self.assertAlmostEqual(warm_lr(0, True), 3e-4 / 64)
        model = BaselineGPT(BaselineConfig(tok.vocab_size, 32, 3, 4, 2, 64))
        cards = [Card("X", "fact", "X?", "Here.")]
        rows = card_rows(cards, tok)
        warm_loss(model, rows, tok, "facts", 1, torch.tensor(tok.encode("X"))).backward()
        self.assertGreater(float(model.layers[2].attn.q_proj.weight.grad.norm()), 0)
        self.assertFalse(model.layers[0].attn._forward_pre_hooks)
        scores, _, loads = score_cards(model, tok, cards)
        self.assertEqual((scores["n"], loads), (1, 0))

    def test_one_real_pass_has_identical_data_and_stem_draws_only_sleep_freezes(self):
        from hues_v2 import (
            BaselineConfig,
            BaselineGPT,
            ByteBPETokenizer,
            HuesV2Config,
            HuesV2Model,
        )
        from hues_v2.bench_long import BatchAudit, SpacedArchive, _classic, _sleep
        from hues_v2.sleep import SleepConsolidator
        from hues_v2.sleep_curriculum import Card
        from hues_v2.sleep_warmup import make_adamw

        tok = ByteBPETokenizer()
        sig = tok.signature()
        cfg = HuesV2Config.tiny_debug()
        cfg.vocab_size = tok.vocab_size
        cfg.moe_routing = "top_p"
        cfg.loss_chunk_tokens = 0
        cards = [Card(str(i), "task", f"A{i}?", "B.") for i in range(64)]
        pool = [c.ids(tok) for c in cards]
        events = []
        with closing(SpacedArchive()) as archive, patch("hues_v2.bench_long.PASSES", 1):
            for c in cards[32:]:
                archive.add_or_dedup(c.text, c.ids(tok), torch.ones(2), 1.0, tok_sig=sig)
            archive.due = [c.text for c in cards[32:]]
            with self.assertRaises(ValueError):
                archive.fetch(cards[0].text, sig)
            with self.assertRaises(ValueError):
                archive.sample_replay(32, "wrong", cfg.vocab_size)
            with self.assertRaises(ValueError):
                archive.sample_replay(32, sig, 10)
            for arm in ("sleep", "classic", "dense"):
                torch.manual_seed(9)
                random.seed(7)
                if arm == "dense":
                    model = BaselineGPT(BaselineConfig(tok.vocab_size, 32, 3, 4, 2, 64))
                else:
                    model = HuesV2Model(cfg)
                    stem = next(model.stem.parameters())
                    before = stem.detach().clone()
                if arm == "sleep":
                    sleeper = SleepConsolidator(model, archive, tok_sig=sig, eval_tolerance=2.0)
                    opt = sleeper.optimizer
                else:
                    opt = make_adamw(model)
                audit = BatchAudit(tok, pool, arm == "sleep")
                with (
                    model.register_forward_hook(audit.train_forward, with_kwargs=True),
                    opt.register_step_post_hook(audit.step),
                ):
                    if arm == "sleep":
                        incoming = [(c.text, c.ids(tok)) for c in cards[:32]]
                        report, actual = _sleep(sleeper, incoming, [[1, 10, 15, 2]], 1)
                        self.assertFalse(report["rolled_back"])
                        self.assertEqual(actual, pool)
                    else:
                        _classic(model, opt, audit.batches, 1e-4)
                events.append(audit.summary())
                if arm != "dense":
                    self.assertEqual(torch.equal(before, stem), arm == "sleep")
            self.assertEqual({e["steps"] for e in events}, {8})
            self.assertEqual({e["targets"] for e in events}, {sum(len(x) - 1 for x in pool)})
            self.assertEqual(len({e["stream_sha256"] for e in events}), 1)
            self.assertEqual(events[0]["loops_sha256"], events[1]["loops_sha256"])
            self.assertIsNone(events[2]["loops_sha256"])

    def test_audit_rejects_missing_optimizer_steps_and_reordered_batches(self):
        from hues_v2 import ByteBPETokenizer
        from hues_v2.bench_long import BatchAudit

        audit = BatchAudit(ByteBPETokenizer(), [[1, i + 10, 2] for i in range(64)], False)
        with self.assertRaises(RuntimeError):
            audit.summary()
        rows = audit.batches[1]
        with self.assertRaises(RuntimeError):
            audit.train_forward(torch.nn.Identity(), [rows[:, :-1]], {"targets": rows[:, 1:]}, {})

    def test_row_q8_export_preserves_maps_zero_rows_and_embedded_tokenizer(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from hues_v2 import ByteBPETokenizer, HuesV2Config, HuesV2Model
        from hues_v2.elastic import ExpertMap
        from hues_v2.sleep_curriculum import checkpoint_digest
        from hues_v2.sleep_storage import export_q8, load_q8

        tok = ByteBPETokenizer()
        cfg = HuesV2Config.tiny_debug()
        cfg.vocab_size = tok.vocab_size
        cfg.moe_routing = "top_p"
        model = HuesV2Model(cfg)
        moe = model.cortex.layers[0].moe
        moe.expert_map = ExpertMap(moe.n_experts, cfg.d_cortex, moe.router.weight.device)
        moe.expert_map.normal[0, 1] = 0.125
        with torch.no_grad():
            model.embed.weight[0].zero_()
        with TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "weights.pt", Path(tmp) / "small.pt.gz"
            model.save_checkpoint(src, {"tokenizer": tok.signature()})
            export_q8(src, tok, dst)
            with self.assertRaises(FileExistsError):
                export_q8(src, tok, dst)
            reloaded, meta = load_q8(dst)
            self.assertEqual(meta["source_sha256"], checkpoint_digest(src))
            self.assertEqual(ByteBPETokenizer.from_dict(meta["bpe"]).signature(), tok.signature())
            actual = reloaded.embed.weight
            expected = model.embed.weight
            self.assertTrue((actual[0] == 0).all())
            error = (expected - actual).abs().amax(dim=1)
            self.assertTrue((error <= expected.abs().amax(dim=1) / 254 + 1e-7).all())
            self.assertGreater(float(error.detach().max()), 0)
            self.assertTrue(
                torch.equal(moe.expert_map.normal, reloaded.cortex.layers[0].moe.expert_map.normal)
            )

    def test_recognition_counts_only_complete_continuations_even_with_padding(self):
        from hues_v2 import BaselineConfig, BaselineGPT, ByteBPETokenizer
        from hues_v2.long_choice import answer_costs
        from hues_v2.sleep_curriculum import Card

        tok = ByteBPETokenizer()
        model = BaselineGPT(BaselineConfig(tok.vocab_size, 32, 3, 4, 2, 64))
        cards = [Card("X", "fact", "X?", answer) for answer in ("A.", "Different answer.")]
        scores = answer_costs(model, tok, cards)
        self.assertFalse(scores.requires_grad)
        for cost, c in zip(scores, cards, strict=True):
            prompt = tok.encode(c.prompt, add_bos=True)
            expected = 0.0
            with torch.no_grad():
                for token in tok.encode(" " + c.answer, add_eos=True):
                    logits = model(torch.tensor([prompt]))["logits"][0, -1]
                    expected -= float(logits.log_softmax(-1)[token])
                    prompt.append(token)
            self.assertAlmostEqual(float(cost), expected, delta=2e-5)

    def test_dense_cold_question_no_hues_options_no_answer_tokens(self):
        from hues_v2 import BaselineConfig, BaselineGPT, ByteBPETokenizer
        from hues_v2.sleep_exam import generate

        tok = ByteBPETokenizer()
        model = BaselineGPT(BaselineConfig(tok.vocab_size, 32, 3, 4, 2, 64))
        prompt = "<user> Hello! <assistant>"
        ids = tok.encode(prompt, add_bos=True)
        with patch.object(model, "generate", wraps=model.generate) as decode:
            generate(model, tok, prompt, limit=32)
            self.assertEqual(decode.call_args.args[0].tolist(), [ids])
            self.assertEqual(
                decode.call_args.kwargs,
                {"max_new_tokens": 32, "temperature": 0, "eos_id": tok.eos_id},
            )
        with self.assertRaises(ValueError):
            generate(model, tok, "A" * model.cfg.max_seq_len)


class ResultAuditTests(unittest.TestCase):
    def test_cross_arm_inputs_and_hues_loops_must_match_even_on_last_block(self):
        from hues_v2.long_results import ARMS, verify_pairing

        runs = {}
        for arm in ARMS:
            history = []
            runs[arm] = {
                "arm": arm,
                "warm_sha256": "shared",
                "tokenizer": "test",
                "warm_steps": 3256,
                "params": {"total": 100},
                "history": history,
            }
            for n in range(1, 51):
                row = {
                    "block": n,
                    "steps": 64,
                    "targets": 4000,
                    "padded_targets": 4800,
                    "stream_sha256": str(n),
                    "loops_sha256": None if arm == "dense" else "draws",
                    "lr": 1e-4,
                }
                if arm == "sleep":
                    row["sleep"] = {
                        "sleep_index": n,
                        "steps": 64,
                        "targets": 4000,
                        "total_params_after": 100,
                        "archive_size": 640 + 32 * min(n, 40),
                        "dedup_merged": 32 if n > 40 else 0,
                        "rolled_back": False,
                    }
                    if n % 5 == 0:
                        row["transfer"] = {"accepted": False}
                history.append(row)
        verify_pairing(runs)
        for arm, change in (
            ("dense", {"stream_sha256": "wrong"}),
            ("classic", {"loops_sha256": "different"}),
            ("narrow", {"sleep": {}}),
        ):
            with patch.dict(runs[arm]["history"][-1], change), self.assertRaises(ValueError):
                verify_pairing(runs)
        with (
            patch.dict(runs["sleep"]["history"][-1]["sleep"], {"rolled_back": True}),
            self.assertRaisesRegex(ValueError, "Sleep audit"),
        ):
            verify_pairing(runs)

    def test_exam_rejects_shared_omissions_and_recomputes_quartets_from_flags(self):
        from hues_v2.long_results import _tables

        with self.assertRaisesRegex(ValueError, "--long"):
            _tables({"model": {"answers": {}}})
        exam = {
            "answers": {
                "orders": [
                    {"question": str(i), "expected": "A.", "correct": i < 4} for i in range(8)
                ]
            },
            "scores": {"orders": {"n": 8, "correct": 4, "complete_quartets": 1}},
            "split": "test",
            "general_ru": {
                "heldout": {"ppl": 5.0},
                "minimal_pairs": {"correct": 20},
                "generation": {"keyword_rate": 0.0, "samples": []},
            },
            "prose_nll": 1.0,
            "prose_targets": 16,
            "checkpoint_sha256": "test",
        }
        with patch("hues_v2.long_results.SIZES", {"orders": 8}):
            rows, _ = _tables({"model": exam})
            self.assertEqual(rows[0]["correct_bitmap"], "b11110000")
            exam["scores"]["orders"]["complete_quartets"] = 0
            with self.assertRaisesRegex(ValueError, "quartet"):
                _tables({"model": exam})
