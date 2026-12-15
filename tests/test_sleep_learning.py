"""Offline checks for the warm / paired sleep / cold exam boundary."""

import random
import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


class CurriculumTests(unittest.TestCase):
    def test_facts_forecast_pairs_and_questions_are_separated(self):
        from hues_v2.sleep_curriculum import REGIONS, make_course

        fixtures = [
            [
                dict(
                    city=f"C{i}-{j}",
                    region=r,
                    region_type="обл",
                    federal_district=f"D{i // 2}",
                    timezone="T",
                )
                for j in range(8)
            ]
            for i, r in enumerate(REGIONS)
        ]
        with (
            patch("hues_v2.sleep_curriculum._cities", return_value=fixtures),
            patch("hues_v2.sleep_curriculum._prose", return_value={}),
        ):
            course = make_course(Path("."))
        self.assertEqual([len(x) for x in course.nights], [24] * 8)
        self.assertEqual([len(x) for x in course.night_dev], [8] * 8)
        lessons = [c for block in course.nights for c in block]
        self.assertNotIn("zone", {c.kind for c in lessons})
        taught = {c.city for c in lessons}
        self.assertEqual(taught, {c.city for c in course.test["new"]})
        self.assertEqual(len(taught), 32)
        self.assertTrue(taught.isdisjoint(c.city for c in course.facts + course.test["untaught"]))
        self.assertEqual(
            Counter(c.answer for c in course.test["new"]),
            Counter(c.answer for c in course.test["untaught"]),
        )
        seen = set()
        for group in [
            course.facts,
            course.reading,
            lessons,
            *course.dev.values(),
            *course.night_dev,
            *course.test.values(),
        ]:
            prompts = {c.prompt for c in group}
            self.assertEqual(len(prompts), len(group))
            self.assertTrue(seen.isdisjoint(prompts))
            seen.update(prompts)
        pairs = set()
        for cards in (course.reading, course.dev["reading"], course.test["reading"]):
            for i in range(0, len(cards), 4):
                a, b, c, d = cards[i : i + 4]
                pair = frozenset((a.city, b.city))
                self.assertNotIn(pair, pairs)
                pairs.add(pair)
                self.assertEqual((a.city, b.city), (c.city, d.city))
                self.assertNotEqual(a.answer, b.answer)
                self.assertEqual((a.answer, b.answer), (d.answer, c.answer))


@unittest.skipIf(torch is None, "PyTorch is required for training")
class SleepLearningTests(unittest.TestCase):
    def test_answer_mask_scores_first_answer_through_eos_and_gate_requires_both_skills(self):
        from hues_v2.sleep_curriculum import Card
        from hues_v2.sleep_warmup import answer_mask, card_rows, ready
        from hues_v2.tokenizer import ByteBPETokenizer

        tok = ByteBPETokenizer()
        cards = [Card("A", "test", "Where?", "Here."), Card("B", "test", "Где?", "В городе.")]
        rows = card_rows(cards, tok)
        mask = answer_mask(rows, tok)
        for i, c in enumerate(cards):
            self.assertEqual(rows[i, 1:][mask[i]].tolist(), tok.encode(" " + c.answer, add_eos=True))
        with self.assertRaises(ValueError):
            answer_mask(torch.ones((1, 4), dtype=torch.long), tok)
        ok = {"correct": 8, "n": 10}
        passed = {"old": ok, "reading": ok, "load_tv": 0.1}
        self.assertFalse(ready([passed]))
        self.assertFalse(ready([{**passed, "reading": {"correct": 7, "n": 10}}, passed]))
        self.assertFalse(ready([passed, {**passed, "load_tv": 0.11}]))
        self.assertTrue(ready([passed, passed]))

    def test_warmup_attention_uses_only_the_prompt(self):
        from hues_v2.layers import GroupedQueryAttention
        from hues_v2.sleep_warmup import _attention_loss, evidence_positions
        from hues_v2.tokenizer import ByteBPETokenizer

        tok = ByteBPETokenizer()
        # A — X, B — Y, query A/B. The misleading A after the marker is not evidence.
        rows = torch.tensor(
            [
                [31, 21, 41, 22, 32, 21, 42, query, tok.token_to_id["<assistant>"], 31, 2]
                for query in (31, 32)
            ]
        )
        cities = torch.tensor([31, 32])
        early, later = evidence_positions(rows, tok, cities, True)
        self.assertEqual(early[1].tolist(), [[0, 4, 7], [0, 4, 7]])
        self.assertEqual(later[1].tolist(), [[2], [6]])
        attn = GroupedQueryAttention(32, 4, 2, 16)
        x = torch.randn(2, 10, 32, requires_grad=True)
        loss = _attention_loss(attn, x, *early) + _attention_loss(attn, x, *later)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(int(torch.count_nonzero(x.grad[:, 9:])), 0)
        self.assertGreater(float(x.grad[:, :9].norm()), 0)
        with self.assertRaises(ValueError):
            _attention_loss(attn, x, later[1], later[0])

    def test_real_replay_is_paired_and_veto_restores_optimizer(self):
        from hues_v2 import HuesV2Config, HuesV2Model
        from hues_v2.bench_sleep import PairedArchive, _sleep
        from hues_v2.sleep import SleepConsolidator
        from hues_v2.sleep_curriculum import Card

        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = "top_p"
        cfg.max_seq_len = 64
        rows = [[1, 8 + i, 30, 40, 2] for i in range(16)]
        cards = [Card(str(i // 2), "test", str(i), "a") for i in range(4)]
        episodes = [(c.text, rows[i]) for i, c in enumerate(cards)]
        hashes = []
        for seed in (17, 19):
            random.seed(73)
            torch.manual_seed(seed)
            model = HuesV2Model(cfg)
            with closing(PairedArchive()) as archive:
                for i, row in enumerate(rows[4:]):
                    archive.add_or_dedup(str(i), row, torch.ones(16), 1.0, tok_sig="test")
                self.assertEqual(archive.count(), 12)  # same cosine, distinct facts
                sleep = SleepConsolidator(model, archive, tok_sig="test", eval_tolerance=1.0)
                stem = next(model.stem.parameters())
                before = stem.detach().clone()
                result, pool = _sleep(sleep, episodes, [[1, 82, 43, 2]], 2)
                self.assertFalse(result["rolled_back"])
                self.assertEqual(result["steps"], 2)
                self.assertEqual(result["targets"], 64)
                self.assertEqual(pool[:4], rows[:4])
                self.assertTrue(all(row in rows[4:] for row in pool[4:]))
                self.assertTrue(torch.equal(stem, before))
                self.assertEqual([len(b) for b in archive.reviews(cards)], [2, 2])
                hashes.append(result["batch_sha256"])
                param = model.embed.weight
                weight = param.detach().clone()
                moment = sleep.optimizer.state[param]["exp_avg"].clone()
                with patch.object(sleep, "evaluate_validation", side_effect=[0.1, 2.0]):
                    rollback, _ = _sleep(sleep, episodes, [[1, 82, 43, 2]], 1)
                self.assertTrue(rollback["rolled_back"])
                self.assertTrue(torch.equal(weight, param))
                self.assertTrue(torch.equal(moment, sleep.optimizer.state[param]["exp_avg"]))
                self.assertEqual(sleep.optimizer.state[param]["step"], 2)
        self.assertEqual(hashes[0], hashes[1])

    def test_optional_lexical_sleep_updates_only_allowed_rows_in_this_batch(self):
        from hues_v2 import HuesV2Config, HuesV2Model
        from hues_v2.bench_sleep import PairedArchive, _lexical_group, _sleep
        from hues_v2.sleep import SleepConsolidator

        torch.manual_seed(23)
        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = "top_p"
        model = HuesV2Model(cfg)
        weight = model.embed.weight
        before = weight.detach().clone()
        lexical = torch.zeros(cfg.vocab_size, dtype=torch.bool)
        lexical[[8, 9, 99]] = True  # 99 is eligible but absent from both halves.
        with closing(PairedArchive()) as archive:
            for i in range(4):
                archive.add_or_dedup(f"replay {i}", [1, 23 + i, 40, 2], torch.ones(16), 1.0)
            sleep = SleepConsolidator(model, archive, eval_tolerance=1.0)
            _lexical_group(sleep, lr=0.001)
            episodes = [(str(i), [1, 8 + i, 32, 2]) for i in range(4)]
            result, _ = _sleep(sleep, episodes, [[1, 42, 20, 2]], 2, lexical)
            self.assertFalse(result["rolled_back"])
            self.assertEqual(result["lexical_rows"], 3)
            changed = (before != weight).any(1).nonzero().flatten().tolist()
            self.assertEqual(changed, [8, 9])
            self.assertIn("row_sq", sleep.optimizer.state[weight])
            self.assertEqual(
                sum(p is weight for g in sleep.optimizer.param_groups for p in g["params"]), 1
            )
            # The hook must not affect a subsequent ordinary backward pass.
            sleep.optimizer.zero_grad()
            weight.sum().backward()
            self.assertTrue((weight.grad == 1).all())

    def test_input_only_matches_untied_gradient_including_duplicate_words(self):
        from hues_v2.bench_sleep import _lexical_gradients

        table = torch.nn.Embedding(16, 4)
        allowed = torch.zeros(16, dtype=torch.bool)
        allowed[[2, 3, 7]] = True
        ids = torch.tensor([[1, 2, 2], [3, 3, 2]])
        with _lexical_gradients(table, allowed, input_only=True):
            # Simulate the two paths: lookup and vocabulary projection.
            x = table(ids)
            (x.sum() + 5 * table.weight.sum()).backward()
            expected = torch.zeros_like(table.weight)
            expected[2] = 3
            expected[3] = 2
            torch.testing.assert_close(table.weight.grad, expected)
            # A batch with no allowed input must not reuse the last gradient.
            table.zero_grad()
            (table(torch.tensor([[4]])).sum() + table.weight.sum()).backward()
            self.assertEqual(int(torch.count_nonzero(table.weight.grad)), 0)

    def test_export_cold_question_has_its_own_bpe_and_no_context(self):
        from hues_v2 import ByteBPETokenizer, HuesV2Config, HuesV2Model
        from hues_v2.sleep_curriculum import checkpoint_digest
        from hues_v2.sleep_exam import main

        tok = ByteBPETokenizer()
        tok.train([" город город"], vocab_size=300)
        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = "top_p"
        cfg.vocab_size = tok.vocab_size
        model = HuesV2Model(cfg)
        with TemporaryDirectory() as tmp, patch.object(torch, "set_num_threads"):
            src, dst, vocab = [Path(tmp) / name for name in ("in.pt", "out.pt", "bpe.json")]
            tok.save(vocab)
            model.save_checkpoint(src, {"tokenizer": tok.signature()})
            args = ["exam", "--ckpt", str(src), "--tok", str(vocab), "--export-half", str(dst)]
            with patch("sys.argv", args):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            reloaded, meta = HuesV2Model.load_checkpoint(dst)
            self.assertEqual(meta["source_sha256"], checkpoint_digest(src))
            self.assertTrue(torch.equal(model.embed.weight.half().float(), reloaded.embed.weight))
            self.assertEqual(ByteBPETokenizer.from_dict(meta["bpe"]).signature(), tok.signature())
            vocab.unlink()
            args = ["exam", "--ckpt", str(dst), "--ask", "Какой город?"]
            prompt = tok.encode("<user> Какой город? <assistant>", add_bos=True)
            with (
                patch("sys.argv", args),
                patch.object(
                    HuesV2Model, "generate", return_value=(torch.tensor([prompt + [2]]), None)
                ) as decode,
                patch("builtins.print") as display,
            ):
                main()
                display.assert_called_once_with("<eos>")
                self.assertEqual(decode.call_args.args[0].tolist(), [prompt])
                self.assertIsNone(decode.call_args.kwargs["titans_states"])
                self.assertFalse(decode.call_args.kwargs["update_titans"])
                self.assertEqual(decode.call_args.kwargs["temperature"], 0)
