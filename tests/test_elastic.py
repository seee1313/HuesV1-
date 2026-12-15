"""Regression tests for opt-in Top-P expert transfers and the paired protocol."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for the elastic experiment")
class ElasticTests(unittest.TestCase):
    def test_logical_slots_keep_top_p_boundary_and_coalesce_gradients(self):
        from hues_v2.elastic import ExpertMap
        from hues_v2.moe import DeepSeekMoELayer

        moe = DeepSeekMoELayer(8, 12, 4, 12, routing="top_p", top_p=0.4)
        probs = torch.tensor([[0.399, 0.301, 0.290, 0.010]])
        _, tokens, slots, weights = moe._route_topp(probs)
        mapping = ExpertMap(4, 8, probs.device)
        mapping.targets[3] = 2
        x = torch.randn(1, 8)
        _, ids, mass = mapping(x, tokens, slots, weights, 3)
        self.assertEqual(ids.tolist(), [0, 1])
        torch.testing.assert_close(mass, torch.tensor([0.57, 0.43]))
        # Naively deleting the last router row would have evicted expert 1.
        self.assertEqual(moe._route_topp(probs[:, :3] / 0.99)[2].tolist(), [0])

        mapping = ExpertMap(4, 8, probs.device)
        mapping.targets[1:] -= 1
        mapping.validate(3)
        w = weights.clone().requires_grad_()
        _, ids, mass = mapping(x, tokens, slots, w, 3)
        self.assertEqual(ids.tolist(), [0])
        torch.testing.assert_close(mass, torch.ones(1))
        (mass * 3).sum().backward()
        torch.testing.assert_close(w.grad, torch.tensor([3.0, 3.0]))

    @staticmethod
    def _fixture():
        from hues_v2 import ApolloOptimizer, HuesV2Config, HuesV2Model

        torch.manual_seed(31)
        cfg = HuesV2Config.tiny_debug()
        cfg.moe_routing = "top_p"
        # Ensure even a freshly initialized model has enough active slots to fuse.
        cfg.moe_top_p = 1.0
        cfg.moe_gate_k_max = cfg.cortex_n_experts
        model = HuesV2Model(cfg)
        rows = torch.randint(8, cfg.vocab_size, (12, 33))
        opt = ApolloOptimizer(model.parameters(), lr=1e-3)
        model.cortex.begin_bias_window()
        model(rows[:2, :-1], targets=rows[:2, 1:], stem_loops=2)["loss"].backward()
        opt.step()
        model.apply_pending_bias_update()
        opt.zero_grad(set_to_none=True)
        return model, opt, rows[:8], {"old": rows[8:10], "new": rows[10:]}

    def test_transfers_fit_fixed_budget_resume_and_decode(self):
        from hues_v2 import ApolloOptimizer, HuesV2Model
        from hues_v2.sleep import run_elastic_phase

        model, opt, rows, gate = self._fixture()
        total = model.parameter_report()["total"]
        untouched = opt.state[model.embed.weight]["exp_avg"]
        hidden = torch.randn(2, 24, model.cfg.d_cortex)
        with torch.no_grad():
            outputs = [layer.moe(hidden)[0] for layer in model.cortex.layers]
        for op in ("merge_split", "prune_spawn"):
            result = run_elastic_phase(model, opt, rows, gate, op, tolerance=1.0)
            self.assertTrue(result["accepted"], result)
            self.assertTrue(model.training)
            src, dst = result["source"], result["destination"]
            self.assertNotEqual(src, dst)
            self.assertEqual(result["after"][src], result["before"][src] - 1)
            self.assertEqual(result["after"][dst], result["before"][dst] + 1)
            self.assertEqual(model.parameter_report()["total"], total)
            self.assertIs(opt.state[model.embed.weight]["exp_avg"], untouched)
            self.assertEqual(
                list(map(id, model.parameters())), list(map(id, opt.param_groups[0]["params"]))
            )
            self.assertTrue(set(opt.state).issubset(set(model.parameters())))
            receiver = model.cortex.layers[dst].moe
            if op == "merge_split":
                # A split preserves the receiving layer before specialization.
                torch.testing.assert_close(receiver(hidden)[0], outputs[dst], atol=1e-6, rtol=1e-5)
            with self.assertRaises(ValueError):
                receiver.grow_expert_from_residual()

        # Check both physical growth and shrinkage, map buffers and optimizer
        # parameter order. The next identical update must give identical logits.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transfer.pt"
            model.save_checkpoint(path, optimizer_state=opt.state_dict())
            loaded, _ = HuesV2Model.load_checkpoint(path)
            resumed = ApolloOptimizer(loaded.parameters(), lr=1e-3)
            resumed.load_state_dict(torch.load(f"{path}.opt.pt", weights_only=True)["optimizer_state"])
            for m, optimizer in ((model, opt), (loaded, resumed)):
                m.train()
                optimizer.zero_grad(set_to_none=True)
                m(rows[:, :-1], targets=rows[:, 1:], stem_loops=2)["loss"].backward()
                optimizer.step()
                m.eval()
            with torch.no_grad():
                torch.testing.assert_close(loaded(rows)["logits"], model(rows)["logits"])
            payload = torch.load(path, weights_only=True)
            layer = next(iter(payload["elastic_slots"]))
            payload["experts_per_layer"][layer] += 1
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "budget"):
                HuesV2Model.load_checkpoint(path)
            payload["experts_per_layer"][layer] -= 1
            key = next(k for k in payload["model_state"] if k.endswith("expert_map.targets"))
            payload["model_state"][key][0, 0] = 999
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                HuesV2Model.load_checkpoint(path)

        prompt = rows[:1, :5]
        naive = prompt
        with torch.no_grad():
            for _ in range(5):
                nxt = loaded(naive)["logits"][:, -1].argmax(-1, keepdim=True)
                naive = torch.cat([naive, nxt], dim=1)
        for speculative in (False, True):
            ids, _ = loaded.generate(prompt, max_new_tokens=5, eos_id=None, speculative=speculative)
            self.assertTrue(torch.equal(naive, ids))

    def test_opt_in_phase_after_replay_preserves_titans_and_nested_groups(self):
        from hues_v2.sleep import (
            SleepConsolidator,
            build_nested_param_groups,
            run_elastic_phase,
        )

        model, _, rows, gate = self._fixture()
        sleeper = SleepConsolidator(model, freeze_stem=True, growth_surprise_threshold=0.0)
        self.addCleanup(sleeper.archive.close)
        episodes = [(str(i), ids) for i, ids in enumerate(rows.tolist())]
        sleeper.run_sleep_cycle(episodes, steps_per_cycle=1, allow_growth=False)
        self.assertTrue(all(layer.moe.expert_map is None for layer in model.cortex.layers))
        memory = {k: v.clone() for k, v in sleeper.titans_states.items()}
        result = run_elastic_phase(model, sleeper.optimizer, rows, gate, "prune_spawn", tolerance=1.0)
        self.assertTrue(result["accepted"], result)
        for k, state in memory.items():
            for name in ("w1", "w2", "s1", "s2"):
                self.assertTrue(
                    torch.equal(getattr(state, name), getattr(sleeper.titans_states[k], name))
                )
        for actual, expected in zip(
            sleeper.optimizer.param_groups, build_nested_param_groups(model), strict=True
        ):
            self.assertEqual(list(map(id, actual["params"])), list(map(id, expected["params"])))
        # No accidental SVD or Engram growth on the next ordinary sleep cycle.
        report = sleeper.run_sleep_cycle(episodes, steps_per_cycle=1, allow_growth=True)
        self.assertEqual(report.total_params_before, report.total_params_after)
        self.assertEqual(report.experts_grown, 0)
        self.assertEqual(report.engram_slots_added, 0)

    def test_domain_veto_and_exception_restore_model_and_optimizer(self):
        from hues_v2.sleep import run_elastic_phase

        model, opt, rows, gate = self._fixture()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        params = list(map(id, model.parameters()))
        moments = {p: s["exp_avg"].clone() for p, s in opt.state.items() if "exp_avg" in s}
        original = model.forward

        def bad_candidate(x, **kwargs):
            result = original(x, **kwargs)
            if any(layer.moe.expert_map is not None for layer in model.cortex.layers):
                # Better average, but worse in the old domain, must veto.
                result["cortex_loss"] += 0.5 if torch.equal(x, gate["old"][:, :-1]) else -2.0
            return result

        with patch.object(model, "forward", side_effect=bad_candidate):
            result = run_elastic_phase(model, opt, rows, gate, "merge_split")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "validation veto")
        self.assertLess(sum(result["gate_after"].values()), sum(result["gate_before"].values()))

        # Even an exception *after* mounting the candidate must undo the edit.
        def interrupted(x, **kwargs):
            if any(layer.moe.expert_map is not None for layer in model.cortex.layers):
                raise RuntimeError("interrupted")
            return original(x, **kwargs)

        with (
            patch.object(model, "forward", side_effect=interrupted),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            run_elastic_phase(model, opt, rows, gate, "prune_spawn")
        self.assertTrue(model.training)
        self.assertEqual(params, list(map(id, model.parameters())))
        self.assertEqual(params, list(map(id, opt.param_groups[0]["params"])))
        self.assertEqual(set(before), set(model.state_dict()))
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)
        for p, value in moments.items():
            self.assertTrue(torch.equal(opt.state[p]["exp_avg"], value))
        with self.assertRaises(ValueError):
            run_elastic_phase(model, opt, rows, {}, "merge_split")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            same = torch.nn.functional.pad(rows[:1], (0, 4))
            run_elastic_phase(model, opt, rows, {"leaked": same}, "prune_spawn")
        model.cortex.begin_bias_window()
        with self.assertRaises(ValueError):
            run_elastic_phase(model, opt, rows, gate, "merge_split")

    def test_paired_protocol_is_disjoint_and_replays_only_seen_windows(self):
        from hues_v2.bench_elastic import make_schedule, prepare_data

        _, data, _ = prepare_data(None, 512, 32)
        splits = {
            s: {tuple(row) for pool in domains.values() for row in pool.tolist()}
            for s, domains in data.items()
        }
        self.assertTrue(splits["train"].isdisjoint(splits["test"] | splits["dev"]))
        self.assertTrue(splits["dev"].isdisjoint(splits["test"]))
        a = make_schedule(data["train"], 8)
        torch.manual_seed(100)
        b = make_schedule(data["train"], 8)
        for phase, batches in enumerate(a):
            self.assertTrue(torch.equal(batches, b[phase]))
            self.assertEqual(tuple(batches.shape), (8, 4, 33))
            if phase:
                seen = {tuple(row) for row in a[phase - 1].flatten(0, 1).tolist()}
                self.assertTrue(all(tuple(row) in seen for row in batches[:, -1].tolist()))

    def test_summary_pairs_seeds_not_run_order_and_averages_log_loss(self):
        import math

        from hues_v2.bench_elastic import summarize

        def run(arm, seed, ppl):
            nll = math.log(ppl)
            return dict(
                arm=arm,
                seed=seed,
                macro_nll=nll,
                phase_nll=[dict(ru=nll, rust=nll)],
                tokens=100,
                train_s=1,
                generate_tps=50,
                ept=1,
                transfers=[],
                ru_forgetting=0,
                rust_forgetting=0,
            )

        rows = [run("static", 2, 16), run("elastic", 1, 2), run("elastic", 2, 8), run("static", 1, 4)]
        rows.extend(
            [run("random", 1, 1), run("baseline", 2, 3), run("random", 2, 10), run("baseline", 1, 1)]
        )
        summary = summarize(rows)
        self.assertAlmostEqual(summary["arms"]["static"]["macro_ppl"], 8)
        paired = summary["paired"]
        self.assertEqual(paired["static"]["wins"], 2)
        self.assertAlmostEqual(paired["static"]["ppl_change_pct"], -50)
        self.assertEqual(paired["random"]["wins"], 1)
        self.assertEqual(paired["baseline"]["wins"], 0)
        self.assertIsNone(paired["baseline"]["ept_change_pct"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
