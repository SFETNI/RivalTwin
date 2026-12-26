import json
from math import log, pi
import random
import unittest

from rivaltwin import bench
from rivaltwin import chargestate as cs
from rivaltwin import twocool as tc
from rivaltwin.thermal import Model
from tests import test_chargestate as base

PLAIN = dict(conductivity=0.8, contact=1e9, heat_capacity=2.3e6, can_capacity=5, resistance=0.03, end_rise=0, relaxation=300, diffusion_share=0,
             thermal_softening=0, entropy=0, end_loss=0, convection=0, room_wander=0, sensor_lag=1e-6, sensor_loss=0, sensor_drift=0)


class BenchTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def test_simulator_reaches_the_exact_steady_state_of_a_hollow_cylinder(self):
        drive = type("Hold", (), {})()
        drive.times, drive.current, drive.depth = [20.0 * k for k in range(1200)], [5.0] * 1200, [0.5] * 1200
        seen, centre = bench.measure(PLAIN, drive, 0.15, 25, 0, random.Random(1))
        heat, a, b = 25 * bench._law(PLAIN, 0.5), bench.HOLLOW, bench.RADIUS
        rise = heat / (pi * (b * b - a * a) * bench.LENGTH) / (4 * PLAIN["conductivity"]) * (b * b - a * a - 2 * a * a * log(b / a))
        self.assertAlmostEqual(seen[-1] - 25, heat / 0.15, 1)
        self.assertAlmostEqual(centre[-1] - seen[-1], rise, 1)
        low, _ = bench.measure({**PLAIN, "sensor_loss": 0.1}, drive, 0.15, 25, 0, random.Random(1))
        self.assertAlmostEqual((low[-1] - 25) / (seen[-1] - 25), 0.9, 2)

    def test_joint_fit_and_interval_recover_a_known_two_node_cell(self):
        drives, rng = [tc.Drive(tc.FIT_PLAN)] * 2 + [tc.Drive(bench.NEW_PLAN)], random.Random(4)
        made = []
        for d, h in zip(drives, (0.12, 0.24, 0.17)):
            cols = [cs.respond(Model(35, 15, 0.47, h), d.times, q) for q in d.heat]
            made.append([[25 + v for v in cs.mix(tc.RESISTANCE, cols, w)] for w in (0, 1)])
        truth = max(made[2][1][round(bench.NEW_START / tc.DT):])
        data = [[v + rng.gauss(0, 0.05) for v in s] for s, _ in made]
        coarse = {(f, g): bench.joint((f, g, data, [0.1, 0.3, 0.15], None)) for f in (0.2, 0.45) for g in (0.3, 0.42, 0.6)}
        variance = bench.spread(list(coarse.values()), False)
        low, high = bench.credible(bench.refine(data, variance, coarse, 3, 5), variance, 0)
        self.assertTrue(low < truth < high, (low, truth, high))
        self.assertLess(high - low, 1)

    def test_correlated_errors_widen_the_interval(self):
        fits = [(10.0, 2000, [45.0], [4.0], 5.0, 0.9, None, None), (10.4, 2000, [47.0], [4.0], 5.0, 0.9, None, None)]
        a, b = (bench.credible(fits, bench.spread(fits, c), 0) for c in (False, True))
        self.assertGreater(b[1] - b[0], a[1] - a[0])

    def test_centre_factor_turns_the_core_node_into_the_centre_of_a_uniform_cell(self):
        """Nearly uniform cell without extras: with factor 2 the best model comes much closer to the true centre."""
        drives, cell = [tc.Drive(tc.FIT_PLAN)] * 2 + [tc.Drive(bench.NEW_PLAN)], {**PLAIN, "contact": 50, "end_rise": 1.0}
        made = [bench.measure(cell, d, h, 25, 0, random.Random(k)) for k, (d, h) in enumerate(zip(drives, (0.12, 0.24, 0.17)))]
        truth, data = max(made[2][1][round(bench.NEW_START / tc.DT):]), [s for s, _ in made]
        fits = [f for f in (bench.joint((a, g, data, [0.12, 0.24, 0.17], None)) for a in (0.05, 0.15) for g in (1.0, 1.4, 1.7, 2.0)) if f]
        average, centre = min(fits, key=lambda f: f[0])[2]
        self.assertLess(average, truth - 1)
        self.assertLess(abs(centre - truth), 0.5 * (truth - average))

    def test_tally_counts_a_false_safe_and_a_withheld_answer(self):
        rule = {"threshold_steps_c": [2, 4, 6], "primary": "a", "behind_gate": ["bayes"], "widen": {"best model": 2}}
        row = {"surface_peak_c": 40, "gate": {"a": {"claim": "BLOCKED"}}, "ranges_c": {"best model": [43, 43], "bayes": [41, 45]}}
        out = bench.tally([row], [44.5], rule)
        point, wide = out["best model"], out["bayes"]
        self.assertEqual((point["false_safe"], point["too_low"], point["exceeds"], point["safe"]), (1, 1, 1, 2))
        self.assertEqual((wide["false_safe"], wide["safe"], wide["exceeds"], wide["holds_truth"]), (0, 1, 0, 1))
        self.assertEqual((out["rivaltwin, a"]["answered"], out["rivaltwin, a"]["decided_share"]), (0, 0))
        self.assertEqual(out["bayes, behind the gate"]["answered"], 0)
        self.assertEqual(bench.stretch([41, 45], 2), [39, 47])
        self.assertEqual((out["best model, widened"]["median_width_c"], out["best model, widened"]["false_safe"]), (4, 0))

    def test_stages_keep_the_truth_out_and_notice_changes(self):
        d = self.root / "run"
        d.mkdir()
        rule = {"seed": "t", "cases": 1, "noise_c": [0.05], "ratios": [2], "cell": {k: [v, v] for k, v in PLAIN.items()}, "gate_limit_c": 0.5,
                "grid": {"surface_fraction": [0.2], "internal_conductance": [0.4, 0.9]}, "gates": {"a": [0.25, False, 1], "b": [0.25, True, 2]}, "known_conductance": [0.3, 1.5], "severity": [1], "primary": "a", "threshold_steps_c": [2, 4]}
        rule["cell"]["cooling"] = [0.15, 0.15]
        (d / "protocol.json").write_text(json.dumps(rule))
        pool = lambda f, j: list(map(f, j))
        bench.make(d, pool)
        self.assertNotIn("core", (d / "observed.json").read_text())
        away = (d / "sealed.json").rename(d / "elsewhere.json")
        bench.audit(d, pool)
        away.rename(d / "sealed.json")
        kept = (d / "verdicts.json").read_bytes()
        (d / "verdicts.json").write_bytes(kept + b" ")
        with self.assertRaises(ValueError):
            bench.score(d)
        (d / "verdicts.json").write_bytes(kept)
        self.assertEqual(bench.score(d)["all"]["bayes, centre"]["cases"], 1)
        with self.assertRaises(FileExistsError):
            bench.audit(d, pool)


if __name__ == "__main__":
    unittest.main()
