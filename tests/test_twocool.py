import json
import random
import unittest

from rivaltwin import chargestate as cs
from rivaltwin import twocool as tc
from rivaltwin.thermal import Model
from tests import test_chargestate as base

CELL = {"surface_fraction": 0.3, "internal_conductance": 0.5, "cooling": 0.12}


def pair(ratio, levels=(24.5, 25.0)):
    drive, out = tc.Drive(tc.FIT_PLAN), []
    for level, h in zip(levels, (0.12, 0.12 * ratio)):
        cols = [cs.respond(Model(35, 15, 0.5, h), drive.times, q) for q in drive.heat]
        out.append([[level + v for v in cs.mix(tc.RESISTANCE, cols, w)] for w in (0, 1)])
    return drive, [o[0] for o in out], max(out[0][1])


class TwoCoolTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def test_chain_agrees_with_the_exact_two_node_model(self):
        drive, data, core = pair(2)
        s, c = tc.simulate(CELL, drive, 0.12, 24.5, {}, False)
        self.assertLess(max(abs(a - b) for a, b in zip(s, data[0])), 0.03)
        self.assertAlmostEqual(max(c), core, 1)

    def test_shells_keep_capacity_and_steady_core_rise(self):
        caps, inner, share = tc.chain({**CELL, "shells": 40})
        self.assertAlmostEqual(sum(caps), tc.TOTAL)
        self.assertAlmostEqual(sum(share), 1)
        flow, rise = 0.0, 0.0
        for q, g in zip(share, inner):
            flow += q
            rise += flow / g
        self.assertAlmostEqual(rise, 1 / 0.5, 1)

    def test_fit_recovers_truth_from_a_wrong_start(self):
        drive, data, core = pair(2)
        mse, peak, _, cooling, r = tc.profile(0.3, 0.5, drive, data, [0.09, 0.4])
        self.assertLess(mse, 1e-9)
        self.assertAlmostEqual(peak, core, 3)
        for a, b in zip(list(cooling) + r, [0.12, 0.24, *tc.RESISTANCE]):
            self.assertAlmostEqual(a, b, 4)

    def test_range_holds_every_admissible_neighbour_and_little_more(self):
        """Random search over cooling and resistance, compared with the scanned range."""
        drive, data, _ = pair(2)
        fit = tc._job((0.3, 0.5, data, [0.12, 0.24], 0.1))
        low, high, *_ = tc.core_range([fit], 0.1)
        r, inside = random.Random(3), []
        units = {}
        for _ in range(4000):
            a, b = r.choice(range(-8, 9)), r.choice(range(-8, 9))
            for j, k in ((0, a), (1, b)):
                if (j, k) not in units:
                    q = Model(35, 15, 0.5, (0.12, 0.24)[j] * 1.02 ** k)
                    units[j, k] = [cs.respond(q, drive.times, h) for h in drive.heat]
            scale = 1.02 ** r.uniform(-8, 8)
            law = [v * scale * (1 + r.uniform(-0.1, 0.1)) for v in tc.RESISTANCE]
            total, peak = 0.0, 0.0
            for j, k in ((0, a), (1, b)):
                p = cs.mix(law, units[j, k], 0)[::10]
                e = [u - v for u, v in zip(p, data[j][::10])]
                m = sum(e) / len(e)
                total += sum((v - m) ** 2 for v in e) / len(e) / 2
                if j == 0:
                    peak = max(cs.mix(law, units[j, k], 1)) - m
            if total <= 0.1 ** 2:
                inside.append(peak)
        self.assertGreater(len(inside), 5)
        self.assertTrue(low - 0.05 <= min(inside) and max(inside) <= high + 0.05, (low, high, min(inside), max(inside)))
        self.assertLess(high - low, 4 * (max(inside) - min(inside)))

    def test_second_cooling_narrows_the_range(self):
        width = []
        for ratio in (1, 2):
            _, data, core = pair(ratio)
            fits = [f for f in (tc._job((f, g, data, [0.12, 0.12 * ratio], 0.05)) for f, g in ((0.3, 0.5), (0.25, 0.2), (0.4, 1.0))) if f]
            low, high, *_ = tc.core_range(fits, 0.05)
            self.assertTrue(low <= core <= high)
            width.append(high - low)
        self.assertLess(width[1], width[0])
        self.assertIsNone(tc.core_range(fits, 0.0) if min(f["mse"] for f in fits) > 0 else None)

    def test_resistances_stay_nonnegative(self):
        fit = {"mse": 0.0, "internal_conductance": 1, "points": [(0.0, 40.0, (10.0, 0.05, float("inf")))]}
        self.assertEqual(tc.core_range([fit], 0.1)[:2], [39.5, 41.0])

    def test_outcomes(self):
        row = lambda **g: {"gate": {"0.5": g}}
        self.assertEqual(tc.outcome(row(claim="ALLOWED", miss_c=3), 0.5, 1), "WRONG AND ALLOWED")
        self.assertEqual(tc.outcome(row(claim="ALLOWED", miss_c=0.5), 0.5, 1), "right and allowed")
        self.assertEqual(tc.outcome(row(claim="BLOCKED"), 0.5, 1), "blocked")

    def test_gate_twin_reproduces_the_fitted_rival(self):
        drive, data, core = pair(2)
        (twin, cooling), *ends = tc.rivals([tc._job((0.3, 0.5, data, [0.12, 0.24], 0.1))])
        self.assertEqual(len(ends), 2)
        surface, inner = twin(tc.gate.Record("a", drive.times, drive.current, data[0], drive.depth), cooling[0])
        self.assertLess(max(abs(a - b) for a, b in zip(surface, data[0])), 1e-3)
        self.assertAlmostEqual(max(inner), core, 2)

    def test_small_study_is_repeatable_and_worker_independent(self):
        rule = {"cells": {"a": CELL}, "ratios": [1, 3], "levels_c": [24.5, 25.0, 24.8], "sensor_errors_c": [0.1], "realistic_error_c": 0.1,
                "width_bar_c": 10, "grid": {"surface_fraction": [0.3], "internal_conductance": [0.4, 0.5, 0.6]}, "noise_c": 0.1, "case_ratio": 2,
                "cases": {"correct": {}, "resistance grows": {"resistance_growth": 0.3}}, "seeds": [1], "gate_limits_c": [0.5], "harmful_miss_c": 1}
        for name, workers in (("a", 1), ("b", 2)):
            (self.root / name).mkdir()
            (self.root / name / "protocol.json").write_text(json.dumps(rule))
            out = tc.run(self.root / name, workers)
        self.assertEqual((self.root / "a" / "study.json").read_bytes(), (self.root / "b" / "study.json").read_bytes())
        self.assertEqual(sum(out["outcomes"]["correct"]["0.5"].values()), 1)
        self.assertAlmostEqual(out["part_two"][0]["best_fit_rmse_c"], 0.1, 1)


if __name__ == "__main__":
    unittest.main()
