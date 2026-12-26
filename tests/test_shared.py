import json
import random
import unittest

from rivaltwin import chargestate as cs
from rivaltwin import rpt, shared, warwick
from rivaltwin.thermal import Model, rivals
from tests import test_chargestate as base
from tests.test_rpt import table

SETUP = Model(48, 12, 0.6, 0.3)
PLAN = [(3, 0.0, 400), (1, -1.7, 60), (3, 0.0, 200), (1, 1.7, 300), (2, 0.5, 60), (3, 0.0, 200), (1, -5.0, 240), (3, 0.0, 600),
        (1, 1.7, 700), (2, 0.4, 60), (3, 0.0, 400), (1, -10.0, 30), (3, 0.0, 330), (1, -10.0, 30), (3, 0.0, 500)]
RULE = {"rmse_limit_c": 0.1, "level_bounds_c": [23.5, 26.5], "resistance_bounds_scaled_ohm": [0.0, 1.0], "row_spacing_s": 2,
        "start_surface_halfwidth_c": 0.5, "start_core_offset_bounds_c": [-2, 5], "clock_lags_s": [0, 10, 20, 26], "test_block": 0,
        "heat_tolerance": 0.1, "total_capacity_bounds_j_per_k": [50, 70], "internal_conductance_bounds_w_per_k": [0.2, 1.5],
        "grid": {"surface_fraction": [0.1, 0.2, 0.3], "internal_conductance_scaled": [0.25, 0.5, 1.0],
                 "external_conductance_scaled": [0.0625, 0.125, 0.25, 0.5]}}


def record(cell=SETUP, law=base.resistance, level=24.6, offset=1234, start=0.4):
    rows = [(float(k), i, c) for k, (c, i) in enumerate((k, i) for k, i, n in PLAN for _ in range(n))]
    z = rpt.depth(rows, 1200)
    state, surface = (level + start, level), []
    for (_, i, _), q in zip(rows, z):
        surface.append(state[1])
        state = cell.step(state, law(q) * i * i, level, 1)
    log = [level] * (offset * 10)
    for a, b in zip(surface, surface[1:]):
        log += [a + (b - a) * k / 10 for k in range(10)]
    return rows, log + [surface[-1]] * 4000


class SharedTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def fit(self, name="fit", processes=1, **change):
        src = self.root / "source"
        if not src.exists():
            base.ChargeStateTests.prepare(self, "source")
            (src / "energy_balance.json").write_text(json.dumps({"heat_j": self.heat(src)}))
        used, d = self.root / f"used_{name}", self.root / name
        used.mkdir()
        d.mkdir()
        (used / "x.mat").write_bytes(table(*record(**change)))
        rpt.write(used, used / "x.mat", "XX2")
        (d / "protocol.json").write_text(json.dumps(RULE))
        return d, src, used, shared.fit_stage(d, src, used, src, processes)

    @staticmethod
    def heat(src):
        _, _, _, segments, cut = cs.load(src)
        unit = shared.cycle_heat_terms(segments, cut)[1:5]
        return sum(a * b for a, b in zip(unit, (0.02, 0.02, 0.035, 0.095)))

    def later(self, name, core=87.65, **change):
        path = self.root / name
        path.write_bytes(table(*record(**{"offset": 321, "level": 24.9, "start": -0.3, **change}), core=core))
        return path

    def test_recovers_cell_and_both_coolings_then_passes(self):
        d, _, used, out = self.fit()
        best = out["best"]
        self.assertEqual(out["verdict"], "FIT_PASSES")
        self.assertEqual([best[k] for k in ("fraction", "g", "h_age", "h_ref")], [0.2, 0.5, 0.125, 0.25])
        self.assertAlmostEqual(best["scale"], 1.2, 2)
        self.assertGreater(shared.score(out["best_with_one_cooling"]), 20 * shared.score(best))
        result = shared.test_stage(d, used, self.later("a.mat"), "XX2", 0)
        self.assertEqual(result["verdict"], "GENERALIZES")
        self.assertLess(result["best"]["test_rmse_c"], 0.05)
        low, high, _ = result["core_range_c"]
        self.assertTrue(low <= result["best"]["core_peak_c"] <= high)

    def test_exact_repeat_is_not_called_generalization(self):
        d, _, used, _ = self.fit()
        out = shared.test_stage(d, used, self.later("a.mat", offset=1234, level=24.6, start=0.4), "XX2", 0)
        self.assertEqual(out["verdict"], "REPEAT_ONLY")

    def test_changed_cell_fails_without_a_core_range(self):
        d, _, used, _ = self.fit()
        out = shared.test_stage(d, used, self.later("a.mat", law=lambda z: 2 * base.resistance(z)), "XX2", 0)
        self.assertEqual(out["verdict"], "FAILS")
        self.assertNotIn("core_range_c", out)

    def test_failed_fit_keeps_the_unused_record_closed(self):
        d, _, used, out = self.fit(law=lambda z: 3 * base.resistance(z))
        self.assertEqual(out["verdict"], "FIT_FAILS")
        with self.assertRaises(ValueError):
            shared.test_stage(d, used, self.root / "missing.mat", "XX2", 0)
        self.assertFalse((d / "test").exists())

    def test_changed_protocol_or_block_is_refused(self):
        d, _, used, _ = self.fit()
        with self.assertRaises(ValueError):
            shared.test_stage(d, used, self.later("a.mat"), "XX2", 1)
        (d / "protocol.json").write_text(json.dumps({**RULE, "rmse_limit_c": 9}))
        with self.assertRaises(ValueError):
            shared.test_stage(d, used, self.later("a.mat"), "XX2", 0)

    def test_core_and_workers_change_nothing(self):
        a, _, used, _ = self.fit("a")
        b, _, other, _ = self.fit("b", processes=2)
        shared.test_stage(a, used, self.later("a.mat"), "XX2", 0)
        shared.test_stage(b, other, self.later("b.mat", core=11.1), "XX2", 0)
        for f in ("fit.json", "fit_admissible.json", "test.json", "test_prediction.csv"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())

    def test_second_cooling_breaks_the_surface_symmetry(self):
        times, heat = [float(k) for k in range(900)], [3.0 if k < 400 else 0.0 for k in range(900)]
        anchor = Model(48, 12, 0.6, 0.15)
        partner = next(m for m in rivals(anchor, [9]) if m is not anchor)
        gap = lambda h: max(abs(a - b) for a, b in zip(*(cs.respond(
            Model(m.core_capacity, m.surface_capacity, m.internal_conductance, h), times, heat)[0] for m in (anchor, partner))))
        self.assertLess(gap(0.15), 1e-9)
        self.assertGreater(gap(0.4), 0.01)

    def test_pulses_must_agree(self):
        rows, log = record()
        onset, each = shared.pulse_onset(rows, log, 1600)
        self.assertTrue(1234 < onset < 1270)
        with self.assertRaises(warwick.AdapterError):
            shared.pulse_onset(rows, [24.6] * len(log), 1600)

    def test_box_matches_the_exhaustive_solver(self):
        r = random.Random(4)
        for _ in range(60):
            a = [[r.gauss(0, 1) for _ in range(5)] for _ in range(9)]
            y = [r.gauss(0, 3) for _ in range(9)]
            g = [[sum(q[i] * q[j] for q in a) for j in range(5)] for i in range(5)]
            v = [sum(q[i] * t for q, t in zip(a, y)) for i in range(5)]
            lim = [(-0.5, 0.4)] * 5
            for p, q in zip(shared.box(g, v, lim)[0], cs.bounded(g, v, lim)[0]):
                self.assertAlmostEqual(p, q, 9)


if __name__ == "__main__":
    unittest.main()
