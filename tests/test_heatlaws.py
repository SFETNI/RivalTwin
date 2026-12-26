import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from rivaltwin import heatlaws, warwick
from rivaltwin.pilot import Observations, replay, rmse
from rivaltwin.thermal import Model
from tests.test_warwick import PLANTED, source

CELL = Model(48, 12, 0.6, 0.15)
SMALL = {"old": lambda: [Model(40, 10, 0.8, 0.3), CELL], "wide": lambda: [Model(40, 10, 0.8, 0.3), CELL, Model(63, 7, 1.0, 0.1)]}


def two_cycles(p, level=24.0):
    phase = [("CHA", 1.7, 400), ("DCH", -5.0, 300), ("PAU", 0.0, 40)]
    status, current = [], []
    for name, i, n in phase * 2 + [("CHA", 1.7, 20)]:
        status += [name] * n
        current += [i] * n
    state, surface = (level, level), []
    for i in current:
        surface.append(state[1])
        state = CELL.step(state, 0.03 * i * i + p * i, level, 1)
    return [float(k) for k in range(len(status))], current, surface, status


class HeatLawTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def pipeline(self, name, p=0.04, core=PLANTED, edit=None):
        t, i, s, st = two_cycles(p)
        if edit:
            t, i, s, st = edit(t, i, s, st)
        d = self.root / name
        d.mkdir()
        (d / "invented.mat").write_bytes(source(time=t, current=i, surface=s, status=st, core=core))
        (d / "protocol.json").write_text(json.dumps({
            "nominal_c": 25, "level_bounds_c": [23.5, 26.5], "resistance_bounds_ohm": [0.005, 0.1],
            "reversible_bounds_v": [-0.15, 0.15], "rmse_limit_c": 0.1, "preference_margin_c": 0.1}))
        with contextlib.redirect_stdout(io.StringIO()):
            warwick.main([str(d / "invented.mat"), str(d), "--window", "two_cycles"])
        return d, heatlaws.run(d, grids=SMALL)

    def test_recovers_reversible_heat_and_rejects_the_simple_law(self):
        _, out = self.pipeline("a")
        good, bad = out["results"]["joule_reversible/wide"], out["results"]["joule/wide"]
        self.assertAlmostEqual(good["reversible_v"], 0.04, 6)
        self.assertAlmostEqual(good["resistance_ohm"], 0.03, 6)
        self.assertAlmostEqual(good["level_c"], 24, 6)
        self.assertEqual((good["status"], bad["status"]), ("conditional_family", "surface_misfit"))
        self.assertNotIn("test_core_peak_c", bad)
        self.assertEqual(out["law_comparison"]["surface_evidence"], "favours_joule_reversible")
        peaks = good["test_core_peak_c"]
        self.assertTrue(peaks["rivals_only"][0] <= peaks["selected_model"] <= peaks["rivals_only"][1])
        self.assertLess(peaks["rivals_only"][0], peaks["rivals_only"][1])

    def test_no_preference_without_reversible_heat(self):
        _, out = self.pipeline("a", p=0.0)
        self.assertEqual(out["law_comparison"]["surface_evidence"], "no_preference")
        self.assertAlmostEqual(out["results"]["joule_reversible/wide"]["reversible_v"], 0, 6)

    def test_core_values_change_nothing(self):
        a, _ = self.pipeline("a")
        b, _ = self.pipeline("b", core=11.1)
        for f in ("observables.csv", "screen.json", "surface_predictions.csv"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())

    def test_cycle_2_cannot_change_the_fit(self):
        _, a = self.pipeline("a")
        _, b = self.pipeline("b", edit=lambda t, i, s, st: (t, i, [x + (2 if k >= 740 else 0) for k, x in enumerate(s)], st))
        for key, r in a["results"].items():
            for field in ("model", "level_c", "resistance_ohm", "reversible_v", "fit_rmse_c"):
                self.assertEqual(r[field], b["results"][key][field])
        self.assertEqual(b["verdict"], "SURFACE_MISFIT")

    def test_repeated_log_is_dropped_and_a_reset_is_not(self):
        t, i, s, st = two_cycles(0.04)
        k = 901
        again = lambda x: x[:k] + x[k - 3:k] + x[k:]
        repeated = dict(time=again(t), current=again(i), surface=s[:k] + [60.0] * 3 + s[k:], status=again(st))
        path = self.root / "x.mat"
        path.write_bytes(source(**repeated))
        rows, audit = warwick.extract(path, window="two_cycles")
        self.assertEqual(rows, list(zip(t, i, s))[:1480])
        self.assertEqual(audit["clock_reversals_bridged"], 1)
        self.assertEqual([p for p, _ in audit["phase_starts"]], [0, 400, 700, 740, 1140, 1440])
        _, prefix = warwick.extract(path)
        self.assertEqual(prefix["stopped_by"], "clock_reversal")
        for shift in (2.4, 50):
            bad = dict(repeated, time=t[:k] + [x - shift for x in t[k:k + 3]] + t[k:])
            path.write_bytes(source(**bad))
            with self.assertRaises(warwick.AdapterError):
                warwick.extract(path, window="two_cycles")
        path.write_bytes(source(time=t[:k] + [x - 2 for x in t[k:]], current=i, surface=s, status=st))
        rows, _ = warwick.extract(path, window="two_cycles")
        self.assertEqual(len(rows), 1478)

    def test_responses_match_the_reference_solver(self):
        t, i, s, _ = two_cycles(0.0)
        obs = Observations(tuple(t), tuple(i), tuple(s))
        (surface, core), _ = heatlaws.unit_responses(CELL, t, i)
        for (c, s0), a, b in zip(replay(CELL, obs, 0.0, 1.0, len(t)), core, surface):
            self.assertAlmostEqual(c, a, 9)
            self.assertAlmostEqual(s0, b, 9)

    def test_bounded_solution_beats_a_scan(self):
        a = [k / 9 for k in range(60)]
        b = [math.sin(k / 5) for k in range(60)]
        box = [(23.5, 26.5), (0.005, 0.1), (-0.15, 0.15)]
        for truth in ((24, 0.05, 0.04), (20, 0.05, 0.3), (28, 0.3, -0.4), (24, -0.2, 0.0)):
            y = [truth[0] + truth[1] * u + truth[2] * v + 0.02 * (-1) ** k for k, (u, v) in enumerate(zip(a, b))]
            x, _ = heatlaws.solve([a, b], y, box)
            self.assertTrue(all(lo - 1e-12 <= v <= hi + 1e-12 for v, (lo, hi) in zip(x, box)))
            best = rmse(heatlaws.predict(x, [a, b]), y)
            axis = [[lo + (hi - lo) * k / 15 for k in range(16)] for lo, hi in box]
            scan = min(rmse(heatlaws.predict((p, q, r), [a, b]), y) for p in axis[0] for q in axis[1] for r in axis[2])
            self.assertLessEqual(best, scan + 1e-9)

    def test_workers_do_not_change_results(self):
        t, i, s, _ = two_cycles(0.04)
        obs = Observations(tuple(t), tuple(i), tuple(s))
        box = [(23.5, 26.5), (0.005, 0.1), (-0.15, 0.15)]
        self.assertEqual(heatlaws.scan(obs, 740, box, SMALL["wide"]())[1],
                         heatlaws.scan(obs, 740, box, SMALL["wide"](), processes=2)[1])
