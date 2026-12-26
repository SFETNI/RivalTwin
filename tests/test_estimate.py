import contextlib
import io
import json
import random
import unittest

from rivaltwin import chargestate as cs
from rivaltwin import estimate as es
from rivaltwin import twocool as tc
from rivaltwin.claim import CANNOT_DETECT
from rivaltwin.gate import Record
from rivaltwin.thermal import Model
from tests import test_chargestate as base

GRID = {"surface_fraction": [0.2, 0.3, 0.45], "internal_conductance": [0.1, 0.145, 0.2, 0.25, 0.35, 0.5, 1.25, 5.0]}
RULE = {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "fit_limit_c": 0.15, "min_new_share": 0.25}


def record(name, plan, cooling, seed, noise=0.05):
    """An invented two-node cell. Returns the record and the true average core."""
    drive, rng = tc.Drive(plan), random.Random(seed)
    cols = [cs.respond(Model(35, 15, 0.5, cooling), drive.times, q) for q in drive.heat]
    skin, core = ([25 + v for v in cs.mix(tc.RESISTANCE, cols, w)] for w in (0, 1))
    return Record(name, drive.times, drive.current, [v + rng.gauss(0, noise) for v in skin], drive.depth), core


EARLIER = [record("a", tc.FIT_PLAN, 0.12, 1)[0], record("b", tc.FIT_PLAN, 0.24, 2)[0]]


class EstimateTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def test_verdicts_need_every_check_but_the_interval_is_always_shown(self):
        start = round(tc.GATE_START / tc.DT)
        new, core = record("new", tc.GATE_PLAN, 0.17, 3)
        good = es.assess(EARLIER, new, start, GRID, RULE, [28, 60], hidden="average core")
        low, high = good["estimate"]["peak_range_c"]
        self.assertTrue(low < max(core[start:]) < high)
        self.assertEqual((good["claim"], good["failed_checks"], good["verdicts"]), ("SUPPORTED", [], {"28": "exceeds", "60": "safe"}))
        again = es.assess(EARLIER, record("again", tc.FIT_PLAN, 0.17, 4)[0], 350, GRID, RULE, [60], hidden="average core")
        self.assertEqual((again["claim"], again["verdicts"]), ("NOT SUPPORTED", {"60": "no verdict"}))
        self.assertIn("new_programme", again["failed_checks"])
        self.assertEqual(len(again["estimate"]["peak_range_c"]), 2)
        self.assertEqual(again["cannot_detect"], list(CANNOT_DETECT))

    def test_interval_that_ends_at_a_declared_limit_says_so(self):
        new, _ = record("new", tc.GATE_PLAN, 0.17, 3)
        out = es.estimate([*EARLIER, new], 180, {"surface_fraction": [0.3, 0.4], "internal_conductance": [0.8, 1.2, 2.0]})
        self.assertIn("lowest internal_conductance", out["leans_on_declared_ends"])

    def test_centre_rises_further_than_the_average_core(self):
        new, _ = record("new", tc.GATE_PLAN, 0.17, 3)
        small = {"surface_fraction": [0.25, 0.3], "internal_conductance": [0.4, 0.5, 0.6]}
        average, centre = (es.estimate([EARLIER[0], new], 180, small, hidden=h)["peak_range_c"] for h in ("average core", "centre"))
        self.assertGreater(centre[0], average[1])
        with self.assertRaises(ValueError):
            es.estimate([EARLIER[0], new], 180, small, hidden="middle")

    def test_free_start_recovers_a_cell_that_begins_warm(self):
        """Cut a record in the middle of a discharge. Assuming equilibrium there spoils the fit."""
        whole, core = record("new", tc.GATE_PLAN, 0.17, 3)
        cut = 60
        late = Record("late", [t - whole.times[cut] for t in whole.times[cut:]], whole.current[cut:], whole.surface[cut:], whole.depth[cut:])
        small = {"surface_fraction": [0.25, 0.3, 0.35], "internal_conductance": [0.35, 0.5, 0.7]}
        fixed, free = (es.estimate([*EARLIER, late], 120, small, {"free_start": f}, "average core") for f in (False, True))
        self.assertLess(free["joint_rmse_c"], 0.06)
        self.assertGreater(fixed["joint_rmse_c"], 2 * free["joint_rmse_c"])
        low, high = free["peak_range_c"]
        self.assertTrue(low - 0.1 < max(core[cut + 120:]) < high + 0.1)

    def test_error_memory_counts_slow_errors_and_ignores_noise(self):
        rng, track = random.Random(5), es.Track([20.0 * k for k in range(1000)], [], [])
        noise = [rng.gauss(0, 0.1) for _ in track.times]
        slow = [v + 0.05 * (1 if k // 250 % 2 else -1) for k, v in enumerate(noise)]
        self.assertLess(es._memory([noise], [track], 3600), 4)
        self.assertGreater(es._memory([slow], [track], 3600), 10)

    def test_delayed_and_reversible_heat_are_fitted(self):
        new, _ = record("new", tc.GATE_PLAN, 0.17, 3)
        small = {"surface_fraction": [0.3], "internal_conductance": [0.4, 0.5, 0.6]}
        out = es.estimate([EARLIER[0], new], 180, small, {"slow_heat_s": [200, 800], "reversible_sd_v": 0.03})
        self.assertAlmostEqual(sum(out["weight_per_delay"].values()), 1)
        models, _ = es.refitted([EARLIER[0]], small, {"slow_heat_s": [200], "reversible_sd_v": 0.03}, "average core")
        twin, cooling = models[0]
        self.assertEqual(len(twin.extra), 5)
        skin, _ = twin(EARLIER[0], cooling[0])
        self.assertLess(max(abs(a - b) for a, b in zip(skin, EARLIER[0].surface)), 0.5)

    def test_missing_readings_are_refused(self):
        r = EARLIER[0]
        with self.assertRaises(ValueError):
            es.Track.of(Record("gap", r.times, r.current, [None] + r.surface[1:], r.depth))
        with self.assertRaises(ValueError):
            es.Track.of(Record("no depth", r.times, r.current, r.surface))

    def test_run_folder_round_trip(self):
        d = self.root / "run"
        d.mkdir()
        for name, r in zip(("a", "b", "new"), [*EARLIER, record("new", tc.GATE_PLAN, 0.17, 3)[0]]):
            rows = zip(r.times, r.current, r.surface, r.depth)
            (d / f"{name}.csv").write_text("time_s,current_a,surface_c,depth\n" + "".join(",".join(map(repr, q)) + "\n" for q in rows))
        spec = {"earlier": [{"name": "a", "file": "a.csv"}, {"name": "b", "file": "b.csv"}], "test": {"name": "new", "file": "new.csv", "scored_from_s": 3600},
                "grid": GRID, "rule": RULE, "hidden": "average core", "thresholds_c": [60]}
        (d / "estimate.json").write_text(json.dumps(spec))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            es.main([str(d)])
        self.assertIn("SUPPORTED, all checks passed", said.getvalue())
        self.assertEqual(json.loads((d / "report.json").read_text())["verdicts"], {"60": "safe"})
        self.assertIn("estimate.json", json.loads((d / "report_manifest.json").read_text())["files"])
        with self.assertRaises(FileExistsError):
            es.run(d)
        spec["test"]["file"] = "../new.csv"
        (self.root / "other").mkdir()
        (self.root / "other" / "estimate.json").write_text(json.dumps(spec))
        with self.assertRaises(ValueError):
            es.run(self.root / "other")


if __name__ == "__main__":
    unittest.main()
