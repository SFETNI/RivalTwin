import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rivaltwin import reference, warwick
from rivaltwin.pilot import Observations
from rivaltwin.thermal import Model
from tests.test_warwick import PLANTED, source

CELL = Model(52, 13, 0.8, 0.2)


def cycle(level, discharge_factor=1.0):
    """Invented charge, discharge, rest and next charge on one sampling grid."""
    status = ["CHA"] * 900 + ["DCH"] * 600 + ["PAU"] * 60 + ["CHA"] * 40
    current = [{"CHA": 1.7, "DCH": -5.0, "PAU": 0.0}[x] for x in status]
    state, surface = (level, level), []
    for i in current:
        surface.append(state[1])
        heat = 0.04 * i * i * (discharge_factor if i < 0 else 1)
        state = CELL.step(state, heat, level, 1)
    return [float(k) for k in range(len(status))], current, surface, status


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def pipeline(self, name, core=PLANTED, limit=0.1, **kw):
        t, i, s, st = cycle(**kw)
        run = self.root / name
        run.mkdir()
        (run / "invented.mat").write_bytes(source(time=t, current=i, surface=s, status=st, core=core))
        (run / "protocol.json").write_text(json.dumps({
            "nominal_c": 25, "level_bounds_c": [23.5, 26.5], "rmse_limit_c": limit,
            "power_resistance_ohm": 0.03, "power_factor": 2}))
        with contextlib.redirect_stdout(io.StringIO()):
            warwick.main([str(run / "invented.mat"), str(run), "--window", "first_cycle"])
            reference.main([str(run)])
        return run, json.loads((run / "screen.json").read_text())

    def test_recovers_offset_and_reports_both_readings(self):
        run, out = self.pipeline("a", level=24.0)
        main = out["primary"]
        self.assertEqual((out["verdict"], main["rows"]), ("CONDITIONAL_FAMILY", 1560))
        self.assertAlmostEqual(main["level_c"], 24.0, 6)
        self.assertAlmostEqual(main["resistance_ohm"], 0.04, 6)
        ranges = main["later_core_peak_c"]
        self.assertLessEqual(ranges["rivals_and_level_if_chamber"][0] - 1e-9, ranges["rivals_only"][0])
        self.assertGreaterEqual(ranges["rivals_and_level_if_chamber"][1] + 1e-9, ranges["rivals_only"][1])
        self.assertGreater(ranges["rivals_and_level_if_sensor_offset"][1], ranges["rivals_only"][1])

    def test_core_values_change_nothing(self):
        a, _ = self.pipeline("a", level=24.0)
        b, _ = self.pipeline("b", level=24.0, core=11.1)
        for f in ("observables.csv", "screen.json", "surface_residuals.csv"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())
        self.assertNotIn(str(PLANTED)[:6], (a / "screen.json").read_text())

    def test_bounds_and_heat_law_failures_are_kept(self):
        _, out = self.pipeline("far", level=20.0)
        self.assertEqual(out["verdict"], "SURFACE_MISFIT")
        self.assertTrue(out["primary"]["level_at_bound"])
        _, out = self.pipeline("law", level=25.0, discharge_factor=0.4)
        self.assertEqual(out["verdict"], "SURFACE_MISFIT")
        self.assertNotIn("later_core_peak_c", out["primary"])
        self.assertNotIn("core", json.dumps(out["secondary_surface_only"]).replace("core_capacity", ""))

    def test_power_gate_stops_before_fitting(self):
        _, out = self.pipeline("weak", level=25.0, limit=5)
        self.assertEqual(out["verdict"], "NO_ELIGIBLE_SEGMENT")
        self.assertNotIn("primary", out)

    def test_bounded_solution_beats_a_scan(self):
        basis = [k / 7 for k in range(40)]
        for a, r in ((24, 0.05), (20, 0.05), (28, 0.3), (24, -0.2), (22, 0.5)):
            target = [a + r * b + 0.03 * (-1) ** k for k, b in enumerate(basis)]
            err, level, x = reference.solve(basis, target, (23.5, 26.5))
            self.assertTrue(23.5 <= level <= 26.5 and 0.005 <= x <= 0.10)
            scan = min(reference.rmse([p / 20 + q / 1000 * b for b in basis], target)
                       for p in range(470, 531) for q in range(5, 101))
            self.assertLessEqual(err, scan + 1e-12)

    def test_cycle_window_refuses_wrong_or_broken_cycles(self):
        t, i, s, st = cycle(25.0)
        cases = [dict(status=["CHA"] * 1560 + st[1560:], current=[1.7] * 1600),
                 dict(time=[x + (5 if k > 1000 else 0) for k, x in enumerate(t)], status=st, current=i)]
        for k, c in enumerate(cases):
            path = self.root / f"{k}.mat"
            path.write_bytes(source(**{**dict(time=t, surface=s), **c}))
            with self.assertRaises(warwick.AdapterError):
                warwick.extract(path, window="first_cycle")
