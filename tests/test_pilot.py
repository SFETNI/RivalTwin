import tempfile
import unittest
from pathlib import Path

from rivaltwin.pilot import Observations, read_observations, screen
from rivaltwin.thermal import REFERENCE


def experiment(n=601):
    times = tuple(range(n))
    current = tuple(4 if k % 60 < 30 else -2 for k in times)
    state = (25, 25)
    surface = []
    for i in current:
        surface.append(state[1])
        state = REFERENCE.step(state, 0.035 * i * i, 25, 1)
    return Observations(times, current, tuple(surface))


class ScreenTests(unittest.TestCase):
    def test_recovers_fixture(self):
        r = screen(experiment(), 25, 1e-5)
        self.assertEqual(r["status"], "conditional_family")
        self.assertEqual(r["fit_rows"], 360)
        self.assertAlmostEqual(r["resistance_ohm"], 0.035, 8)
        self.assertLess(r["later_rmse_c"], 1e-8)
        self.assertLess(r["max_surface_gap_c"], 1e-8)
        self.assertGreater(len(r["candidates"]), 1)
        self.assertEqual(r["decision"], "not_requested")

    def test_threshold_does_not_change_fit(self):
        data = experiment()
        for limit, result in [(100, "all_below"), (0, "all_at_or_above")]:
            report = screen(data, 25, 0.01, limit)
            self.assertEqual(report["decision"], result)
            self.assertAlmostEqual(report["resistance_ohm"], 0.035, 8)

    def test_later_measurements_cannot_change_fit(self):
        obs = experiment()
        values = tuple(s + (3 if k >= 360 else 0) for k, s in enumerate(obs.surface_c))
        changed = Observations(obs.time_s, obs.current_a, values)
        before, after = [screen(data, 25, 0.2) for data in (obs, changed)]
        for field in ("anchor", "resistance_ohm", "fit_rmse_c"):
            self.assertEqual(before[field], after[field])
        self.assertEqual(after["status"], "surface_misfit")
        self.assertNotIn("decision", after)
        self.assertNotIn("candidates", after)

    def test_no_excitation(self):
        with self.assertRaises(ValueError):
            screen(Observations(tuple(range(100)), (0,) * 100, (25,) * 100), 25, 0.2)

    def test_malformed_data(self):
        for times in (tuple(range(20)), (1,) * 31, tuple(range(0, 62, 2)), tuple(reversed(range(31)))):
            with self.assertRaises(ValueError):
                Observations(times, (3,) * len(times), (25,) * len(times))
        with self.assertRaises(ValueError):
            Observations(tuple(range(30)), (3,) * 30, (float("nan"),) * 30)

    def test_csv_allowlist(self):
        with tempfile.TemporaryDirectory(dir=".") as d:
            f = Path(d) / "generated.csv"
            header = "time_s,current_a,surface_c"
            lines = [f"{i},2,25" for i in range(30)]
            for bad in (header + ",core_c", "time_s,current_a,core_c", header + ",x", "time_s,time_s,surface_c"):
                f.write_text("\n".join([bad] + lines), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_observations(f)
            f.write_text("\n".join([header] + lines + ["30,2,25,26"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_observations(f)
            f.write_text("\n".join([header] + lines), encoding="utf-8")
            self.assertEqual(len(read_observations(f).time_s), 30)

    def test_invalid_settings(self):
        for ambient, err, target in [(25, 0, None), (25, 2, float("inf")), (200, 1, None)]:
            with self.assertRaises(ValueError):
                screen(experiment(100), ambient, err, target)
