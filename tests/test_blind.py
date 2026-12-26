import json
import unittest

from rivaltwin import blind
from rivaltwin import twocool as tc
from tests import test_chargestate as base
from tests.test_bench import PLAIN

RULE = {"seed": "t", "cases": 1, "severity": [0.0], "noise_c": 0.05, "cell": {**{k: [v, v] for k, v in PLAIN.items()}, "cooling": [0.15, 0.15]}, "cooling_ratio": [1, 1],
        "conductivity": [0.25, 1.8], "joint_rmse_limit_c": 0.5, "width_share": 0.5, "grid": {"surface_fraction": [0.1, 0.2], "internal_conductance": [0.9, 1.4]},
        "gate": {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "fit_limit_c": 0.25, "min_new_share": 0.25, "known_limits": "test"}}
RULE["cell"]["contact"] = [20, 20]


class BlindTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def test_records_follow_the_programme_and_start_unsteady(self):
        records, start, truth = blind.invent(RULE, 0)
        one, two, test = records
        self.assertEqual([r.times[0] for r in records], [0, 0, 0])
        self.assertEqual((one.current[-1], two.current[0], test.current[start - 1], test.current[start]), (1.67, 1.67, 0.0, -5.0))
        self.assertAlmostEqual(one.times[-1] + tc.DT, blind.RESTART)
        self.assertAlmostEqual(one.depth[0], 0.858, 2)
        self.assertGreater(truth["true_surface_gap_c"], 0.5)
        self.assertNotIn("core", json.dumps([vars(r) for r in records]))

    def test_physics_only_range_and_outcomes(self):
        low, high = blind.physics_only(40, 1.38, RULE)
        self.assertAlmostEqual(low, 40.87, 1)
        self.assertAlmostEqual(high, 46.3, 1)
        row = {"surface_ok": True, "narrow_enough": True, "interval_c": [41, 43]}
        self.assertEqual([blind.outcome(row, 42), blind.outcome(row, 44), blind.outcome({**row, "narrow_enough": False}, 42)], ["pass", "fail", "no result"])

    def test_rehearsal_runs_once_per_folder(self):
        d = self.root / "run"
        d.mkdir()
        (d / "protocol.json").write_text(json.dumps(RULE))
        out = blind.rehearse(d)
        self.assertEqual(out["all"]["cells"], 1)
        self.assertAlmostEqual(sum(out["all"]["two_cells"].values()), 1)
        with self.assertRaises(FileExistsError):
            blind.rehearse(d)


if __name__ == "__main__":
    unittest.main()
