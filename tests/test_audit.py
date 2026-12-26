import json
import unittest

from rivaltwin import audit
from tests import test_chargestate

GRID = {"total_capacity_j_per_k": [60], "surface_fraction": [0.1, 0.2, 0.3],
        "internal_conductance_w_per_k": [0.3, 0.6, 1.2], "external_conductance_w_per_k": [0.15]}


class AuditTests(unittest.TestCase):
    setUp = test_chargestate.ChargeStateTests.setUp
    prepare = test_chargestate.ChargeStateTests.prepare

    def audit(self, name, grid=GRID, passed="CONDITIONAL_FAMILY", **kw):
        src = self.prepare(name, **kw)
        (src / "screen.json").write_text(json.dumps({"verdict": passed}))
        d = self.root / f"{name}-audit"
        d.mkdir()
        (d / "protocol.json").write_text(json.dumps({"grid": grid, "threshold_ladder_c": [20, 60, 1]}))
        return d, audit.run(d, src)

    def test_range_verdicts_and_baselines(self):
        d, out = self.audit("a")
        low, high = out["intervals_c"]["rivaltwin_range"]
        best = out["best_twin"]
        self.assertAlmostEqual(best["model"]["internal_conductance"], 0.6)
        self.assertTrue(low <= best["core_peak_c"] <= high)
        self.assertGreater(high - low, 0.5)
        for t, v in out["decisions"].items():
            self.assertEqual(v["rivaltwin_range"], audit.verdict(low, high, float(t)))
            self.assertIn(v["best_twin"], ("safe", "exceeds"))
        order = [v["rivaltwin_range"] for v in out["decisions"].values()]
        self.assertEqual((order[0], order[-1]), ("exceeds", "safe"))
        self.assertIn("ambiguous", order)
        rows = (d / "core_envelope.csv").read_text().splitlines()
        self.assertEqual(len(rows), 881)
        self.assertAlmostEqual(max(float(r.split(",")[3]) for r in rows[1:]), best["core_peak_c"], 9)

    def test_measured_core_changes_nothing(self):
        a, _ = self.audit("a")
        b, _ = self.audit("b", core=11.1)
        for f in ("audit.json", "admissible_models.json", "core_envelope.csv"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())

    def test_too_few_models(self):
        _, out = self.audit("a", grid=dict(GRID, surface_fraction=[0.2], internal_conductance_w_per_k=[0.6]))
        self.assertEqual(out["verdict"], "INSUFFICIENT_CANDIDATES")

    def test_refuses_a_failed_source_run(self):
        with self.assertRaises(ValueError):
            self.audit("a", passed="SURFACE_MISFIT")

    def test_verdict_and_weighted_interval(self):
        self.assertEqual([audit.verdict(1, 2, t) for t in (3, 2, 1)], ["safe", "ambiguous", "exceeds"])
        self.assertEqual(audit.weighted_interval([3, 1, 2], [1, 1, 1]), [1, 3])
        self.assertEqual(audit.weighted_interval([1, 2, 3], [0, 1, 0]), [2, 2])
