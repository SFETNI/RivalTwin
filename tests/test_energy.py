import contextlib
import io
import json
import unittest

from rivaltwin import audit, chargestate as cs, energy, warwick
from tests import matfixture as fx, test_chargestate as base
from tests.test_warwick import PLANTED, source

RESET = 1200
AXES = {"total_capacity_j_per_k": [50, 60], "surface_fraction": [0.2], "internal_conductance_w_per_k": [0.6],
        "external_conductance_w_per_k": [0.1, 0.12, 0.15, 0.18, 0.22]}


def volts():
    """Terminal voltage whose overpotential is exactly the invented resistance."""
    _, current, _, _ = base.cycles()
    z, out = 1.0, []
    for i in current:
        q = min(1.0, max(0.0, z))
        out.append(4.1 - 0.9 * q + base.resistance(q) * i)
        z -= i / 1200
    return out


def true_core_peak():
    _, current, _, _ = base.cycles()
    z, state, peak = 1.0, (24.0, 24.0), 0.0
    for k, i in enumerate(current[:2640]):
        if k >= 1760:
            peak = max(peak, state[0])
        state = base.CELL.step(state, base.resistance(min(1.0, max(0.0, z))) * i * i, 24.0, 1)
        z -= i / 1200
    return peak


class EnergyTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def prepare(self, name, core=PLANTED, voltage=None):
        t, i, s, st = base.cycles(reset=RESET)
        v = fx.doubles(voltage or volts())
        d = self.root / name
        d.mkdir()
        path = d / "invented.mat"
        path.write_bytes(source(time=t, current=i, surface=s, status=st, core=core,
                                extra={"Voltage_V_": fx.cells([fx.cells([v], (1, 1))] * 3)}))
        (d / "protocol.json").write_text(json.dumps(base.RULE))
        (d / "screen.json").write_text(json.dumps({"verdict": "CONDITIONAL_FAMILY"}))
        with contextlib.redirect_stdout(io.StringIO()):
            warwick.main([str(path), str(d), "--cycles", "3"])
            warwick.main([str(path), str(d), "--cycles", "3", "--voltage"])
        return d

    def test_balance_equals_the_true_heat(self):
        d = self.prepare("a")
        out = energy.run(d, d)
        t, i, _, _ = base.cycles()
        z, heat = 1.0, 0.0
        for k in range(1760, 2600):
            heat += base.resistance(min(1.0, max(0.0, z))) * i[k] ** 2
            z -= i[k] / 1200
        self.assertAlmostEqual(out["heat_j"] / heat, 1, 2)
        self.assertLess(abs(out["charge_imbalance_fraction"]), 0.01)
        *_, segments, cut = cs.load(d)
        terms = audit.cycle_heat_terms(segments, cut)
        self.assertAlmostEqual(sum(a * r for a, r in zip(terms[1:5], (0.02, 0.02, 0.035, 0.095))) / heat, 1, 2)

    def test_balance_picks_the_right_heat_scale(self):
        d = self.prepare("a")
        energy.run(d, d)
        run = self.root / "balanced"
        run.mkdir()
        (run / "protocol.json").write_text(json.dumps({"grid": AXES, "threshold_ladder_c": [30, 60, 1], "heat_tolerance": 0.05}))
        (run / "energy_balance.json").write_bytes((d / "energy_balance.json").read_bytes())
        out = audit.run(run, d)
        seen = {m["model"]["external_conductance"] for m in json.loads((run / "admissible_models.json").read_text())}
        self.assertIn(0.15, seen)
        self.assertFalse(seen & {0.1, 0.22})
        self.assertEqual(out["external_conductance_reaches_grid_end"], [False, False])
        self.assertAlmostEqual(out["best_twin"]["model"]["external_conductance"], 0.15)
        self.assertLess(*out["intervals_c"]["best_twin_ci95_independent_errors"])
        low, high = out["core_peak_if_chamber_c"]
        self.assertTrue(low <= true_core_peak() <= high)

    def test_core_changes_nothing_and_rows_match(self):
        a, b = self.prepare("a"), self.prepare("b", core=11.1)
        for d in (a, b):
            energy.run(d, d)
        for f in ("voltage_1.csv", "voltage_2.csv", "energy_balance.json"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())
        first = [r.split(",")[:2] for r in (a / "voltage_2.csv").read_text().splitlines()]
        second = [r.split(",")[:2] for r in (a / "observables_2.csv").read_text().splitlines()]
        self.assertEqual(first, second)

    def test_refusals(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.prepare("mv", voltage=[1000 * v for v in volts()])
        t = list(range(40))
        with self.assertRaises(ValueError):
            energy.closed_cycle(t, [2.0] * 20 + [-1.0] * 20, [3.7] * 40, 0, 39)
        lossless = energy.closed_cycle(t + [40], [2.0] * 20 + [-2.0] * 21, [3.7] * 41, 0, 40)
        self.assertAlmostEqual(lossless["heat_j"], 0, 9)
