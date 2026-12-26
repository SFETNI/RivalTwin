import json
import math
import tempfile
import unittest
from pathlib import Path

from rivaltwin import rpt, warwick
from rivaltwin.thermal import Model
from tests import matfixture as fx, test_chargestate as base

CELL = Model(48, 12, 0.6, 0.15)
PLAN = [(3, 0.0, 300), (1, -1.7, 60), (3, 0.0, 200), (1, 1.7, 300), (2, 0.5, 60), (3, 0.0, 200), (1, -5.0, 240),
        (3, 0.0, 600), (1, 1.7, 700), (2, 0.4, 60), (3, 0.0, 300), (1, -10.0, 30), (3, 0.0, 300), (1, -2.5, 30), (3, 0.0, 300)]
OFFSET = 1234


def programme(level=24.6, law=base.resistance):
    kinds, current = zip(*((k, i) for k, i, n in PLAN for _ in range(n)))
    rows = [(float(k), i, c) for k, (c, i) in enumerate(zip(kinds, current))]
    z = rpt.depth(rows, 1200)
    state, surface = (level, level), []
    for (_, i, _), q in zip(rows, z):
        surface.append(state[1])
        state = CELL.step(state, law(q) * i * i, level, 1)
    log = [level] * (OFFSET * 10)
    for a, b in zip(surface, surface[1:]):
        log += [a + (b - a) * k / 10 for k in range(10)]
    return rows, log + [surface[-1]] * 4000


def table(rows, log, core=87.654321, scale=1000, **change):
    n = len(log)
    nest = lambda item: fx.cells([fx.cells([item], (1, 1))] * 3)
    columns = {"CellName": fx.reference(3, 3), "Condition": fx.reference(4, 3), "Sensor": fx.reference(5, 3),
               "Status": nest(fx.doubles([r[2] for r in rows])), "ProgTime": nest(fx.doubles([r[0] for r in rows])),
               "Current": nest(fx.doubles([scale * r[1] for r in rows])), "TimeTemp": nest(fx.reference(2, 2)),
               "SurfTemp_C_": nest(fx.doubles(log)), "CoreTemp_C_": nest(fx.doubles([core] * n))}
    columns.update(change)
    return fx.table_file(columns, 3, [[100.0 * k for k in range(n)]], [
        (["XX1", "XX2", "XX3"], [1, 2, 3]), (["Instrume", "Pristine"], [2, 1, 1]), (["Thermocoup", "xxxx"], [2, 1, 1])])


class RptTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def frozen(self):
        d = self.root / "source"
        if d.exists():
            return d
        d = base.ChargeStateTests.prepare(self, "source")
        good = {"model": dict(core_capacity=48, surface_capacity=12, internal_conductance=0.6, external_conductance=0.15),
                "x": [24.0, 0.02, 0.02, 0.035, 0.095, 24.0, 0.0], "core_peak_c": 40.0}
        hot = {**good, "x": [24.0, 0.2, 0.2, 0.2, 0.2, 24.0, 0.0], "core_peak_c": 60.0}
        rival = {**good, "x": [24.5] + good["x"][1:], "core_peak_c": 41.0}
        (d / "audit.json").write_text(json.dumps({"best_twin": good, "intervals_c": {"rivaltwin_range": [40, 60]}}))
        (d / "admissible_models.json").write_text(json.dumps([good, hot, rival]))
        return d

    def replay(self, name, law=base.resistance, core=87.654321, processes=1, edit=None):
        src = self.frozen()
        d = self.root / name
        d.mkdir()
        rows, log = programme(law=law)
        path = d / "invented.mat"
        path.write_bytes(table(rows, edit(log) if edit else log, core))
        (d / "protocol.json").write_text(json.dumps({"level_bounds_c": [23.5, 26.5], "rmse_limit_c": 0.2, "threshold_ladder_c": [30, 60, 1]}))
        rpt.write(d, path, "XX2")
        return d, rpt.run(d, src, src, processes)

    def test_finds_offset_and_passes_the_true_model(self):
        _, out = self.replay("a")
        twin = out["best_twin"]
        self.assertEqual(out["verdict"], "GENERALIZES")
        self.assertEqual(twin["offset_s"], OFFSET)
        self.assertAlmostEqual(twin["level_c"], 24.6, 2)
        self.assertLess(twin["test_rmse_c"], 0.01)
        self.assertEqual((out["fits_tested"], out["fits_passing"]), (3, 2))
        self.assertEqual(out["range_after_c"], [40.0, 41.5])
        self.assertEqual(out["decisions"]["41"], "ambiguous")

    def test_wrong_heat_law_fails_and_gives_no_range(self):
        _, out = self.replay("a", law=lambda z: 3 * base.resistance(z))
        self.assertEqual(out["verdict"], "DOES_NOT_GENERALIZE")
        self.assertNotIn("range_after_c", out)

    def test_core_and_workers_change_nothing(self):
        a, _ = self.replay("a")
        b, _ = self.replay("b", core=11.1, processes=2)
        for f in ("rpt_cycler.csv", "rpt_surface.csv", "rpt.json", "rpt_fits.json", "rpt_best_twin.csv"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())

    def test_flat_log_has_no_offset(self):
        with self.assertRaises(warwick.AdapterError):
            self.replay("a", edit=lambda log: [24.6] * len(log))

    def test_refusals(self):
        rows, log = programme()
        nest = lambda item: fx.cells([fx.cells([item], (1, 1))] * 3)
        path = self.root / "x.mat"
        cases = [dict(scale=1), dict(SurfTemp2=nest(fx.doubles(log))), dict(SurfTemp_C_=nest(fx.doubles(log[:-1]))),
                 dict(TimeTemp=nest(fx.doubles([0.1 * k for k in range(len(log))]))),
                 dict(ProgTime=nest(fx.doubles([r[0] + (9 if k > 500 else 0) for k, r in enumerate(rows)])))]
        for c in cases:
            path.write_bytes(table(rows, log, **c))
            with self.assertRaises(warwick.AdapterError):
                rpt.extract(path, "XX2")
        path.write_bytes(table(rows, log))
        for cell in ("XX1", "XX9"):
            with self.assertRaises(warwick.AdapterError):
                rpt.extract(path, cell)
        with self.assertRaises(warwick.AdapterError):
            rpt.main_discharge(rows, 5000)

    def test_heat_integral_is_preserved_at_any_rate(self):
        fast = [(k / 10, -10.0 if k % 7 < 3 else 0.0, 1) for k in range(400)] + [(40.0 + k, 1.0, 2) for k in range(5)]
        keep, times, heat = rpt.prepare(fast, 1200)
        total = sum(sum(h[k] for h in heat) * (b - a) for k, (a, b) in enumerate(zip(times, times[1:])))
        true = sum(a[1] ** 2 * (b[0] - a[0]) for a, b in zip(fast[:keep[-1]], fast[1:]))
        self.assertAlmostEqual(total, true, 6)
