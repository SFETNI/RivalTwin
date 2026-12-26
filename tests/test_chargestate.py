import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from rivaltwin import chargestate as cs
from rivaltwin import warwick
from rivaltwin.thermal import Model
from tests.test_warwick import PLANTED, source

CELL = Model(48, 12, 0.6, 0.15)
GRIDS = {"wide": lambda: [Model(40, 10, 0.8, 0.3), CELL, Model(63, 7, 1.0, 0.1)]}
RULE = {"nominal_c": 25, "level_bounds_c": [23.5, 26.5], "resistance_bounds_ohm": [0.005, 0.2], "rmse_limit_c": 0.1,
        "start_surface_halfwidth_c": 0.5, "start_core_offset_bounds_c": [-2, 5]}
PHASES = [("CHA", 2.0, 600), ("DCH", -5.0, 240), ("PAU", 0.0, 40)]


def resistance(z):
    return 0.02 + (0.0 if z < 0.5 else (z - 0.5) * 0.05 if z < 0.8 else 0.015 + (z - 0.8) * 0.3)


def cycles(n=3, level=24.0, reset=None):
    status, current = [], []
    for name, i, k in PHASES * n + [("CHA", 2.0, 20)]:
        status += [name] * k
        current += [i] * k
    z, state, surface = 1.0, (level, level), []
    for name, i in zip(status, current):
        surface.append(state[1])
        state = CELL.step(state, resistance(min(1.0, max(0.0, z))) * i * i, level, 1)
        z -= i / 1200
    time = [float(k) - (30 if reset and k >= reset else 0) for k in range(len(status))]
    return time, current, surface, status


class ChargeStateTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def prepare(self, name, core=PLANTED, edit=None, reset=1200):
        t, i, s, st = cycles(reset=reset)
        s = edit(s) if edit else s
        d = self.root / name
        d.mkdir()
        (d / "invented.mat").write_bytes(source(time=t, current=i, surface=s, status=st, core=core))
        (d / "protocol.json").write_text(json.dumps(RULE))
        with contextlib.redirect_stdout(io.StringIO()):
            warwick.main([str(d / "invented.mat"), str(d), "--cycles", "3"])
        return d

    def test_recovers_law_across_a_strict_reset(self):
        d = self.prepare("a")
        out = cs.run(d, grids=GRIDS)
        good, simple = out["results"]["charge_state/wide"], out["results"]["constant/wide"]
        self.assertEqual((out["segments"], out["fit_rows"], out["test_rows"]), (2, 1760, 880))
        self.assertEqual((good["status"], simple["status"]), ("conditional_family", "surface_misfit"))
        self.assertLess(good["test_rmse_c"], 1e-6)
        for k, r in enumerate((0.02, 0.02, 0.035, 0.095)):
            self.assertAlmostEqual(good["parameters"][f"r{k}"], r, 5)
        self.assertNotIn("test_core_peak_c", simple)
        peaks = good["test_core_peak_c"]
        self.assertLess(*peaks["rivals_only"])
        self.assertTrue(peaks["rivals_only"][0] <= peaks["selected_model"] <= peaks["rivals_only"][1])

    def test_core_and_test_cycle_cannot_change_the_fit(self):
        a = self.prepare("a")
        b = self.prepare("b", core=11.1)
        c = self.prepare("c", edit=lambda s: [v + (2 if k >= 1760 else 0) for k, v in enumerate(s)])
        first, _, third = (cs.run(d, grids=GRIDS) for d in (a, b, c))
        for f in ("observables_1.csv", "observables_2.csv", "screen.json", "surface_predictions.csv"):
            self.assertEqual((a / f).read_bytes(), (b / f).read_bytes())
        for key, r in first["results"].items():
            self.assertEqual(r["parameters"], third["results"][key]["parameters"])
            self.assertEqual(r["model"], third["results"][key]["model"])
        self.assertEqual(third["verdict"], "SURFACE_MISFIT")

    def test_segments_never_cross_a_reset(self):
        t, i, s, st = cycles(reset=1200)
        path = self.root / "x.mat"
        path.write_bytes(source(time=t, current=i, surface=s, status=st))
        parts = warwick.extract_segments(path, 3)
        self.assertEqual([len(r) for r, _ in parts], [1200, 1440])
        self.assertEqual([r[0][0] for r, _ in parts], [0, 0])
        self.assertEqual([a["clock_reversals_bridged"] for _, a in parts], [0, 0])
        self.assertEqual(parts[1][0][0][1:], (i[1200], s[1200]))
        with self.assertRaises(warwick.AdapterError):
            warwick.extract_segments(path, 3, bridge=True)
        path.write_bytes(source(time=[v + (9 if k > 1300 else 0) for k, v in enumerate(t)], current=i, surface=s, status=st))
        with self.assertRaises(warwick.AdapterError):
            warwick.extract_segments(path, 3)

    def test_depth_counts_current(self):
        t, i, _, _ = cycles()
        phases = [[0, "CHA"], [600, "DCH"], [840, "PAU"], [880, "CHA"], [1480, "DCH"], [1720, "PAU"], [1760, "CHA"]]
        reference = cs.discharge_charge(t, i, phases)
        self.assertAlmostEqual(reference, 1200)
        z = cs.depth(t, i, phases, reference)
        for k, value in ((0, 1), (300, 0.5), (600, 0), (720, 0.5), (850, 1), (1180, 0.5), (1480, 0)):
            self.assertAlmostEqual(z[k], value, 9)
        late = cs.depth(t[1180:], i[1180:], [[0, "CHA"], [300, "DCH"], [540, "PAU"], [580, "CHA"]], reference)
        self.assertAlmostEqual(late[0], 0.5, 9)
        for w in zip(*cs.hats(z)):
            self.assertAlmostEqual(sum(w), 1)

    def test_partner_start_keeps_the_surface(self):
        t = list(range(400))
        q = [0.5] * 400
        a, b, h = CELL.invariants()
        rival = Model(b - 6 - a * h / 6, 6, (b - 6 - a * h / 6) * 6 / a, h)
        core = cs.partner_start(CELL, rival, 0.0, 3.0, 4.0)
        one, two = cs.respond(CELL, t, q, (4.0, 3.0)), cs.respond(rival, t, q, (core, 3.0))
        self.assertLess(max(abs(x - y) for x, y in zip(one[0], two[0])), 1e-9)
        self.assertGreater(max(abs(x - y) for x, y in zip(one[1], two[1])), 0.1)

    def test_bounded_solver_against_projected_descent(self):
        rng = random.Random(4)
        for _ in range(30):
            rows = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(12)]
            y = [rng.gauss(0, 2) for _ in range(12)]
            g = [[sum(r[a] * r[b] for r in rows) for b in range(4)] for a in range(4)]
            f = [sum(r[a] * v for r, v in zip(rows, y)) for a in range(4)]
            lim = [(-0.3, 0.2)] * 4
            x, _ = cs.bounded(g, f, lim)
            z = [0.0] * 4
            for _ in range(3000):
                for k in range(4):
                    step = (f[k] - sum(g[k][b] * z[b] for b in range(4))) / g[k][k]
                    z[k] = min(0.2, max(-0.3, z[k] + step))
            for p, q in zip(x, z):
                self.assertAlmostEqual(p, q, 7)

    def test_copy_baseline_is_exact_for_a_repeating_cycle(self):
        d, rule, audit, segments, cut = cs.load(self.prepare("a", reset=None, edit=lambda s: s[880:1760] * 3 + s[:20]))
        copy = cs.copy_baseline(segments, [a["programme_time_at_start_s"] for a in audit], cut)
        self.assertEqual(copy, list(segments[-1].surface[cut:]))
