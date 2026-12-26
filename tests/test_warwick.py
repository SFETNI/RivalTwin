import io
import json
import math
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from rivaltwin import fixed_screen, warwick
from rivaltwin.design import power, rescale, surface_capacity_from_total, total_capacity
from rivaltwin.mat5 import MatFile, Table
from rivaltwin.pilot import read_observations, replay
from rivaltwin.thermal import REFERENCE, rivals
from tests import matfixture as fx

PLANTED = 87.654321


def series(n=900):
    current = [4.0 if k % 60 < 30 else -2.0 for k in range(n)]
    state, surface = (25, 25), []
    for i in current:
        surface.append(state[1])
        state = REFERENCE.step(state, 0.035 * i * i, 25, 1)
    return [float(k) for k in range(n)], current, surface


def source(time=None, current=None, surface=None, core=PLANTED, headers=None, conditions=None,
           clock="duration", transpose=False, status=None, second_block=False, extra=None):
    t0, i0, s0 = series()
    t, i, s = time or t0, current or i0, surface or s0
    n = len(t)
    st = status or ["CHA" if x > 0 else "DCH" for x in i]
    blocks = 2 if second_block else 1
    ms = [[1000 * (x + 5) for x in t]] * 3 * blocks
    shape = (1, n) if transpose else (n, 1)

    def nest(item, objects=False):
        rows, k = [], 0
        for _ in range(3):
            row = []
            for _ in range(blocks):
                row.append(fx.reference(2 + k, 2) if objects else item)
                k += 1
            rows.append(fx.cells(row, (1, blocks)))
        return fx.cells(rows)

    columns = {
        "CellName": fx.labels(["XX3", "XX2", "XX1"]),
        "Condition": fx.labels(conditions or ["Instrume", "Instrume", "Pristine"]),
        "Sensor": fx.labels(["Thermocoup", "Thermocoup", "xxxxxxxxxx"]),
        "ProgTime": nest(None, True) if clock == "duration" else nest(fx.doubles(t)),
        "Status": nest(fx.cells([fx.text(x) for x in st])),
        "Current_A_": nest(fx.doubles(i)),
        "SurfTemp_C_": nest(fx.doubles(s, shape)),
        "CoreTemp_C_": nest(fx.doubles([core] * n)),
    }
    columns.update(extra or {})
    for old, new in (headers or {}).items():
        if new is None:
            del columns[old]
        else:
            columns[new] = columns.pop(old)
    return fx.table_file(columns, 3, ms if clock == "duration" else [])


class WarwickTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.count = 0

    def save(self, data):
        self.count += 1
        path = self.root / f"invented{self.count}.mat"
        path.write_bytes(data)
        return path

    def extract(self, seconds=3600.0, **kw):
        return warwick.extract(self.save(source(**kw)), seconds)

    def refuse(self, **kw):
        with self.assertRaises(warwick.AdapterError):
            self.extract(**kw)

    def test_layout_units_and_selection(self):
        t, i, s = series()
        rows, audit = self.extract()
        self.assertEqual(rows, list(zip(t, i, s)))
        self.assertEqual(audit["cell"], "XX2")
        self.assertEqual(audit["programme_time_at_start_s"], 5)
        self.assertEqual(audit["reserved_columns_not_decoded"], ["CoreTemp_C_"])
        self.assertNotIn("CoreTemp_C_", audit["columns_decoded"])

    def test_a_cell_can_be_named(self):
        """Each cell gets its own surface: 1 C warmer per row of the table, in the order XX3, XX2, XX1."""
        s = series()[2]
        per_cell = fx.cells([fx.cells([fx.doubles([v + k for v in s])], (1, 1)) for k in range(3)])
        self.save(source(extra={"SurfTemp_C_": per_cell}))
        path = next(self.root.glob("*.mat"))
        first = warwick._load(path, 0)
        self.assertEqual(warwick._load(path, 0, cell="XX2")[2:5], first[2:5])
        other = warwick._load(path, 0, cell="XX3")
        self.assertEqual(other[1], ["XX3"])
        self.assertEqual(list(other[4]), s)
        self.assertEqual(list(first[4]), [v + 1 for v in s])
        for name in ("XX1", "missing"):
            with self.assertRaises(warwick.AdapterError):
                warwick._load(path, 0, cell=name)

    def test_core_payload_is_never_decoded(self):
        good = source()
        planted = struct.pack("<d", PLANTED)
        self.assertGreater(good.count(planted), 100)
        mat = MatFile(good)
        table = Table(mat, mat.variables["Invented_dataTable"])
        core = table.headers.index("CoreTemp_C_")
        table._columns[core] = None
        self.assertEqual(table.headers.count("CoreTemp_C_"), 1)
        damaged = good.replace(planted, struct.pack("<d", math.nan))
        self.assertEqual(warwick.extract(self.save(good)), warwick.extract(self.save(damaged)))

    def test_core_changes_nothing_downstream(self):
        rule = self.root / "protocol.json"
        rule.write_text(json.dumps({"ambient_c": 25, "rmse_limit_c": 0.5, "capacity_sensitivity_j_per_k": [40, 50]}))
        outputs, digests = [], []
        for k, core in enumerate((PLANTED, 12.3456789)):
            src, run = self.save(source(core=core)), self.root / f"run{k}"
            run.mkdir()
            with redirect_stdout(io.StringIO()) as shown:
                warwick.main([str(src), str(run)])
                fixed_screen.main([str(run / "observables.csv"), str(run), "--protocol", str(rule)])
            outputs.append([(run / f).read_bytes() for f in ("observables.csv", "screen.json", "traces.csv")])
            digests.append(warwick.sha256(src))
            everything = shown.getvalue() + "".join(p.read_text(encoding="utf-8") for p in run.iterdir())
            self.assertNotIn(str(core)[:6], everything)
            self.assertNotIn(self.root.name, everything)
            self.assertNotIn(str(Path.home()), everything)
        self.assertEqual(*outputs)
        self.assertNotEqual(*digests)
        report = json.loads(outputs[0][1])
        self.assertEqual(report["verdict"], "CONDITIONAL_FAMILY")
        self.assertGreater(report["diagnostics"]["capacity_sensitivity"]["removed"], 0)
        self.assertEqual(len(report["diagnostics"]["candidate_rmse_c"]), len(report["screen"]["candidates"]))

    def test_outputs_are_never_overwritten(self):
        src = self.save(source())
        with redirect_stdout(io.StringIO()):
            warwick.main([str(src), str(self.root)])
        before = (self.root / "observables.csv").read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            warwick.main([str(src), str(self.root)])
        self.assertEqual(before, (self.root / "observables.csv").read_bytes())

    def test_missing_or_ambiguous_channels(self):
        self.refuse(headers={"SurfTemp_C_": None})
        self.refuse(headers={"SurfTemp_C_": "Temp_C_"})
        self.refuse(headers={"Current_A_": "Current_mA_"})
        self.refuse(extra={"SurfTemp2_C_": fx.doubles([1.0] * 3)})
        self.refuse(conditions=["Pristine"] * 3)

    def test_mixed_clocks(self):
        self.refuse(clock="plain")
        self.refuse(extra={"TimeTemp": fx.doubles([1.0] * 3)})

    def test_transposed_axis_and_length(self):
        self.refuse(transpose=True)
        self.refuse(status=["CHA"] * 5)

    def test_sign_unit_and_status(self):
        _, i, _ = series()
        self.refuse(current=[-x for x in i], status=["CHA" if x > 0 else "DCH" for x in i])
        self.refuse(current=[1000 * x for x in i])
        self.refuse(status=["???"] * len(i))

    def test_event_rows_are_dropped_whole(self):
        t, i, s = series()
        t2, i2, s2 = (x[:101] + [y] + x[101:] for x, y in ((t, 100.3), (i, i[100]), (s, 60.0)))
        rows, audit = self.extract(time=t2, current=i2, surface=s2)
        self.assertEqual(rows, list(zip(t, i, s)))
        self.assertEqual(audit["event_rows_dropped"], 1)
        t2[101] = 100.0
        rows, _ = self.extract(time=t2, current=i2, surface=s2)
        self.assertEqual(rows, list(zip(t, i, s)))

    def test_breaks_end_the_segment(self):
        t, _, s = series()
        cases = {
            "gap": dict(time=[x + (5 if x >= 300 else 0) for x in t]),
            "clock_reversal": dict(time=[x - (200 if x >= 300 else 0) for x in t]),
            "missing_value": dict(surface=s[:300] + [math.nan] + s[301:]),
        }
        for reason, change in cases.items():
            rows, audit = self.extract(**change)
            self.assertEqual((len(rows), audit["stopped_by"]), (300, reason))
        self.refuse(time=[x + (5 if x >= 10 else 0) for x in t])

    def test_continuation_block_is_not_joined(self):
        rows, audit = self.extract(second_block=True)
        self.assertEqual(len(rows), 900)
        self.assertEqual(audit["stopped_by"], "end_of_block")

    def test_duration_target(self):
        rows, audit = self.extract(seconds=600)
        self.assertEqual((rows[-1][0], audit["stopped_by"]), (600, "target_reached"))

    def test_damaged_files(self):
        good = source()
        for bad in (b"", b"not matlab" * 50, good[:len(good) // 2]):
            with self.assertRaises(warwick.AdapterError):
                warwick.extract(self.save(bad))


class DesignTests(unittest.TestCase):
    def test_heat_scale_changes_no_temperature(self):
        t, i, s = series(300)
        with tempfile.TemporaryDirectory(dir=".") as d:
            path = Path(d) / "x.csv"
            warwick.write_observables(list(zip(t, i, s)), path)
            obs = read_observations(path)
        model, r = rescale(REFERENCE, 0.035, 1.7)
        for a, b in zip(replay(REFERENCE, obs, 25, 0.035, 300), replay(model, obs, 25, r, 300)):
            self.assertAlmostEqual(a[0], b[0], 9)
            self.assertAlmostEqual(a[1], b[1], 9)

    def test_total_capacity_identifies_member_only_at_known_heat(self):
        for m in rivals(REFERENCE, range(4, 11)):
            self.assertAlmostEqual(surface_capacity_from_total(REFERENCE, total_capacity(m)), m.surface_capacity)
        family = list(rivals(REFERENCE, [4]))
        scaled, _ = rescale(family[1], 0.035, total_capacity(REFERENCE) / total_capacity(family[1]))
        self.assertAlmostEqual(total_capacity(scaled), total_capacity(REFERENCE))

    def test_ambient_step_survives_unknown_heat_scale(self):
        a, b = list(rivals(REFERENCE, [4]))
        b, _ = rescale(b, 1.0, total_capacity(a) / total_capacity(b))
        gap = a.step((25, 25), 0, 30, 60)[1] - b.step((25, 25), 0, 30, 60)[1]
        self.assertGreater(abs(gap), 0.2)

    def test_power_needs_no_temperature(self):
        t, i, _ = series(300)
        low, high = power(t, i, 0.02), power(t, i, 0.04)
        self.assertAlmostEqual(2 * low["largest_core_peak_spread_c"], high["largest_core_peak_spread_c"], 9)
