import contextlib
import csv
import io
import json
import unittest

from rivaltwin import audit, gate
from rivaltwin.claim import CANNOT_DETECT, CHECKS, UNCHECKED
from rivaltwin.gate import Record
from tests import test_chargestate as base

RULE = {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "min_new_share": 0.25,
        "cooling_candidates": [1.4, 1.6, 1.8, 2, 2.2, 2.5], "earlier_cooling": [2]}


def line(name, plan, dt=10.0, base_c=25.0):
    """Invented record whose surface simply follows the squared current."""
    i = [a for a, n in plan for _ in range(n)]
    return Record(name, [dt * k for k in range(len(i))], i, [base_c + a * a / 10 for a in i])


CYCLE = line("cycle", [(0.0, 20), (-5.0, 40), (0.0, 20), (2.0, 60), (0.0, 20)])
FRESH = line("fresh", [(0.0, 20), (-8.0, 40), (0.0, 20), (4.0, 60), (0.0, 20)])


def twin(slope=0.0):
    return lambda r, h: ([25 + i * i / 10 + slope * (h - 2) + 1e-3 * h for i in r.current], [40 + h] * len(r.times))


def family(slope=0.0, biases=(-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3)):
    """Refitted rivals: a surface bias b that the records limit to 0.25, and a hidden state 10 b higher."""
    def one(b):
        def predict(r, h):
            s, c = twin(slope)(r, h)
            return [v + b for v in s], [v + 10 * b for v in c]
        return predict, [2]
    return [one(b) for b in biases]


class GateTests(unittest.TestCase):
    setUp = base.ChargeStateTests.setUp

    def test_demo_allows_only_the_informative_new_test(self):
        cases = gate.demo()["cases"]
        good, single, rest, repeat = cases.values()
        self.assertEqual([c["claim"] for c in cases.values()], ["ALLOWED", "BLOCKED", "BLOCKED", "BLOCKED"])
        self.assertEqual(single["blocked_by"], ["rival_models"])
        self.assertIn("cooling_may_change", rest["blocked_by"])
        self.assertIn("new_programme", repeat["blocked_by"])
        self.assertIn("hidden_peak_range_c", good)
        for c in (single, rest, repeat):
            self.assertNotIn("hidden", json.dumps(c))
            self.assertEqual(c["cannot_detect"], list(CANNOT_DETECT))

    def test_one_model_is_refused_however_it_is_supplied(self):
        one = family(biases=(0,))
        for models in (twin(), one, one * 5):
            out = gate.check(models, [CYCLE], FRESH, 80, RULE)
            self.assertEqual((out["claim"], out["blocked_by"]), ("BLOCKED", ["rival_models"]))
            self.assertNotIn("hidden", json.dumps(out))

    def test_range_covers_all_fitting_rivals_and_no_others(self):
        out = gate.check(family(), [CYCLE], FRESH, 80, RULE)
        self.assertEqual((out["claim"], out["models_in_range"]), ("ALLOWED", 5))
        low, high = out["hidden_peak_range_c"]
        self.assertAlmostEqual(low, 40 - 2 + 1.4)
        self.assertAlmostEqual(high, 40 + 2 + 2.5)

    def test_the_data_must_end_the_range(self):
        for biases, side in (((-0.3, -0.1, 0, 0.1), "hot"), ((-0.2, 0, 0.2, 0.26), "cool"), ((-0.3, -0.01, 0, 9), "hot")):
            row = gate.check(family(biases=biases), [CYCLE], FRESH, 80, RULE)["checks"]["rival_models"]
            self.assertEqual(row["status"], "unresolved")
            self.assertIn(side, row["reason"])

    def test_a_declared_physical_limit_may_end_the_range_but_is_named(self):
        some = family(biases=(-0.3, -0.1, 0, 0.1))
        out = gate.check(some, [CYCLE], FRESH, 80, {**RULE, "known_limits": "conductivity sheet"})
        self.assertEqual(out["claim"], "ALLOWED")
        self.assertIn("conductivity sheet", out["checks"]["rival_models"]["reason"])
        full = gate.check(family(), [CYCLE], FRESH, 80, {**RULE, "known_limits": "conductivity sheet"})
        self.assertEqual(full["checks"]["rival_models"]["reason"], "")

    def test_nothing_fits_the_earlier_records(self):
        out = gate.check(family(biases=(0.3, 0.4)), [CYCLE], FRESH, 80, RULE)
        self.assertEqual(out["checks"]["rival_models"]["status"], "fail")
        self.assertIn("rival_models", out["blocked_by"])

    def test_repeat_is_blocked_even_with_a_perfect_twin(self):
        again = Record("again", CYCLE.times, CYCLE.current, CYCLE.surface)
        out = gate.check(twin(), [CYCLE], again, 80, RULE)
        self.assertEqual(out["checks"]["new_programme"]["new_share"], 0)
        self.assertEqual(out["checks"]["surface_limit"]["status"], "pass")
        self.assertEqual(out["blocked_by"], ["rival_models", "new_programme", "beats_copy"])

    def test_longer_steps_are_still_a_repeat(self):
        slow = line("slow", [(0.0, 30), (-5.05, 55), (0.0, 25), (2.0, 90), (0.0, 25)])
        self.assertEqual(gate.novelty(slow, 30, [CYCLE], 5.05), 0)
        self.assertGreater(gate.novelty(FRESH, 20, [CYCLE], 8), 0.6)

    def test_cooling_that_calibration_cannot_exclude_must_also_pass(self):
        flat = lambda r, h: ([25 + i * i / 10 + (5 * (h - 2) if i > 3 else 0) + 1e-3 * h for i in r.current], [40 + h] * len(r.times))
        out = gate.check(flat, [CYCLE], FRESH, 80, RULE)
        self.assertEqual(out["checks"]["cooling_may_change"]["allowed_by_calibration"], RULE["cooling_candidates"])
        self.assertEqual(out["checks"]["cooling_may_change"]["status"], "unresolved")
        self.assertEqual(out["checks"]["cooling_may_change"]["of_those_within_limit"], [2])
        pinned = gate.check(family(1.2, (-0.06, -0.005, 0, 0.005, 0.06)), [CYCLE], FRESH, 80, {**RULE, "fit_limit_c": 0.05})
        self.assertEqual(pinned["claim"], "ALLOWED")
        self.assertAlmostEqual(pinned["hidden_peak_range_c"][0], 41.75)
        self.assertAlmostEqual(pinned["hidden_peak_range_c"][1], 42.25)

    def test_twin_never_sees_scored_readings(self):
        def peek(r, h):
            self.assertTrue(r.name == "cycle" or all(v is None for v in r.surface[80:]) and None not in r.surface[:80])
            return twin()(r, h)
        gate.check(peek, [CYCLE], FRESH, 80, RULE)

    def test_refusals(self):
        good = twin()
        cases = [(good, [CYCLE], FRESH, 0, RULE), (good, [], FRESH, 80, RULE), (lambda r, h: ([25.0] * len(r.times),) * 2, [CYCLE], FRESH, 80, RULE),
                 (lambda r, h: ([25.0], [25.0]), [CYCLE], FRESH, 80, RULE), (good, [CYCLE], FRESH, 80, {**RULE, "min_new_share": 0}),
                 (good, [CYCLE], FRESH, 80, {**RULE, "cooling_candidates": [1.4, 2, 2.6]}), (good, [CYCLE], FRESH, 80, {**RULE, "earlier_cooling": [2, 2.4]}),
                 (good, [CYCLE], FRESH, 80, {**RULE, "calibration_limit_c": 0.1}), (good, [CYCLE], FRESH, 80, {**RULE, "fit_limit_c": 0.6}),
                 ([], [CYCLE], FRESH, 80, RULE), ([(good, [2, 2])], [CYCLE], FRESH, 80, RULE)]
        for c in cases:
            with self.assertRaises(ValueError):
                gate.check(*c)
        with self.assertRaises(ValueError):
            Record("x", [0, 1, 1], [0, 0, 0], [1, 1, 1])

    def test_missing_scored_readings_cannot_pass(self):
        holes = Record("holes", FRESH.times, FRESH.current, FRESH.surface[:100] + [None] * 60)
        self.assertIn("surface_limit", gate.check(twin(), [CYCLE], holes, 80, RULE)["blocked_by"])

    def test_run_folder_and_command_line(self):
        d = self.root / "run"
        d.mkdir()
        t, i, s, _ = base.cycles(1)
        for name in ("a.csv", "b.csv"):
            with (d / name).open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(("time_s", "current_a", "surface_c", "depth"))
                w.writerows(zip(t, i, s, [0.5] * len(t)))
        spec = {"earlier": [{"name": "a", "file": "a.csv"}], "test": {"name": "b", "file": "b.csv", "scored_from_s": 600},
                "rivals": [{"earlier_cooling": [0.15], "core_capacity": 48, "surface_capacity": 12, "internal_conductance": 0.6, "resistances": [0.02, 0.02, 0.03, 0.09], "level_bounds": [23.5, 26.5]}],
                "rule": {**RULE, "cooling_candidates": [0.15 * 1.1 ** k for k in range(-3, 4)], "earlier_cooling": [0.15]}}
        (d / "gate.json").write_text(json.dumps(spec))
        with contextlib.redirect_stdout(io.StringIO()) as text:
            gate.main([str(d)])
        said = json.loads(text.getvalue())
        self.assertEqual((said["claim"], said["cannot_detect"]), ("BLOCKED", list(CANNOT_DETECT)))
        self.assertIn("new_programme", json.loads((d / "claim.json").read_text())["blocked_by"])
        with self.assertRaises(FileExistsError):
            gate.run(d)
        spec["test"]["file"] = "../b.csv"
        (self.root / "other").mkdir()
        (self.root / "other" / "gate.json").write_text(json.dumps(spec))
        with self.assertRaises(ValueError):
            gate.run(self.root / "other")

    def test_every_core_range_carries_the_withheld_mark(self):
        from rivaltwin import chargestate, heatlaws, rpt, shared
        self.assertEqual(UNCHECKED["needs"], list(CHECKS))
        for module in (audit, chargestate, heatlaws, rpt, shared):
            self.assertIs(module.UNCHECKED, UNCHECKED)
        d = base.ChargeStateTests.prepare(self, "a")
        out = chargestate.run(d, grids=base.GRIDS)
        for r in out["results"].values():
            self.assertEqual("test_core_peak_c" in r, r.get("claim") == UNCHECKED)


if __name__ == "__main__":
    unittest.main()
