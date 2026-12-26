import math
import unittest

from rivaltwin.thermal import REFERENCE, Model, classify, rivals, synthetic


class ThermalTests(unittest.TestCase):
    def test_reference_values(self):
        r = synthetic()
        self.assertEqual(r["n_models"], 7)
        base = r["trials"]["unchanged"]
        self.assertEqual(base["decision_at_600s"], "straddles_threshold")
        self.assertAlmostEqual(base["lower_core"]["core_c"], 40.85074736, 7)
        self.assertAlmostEqual(base["higher_core"]["core_c"], 45.96933853, 7)
        self.assertAlmostEqual(base["higher_core"]["surface_c"], 38.15460258, 7)
        self.assertAlmostEqual(base["surface_gap_c"], 0, 10)

    def test_two_interventions(self):
        r = synthetic()["trials"]
        self.assertFalse(r["double_heat"]["disjoint_for_extremes"])
        self.assertTrue(r["ambient_plus_5"]["disjoint_for_extremes"])
        self.assertAlmostEqual(r["ambient_plus_5"]["surface_gap_c"], 0.96248518, 7)

    def test_entire_history_with_irregular_steps(self):
        family = list(rivals(REFERENCE, range(4, 11)))
        states = [(25, 25)] * len(family)
        for k in range(240):
            q, step = 2 + math.sin(k / 13), 0.1 + (k % 17) / 5
            states = [m.step(x, q, 25, step) for m, x in zip(family, states)]
            self.assertLess(max(abs(s - states[0][1]) for c, s in states), 1e-10)
        self.assertGreater(abs(states[0][0] - states[1][0]), 0.1)

    def test_invariants_and_duplicate_removal(self):
        models = list(rivals(REFERENCE, [4, 4, 10, 1000]))
        self.assertEqual(len(models), 2)
        for m in models:
            for a, b in zip(m.invariants(), (400, 58, 0.2)):
                self.assertAlmostEqual(a, b)

    def test_invalid_inputs(self):
        for v in (0, -0.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                Model(3, v, 4, 5)
            with self.assertRaises(ValueError):
                REFERENCE.step((25, 25), 1, 25, v)
        with self.assertRaises(ValueError):
            REFERENCE.step((25, 25), math.nan, 25, 1)

    def test_steady_state_and_semigroup(self):
        self.assertEqual(REFERENCE.step((25, 25), 0, 25, 700), (25, 25))
        self.assertEqual(REFERENCE.step((43, 40), 3, 25, 200), (43, 40))
        state = REFERENCE.step((22, 24), 1, 29, 98)
        two = REFERENCE.step(state, 1, 29, 132)
        one = REFERENCE.step((22, 24), 1, 29, 230)
        for x, y in zip(one, two):
            self.assertAlmostEqual(x, y, 11)

    def test_threshold_convention(self):
        self.assertEqual(classify(1, 2, 2), "straddles_threshold")
        self.assertEqual(classify(1, 2, 1), "all_at_or_above")
        self.assertEqual(classify(1, 2, 3), "all_below")
