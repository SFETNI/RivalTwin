"""Two-node model. Units are s, W, J/K, W/K and degrees Celsius."""

from dataclasses import dataclass, asdict
from math import exp, isfinite, sqrt


@dataclass(frozen=True)
class Model:
    core_capacity: float
    surface_capacity: float
    internal_conductance: float
    external_conductance: float

    def __post_init__(self):
        if not all(isfinite(x) and x > 0 for x in asdict(self).values()):
            raise ValueError("Thermal parameters must be finite and positive")

    def invariants(self):
        c, s = self.core_capacity, self.surface_capacity
        g, h = self.internal_conductance, self.external_conductance
        return c * s / g, c + s + c * h / g, h

    def transition(self, dt):
        """Exact 2x2 matrix exponential for one interval with constant inputs."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Invalid time step")
        c, s = self.core_capacity, self.surface_capacity
        g, h = self.internal_conductance, self.external_conductance
        a, b, d, e = -g / c, g / c, g / s, -(g + h) / s
        gap = sqrt((a - e) ** 2 + 4 * b * d)
        fast = (a + e - gap) / 2
        slow = (g * h / (c * s)) / fast
        ef = exp(fast * dt)
        factor = (exp(slow * dt) - ef) / gap
        return ef + (a - fast) * factor, b * factor, d * factor, ef + (e - fast) * factor

    def step(self, state, heat_w, ambient_c, dt):
        if not all(isfinite(x) for x in (*state, heat_w, ambient_c)):
            raise ValueError("Nonfinite state or forcing")
        return advance(self, self.transition(dt), state, heat_w, ambient_c)


def advance(model, matrix, state, heat, ambient):
    ss = ambient + heat / model.external_conductance
    cs = ss + heat / model.internal_conductance
    x, y = state[0] - cs, state[1] - ss
    a, b, d, e = matrix
    return cs + a * x + b * y, ss + d * x + e * y


def rivals(anchor, surface_capacities):
    """Preserve the complete heat-to-surface transfer function."""
    a, b, h = anchor.invariants()
    yield anchor
    seen = {anchor.surface_capacity}
    for s in surface_capacities:
        if not isfinite(s) or s <= 0:
            raise ValueError("Surface capacities must be finite and positive")
        if s in seen:
            continue
        seen.add(s)
        c = b - s - h * a / s
        if c > 0:
            yield Model(c, s, c * s / a, h)


def classify(low, high, threshold):
    if not all(isfinite(x) for x in (low, high, threshold)) or low > high:
        raise ValueError("Invalid temperature interval")
    if high < threshold:
        return "all_below"
    if low >= threshold:
        return "all_at_or_above"
    return "straddles_threshold"


REFERENCE = Model(40, 10, 1, 0.2)
SCENARIOS = {"unchanged": (3, 25), "double_heat": (6, 25), "ambient_plus_5": (3, 30)}


def synthetic():
    family = list(rivals(REFERENCE, range(4, 11)))
    results = {}
    for trial, (power, ambient) in SCENARIOS.items():
        end = []
        for model in family:
            state = model.step((25, 25), 3, 25, 570)
            core, surface = model.step(state, power, ambient, 30)
            end.append((core, surface, model))
        lo, hi = min(end, key=lambda x: x[0]), max(end, key=lambda x: x[0])
        gap = abs(hi[1] - lo[1])
        results[trial] = {
            "lower_core": {"model": asdict(lo[2]), "core_c": lo[0], "surface_c": lo[1]},
            "higher_core": {"model": asdict(hi[2]), "core_c": hi[0], "surface_c": hi[1]},
            "decision_at_600s": classify(lo[0], hi[0], 45),
            "surface_gap_c": gap,
            "disjoint_for_extremes": gap > 2 * 0.10,
        }
    return {"source": "synthetic", "n_models": len(family), "threshold_c": 45,
            "surface_error_bound_c": 0.10, "trials": results}
