"""Conditional, surface-only screening of one continuous near-equilibrium run."""

import csv
from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite, sqrt, fsum
from pathlib import Path

from .thermal import Model, advance, classify, rivals


@dataclass(frozen=True)
class Observations:
    time_s: tuple
    current_a: tuple
    surface_c: tuple

    def __post_init__(self):
        t, i, s = self.time_s, self.current_a, self.surface_c
        if not (30 <= len(t) == len(i) == len(s) <= 50000):
            raise ValueError("Require one aligned segment with 30 to 50000 rows")
        if not all(isfinite(x) for col in (t, i, s) for x in col):
            raise ValueError("Missing or non-finite value")
        if not all(0.5 <= y - x <= 1.5 for x, y in zip(t, t[1:])):
            raise ValueError("Expected uninterrupted near-1 Hz ageing data")
        if max(map(abs, i)) > 20 or min(s) < -20 or max(s) > 80:
            raise ValueError("Outside the expected range, check units and mapping")


def read_observations(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, strict=True)
        if next(reader, None) != ["time_s", "current_a", "surface_c"]:
            raise ValueError("Only time_s,current_a,surface_c in that order are allowed")
        rows = []
        for n, row in enumerate(reader, 2):
            if len(row) != 3 or n > 50001:
                raise ValueError(f"Incorrect width or length at row {n}")
            try:
                rows.append(tuple(map(float, row)))
            except ValueError:
                raise ValueError(f"Invalid number at row {n}") from None
    if not rows:
        raise ValueError("Empty segment")
    return Observations(*zip(*rows))


def replay(model, obs, ambient, resistance, count):
    """Use left-held current and a nominal equilibrium initial condition."""
    matrix = {}
    state = (ambient, ambient)
    yield state
    for j in range(count - 1):
        dt = obs.time_s[j + 1] - obs.time_s[j]
        if dt not in matrix:
            matrix[dt] = model.transition(dt)
        state = advance(model, matrix[dt], state, resistance * obs.current_a[j] ** 2, ambient)
        yield state


def rmse(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Mismatched or empty measurements")
    return sqrt(fsum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def anchors():
    for total, frac, g, h in product((50, 65, 80), (0.1, 0.2), (0.3, 0.8, 1.0), (0.1, 0.2, 0.3)):
        yield Model(total * (1 - frac), total * frac, g, h)


def fit(obs, ambient, n):
    """At fixed thermal parameters the surface rise is linear in effective R."""
    best = None
    target = [x - ambient for x in obs.surface_c[:n]]
    for model in anchors():
        basis = [s - ambient for _, s in replay(model, obs, ambient, 1.0, n)]
        norm = fsum(x * x for x in basis)
        if norm < 1e-12:
            continue
        slope = fsum(x * y for x, y in zip(basis, target)) / norm
        resistance = min(0.10, max(0.005, slope))
        err = rmse([x * resistance for x in basis], target)
        if best is None or err < best[0]:
            best = (err, model, resistance)
    if best is None:
        raise ValueError("No useful current excitation in fitting interval")
    return best


def bounded_family(anchor):
    for model in rivals(anchor, range(4, 21)):
        total = model.surface_capacity + model.core_capacity
        if (45 <= total <= 95 and 25 <= model.core_capacity <= 85
                and 0.15 <= model.internal_conductance <= 2):
            yield model


def screen(obs, ambient, limit, threshold=None):
    if not isfinite(ambient) or not 15 <= ambient <= 35:
        raise ValueError("Ambient assumption outside the expected range")
    if not isfinite(limit) or limit <= 0:
        raise ValueError("Require a finite, positive RMSE limit")
    if threshold is not None and not isfinite(threshold):
        raise ValueError("Nonfinite threshold")
    n = len(obs.time_s)
    cut = n * 3 // 5
    error, anchor, resistance = fit(obs, ambient, cut)
    replayed = list(replay(anchor, obs, ambient, resistance, n))
    surface = [s for _, s in replayed]
    later = rmse(surface[cut:], obs.surface_c[cut:])
    result = {
        "mode": "surface_only_conditional_replay", "rows": n, "fit_rows": cut,
        "split_time_s": obs.time_s[cut], "initial_and_ambient_c": ambient,
        "initial_surface_offset_c": obs.surface_c[0] - ambient,
        "rmse_limit_c": limit, "fit_rmse_c": error, "later_rmse_c": later,
        "fit_bias_c": fsum(x-y for x, y in zip(surface[:cut], obs.surface_c[:cut]))/cut,
        "later_bias_c": fsum(x-y for x, y in zip(surface[cut:], obs.surface_c[cut:]))/(n-cut),
        "anchor": asdict(anchor), "resistance_ohm": resistance,
        "resistance_at_bound": resistance in (0.005, 0.10), "threshold_c": threshold,
    }
    if max(error, later) > limit:
        return dict(result, status="surface_misfit")
    candidates = []
    worst = 0.0
    for model in bounded_family(anchor):
        trace = list(replay(model, obs, ambient, resistance, n))
        gap = max(abs(p[1] - ref) for p, ref in zip(trace, surface))
        worst = max(worst, gap)
        if gap > 1e-7:
            raise ArithmeticError("Equivalent family lost surface agreement")
        peak = max(c for c, s in trace[cut:])
        candidates.append({"model": asdict(model), "later_core_peak_c": peak})
    if len(candidates) < 2:
        return dict(result, status="insufficient_candidates")
    candidates.sort(key=lambda r: r["later_core_peak_c"])
    low, high = (candidates[j]["later_core_peak_c"] for j in (0, -1))
    return dict(result, status="conditional_family", candidates=candidates,
                max_surface_gap_c=worst, later_peak_range_c=[low, high],
                decision=classify(low, high, threshold) if threshold is not None else "not_requested")
