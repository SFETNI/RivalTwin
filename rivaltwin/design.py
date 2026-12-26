"""What can a surface-only run reveal before any temperature is read?

Two questions that a screen at fixed ambient leaves open.

1. Scaling. Multiplying both capacities, both conductances and the heat by one
   factor changes no temperature at all. Surface data therefore leave two free
   directions (this scale and the choice of surface capacity), of which only the
   second changes the core.
2. Power. For a recorded current, how large could the rivals' core disagreement
   be, relative to what the surface sensor resolves? This needs current and the
   declared model bounds, never a measured temperature.
"""

from .pilot import Observations, anchors, bounded_family, replay
from .thermal import Model


def rescale(model, resistance, factor):
    """The heat-scale symmetry: same surface and same core for every input."""
    return (Model(*(factor * x for x in (model.core_capacity, model.surface_capacity,
                                         model.internal_conductance, model.external_conductance))),
            factor * resistance)


def total_capacity(model):
    return model.core_capacity + model.surface_capacity


def surface_capacity_from_total(anchor, total):
    """Within one fixed-heat family, total capacity fixes the member uniquely."""
    a, b, h = anchor.invariants()
    if total >= b:
        raise ValueError("Total capacity must be below the invariant B")
    return a * h / (b - total)


def power(time_s, current_a, resistance=0.03):
    """Prior-predictive spread per anchor, from current alone.

    Temperatures scale linearly with resistance, so other values follow by
    proportion. The later 40 percent matches the pilot's reporting interval.
    """
    n = len(time_s)
    blind = Observations(tuple(time_s), tuple(current_a), (25.0,) * n)
    cut, out = n * 3 // 5, []
    for anchor in anchors():
        rise, peaks = 0.0, []
        for model in bounded_family(anchor):
            trace = list(replay(model, blind, 25.0, resistance, n))
            if not peaks:
                rise = max(s for _, s in trace) - 25.0
            peaks.append(max(c for c, _ in trace[cut:]))
        out.append({"surface_rise_c": rise, "core_peak_spread_c": max(peaks) - min(peaks) if peaks else 0.0,
                    "candidates": len(peaks)})
    out.sort(key=lambda r: r["core_peak_spread_c"])
    return {"assumed_resistance_ohm": resistance, "anchors": len(out),
            "median_surface_rise_c": sorted(r["surface_rise_c"] for r in out)[len(out) // 2],
            "median_core_peak_spread_c": out[len(out) // 2]["core_peak_spread_c"],
            "largest_core_peak_spread_c": out[-1]["core_peak_spread_c"]}
