"""Surface-only screen with a declared uncertainty on the reference temperature.

The screen in pilot.py fixes ambient and starting temperature at a nominal value.
Here one constant level replaces it. The level is fitted with the heat
coefficient inside bounds declared beforehand. Everything else, including the
grid, the rival family and the no-refit rule, comes from pilot.py unchanged.

A fitted level has two readings that surface data cannot separate: the chamber
really was there, or the surface sensor is offset. Core peaks are given for both.
"""

import argparse
import csv
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path
import platform

from .design import power
from .fixed_screen import _dump
from .pilot import anchors, bounded_family, read_observations, replay, rmse
from .warwick import sha256

R_BOUNDS = (0.005, 0.10)


def _clip(x, bounds):
    return min(bounds[1], max(bounds[0], x))


def _slope(basis, target, level):
    """Bounded least-squares heat coefficient at one fixed level."""
    return _clip(fsum(b * (y - level) for b, y in zip(basis, target)) / fsum(b * b for b in basis), R_BOUNDS)


def solve(basis, target, levels):
    """Exact bounded least squares for level + coefficient * basis."""
    n = len(target)
    mb, my = fsum(basis) / n, fsum(target) / n
    var = fsum((b - mb) ** 2 for b in basis)
    if var < 1e-12:
        raise ValueError("No useful current excitation in fitting interval")
    r = fsum((b - mb) * (y - my) for b, y in zip(basis, target)) / var
    level = my - r * mb
    options = [(level, r)]
    if not (levels[0] <= level <= levels[1] and R_BOUNDS[0] <= r <= R_BOUNDS[1]):
        options = [(x, _slope(basis, target, x)) for x in levels]
        options += [(_clip(my - x * mb, levels), x) for x in R_BOUNDS]
    return min((rmse([a + x * b for b in basis], target), a, x) for a, x in options)


def unit_rises(obs):
    """Surface rise per ohm for each grid anchor. Independent of any temperature."""
    n = len(obs.time_s)
    return [(m, [s for _, s in replay(m, obs, 0.0, 1.0, n)]) for m in anchors()]


def screen_with_reference(obs, units, cut, levels, limit, nominal):
    y, n = obs.surface_c, len(obs.surface_c)
    fits = [(*solve(basis[:cut], y[:cut], levels), k) for k, (_, basis) in enumerate(units)]
    error, level, r, best = min(fits, key=lambda f: f[0])
    anchor, basis = units[best]
    pred = [level + r * b for b in basis]
    err = [p - s for p, s in zip(pred, y)]
    later = rmse(pred[cut:], y[cut:])
    near = [f for f in fits if f[0] <= error + 0.05]
    later_near = [rmse([a + x * b for b in units[k][1][cut:]], y[cut:]) for _, a, x, k in near]
    result = {
        "rows": n, "fit_rows": cut, "split_time_s": obs.time_s[cut], "rmse_limit_c": limit,
        "level_bounds_c": list(levels), "level_c": level, "level_at_bound": level in levels,
        "resistance_ohm": r, "resistance_at_bound": r in R_BOUNDS, "anchor": asdict(anchor),
        "fit_rmse_c": error, "later_rmse_c": later,
        "fit_bias_c": fsum(err[:cut]) / cut, "later_bias_c": fsum(err[cut:]) / (n - cut),
        "fit_max_abs_error_c": max(map(abs, err[:cut])), "later_max_abs_error_c": max(map(abs, err[cut:])),
        "persistence_later_rmse_c": rmse([y[cut - 1]] * (n - cut), y[cut:]),
        "anchors_within_0.05_of_best_fit": len(near), "later_rmse_range_near_best_c": [min(later_near), max(later_near)],
        "status": "surface_misfit" if max(error, later) > limit else "conditional_family",
    }
    return result, pred


def family_range(obs, result, unit, cut, levels, limit, nominal):
    """Later core-peak range over rivals and over every admissible level."""
    from .thermal import Model
    y, n = obs.surface_c, len(obs.surface_c)
    peaks, worst = [], 0.0
    for m in bounded_family(Model(**result["anchor"])):
        trace = list(replay(m, obs, 0.0, 1.0, n))
        worst = max(worst, max(abs(s - b) for (_, s), b in zip(trace, unit)))
        peaks.append((max(c for c, _ in trace[cut:]), asdict(m)))
    if worst * R_BOUNDS[1] > 1e-7:
        raise ArithmeticError("Equivalent family lost surface agreement")
    if len(peaks) < 2:
        return dict(result, status="insufficient_candidates")
    grid = [levels[0] + 0.1 * k for k in range(round((levels[1] - levels[0]) / 0.1) + 1)] + [result["level_c"]]
    allowed = []
    for a in grid:
        x = _slope(unit[:cut], y[:cut], a)
        p = [a + x * b for b in unit]
        if max(rmse(p[:cut], y[:cut]), rmse(p[cut:], y[cut:])) <= limit:
            allowed.append((a, x))
    lo, hi = min(peaks, key=lambda p: p[0]), max(peaks, key=lambda p: p[0])
    r, level = result["resistance_ohm"], result["level_c"]
    return dict(result, candidates=len(peaks), models=[m for _, m in peaks],
                admissible_levels_c=[min(a for a, _ in allowed), max(a for a, _ in allowed)],
                later_core_peak_c={
                    "rivals_only": [level + r * lo[0], level + r * hi[0]],
                    "rivals_and_level_if_chamber": [min(a + x * lo[0] for a, x in allowed), max(a + x * hi[0] for a, x in allowed)],
                    "rivals_and_level_if_sensor_offset": [min(nominal + x * lo[0] for _, x in allowed),
                                                          max(nominal + x * hi[0] for _, x in allowed)]})


def run(csv_path, run_dir, protocol, audit_path):
    run_dir = Path(run_dir)
    rule = json.loads(Path(protocol).read_text(encoding="utf-8"))
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    obs = read_observations(csv_path)
    n, levels, limit = len(obs.time_s), tuple(rule["level_bounds_c"]), rule["rmse_limit_c"]
    gate = power(obs.time_s, obs.current_a, rule["power_resistance_ohm"])
    out = {"power": gate, "power_passed": gate["median_core_peak_spread_c"] >= rule["power_factor"] * limit}
    if not out["power_passed"]:
        out["verdict"] = "NO_ELIGIBLE_SEGMENT"
        _dump(run_dir / "screen.json", out)
        return out
    units = unit_rises(obs)
    d, r = audit["discharge_start_row"], audit["rest_start_row"]
    main, pred = screen_with_reference(obs, units, n * 3 // 5, levels, limit, rule["nominal_c"])
    if main["status"] == "conditional_family":
        unit = next(b for m, b in units if asdict(m) == main["anchor"])
        main = family_range(obs, main, unit, n * 3 // 5, levels, limit, rule["nominal_c"])
    second, pred2 = screen_with_reference(obs, units, (d + r) // 2, levels, limit, rule["nominal_c"])
    out.update(verdict=main["status"].upper(), primary=main, secondary_surface_only=second)
    trace = run_dir / "surface_residuals.csv"
    with trace.open("x", encoding="utf-8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(("time_s", "measured_surface_c", "primary_surface_c", "secondary_surface_c"))
        w.writerows(zip(obs.time_s, obs.surface_c, pred, pred2))
    _dump(run_dir / "screen.json", out)
    files = [Path(csv_path), Path(protocol), Path(audit_path), trace, run_dir / "screen.json"]
    _dump(run_dir / "manifest.json", {
        "python": platform.python_version(), "files": {p.name: sha256(p) for p in files},
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.reference", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, help="Folder with observables.csv, extraction_audit.json and protocol.json")
    d = parser.parse_args(argv).run_dir
    out = run(d / "observables.csv", d, d / "protocol.json", d / "extraction_audit.json")
    print(json.dumps({"verdict": out["verdict"], "output": "screen.json"}))


if __name__ == "__main__":
    main()
