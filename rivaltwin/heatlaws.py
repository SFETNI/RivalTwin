"""Compare two heat laws on one cell: fit on cycle 1, replay cycle 2 without refit.

joule             q = R I^2
joule_reversible  q = R I^2 + P I      (I positive on charge)

P I changes sign with the current, as reversible heat does. P is one constant
in volts, a crude stand-in for temperature times the entropic coefficient,
which really varies with charge state. The laws are structural rivals: unlike
the symmetry partners in pilot.py they need not give the same surface.

Surface temperature is linear in (level, R, P) for fixed thermal parameters, so
each grid model is solved exactly inside its declared bounds.
"""

import argparse
from array import array
import csv
from dataclasses import asdict
from itertools import product
import json
from math import fsum
from multiprocessing import Pool
from pathlib import Path
import platform

from .claim import UNCHECKED
from .fixed_screen import _dump
from .pilot import anchors, bounded_family, read_observations, rmse
from .thermal import Model
from .warwick import sha256

LAWS = {"joule": 1, "joule_reversible": 2}


def wide_grid():
    for total, frac, g, h in product((45, 60, 75, 90), (0.1, 0.2, 0.3), (0.15, 0.3, 0.6, 1.2, 2.0),
                                     (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3)):
        yield Model(total * (1 - frac), total * frac, g, h)


GRIDS = {"old": anchors, "wide": wide_grid}


def unit_responses(model, times, current):
    """(surface, core) rise per ohm for I^2 heating, then per volt for I heating."""
    g, h = model.internal_conductance, model.external_conductance
    to_surface, to_core = 1 / h, 1 / h + 1 / g
    cache, out = {}, [array("d", [0.0]) for _ in range(4)]
    s1, c1, s2, c2 = out
    x1 = y1 = x2 = y2 = 0.0
    for k in range(len(times) - 1):
        dt = times[k + 1] - times[k]
        if dt not in cache:
            cache[dt] = model.transition(dt)
        a, b, d, e = cache[dt]
        i = current[k]
        q = i * i
        cs, ss = q * to_core, q * to_surface
        u, v = x1 - cs, y1 - ss
        x1, y1 = cs + a * u + b * v, ss + d * u + e * v
        cs, ss = i * to_core, i * to_surface
        u, v = x2 - cs, y2 - ss
        x2, y2 = cs + a * u + b * v, ss + d * u + e * v
        s1.append(y1)
        c1.append(x1)
        s2.append(y2)
        c2.append(x2)
    return (s1, c1), (s2, c2)


def _linear(matrix, rhs):
    """Gaussian elimination with pivoting for at most three unknowns."""
    n = len(rhs)
    rows = [list(matrix[j]) + [rhs[j]] for j in range(n)]
    for j in range(n):
        p = max(range(j, n), key=lambda k: abs(rows[k][j]))
        if abs(rows[p][j]) < 1e-12:
            return None
        rows[j], rows[p] = rows[p], rows[j]
        for k in range(j + 1, n):
            f = rows[k][j] / rows[j][j]
            rows[k] = [x - f * y for x, y in zip(rows[k], rows[j])]
    out = [0.0] * n
    for j in reversed(range(n)):
        out[j] = (rows[j][n] - sum(rows[j][k] * out[k] for k in range(j + 1, n))) / rows[j][j]
    return out


def solve(columns, target, bounds):
    """Least squares of target on 1 and columns, every coefficient bounded.

    The problem is convex, so the optimum is the best feasible point among the
    stationary points with each coefficient free, at its lower or at its upper
    bound. Columns are scaled to unit size for conditioning.
    """
    shift, n = target[0], len(target)
    y = [t - shift for t in target]
    cols = [[1.0] * n]
    scale = [1.0]
    for c in columns:
        size = max(map(abs, c))
        if size < 1e-9:
            raise ValueError("No useful current excitation in fitting interval")
        scale.append(size)
        cols.append([v / size for v in c])
    lim = [(bounds[0][0] - shift, bounds[0][1] - shift)] + [(a * z, b * z) for (a, b), z in zip(bounds[1:], scale[1:])]
    m = len(cols)
    gram = [[0.0] * m for _ in range(m)]
    for a in range(m):
        for b in range(a, m):
            gram[a][b] = gram[b][a] = fsum(map(float.__mul__, cols[a], cols[b])) / n
    rhs = [fsum(map(float.__mul__, c, y)) / n for c in cols]
    best = None
    for state in product((None, 0, 1), repeat=m):
        x = [None if s is None else lim[k][s] for k, s in enumerate(state)]
        free = [k for k in range(m) if state[k] is None]
        if free:
            part = _linear([[gram[a][b] for b in free] for a in free],
                           [rhs[a] - sum(gram[a][b] * x[b] for b in range(m) if state[b] is not None) for a in free])
            if part is None or any(not lim[k][0] <= v <= lim[k][1] for k, v in zip(free, part)):
                continue
            for k, v in zip(free, part):
                x[k] = v
        cost = sum(x[a] * (sum(gram[a][b] * x[b] for b in range(m)) - 2 * rhs[a]) for a in range(m))
        if best is None or cost < best[0]:
            best = (cost, x, state)
    x = [best[1][0] + shift] + [v / z for v, z in zip(best[1][1:], scale[1:])]
    return x, [s is not None for s in best[2]]


def predict(x, columns):
    if len(columns) == 1:
        return [x[0] + x[1] * a for a in columns[0]]
    return [x[0] + x[1] * a + x[2] * b for a, b in zip(*columns)]


def _job(args):
    model, times, current, surface, cut, bounds = args
    first, second = unit_responses(model, times, current)
    out = {}
    for law, size in LAWS.items():
        cols = [first[0], second[0]][:size]
        x, edge = solve([c[:cut] for c in cols], surface[:cut], bounds[:size + 1])
        p = predict(x, cols)
        out[law] = (rmse(p[:cut], surface[:cut]), rmse(p[cut:], surface[cut:]), x, edge)
    return out


def scan(obs, cut, bounds, grid, processes=1):
    models = list(grid)
    jobs = [(m, obs.time_s, obs.current_a, obs.surface_c, cut, bounds) for m in models]
    if processes == 1:
        return models, list(map(_job, jobs))
    with Pool(processes) as pool:
        return models, pool.map(_job, jobs, chunksize=8)


def copy_of_cycle_1(obs, phases, cut):
    """Baseline: replay the measured cycle 1 surface, aligned at each phase start."""
    marks = [k for k, _ in phases] + [len(obs.time_s)]
    out = []
    for j in range(3, 6):
        source = range(marks[j - 3], marks[j - 2])
        out += [obs.surface_c[source[min(k - marks[j], len(source) - 1)]] for k in range(marks[j], marks[j + 1])]
    return out


def summarize(obs, cut, phases, models, fits, law, limit):
    order = sorted(range(len(models)), key=lambda k: fits[k][law][0])
    best = order[0]
    err1, err2, x, edge = fits[best][law]
    near = [k for k in order if fits[k][law][0] <= err1 + 0.05]
    units = unit_responses(models[best], obs.time_s, obs.current_a)
    p = predict(x, [u[0] for u in units][:LAWS[law]])
    e = [a - b for a, b in zip(p, obs.surface_c)]
    marks = [k for k, _ in phases] + [len(e)]
    m = models[best]
    grid = {"total_capacity": [round(q.core_capacity + q.surface_capacity, 9) for q in models],
            "surface_fraction": [round(q.surface_capacity / (q.core_capacity + q.surface_capacity), 9) for q in models],
            "internal_conductance": [q.internal_conductance for q in models],
            "external_conductance": [q.external_conductance for q in models]}
    return {
        "status": "surface_misfit" if max(err1, err2) > limit else "conditional_family",
        "model": asdict(m), "level_c": x[0], "resistance_ohm": x[1], "reversible_v": x[2] if len(x) > 2 else None,
        "coefficient_at_bound": dict(zip(("level", "resistance", "reversible"), edge)),
        "grid_edge": {k: v[best] in (min(v), max(v)) for k, v in grid.items()},
        "fit_rmse_c": err1, "test_rmse_c": err2,
        "test_bias_c": fsum(e[cut:]) / (len(e) - cut), "test_max_abs_error_c": max(map(abs, e[cut:])),
        "rmse_by_phase_c": [[name, rmse(p[a:b], obs.surface_c[a:b])]
                            for (_, name), a, b in zip(phases, marks, marks[1:])],
        "models_within_0.05_of_best_fit": len(near),
        "test_rmse_range_near_best_c": [min(fits[k][law][1] for k in near), max(fits[k][law][1] for k in near)],
        "models_meeting_fit_limit": sum(f[law][0] <= limit for f in fits),
    }, p


def _combine(x, units, start):
    if len(x) == 2:
        return x[0] + max(x[1] * a for a in units[0][1][start:])
    return x[0] + max(x[1] * a + x[2] * b for a, b in zip(units[0][1][start:], units[1][1][start:]))


def core_ranges(obs, cut, result, law, models, fits, bounds, limit, nominal):
    """Predicted cycle 2 core peaks. Called only for a law that passed."""
    size, anchor = LAWS[law], Model(**result["model"])
    units = unit_responses(anchor, obs.time_s, obs.current_a)
    cols = [u[0] for u in units][:size]
    steps = round((bounds[0][1] - bounds[0][0]) / 0.1)
    allowed = []
    for a in [bounds[0][0] + 0.1 * k for k in range(steps + 1)]:
        x, _ = solve([c[:cut] for c in cols], obs.surface_c[:cut], [(a, a)] + list(bounds[1:size + 1]))
        p = predict(x, cols)
        if max(rmse(p[:cut], obs.surface_c[:cut]), rmse(p[cut:], obs.surface_c[cut:])) <= limit:
            allowed.append(x)
    x0 = [result["level_c"], result["resistance_ohm"], result["reversible_v"]][:size + 1]
    allowed.append(x0)
    single, chamber, offset, count, worst = [], [], [], 0, 0.0
    for m in bounded_family(anchor):
        u = unit_responses(m, obs.time_s, obs.current_a)
        worst = max(worst, max(abs(a - b) for a, b in zip(predict(x0, [v[0] for v in u][:size]), predict(x0, cols))))
        count += 1
        single.append(_combine(x0, u, cut))
        for x in allowed:
            peak = _combine(x, u, cut)
            chamber.append(peak)
            offset.append(peak - x[0] + nominal)
    if worst > 1e-7:
        raise ArithmeticError("Equivalent family lost surface agreement")
    if count < 2:
        return {"status": "insufficient_candidates"}
    loose = [_combine(f[law][2], unit_responses(m, obs.time_s, obs.current_a), cut)
             for m, f in zip(models, fits) if f[law][0] <= limit]
    pair = lambda v: [min(v), max(v)]
    return {"rivals": count, "admissible_levels_c": pair([x[0] for x in allowed]),
            "test_core_peak_c": {"selected_model": _combine(x0, units, cut), "rivals_only": pair(single),
                                 "rivals_and_level_if_chamber": pair(chamber),
                                 "rivals_and_level_if_sensor_offset": pair(offset),
                                 "all_grid_models_meeting_fit_limit": pair(loose)}}


def run(run_dir, processes=1, grids=None):
    d = Path(run_dir)
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((d / "extraction_audit.json").read_text(encoding="utf-8"))
    obs = read_observations(d / "observables.csv")
    phases = audit["phase_starts"]
    if [name for _, name in phases] != ["CHA", "DCH", "PAU"] * 2:
        raise ValueError("Need exactly two charge, discharge and rest cycles")
    cut, limit, bounds = phases[3][0], rule["rmse_limit_c"], [tuple(b) for b in (
        rule["level_bounds_c"], rule["resistance_bounds_ohm"], rule["reversible_bounds_v"])]
    y = obs.surface_c
    out = {"rows": len(y), "fit_rows": cut, "rmse_limit_c": limit, "results": {}, "baselines": {
        "persistence_test_rmse_c": rmse([y[cut - 1]] * (len(y) - cut), y[cut:]),
        "copy_of_cycle_1_test_rmse_c": rmse(copy_of_cycle_1(obs, phases, cut), y[cut:])}}
    traces = []
    for name, make in (grids or GRIDS).items():
        models, fits = scan(obs, cut, bounds, make(), processes)
        for law in LAWS:
            result, p = summarize(obs, cut, phases, models, fits, law, limit)
            if result["status"] == "conditional_family" and name == "wide":
                result.update(claim=UNCHECKED)
                result.update(core_ranges(obs, cut, result, law, models, fits, bounds, limit, rule["nominal_c"]))
            out["results"][f"{law}/{name}"] = result
            traces.append(p)
    a, b = (out["results"][f"{law}/wide"] for law in LAWS)
    gain = a["test_rmse_c"] - b["test_rmse_c"]
    margin = rule["preference_margin_c"]
    out["law_comparison"] = {"test_rmse_gain_of_reversible_c": gain, "margin_c": margin,
                             "surface_evidence": "favours_joule_reversible" if gain >= margin else
                             "favours_joule" if gain <= -margin else "no_preference"}
    passed = [r["status"] == "conditional_family" for r in (a, b)]
    out["verdict"] = "CONDITIONAL_FAMILY" if any(passed) else (
        "INSUFFICIENT_CANDIDATES" if "insufficient_candidates" in (a["status"], b["status"]) else "SURFACE_MISFIT")
    target = d / "surface_predictions.csv"
    with target.open("x", encoding="utf-8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(["time_s", "measured_surface_c"] + [k.replace("/", "_") for k in out["results"]])
        w.writerows(zip(obs.time_s, y, *traces))
    _dump(d / "screen.json", out)
    files = [d / n for n in ("observables.csv", "protocol.json", "extraction_audit.json", "surface_predictions.csv", "screen.json")]
    _dump(d / "manifest.json", {
        "python": platform.python_version(), "files": {p.name: sha256(p) for p in files},
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.heatlaws", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    out = run(args.run_dir, args.processes)
    print(json.dumps({"verdict": out["verdict"], "output": "screen.json"}))


if __name__ == "__main__":
    main()
