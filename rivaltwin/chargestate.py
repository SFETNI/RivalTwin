"""Resistance that depends on charge state: fit on two cycles, replay a third.

constant      q = R I^2
charge_state  q = R(z) I^2, z = depth of discharge counted from measured current,
              R piecewise linear between KNOTS

The record may come in several clock-continuous segments. The first starts at
equilibrium at the reference level. Every later one gets its own free starting
surface and core offset, so no state is carried across a clock reset. The test
cycle must lie inside the last segment and is replayed without refit or reset.

The surface is linear in every fitted number, so each grid model has one exact
bounded least-squares solution.
"""

import argparse
from array import array
from bisect import bisect_left
import csv
from dataclasses import asdict
from itertools import combinations, product
import json
from math import fsum, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform

from .claim import UNCHECKED
from .heatlaws import GRIDS, _linear
from .fixed_screen import _dump
from .pilot import bounded_family, read_observations
from .thermal import Model
from .warwick import sha256

KNOTS = (0.0, 0.5, 0.8, 1.0)
LAWS = ("constant", "charge_state")


def _rows(phases, n):
    marks = [k for k, _ in phases] + [n]
    return [(name, a, b) for (_, name), a, b in zip(phases, marks, marks[1:])]


def discharge_charge(times, current, phases):
    """Coulombs delivered in the first complete discharge."""
    a, b = next((a, b) for name, a, b in _rows(phases, len(times)) if name == "DCH")
    return fsum(-current[k] * (times[k + 1] - times[k]) for k in range(a, b))


def depth(times, current, phases, reference):
    """Depth of discharge in 0..1. Zero at the end of every charge.

    A charge that opens a segment has no counted history, so it is counted back
    from its end. This uses the recorded current of that charge, never a
    temperature. Values outside 0..1 are clipped.
    """
    z = [0.0] * len(times)
    level = 0.0
    for j, (name, a, b) in enumerate(_rows(phases, len(times))):
        stop = min(b, len(times) - 1)
        moved = [0.0]
        for k in range(a, stop):
            moved.append(moved[-1] - current[k] * (times[k + 1] - times[k]) / reference)
        start = -moved[-1] if name == "CHA" and j == 0 else 0.0 if name == "DCH" else level
        for k in range(a, b):
            z[k] = min(1.0, max(0.0, start + moved[k - a]))
        level = start + moved[-1]
    return z


def hats(z):
    """Weights of the piecewise-linear knots. They always sum to one."""
    out = [array("d", bytes(8 * len(z))) for _ in KNOTS]
    for k, x in enumerate(z):
        j = min(len(KNOTS) - 2, max(0, bisect_left(KNOTS, x) - 1))
        w = (x - KNOTS[j]) / (KNOTS[j + 1] - KNOTS[j])
        out[j][k], out[j + 1][k] = 1 - w, w
    return out


def respond(model, times, heat, start=(0.0, 0.0)):
    """(surface, core) above ambient for a left-held heat input."""
    h, total = 1 / model.external_conductance, 1 / model.external_conductance + 1 / model.internal_conductance
    cache = {}
    x, y = start
    surface, core = array("d", [y]), array("d", [x])
    previous = times[0]
    for t, q in zip(times[1:], heat):
        dt = t - previous
        previous = t
        m = cache.get(dt)
        if m is None:
            m = cache[dt] = model.transition(dt)
        cs, ss = q * total, q * h
        u, v = x - cs, y - ss
        x, y = cs + m[0] * u + m[1] * v, ss + m[2] * u + m[3] * v
        surface.append(y)
        core.append(x)
    return surface, core


class Segment:
    def __init__(self, obs, phases, reference, free_start):
        self.times, self.surface = obs.time_s, obs.surface_c
        self.phases, self.free = phases, free_start
        square = [i * i for i in obs.current_a]
        self.heat = [array("d", map(float.__mul__, w, square)) for w in hats(depth(obs.time_s, obs.current_a, phases, reference))]


def columns(model, seg, law):
    """Per parameter (level, heat..., start surface, start core offset): (surface, core)."""
    heat = seg.heat if law == "charge_state" else [[sum(q) for q in zip(*seg.heat)]]
    parts = [respond(model, seg.times, q) for q in heat]
    n = len(seg.times)
    ones = array("d", [1.0]) * n
    if not seg.free:
        return [(ones, ones)] + parts
    none = array("d", [0.0]) * n
    both, core = respond(model, seg.times, none, (1.0, 1.0)), respond(model, seg.times, none, (1.0, 0.0))
    return [tuple(array("d", (1 - v for v in b)) for b in both)] + parts + [both, core]


def bounded(gram, rhs, lim):
    """Exact minimum of a strictly convex quadratic in a box.

    Tries active sets by size and stops at the one that satisfies the
    optimality conditions, which is unique.
    """
    m = len(rhs)
    for size in range(m + 1):
        for active in combinations(range(m), size):
            free = [k for k in range(m) if k not in active]
            for side in product((0, 1), repeat=size):
                x = [0.0] * m
                for k, s in zip(active, side):
                    x[k] = lim[k][s]
                if free:
                    part = _linear([[gram[a][b] for b in free] for a in free],
                                   [rhs[a] - sum(gram[a][b] * x[b] for b in active) for a in free])
                    if part is None or any(not lim[k][0] <= v <= lim[k][1] for k, v in zip(free, part)):
                        continue
                    for k, v in zip(free, part):
                        x[k] = v
                slope = {k: sum(gram[k][b] * x[b] for b in range(m)) - rhs[k] for k in active}
                if all(slope[k] >= -1e-12 if s == 0 else slope[k] <= 1e-12 for k, s in zip(active, side)):
                    return x, [k in active for k in range(m)]
    raise ArithmeticError("Degenerate fit")


def names(law, segments):
    heat = [f"r{k}" for k in range(len(KNOTS))] if law == "charge_state" else ["r"]
    return ["level"] + heat + [f"{q}{j}" for j, s in enumerate(segments) if s.free for q in ("start_surface", "start_core_offset")]


def limits(law, segments, rule):
    out = [tuple(rule["level_bounds_c"])] + [tuple(rule["resistance_bounds_ohm"])] * (len(KNOTS) if law == "charge_state" else 1)
    for s in segments:
        if s.free:
            w = rule["start_surface_halfwidth_c"]
            out += [(s.surface[0] - w, s.surface[0] + w), tuple(rule["start_core_offset_bounds_c"])]
    return out


def stacked(model, segments, law):
    """One list of per-segment column sets, padded so every segment has all parameters."""
    total = len(names(law, segments))
    shared = 1 + (len(KNOTS) if law == "charge_state" else 1)
    out, at = [], shared
    for s in segments:
        cols = columns(model, s, law)
        table = [None] * total
        table[:shared] = cols[:shared]
        if s.free:
            table[at:at + 2] = cols[shared:]
            at += 2
        out.append(table)
    return out


def solve(table, segments, cut, lim, shift, extra=None):
    """Fit all segments except rows from cut onward in the last one.

    extra=(coefficients, value, weight) adds one weighted linear condition on
    the parameters. Its coefficients for temperatures must be zero.
    """
    m, n = len(lim), 0
    gram, rhs = [[0.0] * m for _ in range(m)], [0.0] * m
    for j, (cols, s) in enumerate(zip(table, segments)):
        stop = cut if j == len(segments) - 1 else len(s.times)
        n += stop
        used = [(k, c[0][:stop]) for k, c in enumerate(cols) if c is not None]
        y = [v - shift for v in s.surface[:stop]]
        for p, (a, u) in enumerate(used):
            rhs[a] += fsum(map(float.__mul__, u, y))
            for b, v in used[p:]:
                gram[a][b] += fsum(map(float.__mul__, u, v))
    if extra:
        v, value, weight = extra
        for a in range(m):
            rhs[a] += weight * v[a] * value
            for b in range(a, m):
                gram[a][b] += weight * v[a] * v[b]
    size = [sqrt(gram[k][k]) for k in range(m)]
    if min(size) < 1e-9:
        raise ValueError("A fitted quantity has no influence on the fitting rows")
    g = [[gram[min(a, b)][max(a, b)] / size[a] / size[b] for b in range(m)] for a in range(m)]
    moved = [shift if k == 0 else 0.0 for k in range(m)]
    for k in range(m):
        if lim[k][0] > 15:
            moved[k] = shift
    x, edge = bounded(g, [v / z for v, z in zip(rhs, size)],
                      [((a - o) * z, (b - o) * z) for (a, b), o, z in zip(lim, moved, size)])
    return [v / z + o for v, z, o in zip(x, size, moved)], edge


def mix(x, cols, which, start=0):
    used = [(v, c[which][start:]) for v, c in zip(x, cols) if c is not None]
    out = [0.0] * len(used[0][1])
    for v, c in used:
        out = [o + v * q for o, q in zip(out, c)]
    return out


def errors(x, table, segments, cut):
    """(fit residuals, test residuals), prediction minus measurement."""
    fit, test = [], []
    for j, (cols, s) in enumerate(zip(table, segments)):
        e = [p - y for p, y in zip(mix(x, cols, 0), s.surface)]
        last = j == len(segments) - 1
        fit += e[:cut] if last else e
        test += e[cut:] if last else []
    return fit, test


def rms(e):
    return sqrt(fsum(v * v for v in e) / len(e))


def _job(args):
    model, segments, cut, rule = args
    out = {}
    for law in LAWS:
        table = stacked(model, segments, law)
        x, edge = solve(table, segments, cut, limits(law, segments, rule), rule["nominal_c"])
        fit, test = errors(x, table, segments, cut)
        out[law] = (rms(fit), rms(test), x, edge)
    return out


def scan(models, segments, cut, rule, processes=1):
    jobs = [(m, segments, cut, rule) for m in models]
    if processes == 1:
        return list(map(_job, jobs))
    with Pool(processes) as pool:
        return pool.map(_job, jobs, chunksize=6)


def copy_baseline(segments, starts, cut):
    """Measured previous cycle replayed at the same time since each phase start."""
    track = []
    for s, t0 in zip(segments, starts):
        for name, a, b in _rows(s.phases, len(s.times)):
            joined = track and track[-1][0] == name
            if not joined:
                track.append((name, t0 + s.times[a], [], []))
            _, begin, when, value = track[-1]
            when += [t0 + t - begin for t in s.times[a:b]]
            value += s.surface[a:b]
    out = []
    for (_, _, when, value), (_, _, now, _) in zip(track[-6:-3], track[-3:]):
        order = sorted(range(len(when)), key=when.__getitem__)
        w = [when[k] for k in order]
        out += [value[order[min(bisect_left(w, t), len(w) - 1)]] for t in now]
    return out


def summarize(models, fits, law, segments, cut, rule):
    limit = rule["rmse_limit_c"]
    order = sorted(range(len(models)), key=lambda k: fits[k][law][0])
    best = order[0]
    e1, e2, x, edge = fits[best][law]
    near = [k for k in order if fits[k][law][0] <= e1 + 0.05]
    table = stacked(models[best], segments, law)
    _, test = errors(x, table, segments, cut)
    pred = [mix(x, c, 0) for c in table]
    by_phase = []
    for j, s in enumerate(segments):
        for name, a, b in _rows(s.phases, len(s.times)):
            e = [p - y for p, y in zip(pred[j][a:b], s.surface[a:b])]
            by_phase.append([f"segment {j + 1} {name}", rms(e), fsum(e) / len(e)])
    m = models[best]
    axes = {"total_capacity": lambda q: round(q.core_capacity + q.surface_capacity, 9),
            "surface_fraction": lambda q: round(q.surface_capacity / (q.core_capacity + q.surface_capacity), 9),
            "internal_conductance": lambda q: q.internal_conductance, "external_conductance": lambda q: q.external_conductance}
    return {"status": "surface_misfit" if max(e1, e2) > limit else "conditional_family", "model": asdict(m),
            "parameters": dict(zip(names(law, segments), x)), "at_bound": dict(zip(names(law, segments), edge)),
            "grid_edge": {k: f(m) in (min(map(f, models)), max(map(f, models))) for k, f in axes.items()},
            "fit_rmse_c": e1, "test_rmse_c": e2, "test_bias_c": fsum(test) / len(test),
            "test_max_abs_error_c": max(map(abs, test)), "rmse_and_bias_by_phase_c": by_phase,
            "models_within_0.05_of_best_fit": len(near),
            "test_rmse_range_near_best_c": [min(fits[k][law][1] for k in near), max(fits[k][law][1] for k in near)],
            "models_meeting_fit_limit": sum(f[law][0] <= limit for f in fits)}, pred


def partner_start(anchor, rival, level, surface0, core0):
    """Core start that gives a rival the anchor's surface slope at a free start."""
    slope = (anchor.internal_conductance * (core0 - surface0) - anchor.external_conductance * (surface0 - level)) / anchor.surface_capacity
    return surface0 + (rival.surface_capacity * slope + rival.external_conductance * (surface0 - level)) / rival.internal_conductance


def core_ranges(models, fits, result, law, segments, cut, rule):
    """Predicted core peaks in the test cycle. Called only for a law that passed."""
    anchor, last = Model(**result["model"]), segments[-1]
    key = names(law, segments)
    x0 = [result["parameters"][k] for k in key]
    table = stacked(anchor, segments, law)
    lim = limits(law, segments, rule)
    allowed, (lo, hi) = [x0], lim[0]
    for k in range(round((hi - lo) / 0.1) + 1):
        a = lo + 0.1 * k
        fixed, _ = solve(table, segments, cut, [(a, a + 1e-9)] + lim[1:], rule["nominal_c"])
        if max(map(rms, errors(fixed, table, segments, cut))) <= rule["rmse_limit_c"]:
            allowed.append(fixed)
    base = mix(x0, table[-1], 0)
    rivals, chamber, offset, worst, count = [], [], [], 0.0, 0
    for m in bounded_family(anchor):
        cols = stacked(m, segments, law)[-1]
        count += 1
        for n, x in enumerate(allowed):
            y = list(x)
            if last.free:
                y[-1] = partner_start(anchor, m, x[0], x[-2], x[-2] + x[-1]) - x[-2]
            if n == 0:
                worst = max(worst, max(abs(a - b) for a, b in zip(mix(y, cols, 0), base)))
            peak = max(mix(y, cols, 1, cut))
            (rivals if n == 0 else chamber).append(peak)
            offset.append(peak - x[0] + rule["nominal_c"])
    if worst > 1e-7:
        raise ArithmeticError("Equivalent family lost surface agreement")
    if count < 2:
        return {"status": "insufficient_candidates"}
    loose = [max(mix(f[law][2], stacked(m, segments, law)[-1], 1, cut))
             for m, f in zip(models, fits) if f[law][0] <= rule["rmse_limit_c"]]
    pair = lambda v: [min(v), max(v)]
    return {"rivals": count, "admissible_levels_c": pair([x[0] for x in allowed]), "test_core_peak_c": {
        "selected_model": max(mix(x0, table[-1], 1, cut)), "rivals_only": pair(rivals),
        "rivals_and_level_if_chamber": pair(rivals + chamber), "rivals_and_level_if_sensor_offset": pair(offset),
        "all_grid_models_meeting_fit_limit": pair(loose)}}


def load(run_dir):
    d = Path(run_dir)
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((d / "extraction_audit.json").read_text(encoding="utf-8"))["segments"]
    data = [read_observations(d / a["file"]) for a in audit]
    reference = discharge_charge(data[0].time_s, data[0].current_a, audit[0]["phase_starts"])
    segments = [Segment(o, a["phase_starts"], reference, j > 0) for j, (o, a) in enumerate(zip(data, audit))]
    phases = audit[-1]["phase_starts"]
    if [n for _, n in phases[-4:]] != ["PAU", "CHA", "DCH", "PAU"]:
        raise ValueError("The last segment must hold the end of the fit cycles and the whole test cycle")
    return d, rule, audit, segments, phases[-3][0]


def run(run_dir, processes=1, grids=None):
    d, rule, audit, segments, cut = load(run_dir)
    held = segments[-1].surface
    copy = copy_baseline(segments, [a["programme_time_at_start_s"] for a in audit], cut)
    out = {"segments": len(segments), "fit_rows": sum(len(s.times) for s in segments) - len(held) + cut,
           "test_rows": len(held) - cut, "rmse_limit_c": rule["rmse_limit_c"], "results": {}, "baselines": {
               "persistence_test_rmse_c": rms([held[cut - 1] - y for y in held[cut:]]),
               "copy_of_previous_cycle_test_rmse_c": rms([a - b for a, b in zip(copy, held[cut:])])}}
    traces = []
    for name, make in (grids or GRIDS).items():
        models = list(make())
        fits = scan(models, segments, cut, rule, processes)
        for law in LAWS:
            result, pred = summarize(models, fits, law, segments, cut, rule)
            if result["status"] == "conditional_family" and name == "wide":
                result.update(claim=UNCHECKED)
                result.update(core_ranges(models, fits, result, law, segments, cut, rule))
            out["results"][f"{law}/{name}"] = result
            traces.append(pred)
    decisive = out["results"]["charge_state/wide"]
    out["verdict"] = decisive["status"].upper()
    out["beats_copy_baseline"] = decisive["test_rmse_c"] < out["baselines"]["copy_of_previous_cycle_test_rmse_c"]
    with (d / "surface_predictions.csv").open("x", encoding="utf-8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(["segment", "time_s", "measured_surface_c"] + [k.replace("/", "_") for k in out["results"]])
        for j, s in enumerate(segments):
            w.writerows(zip([j + 1] * len(s.times), s.times, s.surface, *(t[j] for t in traces)))
    _dump(d / "screen.json", out)
    files = [d / a["file"] for a in audit] + [d / n for n in (
        "protocol.json", "extraction_audit.json", "surface_predictions.csv", "screen.json")]
    _dump(d / "manifest.json", {
        "python": platform.python_version(), "files": {p.name: sha256(p) for p in files},
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.chargestate", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    out = run(args.run_dir, args.processes)
    print(json.dumps({"verdict": out["verdict"], "output": "screen.json"}))


if __name__ == "__main__":
    main()
