"""One cell, two test setups: shared cell properties, separate cooling.

The ageing record and the reference test share heat capacities, internal
conductance and R(z). Each setup has its own external conductance, constant
temperature level and starting state.

Surface data never fix the overall scale of capacity, conductance and heat, so
fits use a fixed total capacity. With one cooling, a whole family of models has
the same surface response A s^2 + B s + h. B depends on h through Cc/g, so two
different values of h leave only one member of that family.

The logger clock is tied to the cycler clock by the 10 A pulses, not by a model.
Stage "fit" uses the two records already seen. Stage "test" refuses to open the
unused record unless the frozen fit passed.
"""

import argparse
from array import array
from bisect import bisect_left
import csv
from itertools import product
import json
from math import fsum, isfinite, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform
from statistics import median

from . import chargestate as cs
from . import rpt
from .audit import cycle_heat_terms
from .claim import UNCHECKED
from .heatlaws import _linear
from .fixed_screen import _dump
from .thermal import Model
from .warwick import AdapterError, sha256

LAW, K, NOMINAL, TOTAL = "charge_state", len(cs.KNOTS), 25.0, 50.0


def pulse_onset(rows, surface, top):
    """Median logger-minus-cycler time at which the surface first rises after a 10 A pulse."""
    start = [rows[k][0] for k in range(1, len(rows)) if rows[k][1] < -9 <= rows[k - 1][1]]
    if len(start) < 2:
        raise AdapterError("Need at least two 10 A pulses to tie the clocks")
    total, count = array("d", [0.0]), array("l", [0])
    for v in surface:
        total.append(total[-1] + (v if isfinite(v) else 0.0))
        count.append(count[-1] + isfinite(v))

    def mean(a, b):
        a, b = max(0, round(a * 10)), min(len(surface), round(b * 10))
        n = count[b] - count[a] if b > a else 0
        return (total[b] - total[a]) / n if n else float("nan")

    def contrast(o):
        d = [mean(t + o + 20, t + o + 50) - mean(t + o - 30, t + o) for t in start]
        return min(d) if all(map(isfinite, d)) else float("-inf")

    centre = max(range(int(top) + 1), key=contrast)
    if contrast(centre) < 0.3:
        raise AdapterError("Pulses are not visible at one common clock offset")
    out = []
    for t in start:
        base = mean(t + centre - 120, t + centre - 60)
        out.append(next((o for o in range(centre - 60, centre + 61) if mean(t + o, t + o + 0.5) >= base + 0.3), None))
    if None in out or max(out) - min(out) > 10:
        raise AdapterError("Pulse onsets disagree on the clock offset")
    return median(out), out


class Track:
    """Rows at a chosen spacing with exactly integrated heat between them."""

    def __init__(self, times, current, z, free, gap):
        keep = [0]
        for k in range(1, len(times)):
            if times[k] - times[keep[-1]] >= gap:
                keep.append(k)
        self.keep, self.times, self.free, self.heat = keep, [times[k] for k in keep], free, []
        for w in cs.hats(z):
            q = array("d", [0.0])
            for k in range(len(times) - 1):
                q.append(q[-1] + w[k] * current[k] ** 2 * (times[k + 1] - times[k]))
            self.heat.append(array("d", [(q[b] - q[a]) / (times[b] - times[a]) for a, b in zip(keep, keep[1:])] + [0.0]))


def rpt_track(rows, gap):
    """Track plus row indices: end of the opening rest, and the 5 A discharge with its rest."""
    opening = rpt.steps(rows)[0]
    if opening[0] != rpt.REST:
        raise AdapterError("The reference test must open with a rest")
    near = next((abs(fsum(-rows[k][1] * (rows[k + 1][0] - rows[k][0]) for k in range(a, b)))
                 for kind, sign, a, b in rpt.steps(rows)
                 if kind == rpt.CC and sign < 0 and 4.5 < -rows[(a + b) // 2][1] < 5.5 and b - a > 1), None)
    if near is None:
        raise AdapterError("No 5 A discharge")
    a, b, moved = rpt.main_discharge(rows, near)
    t = Track([r[0] for r in rows], [r[1] for r in rows], rpt.depth(rows, moved), True, gap)
    at = lambda k: bisect_left(t.keep, k)
    return t, at(opening[3]), (at(a), at(b)), moved


def terms(cols, y, lo=0, hi=None):
    """Gram matrix, right side and sum of squares over the rows that have a reading."""
    ok = [k for k in range(lo, len(y) if hi is None else hi) if y[k] is not None]
    dense = len(ok) == (len(y) if hi is None else hi) - lo
    cut = (lambda c: c[lo:hi]) if dense else (lambda c: array("d", [c[k] for k in ok]))
    u, v = [cut(c[0]) for c in cols], [y[k] - NOMINAL for k in ok]
    n = len(cols)
    gram = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(a, n):
            gram[a][b] = gram[b][a] = fsum(map(float.__mul__, u[a], u[b]))
    return gram, [fsum(map(float.__mul__, c, v)) for c in u], fsum(q * q for q in v), len(ok)


def box(gram, rhs, lim):
    """Exact bounded least squares. A quick active-set guess, accepted only if optimal."""
    m = len(rhs)
    size = [sqrt(gram[k][k]) for k in range(m)]
    g = [[gram[a][b] / size[a] / size[b] for b in range(m)] for a in range(m)]
    r = [v / s for v, s in zip(rhs, size)]
    low, high = zip(*((a * s, b * s) for (a, b), s in zip(lim, size)))
    held = {}
    for _ in range(4 * m):
        free = [k for k in range(m) if k not in held]
        part = _linear([[g[a][b] for b in free] for a in free], [r[a] - sum(g[a][b] * v for b, v in held.items()) for a in free]) if free else []
        if part is None:
            break
        x = [held.get(k, 0.0) for k in range(m)]
        for k, v in zip(free, part):
            x[k] = v
        out = {k: low[k] if x[k] < low[k] else high[k] for k in free if not low[k] <= x[k] <= high[k]}
        if out:
            held.update(out)
            continue
        slope = {k: sum(g[k][b] * x[b] for b in range(m)) - r[k] for k in held}
        wrong = {k: abs(s) for k, s in slope.items() if (s < -1e-12 if held[k] == low[k] else s > 1e-12)}
        if not wrong:
            return [v / s for v, s in zip(x, size)], [k in held for k in range(m)]
        del held[max(wrong, key=wrong.get)]
    x, edge = cs.bounded(g, r, list(zip(low, high)))
    return [v / s for v, s in zip(x, size)], edge


def square(block, x):
    """Mean squared error of parameters x from one record's terms."""
    gram, rhs, yy, n = block
    return max(0.0, (yy - 2 * fsum(map(float.__mul__, x, rhs))
                     + fsum(a * fsum(map(float.__mul__, row, x)) for a, row in zip(x, gram))) / n)


def add(a, b):
    return ([[p + q for p, q in zip(*r)] for r in zip(a[0], b[0])], [p + q for p, q in zip(a[1], b[1])], a[2] + b[2], a[3] + b[3])


# local parameters of one record: level, r0..r3, start surface, start core offset
# global parameters: ageing level, r0..r3, ageing starts (2), reference level, reference starts (2)
AGE = list(range(K + 3))
REF = [K + 3] + list(range(1, 1 + K)) + [K + 4, K + 5]


def age_terms(model, tracks, ys):
    first = cs.columns(model, tracks[0], LAW)
    zero = array("d", bytes(8 * len(tracks[0].times)))
    return add(terms(first + [(zero, zero)] * 2, ys[0]), terms(cs.columns(model, tracks[1], LAW), ys[1]))


def limits(first_age, first_ref, rule):
    w, level, off = rule["start_surface_halfwidth_c"], rule["level_bounds_c"], rule["start_core_offset_bounds_c"]
    t = lambda pair: (pair[0] - NOMINAL, pair[1] - NOMINAL)
    start = lambda v: [t((v - w, v + w)), tuple(off)]
    return [t(level)] + [tuple(rule["resistance_bounds_scaled_ohm"])] * K + start(first_age) + [t(level)] + start(first_ref)


_shared = {}


def _init(*args):
    _shared["data"] = args


def _pair(job):
    """All cooling pairs and clock lags for one capacity split and internal conductance."""
    frac, g = job
    ages, ys, ref, by_lag, window, rule = _shared["data"]
    hs = rule["grid"]["external_conductance_scaled"]
    make = lambda h: Model(TOTAL * (1 - frac), TOTAL * frac, g, h)
    left = {h: age_terms(make(h), ages, ys) for h in hs}
    right = {}
    for h in hs:
        cols = cs.columns(make(h), ref, LAW)
        for lag, y in by_lag.items():
            right[h, lag] = terms(cols, y), terms(cols, y, *window)
    m, out = K + 6, []
    for ha, hr, lag in product(hs, hs, by_lag):
        a, (b, w) = left[ha], right[hr, lag]
        gram, rhs = [[0.0] * m for _ in range(m)], [0.0] * m
        for block, where in ((a, AGE), (b, REF)):
            for i, p in enumerate(where):
                rhs[p] += block[1][i] / block[3]
                for j, q in enumerate(where):
                    gram[p][q] += block[0][i][j] / block[3]
        first = next(v for v in by_lag[lag] if v is not None)
        x, edge = box(gram, rhs, limits(ys[1][0], first, rule))
        xa, xb = [x[p] for p in AGE], [x[p] for p in REF]
        out.append({"fraction": frac, "g": g, "h_age": ha, "h_ref": hr, "lag_s": lag, "x": x, "edge": edge,
                    "age_rmse_c": sqrt(square(a, xa)), "ref_rmse_c": sqrt(square(b, xb)), "window_rmse_c": sqrt(square(w, xb))})
    best = {}
    for r in out:
        key = r["h_age"], r["h_ref"]
        if key not in best or score(r) < score(best[key]):
            best[key] = r
    return list(best.values())


def score(r):
    return r["age_rmse_c"] ** 2 + r["ref_rmse_c"] ** 2


def spread(y):
    """RMSE of the best possible constant."""
    v = [q for q in y if q is not None]
    m = fsum(v) / len(v)
    return sqrt(fsum((q - m) ** 2 for q in v) / len(v))


def fits(ages, ys, ref, by_lag, window, rule, processes=1):
    jobs = list(product(rule["grid"]["surface_fraction"], rule["grid"]["internal_conductance_scaled"]))
    data = (ages, ys, ref, by_lag, window, rule)
    if processes == 1:
        _init(*data)
        groups = list(map(_pair, jobs))
    else:
        with Pool(processes, _init, data) as pool:
            groups = pool.map(_pair, jobs, chunksize=1)
    return sorted((r for g in groups for r in g), key=score)


def passes(r, flat, limit):
    return max(r["age_rmse_c"], r["ref_rmse_c"], r["window_rmse_c"]) <= limit and r["ref_rmse_c"] < flat


def ageing(source_run, gap):
    _, _, audit, segments, cut = cs.load(source_run)
    d, tracks, ys = Path(source_run), [], []
    reference = None
    for j, (a, s) in enumerate(zip(audit, segments)):
        with (d / a["file"]).open(encoding="utf-8") as src:
            next(src)
            i = [float(line.split(",")[1]) for line in src]
        reference = reference or cs.discharge_charge(s.times, i, a["phase_starts"])
        tracks.append(Track(s.times, i, cs.depth(s.times, i, a["phase_starts"], reference), j > 0, gap))
        ys.append([s.surface[k] for k in tracks[-1].keep])
    return tracks, ys, segments, cut


def read_rpt(folder):
    d = Path(folder)
    with (d / "rpt_cycler.csv").open(encoding="utf-8", newline="") as src:
        rows = [(float(a), float(b), int(c)) for a, b, c in list(csv.reader(src))[1:]]
    with (d / "rpt_surface.csv").open(encoding="utf-8", newline="") as src:
        return rows, [float(r[1]) for r in list(csv.reader(src))[1:]]


def fit_stage(run_dir, source_run, used, balance_run, processes=1):
    d = Path(run_dir)
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    limit = rule["rmse_limit_c"]
    ages, ys, segments, cut = ageing(source_run, rule["row_spacing_s"])
    rows, surface = read_rpt(used)
    onset, each = pulse_onset(rows, surface, (len(surface) - 1) / 10 - rows[-1][0])
    ref, _, window, moved = rpt_track(rows, rule["row_spacing_s"])
    by_lag = {lag: rpt.sample(surface, ref.times, onset - lag) for lag in rule["clock_lags_s"]}
    ranked = fits(ages, ys, ref, by_lag, window, rule, processes)
    flat = {lag: spread(y) for lag, y in by_lag.items()}
    best = ranked[0]
    kept = [r for r in ranked if passes(r, flat[r["lag_s"]], limit)]
    same = next(r for r in ranked if r["h_age"] == r["h_ref"])
    # core peaks of ageing cycle 3, and the physical scale from the measured cycle heat
    last, heat = segments[-1], json.loads((Path(balance_run) / "energy_balance.json").read_text(encoding="utf-8"))["heat_j"]
    unit = cycle_heat_terms(segments, cut)[1:1 + K]
    from_row = bisect_left(ages[1].keep, cut)
    for r in [best] + [k for k in kept if k is not best]:
        m = Model(TOTAL * (1 - r["fraction"]), TOTAL * r["fraction"], r["g"], r["h_age"])
        r["core_peak_c"] = NOMINAL + max(cs.mix([r["x"][p] for p in AGE], cs.columns(m, ages[1], LAW), 1, from_row))
        r["scale"] = heat / fsum(map(float.__mul__, unit, r["x"][1:1 + K]))
    ok = passes(best, flat[best["lag_s"]], limit)
    ends = {k: [min(rule["grid"][k]), max(rule["grid"][k])] for k in rule["grid"]}
    out = {"stage": "fit", "verdict": "FIT_PASSES" if ok else "FIT_FAILS", "best": best, "best_with_one_cooling": same,
           "constant_rmse_c": flat[best["lag_s"]], "fits": len(ranked), "fits_passing": len(kept),
           "pulse_onsets_s": each, "clock_onset_s": onset, "reference_capacity_c": moved,
           "best_at_grid_end": {f: best[f] in ends[k] for f, k in (
               ("fraction", "surface_fraction"), ("g", "internal_conductance_scaled"),
               ("h_age", "external_conductance_scaled"), ("h_ref", "external_conductance_scaled"))}}
    _dump(d / "fit.json", out)
    _dump(d / "fit_admissible.json", kept)
    _dump(d / "fit_manifest.json", {"python": platform.python_version(),
          "files": {n: sha256(d / n) for n in ("protocol.json", "fit.json", "fit_admissible.json")},
          "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def replay(r, track, y, opening, window, rule):
    """Level and starting state from the opening rest only. Everything after it is scored."""
    m = Model(TOTAL * (1 - r["fraction"]), TOTAL * r["fraction"], r["g"], r["h_ref"])
    cols = cs.columns(m, track, LAW)
    heat = r["x"][1:1 + K]
    fixed = cs.mix(heat, cols[1:1 + K], 0)
    free = [cols[0], cols[-2], cols[-1]]
    rest = [None if v is None else v - f for v, f in zip(y, fixed)]
    gram, rhs, _, _ = terms(free, rest, 0, opening)
    lim = limits(0.0, next(v for v in y if v is not None), rule)
    x, _ = box(gram, rhs, [lim[K + 3], lim[K + 4], lim[K + 5]])
    pred = [NOMINAL + f + p for f, p in zip(fixed, cs.mix(x, free, 0))]
    e = lambda a, b: [p - v for p, v in zip(pred[a:b], y[a:b]) if v is not None]
    scored = e(opening, len(y))
    return {"level_c": NOMINAL + x[0], "opening_rmse_c": cs.rms(e(0, opening)), "test_rmse_c": cs.rms(scored),
            "window_rmse_c": cs.rms(e(*window)), "test_bias_c": fsum(scored) / len(scored), "test_max_abs_error_c": max(map(abs, scored))}, pred


def copy_used(rows, times, used_rows, used_surface, used_offset):
    """The used record's measured surface at the same step and time since that step began."""
    a, b = rpt.steps(rows), rpt.steps(used_rows)
    if [s[:2] for s in a] != [s[:2] for s in b]:
        return None
    begin, out, j = [rows[s[2]][0] for s in a], [], 0
    for t in times:
        while j + 1 < len(a) and begin[j + 1] <= t:
            j += 1
        lo, hi = used_rows[b[j][2]][0], used_rows[b[j][3] - 1][0]
        out += rpt.sample(used_surface, [min(lo + t - begin[j], hi)], used_offset)
    return out


def test_stage(run_dir, used, table, cell, block):
    d = Path(run_dir)
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((d / "fit_manifest.json").read_text(encoding="utf-8"))["files"]
    if any(sha256(d / n) != h for n, h in frozen.items()):
        raise ValueError("The frozen fit or protocol changed")
    fit = json.loads((d / "fit.json").read_text(encoding="utf-8"))
    if fit["verdict"] != "FIT_PASSES":
        raise ValueError("The fit did not pass, so the unused record stays closed")
    if block != rule["test_block"]:
        raise ValueError("Not the declared test block")
    folder, limit = d / "test", rule["rmse_limit_c"]
    folder.mkdir()
    rpt.write(folder, table, cell, block)
    rows, surface = read_rpt(folder)
    onset, each = pulse_onset(rows, surface, (len(surface) - 1) / 10 - rows[-1][0])
    track, opening, window, moved = rpt_track(rows, rule["row_spacing_s"])
    results, trace = [], None
    for r in [fit["best"]] + json.loads((d / "fit_admissible.json").read_text(encoding="utf-8")):
        y = rpt.sample(surface, track.times, onset - r["lag_s"])
        s, pred = replay(r, track, y, opening, window, rule)
        s["constant_rmse_c"] = spread(y[opening:])
        s["passes"] = max(s["test_rmse_c"], s["window_rmse_c"]) <= limit and s["test_rmse_c"] < s["constant_rmse_c"]
        results.append(dict(s, core_peak_c=r["core_peak_c"], level_age_c=NOMINAL + r["x"][0], scale=r["scale"], g=r["g"]))
        trace = trace or (y, pred)
    best, others = results[0], results[1:]
    used_rows, used_surface = read_rpt(used)
    copy = copy_used(rows, track.times, used_rows, used_surface, fit["clock_onset_s"] - fit["best"]["lag_s"])
    y, pred = trace
    baseline = None
    if copy:
        pair = [(c, v, k) for k, (c, v) in enumerate(zip(copy, y)) if c is not None and v is not None]
        shift = median([v - c for c, v, k in pair if k < opening])
        baseline = {"raw_rmse_c": cs.rms([c - v for c, v, k in pair if k >= opening]),
                    "level_matched_rmse_c": cs.rms([c + shift - v for c, v, k in pair if k >= opening])}
    beats = baseline is not None and best["test_rmse_c"] < min(baseline.values())
    verdict = "FAILS" if not best["passes"] else "GENERALIZES" if beats else "REPEAT_ONLY"
    kept = [r for r in others if r["passes"]]
    out = {"stage": "test", "verdict": verdict, "best": best, "copy_of_used_record": baseline, "pulse_onsets_s": each,
           "capacity_c": moved, "fits_replayed": len(others), "fits_passing": len(kept)}
    if best["passes"]:
        out["claim"] = UNCHECKED
        lo, hi = rule["total_capacity_bounds_j_per_k"]
        glo, ghi = rule["internal_conductance_bounds_w_per_k"]
        tol = rule["heat_tolerance"]
        physical = [r for r in kept if max(lo / TOTAL, glo / r["g"], r["scale"] * (1 - tol)) <= min(hi / TOTAL, ghi / r["g"], r["scale"] * (1 + tol))]
        for name, group in (("core_range_c", kept), ("core_range_with_literature_bounds_c", physical)):
            peaks = [v for r in group for v in (r["core_peak_c"], r["core_peak_c"] - r["level_age_c"] + NOMINAL)]
            out[name] = [min(peaks), max(peaks), len(group)] if peaks else None
    _dump(d / "test.json", out)
    with (d / "test_prediction.csv").open("x", encoding="utf-8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(("time_s", "measured_surface_c", "predicted_surface_c", "copied_surface_c"))
        w.writerows((t, *("" if v is None else v for v in (m, p, c))) for t, m, p, c in zip(track.times, y, pred, copy or [None] * len(y)))
    _dump(d / "test_manifest.json", {"files": {n: sha256(d / n) for n in ("fit_manifest.json", "test.json", "test_prediction.csv")},
          "record": {n: sha256(folder / n) for n in ("rpt_cycler.csv", "rpt_surface.csv")},
          "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.shared", description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--source-run", type=Path, required=True, help="Charge-state run with the ageing record")
    parser.add_argument("--used", type=Path, required=True, help="Folder with the reference test already used")
    parser.add_argument("--balance-run", type=Path, help="Run holding energy_balance.json (fit)")
    parser.add_argument("--table", type=Path, help="Reference-test table (test)")
    parser.add_argument("--block", type=int, help="Declared block (test)")
    parser.add_argument("--processes", type=int, default=1)
    a = parser.parse_args(argv)
    if a.stage == "fit":
        out = fit_stage(a.run_dir, a.source_run, a.used, a.balance_run, a.processes)
    else:
        audit = json.loads((a.source_run / "extraction_audit.json").read_text(encoding="utf-8"))
        out = test_stage(a.run_dir, a.used, a.table, audit["segments"][0]["cell"], a.block)
    print(json.dumps({"verdict": out["verdict"]}))


if __name__ == "__main__":
    main()
