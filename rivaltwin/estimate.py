"""Main estimate: a Bayesian interval for the hidden core peak, reported with the checks.

The interval averages over every two-node model on a grid of surface capacity
share and internal conductance. For each one, the coolings, the temperature
levels and the resistances are fitted to all surface records together, under
weak priors. The error variance comes from the best fit and is raised when the
residuals are correlated, because such rows are not independent. The command
sums that correlation over an hour, the benchmark looked at neighbours only.

The claim gate then checks the same family of models, refitted to the earlier
records only. The interval is always shown beside the result of the checks. A
verdict on a threshold is given only if every check passes.
"""

import argparse
import json
from math import erf, exp, fsum, isclose, log, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform

from . import chargestate as cs
from . import gate
from . import twocool as tc
from .audit import verdict
from .claim import CANNOT_DETECT
from .heatlaws import _linear
from .fixed_screen import _dump
from .thermal import Model
from .warwick import sha256

# rise of the hidden point above the surface, in units of the core node's rise: the
# average core itself, and the centre of a uniformly heated solid cylinder
HIDDEN = {"average core": 1.0, "centre": 2.0}
# only ratios to the fixed total capacity matter for the temperatures. Priors: cooling as
# (middle, factor), level around nominal as a standard deviation, resistance as (mean, deviation).
# With free_start each record has its own starting surface, relative to its level, and its own
# starting core, relative to that surface, both with a standard deviation around zero.
# slow_heat_s lists delays: a second resistance then heats with the square of the current
# averaged over that delay, and the interval averages over the delays. reversible_sd_v adds a
# heat proportional to the current, one coefficient per knot, with that deviation around zero.
# error_memory_s sums the residual correlation up to that delay, instead of assuming that it
# dies out at the pace of neighbouring rows. Small model errors that last for hours need this
SETUP = {"total_capacity": 50.0, "nominal_c": 25.0, "cooling": (0.15, 2), "level_sd_c": 1.0, "resistance": (0.05, 0.05),
         "free_start": False, "start_sd_c": 1.0,
         "slow_heat_s": (), "slow_resistance": (0.01, 0.01), "reversible_sd_v": 0.0, "error_memory_s": 0.0}


class Track:
    """One surface record with its heat per resistance knot. It starts in equilibrium unless free."""

    def __init__(self, times, heat, surface, free=False):
        self.times, self.heat, self.surface, self.free = times, heat, surface, free

    @classmethod
    def of(cls, record, setup=None, delay=None):
        setup = {**SETUP, **(setup or {})}
        if record.depth is None or None in record.surface:
            raise ValueError(f"Record {record.name}: needs depth of discharge and a surface reading in every row")
        return cls(record.times, [[a * i * i for a, i in zip(w, record.current)] for w in cs.hats(record.depth)] + gate.extra_heat(record, delay, setup["reversible_sd_v"] > 0),
                   record.surface, setup["free_start"])


def _prior(setup, n, free, delayed):
    """Mean and standard deviation: n log coolings, n levels above nominal, the heat coefficients, then two per free start."""
    (middle, factor), sd = setup["cooling"], setup["level_sd_c"]
    return [(log(middle), log(factor))] * n + [(0.0, sd)] * n \
        + [tuple(setup["resistance"])] * len(cs.KNOTS) + [tuple(setup["slow_resistance"])] * delayed \
        + [(0.0, setup["reversible_sd_v"])] * (len(cs.KNOTS) if setup["reversible_sd_v"] else 0) + [(0.0, setup["start_sd_c"])] * 2 * free


def _columns(model, track):
    """Response per ohm of each resistance, then to 1 C of starting surface and of starting core offset."""
    out = [cs.respond(model, track.times, q) for q in track.heat]
    if track.free:
        still = [0.0] * len(track.times)
        out += [cs.respond(model, track.times, still, (1.0, 1.0)), cs.respond(model, track.times, still, (1.0, 0.0))]
    return out


def _first(build, tracks, nominal):
    """Resistances for fixed cooling, from the earlier records."""
    n = len(build)
    m = n + len(cs.KNOTS)
    gram, rhs = [[0.0] * m for _ in range(m)], [0.0] * m
    for j, (base, _) in enumerate(build):
        seen = tracks[j].surface
        cols = {j: [1.0] * len(seen), **{n + i: c[0] for i, c in enumerate(base[:len(cs.KNOTS)])}}
        for a, u in cols.items():
            rhs[a] += fsum(p * (v - nominal) for p, v in zip(u, seen))
            for b, w in cols.items():
                gram[a][b] += fsum(map(float.__mul__, u, w))
    size = [sqrt(gram[k][k]) for k in range(m)]
    if min(size) == 0:
        return None
    x = _linear([[gram[a][b] / size[a] / size[b] for b in range(m)] for a in range(m)], [v / s for v, s in zip(rhs, size)])
    return x and [v / s for v, s in zip(x[n:], size[n:])] + [0.0] * (len(tracks[0].heat) - len(cs.KNOTS))


def fit(frac, g, tracks, begin, variance=None, start=0, setup=None):
    """Joint least squares of all records for one surface share and internal conductance.

    Free: one cooling (log) and one level per record, and shared resistances.
    begin holds the starting coolings. Returns (sum of squares, rows, hidden
    peaks, their unscaled variances, log determinant, lag-one residual
    correlation, coolings, resistances), or None if the fit fails. The peaks
    are those of the last record from row start on, one per entry of HIDDEN.
    With an error variance, the priors in setup are added and the sum of squares
    includes their penalty. Free starts and the extra heat terms always carry
    their prior, at an assumed error of 0.1 C in the first pass, because the
    surface alone barely shows them.
    """
    setup = {**SETUP, **(setup or {})}
    total, nominal, n = setup["total_capacity"], setup["nominal_c"], len(tracks)
    logs, r, K, eps = [log(h) for h in begin], None, len(tracks[0].heat), 1e-4
    free = [j for j, t in enumerate(tracks) if t.free]
    m, prior = 2 * n + K + 2 * len(free), _prior(setup, n, len(free), (K - len(cs.KNOTS)) % len(cs.KNOTS))
    place = {j: 2 * n + K + 2 * k for k, j in enumerate(free)}
    begins = {j: [0.0, 0.0] if j in place else [] for j in range(n)}
    for _ in range(25):
        build = []
        for j, track in enumerate(tracks):
            here, near = (Model(total * (1 - frac), total * frac, g, exp(logs[j] + e)) for e in (0.0, eps))
            build.append((_columns(here, track), _columns(near, track)))
        if r is None:
            r = _first(build[:max(1, n - 1)], tracks, nominal)
            if r is None:
                return None
        gram, rhs, slopes = [[0.0] * m for _ in range(m)], [0.0] * m, []
        for j, (base, near) in enumerate(build):
            rows = len(tracks[j].surface)
            slope = [[fsum(a * (q[w][k] - p[w][k]) for a, p, q in zip(r + begins[j], base, near)) / eps for k in range(rows)] for w in (0, 1)]
            slopes.append(slope)
            cols = {j: slope[0], n + j: [1.0] * rows, **{2 * n + i: c[0] for i, c in enumerate(base[:K])}, **{place[j] + i: c[0] for i, c in enumerate(base[K:])}}
            y = [v - nominal + logs[j] * s for v, s in zip(tracks[j].surface, slope[0])]
            for a, u in cols.items():
                rhs[a] += fsum(map(float.__mul__, u, y))
                for b, v in cols.items():
                    if b >= a:
                        gram[a][b] += fsum(map(float.__mul__, u, v))
        for k, (middle, wide) in enumerate(prior if variance else ()):
            gram[k][k] += variance / wide ** 2
            rhs[k] += variance / wide ** 2 * middle
        for k in range(2 * n + len(cs.KNOTS), m) if not variance else ():
            gram[k][k] += 0.01 / prior[k][1] ** 2
            rhs[k] += 0.01 / prior[k][1] ** 2 * prior[k][0]
        size = [sqrt(gram[k][k]) for k in range(m)]
        if min(size) == 0:
            return None
        norm = [[gram[min(a, b)][max(a, b)] / size[a] / size[b] for b in range(m)] for a in range(m)]
        x = _linear(norm, [v / s for v, s in zip(rhs, size)])
        if x is None:
            return None
        x = [v / s for v, s in zip(x, size)]
        move = [min(0.5, max(-0.5, x[j] - logs[j])) for j in range(n)]
        logs, r = [a + b for a, b in zip(logs, move)], x[2 * n:2 * n + K]
        begins = {j: x[place[j]:place[j] + 2] if j in place else [] for j in range(n)}
        if max(map(abs, move)) < 1e-4:
            break
    else:
        return None
    if min(r[:len(cs.KNOTS)]) < 0:
        return None
    square, cross, rows = fsum(variance * ((v - a) / b) ** 2 for v, (a, b) in zip(x, prior)) if variance else 0.0, 0.0, 0
    residuals = []
    for j, (base, _) in enumerate(build):
        e = [x[n + j] + p + nominal - v for p, v in zip(cs.mix(r + begins[j], base, 0), tracks[j].surface)]
        square += fsum(v * v for v in e)
        cross += fsum(map(float.__mul__, e, e[1:]))
        rows += len(e)
        residuals.append(e)
    last = r + begins[n - 1]
    memory = (_memory(residuals, tracks, setup["error_memory_s"]),) if setup["error_memory_s"] else ()
    skin, core, peaks, wide = cs.mix(last, build[-1][0], 0), cs.mix(last, build[-1][0], 1), [], []
    for f in HIDDEN.values():
        lift = lambda s, c: s + f * (c - s)
        path = list(map(lift, skin, core))
        k = max(range(start, len(path)), key=path.__getitem__)
        c = [0.0] * (n - 1) + [lift(slopes[-1][0][k], slopes[-1][1][k])] + [0.0] * (n - 1) + [1.0] + [lift(q[0][k], q[1][k]) for q in build[-1][0][:K]] + [0.0] * 2 * len(free)
        for i, q in enumerate(build[-1][0][K:]):
            c[place[n - 1] + i] = lift(q[0][k], q[1][k])
        scaled = [a / s for a, s in zip(c, size)]
        peaks.append(nominal + x[2 * n - 1] + path[k])
        wide.append(max(0.0, fsum(map(float.__mul__, scaled, _linear(norm, scaled)))))
    return square, rows, peaks, wide, _logdet(norm) + 2 * fsum(map(log, size)), cross / square, [exp(q) for q in logs], r, *memory


def _memory(residuals, tracks, span):
    """How many times larger the error variance counts than for independent rows, never below 1.

    One plus twice the sum of the residual correlations up to span, with weights
    that fall linearly to zero (Bartlett), pooled over the records.
    """
    square = fsum(v * v for e in residuals for v in e)
    total = square
    for e, track in zip(residuals, tracks):
        rows = min(len(e) - 1, round(span * (len(e) - 1) / (track.times[-1] - track.times[0])))
        total += 2 * fsum((1 - k / (rows + 1)) * fsum(map(float.__mul__, e, e[k:])) for k in range(1, rows + 1))
    return max(1.0, total / square)


def _logdet(a):
    a, out = [row[:] for row in a], 0.0
    for k in range(len(a)):
        out += log(max(a[k][k], 1e-300))
        for i in range(k + 1, len(a)):
            f = a[i][k] / a[k][k]
            a[i] = [p - f * q for p, q in zip(a[i], a[k])]
    return out


def spread(fits, correlated):
    """Error variance per row, from the best fit.

    For correlated errors it is divided by the share of independent rows under
    a first-order model, so that every row can still be counted.
    """
    best = min(fits, key=lambda f: f[0])
    if correlated and len(best) > 8:
        return best[0] / best[1] * max(best[8], (1 + best[5]) / (1 - best[5]))
    rho = min(0.999, max(0.0, best[5])) if correlated else 0.0
    return best[0] / best[1] * (1 + rho) / (1 - rho)


def weigh(fits, variance):
    """Posterior weight of each node relative to the largest."""
    score = [-0.5 * f[4] - 0.5 * f[0] / variance for f in fits]
    top = max(score)
    return [exp(s - top) for s in score]


def zoom(refit, variance, coarse, rounds=4, side=7):
    """Fits with priors, on a grid fine enough for the posterior.

    The posterior can be far narrower than the search grid. coarse maps
    (surface fraction, internal conductance) to a fit, and refit turns a list of
    (surface fraction, internal conductance, starting coolings) into fits. Each
    round keeps the region that holds weight, one step wider, and refits a new
    grid in it. The prior is flat in the surface fraction and in the logarithm
    of the internal conductance, inside the coarse grid.
    """
    fits = {k: f for k, f in coarse.items() if f}
    xs, ys = sorted({k[0] for k in coarse}), sorted({k[1] for k in coarse})
    for turn in range(rounds):
        weight = weigh(list(fits.values()), variance)
        if turn and sum(w > 0.05 for w in weight) >= 12:
            break
        used, span = [k for k, w in zip(fits, weight) if w > 1e-3], []
        for values, axis in ((xs, 0), (ys, 1)):
            seen = [values.index(k[axis]) for k in used]
            span.append((values[max(0, min(seen) - 1)], values[min(len(values) - 1, max(seen) + 1)]))
        (a, b), (c, d) = span
        xs, ys = [a + (b - a) * k / (side - 1) for k in range(side)], [c * (d / c) ** (k / (side - 1)) for k in range(side)]
        start = fits[max(zip(weight, fits))[1]][6]
        nodes = [(x, y) for x in xs for y in ys]
        fresh = {k: f for k, f in zip(nodes, refit([(*k, start) for k in nodes])) if f}
        if not fresh:
            break
        fits = fresh
    return fits


def credible(fits, variance, which, mass=0.95):
    """Central credible interval of the core peak: a mixture of one Gaussian per node."""
    parts = [(w, f[2][which], sqrt(f[3][which] * variance) or 1e-9) for w, f in zip(weigh(fits, variance), fits)]
    total = fsum(w for w, _, _ in parts)
    below = lambda x: fsum(w * 0.5 * (1 + erf((x - p) / s / sqrt(2))) for w, p, s in parts) / total
    out = []
    for goal in ((1 - mass) / 2, (1 + mass) / 2):
        a, b = min(p - 9 * s for _, p, s in parts), max(p + 9 * s for _, p, s in parts)
        for _ in range(60):
            c = (a + b) / 2
            a, b = (c, b) if below(c) < goal else (a, c)
        out.append((a + b) / 2)
    return out


def _job(args):
    """Fit from the given coolings, or from the prior and twice and half of it."""
    frac, g, tracks, begin, variance, start, setup = args
    middle = {**SETUP, **(setup or {})}["cooling"][0]
    for first in [begin] if begin else [[middle * k] * len(tracks) for k in (1, 2, 0.5)]:
        out = fit(frac, g, tracks, first, variance, start, setup)
        if out:
            return out


def estimate(records, start, grid, setup=None, hidden="centre", mass=0.95, pool=lambda f, j: list(map(f, j))):
    """Interval for the hidden peak of the last record from row start on.

    records: gate.Record objects, each starting in equilibrium unless the setup
    says free_start. Every surface reading is used, those of the scored part included. grid: the declared
    values of surface_fraction and internal_conductance. Both axes also limit
    the models, so the result says when the interval leans on their ends.
    """
    which, full = list(HIDDEN).index(hidden), {**SETUP, **(setup or {})}
    axes = [(x, y) for x in sorted(grid["surface_fraction"]) for y in sorted(grid["internal_conductance"])]
    delays = list(full["slow_heat_s"]) or [None]
    tracks = {d: [Track.of(r, full, d) for r in records] for d in delays}
    done = pool(_job, [(*a, tracks[d], None, None, start, setup) for d in delays for a in axes])
    coarse = {d: dict(zip(axes, done[k * len(axes):])) for k, d in enumerate(delays)}
    found = [f for c in coarse.values() for f in c.values() if f]
    if not found:
        raise ValueError("No model converged")
    variance, fits = spread(found, True), {}
    for d in delays:
        if not any(coarse[d].values()):
            continue
        fine = zoom(lambda jobs: pool(_job, [(x, y, tracks[d], begin, variance, start, setup) for x, y, begin in jobs]), variance, coarse[d])
        if len(delays) > 1:  # each delay has its own grid, so weigh every node by the area it stands for
            xs, ys = sorted({k[0] for k in fine}), sorted({k[1] for k in fine})
            area = ((xs[-1] - xs[0]) / max(1, len(xs) - 1) or 1.0) * (log(ys[-1] / ys[0]) / max(1, len(ys) - 1) or 1.0)
            fine = {k: (*f[:4], f[4] - 2 * log(area), *f[5:]) for k, f in fine.items()}
        fits.update({(*k, d): f for k, f in fine.items()})
    weight = weigh(list(fits.values()), variance)
    leans = []
    for axis, name in enumerate(("surface_fraction", "internal_conductance")):
        for word, end in (("lowest", min(grid[name])), ("highest", max(grid[name]))):
            if fsum(w for k, w in zip(fits, weight) if isclose(k[axis], end)) > 0.05 * fsum(weight):
                leans.append(f"{word} {name}")
    best = min(found, key=lambda f: f[0])
    out = {"hidden": hidden, "peak_range_c": credible(list(fits.values()), variance, which, mass), "mass": mass,
           "best_model_peak_c": best[2][which], "joint_rmse_c": sqrt(best[0] / best[1]), "residual_correlation": best[5], "leans_on_declared_ends": leans}
    if len(delays) > 1:
        out["weight_per_delay"] = {str(d): fsum(w for k, w in zip(fits, weight) if k[2] == d) / fsum(weight) for d in delays}
    return out


def refitted(earlier, grid, setup=None, hidden="centre", pool=lambda f, j: list(map(f, j))):
    """Every grid model refitted to the earlier records only, as rivals for the claim gate, best first."""
    full = {**SETUP, **(setup or {})}
    axes = [(x, y, d) for d in list(full["slow_heat_s"]) or [None] for x in grid["surface_fraction"] for y in grid["internal_conductance"]]
    tracks = {d: [Track.of(r, full, d) for r in earlier] for d in {a[2] for a in axes}}
    found = [(f, a) for f, a in zip(pool(_job, [(x, y, tracks[d], None, None, 0, setup) for x, y, d in axes]), axes) if f]
    if not found:
        raise ValueError("No model fits the earlier records")
    total, level, n = full["total_capacity"], full["nominal_c"], len(cs.KNOTS)
    out = [(gate.TwoNodeTwin(total * (1 - x), total * x, g, f[7][:n], [level - 3, level + 3], level, HIDDEN[hidden], d, f[7][n:]), f[6])
           for f, (x, g, d) in sorted(found, key=lambda q: q[0][0])]
    errors = sorted(f[0] / f[1] for f, _ in found)
    return out, errors


def assess(earlier, test, start, grid, rule, thresholds=(), setup=None, hidden="centre", pool=lambda f, j: list(map(f, j))):
    """The estimate, the checks, and one verdict per threshold if every check passes.

    rule is that of gate.check. Cooling candidates are derived from the fits
    if the rule does not list them.
    """
    if not 0 < start < len(test.times):
        raise ValueError("Need a calibration part and a scored part")
    setup = {"error_memory_s": 3600.0, **(setup or {})}  # the rehearsals showed overconfidence without it
    found = estimate([*earlier, test], start, grid, setup, hidden, pool=pool)
    models, errors = refitted(earlier, grid, setup, hidden, pool)
    if "cooling_candidates" not in rule:
        bar = 4 * max(rule.get("fit_limit_c", rule["calibration_limit_c"]) ** 2, errors[0])
        rule = {**rule, "cooling_candidates": tc.candidates([m for m, e in zip(models, errors) if e <= bar])}
    checked = gate.check(models, earlier, test, start, rule)
    passed = checked["claim"] == "ALLOWED"
    return {"estimate": found, "claim": "SUPPORTED" if passed else "NOT SUPPORTED", "failed_checks": checked["blocked_by"], "checks": checked["checks"],
            "verdicts": {str(t): verdict(*found["peak_range_c"], t) if passed else "no verdict" for t in thresholds}, "cannot_detect": list(CANNOT_DETECT)}


def run(run_dir, pool=lambda f, j: list(map(f, j))):
    """estimate.json names the record files, the grid and the rule. Writes report.json and report_manifest.json."""
    d = Path(run_dir)
    if (d / "report.json").exists():
        raise FileExistsError("report.json exists. Use a fresh run folder")
    spec = json.loads((d / "estimate.json").read_text(encoding="utf-8"))
    names = [r["file"] for r in spec["earlier"]] + [spec["test"]["file"]]
    if any(Path(n).name != n for n in names):
        raise ValueError("Record files must lie in the run folder")
    test = gate.read(d / spec["test"]["file"], spec["test"]["name"])
    start = next((k for k, t in enumerate(test.times) if t >= spec["test"]["scored_from_s"]), 0)
    out = assess([gate.read(d / r["file"], r["name"]) for r in spec["earlier"]], test, start, spec["grid"], spec["rule"],
                 spec.get("thresholds_c", []), spec.get("setup"), spec.get("hidden", "centre"), pool)
    _dump(d / "report.json", out)
    _dump(d / "report_manifest.json", {"python": platform.python_version(), "files": {n: sha256(d / n) for n in ["estimate.json", "report.json"] + names},
          "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def demo(pool=lambda f, j: list(map(f, j))):
    """An invented two-node cell with sensor noise: a new programme, then a repeat of an old one."""
    import random
    cell, fitted, fresh, rng = {"surface_fraction": 0.3, "internal_conductance": 0.5}, tc.Drive(tc.FIT_PLAN), tc.Drive(tc.GATE_PLAN), random.Random(1)

    def record(name, drive, cooling, level):
        skin, core = tc.simulate(cell, drive, cooling, level, {}, False)
        return gate.Record(name, drive.times, drive.current, [v + rng.gauss(0, 0.05) for v in skin], drive.depth), core

    earlier = [record("test 1", fitted, 0.12, 24.5)[0], record("test 2", fitted, 0.24, 25.0)[0]]
    grid = {"surface_fraction": [0.1, 0.2, 0.3, 0.45], "internal_conductance": [0.1, 0.145, 0.2, 0.25, 0.35, 0.5, 0.8, 1.25, 2.5, 5.0]}
    rule = {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "fit_limit_c": 0.15, "min_new_share": 0.25}
    out = {}
    for name, drive, start in (("new programme", fresh, round(tc.GATE_START / tc.DT)), ("repeat of an earlier programme", fitted, round(7000 / tc.DT))):
        test, core = record(name, drive, 0.17, 24.8)
        # this invented cell is made of two nodes, so its core is the average core
        out[name] = {**assess(earlier, test, start, grid, rule, [30, 40, 50], None, "average core", pool), "true_peak_c": max(core[start:])}
    return {"source": "synthetic", "cases": out}


def show(name, r):
    low, high = r["estimate"]["peak_range_c"]
    print(f"{name}: {r['estimate']['hidden']} peak {low:.1f} to {high:.1f} C ({r['estimate']['mass']:.0%} interval)")
    if "true_peak_c" in r:
        print(f"  true peak of this invented cell: {r['true_peak_c']:.1f} C")
    print(f"  {r['claim']}" + (f", failed: {', '.join(r['failed_checks'])}" if r["failed_checks"] else ", all checks passed"))
    if r["estimate"]["leans_on_declared_ends"]:
        print("  The interval leans on the declared limits:", ", ".join(r["estimate"]["leans_on_declared_ends"]))
    for t, v in r["verdicts"].items():
        print(f"  {t} C: {v}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.estimate", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--demo", action="store_true", help="Run two invented cases")
    parser.add_argument("--processes", type=int, default=1)
    a = parser.parse_args(argv)
    if a.demo == bool(a.run_dir):
        parser.error("Give a run folder or --demo")

    def go(pool):
        return demo(pool)["cases"] if a.demo else {"result": run(a.run_dir, pool)}

    if a.processes == 1:
        out = go(lambda f, j: list(map(f, j)))
    else:
        with Pool(a.processes) as p:
            out = go(lambda f, j: p.map(f, j, chunksize=1))
    for name, r in out.items():
        show(name, r)
    print("The checks cannot detect:", *CANNOT_DETECT, sep="\n  - ")


if __name__ == "__main__":
    main()
