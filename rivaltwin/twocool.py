"""Invented-data study: how much does a second cooling say about a hidden core?

Part 1 asks how different two coolings must be to narrow the core range.
Part 2 analyses cells that break the two-node model. All refitted rivals go
through the claim gate, whose range is compared with the true core of a new test. No measured data are used anywhere.

For every capacity split and internal conductance, both coolings, both levels
and four resistances are optimised. A model is admissible if its mean squared
surface error stays within the declared allowance. The first cooling is then
scanned away from its optimum with everything else refitted, and at each scan
point the core peak is stretched over the remaining, nearly linear parameters.
Resistances stay nonnegative throughout.
Total capacity is fixed, because scaling capacities, conductances and heat
together changes no temperature.
"""

import argparse
from array import array
from itertools import product
import json
from math import exp, fsum, log, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform
import random

from . import chargestate as cs
from . import gate
from .heatlaws import _linear
from .fixed_screen import _dump
from .thermal import Model
from .warwick import sha256

DT, TOTAL, CHARGE, NOMINAL = 20.0, 50.0, 17400.0, 25.0
SCAN = (0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.23, 0.32, 0.45, 0.64, 0.9, 1.2)
FIT_PLAN = ((0.0, 600), (-5.0, 3400), (0.0, 3000), (3.4, 5000), (0.0, 2000))
GATE_PLAN = ((0.0, 600), (-8.0, 1200), (0.0, 1800), (4.0, 2400), (0.0, 1200), (-3.0, 5400), (0.0, 1800))
GATE_START = 3600.0
RESISTANCE = (0.04, 0.055, 0.065, 0.115)


class Drive:
    """Current programme at fixed spacing, with depth of discharge and heat per knot."""

    def __init__(self, plan):
        self.current = [i for i, s in plan for _ in range(round(s / DT))]
        self.times, self.depth, z = [DT * k for k in range(len(self.current))], [], 0.0
        for i in self.current:
            self.depth.append(z)
            z = min(1.0, max(0.0, z - i * DT / CHARGE))
        self.heat = [array("d", (a * i * i for a, i in zip(w, self.current))) for w in cs.hats(self.depth)]
        self.free = False

    def power(self, scale=1.0):
        return [scale * v for v in cs.mix(RESISTANCE, [[q] for q in self.heat], 0)]


def chain(cell):
    """Capacities from centre to surface and the conductances between them."""
    f, g = cell["surface_fraction"], cell["internal_conductance"]
    if not cell.get("shells"):
        return [TOTAL * (1 - f), TOTAL * f], [g], [1.0, 0.0]
    n = cell["shells"]
    edge = [k / n for k in range(n + 1)]
    share = [b * b - a * a for a, b in zip(edge, edge[1:])]
    mid = [(a + b) / 2 for a, b in zip(edge, edge[1:])]
    # a uniformly heated cylinder with 4 pi k L = g has the same steady core rise as two nodes with g
    inner = [g / 2 / log(b / a) for a, b in zip(mid, mid[1:])]
    caps = [TOTAL * (1 - f) * s for s in share] + [TOTAL * f]
    return caps, inner + [g / 2 / log(1 / mid[-1])], share + [0.0]


def simulate(cell, drive, cooling, level, case, second, substep=1.0):
    """(surface, core) of an invented cell. Backward Euler on a chain of nodes."""
    caps, inner, share = chain(cell)
    n, m = len(caps), round(DT / substep)
    x, surface, core = [level] * n, [], []
    power = drive.power(1 + (case.get("resistance_growth", 0.0) if second else 0.0))
    length = drive.times[-1]
    gain = 1 - (case.get("sensor_loss", 0.0) if second else 0.0)
    for t, q in zip(drive.times, power):
        surface.append(level + gain * (x[-1] - level))
        core.append(x[0])
        for j in range(m):
            u = (t + j * substep) / length
            h = cooling * (1 + case.get("cooling_drift", 0.0) * u)
            ambient = level + case.get("ambient_drift", 0.0) * u
            low, diag = [0.0] * n, [c / substep for c in caps]
            rhs = [c / substep * v + q * s for c, v, s in zip(caps, x, share)]
            diag[-1] += h
            rhs[-1] += h * ambient
            for k, g in enumerate(inner):
                diag[k] += g
                diag[k + 1] += g
                low[k + 1] = -g
            for k in range(1, n):
                r = low[k] / diag[k - 1]
                diag[k] -= r * low[k]
                rhs[k] -= r * rhs[k - 1]
            x[-1] = rhs[-1] / diag[-1]
            for k in reversed(range(n - 1)):
                x[k] = (rhs[k] - low[k + 1] * x[k + 1]) / diag[k]
    return surface, core


def _columns(model, drive):
    return [cs.respond(model, drive.times, q) for q in drive.heat]


def profile(frac, g, drive, data, start, held=False):
    """Best fit for one capacity split and internal conductance.

    held keeps the first cooling at its starting value. Returns (mean squared
    error, core peak of the first test, its stretch per unit of error downward
    and upward limits, coolings, resistances) or None if it does not converge or
    needs a negative resistance.
    """
    n, logs = len(drive.times), [log(h) for h in start]
    K, eps = len(cs.KNOTS), 1e-4
    r = None
    for _ in range(25):
        m = 2 + 2 + K
        gram, rhs, parts, square = [[0.0] * m for _ in range(m)], [0.0] * m, [], 0.0
        build = []
        for j in (0, 1):
            base = _columns(Model(TOTAL * (1 - frac), TOTAL * frac, g, exp(logs[j])), drive)
            near = base if held and j == 0 else _columns(Model(TOTAL * (1 - frac), TOTAL * frac, g, exp(logs[j] + eps)), drive)
            build.append((base, near))
        if r is None:
            r = _start(build, data, K)
            if r is None:
                return None
        for j, (base, near) in enumerate(build):
            slope = [[fsum(a * (q[w][k] - p[w][k]) for a, p, q in zip(r, base, near)) / eps for k in range(n)] for w in (0, 1)]
            cols = {j: slope[0], 2 + j: [1.0] * n, **{4 + i: c[0] for i, c in enumerate(base)}}
            y = [v - NOMINAL for v in data[j]]
            shifted = [v + logs[j] * s for v, s in zip(y, slope[0])]
            square += fsum(v * v for v in shifted)
            for a, u in cols.items():
                rhs[a] += fsum(map(float.__mul__, u, shifted))
                for b, v in cols.items():
                    if b >= a:
                        gram[a][b] += fsum(map(float.__mul__, u, v))
            parts.append((base, slope))
        if held:  # no slope was built for it, so it only needs a unit row
            gram[0][0], rhs[0] = 1.0, logs[0]
        size = [sqrt(gram[k][k]) for k in range(m)]
        if min(size) == 0:
            return None
        norm = [[gram[min(a, b)][max(a, b)] / size[a] / size[b] for b in range(m)] for a in range(m)]
        x = _linear(norm, [v / s for v, s in zip(rhs, size)])
        if x is None:
            return None
        x = [v / s for v, s in zip(x, size)]
        move = [min(0.5, max(-0.5, x[j] - logs[j])) for j in (0, 1)]
        logs = [a + b for a, b in zip(logs, move)]
        r = x[4:]
        if max(map(abs, move)) < (1e-4 if held else 1e-6):
            break
    else:
        return None
    if min(r) < 0:
        return None
    level = x[2:4]
    pred = [[level[j] + v for v in cs.mix(r, parts[j][0], 0)] for j in (0, 1)]
    mse = fsum((p + NOMINAL - v) ** 2 for a, b in zip(pred, data) for p, v in zip(a, b)) / (2 * n)
    core = cs.mix(r, parts[0][0], 1)
    k = max(range(n), key=core.__getitem__)
    c = [parts[0][1][1][k], 0.0, 1.0, 0.0] + [q[1][k] for q in parts[0][0]]
    v = _linear(norm, [a / s for a, s in zip(c, size)])
    reach = sqrt(max(0.0, fsum(a * b / s for a, b, s in zip(c, v, size))) * 2 * n)
    # per unit of spare error the resistances move by turn, so stop where one reaches zero
    turn = [q / z / (reach or 1.0) * 2 * n for q, z in zip(v[4:], size[4:])]
    stop = [min([a / abs(b) for a, b in zip(r, turn) if b * sign < 0] or [float("inf")]) for sign in (-1, 1)]
    reach = reach, stop[0], stop[1]
    return mse, NOMINAL + level[0] + core[k], reach, [exp(q) for q in logs], r


def _start(build, data, K):
    """Levels and resistances for fixed cooling."""
    m = 2 + K
    gram, rhs = [[0.0] * m for _ in range(m)], [0.0] * m
    for j, (base, _) in enumerate(build):
        cols = {j: [1.0] * len(data[j]), **{2 + i: c[0] for i, c in enumerate(base)}}
        for a, u in cols.items():
            rhs[a] += fsum(p * (v - NOMINAL) for p, v in zip(u, data[j]))
            for b, w in cols.items():
                gram[a][b] += fsum(map(float.__mul__, u, w))
    size = [sqrt(gram[k][k]) for k in range(m)]
    x = _linear([[gram[a][b] / size[a] / size[b] for b in range(m)] for a in range(m)], [v / s for v, s in zip(rhs, size)])
    return x and [v / s for v, s in zip(x[2:], size[2:])]


def _job(args):
    """Optimum and scan for one capacity split and internal conductance."""
    frac, g, data, start, top = args
    drive = Drive(FIT_PLAN)
    got = profile(frac, g, drive, data, start)
    if got is None:
        return None
    points, ends = [got[:3]], []
    for sign in (-1, 1):
        near, size = got[3], len(points)
        for step in SCAN if got[0] <= top ** 2 else ():
            move = got[3][0] * exp(sign * step)
            here = profile(frac, g, drive, data, [move, near[1] * move / near[0]], held=True)
            if here is None or here[0] > top ** 2:
                break
            near = here[3]
            points.append(here[:3])
            last = here
        if len(points) > size:
            ends.append(last[3:])
    # at the optimum itself only the held stretch is trusted
    still = profile(frac, g, drive, data, got[3], held=True)
    points[0] = still[:3] if still else (got[0], got[1], (0.0, 0.0, 0.0))
    return {"surface_fraction": frac, "internal_conductance": g, "mse": got[0], "core_peak_c": got[1], "points": points,
            "cooling": got[3], "resistances": got[4], "ends": ends}


def rivals(fits, centre=1.0):
    """Every fitted model for the claim gate, best first, with both ends of its cooling scan."""
    out = []
    for f in sorted((f for f in fits if f), key=lambda f: f["mse"]):
        for cooling, r in [(f["cooling"], f["resistances"])] + f["ends"]:
            s = f["surface_fraction"]
            out.append((gate.TwoNodeTwin(TOTAL * (1 - s), TOTAL * s, f["internal_conductance"], r, [22.0, 28.0], centre=centre), cooling))
    return out


def candidates(models):
    """Cooling values for the gate, 10 % apart or closer, past everything the models were fitted with."""
    known = [c for _, cooling in models for c in cooling]
    low, high = min(known) / 1.35, max(known) * 1.35
    steps = max(4, 1 + int(log(high / low) / log(1.1)))
    return [low * (high / low) ** (k / steps) for k in range(steps + 1)]


def core_range(fits, allowance):
    """Lowest and highest first-test core peak over all models with mse up to allowance squared.

    Followed by the number of models and the internal conductances at both ends.
    """
    ends, used = [], 0
    for f in fits:
        used += f["mse"] <= allowance ** 2
        for mse, peak, (reach, down, up) in f["points"]:
            if mse <= allowance ** 2:
                spare = sqrt(allowance ** 2 - mse)
                ends.append((peak - reach * min(spare, down), peak + reach * min(spare, up), f["internal_conductance"]))
    if not ends:
        return None
    low, high = min(ends, key=lambda e: e[0]), max(ends, key=lambda e: e[1])
    return [low[0], high[1], used, low[2], high[2]]


def axes(rule):
    return list(product(rule["grid"]["surface_fraction"], rule["grid"]["internal_conductance"]))


def part_one(rule, pool):
    drive, out, jobs, keys = Drive(FIT_PLAN), [], [], []
    for name, cell in rule["cells"].items():
        for ratio in rule["ratios"]:
            pair = [cell["cooling"], cell["cooling"] * ratio]
            m = [Model(TOTAL * (1 - cell["surface_fraction"]), TOTAL * cell["surface_fraction"], cell["internal_conductance"], h) for h in pair]
            both = [cs.mix(RESISTANCE, _columns(q, drive), w) for q in m for w in (0, 1)]
            data = [[level + v for v in s] for level, s in zip(rule["levels_c"], (both[0], both[2]))]
            keys.append((name, ratio, rule["levels_c"][0] + max(both[1]), max(data[0])))
            jobs += [(f, g, data, pair, max(rule["sensor_errors_c"])) for f, g in axes(rule)]
    done, size = pool(_job, jobs), len(axes(rule))
    for k, (name, ratio, truth, surface) in enumerate(keys):
        fits = [f for f in done[k * size:(k + 1) * size] if f]
        out.append({"cell": name, "ratio": ratio, "true_core_peak_c": truth, "surface_peak_c": surface, "converged": len(fits),
                    "range_c": {str(e): core_range(fits, e) for e in rule["sensor_errors_c"]}})
    return out


def _case(args):
    """Invented measurements for one wrong-model case, and the gate record."""
    cell, case, ratio, levels, noise, seed = args
    rng = random.Random(seed)
    shape = {**cell, **({"shells": case["shells"]} if "shells" in case else {})}
    blur = lambda s: [round(v + rng.gauss(0, noise), 1) for v in s]
    drive, tests = Drive(FIT_PLAN), []
    for second, h in ((False, cell["cooling"]), (True, cell["cooling"] * ratio)):
        tests.append(simulate(shape, drive, h, levels[second], case, second))
    last, inner = simulate(shape, Drive(GATE_PLAN), cell["cooling"] * sqrt(ratio), levels[2], case, True)
    return [blur(s) for s, _ in tests], max(tests[0][1]), blur(last), max(inner[round(GATE_START / DT):])


def _gate(args):
    fits, data, last, truth, allowance, limit = args
    drive, final = Drive(FIT_PLAN), Drive(GATE_PLAN)
    earlier = [gate.Record(f"test {j + 1}", drive.times, drive.current, s, drive.depth) for j, s in enumerate(data)]
    record, models = gate.Record("new test", final.times, final.current, last, final.depth), rivals(fits)
    near = rivals([f for f in fits if f["mse"] <= 4 * max(allowance ** 2, fits[0]["mse"])])
    rule = {"rmse_limit_c": limit, "calibration_limit_c": limit / 2, "fit_limit_c": allowance, "min_new_share": 0.25,
            "cooling_candidates": candidates(near)}
    out = gate.check(models, earlier, record, round(GATE_START / DT), rule)
    row = {"claim": out["claim"], "blocked_by": out["blocked_by"], "rival_models": out["checks"]["rival_models"],
           "test_rmse_c": out["checks"]["surface_limit"]["test_rmse_c"], "true_core_peak_c": truth}
    if out["claim"] == "ALLOWED":
        low, high = out["hidden_peak_range_c"]
        row.update(range_c=[low, high], models=out["models_in_range"], miss_c=max(0.0, low - truth, truth - high))
    return row


def part_two(rule, pool):
    noise, allowance = rule["noise_c"], sqrt(rule["noise_c"] ** 2 + rule["noise_c"] ** 2 + 0.1 ** 2 / 12)
    keys = [(c, k, s) for c in rule["cells"] for k in rule["cases"] for s in rule["seeds"]]
    made = pool(_case, [(rule["cells"][c], rule["cases"][k], rule["case_ratio"], rule["levels_c"], noise, f"{c}/{k}/{s}") for c, k, s in keys])
    size = len(axes(rule))
    done = pool(_job, [(f, g, data, [rule["cells"][c]["cooling"], rule["cells"][c]["cooling"] * rule["case_ratio"]], allowance)
                       for (c, _, _), (data, *_) in zip(keys, made) for f, g in axes(rule)])
    fits = [sorted((f for f in done[k * size:(k + 1) * size] if f), key=lambda q: q["mse"]) for k in range(len(keys))]
    best = [f[0] for f in fits]
    limits = rule["gate_limits_c"]
    gates = pool(_gate, [(f, data, last, inner, allowance, limit) for f, (data, _, last, inner) in zip(fits, made) for limit in limits])
    out = []
    for n, ((c, k, s), (_, truth, *_), f, b) in enumerate(zip(keys, made, fits, best)):
        claimed = core_range(f, allowance)
        miss = None if claimed is None else max(0.0, claimed[0] - truth, truth - claimed[1])
        out.append({"cell": c, "case": k, "seed": s, "true_core_peak_c": truth, "best_fit_rmse_c": sqrt(b["mse"]), "best_core_peak_c": b["core_peak_c"],
                    "claimed_range_c": claimed, "miss_c": miss, "gate": {str(q): g for q, g in zip(limits, gates[n * len(limits):])}})
    return allowance, out


def outcome(row, limit, harmful):
    """What the user would have been told about the new test, and whether it was wrong."""
    g = row["gate"][str(limit)]
    if g["claim"] == "BLOCKED":
        return "blocked"
    return "WRONG AND ALLOWED" if g["miss_c"] > harmful else "right and allowed"


def run(run_dir, processes=1):
    d = Path(run_dir)
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    if (d / "study.json").exists():
        raise FileExistsError("study.json exists. Use a fresh run folder")

    def go(pool):
        first = part_one(rule, pool)
        allowance, second = part_two(rule, pool)
        return first, allowance, second

    if processes == 1:
        first, allowance, second = go(lambda f, j: list(map(f, j)))
    else:
        with Pool(processes) as p:
            first, allowance, second = go(lambda f, j: p.map(f, j, chunksize=max(1, min(12, len(j) // processes // 4))))
    e, bar = str(rule["realistic_error_c"]), rule["width_bar_c"]
    width = {(r["cell"], r["ratio"]): r["range_c"][e][1] - r["range_c"][e][0] for r in first if r["range_c"][e]}
    enough = [r for r in rule["ratios"] if r > 1 and all(width[c, r] <= min(bar, width[c, 1] / 2) for c in rule["cells"])]
    harm = rule["harmful_miss_c"]
    table = {}
    for row in second:
        for q in rule["gate_limits_c"]:
            t = table.setdefault(row["case"], {}).setdefault(str(q), {})
            o = outcome(row, q, harm)
            t[o] = t.get(o, 0) + 1
    out = {"source": "synthetic", "part_one": first, "smallest_sufficient_ratio": min(enough) if enough else None,
           "part_two_allowance_c": allowance, "part_two": second, "outcomes": table,
           "silent_failures": {str(q): sum(v[str(q)].get("WRONG AND ALLOWED", 0) for v in table.values()) for q in rule["gate_limits_c"]}}
    _dump(d / "study.json", out)
    _dump(d / "manifest.json", {"python": platform.python_version(), "files": {n: sha256(d / n) for n in ("protocol.json", "study.json")},
                                "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.twocool", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--processes", type=int, default=1)
    a = parser.parse_args(argv)
    out = run(a.run_dir, a.processes)
    print(json.dumps({"smallest_sufficient_ratio": out["smallest_sufficient_ratio"], "silent_failures": out["silent_failures"]}))


if __name__ == "__main__":
    main()
