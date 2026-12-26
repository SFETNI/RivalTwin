"""Blind benchmark: can the audit judge the core of a cell it does not model correctly?

Three separate stages, so the answer cannot leak into the verdict.

make    A layered cell simulator plays the real cell. Surface readings go to
        observed.json, the true core peaks to sealed.json.
audit   Reads observed.json only. Freezes one core range per method and case.
score   Checks the hashes of both files, then compares.

The simulator shares no thermal code with the two-node model. It has a radial
temperature profile around a hollow centre, resistance that falls when hot,
relaxing diffusion losses, reversible heat, heat lost through the ends, cooling
that grows with temperature, a wandering room temperature, and a surface sensor
that lags, reads low, drifts and is noisy. It is still invented, and was written
by the same author as the audit.
"""

import argparse
import json
from math import exp, fsum, log, pi, sin, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform
import random

from . import chargestate as cs
from . import gate
from . import twocool as tc
from .audit import verdict
from .estimate import HIDDEN, Track, credible, fit, spread, zoom
from .fixed_screen import _dump
from .warwick import sha256

RADIUS, HOLLOW, LENGTH = 10.5e-3, 1.5e-3, 70e-3
SHELLS, STEP = 24, 4.0
# the first 3,900 s calibrate the cooling, then a charge and an 8 A discharge are scored
NEW_PLAN = ((0.0, 600), (-6.0, 1500), (0.0, 1800), (4.0, 2400), (0.0, 1200), (-8.0, 1900), (0.0, 1800))
NEW_START = 3900.0


# extra physics that the severity of a case scales. The layers are always there
EXTRAS = ("diffusion_share", "thermal_softening", "entropy", "end_loss", "convection", "room_wander", "sensor_lag", "sensor_loss", "sensor_drift")


def draw(rng, spec):
    """One invented cell. Each entry of spec is a (low, high) range, uniform in the log if both are positive."""
    out = {}
    for name, (low, high) in spec.items():
        out[name] = low * (high / low) ** rng.random() if low > 0 else low + (high - low) * rng.random()
    return out


def measure(cell, drive, cooling, room, noise, rng):
    """(sensor readings, true centre temperature) of the layered cell."""
    edge = [HOLLOW + (RADIUS - HOLLOW) * k / SHELLS for k in range(SHELLS + 1)]
    volume = [pi * LENGTH * (b * b - a * a) for a, b in zip(edge, edge[1:])]
    mid, whole = [(a + b) / 2 for a, b in zip(edge, edge[1:])], fsum(volume)
    link = [2 * pi * LENGTH * cell["conductivity"] / log(b / a) for a, b in zip(mid, mid[1:])]
    outer = 2 * pi * LENGTH * cell["conductivity"] / log(RADIUS / mid[-1])
    link.append(1 / (1 / outer + 1 / cell["contact"]))
    caps, share = [cell["heat_capacity"] * v for v in volume] + [cell["can_capacity"]], [v / whole for v in volume]
    n, wave = SHELLS + 1, rng.random()
    temp, slow, sensor, wander = [room] * n, 0.0, room, 0.0
    readings, centre = [], []
    for t, i, z in zip(drive.times, drive.current, drive.depth):
        wander += rng.gauss(0, cell["sensor_drift"] * sqrt(tc.DT / 3600))
        readings.append(round(sensor - cell["sensor_loss"] * (sensor - room) + wander + rng.gauss(0, noise), 2))
        centre.append(temp[0])
        base = _law(cell, z)
        for j in range(round(tc.DT / STEP)):
            now = t + j * STEP
            air = room + cell["room_wander"] * sin(2 * pi * (now / 5400 + wave))
            slow += (i - slow) * STEP / cell["relaxation"]
            pull = cooling * (1 + cell["convection"] * max(0.0, temp[-1] - air) / 10)
            diag, rhs, low = [c / STEP for c in caps], [c / STEP * v for c, v in zip(caps, temp)], [0.0] * n
            for k, s in enumerate(share):
                r = base * exp(-cell["thermal_softening"] * (temp[k] - 25))
                heat = r * (i * i + cell["diffusion_share"] * slow * slow) + i * (temp[k] + 273.15) * cell["entropy"] * sin(2 * pi * z)
                diag[k] += cell["end_loss"] * s
                rhs[k] += heat * s + cell["end_loss"] * s * air
            diag[-1] += pull
            rhs[-1] += pull * air
            for k, g in enumerate(link):
                diag[k] += g
                diag[k + 1] += g
                low[k + 1] = -g
            for k in range(1, n):
                f = low[k] / diag[k - 1]
                diag[k] -= f * low[k]
                rhs[k] -= f * rhs[k - 1]
            temp[-1] = rhs[-1] / diag[-1]
            for k in reversed(range(n - 1)):
                temp[k] = (rhs[k] - low[k + 1] * temp[k + 1]) / diag[k]
            sensor += (temp[-1] - sensor) * STEP / (cell["sensor_lag"] + STEP)
    return readings, centre


def _law(cell, z):
    """Smooth resistance over depth of discharge, unlike the audit's straight pieces."""
    return cell["resistance"] * (1 + cell["end_rise"] * exp((z - 1) / 0.12) + 0.25 * exp(-z / 0.08))


def _make(args):
    rule, k = args
    rng = random.Random(f"{rule['seed']}/{k}")
    cell, noise, ratio = draw(rng, rule["cell"]), rule["noise_c"][k % len(rule["noise_c"])], rule["ratios"][k // len(rule["noise_c"]) % len(rule["ratios"])]
    severity = rule["severity"][k // len(rule["noise_c"]) // len(rule["ratios"]) % len(rule["severity"])]
    cell.update({name: cell[name] * severity for name in EXTRAS})
    first = cell.pop("cooling")
    third = first * ratio ** rng.uniform(0.2, 0.8)
    fit, new, tests = tc.Drive(tc.FIT_PLAN), tc.Drive(NEW_PLAN), []
    for drive, h in ((fit, first), (fit, first * ratio), (new, third)):
        tests.append(measure(cell, drive, h, 25 + rng.uniform(-0.5, 0.5), noise, rng))
    start = round(NEW_START / tc.DT)
    return ({"case": k, "stated_noise_c": noise, "surface": [s for s, _ in tests]},
            {"case": k, "ratio": ratio, "severity": severity, "cooling": [first, first * ratio, third], "cell": cell, "true_core_peak_c": max(tests[2][1][start:]),
             "true_surface_gap_c": max(tests[2][1][start:]) - max(tests[2][0][start:])})


def make(run_dir, pool):
    d, rule = _open(run_dir, "observed.json")
    pairs = pool(_make, [(rule, k) for k in range(rule["cases"])])
    _dump(d / "observed.json", [a for a, _ in pairs])
    _dump(d / "sealed.json", [b for _, b in pairs])
    _dump(d / "made.json", {"files": {n: sha256(d / n) for n in ("protocol.json", "observed.json", "sealed.json")}})


def _open(run_dir, product):
    d = Path(run_dir)
    if (d / product).exists():
        raise FileExistsError(f"{product} exists. Use a fresh run folder")
    return d, json.loads((d / "protocol.json").read_text(encoding="utf-8"))


def guess(drive, surface):
    """Starting value for the cooling, from the fall in the last rest and the fixed total capacity."""
    last = max(k for k, i in enumerate(drive.current) if i != 0) + 1
    tail = surface[last:]
    room, n = fsum(surface[:20]) / 20, len(tail)
    a, b = fsum(tail[n // 4:n // 4 + 9]) / 9 - room, fsum(tail[-9:]) / 9 - room
    if a <= 0.2:
        return 0.15
    rate = log(a / max(b, a / 50)) / (tc.DT * (n - 5 - n // 4 - 4))
    return min(0.6, max(0.04, tc.TOTAL * rate))


def joint(args):
    """Joint fit of both earlier tests and the new one, for one grid node."""
    frac, g, data, begin, variance = args
    drives = [tc.Drive(tc.FIT_PLAN)] * 2 + [tc.Drive(NEW_PLAN)]
    return fit(frac, g, [Track(d.times, d.heat, s) for d, s in zip(drives, data)], begin, variance, round(NEW_START / tc.DT))


def refine(data, variance, coarse, rounds=4, side=7):
    """Fits with priors, on a grid fine enough for the posterior."""
    return list(zoom(lambda jobs: [joint((x, y, data, begin, variance)) for x, y, begin in jobs], variance, coarse, rounds, side).values())


def _bayes(args):
    data, coarse, correlated = args
    fits = [f for f in coarse.values() if f]
    if not fits:
        return None
    variance = spread(fits, correlated)
    fits = refine(data, variance, coarse)
    return [credible(fits, variance, which) for which in range(len(HIDDEN))]


def _node(args):
    frac, g, data, top = args
    drive = tc.Drive(tc.FIT_PLAN)
    begin = [guess(drive, s) for s in data[:2]]
    return tc._job((frac, g, data[:2], begin, top)), joint((frac, g, data, begin + [sqrt(begin[0] * begin[1])], None))


def noise_allowance(noise):
    """Noise, plus a systematic error as large as the noise, plus rounding to 0.01 C."""
    return sqrt(2 * noise ** 2 + 0.01 ** 2 / 12)


def _judge(args):
    """Claim gate on all refitted rivals of one case."""
    case, fits, rule, allowance, known, centre = args
    if known:
        low, high = rule["known_conductance"]
        fits = [f for f in fits if low <= f["internal_conductance"] <= high]
    if not fits:
        return {"claim": "BLOCKED", "blocked_by": ["rival_models"], "reason": "No model converged", "fit_limit_c": allowance}
    drive, new, data = tc.Drive(tc.FIT_PLAN), tc.Drive(NEW_PLAN), case["surface"]
    earlier = [gate.Record(f"test {j + 1}", drive.times, drive.current, s, drive.depth) for j, s in enumerate(data[:2])]
    near = tc.rivals([f for f in fits if f["mse"] <= 4 * max(allowance ** 2, fits[0]["mse"])])
    limits = {"rmse_limit_c": rule["gate_limit_c"], "calibration_limit_c": rule["gate_limit_c"] / 2, "fit_limit_c": allowance,
              "min_new_share": 0.25, "cooling_candidates": tc.candidates(near)}
    if known:
        limits["known_limits"] = "internal conductance"
    out = gate.check(tc.rivals(fits, centre), earlier, gate.Record("new test", new.times, new.current, data[2], new.depth), round(NEW_START / tc.DT), limits)
    row = {"claim": out["claim"], "blocked_by": out["blocked_by"], "reason": out["checks"]["rival_models"]["reason"], "fit_limit_c": allowance}
    if out["claim"] == "ALLOWED":
        row["range_c"] = out["hidden_peak_range_c"]
    return row


def audit(run_dir, pool):
    """Freeze one core range per method. Never opens sealed.json."""
    d, rule = _open(run_dir, "verdicts.json")
    cases, axes = json.loads((d / "observed.json").read_text(encoding="utf-8")), tc.axes(rule)
    limits = [{name: max(noise_allowance(c["stated_noise_c"]), floor) for name, (floor, *_) in rule["gates"].items()} for c in cases]
    done = pool(_node, [(f, g, c["surface"], max(a.values())) for c, a in zip(cases, limits) for f, g in axes])
    group = [done[k * len(axes):(k + 1) * len(axes)] for k in range(len(cases))]
    pairs = [sorted((a for a, _ in g if a), key=lambda f: f["mse"]) for g in group]
    names = list(rule["gates"])
    judged = pool(_judge, [(c, f, rule, a[n], *rule["gates"][n][1:]) for c, f, a in zip(cases, pairs, limits) for n in names])
    inside = lambda g: rule["known_conductance"][0] <= g <= rule["known_conductance"][1]
    kinds = [(correlated, known) for correlated in (False, True) for known in (False, True)]
    bayes = pool(_bayes, [(c["surface"], {a: b for a, (_, b) in zip(axes, g) if inside(a[1]) or not known}, correlated)
                          for c, g in zip(cases, group) for correlated, known in kinds])
    out = []
    for k, (c, g, two) in enumerate(zip(cases, group, pairs)):
        fits = [b for _, b in g if b]
        best = min(fits, key=lambda f: f[0])
        close = [(f[2], a[1]) for a, (_, f) in zip(axes, g) if f and f[0] <= gate.SLACK ** 2 * best[0]]
        ranges = {}
        for which, label in enumerate(HIDDEN):
            every, limited = [p[which] for p, _ in close], [p[which] for p, conductance in close if inside(conductance)]
            ranges[f"best model, {label}"] = [best[2][which]] * 2
            ranges[f"close fits, {label}"] = [min(every), max(every)]
            ranges[f"close fits, known limit, {label}"] = [min(limited), max(limited)] if limited else None
            for j, (correlated, known) in enumerate(kinds):
                found = bayes[k * len(kinds) + j]
                ranges["bayes" + ", correlated" * correlated + ", known limit" * known + f", {label}"] = found and found[which]
        out.append({"case": c["case"], "stated_noise_c": c["stated_noise_c"], "surface_peak_c": max(c["surface"][2][round(NEW_START / tc.DT):]),
                    "two_test_rmse_c": sqrt(two[0]["mse"]) if two else None, "joint_rmse_c": sqrt(best[0] / best[1]), "residual_correlation": best[5],
                    "gate": {n: judged[k * len(names) + j] for j, n in enumerate(names)},
                    "ranges_c": ranges})
    _dump(d / "verdicts.json", out)
    _dump(d / "frozen.json", {"python": platform.python_version(), "files": {n: sha256(d / n) for n in ("protocol.json", "observed.json", "verdicts.json")},
                              "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})


def stretch(r, factor):
    """The interval widened about its middle. A single value gets the factor as a margin in deg C."""
    mid, half = (r[0] + r[1]) / 2, ((r[1] - r[0]) / 2 or 1.0) * factor
    return [mid - half, mid + half]


def methods(row, rule):
    """{method: range, or None where it gives no answer}."""
    out = {f"rivaltwin, {n}": g.get("range_c") for n, g in row["gate"].items()}
    out.update(row["ranges_c"])
    gated = row["gate"][rule["primary"]]["claim"] == "ALLOWED"
    for name, factor in rule.get("widen", {}).items():
        out[f"{name}, widened"] = row["ranges_c"][name] and stretch(row["ranges_c"][name], factor)
    for name in rule.get("behind_gate", []):
        out[f"{name}, behind the gate"] = out[name] if gated else None
    return out


def tally(rows, truths, rule):
    """Scores per method over all cases and all thresholds.

    Thresholds lie at declared steps above the highest surface reading, so they
    do not depend on the truth. A false "safe" is a threshold declared safe
    that the true core reached.
    """
    out = {}
    for row, truth in zip(rows, truths):
        for name, r in methods(row, rule).items():
            t = out.setdefault(name, {"cases": 0, "answered": 0, "holds_truth": 0, "too_low": 0, "too_high": 0, "widths": [], "thresholds": 0,
                                      "safe": 0, "exceeds": 0, "false_safe": 0, "false_exceeds": 0, "cases_with_false_safe": 0})
            t["cases"] += 1
            t["thresholds"] += len(rule["threshold_steps_c"])
            if r is None:
                continue
            t["answered"] += 1
            t["too_low"] += r[1] < truth
            t["too_high"] += r[0] > truth
            t["holds_truth"] += r[0] <= truth <= r[1]
            t["widths"].append(r[1] - r[0])
            wrong = 0
            for step in rule["threshold_steps_c"]:
                line = row["surface_peak_c"] + step
                say = verdict(*r, line)
                t["safe"] += say == "safe"
                t["exceeds"] += say == "exceeds"
                wrong += say == "safe" and truth >= line
                t["false_exceeds"] += say == "exceeds" and truth < line
            t["false_safe"] += wrong
            t["cases_with_false_safe"] += wrong > 0
    for t in out.values():
        w = sorted(t.pop("widths"))
        t["median_width_c"] = w[len(w) // 2] if w else None
        t["decided_share"] = (t["safe"] + t["exceeds"]) / t["thresholds"]
        t["correct_share"] = (t["safe"] + t["exceeds"] - t["false_safe"] - t["false_exceeds"]) / t["thresholds"]
    return out


def score(run_dir):
    d, rule = _open(run_dir, "score.json")
    frozen, made = (json.loads((d / n).read_text(encoding="utf-8")) for n in ("frozen.json", "made.json"))
    for record in (frozen, made):
        for name, digest in record["files"].items():
            if sha256(d / name) != digest:
                raise ValueError(f"{name} changed after it was frozen")
    rows, sealed = (json.loads((d / n).read_text(encoding="utf-8")) for n in ("verdicts.json", "sealed.json"))
    if [r["case"] for r in rows] != [s["case"] for s in sealed]:
        raise ValueError("Verdicts and truth list different cases")
    truths = [s["true_core_peak_c"] for s in sealed]
    out = {"source": "synthetic", "all": tally(rows, truths, rule)}
    for key, value in (("noise", lambda r, s: r["stated_noise_c"]), ("cooling_ratio", lambda r, s: s["ratio"]), ("severity", lambda r, s: s["severity"])):
        levels = sorted({value(r, s) for r, s in zip(rows, sealed)})
        out[f"by_{key}"] = {str(v): tally(*zip(*[(r, s["true_core_peak_c"]) for r, s in zip(rows, sealed) if value(r, s) == v]), rule) for v in levels}
    _dump(d / "score.json", out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.bench", description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("make", "audit", "score"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--processes", type=int, default=1)
    a = parser.parse_args(argv)
    if a.stage == "score":
        for name, t in score(a.run_dir)["all"].items():
            print(f"{name:48} answered {t['answered']:3}/{t['cases']}  too low {t['too_low']:3}  decided {t['decided_share']:.2f}  false safe {t['false_safe']}")
        return
    stage = make if a.stage == "make" else audit
    if a.processes == 1:
        stage(a.run_dir, lambda f, j: list(map(f, j)))
    else:
        with Pool(a.processes) as p:
            stage(a.run_dir, lambda f, j: p.map(f, j, chunksize=max(1, min(6, len(j) // a.processes // 4))))
    print(f"{a.stage} done")


if __name__ == "__main__":
    main()
