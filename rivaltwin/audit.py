"""Freeze what the audit claims about the hidden core, before it is revealed.

Takes a passed charge-state run, refits every grid model inside independently
sourced bounds, keeps those that meet the surface limit, and records

* the range of predicted core peaks,
* a verdict for every threshold on a declared ladder, so no single threshold
  can be picked to suit the result,
* the interval a user of one best-fitting twin would have reported.

It never reads a measured core value.
"""

import argparse
from dataclasses import asdict
import csv
from itertools import product
import json
from math import exp, fsum, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform

from . import chargestate as cs
from .claim import UNCHECKED
from .heatlaws import _linear
from .fixed_screen import _dump
from .thermal import Model
from .warwick import sha256

LAW = "charge_state"


def grid(axes):
    for total, frac, g, h in product(axes["total_capacity_j_per_k"], axes["surface_fraction"],
                                     axes["internal_conductance_w_per_k"], axes["external_conductance_w_per_k"]):
        yield Model(total * (1 - frac), total * frac, g, h)


def verdict(low, high, threshold):
    """What the audit tells a user who must keep the core below threshold."""
    return "safe" if high < threshold else "exceeds" if low >= threshold else "ambiguous"


def cycle_heat_terms(segments, cut):
    """Heat released from the test charge to the end of its discharge, per fitted number."""
    last = segments[-1]
    stop = last.phases[-1][0]
    steps = [b - a for a, b in zip(last.times[cut:stop], last.times[cut + 1:stop + 1])]
    out = [0.0] * len(cs.names(LAW, segments))
    out[1:1 + len(cs.KNOTS)] = [fsum(map(float.__mul__, q[cut:stop], steps)) for q in last.heat]
    return out


def _job(args):
    """Every fit of one thermal model: one, or one per declared total heat."""
    model, segments, cut, rule, terms, heats = args
    table = cs.stacked(model, segments, LAW)
    if heats is None:
        return [_fit(model, table, segments, cut, rule, None)]
    fits = [_fit(model, table, segments, cut, rule, (terms, q, 1e6 / terms[1] ** 2 * len(segments[0].times))) for q in heats]
    for (r, _), q in zip(fits, heats):
        r["cycle_heat_j"] = fsum(map(float.__mul__, terms, r["x"]))
        r["heat_met"] = abs(r["cycle_heat_j"] / q - 1) < 1e-3
    return fits


def _fit(model, table, segments, cut, rule, extra):
    x, edge = cs.solve(table, segments, cut, cs.limits(LAW, segments, rule), rule["nominal_c"], extra)
    fit, test = cs.errors(x, table, segments, cut)
    core = cs.mix(x, table[-1], 1, cut)
    return {"model": asdict(model), "x": x, "at_bound": any(edge), "fit_rmse_c": cs.rms(fit),
            "later_rmse_c": cs.rms(test), "core_peak_c": max(core)}, core


def autocorrelation(residuals):
    e = [v - fsum(residuals) / len(residuals) for v in residuals]
    return fsum(map(float.__mul__, e, e[1:])) / fsum(v * v for v in e)


def peak_standard_errors(model, x, segments, cut, prior=None):
    """Textbook standard errors of the core peak with the thermal model held fixed.

    Returned for independent and for first-order autocorrelated residuals.
    prior=(coefficients, sigma) adds one Gaussian condition on the parameters.
    """
    table = cs.stacked(Model(**model), segments, LAW)
    m = len(x)
    gram = [[0.0] * m for _ in range(m)]
    for j, (cols, s) in enumerate(zip(table, segments)):
        stop = cut if j == len(segments) - 1 else len(s.times)
        for a in range(m):
            for b in range(m):
                if cols[a] is not None and cols[b] is not None:
                    gram[a][b] += fsum(map(float.__mul__, cols[a][0][:stop], cols[b][0][:stop]))
    size = [sqrt(gram[k][k]) for k in range(m)]
    core = cs.mix(x, table[-1], 1, cut)
    k = cut + core.index(max(core))
    slope = [0.0 if c is None else c[1][k] / z for c, z in zip(table[-1], size)]
    fit, _ = cs.errors(x, table, segments, cut)
    noise, rho = fsum(e * e for e in fit) / (len(fit) - m), autocorrelation(fit)
    out = []
    for inflation in (1.0, (1 + rho) / (1 - rho)):
        s2 = noise * inflation
        add = [0.0] * m if prior is None else [t / z * sqrt(s2) / prior[1] for t, z in zip(prior[0], size)]
        v = _linear([[gram[a][b] / size[a] / size[b] + add[a] * add[b] for b in range(m)] for a in range(m)], slope)
        out.append(sqrt(s2 * fsum(a * b for a, b in zip(slope, v))))
    return out, rho, len(fit)


def weighted_interval(values, weights, mass=0.95):
    pairs, total = sorted(zip(values, weights)), sum(weights)
    out, seen, tail = [], 0.0, (1 - mass) / 2
    for goal in (tail, 1 - tail):
        seen = 0.0
        for v, w in pairs:
            seen += w / total
            if seen >= goal - 1e-12:
                out.append(v)
                break
    return out


def run(run_dir, source_run, processes=1):
    d = Path(run_dir)
    declared = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    if json.loads((Path(source_run) / "screen.json").read_text(encoding="utf-8"))["verdict"] != "CONDITIONAL_FAMILY":
        raise ValueError("The source run did not pass its surface screen")
    src, rule, _, segments, cut = cs.load(source_run)
    limit, nominal = rule["rmse_limit_c"], rule["nominal_c"]
    terms, heats, balance = None, None, None
    if "heat_tolerance" in declared:
        balance = json.loads((d / "energy_balance.json").read_text(encoding="utf-8"))["heat_j"]
        tol, terms = declared["heat_tolerance"], cycle_heat_terms(segments, cut)
        heats = [balance, balance * (1 - tol), balance * (1 + tol)]
    jobs = [(m, segments, cut, rule, terms, heats) for m in grid(declared["grid"])]
    if processes == 1:
        fits = list(map(_job, jobs))
    else:
        with Pool(processes) as pool:
            fits = pool.map(_job, jobs, chunksize=6)
    results = [f for group in fits for f in group if f[0].get("heat_met", True)]
    kept = [(r, core) for r, core in results if max(r["fit_rmse_c"], r["later_rmse_c"]) <= limit]
    out = {"models_tried": len(jobs), "fits_evaluated": len(results), "models_admissible": len(kept), "balance_heat_j": balance,
           "surface_peak_c": max(segments[-1].surface[cut:])}
    if len(kept) < 2:
        out["verdict"] = "INSUFFICIENT_CANDIDATES"
        _dump(d / "audit.json", out)
        return out
    chamber = [r["core_peak_c"] for r, _ in kept]
    offset = [r["core_peak_c"] - r["x"][0] + nominal for r, _ in kept]
    low, high = min(chamber + offset), max(chamber + offset)
    nominal_fits = [r for r, _ in results if balance is None or abs(r["cycle_heat_j"] / balance - 1) < 1e-2]
    best = min(nominal_fits, key=lambda r: r["fit_rmse_c"])
    sigma = None if balance is None else balance * declared["heat_tolerance"] / 1.96
    (se, wide), rho, n = peak_standard_errors(best["model"], best["x"], segments, cut, None if balance is None else (terms, sigma))
    effective = n * (1 - rho) / (1 + rho)
    weights = [exp(-0.5 * effective * ((r["fit_rmse_c"] / best["fit_rmse_c"]) ** 2 - 1)
                   - (0.0 if balance is None else 0.5 * ((r["cycle_heat_j"] - balance) / sigma) ** 2)) for r, _ in results]
    p = best["core_peak_c"]
    intervals = {
        "rivaltwin_range": [low, high],
        "best_twin_ci95_independent_errors": [p - 1.96 * se, p + 1.96 * se],
        "best_twin_ci95_autocorrelated_errors": [p - 1.96 * wide, p + 1.96 * wide],
        "likelihood_weighted_grid_95": weighted_interval([r["core_peak_c"] for r, _ in results], weights)}
    a, b, step = declared["threshold_ladder_c"]
    ladder = [a + step * k for k in range(round((b - a) / step) + 1)]
    out.update(verdict="CONDITIONAL_FAMILY", claim=UNCHECKED, best_twin=dict(best, residual_autocorrelation=rho),
               core_peak_if_chamber_c=[min(chamber), max(chamber)], core_peak_if_sensor_offset_c=[min(offset), max(offset)],
               intervals_c=intervals, best_model_outside_admissible=max(best["fit_rmse_c"], best["later_rmse_c"]) > limit,
               decisions={str(t): dict({k: verdict(*v, t) for k, v in intervals.items()},
                                       best_twin=verdict(p, p, t)) for t in ladder})
    for axis, get in (("internal_conductance", lambda m: m["internal_conductance"]),
                      ("total_capacity", lambda m: round(m["core_capacity"] + m["surface_capacity"], 6)),
                      ("surface_fraction", lambda m: round(m["surface_capacity"] / (m["core_capacity"] + m["surface_capacity"]), 6)),
                      ("external_conductance", lambda m: m["external_conductance"])):
        groups = {}
        for r, _ in kept:
            groups.setdefault(get(r["model"]), []).append(r["core_peak_c"])
        out.setdefault("range_by_axis_c", {})[axis] = {str(k): [len(v), min(v), max(v)] for k, v in sorted(groups.items())}
    h = [m.external_conductance for m in grid(declared["grid"])]
    used = [r["model"]["external_conductance"] for r, _ in kept]
    out["external_conductance_reaches_grid_end"] = [min(used) == min(h), max(used) == max(h)]
    _dump(d / "admissible_models.json", [r for r, _ in kept])
    with (d / "core_envelope.csv").open("x", encoding="utf-8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(("time_s", "predicted_core_low_c", "predicted_core_high_c", "best_twin_core_c"))
        best_core = next(core for r, core in results if r is best)
        w.writerows((t, min(v), max(v), c) for t, v, c in zip(segments[-1].times[cut:], zip(*(core for _, core in kept)), best_core))
    _dump(d / "audit.json", out)
    files = [d / k for k in ("protocol.json", "audit.json", "admissible_models.json", "core_envelope.csv")]
    files += [p for p in [d / "energy_balance.json"] + sorted(d.glob("voltage_*.csv")) if p.exists()]
    _dump(d / "manifest.json", {
        "python": platform.python_version(), "files": {p.name: sha256(p) for p in files},
        "source_run": {p.name: sha256(p) for p in sorted(src.glob("observables_*.csv")) + [src / "protocol.json", src / "screen.json"]},
        "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.audit", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("source_run", type=Path, help="Folder of the passed charge-state run")
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    out = run(args.run_dir, args.source_run, args.processes)
    print(json.dumps({"verdict": out["verdict"], "claim": "WITHHELD until rivaltwin.gate passes", "output": "audit.json"}))


if __name__ == "__main__":
    main()
