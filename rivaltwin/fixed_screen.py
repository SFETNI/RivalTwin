"""Screen one record at a fixed ambient temperature, add diagnostics and save a hashed record.

The protocol file must exist before this runs. It is hashed, never written here.
"""

import argparse
import csv
import json
from math import fsum
from pathlib import Path
import platform

from .design import total_capacity
from .pilot import anchors, read_observations, replay, rmse, screen
from .thermal import Model
from .warwick import sha256


def _dump(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as dest:
        json.dump(value, dest, indent=2, allow_nan=False, sort_keys=True)
        dest.write("\n")


def grid_table(obs, ambient, cut):
    """Fit every grid anchor separately, using the pilot's own scaled replay."""
    rows = []
    target = [x - ambient for x in obs.surface_c]
    for model in anchors():
        basis = [s - ambient for _, s in replay(model, obs, ambient, 1.0, len(target))]
        slope = fsum(x * y for x, y in zip(basis[:cut], target)) / fsum(x * x for x in basis[:cut])
        r = min(0.10, max(0.005, slope))
        rows.append((rmse([r * x for x in basis[:cut]], target[:cut]),
                     rmse([r * x for x in basis[cut:]], target[cut:]), slope))
    return rows


def diagnostics(obs, ambient, report):
    n = len(obs.time_s)
    cut = report["fit_rows"]
    model = Model(**report["anchor"])
    pred = [s for _, s in replay(model, obs, ambient, report["resistance_ohm"], n)]
    err = [p - s for p, s in zip(pred, obs.surface_c)]
    held = obs.surface_c[cut - 1]
    grid = grid_table(obs, ambient, cut)
    best = min(g[0] for g in grid)
    near = [g for g in grid if g[0] <= best + 0.05]
    frac = model.surface_capacity / total_capacity(model)
    return pred, {
        "fit_max_abs_error_c": max(map(abs, err[:cut])), "later_max_abs_error_c": max(map(abs, err[cut:])),
        "persistence_later_rmse_c": rmse([held] * (n - cut), obs.surface_c[cut:]),
        "grid": {"anchors": len(grid), "within_0.05_of_best_fit": len(near),
                 "fit_rmse_range_c": [best, max(g[0] for g in grid)],
                 "later_rmse_range_c": [min(g[1] for g in grid), max(g[1] for g in grid)],
                 "later_rmse_range_near_best_c": [min(g[1] for g in near), max(g[1] for g in near)],
                 "unclipped_resistance_range_ohm": [min(g[2] for g in grid), max(g[2] for g in grid)],
                 "anchors_clipped": sum(not 0.005 <= g[2] <= 0.10 for g in grid)},
        "anchor_at_grid_edge": {"total_capacity": round(total_capacity(model), 9) in (50, 80),
                                "surface_fraction": round(frac, 9) in (0.1, 0.2),
                                "internal_conductance": model.internal_conductance in (0.3, 1.0),
                                "external_conductance": model.external_conductance in (0.1, 0.3)},
        "residual_by_tenth_c": [fsum(err[n * k // 10:n * (k + 1) // 10]) / (n * (k + 1) // 10 - n * k // 10)
                                for k in range(10)],
    }


def run(csv_path, run_dir, protocol):
    run_dir = Path(run_dir)
    rule = json.loads(Path(protocol).read_text(encoding="utf-8"))
    ambient, limit = rule["ambient_c"], rule["rmse_limit_c"]
    lo, hi = rule["capacity_sensitivity_j_per_k"]
    obs = read_observations(csv_path)
    report = screen(obs, ambient, limit)
    pred, extra = diagnostics(obs, ambient, report)
    files = [Path(csv_path), Path(protocol)]
    if report["status"] == "conditional_family":
        cut, checks = report["fit_rows"], []
        kept = [c for c in report["candidates"] if lo <= total_capacity(Model(**c["model"])) <= hi]
        extra["capacity_sensitivity"] = {
            "range_j_per_k": [lo, hi], "removed": len(report["candidates"]) - len(kept),
            "later_core_peak_range_c": [kept[0]["later_core_peak_c"], kept[-1]["later_core_peak_c"]] if kept else None}
        traces = run_dir / "traces.csv"
        with traces.open("x", encoding="utf-8", newline="") as dest:
            out = csv.writer(dest, lineterminator="\n")
            out.writerow(("candidate", "time_s", "predicted_core_c", "predicted_surface_c"))
            for j, c in enumerate(report["candidates"]):
                path = list(replay(Model(**c["model"]), obs, ambient, report["resistance_ohm"], len(pred)))
                s = [x[1] for x in path]
                checks.append([rmse(s[:cut], obs.surface_c[:cut]), rmse(s[cut:], obs.surface_c[cut:])])
                out.writerows((j, t, *x) for t, x in zip(obs.time_s, path))
        extra["candidate_rmse_c"] = checks
        files.append(traces)
    else:
        trace = run_dir / "surface_residuals.csv"
        with trace.open("x", encoding="utf-8", newline="") as dest:
            out = csv.writer(dest, lineterminator="\n")
            out.writerow(("time_s", "measured_surface_c", "predicted_surface_c"))
            out.writerows(zip(obs.time_s, obs.surface_c, pred))
        files.append(trace)
    result = {"verdict": report["status"].upper(), "screen": report, "diagnostics": extra}
    _dump(run_dir / "screen.json", result)
    files.append(run_dir / "screen.json")
    code = sorted(Path(__file__).parent.glob("*.py"))
    _dump(run_dir / "manifest.json", {
        "python": platform.python_version(), "system": platform.system(),
        "files": {p.name: sha256(p) for p in files}, "code": {p.name: sha256(p) for p in code}})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.fixed_screen", description=__doc__.split("\n")[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.csv, args.run_dir, args.protocol)
    print(json.dumps({"verdict": result["verdict"], "output": "screen.json"}))


if __name__ == "__main__":
    main()
