"""Replay frozen models on a reference test with a different current programme.

The table differs from the ageing one: labels are MATLAB categoricals, current
has no unit in its header, and temperatures sit on a separate 10 Hz logger clock
with an unknown start. Only that offset and one constant level are estimated,
on a calibration window. Thermal parameters and heat law stay as they were.
"""

import argparse
from array import array
from bisect import bisect_left
import csv
from dataclasses import asdict
import json
from math import fsum, isfinite, sqrt
from multiprocessing import Pool
from pathlib import Path
import platform

from . import chargestate as cs
from .audit import verdict
from .claim import UNCHECKED
from .mat5 import MatFile, MatFormatError, Table
from .fixed_screen import _dump
from .thermal import Model
from .warwick import AdapterError, _vector, sha256

NEEDED = ("CellName", "Condition", "Sensor", "Status", "ProgTime", "Current", "TimeTemp", "SurfTemp_C_")
CC, CV, REST = 1, 2, 3


def _categories(mat, node):
    name, props = mat.properties(node)
    if name != "categorical":
        raise AdapterError("Expected categorical labels")
    names = [c.text() for c in props["categoryNames"].cells()]
    codes = props["codes"].numbers()
    if min(codes) < 1 or max(codes) > len(names):
        raise AdapterError("Undefined category")
    return [names[k - 1] for k in codes]


def extract(path, cell, block=0):
    """Cycler rows (s, A, step kind) and logger rows (s, deg C) on their own clocks."""
    try:
        mat = MatFile(Path(path).read_bytes())
        if len(mat.variables) != 1:
            raise AdapterError("Expected exactly one variable")
        table = Table(mat, next(iter(mat.variables.values())))
        for h in NEEDED:
            if table.headers.count(h) != 1:
                raise AdapterError(f"Need exactly one column {h}")
        for word in ("surf", "current", "timetemp"):
            if sum(word in h.casefold().replace("_", "") for h in table.headers) != 1:
                raise AdapterError(f"Ambiguous channel names for {word}")
        names, condition, sensor = (_categories(mat, table.column(h)) for h in NEEDED[:3])
        if names.count(cell) != 1:
            raise AdapterError("Requested cell not found once")
        row = names.index(cell)
        if not (condition[row].startswith("Instrum") and sensor[row].startswith("Thermocoup")):
            raise AdapterError("Requested cell is not instrumented")
        part = {h: table.column(h).cells()[row].cells()[block] for h in NEEDED[3:]}
        t, i, kind, surface = (_vector(part[h], h).numbers() for h in ("ProgTime", "Current", "Status", "SurfTemp_C_"))
        name, props = mat.properties(part["TimeTemp"])
        if name != "duration":
            raise AdapterError("TimeTemp is not a MATLAB duration")
        clock = [x / 1000 for x in _vector(props["millis"], "TimeTemp").numbers()]
    except (MatFormatError, IndexError) as exc:
        raise AdapterError(f"Unreadable table: {type(exc).__name__}") from None
    if not len(t) == len(i) == len(kind) or len(clock) != len(surface):
        raise AdapterError("Columns differ in length")
    if any(b <= a or b - a > 1.5 for a, b in zip(t, t[1:])):
        raise AdapterError("Cycler clock is not continuous")
    if any(abs(b - a - 0.1) > 0.001 for a, b in zip(clock, clock[1:])) or clock[0] != 0:
        raise AdapterError("Logger clock is not a continuous 10 Hz record from zero")
    if not all(map(isfinite, t)) or not all(map(isfinite, i)) or not set(kind) <= {CC, CV, REST}:
        raise AdapterError("Missing or unknown cycler values")
    if max(map(abs, i)) < 1000 or max(map(abs, i)) > 20000:
        raise AdapterError("Current does not look like mA")
    if any(k == REST and abs(x) > 50 for x, k in zip(i, kind)):
        raise AdapterError("Step kinds disagree with current")
    assert not any("core" in h.casefold() for h in table.requested)
    return [(a, b / 1000, int(k)) for a, b, k in zip(t, i, kind)], list(zip(clock, surface)), table.requested


def steps(rows):
    """(kind, first row, end row), split where the kind or the sign of current changes."""
    out, start = [], 0
    label = lambda r: (r[2], 0 if abs(r[1]) < 0.05 else 1 if r[1] > 0 else -1)
    for k in range(1, len(rows) + 1):
        if k == len(rows) or label(rows[k]) != label(rows[start]):
            out.append((*label(rows[start]), start, k))
            start = k
    return out


def depth(rows, reference):
    """Depth of discharge, zero at the end of every constant-voltage step."""
    total = [0.0]
    for a, b in zip(rows, rows[1:]):
        total.append(total[-1] - a[1] * (b[0] - a[0]))
    full = [end - 1 for kind, _, _, end in steps(rows) if kind == CV]
    if not full:
        raise AdapterError("No full charge in the reference test")
    z, j = [], -1
    for k in range(len(rows)):
        while j + 1 < len(full) and full[j + 1] <= k:
            j += 1
        z.append(min(1.0, max(0.0, (total[k] - total[full[max(j, 0)]]) / reference)))
    return z


def prepare(rows, reference):
    """Kept times and, per knot, the heat integral between them divided by the step."""
    weights = cs.hats(depth(rows, reference))
    keep = [0]
    for k in range(1, len(rows)):
        if rows[k][0] - rows[keep[-1]][0] >= 0.5:
            keep.append(k)
    heat = []
    for w in weights:
        out = array("d")
        for a, b in zip(keep, keep[1:]):
            joules = fsum(w[k] * rows[k][1] ** 2 * (rows[k + 1][0] - rows[k][0]) for k in range(a, b))
            out.append(joules / (rows[b][0] - rows[a][0]))
        out.append(0.0)
        heat.append(out)
    return keep, [rows[k][0] for k in keep], heat


def main_discharge(rows, reference):
    """First 5 A discharge after a full charge, with the rest that follows it."""
    s = steps(rows)
    charged = False
    for j, (kind, sign, a, b) in enumerate(s[:-1]):
        charged = charged or kind == CV
        if charged and kind == CC and sign < 0 and 4.5 < -rows[(a + b) // 2][1] < 5.5 and s[j + 1][0] == REST:
            moved = fsum(-rows[k][1] * (rows[k + 1][0] - rows[k][0]) for k in range(a, b))
            if abs(moved / reference - 1) > 0.10:
                raise AdapterError("Discharge capacity disagrees with the ageing record, check the current unit")
            return a, s[j + 1][3], moved
    raise AdapterError("No 5 A discharge after a full charge")


def sample(surface, times, offset):
    """Nearest 10 Hz reading for each time, None outside the log or if missing."""
    out = []
    for t in times:
        k = round((t + offset) * 10)
        v = surface[k] if 0 <= k < len(surface) else None
        out.append(v if v is not None and isfinite(v) else None)
    return out


def level_fit(rise, measured, bounds):
    """Bounded constant level and RMSE for a fixed rise."""
    d = [m - r for r, m in zip(rise, measured) if m is not None]
    if len(d) < 0.99 * len(rise):
        return None, float("inf")
    level = min(bounds[1], max(bounds[0], fsum(d) / len(d)))
    return level, sqrt(fsum((x - level) ** 2 for x in d) / len(d))


def rise(fit, times, heat):
    q = [0.0] * len(times)
    for r, w in zip(fit["x"][1:1 + len(cs.KNOTS)], heat):
        q = [a + r * b for a, b in zip(q, w)]
    return cs.respond(Model(**fit["model"]), times, q)[0]


def coarse_offset(up, times, surface, cut, bounds):
    """Scan the whole admissible offset range and insist on one clear minimum."""
    t, u = times[:cut:10], up[:cut:10]
    top = (len(surface) - 1) / 10 - times[-1]
    grid = [60.0 * k for k in range(int(top // 60) + 1)]
    if len(grid) < 3:
        raise AdapterError("Logger record is too short for an offset search")
    score = [level_fit(u, sample(surface, t, o), bounds)[1] for o in grid]
    best = min(range(len(grid)), key=score.__getitem__)
    far = [s for o, s in zip(grid, score) if abs(o - grid[best]) >= 1200]
    if best in (0, len(grid) - 1):
        raise AdapterError("Best clock offset is at the end of the search")
    if far and min(far) < 1.5 * score[best]:
        raise AdapterError("Clock offset is ambiguous")
    return grid[best], score[best], min(far) if far else None


_shared = {}


def _init(*args):
    _shared["data"] = args


def _job(fit):
    times, heat, surface, cut, bounds, start, limit = _shared["data"]
    up = rise(fit, times, heat)
    t, u = times[:cut:10], up[:cut:10]
    offset = min((start + k for k in range(-60, 61)), key=lambda o: (level_fit(u, sample(surface, t, o), bounds)[1], abs(o - start)))
    measured = sample(surface, times, offset)
    level, calibration = level_fit(up[:cut], measured[:cut], bounds)
    if level is None:
        raise AdapterError("Too many missing surface readings")
    e = [level + r - m for r, m in zip(up[cut:], measured[cut:]) if m is not None]
    flat = [level - m for m in measured[cut:] if m is not None]
    if len(e) < 0.99 * (len(times) - cut):
        raise AdapterError("Too many missing surface readings")
    a, b, c = cs.rms(e), cs.rms(flat), calibration
    return {"offset_s": offset, "level_c": level, "calibration_rmse_c": c, "test_rmse_c": a, "constant_rmse_c": b,
            "test_bias_c": fsum(e) / len(e), "test_max_abs_error_c": max(map(abs, e)),
            "passes": max(a, c) <= limit and a < b}


def run(run_dir, frozen_run, source_run, processes=1):
    d, frozen = Path(run_dir), Path(frozen_run)
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    before = json.loads((frozen / "audit.json").read_text(encoding="utf-8"))
    fits = json.loads((frozen / "admissible_models.json").read_text(encoding="utf-8"))
    _, _, audit, segments, _ = cs.load(source_run)
    first = audit[0]["phase_starts"]
    with (Path(source_run) / audit[0]["file"]).open(encoding="utf-8") as src:
        next(src)
        current = [float(line.split(",")[1]) for line in src]
    reference = cs.discharge_charge(segments[0].times, current, first)
    with (d / "rpt_cycler.csv").open(encoding="utf-8", newline="") as src:
        rows = [(float(a), float(b), int(c)) for a, b, c in list(csv.reader(src))[1:]]
    with (d / "rpt_surface.csv").open(encoding="utf-8", newline="") as src:
        surface = [float(r[1]) for r in list(csv.reader(src))[1:]]
    start, end, moved = main_discharge(rows, reference)
    keep, times, heat = prepare(rows, reference)
    cut = bisect_left(keep, end)
    bounds, limit = rule["level_bounds_c"], rule["rmse_limit_c"]
    best = before["best_twin"]
    up = rise(best, times, heat)
    offset, score, runner = coarse_offset(up, times, surface, cut, bounds)
    shared = (times, heat, surface, cut, bounds, offset, limit)
    jobs = [best] + fits
    if processes == 1:
        _init(*shared)
        done = list(map(_job, jobs))
    else:
        with Pool(processes, _init, shared) as pool:
            done = pool.map(_job, jobs, chunksize=8)
    twin, results = done[0], done[1:]
    kept = [f for f, r in zip(fits, results) if r["passes"]]
    measured = sample(surface, times, twin["offset_s"])
    by_step = []
    for kind, sign, a, b in steps(rows):
        lo, hi = bisect_left(keep, a), bisect_left(keep, b)
        e = [(twin["level_c"] + u - m, m) for u, m in zip(up[lo:hi], measured[lo:hi]) if m is not None]
        if e:
            by_step.append({"kind": {CC: "constant_current", CV: "constant_voltage", REST: "rest"}[kind],
                            "current_a": rows[(a + b) // 2][1], "seconds": rows[b - 1][0] - rows[a][0], "window": "calibration" if lo < cut else "test",
                            "rmse_c": cs.rms([x for x, _ in e]), "bias_c": fsum(x for x, _ in e) / len(e),
                            "surface_range_c": [min(m for _, m in e), max(m for _, m in e)]})
    out = {"verdict": "GENERALIZES" if twin["passes"] else "DOES_NOT_GENERALIZE", "best_twin": twin,
           "discharge_capacity_ratio": moved / reference, "coarse_offset_s": offset, "coarse_rmse_c": score, "best_distant_offset_rmse_c": runner,
           "fits_tested": len(fits), "fits_passing": len(kept),
           "all_fits": {k: [min(r[k] for r in results), max(r[k] for r in results)]
                        for k in ("offset_s", "level_c", "calibration_rmse_c", "test_rmse_c", "constant_rmse_c")},
           "best_twin_by_step": by_step, "range_before_c": before["intervals_c"]["rivaltwin_range"]}
    if twin["passes"] and len(kept) > 1:
        nominal = 25.0
        peaks = [f["core_peak_c"] for f in kept] + [f["core_peak_c"] - f["x"][0] + nominal for f in kept]
        low, high = min(peaks), max(peaks)
        a, b, step = rule["threshold_ladder_c"]
        out.update(claim=UNCHECKED, range_after_c=[low, high], decisions={str(a + step * k): verdict(low, high, a + step * k)
                                                         for k in range(round((b - a) / step) + 1)})
    _dump(d / "rpt.json", out)
    _dump(d / "rpt_fits.json", [dict(r, model=f["model"], core_peak_c=f["core_peak_c"]) for f, r in zip(fits, results)])
    with (d / "rpt_best_twin.csv").open("x", encoding="utf-8", newline="") as dest:
        w = csv.writer(dest, lineterminator="\n")
        w.writerow(("time_s", "measured_surface_c", "predicted_surface_c"))
        w.writerows((t, "" if m is None else m, twin["level_c"] + u) for t, m, u in zip(times, measured, up))
    files = [d / n for n in ("protocol.json", "rpt_cycler.csv", "rpt_surface.csv", "rpt.json", "rpt_fits.json", "rpt_best_twin.csv")]
    _dump(d / "manifest.json", {"python": platform.python_version(), "files": {p.name: sha256(p) for p in files},
                                "frozen": {n: sha256(frozen / n) for n in ("audit.json", "admissible_models.json")},
                                "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def write(run_dir, source, cell, block=0):
    d = Path(run_dir)
    before = sha256(source)
    rows, log, requested = extract(source, cell, block)
    for name, header, data in (("rpt_cycler.csv", ("time_s", "current_a", "step_kind"), rows),
                               ("rpt_surface.csv", ("time_s", "surface_c"), log)):
        with (d / name).open("x", encoding="utf-8", newline="") as dest:
            w = csv.writer(dest, lineterminator="\n")
            w.writerow(header)
            w.writerows(data)
    info = {"source_member_sha256": before, "source_unchanged": sha256(source) == before, "columns_decoded": requested,
            "cycler_rows": len(rows), "logger_rows": len(log), "missing_surface": sum(not isfinite(v) for _, v in log),
            "cycler_seconds": rows[-1][0], "logger_seconds": log[-1][0]}
    _dump(d / "rpt_audit.json", info)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.rpt", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--extract", type=Path, metavar="TABLE", help="Write the observable files from the reference-test table")
    parser.add_argument("--frozen", type=Path, help="Audit run whose fits are replayed")
    parser.add_argument("--source-run", type=Path, required=True, help="Charge-state run that names the cell")
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args(argv)
    if args.extract:
        audit = json.loads((args.source_run / "extraction_audit.json").read_text(encoding="utf-8"))
        print(json.dumps(write(args.run_dir, args.extract, audit["segments"][0]["cell"]), indent=2))
    if args.frozen:
        print(json.dumps({"verdict": run(args.run_dir, args.frozen, args.source_run, args.processes)["verdict"]}))


if __name__ == "__main__":
    main()
