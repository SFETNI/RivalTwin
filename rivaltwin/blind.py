"""Rehearsal of the one-time blind test, on invented cells that follow the Warwick current programme.

Each invented cell is the layered simulator of the benchmark. It goes through
three ageing cycles, cut where the clock of the real record restarts, and the
start of a reference test up to the rest after its 5 A discharge. Every record
starts away from equilibrium. The prediction sees surface and current only.
The outcome follows the pass rule planned for the real test:

no result  The surface error is above its limit, or the interval is wider than
           half the physics-only range. The core would stay closed.
pass, fail The true core peak lies inside or outside the interval.

The programme was copied from the current and clock of a cell already used. No
measured temperature is involved.
"""

import argparse
import json
from math import exp, pi
from multiprocessing import Pool
from pathlib import Path
import platform
import random

from . import bench
from . import estimate as es
from . import gate
from . import twocool as tc
from .fixed_screen import _dump
from .warwick import sha256

TAPER = [(1.67 * exp(-(k + 0.5) * 100 / 1170), 100) for k in range(20)]
# seconds and amperes, positive on charge. The clock restarts after 7,480 s of the second charge
AGEING = [(1.67, 8000), *TAPER, (-5.0, 3420), (0.0, 60), (1.67, 7480), (1.67, 1980), *TAPER, (-5.0, 3440), (0.0, 60), (1.67, 9460), *TAPER, (-5.0, 3420)]
RESTART = 20 * round((8000 + 2000 + 3420 + 60 + 7480) / 20)
REFERENCE = [(0.0, 3600), (-1.67, 220), (0.0, 1800), (1.67, 9680), *TAPER, (0.0, 1800), (-5.0, 3480), (0.0, 3600)]
SCORED = sum(s for _, s in REFERENCE[:-2])


class Drive:
    """A programme with a prehistory. Depth of discharge is counted from its value where the record begins."""

    def __init__(self, before, plan, depth):
        self.skip = sum(round(s / tc.DT) for _, s in before)
        self.current = [i for i, s in [*before, *plan] for _ in range(round(s / tc.DT))]
        self.times = [tc.DT * k for k in range(len(self.current))]
        z = depth + sum(i * s for i, s in before) / tc.CHARGE
        self.depth = []
        for i in self.current:
            self.depth.append(min(1.0, max(0.0, z)))
            z = min(1.0, max(0.0, z - i * tc.DT / tc.CHARGE))

    def record(self, name, surface, a=0, b=None):
        a, b = a + self.skip, len(self.times) if b is None else b + self.skip
        return gate.Record(name, [t - self.times[a] for t in self.times[a:b]], self.current[a:b], surface[a:b], self.depth[a:b])


def mean_heat(cell, drive, a, b):
    """Mean heat of the discharge at 25 C, without the reversible part. Stands in for the voltage balance."""
    slow, total = 0.0, 0.0
    for k in range(b):
        i = drive.current[k]
        slow += (i - slow) * (1 - exp(-tc.DT / cell["relaxation"]))
        if k >= a:
            total += bench._law(cell, drive.depth[k]) * (i * i + cell["diffusion_share"] * slow * slow)
    return total / (b - a)


def invent(rule, k):
    """(records, start row, scored truth) of one invented cell."""
    rng = random.Random(f"{rule['seed']}/{k}")
    cell, severity = bench.draw(rng, rule["cell"]), rule["severity"][k % len(rule["severity"])]
    cell.update({name: cell[name] * severity for name in bench.EXTRAS})
    first = cell.pop("cooling")
    second = first * rng.uniform(*rule["cooling_ratio"])
    age = Drive([(-1.67, rng.randrange(20, 1200)), (0.0, rng.randrange(300, 3600))], AGEING, 0.858)
    ref = Drive([(-5.0, 1800), (0.0, rng.randrange(300, 3600))], REFERENCE, 0.999)
    room = lambda: 25 + rng.uniform(-0.5, 0.5)
    noise = rule["noise_c"]
    skin, _ = bench.measure(cell, age, first, room(), noise, rng)
    last, core = bench.measure(cell, ref, second, room(), noise, rng)
    cut, start = round(RESTART / tc.DT), round(SCORED / tc.DT)
    coarse = [round(v, 1) for v in skin]  # the ageing logger stores one decimal
    records = [age.record("ageing 1", coarse, 0, cut), age.record("ageing 2", coarse, cut), ref.record("reference test", last)]
    a, b = ref.skip + start, ref.skip + start + round(3480 / tc.DT)
    return records, start, {"case": k, "severity": severity, "true_core_peak_c": max(core[a:]), "mean_heat_w": mean_heat(cell, ref, a, b),
                            "true_surface_gap_c": max(core[a:]) - max(last[a:]), "cell": cell, "cooling": [first, second]}


def physics_only(surface_peak, heat, rule):
    """Surface peak plus the steady rise of the centre between the declared conductivity limits."""
    low, high = rule["conductivity"]
    return [surface_peak + heat / (4 * pi * k * bench.LENGTH) for k in (high, low)]


def predict(records, start, heat, rule):
    """The interval, the comparisons and whether the core would be opened at all."""
    out = es.assess(records[:-1], records[-1], start, rule["grid"], rule["gate"], [], {"free_start": True, "error_memory_s": 0.0, **rule.get("setup", {})}, "centre")
    found = out["estimate"]
    top = max(records[-1].surface[start:])
    simple = physics_only(top, heat, rule)
    width = found["peak_range_c"][1] - found["peak_range_c"][0]
    return {"interval_c": found["peak_range_c"], "best_model_c": found["best_model_peak_c"], "surface_peak_c": top, "physics_only_c": simple,
            "joint_rmse_c": found["joint_rmse_c"], "residual_correlation": found["residual_correlation"], "leans_on_declared_ends": found["leans_on_declared_ends"],
            "checks": out["claim"], "failed_checks": out["failed_checks"],
            "surface_ok": found["joint_rmse_c"] <= rule["joint_rmse_limit_c"], "narrow_enough": width <= rule["width_share"] * (simple[1] - simple[0])}


def outcome(row, truth):
    if not (row["surface_ok"] and row["narrow_enough"]):
        return "no result"
    return "pass" if row["interval_c"][0] <= truth <= row["interval_c"][1] else "fail"


def _case(args):
    rule, k = args
    records, start, truth = invent(rule, k)
    return predict(records, start, truth["mean_heat_w"], rule), truth


def summary(rows, truths):
    """Shares per cell, and for a pair of independent cells as in the real test."""
    n, inside = len(rows), lambda r, t: r[0] <= t <= r[1]
    said = [outcome(r, t["true_core_peak_c"]) for r, t in zip(rows, truths)]
    p, f = said.count("pass") / n, said.count("fail") / n
    miss = [max(r["interval_c"][0] - t["true_core_peak_c"], t["true_core_peak_c"] - r["interval_c"][1], 0) for r, t in zip(rows, truths)]
    middle = lambda v: sorted(v)[len(v) // 2]
    return {"cells": n, "interval_holds_truth": sum(m == 0 for m in miss), "too_low": sum(t["true_core_peak_c"] > r["interval_c"][1] for r, t in zip(rows, truths)),
            "too_high": sum(t["true_core_peak_c"] < r["interval_c"][0] for r, t in zip(rows, truths)), "largest_miss_c": max(miss),
            "median_width_c": middle([r["interval_c"][1] - r["interval_c"][0] for r in rows]),
            "median_physics_only_width_c": middle([r["physics_only_c"][1] - r["physics_only_c"][0] for r in rows]),
            "physics_only_holds_truth": sum(inside(r["physics_only_c"], t["true_core_peak_c"]) for r, t in zip(rows, truths)),
            "median_best_model_error_c": middle([abs(r["best_model_c"] - t["true_core_peak_c"]) for r, t in zip(rows, truths)]),
            "surface_too_poor": sum(not r["surface_ok"] for r in rows), "too_wide": sum(not r["narrow_enough"] for r in rows),
            "checks_passed": sum(r["checks"] == "SUPPORTED" for r in rows), "per_cell": {s: said.count(s) for s in ("pass", "fail", "no result")},
            "two_cells": {"pass": p * p, "fail": (p + f) ** 2 - p * p, "no result": 1 - (p + f) ** 2}}


def rehearse(run_dir, processes=1):
    d = Path(run_dir)
    if (d / "rehearsal.json").exists():
        raise FileExistsError("rehearsal.json exists. Use a fresh run folder")
    rule = json.loads((d / "protocol.json").read_text(encoding="utf-8"))
    jobs = [(rule, k) for k in range(rule["cases"])]
    if processes == 1:
        done = list(map(_case, jobs))
    else:
        with Pool(processes) as p:
            done = p.map(_case, jobs, chunksize=1)
    rows, truths = [list(q) for q in zip(*done)]
    out = {"source": "synthetic", "all": summary(rows, truths), "cells": [{"prediction": r, "truth": t, "outcome": outcome(r, t["true_core_peak_c"])} for r, t in done],
           "by_severity": {str(s): summary(*zip(*[(r, t) for r, t in done if t["severity"] == s])) for s in rule["severity"]}}
    _dump(d / "rehearsal.json", out)
    _dump(d / "manifest.json", {"python": platform.python_version(), "files": {n: sha256(d / n) for n in ("protocol.json", "rehearsal.json")},
                                "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.blind", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--processes", type=int, default=1)
    a = parser.parse_args(argv)
    for level, s in rehearse(a.run_dir, a.processes)["by_severity"].items():
        print(f"severity {level}:", json.dumps(s))


if __name__ == "__main__":
    main()
