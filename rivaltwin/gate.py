"""Claim gate: what a twin must show before it may say anything about a hidden state.

Every check is computed from the records, never declared by the user.

rival_models        A range over all models that fit, never one model. The data,
                    not the search, must end the range.
surface_limit       The prediction meets the declared error limit.
new_programme       Enough of the scored time follows current steps that no
                    earlier record contains. A repeat is not a test.
beats_copy          The twin beats replaying earlier measurements, and beats the
                    best possible constant.
cooling_may_change  Cooling belongs to the setup, so an earlier value is not
                    trusted. The limit must hold for every cooling value that
                    the calibration part of the test record allows.

The twin receives the test record with all scored temperatures removed. The
hidden-state range leaves this module only when all five checks pass. Every
result also lists what the gate cannot detect.
"""

import argparse
from array import array
from bisect import bisect_right
import csv
import json
from math import exp, fsum, isfinite, sqrt
from pathlib import Path
import platform
from statistics import median

from . import chargestate as cs
from .claim import CANNOT_DETECT, CHECKS
from .fixed_screen import _dump
from .thermal import Model
from .warwick import sha256

MARGIN, SPACING, SLACK = 1.25, 1.15, 1.35


class Record:
    """Time (s), current (A, positive on charge), surface (deg C or None), optional depth of discharge."""

    def __init__(self, name, times, current, surface, depth=None):
        if not len(times) == len(current) == len(surface) or len(times) < 2 or depth is not None and len(depth) != len(times):
            raise ValueError(f"Record {name}: columns differ in length")
        if any(b <= a for a, b in zip(times, times[1:])) or not all(map(isfinite, [*times, *current])):
            raise ValueError(f"Record {name}: bad clock or current")
        self.name, self.times, self.current, self.depth = name, list(times), list(current), depth
        self.surface = [v if v is not None and isfinite(v) else None for v in surface]

    def part(self, a, b, name=None):
        return Record(name or self.name, self.times[a:b], self.current[a:b], self.surface[a:b], self.depth and self.depth[a:b])

    def masked(self, start):
        return Record(self.name, self.times, self.current, self.surface[:start] + [None] * (len(self.times) - start), self.depth)


def steps(record, scale):
    """[first row, end row, level] split at rests, sign changes and jumps of 2 % of scale."""
    kind = lambda i: 0 if abs(i) < 0.005 * scale else 1 if i > 0 else -1
    cur, marks = record.current, [0]
    for k in range(1, len(cur)):
        if kind(cur[k]) != kind(cur[k - 1]) or abs(cur[k] - cur[k - 1]) > 0.02 * scale:
            if record.times[k] - record.times[marks[-1]] < 5 and len(marks) > 1:
                marks[-1] = k
            else:
                marks.append(k)
    return [(a, b, median(cur[a:b])) for a, b in zip(marks, marks[1:] + [len(cur)])]


def _distance(p, q):
    """Between two (previous level, level) pairs. An unknown previous level matches nothing but itself."""
    first = 0.0 if p[0] is q[0] is None else float("inf") if None in (p[0], q[0]) else abs(p[0] - q[0])
    return first, abs(p[1] - q[1])


def moves(record, scale):
    s = steps(record, scale)
    return [(a, b, (s[j - 1][2] if j else None, level)) for j, (a, b, level) in enumerate(s)]


def novelty(test, start, sources, scale):
    """Share of the scored time in a step that no source contains after the same previous step."""
    seen = [m for r in sources for _, _, m in moves(r, scale)]
    new = total = 0.0
    for a, b, m in moves(test, scale):
        a = max(a, start)
        if a >= b:
            continue
        span = test.times[min(b, len(test.times) - 1)] - test.times[a]
        total += span
        if not any(max(_distance(m, q)) <= 0.02 * scale for q in seen):
            new += span
    return new / total if total else 0.0


def copy(test, sources, scale):
    """Earlier surface readings replayed by time since the step began, closest step first, latest on ties."""
    bank = [(r, a, b, m) for r in sources for a, b, m in moves(r, scale)]
    out = []
    for a, b, m in moves(test, scale):
        def far(entry):
            first, second = _distance(m, entry[3])
            return second + (min(first, 10 * scale))
        r, p, q, _ = min(reversed(bank), key=far)
        for k in range(a, b):
            j = bisect_right(r.times, r.times[p] + test.times[k] - test.times[a], p, q) - 1
            out.append(r.surface[max(j, p)])
    return out


def error(pred, record, a, b):
    e = [p - v for p, v in zip(pred[a:b], record.surface[a:b]) if v is not None and p is not None]
    if len(e) < 0.9 * (b - a) or not e:
        return float("inf")
    return sqrt(fsum(x * x for x in e) / len(e))


def baselines(test, start, sources, scale):
    """Error of each copy, as measured and shifted to match the calibration part, and of the best constant."""
    out, n = {}, len(test.times)
    for name, group in [(r.name, [r]) for r in sources] + [("all earlier records", sources)]:
        c = copy(test, group, scale)
        gap = [v - p for p, v in zip(c[:start], test.surface[:start]) if None not in (p, v)]
        shift = median(gap) if gap else 0.0
        out[f"copy of {name}"] = error(c, test, start, n)
        out[f"copy of {name}, level matched"] = error([None if v is None else v + shift for v in c], test, start, n)
    seen = [v for v in test.surface[start:] if v is not None]
    out["best constant"] = error([fsum(seen) / len(seen)] * n, test, start, n)
    return out


def admit(rivals, earlier, rule):
    """Which rivals fit the earlier records, and whether the data or the search ends their range.

    Returns (status, reason, admitted). admitted starts with the best fit.
    A rival fits up to fit_limit_c or 1.35 times the best error, whichever is
    larger. The hottest and the coolest fitting rival must each have a neighbour
    beyond them that was supplied and does not fit. Otherwise the search, not
    the data, sets the range. The cool end may stay open where the hidden state
    is as cool as the surface, because a cell heated inside cannot go lower.
    An independent physical limit on the models may end the range instead, if
    the rule names its source under known_limits. The result then says so.
    """
    seen = []
    for predict, coolings in rivals:
        if len(coolings) != len(earlier):
            raise ValueError("Each rival needs one fitted cooling per earlier record")
        square = count = 0
        top, skin = [], []
        for record, c in zip(earlier, coolings):
            n = len(record.times)
            surface, hidden = predict(record, c)
            if len(surface) != n or len(hidden) != n:
                raise ValueError("The twin must predict every row")
            square += n * error(surface, record, 0, n) ** 2
            count += n
            top.append(max(hidden))
            skin.append(max(surface))
        seen.append({"predict": predict, "coolings": coolings, "error": sqrt(square / count), "peak": max(top), "skin": max(skin)})
    best = min(seen, key=lambda r: r["error"])
    limit = rule.get("fit_limit_c", rule["calibration_limit_c"])
    if best["error"] > limit:
        return "fail", "No model fits the earlier records", []
    bar = max(limit, SLACK * best["error"])
    inside = sorted((r for r in seen if r["error"] <= bar), key=lambda r: r["error"])
    low, high = min(r["peak"] for r in inside), max(r["peak"] for r in inside)
    if high - low < 1e-6:
        return "fail", "A single model fits. Supply refitted rivals", inside
    step = max(1.0, (high - low) / 2)
    out = [r["peak"] for r in seen if r["error"] > bar]
    declared = f"Ends at a declared limit, not at the data: {rule['known_limits']}" if rule.get("known_limits") else ""
    hot = any(high < p <= high + step for p in out)
    if not hot and not declared:
        return "unresolved", "The search, not the data, sets the hot end. Supply hotter refitted rivals", inside
    coolest = min(inside, key=lambda r: r["peak"])
    cool = low - coolest["skin"] <= rule["rmse_limit_c"] or any(low - step <= p < low for p in out)
    if not cool and not declared:
        return "unresolved", "The search, not the data, sets the cool end. Supply cooler refitted rivals", inside
    return "pass", "" if hot and cool else declared, inside


def check(rivals, earlier, test, start, rule):
    """Run every check.

    rivals: list of (predict, earlier_coolings), each refitted to the earlier
    records, with one fitted cooling per record. predict(record, cooling)
    returns (surface, hidden) for all rows. A bare predict is accepted as one
    model with rule["earlier_cooling"], and can never be allowed.

    rule: rmse_limit_c, calibration_limit_c, min_new_share, cooling_candidates
    and optionally fit_limit_c for the earlier records and known_limits, the
    source of an independent limit on the models. The surface checks
    apply to the best-fitting rival. A cooling value counts as allowed up to
    calibration_limit_c or 1.5 times the best calibration error, whichever is
    larger. The limit may not go below half of rmse_limit_c, and candidates may
    not skip more than 15 %, so rival coolings cannot be tuned away.
    """
    n, limit, close = len(test.times), rule["rmse_limit_c"], rule["calibration_limit_c"]
    candidates = sorted(rule["cooling_candidates"])
    if not earlier or not 0 < start < n:
        raise ValueError("Need earlier records, a calibration part and a scored part")
    if callable(rivals):
        rivals = [(rivals, rule["earlier_cooling"])]
    if not rivals:
        raise ValueError("Need at least one model")
    if not 0 < rule["min_new_share"] <= 1:
        raise ValueError("min_new_share must lie in (0, 1]")
    if not limit / 2 <= close <= limit:
        raise ValueError("calibration_limit_c must lie between half of rmse_limit_c and rmse_limit_c")
    if not 0 < rule.get("fit_limit_c", close) <= limit:
        raise ValueError("fit_limit_c must lie in (0, rmse_limit_c]")
    if any(b > a * SPACING for a, b in zip(candidates, candidates[1:])):
        raise ValueError(f"Neighbouring cooling candidates may differ by at most a factor {SPACING}")
    status, reason, inside = admit(rivals, earlier, rule)
    lead = inside[0] if inside else {"predict": rivals[0][0], "coolings": rivals[0][1]}
    known = [c for r in inside or [lead] for c in r["coolings"]]
    if len(candidates) < 5 or candidates[0] > min(known) / MARGIN or candidates[-1] < max(known) * MARGIN:
        raise ValueError(f"Cooling candidates must span the earlier values by a factor {MARGIN} on both sides")
    sources = list(earlier) + [test.part(0, start, "calibration part")]
    scale = max(abs(i) for r in sources + [test] for i in r.current)
    if scale == 0:
        raise ValueError("No current in any record")
    masked = test.masked(start)

    def replay(predict):
        out, ends = [], []
        for c in candidates:
            surface, hidden = predict(masked, c)
            if len(surface) != n or len(hidden) != n:
                raise ValueError("The twin must predict every row")
            ends.append(surface[start:])
            out.append({"cooling": c, "calibration_rmse_c": error(surface, test, 0, start), "test_rmse_c": error(surface, test, start, n),
                        "peak": max(hidden[start:])})
        if max(abs(a - b) for a, b in zip(ends[0], ends[-1])) < 1e-6:
            raise ValueError("The twin ignores the cooling it is given")
        return out

    tried = replay(lead["predict"])
    best = min(tried, key=lambda t: t["calibration_rmse_c"])
    bar = max(close, 1.5 * best["calibration_rmse_c"])
    allowed = [t for t in tried if best["calibration_rmse_c"] <= limit and t["calibration_rmse_c"] <= bar]
    share, base = novelty(test, start, sources, scale), baselines(test, start, sources, scale)
    good = [t for t in allowed if t["test_rmse_c"] <= limit]
    rival = min(base, key=base.get)
    result = {
        "rival_models": {"status": status, "reason": reason, "supplied": len(rivals), "fit_earlier_records": len(inside)},
        "surface_limit": {"status": "pass" if best in good else "fail", "test_rmse_c": best["test_rmse_c"], "limit_c": limit},
        "new_programme": {"status": "pass" if share >= rule["min_new_share"] else "fail", "new_share": share, "needed": rule["min_new_share"]},
        "beats_copy": {"status": "pass" if best["test_rmse_c"] < base[rival] else "fail", "strongest_baseline": rival, "baselines_rmse_c": base},
        "cooling_may_change": {"status": "pass" if allowed and len(good) == len(allowed) else "unresolved" if good else "fail",
                               "allowed_by_calibration": [t["cooling"] for t in allowed], "of_those_within_limit": [t["cooling"] for t in good],
                               "test_rmse_c": {str(t["cooling"]): t["test_rmse_c"] for t in tried}}}
    failed = [k for k in CHECKS if result[k]["status"] != "pass"]
    out = {"test_record": test.name, "claim": "BLOCKED" if failed else "ALLOWED", "blocked_by": failed, "checks": result,
           "cannot_detect": list(CANNOT_DETECT)}
    if not failed:
        peaks, used = [t["peak"] for t in good], 1
        for r in inside[1:]:
            fits = [t["peak"] for t in replay(r["predict"]) if t["calibration_rmse_c"] <= bar and t["test_rmse_c"] <= limit]
            peaks += fits
            used += bool(fits)
        out["hidden_peak_range_c"], out["models_in_range"] = [min(peaks), max(peaks)], used
        if used < 2:
            out.update(claim="BLOCKED", blocked_by=["rival_models"])
            result["rival_models"].update(status="fail", reason="Only one model also fits the new test")
            del out["hidden_peak_range_c"], out["models_in_range"]
    return out


def extra_heat(record, delay, reversible):
    """Optional heat columns: per ohm of a delayed resistance, then per volt of reversible heat at each knot."""
    out = []
    if delay is not None:
        slow, column = 0.0, []
        for k, i in enumerate(record.current):
            column.append(slow * slow)
            if k + 1 < len(record.times):
                slow += (i - slow) * (1 - exp(-(record.times[k + 1] - record.times[k]) / delay))
        out.append(column)
    if reversible:
        out += [[a * i for a, i in zip(w, record.current)] for w in cs.hats(record.depth)]
    return out


class TwoNodeTwin:
    """Built-in twin with R(z). Level and starting state come from the readings it is given.

    The hidden state is the surface plus centre times the core node's rise above
    it. The core node stands for the average core. In a uniformly heated solid
    cylinder the centre rises twice as far, so centre=2 predicts the centre.
    """

    def __init__(self, core_capacity, surface_capacity, internal_conductance, resistances, level_bounds, nominal=25.0, centre=1.0, delay=None, extra=()):
        if len(resistances) != len(cs.KNOTS):
            raise ValueError("One resistance per knot")
        self.fixed, self.r = (core_capacity, surface_capacity, internal_conductance), resistances
        self.bounds, self.nominal, self.centre = level_bounds, nominal, centre
        self.delay, self.extra = delay, list(extra)

    def __call__(self, record, cooling):
        from .shared import box, terms
        if record.depth is None:
            raise ValueError("The two-node twin needs depth of discharge")
        track = type("Track", (), {})()
        track.times, track.free = record.times, True
        track.heat = [array("d", (a * i * i for a, i in zip(w, record.current))) for w in cs.hats(record.depth)]
        more = extra_heat(record, self.delay, len(self.extra) >= len(cs.KNOTS))
        track.heat += [array("d", q) for q in more]
        cols, k = cs.columns(Model(*self.fixed, cooling), track, "charge_state"), len(track.heat)
        heat = [cs.mix(list(self.r) + self.extra, cols[1:1 + k], j) for j in (0, 1)]
        free, seen = [cols[0], cols[-2], cols[-1]], [j for j, v in enumerate(record.surface) if v is not None]
        rest = [None if v is None else v - h for v, h in zip(record.surface, heat[0])]
        gram, rhs, _, _ = terms(free, rest)
        first, n0 = record.surface[seen[0]] - self.nominal, self.nominal
        x, _ = box(gram, rhs, [(self.bounds[0] - n0, self.bounds[1] - n0), (first - 0.5, first + 0.5), (-2.0, 5.0)])
        surface, core = ([n0 + h + v for h, v in zip(heat[j], cs.mix(x, free, j))] for j in (0, 1))
        return surface, [s + self.centre * (c - s) for s, c in zip(surface, core)]


def read(path, name):
    with Path(path).open(encoding="utf-8", newline="") as src:
        rows = csv.reader(src)
        if next(rows) != ["time_s", "current_a", "surface_c", "depth"]:
            raise ValueError("Expected exactly time_s,current_a,surface_c,depth")
        t, i, s, z = zip(*rows)
    return Record(name, [float(v) for v in t], [float(v) for v in i], [float(v) if v else None for v in s], [float(v) for v in z])


def run(run_dir):
    """gate.json names the record files, the refitted rivals and the rule. Writes claim.json and claim_manifest.json."""
    d = Path(run_dir)
    if (d / "claim.json").exists():
        raise FileExistsError("claim.json exists. Use a fresh run folder")
    spec = json.loads((d / "gate.json").read_text(encoding="utf-8"))
    names = [r["file"] for r in spec["earlier"]] + [spec["test"]["file"]]
    if any(Path(n).name != n for n in names):
        raise ValueError("Record files must lie in the run folder")
    test = read(d / spec["test"]["file"], spec["test"]["name"])
    start = next((k for k, t in enumerate(test.times) if t >= spec["test"]["scored_from_s"]), 0)
    models = [(TwoNodeTwin(**{k: v for k, v in r.items() if k != "earlier_cooling"}), r["earlier_cooling"]) for r in spec["rivals"]]
    out = check(models, [read(d / r["file"], r["name"]) for r in spec["earlier"]], test, start, spec["rule"])
    _dump(d / "claim.json", out)
    _dump(d / "claim_manifest.json", {"python": platform.python_version(), "files": {n: sha256(d / n) for n in ["gate.json", "claim.json"] + names},
          "code": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}})
    return out


def demo():
    """Invented cell with its refitted rivals. Allowed once, then blocked for three different reasons."""
    from . import twocool as tc
    cell, fit = {"surface_fraction": 0.3, "internal_conductance": 0.5, "cooling": 0.12}, tc.Drive(tc.FIT_PLAN)
    fresh, rest = tc.Drive(tc.GATE_PLAN), tc.Drive(((0.0, 3600),) + tc.GATE_PLAN[1:])

    def record(name, drive, cooling, level):
        return Record(name, drive.times, drive.current, tc.simulate(cell, drive, cooling, level, {}, False)[0], drive.depth)

    earlier = [record("test 1", fit, 0.12, 24.5), record("test 2", fit, 0.24, 25.0)]
    rivals = tc.rivals([tc._job((f, g, [r.surface for r in earlier], [0.12, 0.24], 0.15))
                        for f in (0.2, 0.3) for g in (0.1, 0.12, 0.145, 0.17, 0.2, 0.25, 0.35, 0.5, 1.25, 5.0)])
    rule = {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "fit_limit_c": 0.15, "min_new_share": 0.25, "cooling_candidates": tc.candidates(rivals)}
    new = record("new programme", fresh, 0.17, 24.8), round(tc.GATE_START / tc.DT)
    late = record("new programme after a rest", rest, 0.17, 24.8), round(3600 / tc.DT)
    again = record("repeat", fit, 0.17, 24.8), round(7000 / tc.DT)
    cases = {"new programme, with all rivals": (rivals, *new), "new programme, only the best model": (rivals[:1], *new),
             "calibration is only a rest": (rivals, *late), "repeat of an earlier programme": (rivals, *again)}
    return {"source": "synthetic", "cases": {k: check(r, earlier, t, start, rule) for k, (r, t, start) in cases.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.gate", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--demo", action="store_true", help="Run four invented cases")
    args = parser.parse_args(argv)
    if args.demo == bool(args.run_dir):
        parser.error("Give a run folder or --demo")
    if args.demo:
        out = demo()
        for name, c in out["cases"].items():
            print(f"{c['claim']:8} {name}" + (f"  (blocked by {', '.join(c['blocked_by'])})" if c["blocked_by"] else f"  hidden peak {c['hidden_peak_range_c'][0]:.1f} to {c['hidden_peak_range_c'][1]:.1f} C over {c['models_in_range']} models"))
        print("The gate cannot detect:", *CANNOT_DETECT, sep="\n  - ")
        return
    out = run(args.run_dir)
    print(json.dumps({"claim": out["claim"], "blocked_by": out["blocked_by"], "cannot_detect": out["cannot_detect"]}))


if __name__ == "__main__":
    main()
