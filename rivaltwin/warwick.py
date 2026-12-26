"""Observable-only adapter for the Warwick short-term ageing MATLAB table.

Observed layout: one table variable, one row per cell. Text columns identify
the cell. Each measured column is a cell array holding one n-by-1 vector per
20-cycle block. Program time is a MATLAB duration, stored in milliseconds.

Only the headers in REQUIRED are ever decoded. The core column is recognised by
its header so its presence can be reported, and its payload is never requested.
"""

import argparse
import csv
import hashlib
import json
from math import isfinite, isnan
from pathlib import Path

from .mat5 import MatFile, MatFormatError, Table, _tag

TEXT = ("CellName", "Condition", "Sensor")
SERIES = ("ProgTime", "Status", "Current_A_", "SurfTemp_C_")
REQUIRED = TEXT + SERIES
MIN_STEP, MAX_STEP = 0.5, 1.5


class AdapterError(ValueError):
    """The mapping is missing, ambiguous or unsafe, so nothing is emitted."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as src:
        while chunk := src.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _key(header):
    return "".join(c for c in header.casefold() if c.isalnum())


def check_headers(headers):
    """Fail closed on missing, repeated or competing channel names."""
    for name in REQUIRED:
        if headers.count(name) != 1:
            raise AdapterError(f"Need exactly one column {name}, found {headers.count(name)}")
    for word, expected in (("surf", "SurfTemp_C_"), ("current", "Current_A_"), ("progtime", "ProgTime")):
        if [h for h in headers if word in _key(h)] != [expected]:
            raise AdapterError(f"Ambiguous channel names for {expected}")
    if any("timetemp" in _key(h) for h in headers):
        raise AdapterError("A separate temperature clock is present and needs its own alignment rule")


def _labels(node):
    """Rows of a fixed-width MATLAB character matrix."""
    if node.kind == "cell":
        return [c.text().strip() for c in node.cells()]
    if node.kind != "char" or len(node.dims) != 2:
        raise AdapterError("Expected text labels")
    kind, start, size, _ = _tag(node.buf, node.body)
    raw = bytes(node.buf[start:start + size]).decode({16: "utf-8"}.get(kind, "utf-16-le"))
    n = node.dims[0]
    return [raw[i::n].replace("\0", "").strip() for i in range(n)]


def _vector(node, what):
    if len(node.dims) != 2 or node.dims[1] != 1:
        raise AdapterError(f"{what} is not an n-by-1 vector, possible transposed axes")
    return node


def _elapsed(mat, node):
    try:
        name, props = mat.properties(node)
    except MatFormatError:
        raise AdapterError("ProgTime is not a MATLAB duration") from None
    if name != "duration" or "millis" not in props:
        raise AdapterError("ProgTime is not a MATLAB duration")
    return [x / 1000 for x in _vector(props["millis"], "ProgTime").numbers()]


def contiguous_prefix(time_s, current, surface, max_seconds, relog_seconds=0.0):
    """Rows from the block start up to the first break, thinned to near 1 Hz.

    A break is a clock reversal, a step above 1.5 s or a missing value. Rows
    logged less than 0.5 s after the last kept row are extra event records. They
    are dropped whole. No value is averaged, interpolated or filled.

    With relog_seconds > 0, a short backward step is not treated as a break if
    every row up to the clock's earlier maximum repeats a time stamp that was
    already logged. Those repeated rows are dropped too. Anything else still ends
    the segment. A true clock setback that short would look the same, so bridging
    can hide a timing error of at most relog_seconds.
    """
    keep, dropped, reason = [], 0, "end_of_block"
    high, relogging = None, False
    for k, (t, i, s) in enumerate(zip(time_s, current, surface)):
        if isnan(t) or isnan(i) or isnan(s):
            reason = "missing_value"
            break
        if not all(map(isfinite, (t, i, s))):
            raise AdapterError("Infinite value")
        if keep:
            if t < high or (relogging and t == high):
                if high - t > relog_seconds or t not in time_s[max(0, k - 20):k]:
                    reason = "clock_reversal"
                    break
                relogging = True
                dropped += 1
                continue
            relogging = False
            if t - high > MAX_STEP or t - time_s[keep[-1]] > MAX_STEP:
                reason = "gap"
                break
            if t - time_s[keep[0]] > max_seconds:
                reason = "target_reached"
                break
            if t - time_s[keep[-1]] < MIN_STEP:
                dropped += 1
                high = t
                continue
        high = t
        keep.append(k)
    return keep, dropped, reason


def first_cycle_end(labels, cycles=1):
    """Row after the first charge, discharge and rest, read from the programme."""
    order, k = ("CHA", "DCH", "PAU") * cycles, 0
    for phase in order:
        start = k
        while k < len(labels) and labels[k] == phase:
            k += 1
        if k == start:
            raise AdapterError("Block does not start with a charge, discharge and rest")
    if k == len(labels):
        raise AdapterError("First cycle is not followed by another step")
    return k


def check_sign(status, current):
    """Charge must be positive and discharge negative in the cycler convention."""
    for label, i in zip(status, current):
        if label not in ("CHA", "DCH", "PAU", "STO"):
            raise AdapterError("Unknown programme status")
        if (label == "CHA" and i < -0.05) or (label == "DCH" and i > 0.05) or (label == "PAU" and abs(i) > 0.05):
            raise AdapterError("Current sign or unit disagrees with programme status")


def _load(path, block, voltage=False, cell=None):
    """Decode the allowed columns of one instrumented cell, the first by identifier unless named."""
    try:
        mat = MatFile(Path(path).read_bytes())
        if len(mat.variables) != 1:
            raise AdapterError("Expected exactly one variable")
        table = Table(mat, next(iter(mat.variables.values())))
        check_headers(table.headers)
        names, condition, sensor = (_labels(table.column(h)) for h in TEXT)
        if not len(names) == len(set(names)) == table.rows:
            raise AdapterError("Cell identifiers are missing or repeated")
        eligible = sorted((n, r) for r, n in enumerate(names)
                          if condition[r].startswith("Instrum") and sensor[r].startswith("Thermocoup"))
        if not eligible:
            raise AdapterError("No instrumented cell")
        if cell is not None:
            eligible = [e for e in eligible if e[0] == cell]
            if not eligible:
                raise AdapterError("Requested cell is not an instrumented cell of this table")
        cell, row = eligible[0]
        parts = {}
        for h in SERIES:
            blocks = table.column(h).cells()[row].cells()
            if not 0 <= block < len(blocks):
                raise AdapterError("Block not available")
            parts[h] = blocks[block]
        time_s = _elapsed(mat, parts["ProgTime"])
        current = _vector(parts["Current_A_"], "Current").numbers()
        surface = _vector(parts["SurfTemp_C_"], "Surface").numbers()
        labels = _vector(parts["Status"], "Status")
        volts = None
        if voltage:
            if [h for h in table.headers if "volt" in _key(h)] != ["Voltage_V_"]:
                raise AdapterError("Need exactly one voltage column named Voltage_V_")
            volts = _vector(table.column("Voltage_V_").cells()[row].cells()[block], "Voltage").numbers()
            if len(volts) != len(time_s):
                raise AdapterError("Columns differ in length")
    except (MatFormatError, UnicodeDecodeError) as exc:
        raise AdapterError(f"Unreadable table: {exc}") from None
    if not len(time_s) == len(current) == len(surface) == labels.count:
        raise AdapterError("Columns differ in length")
    loaded = table, [n for n, _ in eligible], time_s, current, surface, labels.cells()
    return (loaded, volts) if voltage else loaded


def _package(loaded, keep, dropped, reason, window, block):
    """Validate the kept rows and describe them, using observables only."""
    table, eligible, time_s, current, surface, labels = loaded
    if len(keep) < 30:
        raise AdapterError(f"Only {len(keep)} contiguous rows from the segment start ({reason})")
    status = {k: labels[k].text() for k in keep}
    check_sign([status[k] for k in keep], [current[k] for k in keep])
    t0 = time_s[keep[0]]
    rows = [(round(time_s[k] - t0, 6), current[k], surface[k]) for k in keep]
    if max(abs(r[1]) for r in rows) > 20 or not all(-20 <= r[2] <= 80 for r in rows):
        raise AdapterError("Values outside the expected range, check units")
    assert not any("core" in h.casefold() for h in table.requested)
    audit = {
        "window": window, "cell": eligible[0], "eligible_cells": eligible, "block_index": block,
        "rule": "lowest identifier among instrumented cells unless one was named, rows from block start",
        "discharge_start_row": next((j for j, k in enumerate(keep) if status[k] == "DCH"), None),
        "rest_start_row": next((j for j, k in enumerate(keep) if status[k] == "PAU"), None),
        "headers_present": table.headers, "columns_decoded": table.requested,
        "reserved_columns_not_decoded": [h for h in table.headers if "core" in h.casefold()],
        "map": {"time_s": "ProgTime duration, ms to s, minus first value",
                "current_a": "Current_A_, A, unchanged, positive on charge",
                "surface_c": "SurfTemp_C_, deg C, unchanged"},
        "synchronization": "stored on shared rows, no independent thermal clock in this file",
        "phase_starts": [[j, status[k]] for j, k in enumerate(keep) if j == 0 or status[k] != status[keep[j - 1]]],
        "clock_reversals_bridged": sum(b < a for a, b in zip(time_s[keep[0]:keep[-1]], time_s[keep[0] + 1:keep[-1] + 1])),
        "block_rows": len(time_s), "rows": len(rows), "event_rows_dropped": dropped,
        "stopped_by": reason, "programme_time_at_start_s": t0, "duration_s": rows[-1][0],
        "status_values": sorted({status[k] for k in keep}),
        "current_range_a": [min(r[1] for r in rows), max(r[1] for r in rows)],
        "surface_range_c": [min(r[2] for r in rows), max(r[2] for r in rows)],
        "surface_first_c": rows[0][2],
    }
    return rows, audit


def extract(path, max_seconds=3600.0, block=0, window="prefix"):
    """Return (rows, audit) for the first instrumented cell by identifier.

    window="prefix" stops at max_seconds. window="first_cycle" takes the first
    charge, discharge and rest, and refuses if any break interrupts them.
    window="two_cycles" takes the first two, and tolerates a repeated log of at
    most 3 s (see contiguous_prefix).
    """
    if window not in ("prefix", "first_cycle", "two_cycles"):
        raise AdapterError("Unknown window")
    loaded = _load(path, block)
    _, _, time_s, current, surface, labels = loaded
    if window != "prefix":
        cycles = 2 if window == "two_cycles" else 1
        end = first_cycle_end([c.text() for c in labels], cycles)
        keep, dropped, reason = contiguous_prefix(time_s[:end], current[:end], surface[:end], float("inf"),
                                                  3.0 if cycles == 2 else 0.0)
        if reason != "end_of_block":
            raise AdapterError(f"Cycle window is interrupted ({reason})")
        reason = "cycle_complete"
    else:
        keep, dropped, reason = contiguous_prefix(time_s, current, surface, max_seconds)
    return _package(loaded, keep, dropped, reason, window, block)


def extract_segments(path, cycles, block=0, bridge=False, cell=None):
    """The first cycles, cut wherever the clock runs backwards.

    Each piece is returned separately with its own time origin, so nothing is
    joined across a reset. Any other break is refused. bridge=True applies the
    repeated-log rule instead and exists only for sensitivity checks.
    """
    loaded = _load(path, block, cell=cell)
    _, _, time_s, current, surface, labels = loaded
    end = first_cycle_end([c.text() for c in labels], cycles)
    cuts = [0]
    if not bridge:
        cuts += [k for k in range(1, end) if time_s[k] < time_s[k - 1]]
    out = []
    for a, b in zip(cuts, cuts[1:] + [end]):
        keep, dropped, reason = contiguous_prefix(time_s[a:b], current[a:b], surface[a:b], float("inf"),
                                                  3.0 if bridge else 0.0)
        if reason != "end_of_block":
            raise AdapterError(f"Segment is interrupted ({reason})")
        reason = "cycle_complete" if b == end else "clock_reversal"
        out.append(_package(loaded, [a + k for k in keep], dropped, reason, f"{cycles}_cycles", block))
    return out


def extract_voltage(path, cycles, block=0, cell=None):
    """(time, current, voltage) on exactly the rows of the strict segments."""
    loaded, volts = _load(path, block, voltage=True, cell=cell)
    out = []
    for keep in _strict_rows(loaded, cycles):
        rows = [(round(loaded[2][k] - loaded[2][keep[0]], 6), loaded[3][k], volts[k]) for k in keep]
        if not all(1.5 <= r[2] <= 5 for r in rows):
            raise AdapterError("Voltage outside 1.5 to 5 V, check units")
        out.append(rows)
    return out


def _strict_rows(loaded, cycles):
    _, _, time_s, current, surface, labels = loaded
    end = first_cycle_end([c.text() for c in labels], cycles)
    cuts = [0] + [k for k in range(1, end) if time_s[k] < time_s[k - 1]]
    for a, b in zip(cuts, cuts[1:] + [end]):
        keep, _, reason = contiguous_prefix(time_s[a:b], current[a:b], surface[a:b], float("inf"))
        if reason != "end_of_block":
            raise AdapterError(f"Segment is interrupted ({reason})")
        yield [a + k for k in keep]


def write_observables(rows, path, header=("time_s", "current_a", "surface_c")):
    with Path(path).open("x", encoding="utf-8", newline="") as dest:
        out = csv.writer(dest, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.warwick", description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("run_dir", type=Path, help="Existing empty run folder, for example runs/first")
    parser.add_argument("--max-seconds", type=float, default=3600.0)
    parser.add_argument("--window", choices=("prefix", "first_cycle", "two_cycles"), default="prefix")
    parser.add_argument("--cycles", type=int, help="Write one file per clock-continuous segment of the first N cycles")
    parser.add_argument("--bridge-relog", action="store_true", help="With --cycles: sensitivity check only")
    parser.add_argument("--voltage", action="store_true", help="With --cycles: write only time, current and voltage")
    args = parser.parse_args(argv)
    try:
        before = sha256(args.source)
        if args.cycles and args.voltage:
            for k, rows in enumerate(extract_voltage(args.source, args.cycles), 1):
                write_observables(rows, args.run_dir / f"voltage_{k}.csv", ("time_s", "current_a", "voltage_v"))
            print(json.dumps({"voltage_files": k, "source_unchanged": sha256(args.source) == before}))
            return
        if args.cycles:
            audits = []
            for k, (rows, audit) in enumerate(extract_segments(args.source, args.cycles, bridge=args.bridge_relog), 1):
                target = args.run_dir / f"observables_{k}.csv"
                write_observables(rows, target)
                audits.append(dict(audit, file=target.name, observables_sha256=sha256(target)))
            whole = {"segments": audits, "bridged": args.bridge_relog, "source_member_sha256": before,
                     "source_unchanged": sha256(args.source) == before}
            with (args.run_dir / "extraction_audit.json").open("x", encoding="utf-8") as dest:
                json.dump(whole, dest, indent=2, allow_nan=False)
            print(json.dumps([{k: a[k] for k in ("file", "rows", "duration_s", "event_rows_dropped", "stopped_by",
                                                 "reserved_columns_not_decoded")} for a in audits], indent=2))
            return
        rows, audit = extract(args.source, args.max_seconds, window=args.window)
        target = args.run_dir / "observables.csv"
        write_observables(rows, target)
        audit.update(source_member_sha256=before, source_unchanged=sha256(args.source) == before,
                     observables_sha256=sha256(target))
        with (args.run_dir / "extraction_audit.json").open("x", encoding="utf-8") as dest:
            json.dump(audit, dest, indent=2, allow_nan=False)
    except (AdapterError, OSError) as exc:
        parser.exit(2, f"No observables written: {type(exc).__name__}: {exc if isinstance(exc, AdapterError) else 'file access'}\n")
    print(json.dumps({k: audit[k] for k in ("cell", "rows", "duration_s", "event_rows_dropped", "stopped_by",
                                            "columns_decoded", "reserved_columns_not_decoded")}, indent=2))


if __name__ == "__main__":
    main()
