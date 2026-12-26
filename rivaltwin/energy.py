"""Heat released over one closed cycle, from terminal voltage and current only.

Between two equal charge states the net electrical energy put into a cell can
only leave as heat. The balance needs no open-circuit voltage, no resistance
and no temperature.
"""

import argparse
import csv
import json
from math import fsum
from pathlib import Path

from . import chargestate as cs
from .fixed_screen import _dump


def closed_cycle(times, current, voltage, start, stop, max_imbalance=0.02):
    """Energy balance from row start (empty) through charge and discharge to row stop."""
    steps = [(times[k + 1] - times[k], current[k], (voltage[k] + voltage[k + 1]) / 2) for k in range(start, stop)]
    energy_in = fsum(dt * i * v for dt, i, v in steps if i > 0)
    energy_out = -fsum(dt * i * v for dt, i, v in steps if i < 0)
    charge_in = fsum(dt * i for dt, i, _ in steps if i > 0)
    charge_out = -fsum(dt * i for dt, i, _ in steps if i < 0)
    left = charge_in - charge_out
    if not charge_out or abs(left) > max_imbalance * charge_out:
        raise ValueError("The cycle does not close, so no heat can be inferred")
    correction = left * (voltage[start] + voltage[stop]) / 2
    return {"energy_in_j": energy_in, "energy_out_j": energy_out, "charge_out_ah": charge_out / 3600,
            "charge_imbalance_fraction": left / charge_out, "closure_correction_j": correction,
            "heat_j": energy_in - energy_out - correction, "duration_s": times[stop] - times[start]}


def run(run_dir, source_run):
    d = Path(run_dir)
    _, _, _, segments, cut = cs.load(source_run)
    last = segments[-1]
    with (d / f"voltage_{len(segments)}.csv").open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        if next(reader) != ["time_s", "current_a", "voltage_v"]:
            raise ValueError("Unexpected voltage file")
        t, i, v = zip(*(map(float, r) for r in reader))
    if t != last.times:
        raise ValueError("Voltage and surface files do not share the same rows")
    out = closed_cycle(t, i, v, cut, last.phases[-1][0] - 1)
    _dump(d / "energy_balance.json", out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rivaltwin.energy", description=__doc__.split("\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("source_run", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.run_dir, args.source_run), indent=2))


if __name__ == "__main__":
    main()
