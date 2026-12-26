import argparse
import csv
import json
from pathlib import Path
from zipfile import BadZipFile

from .inventory import discover, inventory
from .pilot import read_observations, screen
from .thermal import synthetic


def run(args):
    if args.cmd == "demo":
        return synthetic()
    if args.cmd == "discover":
        return {"candidate_names_only": discover(args.downloads)}
    if args.cmd == "inspect":
        report = inventory(args.source)
        if not args.list_files:
            del report["files"]
        return report
    return screen(read_observations(args.csv), args.ambient_c, args.rmse_limit, args.threshold_c)


def main():
    parser = argparse.ArgumentParser(prog="python -m rivaltwin", description="Offline checks on hidden-state claims of thermal twins")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="Run the invented pair and five intermediate rivals")
    find = sub.add_parser("discover", help="List top-level candidate names only")
    find.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    spec = sub.add_parser("inspect", help="Count members of one selected folder or ZIP without extraction")
    spec.add_argument("source", type=Path)
    spec.add_argument("--list-files", action="store_true", help="Include relative member names in local output")
    fit = sub.add_parser("screen", help="Fit one canonical, observable-only ageing segment")
    fit.add_argument("csv", type=Path)
    fit.add_argument("--ambient-c", type=float, required=True)
    fit.add_argument("--rmse-limit", type=float, required=True, help="Predeclared surface RMSE limit in deg C")
    fit.add_argument("--threshold-c", type=float, help="Optional predeclared diagnostic threshold")
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    except (ValueError, OSError, ArithmeticError, csv.Error, BadZipFile) as exc:
        parser.exit(2, f"Could not run {args.cmd}: {exc}\n")


if __name__ == "__main__":
    main()
