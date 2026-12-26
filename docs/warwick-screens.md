# Research screens on the Warwick data

These commands came first and led to the checks in RivalTwin. They need the public [Warwick dataset](warwick.md), which is not included here. They never decode the measured core temperature. For your own records, start with the [main command](../README.md#check-your-own-records) instead.

Every step writes to a new folder under `runs/`. Most steps need a `protocol.json` in that folder, with the settings declared beforehand. The [method](method.md) explains each step. No example protocols are supplied for these screens.

## First screen

The first screen expects a separate UTF-8 CSV with exactly `time_s,current_a,surface_c`. Please verify the physical meaning of every column. See [the data guide](warwick.md).

```sh
python -B -m rivaltwin screen runs/run-001/observables.csv --ambient-c 25 --rmse-limit 0.5
```

The command prints a JSON report. The ambient temperature and the error limit above are examples.

| Result | Interpretation |
|---|---|
| `surface_misfit` | The anchor exceeds the declared error on at least one time block. The screen withholds the rival range. |
| `insufficient_candidates` | The search produced too few admissible candidates. |
| `conditional_family` | A finite family matches the anchor's surface response. Its predicted peak range depends on the specified bounds and heat model. |

## Later screens

The inventory command reads file metadata. It never extracts a ZIP or makes measurements available to the model. Select the dataset folder or ZIP itself.

```sh
python -B -m rivaltwin discover
python -B -m rivaltwin inspect "PATH_TO_CONFIRMED_DATASET"
```

An adapter reads the first eligible record of the short-term ageing table into a new run folder. It decodes only the columns it needs and never the core.

```sh
python -B -m rivaltwin.warwick PATH_TO/100cycles_dataTable.mat runs/run-001
```

Add `--window first_cycle` to take the first complete charge, discharge and rest instead of the first hour. With a `protocol.json` in the same folder, the second screen fits a reference temperature inside bounds declared beforehand. It first checks from the current alone that the run could reveal a disagreement.

```sh
python -B -m rivaltwin.reference runs/run-002
```

To compare two heat laws, extract with `--window two_cycles` and run the third screen. It fits both laws on cycle 1 and replays cycle 2 without refitting.

```sh
python -B -m rivaltwin.heatlaws runs/run-003 --processes 4
```

If a clock runs backwards, `--cycles 3` cuts the record there and writes one file per continuous segment. The fourth screen fits a resistance that depends on charge state on two cycles and replays the third. With both grids it takes several minutes.

```sh
python -B -m rivaltwin.warwick PATH_TO/100cycles_dataTable.mat runs/run-004 --cycles 3
python -B -m rivaltwin.chargestate runs/run-004 --processes 6
```

After a pass, the audit step refits inside independently sourced bounds and freezes a verdict (safe, ambiguous or exceeds) for every threshold on a declared ladder, beside confidence-interval baselines. It never reads a measured core value. It takes a few minutes.

```sh
python -B -m rivaltwin.audit runs/run-005 runs/run-004 --processes 6
```

The heat scale can be fixed from terminal voltage. The energy step balances one closed cycle, and the audit uses it when `protocol.json` declares a `heat_tolerance`.

```sh
python -B -m rivaltwin.warwick PATH_TO/100cycles_dataTable.mat runs/run-006 --cycles 3 --voltage
python -B -m rivaltwin.energy runs/run-006 runs/run-004
python -B -m rivaltwin.audit runs/run-006 runs/run-004 --processes 6
```

Frozen fits can then be replayed on the reference test, which runs a different current programme. Nothing thermal is refitted. The new folder needs its own `protocol.json`.

```sh
python -B -m rivaltwin.rpt runs/run-007 --extract PATH_TO/ShortTerm_RPT_dataTable.mat --frozen runs/run-006 --source-run runs/run-004 --processes 6
```

Two setups can share one set of cell properties while each keeps its own cooling. The `test` stage opens the declared unused record only if the frozen fit passed.

```sh
python -B -m rivaltwin.shared fit runs/run-008 --source-run runs/run-004 --used runs/run-007 --balance-run runs/run-006 --processes 6
python -B -m rivaltwin.shared test runs/run-008 --source-run runs/run-004 --used runs/run-007 --table PATH_TO/ShortTerm_RPT_dataTable.mat --block N
```

Every range predicted by these screens is marked `WITHHELD` until the claim gate passes. For the gate alone, put a `gate.json` in a fresh folder and run `python -B -m rivaltwin.gate runs/run-009`.
