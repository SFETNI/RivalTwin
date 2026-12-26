<h1 align="center">RivalTwin</h1>

<p align="center"><b>Your digital twin fits the sensor. Should you believe what it says about the part you cannot measure?</b></p>

<p align="center">
<a href="#see-it-in-a-lab">In a lab</a> ·
<a href="#where-it-could-help">Where it could help</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#evidence">Evidence</a> ·
<a href="#limits">Limits</a>
</p>

<p align="center"><img src="figures/same-surface.svg" width="900" alt="Animation. Two simulated twins have the same surface temperature, 38.2 °C. Twin A predicts a core of 40.9 °C, below the example limit of 45 °C. Twin B predicts 46.0 °C, above it."></p>

A battery cell overheats from the inside, but the sensor sits on the outside. A digital twin fills the gap. The trouble is that several twins can match the sensor equally well and still disagree about the core.

**RivalTwin is a small Python tool that looks for those rivals before you trust the answer.** It gives a range for the hidden temperature, runs five checks on it, and withholds the verdict if one fails.

> **Status: version 0.1, research software.** All results here come from simulated cells. Nothing has been validated against a measured core temperature. Do not use it for safety decisions.

## See it in a lab

<p align="center"><img src="figures/workflow.svg" width="900" alt="Animated flowchart. Measure current and surface temperature, fit many twins, estimate a range for the core, then question the claim with five checks. If every check passes there is a verdict for your limit. If not, the report names the failed check, and the test is improved and repeated."></p>

**Example.** A battery lab wants to know whether a cell stays below 40 °C inside during a new charging programme.

1. The lab records current and surface temperature in two earlier tests and in the new one.
2. RivalTwin fits a whole family of twins to all three records.
3. It reports a 95 % range for the core peak, with the result of each check.
4. The lab gets a verdict for its limit, or learns which check failed.

The built-in demo plays two such cases on a simulated cell. In the second, the "new" test only repeats an old one. The fit is good both times, but only the first earns a verdict.

<p align="center"><img src="figures/checks.svg" width="900" alt="Animated table of the five checks. The new test passes all five and gets the verdict safe. The repeated test fails the check for novelty and gets no verdict."></p>

A refusal is useful too, because it tells you what to do next:

<p align="center"><img src="figures/next-step.svg" width="900" alt="Flowchart with six outcomes and a next step for each. Too few rivals: search wider or measure the heat. Large surface error: check the sensor or the physics. Repeated test: run new current steps. Old data predict it as well: choose a different test. Uncertain cooling: record a longer start or measure the cooling. Range too wide: put a core sensor in one sample cell."></p>

## Where it could help

The same question comes up wherever a sensor sits outside and the critical spot is inside.

| Who | The sensor sees | The twin claims | Decision at stake |
|---|---|---|---|
| **Battery lab** | Cell surface temperature | Core temperature | Is this charging programme gentle enough? |
| Electric motor maker | Housing temperature | Winding hot spot | How long can it run at overload? |
| Power electronics team | Heat sink temperature | Chip temperature | Can the load go up? |
| Heat treatment shop | Furnace and part surface | Temperature at the centre of the part | Has the centre been hot long enough? |
| Chemical process team | Reactor wall temperature | Hot spot inside | Is there enough margin? |

**Only the battery case is built in, and it has been tried on simulated cells only.** The other rows are ideas. They need your own thermal twins, connected through the [Python interface](#check-another-twin).

## Quick start

There is nothing to install. Python 3.10 or later and its standard library are enough. Run every command from the project root. On Windows you can use `py -3` instead of `python`.

```sh
python -B -m rivaltwin.estimate --demo --processes 4
```

This estimates the core of an invented cell twice. One test is new and passes every check. The other repeats an old programme, so its interval is shown without a verdict.

```sh
python -B -m rivaltwin.gate --demo
python -B -m unittest tests.test_thermal tests.test_gate
python -B -m unittest discover -s tests
```

The first line shows the checks alone. The second runs a quick part of the tests, and the third runs all of them in 5 to 20 minutes. An editable install (`python -m pip install -e .`) is optional and untested. It may download the build tool.

## Check your own records

Put the records in a fresh folder, each as a CSV with the columns `time_s,current_a,surface_c,depth` (depth of discharge, 0 to 1), and describe them in `estimate.json`. The [method](docs/method.md#main-estimate) gives the format.

```sh
python -B -m rivaltwin.estimate runs/first --processes 4
```

`report.json` holds the interval, the result of each check, one verdict per threshold and the list of undetectable errors. The built-in models are two-node thermal models. Set `free_start` in the `setup` entry if a record does not start in equilibrium.

| Check | Question |
|---|---|
| `rival_models` | Do several refitted models fit, and do the data rather than the search end their range? |
| `surface_limit` | Does the prediction meet the declared error limit? |
| `new_programme` | Does enough of the test follow current steps that no earlier record contains? |
| `beats_copy` | Does the twin beat replaying earlier measurements, and the best constant? |
| `cooling_may_change` | Does the limit hold for every cooling value that the test's own calibration part allows? |

**What the checks miss.** They cannot detect extra internal structure, a surface sensor that reads low in proportion, or rivals that were left out. A claim that passes can still be wrong.

### Check another twin

Use `rivaltwin.gate.check(rivals, earlier, test, start, rule)` to run the checks on your own twins. Supply several refitted rivals, never one model alone. This route reports the range over the rivals instead of a Bayesian interval. `TwoNodeTwin` in `rivaltwin/gate.py` shows what a twin must provide.

## Evidence

RivalTwin was tested on simulated cells whose true core temperature is known. **The first version was too sure of itself.** Its ranges ignored small errors that last for hours.

<p align="center"><img src="figures/rehearsal.svg" width="900" alt="Animated chart of 72 predicted ranges before and 72 after the correction. Before, 33 of 72 hold the true core peak, with a typical width of 3.3 °C. After, 68 of 72 hold it, with a typical width of 8.4 °C."></p>

- **A good surface fit can hide a wrong core.** The first ranges fitted the surface well and missed the true peak in 39 of 72 cells.
- **An honest range can be too wide to use.** After the correction, the ranges were about twice as wide as a textbook estimate that needs no fitting.
- **Better physics alone would not fix this.** With almost perfect physics, only 13 of 36 cells gave a range narrow enough to be useful by the rule set beforehand.
- **RivalTwin is not a new estimation method.** Its main range is a standard Bayesian interval. In the benchmark below, that interval did better than a simple range over all rivals.

<details>
<summary><b>Blind benchmark on 108 simulated cells</b></summary>

A layered simulator played the real cell. The methods saw only its surface, froze their verdicts and were then scored against the known core of 108 simulated cells.

| | Bayesian interval | Range of rival models |
|---|---:|---:|
| Cells with a false *safe* | 0 | 0 |
| Cells answered | 108 | 67 |
| Range holds the true peak | 97 | 67 |
| Thresholds decided | 67 % | 10 % |
| Median width | 5 °C | 17 °C |

Holding the Bayesian interval back unless the checks passed lowered the decided share to 48 % and brought no measurable gain in accuracy. These numbers belong to the interval used then, before the correction below. The corrected interval was not scored on these cells. [Full result and limits](docs/method.md#blind-benchmark-on-a-layered-simulator).

</details>

<details>
<summary><b>Rehearsal of a test on real cells</b></summary>

The cells follow the current programme of a public dataset: slow charges, 5 A discharges and a surface sensor with 0.1 °C noise. The question was the peak core temperature during a full discharge.

| 95 % interval | Holds the true peak | Median width |
|---|---:|---:|
| As in the benchmark | 33 of 72 | 3.3 °C |
| Corrected for errors that last for hours | 68 of 72 | 8.4 °C |
| Corrected, on cells with almost no unmodelled physics | 32 of 36 | 2.0 °C |
| Surface peak plus textbook rise, given nearly exact heat | 169 of 180 | about 4 °C |

The correction is now the default of `rivaltwin.estimate`. [Details](docs/method.md#rehearsal-of-a-real-blind-test).

A test on real cells with a core sensor was planned. The rehearsal showed that it could not give a useful answer, so it was not run.

</details>

<details>
<summary><b>Run the studies again</b></summary>

Copy a settings file from `examples/` into a fresh folder as `protocol.json`. Each study takes between half an hour and two hours on 13 processes.

| Study | Settings | Command |
|---|---|---|
| Blind benchmark | `benchmark.json` | `python -B -m rivaltwin.bench make FOLDER`, then `audit`, then `score` |
| Rehearsal, first interval | `rehearsal-1.json` | `python -B -m rivaltwin.blind FOLDER` |
| Rehearsal, corrected | `rehearsal-2.json` | `python -B -m rivaltwin.blind FOLDER` |
| Rehearsal, almost perfect physics | `rehearsal-ideal.json` | `python -B -m rivaltwin.blind FOLDER` |
| Two different coolings | `two-coolings.json` | `python -B -m rivaltwin.twocool FOLDER` |

Add `--processes 13` to use several cores. The [two-cooling study](docs/method.md#two-coolings-tested-on-invented-cells) asks how much a second cooling says about the core.

To redraw all figures, run `python -B -m tools.draw_figures runs/figures`.

</details>

## Limits

- No comparison with a measured core temperature has been made.
- The simulators and the methods have the same author. Real cells may be easier or harder.
- One cell format, two-node models and a few current programmes were studied.
- That surface temperature alone cannot fix a thermal model is known. RivalTwin does not claim that finding.

More in the [limits](docs/limits.md) and the [method](docs/method.md), which gives the derivations, assumptions and thresholds.

<details>
<summary><b>Project layout</b></summary>

| Path | Contents |
|---|---|
| `rivaltwin/estimate.py` | Main estimate: Bayesian interval, shown with the checks |
| `rivaltwin/gate.py`, `claim.py` | The five checks, for any twin |
| `rivaltwin/thermal.py`, `pilot.py`, `inventory.py` | Two-node model, reference screen, dataset inventory |
| `rivaltwin/mat5.py`, `warwick.py` | MATLAB table reader and observable-only adapter |
| `rivaltwin/design.py`, `reference.py` | Power check, and the screen with an uncertain reference temperature |
| `rivaltwin/heatlaws.py` | Joule heat against Joule plus reversible heat, tested on an unseen cycle |
| `rivaltwin/chargestate.py` | Resistance that depends on charge state, fitted across separate clock segments |
| `rivaltwin/audit.py` | Frozen core range, verdict per threshold, and baseline intervals |
| `rivaltwin/energy.py` | Heat of one closed cycle from voltage and current |
| `rivaltwin/rpt.py` | Replay of frozen fits on a reference test with a different current programme |
| `rivaltwin/shared.py` | One cell in two setups: shared properties, separate cooling, one gated test |
| `rivaltwin/twocool.py` | Invented-data study of two coolings and of wrong models |
| `rivaltwin/bench.py` | Blind benchmark on a layered simulator, beside a Bayesian interval |
| `rivaltwin/blind.py` | Rehearsal of a real blind test on simulated cells |
| `rivaltwin/fixed_screen.py` | Fixed-reference run with diagnostics and a hashed manifest |
| `tests/` | Offline tests on invented data only. The full suite takes 5 to 20 minutes |
| `examples/` | Settings of the simulation studies, and the results drawn in the figure |
| `docs/` | Method, limits, Warwick data guide and screens |

The [Warwick data guide](docs/warwick.md) names the authors and DOI of the public dataset that the research screens read. No experimental data are included.

</details>

## How this was made

Claude, an AI coding agent, wrote the code, tests, figures and documents under the direction of Seifallah Elfetni. The [change log](CHANGELOG.md) lists what is in this version.

## Licence

[MIT](LICENSE). To cite RivalTwin, use [CITATION.cff](CITATION.cff).
