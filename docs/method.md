# Model and interpretation

RivalTwin checks claims about hidden states. Its [main estimate](#main-estimate) is a standard Bayesian interval, shown with the result of the [claim gate](#the-claim-gate). The sections in between record how the checks came about.

## Why rivals exist

Let $T_c$ and $T_s$ be core and surface temperature, $T_a$ ambient, $q$ internal heating, $C_c,C_s$ heat capacities, $g$ core-to-surface conductance and $h$ external conductance. The governing balances are

$$
C_c \dot T_c = q-g(T_c-T_s), \qquad
C_s \dot T_s = g(T_c-T_s)-h(T_s-T_a).
$$

All parameters are positive. Capacities are in J/K, conductances in W/K, heat in W and time in s. With constant ambient and both nodes initially equilibrated at that temperature, put $y=T_s-T_a$. Eliminating the core yields

$$
A\ddot y+B\dot y+hy=q,\qquad
A=\frac{C_c C_s}{g},\qquad B=C_c+C_s+\frac{C_c h}{g}.
$$

Starting with $y(0)=\dot y(0)=0$, any parameter set with the same $A,B,h$ gives the same surface trajectory for the same heating. Choose a new surface capacity $s>0$ and compute

$$
C_s'=s,\quad C_c'=B-s-\frac{Ah}{s},\quad
g'=\frac{C_c's}{A}.
$$

Discard nonpositive capacities and any candidates outside the declared bounds. This gives a constructive family. The predicted core generally changes because $T_c=T_s+[C_s\dot T_s+h(T_s-T_a)]/g$. At variable ambient the corresponding balance for the absolute surface temperature includes the term $(C_c h/g)\dot T_a$. That coefficient can differ between otherwise equivalent candidates.

The solver uses the exact two-state matrix exponential for each piecewise-constant input interval. States remain continuous across a change in ambient. Numerically the implementation uses ordinary floating point.

## Synthetic calculation

The anchor is $(C_c,C_s,g,h)=(40,10,1,0.2)$. This gives $A=400$ and $B=58$. The demonstration varies $C_s$ over the integers 4 through 10 J/K, including the anchor once. Compare the extreme core predictions at 600 s. The synthetic decision is whether $T_c(600)\ge45$ °C. For two idealized sensor bands with half-width 0.10 °C, the bands are disjoint when the predicted surface gap exceeds 0.20 °C. This is a pairwise terminal check. It ignores modeling errors and does not establish optimal experimental design.

## Surface-only screen

The screen processes one continuous ageing segment of 30–50,000 rows. It rejects intervals outside 0.5–1.5 s, temperatures outside −20 to 80 °C and currents outside ±20 A as data-format checks. Application bounds here have no battery safety meaning.

- Set both initial temperatures to the declared ambient. The first observed offset is reported. The chosen segment must plausibly start in equilibrium.
- Use $q=R_\mathrm{eff} I^2$ with the left endpoint current for each interval. This deliberately simple proxy omits reversible heat, state dependence, ageing of resistance and sensor dynamics. $R_\mathrm{eff}$ is a fitted heat coefficient. It is not a DC resistance measurement. Terminal voltage times current includes energy storage and cannot replace the heat input.
- Fit on the first floor(0.60 × row count) samples. Carry the state into the remaining samples without resetting. Replay the recorded input. The second segment evaluates surface prediction for a prescribed current trajectory.
- Search 54 anchors with total capacity in {50,65,80} J/K, surface fraction in {0.1,0.2}, $g$ in {0.3,0.8,1.0} W/K, and $h$ in {0.1,0.2,0.3} W/K. For each, the predicted rise is linear in $R_\mathrm{eff}$. Compute its least-squares value on the fit interval and clip to [0.005,0.10] Ω. Select the least surface RMSE. The search order resolves exact ties.
- Compare each block's surface RMSE separately with the declared maximum. Bias is the mean of prediction minus observation. The illustrative 0.5 °C criterion should be frozen before fitting. Surface failure blocks interpretation of core spread.
- Construct rivals only for that selected anchor, sharing the fitted coefficient. Include the anchor and sample $C_s$ from 4 through 20 J/K in 1 J/K steps. Retain total capacity 45–95 J/K, core capacity 25–85 J/K and $g$ of 0.15–2 W/K. The algorithm checks surface equivalence against the anchor to $10^{-7}$ °C. The range is over per-model **maxima on the later interval**. Peaks need not coincide. With an optional threshold, equality counts as at or above.

These are deliberately broad exploratory assumptions. There is no experimental justification here for these parameter bounds or their probabilities. Constraining total heat capacity independently can greatly narrow or remove the apparent ambiguity. Inspect boundary hits, offset, residuals, robustness to bounds and the single-anchor comparison before drawing conclusions.

This finite search does not exhaust all nearly fitting models. Its range is neither a confidence interval nor a calibration guarantee. Even a single surviving model could be wrong. The appropriate conclusion is conditional on the assumptions, observed inputs, data quality and candidate set. No measured core result has been obtained.

## Uncertain reference temperature

`rivaltwin/reference.py` replaces the fixed ambient by one constant level $L$, used for both the surroundings and the starting state, and fits $T_s = L + R_\mathrm{eff}\,b(t)$ by exact bounded least squares, where $b$ is the unit surface rise of one grid anchor. The bounds on $L$ are declared beforehand. All other bounds and the no-refit rule are unchanged.

Surface data cannot say whether a fitted $L$ is a true chamber level or a sensor offset. If it is an offset, the core rises from the nominal temperature instead of from $L$. After a pass, the core-peak range is therefore reported under both readings, and over every level that still meets the limit on both intervals. After a misfit, no core range is reported.

The run is eligible only if the median rival spread, computed from current alone, is at least a declared multiple of the surface limit.

## Two heat laws

`rivaltwin/heatlaws.py` compares $q=R I^2$ with $q=R I^2+P I$, where $I$ is positive on charge and $P$ is a constant in volts. The second term changes sign with the current, as reversible heat does. A real entropic coefficient varies with charge state, so a constant $P$ is only a first approximation. Neither term is a measured property.

For fixed thermal parameters the surface is linear in $(L,R,P)$. Each grid model is solved exactly inside declared bounds on cycle 1, then replayed through cycle 2 with no refit and no state reset. The simple law is nested in the richer one, so only the unseen cycle can favour the richer law. Because cycle 2 repeats the programme of cycle 1, the fair baseline is the measured cycle 1 surface replayed at the same phase time, not a held value.

Within each law the symmetry partners still share one surface, because the symmetry holds for any heat input. A core range is computed only for a law that meets the limit on both cycles.

## Resistance that depends on charge state

`rivaltwin/chargestate.py` uses $q=R(z)I^2$, where the depth of discharge $z$ is counted from the measured current and $R$ is piecewise linear with knots at 0, 0.5, 0.8 and 1. The count is zero at the end of every charge and is scaled by the first discharge.

The record is cut wherever the clock runs backwards. The first segment starts at equilibrium. Each later segment has its own free starting surface and core offset, so no state crosses a reset. The surface is still linear in every fitted number, and each grid model has one exact bounded solution.

The symmetry partners survive a free start. If the anchor starts at $(T_{c0},T_{s0})$, a partner with $(C_s',g')$ starts its core at

$$
T_{c0}' = T_{s0} + \frac{C_s'\,\dot T_s(0) + h\,(T_{s0}-L)}{g'},
$$

with $\dot T_s(0)$ taken from the anchor. It then has the same surface for all later times.

A test cycle that repeats the fitted cycles is an easy test. The screen therefore also reports the error of simply copying the previous measured cycle. Meeting the limit without beating that copy shows consistency, not generalization.

## Freezing the audit's claim

`rivaltwin/audit.py` records what the method claims before the core is revealed. The range runs from the lowest to the highest core peak over all models that meet the surface limit, under both readings of the fitted level. For a threshold, the verdict is *safe* if the whole range is below it, *exceeds* if the whole range is at or above it, and *ambiguous* otherwise. Verdicts are stored for a whole ladder of thresholds, so none can be chosen afterwards to flatter the method.

Three baselines are stored beside it (the later benchmark made the third kind the main estimate): the 95 % confidence interval of the best twin's core peak with independent errors, the same with a first-order autocorrelation correction, and a likelihood-weighted 95 % interval over the grid. The last is the serious competitor. If it gives the same verdicts, the audit adds clarity and not statistical power.

Here the core node is read as the centre of the cell. For a long, uniformly heated cylinder of length $\ell$ and radial conductivity $k$, the centre-to-surface conductance is $4\pi k\ell$, and bounds on $g$ must use that value. The mapping is exact only in steady state. A volume-average core has twice that conductance. If $g$ is bounded or fitted as an average core, the centre rises about twice as far above the surface as the core node does. The [simulator benchmark](#blind-benchmark-on-a-layered-simulator) shows what happens when the two are mixed up.

## Fixing the heat scale from voltage

Surface data leave the overall heat scale free, so a known heat capacity cannot narrow the core range alone. `rivaltwin/energy.py` removes that freedom with the first law. Between two equal charge states the net electrical energy put in must leave as heat:

$$
Q_\mathrm{cycle} = \oint V I\,dt - \Delta q\,\bar V ,
$$

with $I$ positive on charge and a small correction for a charge imbalance $\Delta q$. No open-circuit voltage or resistance is needed. Entropic heat cancels between charge and discharge only to first order.

The audit refits each thermal model with its total cycle heat fixed at the balance and at both ends of a declared tolerance. The balance is an input measured on the cell, so a prediction that uses it is conditional on the recorded current and voltage of that cycle.

## Replaying frozen fits on another programme

A model that passes on repeated cycles may only have learned that cycle. `rivaltwin/rpt.py` replays every admissible fit on a reference test with other current rates, keeping its thermal parameters and resistances unchanged. Only two numbers are estimated per fit, on a calibration window: a constant temperature level, and the offset between the cycler clock and the temperature logger clock, which share no stated start.

A fit passes if its surface error meets the limit on both the calibration and the test window, and if it beats a constant temperature on the test window. The second condition matters because pulses barely move the surface, so the limit alone would be easy to meet. If the best twin fails, no core range may be issued beyond the original programme.

An offset fitted through the model can absorb model error. Check it against the first surface rise after a sharp current step. That rise can only come after the step, so it gives an upper limit on the offset without using the model. Report how the result changes across plausible offsets.

## One cell, two coolings

`rivaltwin/shared.py` fits two records with common heat capacities, internal conductance $g$ and resistance, while each setup keeps its own external conductance $h$, temperature level and starting state.

This also bears on hidden-state ambiguity. The response of the surface to core heat is $1/(A s^2 + B s + h)$ with $A = C_c C_s/g$ and $B = C_c + C_s + C_c h/g$. For one value of $h$, a whole family of models shares $A$ and $B$. For two values, the difference of the two $B$ also fixes $C_c/g$, so within this structure only one member of the family fits both. Testing the same cell under two known, different coolings is therefore more informative than repeating one test. Noise and model error can still leave a wide range in practice.

The principle is not new, and no claim is made to it.

Scaling all capacities, conductances and heat together changes no temperature, so the fit uses a fixed total capacity and any physical scale must come from elsewhere.

The logger clock is tied to the cycler clock by the current pulses, not through the model. The unused record supplies only its own pulse timing and, from its opening rest, a level and a starting state. Everything after that rest is scored. If the unused record repeats an earlier programme, the earlier measured surface is replayed as a baseline. Passing without beating it is reported as `REPEAT_ONLY`.

External conductance belongs to the setup, not to the cell. A value fitted in one test may not hold in the next, even with the same equipment and programme.

## The claim gate

A surface fit can look convincing and still say nothing about a hidden state. `rivaltwin/gate.py` therefore holds back every hidden-state range until five checks pass. The models receive the test record with all scored temperatures removed.

**Rival models.** The gate takes a set of models, each refitted to the earlier records, and never a single one. It keeps those whose error on the earlier records is at most `fit_limit_c`, or 1.35 times the best error if that is larger. It blocks if nothing fits or if only one model fits. It also blocks if the search rather than the data ends the range: just beyond the hottest and the coolest fitting model, there must be a supplied model that does not fit. "Just beyond" means within 1 °C or half the width of the range, whichever is larger. The cool end may stay open where the hidden state is as cool as the surface, since a cell heated from inside cannot go lower. The remaining checks use the best-fitting model.

An independent physical limit may end the range instead of the data. State it as text in the rule entry `known_limits`. The reason then names it, because the range is only as good as that limit.

**New programme.** Records are cut into steps where the current changes sign, stops, or jumps by more than 2 % of the largest current. A step counts as new if no earlier record holds the same level after the same previous level. The calibration part of the test counts as an earlier record. Durations are ignored, so a stretched repeat is still a repeat. The share of scored time in new steps must reach `min_new_share`.

**Better than a copy.** Each test step is replaced by the measured surface of the closest earlier step. This is done per record and for all records together, both as measured and shifted to match the calibration part. The twin must beat the strongest copy and the best possible constant.

**Cooling may change.** An earlier cooling value is never trusted, because it belongs to the setup. The gate runs the twin over a list of cooling values and keeps all that the calibration part allows. Each of them must meet the limit on the scored part. If only some do, the result is `unresolved`: the calibration part does not tell the cooling well enough. A rest without heat never does.

Guards keep rival coolings from being tuned away. Candidates must extend at least 25 % beyond the earlier values on both sides and may not skip more than 15 %. The calibration limit may not go below half the error limit. A twin that ignores the cooling it is given is refused.

If all checks pass, the reported range covers the hidden peak of every rival and every allowed cooling that also meets the limit on the new test. It does not cover errors of the model structure, and it is still a prediction. The gate cannot tell whether rivals were left out or supplied without being refitted. Each result lists these gaps under `cannot_detect`.

`gate.json` has this form. Every record file has the columns `time_s,current_a,surface_c,depth`.

```json
{
  "earlier": [{"name": "ageing", "file": "ageing.csv"}],
  "test": {"name": "reference test", "file": "test.csv", "scored_from_s": 7200},
  "rivals": [
    {"core_capacity": 48, "surface_capacity": 12, "internal_conductance": 0.6, "earlier_cooling": [0.15],
     "resistances": [0.02, 0.02, 0.035, 0.095], "level_bounds": [23.5, 26.5]},
    {"core_capacity": 45, "surface_capacity": 15, "internal_conductance": 0.4, "earlier_cooling": [0.15],
     "resistances": [0.02, 0.021, 0.034, 0.096], "level_bounds": [23.5, 26.5]}
  ],
  "rule": {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "fit_limit_c": 0.15, "min_new_share": 0.25,
           "cooling_candidates": [0.1, 0.11, 0.12, 0.13, 0.145, 0.16, 0.18, 0.2],
           "note": "declared before the test was opened"}
}
```

The numbers above are invented, and a real set needs many more rivals. The default thresholds are judgements and should be declared before a test is opened.

## Two coolings, tested on invented cells

`rivaltwin/twocool.py` uses three invented cells and no measured data. Each cell is tested twice with the same current and different cooling. All two-node models on a grid of capacity split and internal conductance are refitted, and the core range covers every model within the declared surface error. The settings and success criteria were fixed before the first run. That run gave impossible ranges because of a faulty approximation. The range calculation was corrected and the study rerun with unchanged settings.

**How different must the coolings be?** The table gives the width of the core range in °C for the three cells. The data are noise-free here, and the error is the misfit a model is allowed.

| Cooling ratio | Error 0.05 °C | Error 0.1 °C | Error 0.2 °C |
|---:|---|---|---|
| 1.25 | 10.8, 16.9, 8.6 | 50.5, 81.9, 26.5 | over 400 |
| 1.5 | 7.4, 10.6, 5.2 | 18.0, 26.6, 11.9 | 90 to 374 |
| 2 | 5.7, 6.2, 4.9 | 12.5, 17.6, 9.3 | 29 to 85 |
| 3 | 5.8, 5.6, 5.0 | 14.4, 16.7, 9.4 | 24 to 77 |
| 5 | 6.5, 9.2, 5.1 | 15.3, 22.6, 9.6 | 40 to 188 |

The target was a width of at most 10 °C in every cell, and at most half the width with equal coolings, at an error of 0.1 °C. No ratio met it. A ratio of 2 to 3 gave the narrowest ranges and a larger ratio did not help. At 0.05 °C a ratio of 2 would have met the target, but that error was not the declared one. With equal coolings the range is limited only by the grid, so those widths are not physical.

**Are wrong models noticed?** At a ratio of 2, eight cases were run on each cell with three noise seeds. All refitted rivals went through the claim gate with a limit of 0.5 °C, and the released range was compared with the true core peak of a new test.

| Invented truth | Allowed | Width of the released range, °C | Error of the single best model, °C |
|---|---:|---|---|
| Two nodes, as assumed | 9 of 9 | 3.0 to 6.7 | −0.1 to 0.3 |
| Ten shells inside | 9 of 9 | 2.2 to 4.4 | −4.2 to −0.8 |
| Surface sensor reads 10 % low in later tests | 9 of 9 | 4.1 to 8.1 | 1.7 to 2.4 |
| Resistance grows 15 % between tests | 7 of 9 | 3.0 to 5.1 | −3.9 to −0.6 |
| Cooling rises or falls 20 % during each test | 0 of 18 | | −1.0 to 2.3 |
| Cooling rises 50 % during each test | 0 of 9 | | −1.2 to −0.4 |
| Room warms 1 °C during each test | 0 of 9 | | 0.9 to 2.2 |

The single-model errors refer to the first test, where the core gets hotter than in the scored part of the new one. No released range missed the true core peak. This was an easy test: the scored part was mild, with a true core peak of only 30 to 32 °C, because the hardest discharge lay in the calibration part. The first version of the gate judged only the best model. There, the best model passed both the fit and the gate while more than 1 °C wrong in 21 of 72 cases, which is why the gate now needs all rivals.

The gate gave no sign that extra internal structure or a sensor scale error was present. The drifting cases were stopped because the noise was known and the allowed error was small, 0.14 °C. A looser allowance could let them through. That was not tested. At a limit of 0.3 °C the gate allowed the correct model in only 2 of 9 cases. Three cells, one current programme and one ratio do not support a general rule.

## Blind benchmark on a layered simulator

`rivaltwin/bench.py` asks whether the audit can judge the core of a cell it does not model correctly, and whether it adds anything to a standard Bayesian interval. **On this benchmark it did not. The Bayesian interval was as safe and decided far more.**

**The invented cell.** The simulator shares no thermal code with the two-node model. It has 24 radial layers around a hollow centre, resistance that falls when hot, slow diffusion losses, reversible heat, heat lost through the ends, cooling that grows with temperature, a wandering room temperature, and a surface sensor that lags, reads low, drifts and is noisy. A severity of 0.1, 0.3 or 1 scales all of this except the layers and the noise. Each cell has two fitting tests with different cooling and one new test, whose core peak must be predicted.

**Keeping it blind.** `make` writes the surface readings and the true core peaks to separate files. `audit` reads only the surface file and freezes a range per method. `score` checks the hashes and then compares. Settings, methods and success criteria were fixed after three practice rounds on other cells, before the 108 scored cells existed.

**The methods.** All use the same two-node models, data and limit on internal conductance (0.4 to 2.5 W/K for an average core). The rise of the core node is doubled to give the centre, a factor taken from theory and not tuned. The Bayesian interval is a 95 % interval over the grid with weak priors, widened for residuals that are correlated in time. A threshold is decided if the whole range lies on one side of it. Forty thresholds per cell lie 0.5 to 20 °C above its highest surface reading.

| Method, 108 scored cells | Answered | Core range too low | Range too high | Thresholds decided | Decided correctly | Cells with a false *safe* |
|---|---:|---:|---:|---:|---:|---:|
| RivalTwin with its gate | 67 | 0 | 0 | 10 % | 10 % | 0 |
| All close fits, no gate | 108 | 1 | 0 | 48 % | 48 % | 0 |
| **Bayesian interval, correlated residuals** | 108 | 0 | 11 | 67 % | 66 % | 0 |

The first criterion was a false safe verdict in at most 2 % of cells, and RivalTwin met it. The second was to match the Bayesian interval's share of correct decisions, and RivalTwin missed it clearly.

- **RivalTwin was cautious, not sharp.** Every range it released held the true peak, but the median width was 17 °C, against 5 °C for the Bayesian interval. Without the conductance limit it answered in only 4 of 108 cells.
- **The Bayesian interval was not perfect.** It held the truth in 97 of 108 cells (90 %, for a nominal 95 %). All 11 misses were too high, by up to 6.4 °C, and gave 36 false *exceeds* verdicts among 4,320. Seven were at the full severity and none at the lowest.
- **The gate did not flag those misses.** The interval missed in 6 of the 67 cells the gate allowed and in 5 of the 41 it blocked. That difference is too small to mean anything.
- **What the core node means mattered more than the method.** Without the factor of two, the same Bayesian interval gave a false safe verdict in 63 of 108 cells.

This is invented data, and the simulator and the audit have the same author. The cell ranges are judgements, and the factor of two suits a simulator whose cells are heated almost evenly. The result covers one kind of cell and one current programme. It says nothing yet about a real cell.

## Main estimate

The benchmark above decided the design. `rivaltwin/estimate.py` holds the Bayesian interval with correlated residuals, moved out of the benchmark code. It is a standard method and not a contribution of this project.

**The interval.** For each surface share and internal conductance on a declared grid, one cooling and one temperature level per record and four shared resistances are fitted to all surface records together. Weak Gaussian priors apply: cooling 0.15 W/K within a factor of 2, level within 1 °C of nominal, each resistance 0.05 ± 0.05 Ω. Total capacity is fixed, because scaling it with everything else changes no temperature. The error variance is that of the best fit, multiplied by one plus twice the sum of the residual correlations up to one hour, with weights that fall linearly to zero. The benchmark used $(1+\rho)/(1-\rho)$ with the lag-one correlation $\rho$ instead, which the [rehearsal](#rehearsal-of-a-real-blind-test) showed to be overconfident. The larger of the two is used. The grid is refined where the posterior has weight, and the interval holds the central 95 % of the mixture. The surface readings of the scored part are used. The hidden state is not.

**The checks.** The same grid models are refitted to the earlier records only and pass through the claim gate as rivals. The gate does not see the scored readings when it predicts them.

**How they combine.** The interval is always reported, with `SUPPORTED` or `NOT SUPPORTED` and the failed checks beside it. *Safe* and *exceeds* are given only for a supported claim. Otherwise the entry reads `no verdict`. In the benchmark, which used the narrower intervals, holding them back in this way lowered the decided share from 67 % to 48 %, with no false *safe* either way, and did not single out the cells where the interval missed. Requiring the checks is therefore a deliberate caution for uses outside the benchmark, such as a repeated test or a twin that copies old data. It is not a measured gain. The benchmark's rivals also included both ends of a cooling scan, which this module leaves out, so its shares are a guide only.

`leans_on_declared_ends` lists the ends of the grid that hold more than 5 % of the posterior weight. There the interval depends on the declared limits, not only on the data.

**Centre or average core.** `hidden` is `centre` by default, with twice the rise of the average core. That factor holds for a uniformly heated solid cylinder in steady state. Use `average core` otherwise, and expect the centre to be hotter.

`estimate.json` has this form:

```json
{
  "earlier": [{"name": "test 1", "file": "one.csv"}, {"name": "test 2", "file": "two.csv"}],
  "test": {"name": "new programme", "file": "new.csv", "scored_from_s": 3600},
  "hidden": "centre",
  "thresholds_c": [40, 45, 50],
  "grid": {"surface_fraction": [0.05, 0.1, 0.2, 0.3, 0.45], "internal_conductance": [0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 2.5]},
  "rule": {"rmse_limit_c": 0.5, "calibration_limit_c": 0.25, "fit_limit_c": 0.25, "min_new_share": 0.25,
           "known_limits": "internal conductance, from a published radial conductivity"}
}
```

The values are examples. Declare them before opening a test. An optional `setup` entry changes the total capacity, the nominal temperature and the priors. Give `known_limits` only if the grid ends come from independent physical evidence. Further `setup` entries are `free_start` (each record gets its own starting surface and core), `error_memory_s` (3600 by default), `slow_heat_s` (delays for heat that lags the current) and `reversible_sd_v` (heat proportional to the current). Records need a surface reading in every row, and long records sampled every second are slow. Thinning them to about 20 s was enough for the invented cells.

## Rehearsal of a real blind test

`rivaltwin/blind.py` rehearses a planned test on cells with a measured core. The layered simulator of the benchmark follows the current programme of the Warwick data: three ageing cycles, cut where the clock restarts, and the start of a reference test. Records start away from equilibrium and the surface noise is 0.1 °C. The target is the peak core temperature during a 5 A discharge from full to nearly empty and the hour after it.

**Planned rule.** A result counts only if the joint surface error is at most 0.5 °C and the interval is at most half as wide as the *physics-only* range. That range is the surface peak plus $Q/(4\pi k\ell)$ for a conductivity between 0.25 and 1.8 W/(m K), with $Q$ the mean heat of the discharge. It needs no fit. In the rehearsal $Q$ came from the simulator and was almost exact, which favours this range. The interval had to hold the truth in 85 % of the rehearsal cells before any real core would be opened.

| Rehearsal, on new cells each time | Interval holds truth | Too low | Too high | Median width | Narrow enough |
|---|---:|---:|---:|---:|---:|
| Interval of the benchmark, 72 cells | 33 | 7 | 32 | 3.3 °C | 19 |
| Corrected interval, 72 cells | 68 | 0 | 4 | 8.4 °C | 0 |
| Corrected interval, layers but no other extra physics, 36 cells | 32 | 3 | 1 | 2.0 °C | 13 |

**Why the first interval failed.** Heat from slow diffusion continues after the current changes. The two-node model reads that delay as a slower, hotter core. The surface misfit stays close to the noise, but it lasts for hours, and the correlation between neighbouring rows does not reveal this. Adding a delayed heat term to the model helped little on 12 practice cells and was slow. Summing the residual correlation over an hour restored the coverage.

**What it means.** With realistic extra physics, the honest interval is about twice as wide as the physics-only range, so on this programme the surface record adds almost nothing about the core. With almost perfect physics it would still be narrow enough in only 13 of 36 cells. Two independent cells would then pass together in about 9 % of attempts. The check `cooling_may_change` also failed in all 180 cells, because the calm start of the reference test does not fix the cooling well enough. The real test was not run, and the measured core stays unopened.

The benchmark's 90 % coverage therefore does not carry over to other programmes. The benchmark's discharge ended before the resistance rises steeply, for example. The programmes differ in other ways too, and their effects were not separated.

These are invented cells from the same author as the method. Real cells may be easier or harder.
