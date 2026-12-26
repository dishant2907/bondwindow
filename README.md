# BondWindow: die-attach process window and capability study

A simulated thermocompression die-attach step, studied the way a process engineer would: physics model, designed experiment, response surfaces, then capability.

**Everything here is simulated.** The physics is standard, but the parameters are not calibrated to any real tool or material. Spec limits are illustrative and were chosen after a scoping run.

## Problem
Bond temperature, force, time and film thickness pull in different directions. Hotter bonds cure better but warp more. More force removes voids but thins the bond line.

## Method
1. **Model** (`physics.py`): Stefan squeeze flow with cure-dependent viscosity, autocatalytic cure kinetics, gas compression and moisture-driven voids, Timoshenko warpage with shear lag.
2. **DOE** (`doe.py`): 30-run face-centred central composite design, quadratic response surfaces, ANOVA, lack-of-fit, desirability optimum, confirmation runs.
3. **Capability** (`capability.py`): 20,000-part Monte Carlo with input variation, Cpk, variance drivers, then a search for the recipe with the best worst-case Cpk.

## Results (simulated)
| Recipe | Temp / Force / Time / Film | Worst Cpk | In spec |
|---|---|---|---|
| Starting (centre) | 180 C / 70 N / 3.0 s / 32.0 um | -0.58 | 3.5% |
| Optimum on averages | 163.9 C / 110 N / 4.9 s / 28.2 um | 0.79 (cure) | 99.4% |
| Robust | 167.8 C / 98 N / 5.0 s / 31.7 um | **1.38** | >99.9% |

- The averages-only optimum looked good but was not capable, because cure sat too close to its limit once temperature varied.
- Temperature drives about 99% of warpage variation and 74% of cure variation. Film thickness drives about 90% of bond-line variation. That says what to control first.
- 18 of 20 confirmation readings fell inside the 95% prediction intervals. Both misses were warpage.

## Limits
- The cure and warpage surfaces show statistically significant lack of fit, so the final recipe was checked on the full model.
- The robust recipe sits at the 5 s edge of the studied range. A real study would extend that range.
- Input variation (for example 2 C on temperature) is assumed, not measured.

## Run it
```
pip3 install -r requirements.txt
python3 run.py
python3 -m pytest -q
```
`results/doe_runs_for_jmp.csv` opens directly in JMP or Minitab if you want to repeat the analysis there.

Built with AI coding assistance.
