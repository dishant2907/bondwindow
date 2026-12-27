# BondWindow: die-attach process window and capability study

A simulated thermocompression die-attach step, studied the way a process engineer would: physics model, designed experiment, response surfaces, then capability.

**Phase 2 (new)** rebuilds the bond step on published adhesive data and adds throughput and 12/16-high stacking. See [Phase 2](#phase-2-tc-ncf-bonding-on-published-material-data) and [`ROADMAP.md`](ROADMAP.md).

**Everything here is simulated.** The physics is standard, but the parameters are not calibrated to any real tool or material. Spec limits are illustrative and were chosen after a scoping run.

## Phase 1

### Problem
Bond temperature, force, time and film thickness pull in different directions. Hotter bonds cure better but warp more. More force removes voids but thins the bond line.

### Method
1. **Model** (`physics.py`): Stefan squeeze flow with cure-dependent viscosity, autocatalytic cure kinetics, gas compression and moisture-driven voids, Timoshenko warpage with shear lag.
2. **DOE** (`doe.py`): 30-run face-centred central composite design, quadratic response surfaces, ANOVA, lack-of-fit, desirability optimum, confirmation runs.
3. **Capability** (`capability.py`): 20,000-part Monte Carlo with input variation, Cpk, variance drivers, then a search for the recipe with the best worst-case Cpk.

### Results (simulated)
| Recipe | Temp / Force / Time / Film | Worst Cpk | In spec |
|---|---|---|---|
| Starting (centre) | 180 C / 70 N / 3.0 s / 32.0 um | -0.58 | 3.5% |
| Optimum on averages | 163.9 C / 110 N / 4.9 s / 28.2 um | 0.79 (cure) | 99.4% |
| Robust | 167.8 C / 98 N / 5.0 s / 31.7 um | **1.38** | >99.9% |

- The averages-only optimum looked good but was not capable, because cure sat too close to its limit once temperature varied.
- Temperature drives about 99% of warpage variation and 74% of cure variation. Film thickness drives about 90% of bond-line variation. That says what to control first.
- 18 of 20 confirmation readings fell inside the 95% prediction intervals. Both misses were warpage.

### Limits
- The cure and warpage surfaces show statistically significant lack of fit, so the final recipe was checked on the full model.
- The robust recipe sits at the 5 s edge of the studied range. A real study would extend that range.
- Input variation (for example 2 C on temperature) is assumed, not measured.

## Phase 2: TC-NCF bonding on published material data

High-bandwidth memory is stacked by thermocompression bonding with a non-conductive film (TC-NCF). The film must flow until the bumps touch, stay soft while the solder melts, then harden, all in about three seconds.

**What changed.** Cure kinetics, viscosity, geometry and heating rates now come from a published model (Oliver and Elabbasi, IMAPS 2015) instead of my own guesses. My version reproduces the paper's stated values: viscosity near 1e6 Pa.s at 20 C for all three films, the fastest cure nearly complete, and slower cures less complete.

**What it found (simulated)**
- **The fastest-curing film is the wrong choice.** It hardens before the bumps touch. In the best recipe, medium cure works on 99.95 % of parts. Fast cure works on 18 % and slow cure on under 1 %.
- **Cpk alone was misleading.** 30 of 3,780 combinations passed on Cpk. Retesting 25 of them on 4,000 parts each, only 1 truly passed. One had a Cpk of 1.35 with 4.3 % of parts failing, because solder contact time is skewed.
- **Force limits throughput.** At 300 N the best qualified recipe makes 800 bonds per hour. At 400 N a faster-curing film becomes usable and it makes 1,059, past the paper's 1,000 goal.
- **Stacks need more than a good single bond.** For 90 % stack yield, each bond needs 99.13 % at 12-high and 99.34 % at 16-high. In this model the lowest film layers finish under-cured (0.42 to 0.48 against a 0.80 limit), so they would need their own recipe or a final cure step.

![Phase 2](results/phase2.png)

**Limits.** Bump height, force range, part-to-part variation and spec limits are my assumptions. The best recipe sits at the top of the temperature range. The stack heat-flow model is simple and assumes a base held at 150 C, so the under-cure finding needs checking with a full thermal model. Misalignment, particles and tilt are not included.

## Run it
```
pip3 install -r requirements.txt
python3 run.py
python3 run_phase2.py
python3 -m pytest -q
```
`results/doe_runs_for_jmp.csv` opens directly in JMP or Minitab if you want to repeat the analysis there.

Built with AI coding assistance.
