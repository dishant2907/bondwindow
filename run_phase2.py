"""Phase 2 study: python3 run_phase2.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bondwindow import ncf

OUT = Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)

# 1. Does the model reproduce the published material behaviour?
checks = {
    "viscosity_20C_Pa_s (paper: 1e6 for all three)": {k: float(ncf.viscosity(0.0, 293.15, k)) for k in ncf.FLOW},
    "end_cure_270C (paper: fast nearly full, slower cures less)":
        {c: float(ncf.bond(ncf.Recipe(cure=c))["cure"][0]) for c in ncf.CURE_E2}}
print(json.dumps(checks, indent=1))

# 2. Search recipes and materials, then confirm the fastest on 4000 parts each
grid = pd.DataFrame(ncf.search()); conf = pd.DataFrame(ncf.confirm(grid.to_dict("records")))
grid.round(4).to_csv(OUT / "phase2_grid.csv", index=False); conf.round(4).to_csv(OUT / "phase2_confirmed.csv", index=False)
print(f"{len(grid)} combinations, {(grid.min_cpk >= 1.33).sum()} passed on Cpk, {conf['pass'].sum()} of {len(conf)} retested on 4000 parts passed")
fooled = conf[~conf["pass"] & (conf.min_cpk >= 1.33)].sort_values("yield").iloc[0]
print(f"Worst case Cpk would have approved: Cpk {fooled.min_cpk:.2f} but {100*(1-fooled['yield']):.1f}% of parts fail")

# Finer search around the survivors, at the force limit and at a higher one
fine = {}
for force in (300, 400):
    g = ncf.search((22, 23, 24, 25, 26), (force,), (285, 300), np.round(np.arange(0.3, 1.55, 0.1), 2), (3,), ("medium", "slow"), n=300)
    c = pd.DataFrame(ncf.confirm(g, top=400)); fine[force] = c[c["pass"]].sort_values(["uph", "min_cpk"], ascending=False).iloc[0]
    f = fine[force]; print(f"{force} N: {f.uph:.0f} bonds/h, {f.cure} cure, {f.film} um film, {f.peak} C, {f.hold} s hold, worst Cpk {f.min_cpk:.2f}, yield {100*f['yield']:.2f}%")
best = fine[400]
rec = ncf.Recipe(best.peak, best.hold, 0.25, best.force, best.film, int(best.flow), best.cure)
same = {c: ncf.capability(ncf.Recipe(best.peak, best.hold, 0.25, best.force, best.film, int(best.flow), c), 4000, 99) for c in ncf.CURE_E2}
print("Same recipe, other cure speeds:", {c: (round(v["min_cpk"], 2), round(v["yield"], 3)) for c, v in same.items()})

# 3. 12- and 16-high stacks
stack = {n: {**ncf.stack_requirements(n), "cure_by_layer": ncf.stack_cure(rec, n).round(3).tolist(),
             "stacks_per_hour_per_head": float(best.uph / n)} for n in (8, 12, 16)}
for n, s in stack.items():
    c = s["cure_by_layer"]; print(f"{n}-high: bond yield needed {100*s['yield_needed_per_bond']:.2f}%, cure bottom {c[0]:.2f} lowest {min(c):.2f} top {c[-1]:.2f}, "
                                  f"height error {s['height_bias']:.1f} bias + {s['height_random_3sd']:.1f} random um, {s['stacks_per_hour_per_head']:.0f} stacks/h")
json.dump({"paper_checks": checks, "grid": len(grid), "screened_pass": int((grid.min_cpk >= 1.33).sum()), "retested": len(conf),
           "retest_pass": int(conf["pass"].sum()), "cpk_misled": fooled.to_dict(), "best_by_force": {k: v.to_dict() for k, v in fine.items()}, "same_recipe_other_cure": same, "stack": stack},
          open(OUT / "phase2_summary.json", "w"), indent=1, default=float)

# 4. Figures
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for c, col in zip(ncf.CURE_E2, ("tab:red", "tab:green", "tab:blue")):
    r = ncf.Recipe(best.peak, best.hold, 0.25, best.force, best.film, int(best.flow), c); _, L = ncf.bond(r, trace=True)
    ax[0].plot(L[:, 0], L[:, 2], color=col, label=f"{c} cure"); ax[1].plot(L[:, 0], L[:, 3], color=col, label=f"{c} cure")
ax[0].axhline(18, ls=":", color="k"); ax[0].text(0.02, 18.05, "bumps touch"); ax[0].set(xlabel="Time (s)", ylabel="Gap (um)", title="Fast cure freezes the gap before contact"); ax[0].legend()
ax[1].axhline(ncf.MIN_CURE, ls=":", color="k"); b = ax[1].twinx(); b.plot(L[:, 0], L[:, 1], color="gray", lw=1); b.set_ylabel("Die temperature (C), gray")
ax[1].set(xlabel="Time (s)", ylabel="Degree of cure", title="Cure during the bond")
g = grid[grid.min_cpk > -5]; sc = ax[2].scatter(g.uph, g.min_cpk, c=g.peak, s=9, cmap="plasma"); fig.colorbar(sc, ax=ax[2], label="Peak temperature (C)")
ax[2].axhline(1.33, color="k", ls="--"); ax[2].axvline(1000, color="k", ls=":"); [ax[2].plot(v.uph, v.min_cpk, m, ms=12, label=f"confirmed, {k} N") for (k, v), m in zip(fine.items(), ("k^", "k*"))]; ax[2].legend(loc="lower left")
ax[2].set(xlabel="Bonds per hour per head", ylabel="Worst Cpk", title="Throughput against capability", ylim=(-3, 4))
fig.tight_layout(); fig.savefig(OUT / "phase2.png", dpi=140)
