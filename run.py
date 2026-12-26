"""Run the full study: python3 run.py"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bondwindow import doe, capability as cap
from bondwindow.physics import bond

OUT = Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)

# 1. Designed experiment
coded = doe.ccd(); runs = doe.run_design(coded)
runs.sort_values("run_order").round(4).to_csv(OUT / "doe_runs_for_jmp.csv", index=False)
models = doe.fit_all(coded, runs)
for r, m in models.items():
    m.anova.round(5).to_csv(OUT / f"anova_{r}.csv", index=False)

# 2. Optimum from the response surfaces, then confirmation runs
x, d = doe.optimise(models); recipe = doe.to_real(x)
rng = np.random.default_rng(21); truth = bond(*recipe); inside = 0; conf = {}
for r in doe.RESPONSES:
    fit, lo, hi = (float(v[0]) for v in models[r].predict(x))
    obs = truth[r] + rng.normal(0, doe.NOISE[r], 5)
    n_in = int(((obs >= lo) & (obs <= hi)).sum()); inside += n_in
    conf[r] = {"predicted": fit, "pi_low": lo, "pi_high": hi, "observed_mean": float(obs.mean()), "inside": n_in}

# 3. Capability: starting recipe vs mean optimum vs robust recipe
center = doe.to_real(np.zeros(4))
robust = cap.robust_recipe(recipe, list(doe.FACTORS.values()))
tight = {**cap.TOL, "temp": 1.0}
cases = {"starting recipe": (center, cap.TOL), "mean optimum": (recipe, cap.TOL),
         "robust recipe": (robust, cap.TOL), "robust, temp sigma 1 C": (robust, tight)}
study = {}
for name, (rec, tol) in cases.items():
    s = cap.summary(cap.produce(rec, tol=tol))
    study[name] = {"recipe": dict(zip(doe.NAMES, np.round(rec, 2).tolist())), **s,
                   "min_cpk": min(s[r]["cpk"] for r in doe.RESPONSES)}
drivers = {r: cap.variance_drivers(robust, r) for r in doe.RESPONSES}
json.dump({"model_fit": {r: {"R2": m.r2, "R2_pred": m.r2_pred, "lack_of_fit_p": m.lof_p} for r, m in models.items()},
           "desirability": d, "confirmation": conf, "confirmation_inside_PI": f"{inside}/20",
           "capability": study, "variance_drivers": drivers},
          open(OUT / "summary.json", "w"), indent=1, default=float)

# 4. Figures
g = 120; T, F = np.meshgrid(np.linspace(150, 210, g), np.linspace(30, 110, g))
o = bond(T.ravel(), F.ravel(), robust[2], robust[3])
fig, ax = plt.subplots(figsize=(7, 5)); ok = np.ones(g * g, bool)
for r, col in zip(doe.RESPONSES, ("tab:blue", "tab:green", "tab:red", "tab:purple")):
    for lim, below in zip(doe.SPECS[r], (False, True)):
        if lim is None: continue
        ok &= (o[r] <= lim) if below else (o[r] >= lim)
        if o[r].min() < lim < o[r].max():
            ax.clabel(ax.contour(T, F, o[r].reshape(g, g), [lim], colors=col), fmt=f"{r} {lim:g}", fontsize=8)
ax.contourf(T, F, ok.reshape(g, g).astype(float), [0.5, 1.5], colors=["#bfe3c0"])
ax.plot(*center[:2], "kx", label="starting recipe"); ax.plot(*recipe[:2], "k^", label="mean optimum")
ax.plot(*robust[:2], "k*", ms=13, label="robust recipe")
ax.set(xlabel="Bond temperature (C)", ylabel="Bond force (N)",
       title=f"Simulated process window at {robust[2]:.1f} s, {robust[3]:.1f} um film"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "process_window.png", dpi=150)

fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
units = {"blt": "Bond line (um)", "void": "Void area (%)", "warp": "Warpage (um)", "cure": "Degree of cure"}
data = {n: cap.produce(r, tol=t) for n, (r, t) in cases.items()}
for a, r in zip(axs, doe.RESPONSES):
    for n in list(cases)[:3]:
        a.hist(data[n][r], 60, density=True, alpha=.55, label=f"{n}")
    for lim in doe.SPECS[r]:
        if lim is not None: a.axvline(lim, color="k", ls="--")
    a.set_xlabel(units[r]); a.set_yticks([])
axs[0].legend(fontsize=7); fig.suptitle("Monte Carlo production, dashed lines are spec limits")
fig.tight_layout(); fig.savefig(OUT / "capability.png", dpi=150)

print("Confirmation runs inside 95% prediction interval:", f"{inside}/20")
for n, s in study.items():
    print(f"{n:24s} {s['recipe']}  min Cpk {s['min_cpk']:.2f}  in spec {s['in_spec_pct']:.2f}%  " +
          " ".join(f"{r}:{s[r]['cpk']:.2f}" for r in doe.RESPONSES))
