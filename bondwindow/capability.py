"""Monte Carlo production run and process capability."""
import numpy as np
from .physics import bond
from .doe import SPECS, RESPONSES

# 1-sigma production variation assumed for each input
TOL = {"temp": 2.0, "force": 2.0, "time": 0.05, "film": 0.8, "cure_mult": 0.05, "rh": 0.03}


def produce(recipe, n=20000, seed=11, tol=TOL):
    rng = np.random.default_rng(seed)
    t, f, s, h = [rng.normal(v, tol[k], n) for v, k in zip(recipe, ("temp", "force", "time", "film"))]
    return bond(t, f, s, h, cure_mult=rng.normal(1, tol["cure_mult"], n),
                rh=np.clip(rng.normal(0.40, tol["rh"], n), 0, 1), steps=200)


def cpk(x, lo, hi):
    m, s = np.mean(x), np.std(x, ddof=1)
    return min((hi - m) / (3 * s) if hi is not None else np.inf,
               (m - lo) / (3 * s) if lo is not None else np.inf)


def summary(out):
    ok = np.ones(len(out["blt"]), bool); res = {}
    for r in RESPONSES:
        lo, hi = SPECS[r]
        res[r] = {"mean": float(np.mean(out[r])), "sd": float(np.std(out[r], ddof=1)),
                  "cpk": float(cpk(out[r], lo, hi))}
        if lo is not None: ok &= out[r] >= lo
        if hi is not None: ok &= out[r] <= hi
    res["in_spec_pct"] = float(100 * ok.mean())
    return res


def variance_drivers(recipe, response, n=20000):
    """Share of variation removed when each input is held perfectly still."""
    full = np.var(produce(recipe, n)[response])
    return {k: float(1 - np.var(produce(recipe, n, tol={**TOL, k: 0.0})[response]) / full) for k in TOL}


def min_cpk(recipe, n=1500, tol=TOL):
    s = summary(produce(recipe, n, seed=5, tol=tol))
    return min(s[r]["cpk"] for r in RESPONSES)


def robust_recipe(start, bounds, tol=TOL):
    """Move from the response-surface optimum to the recipe with the best worst-case Cpk."""
    from scipy.optimize import minimize
    b = np.array(bounds, float); span = b[:, 1] - b[:, 0]
    unit = lambda r: (np.asarray(r) - b[:, 0]) / span
    f = lambda u: -min_cpk(b[:, 0] + np.clip(u, 0, 1) * span, tol=tol)
    u0 = np.clip(unit(start), 0.02, 0.98)
    best = min((minimize(f, np.clip(u0 + d, 0, 1), method="Nelder-Mead", bounds=[(0, 1)] * 4,
                         options={"maxiter": 160, "xatol": 1e-3, "fatol": 1e-3})
                for d in (0.0, np.array([0.1, -0.05, 0, 0]))), key=lambda r: r.fun)
    return b[:, 0] + np.clip(best.x, 0, 1) * span
