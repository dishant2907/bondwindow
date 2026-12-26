"""Face-centred central composite design, response surfaces, ANOVA and desirability."""
from itertools import combinations, product
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from .physics import bond

FACTORS = {"temp": (150.0, 210.0), "force": (30.0, 110.0),
           "time": (1.0, 5.0), "film": (24.0, 40.0)}
NAMES = list(FACTORS)
RESPONSES = ["blt", "void", "warp", "cure"]
# simulated measurement noise (1 sigma)
NOISE = {"blt": 0.30, "void": 0.10, "warp": 0.8, "cure": 0.005}
# illustrative specification limits, chosen after a scoping run (not from any real product)
SPECS = {"blt": (20.0, 30.0), "void": (None, 1.5), "warp": (None, 95.0), "cure": (0.30, None)}
# transforms keep predictions physical: void > 0, thickness > 0, 0 < cure < 1
LINKS = {"blt": "log", "void": "log", "warp": "identity", "cure": "logit"}
_FWD = {"identity": lambda y: y, "log": np.log, "logit": lambda y: np.log(y / (1 - y))}
_INV = {"identity": lambda z: z, "log": np.exp, "logit": lambda z: 1 / (1 + np.exp(-z))}


def to_real(coded):
    lo = np.array([FACTORS[f][0] for f in NAMES]); hi = np.array([FACTORS[f][1] for f in NAMES])
    return (lo + hi) / 2 + np.asarray(coded, float) * (hi - lo) / 2


def ccd(n_center=6):
    k = len(NAMES)
    axial = np.vstack([s * np.eye(k)[i] for i in range(k) for s in (-1, 1)])
    return np.vstack([np.array(list(product((-1, 1), repeat=k)), float), axial,
                      np.zeros((n_center, k))])


def run_design(coded, seed=7):
    rng = np.random.default_rng(seed)
    real = to_real(coded)
    out = bond(*real.T)
    df = pd.DataFrame(real, columns=NAMES)
    df.insert(0, "run_order", rng.permutation(len(df)) + 1)
    for r in RESPONSES:
        df[r] = out[r] + rng.normal(0, NOISE[r], len(df))
    df["void"] = df["void"].clip(lower=0.02)
    df["cure"] = df["cure"].clip(0.005, 0.995)
    return df


def terms(coded):
    x = np.atleast_2d(coded)
    k = x.shape[1]
    cols, names = [np.ones(len(x))], ["1"]
    for i in range(k):
        cols.append(x[:, i]); names.append(NAMES[i])
    for i, j in combinations(range(k), 2):
        cols.append(x[:, i] * x[:, j]); names.append(f"{NAMES[i]}*{NAMES[j]}")
    for i in range(k):
        cols.append(x[:, i] ** 2); names.append(f"{NAMES[i]}^2")
    return np.column_stack(cols), names


class Surface:
    """Full quadratic model by least squares, on a transformed scale where useful."""

    def __init__(self, coded, y, link="identity"):
        self.link = link
        z = _FWD[link](np.asarray(y, float))
        X, self.names = terms(coded)
        self.xtx_inv = np.linalg.inv(X.T @ X)
        self.b = self.xtx_inv @ X.T @ z
        res = z - X @ self.b
        self.df = len(z) - X.shape[1]
        self.s2 = res @ res / self.df
        sst = ((z - z.mean()) ** 2).sum()
        lev = np.einsum("ij,jk,ik->i", X, self.xtx_inv, X)
        self.r2 = 1 - res @ res / sst
        self.r2_pred = 1 - ((res / (1 - lev)) ** 2).sum() / sst
        t = self.b / np.sqrt(self.s2 * np.diag(self.xtx_inv))
        self.anova = pd.DataFrame({"term": self.names, "coef": self.b, "F": t ** 2,
                                   "p": 2 * stats.t.sf(abs(t), self.df)}).iloc[1:]
        # lack of fit against replicated centre points
        c = np.all(coded == 0, axis=1)
        ss_pe = ((z[c] - z[c].mean()) ** 2).sum(); df_pe = c.sum() - 1
        df_lof = self.df - df_pe
        self.lof_p = stats.f.sf(((res @ res - ss_pe) / df_lof) / (ss_pe / df_pe), df_lof, df_pe)

    def predict(self, coded, alpha=0.05):
        X, _ = terms(coded)
        m = X @ self.b
        half = stats.t.ppf(1 - alpha / 2, self.df) * np.sqrt(
            self.s2 * (1 + np.einsum("ij,jk,ik->i", X, self.xtx_inv, X)))
        f = _INV[self.link]
        return f(m), f(m - half), f(m + half)


def fit_all(coded, df):
    return {r: Surface(coded, df[r].to_numpy(), LINKS[r]) for r in RESPONSES}


def desirability(coded, models):
    y = {r: models[r].predict(coded)[0] for r in RESPONSES}
    d_blt = np.clip(1 - abs(y["blt"] - 25.0) / 5.0, 0, 1)
    d_void = np.clip((1.5 - y["void"]) / 1.0, 0, 1)
    d_warp = np.clip((95.0 - y["warp"]) / 10.0, 0, 1)
    d_cure = np.clip((y["cure"] - 0.30) / 0.10, 0, 1)
    return (d_blt * d_void * d_warp * d_cure) ** 0.25


def optimise(models, seed=1):
    rng = np.random.default_rng(seed)
    cand = rng.uniform(-1, 1, (20000, len(NAMES)))
    best = cand[np.argsort(-desirability(cand, models))[:8]]
    sols = [minimize(lambda c: -desirability(c, models)[0], b, method="Nelder-Mead",
                     bounds=[(-1, 1)] * len(NAMES)) for b in best]
    s = min(sols, key=lambda r: r.fun)
    return s.x, -s.fun
