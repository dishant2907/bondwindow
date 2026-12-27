"""Phase 2: thermocompression bonding with non-conductive film (TC-NCF).

Material equations, constants, geometry and heating rates come from a published model:
  M. Oliver and N. Elabbasi (Veryst Engineering), "Multiphysics Modeling of Underfill Flow
  and Cure during Thermocompression Bonding", IMAPS 2015.
    cure       da/dt = (A1 exp(-E1/RT) + A2 exp(-E2/RT) a^m) (1-a)^n
    viscosity  eta = A_eta exp(E_eta/RT) (1/(1-a))^B
Their model was two-dimensional CFD with a prescribed die position. This one is a fast
force-controlled squeeze-flow model, so thousands of virtual parts can be bonded.

Not from the paper (this project's assumptions): bump height, force range, part-to-part
variation, spec limits, and the use of the paper's 1000 parts/hour goal to set handling time.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np

R = 8.314
A1 = A2 = 4e9                    # 1/s
E1 = 100e3                       # J/mol
M, N, B = 1.0, 2.0, 5.0
FLOW = {1: (3.8e-2, 42e3), 2: (1.3e-3, 50e3), 3: (4.2e-5, 58e3)}   # A_eta (Pa.s), E_eta
CURE_E2 = {"fast": 83e3, "medium": 91e3, "slow": 100e3}
T_START, RAMP_UP, RAMP_DOWN = 150.0, 200.0, 100.0                  # C, C/s
SOLDER_MELT = 221.0              # C, tin-silver eutectic
HANDLING_S = 0.6                 # 1000 parts/hour = 3.6 s, of which 3.0 s is the bond profile
K_NCF, K_SUB = 0.5, 0.5          # W/mK
SUB_UM, LAYER_R = 200.0, 2 * 10e-6 / 5.0   # substrate; two 10 um passivation layers at 5 W/mK


def cure_rate(a, tk, e2, mult=1.0):
    return mult * (A1 * np.exp(-E1 / (R * tk)) + A2 * np.exp(-e2 / (R * tk)) * a ** M) * (1 - a) ** N


def viscosity(a, tk, flow, mult=1.0):
    a_eta, e = FLOW[flow]
    return mult * a_eta * np.exp(e / (R * tk)) * (1 / np.clip(1 - a, 1e-3, None)) ** B


@dataclass(frozen=True)
class Recipe:
    peak_c: float = 270.0        # die temperature at the hold
    hold_s: float = 1.0
    press_s: float = 0.25        # time at 150 C under load before heating
    force_n: float = 200.0
    film_um: float = 40.0
    flow: int = 3
    cure: str = "fast"

    @property
    def bond_s(self):
        return self.press_s + (self.peak_c - T_START) * (1 / RAMP_UP + 1 / RAMP_DOWN) + self.hold_s

    @property
    def uph(self):
        return 3600.0 / (self.bond_s + HANDLING_S)


def die_temp(t, peak, hold, press):
    up = press + (peak - T_START) / RAMP_UP
    return np.where(t < press, T_START, np.where(t < up, T_START + RAMP_UP * (t - press),
                    np.where(t < up + hold, peak, np.maximum(peak - RAMP_DOWN * (t - up - hold), T_START))))


def bond(r: Recipe, n=1, rng=None, sd=None, bump_um=18.0, die_mm=10.0, dt=0.004, trace=False):
    """Bond n parts. Returns end gap, joint time, and cure for each."""
    sd = sd or {}
    draw = lambda k, m: np.full(n, m) if rng is None else rng.normal(m, sd.get(k, 0.0), n)
    peak, force, film = draw("peak", r.peak_c), draw("force", r.force_n), draw("film", r.film_um)
    vis, kin = draw("viscosity", 1.0), draw("cure", 1.0)
    e2, radius = CURE_E2[r.cure], die_mm * 1e-3 / np.sqrt(np.pi)
    h, a, joint = film * 1e-6, np.zeros(n), np.zeros(n); stop = bump_um * 1e-6; log = []
    for t in np.arange(0, r.bond_s, dt):
        td = die_temp(t, peak, r.hold_s, r.press_s)
        # Quasi-steady heat flow: die -> film -> substrate held at 150 C
        r_film, r_rest = h / K_NCF, SUB_UM * 1e-6 / K_SUB + LAYER_R
        share = (r_film / 2 + r_rest) / (r_film + r_rest); joint_share = r_rest / (r_film + r_rest)
        tk = T_START + (td - T_START) * share + 273.15
        eta = viscosity(a, tk, r.flow, vis)
        h = np.maximum(h - dt * 2 * force * h ** 3 / (3 * np.pi * eta * radius ** 4), stop)
        a = np.minimum(a + dt * cure_rate(a, tk, e2, kin), 0.999)
        t_joint = T_START + (td - T_START) * joint_share
        joint += dt * ((h <= stop * 1.02) & (t_joint > SOLDER_MELT))   # bump touching pad while solder is liquid
        if trace:
            log.append((t, float(td[0]), float(h[0] * 1e6), float(a[0]), float(eta[0])))
    out = {"gap_um": h * 1e6, "joint_s": joint, "cure": a, "fill": film / bump_um}
    return (out, np.array(log)) if trace else out


# --- capability and throughput -----------------------------------------------------
SD = {"peak": 3.0, "force": 6.0, "film": 0.8, "viscosity": 0.10, "cure": 0.10}
MIN_JOINT_S, MIN_CURE, MIN_FILL = 0.30, 0.80, 1.05     # illustrative limits
"""joint: seconds the bump touches the pad while solder is liquid. cure: at the end of the bond.
fill: film volume over gap volume. Below about 1 the film cannot fill the gap and leaves voids."""


def capability(r, n=400, seed=1, sd=SD):
    o = bond(r, n, np.random.default_rng(seed), sd, dt=0.01)
    c = lambda x, lo: float(np.clip((x.mean() - lo) / (3 * max(x.std(ddof=1), 1e-4)), -5, 20))
    ok = (o["joint_s"] >= MIN_JOINT_S) & (o["cure"] >= MIN_CURE) & (o["fill"] >= MIN_FILL)
    cp = {"cpk_joint": c(o["joint_s"], MIN_JOINT_S), "cpk_cure": c(o["cure"], MIN_CURE), "cpk_fill": c(o["fill"], MIN_FILL)}
    return {**cp, "min_cpk": min(cp.values()), "yield": float(ok.mean()), "uph": r.uph, "bond_s": r.bond_s}


def search(films=(22, 24, 27, 30), forces=(100, 200, 300), peaks=(240, 255, 270, 285, 300),
           holds=(0.0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0), flows=(1, 2, 3), cures=("fast", "medium", "slow"), n=120):
    """Full grid of recipes and materials, each with capability and throughput."""
    rows = []
    for fl, cu, film, f, p, hd in product(flows, cures, films, forces, peaks, holds):
        r = Recipe(p, hd, 0.25, f, film, fl, cu)
        rows.append({"flow": fl, "cure": cu, "film": film, "force": f, "peak": p, "hold": hd, **capability(r, n)})
    return rows


def confirm(rows, n=4000, min_cpk=1.33, min_yield=0.999, top=25):
    """Retest the fastest promising recipes on many more parts. Joint time is skewed, so Cpk
    alone can flatter it: the simulated yield must pass as well."""
    good = sorted((r for r in rows if r["min_cpk"] >= min_cpk), key=lambda r: -r["uph"])[:top]
    out = []
    for g in good:
        r = Recipe(g["peak"], g["hold"], 0.25, g["force"], g["film"], g["flow"], g["cure"])
        c = capability(r, n, seed=99)
        out.append({**{k: g[k] for k in ("flow", "cure", "film", "force", "peak", "hold")}, **c,
                    "pass": bool(c["min_cpk"] >= min_cpk and c["yield"] >= min_yield)})
    return out


# --- stacking ------------------------------------------------------------------------
def stack_cure(r: Recipe, layers, dt=0.01):
    """Degree of cure of every film layer after an N-high stack is built one die at a time.

    Buried layers are partly reheated by each later bond. Heat flow is quasi-steady and
    silicon is treated as a perfect conductor, so temperature falls evenly across films."""
    a = np.zeros(layers); t = np.arange(0, r.bond_s, dt)
    td = die_temp(t, r.peak_c, r.hold_s, r.press_s)
    for top in range(1, layers + 1):
        frac = (np.arange(1, top + 1) - 0.5) / top
        for x in td:
            tk = T_START + (x - T_START) * frac + 273.15
            a[:top] = np.minimum(a[:top] + dt * cure_rate(a[:top], tk, CURE_E2[r.cure]), 0.999)
        for _ in range(int(HANDLING_S / dt)):
            a[:top] = np.minimum(a[:top] + dt * cure_rate(a[:top], T_START + 273.15, CURE_E2[r.cure]), 0.999)
    return a


def stack_requirements(layers, stack_yield=0.90, die_sd=0.5, gap_sd=0.5, gap_bias=0.5):
    """What one bond must achieve so the whole stack works, and how height error builds up (um)."""
    return {"layers": layers, "yield_needed_per_bond": stack_yield ** (1 / layers),
            "stack_yield_if_99pct": 0.99 ** layers,
            "height_random_3sd": 3 * np.sqrt(layers * (die_sd ** 2 + gap_sd ** 2)), "height_bias": layers * gap_bias}
