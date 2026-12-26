"""Physics-based model of thermocompression die attach with an adhesive film.

Recipe knobs : bond temperature (C), bond force (N), bond time (s), film thickness (um)
Outputs      : bond-line thickness (um), void area (%), package warpage (um), degree of cure

Parameters are physically motivated but NOT calibrated to any real tool or material.
"""
from dataclasses import dataclass
import numpy as np

R_GAS = 8.314
P_ATM = 0.101  # MPa


@dataclass(frozen=True)
class Params:
    # geometry
    die_mm: float = 10.0
    die_um: float = 100.0
    sub_um: float = 200.0
    # elastic properties
    e_die: float = 169e9
    e_sub: float = 25e9
    cte_die: float = 2.6e-6
    cte_sub: float = 14e-6
    g_adh: float = 0.4e9
    # adhesive viscosity: eta0 * exp(E/RT) * (a_gel/(a_gel-a))^c
    eta_ref: float = 220.0      # Pa.s at 180 C, uncured
    e_eta: float = 45e3
    a_gel: float = 0.55
    c_gel: float = 1.6
    # cure kinetics: da/dt = k (a + a_seed)^m (1-a)^n
    k_ref: float = 0.55         # 1/s at 180 C
    e_cure: float = 70e3
    m: float = 0.5
    n: float = 1.5
    a_seed: float = 0.02
    h_filler: float = 10.0      # um, filler particles stop the squeeze-out
    # voids
    v_trap: float = 9.0         # % trapped at placement
    k_flow: float = 3.0         # how strongly squeeze flow sweeps voids out
    k_moist: float = 14.0       # % void per MPa of vapour over-pressure
    rh: float = 0.40            # moisture activity in the film


T_REF = 453.15


def p_sat_water(t_c):
    """Saturated steam pressure in MPa (Antoine, valid about 100-370 C)."""
    return 10 ** (8.14019 - 1810.94 / (244.485 + np.asarray(t_c, float))) * 1.33322e-4


def warpage_um(t_free_c, blt_um, p=Params()):
    """Timoshenko two-layer bow, reduced by shear lag in the soft bond line."""
    h1, h2 = p.die_um * 1e-6, p.sub_um * 1e-6
    m, n = h1 / h2, p.e_die / p.e_sub
    strain = (p.cte_sub - p.cte_die) * (np.asarray(t_free_c, float) - 25.0)
    kappa = 6 * strain * (1 + m) ** 2 / (
        (h1 + h2) * (3 * (1 + m) ** 2 + (1 + m * n) * (m ** 2 + 1 / (m * n))))
    length = p.die_mm * 1e-3
    beta = np.sqrt(p.g_adh / (np.asarray(blt_um, float) * 1e-6)
                   * (1 / (p.e_die * h1) + 1 / (p.e_sub * h2)))
    x = beta * length / 2
    return kappa * length ** 2 / 8 * (1 - np.tanh(x) / x) * 1e6


def bond(temp_c, force_n, time_s, film_um, p=Params(), cure_mult=1.0, rh=None, steps=400):
    """Run the bond step. Inputs may be scalars or equal-length arrays."""
    temp_c, force_n, time_s, h0, cure_mult = np.broadcast_arrays(
        *[np.asarray(v, float) for v in (temp_c, force_n, time_s, film_um, cure_mult)])
    rh = p.rh if rh is None else rh
    tk = temp_c + 273.15
    arr = 1 / tk - 1 / T_REF
    k = p.k_ref * cure_mult * np.exp(-p.e_cure / R_GAS * arr)
    eta_t = p.eta_ref * np.exp(p.e_eta / R_GAS * arr)
    r_eq = p.die_mm * 1e-3 / np.sqrt(np.pi)

    a = np.zeros_like(tk)
    fluidity = np.zeros_like(tk)          # integral of dt / viscosity
    dt = time_s / steps
    for _ in range(steps):
        gel = np.clip((p.a_gel - a) / p.a_gel, 0, None) ** p.c_gel
        fluidity = fluidity + dt * gel / eta_t
        a = np.minimum(a + dt * k * (a + p.a_seed) ** p.m * (1 - a) ** p.n, 1.0)

    # Stefan squeeze flow: 1/h^2 - 1/h0^2 = 4 F int(dt/eta) / (3 pi R^4)
    inv = 1 / (h0 * 1e-6) ** 2 + 4 * force_n * fluidity / (3 * np.pi * r_eq ** 4)
    h = np.maximum(1e6 / np.sqrt(inv), p.h_filler)

    p_bond = force_n / (p.die_mm ** 2)     # N/mm^2 = MPa
    squeeze = 1 - h / h0
    trapped = p.v_trap * P_ATM / (P_ATM + p_bond) * tk / 298.15 * np.exp(-p.k_flow * squeeze)
    over = rh * p_sat_water(temp_c) - (p_bond + P_ATM)
    moisture = p.k_moist * 0.05 * np.logaddexp(0, over / 0.05)
    return {"blt": h, "void": trapped + moisture,
            "warp": warpage_um(temp_c, h, p), "cure": a}
