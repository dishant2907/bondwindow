import numpy as np
from bondwindow import ncf


def test_published_room_temperature_viscosity():
    for k in ncf.FLOW:                                   # paper: 1e6 Pa.s at 20 C for all three
        assert 0.8e6 < ncf.viscosity(0.0, 293.15, k) < 1.25e6


def test_published_cure_ranking():
    c = [ncf.bond(ncf.Recipe(cure=k))["cure"][0] for k in ("fast", "medium", "slow")]
    assert c[0] > 0.95 and c[0] > c[1] > c[2]            # paper: fastest is nearly fully cured


def test_profile_ramps_and_throughput():
    r = ncf.Recipe(peak_c=250, hold_s=1.0, press_s=0.25)
    assert abs(r.bond_s - (0.25 + 0.5 + 1.0 + 1.0)) < 1e-9
    assert ncf.die_temp(0.1, 250, 1, .25) == 150 and ncf.die_temp(1.0, 250, 1, .25) == 250


def test_gap_never_below_bump_and_force_helps():
    g = [ncf.bond(ncf.Recipe(force_n=f))["gap_um"][0] for f in (50, 150, 300)]
    assert g[0] > g[1] > g[2] >= 18.0


def test_no_joint_if_solder_never_melts():
    assert ncf.bond(ncf.Recipe(peak_c=215, film_um=20))["joint_s"][0] == 0


def test_time_step_converged():
    r = ncf.Recipe(300, 0.2, 0.25, 300, 22, 3, "medium")
    a, b = ncf.bond(r, dt=0.01), ncf.bond(r, dt=0.001)
    assert abs(a["cure"][0] - b["cure"][0]) < 0.02 and abs(a["joint_s"][0] - b["joint_s"][0]) < 0.03


def test_stack_yield_compounds():
    assert abs(ncf.stack_requirements(16)["yield_needed_per_bond"] ** 16 - 0.90) < 1e-9
