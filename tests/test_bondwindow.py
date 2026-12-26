import numpy as np
from bondwindow import doe, capability as cap
from bondwindow.physics import bond, warpage_um, p_sat_water, Params


def test_steam_pressure_known_points():
    assert abs(p_sat_water(150) - 0.476) < 0.01     # steam tables: 0.476 MPa
    assert abs(p_sat_water(180) - 1.003) < 0.02     # steam tables: 1.003 MPa


def test_more_force_gives_thinner_bond_and_fewer_voids():
    o = bond(180, np.array([30., 70., 110.]), 3, 32)
    assert np.all(np.diff(o["blt"]) < 0) and np.all(np.diff(o["void"]) < 0)


def test_cure_and_warpage_rise_with_temperature():
    o = bond(np.array([150., 180., 210.]), 70, 3, 32)
    assert np.all(np.diff(o["cure"]) > 0) and np.all(np.diff(o["warp"]) > 0)


def test_no_cte_mismatch_no_warpage():
    assert warpage_um(180, 25, Params(cte_sub=2.6e-6)) == 0


def test_time_step_converged():
    a, b = bond(170, 90, 4, 30, steps=200), bond(170, 90, 4, 30, steps=4000)
    assert abs(a["blt"] - b["blt"]) < 0.05 and abs(a["cure"] - b["cure"]) < 0.005


def test_ccd_shape_and_known_quadratic_recovered():
    c = doe.ccd(); assert c.shape == (30, 4)
    X, _ = doe.terms(c); beta = np.arange(1, 16) / 10
    m = doe.Surface(c, X @ beta + np.random.default_rng(0).normal(0, 1e-6, 30))
    assert np.allclose(m.b, beta, atol=1e-5)


def test_cpk_formula():
    x = np.random.default_rng(0).normal(10, 1, 200000)
    assert abs(cap.cpk(x, 7, 13) - 1.0) < 0.02 and abs(cap.cpk(x, None, 14) - 4 / 3) < 0.02
