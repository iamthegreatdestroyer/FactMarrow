"""The statistical engine is the arithmetic foundation of statcheck, so it is tested
against textbook critical values AND, when scipy is installed, against scipy as an
independent oracle (replication on a grid — one implementation is never enough)."""
import math

import pytest

from factmarrow_mvp.validators import stats_engine as se

TOL = 1e-4


def test_z_critical():
    assert se.p_from_z(1.959964) == pytest.approx(0.05, abs=TOL)
    assert se.p_from_z(2.575829) == pytest.approx(0.01, abs=TOL)
    assert se.p_from_z(0.0) == pytest.approx(1.0, abs=TOL)


def test_t_critical():
    # two-sided t critical values
    assert se.p_from_t(2.228139, 10) == pytest.approx(0.05, abs=TOL)
    assert se.p_from_t(2.085963, 20) == pytest.approx(0.05, abs=TOL)
    assert se.p_from_t(1.959964, 1_000_000) == pytest.approx(0.05, abs=1e-3)


def test_chi2_critical():
    assert se.p_from_chi2(3.841459, 1) == pytest.approx(0.05, abs=TOL)
    assert se.p_from_chi2(5.991465, 2) == pytest.approx(0.05, abs=TOL)
    assert se.p_from_chi2(11.070498, 5) == pytest.approx(0.05, abs=TOL)


def test_f_critical():
    assert se.p_from_f(4.964603, 1, 10) == pytest.approx(0.05, abs=TOL)
    assert se.p_from_f(3.098391, 3, 20) == pytest.approx(0.05, abs=TOL)


def test_f1_equals_t_squared():
    # F(1, df) is distributed as t(df)^2, so their tail probabilities must match.
    for t, df in [(2.2, 15), (1.3, 30), (3.0, 8)]:
        assert se.p_from_f(t * t, 1, df) == pytest.approx(se.p_from_t(t, df), abs=1e-9)


def test_r_matches_t():
    # r(df) reported; equivalent t = r*sqrt(df/(1-r^2))
    for r, df in [(0.3, 28), (0.5, 18), (0.1, 48)]:
        t = r * math.sqrt(df / (1 - r * r))
        assert se.p_from_r(r, df) == pytest.approx(se.p_from_t(t, df), abs=1e-9)


def test_scipy_cross_check():
    scipy_stats = pytest.importorskip("scipy.stats")
    import numpy as np  # noqa

    for t in [0.5, 1.0, 2.2, 3.5, 5.0]:
        for df in [5, 12, 28, 60]:
            mine = se.p_from_t(t, df)
            ref = float(scipy_stats.t.sf(t, df) * 2)
            assert mine == pytest.approx(ref, abs=1e-8), f"t={t} df={df}"
    for x in [0.5, 2.0, 3.84, 10.0]:
        for df in [1, 2, 5, 10]:
            mine = se.p_from_chi2(x, df)
            ref = float(scipy_stats.chi2.sf(x, df))
            assert mine == pytest.approx(ref, abs=1e-8), f"chi2 x={x} df={df}"
    for f in [0.5, 2.0, 5.0, 12.0]:
        for df1, df2 in [(1, 10), (2, 20), (3, 30), (5, 50)]:
            mine = se.p_from_f(f, df1, df2)
            ref = float(scipy_stats.f.sf(f, df1, df2))
            assert mine == pytest.approx(ref, abs=1e-8), f"F f={f} df=({df1},{df2})"
    for z in [0.5, 1.0, 1.96, 3.0]:
        assert se.p_from_z(z) == pytest.approx(float(scipy_stats.norm.sf(z) * 2), abs=1e-10)
