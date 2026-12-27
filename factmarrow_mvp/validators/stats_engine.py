"""Pure-stdlib statistical distribution functions.

statcheck needs to recompute p-values from reported test statistics (t, F,
chi-square, r, z) and their degrees of freedom. Rather than depend on scipy at
runtime, we implement the regularized incomplete beta and incomplete gamma
functions (standard Numerical-Recipes algorithms) using only ``math``. This keeps
the MVP installable and runnable anywhere with zero third-party packages, and —
more importantly — it means we OWN and can PROVE the math: the test suite checks
every function against textbook critical values AND against scipy as an
independent oracle when scipy is present.

All p-values are two-sided for symmetric statistics (t, z, r) and upper-tail for
chi-square and F, matching statcheck's conventions.
"""
from __future__ import annotations

import math

# --------------------------------------------------------------------------
# Regularized incomplete beta  I_x(a, b)   (Numerical Recipes, betacf/betai)
# --------------------------------------------------------------------------
_EPS = 3.0e-12
_FPMIN = 1.0e-300


def _betacf(a: float, b: float, x: float) -> float:
    maxit = 300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < _EPS:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


# --------------------------------------------------------------------------
# Regularized incomplete gamma  P(a, x) / Q(a, x)
# --------------------------------------------------------------------------
def _gser(a: float, x: float) -> float:
    itmax = 500
    gln = math.lgamma(a)
    if x <= 0.0:
        return 0.0
    ap = a
    summ = 1.0 / a
    dele = summ
    for _ in range(itmax):
        ap += 1.0
        dele *= x / ap
        summ += dele
        if abs(dele) < abs(summ) * _EPS:
            break
    return summ * math.exp(-x + a * math.log(x) - gln)


def _gcf(a: float, x: float) -> float:
    itmax = 500
    gln = math.lgamma(a)
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, itmax + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        dele = d * c
        h *= dele
        if abs(dele - 1.0) < _EPS:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def gammp(a: float, x: float) -> float:
    """Lower regularized incomplete gamma P(a, x)."""
    if x < 0.0 or a <= 0.0:
        raise ValueError("gammp domain error")
    if x < a + 1.0:
        return _gser(a, x)
    return 1.0 - _gcf(a, x)


def gammq(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) = 1 - P(a, x)."""
    return 1.0 - gammp(a, x)


# --------------------------------------------------------------------------
# Survival / p-value functions
# --------------------------------------------------------------------------
def normal_sf(z: float) -> float:
    """Upper-tail P(Z > z) for standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def p_from_z(z: float) -> float:
    """Two-sided p for a z statistic."""
    return 2.0 * normal_sf(abs(z))


def p_from_t(t: float, df: float) -> float:
    """Two-sided p for a t statistic with df degrees of freedom."""
    df = float(df)
    if df <= 0:
        raise ValueError("t df must be > 0")
    x = df / (df + t * t)
    return betai(df / 2.0, 0.5, x)


def p_from_chi2(x: float, df: float) -> float:
    """Upper-tail p for a chi-square statistic."""
    df = float(df)
    if df <= 0:
        raise ValueError("chi2 df must be > 0")
    if x <= 0:
        return 1.0
    return gammq(df / 2.0, x / 2.0)


def p_from_f(f: float, df1: float, df2: float) -> float:
    """Upper-tail p for an F statistic with (df1, df2) degrees of freedom."""
    df1 = float(df1)
    df2 = float(df2)
    if df1 <= 0 or df2 <= 0:
        raise ValueError("F df must be > 0")
    if f <= 0:
        return 1.0
    x = df2 / (df2 + df1 * f)
    return betai(df2 / 2.0, df1 / 2.0, x)


def p_from_r(r: float, df: float) -> float:
    """Two-sided p for a Pearson correlation r reported as r(df), df = n - 2."""
    df = float(df)
    if df <= 0:
        raise ValueError("r df must be > 0")
    if abs(r) >= 1.0:
        return 0.0
    t = r * math.sqrt(df / (1.0 - r * r))
    return p_from_t(t, df)
