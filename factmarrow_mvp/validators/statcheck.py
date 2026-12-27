"""statcheck — recompute p-values from reported APA-style test statistics and flag
inconsistencies (after Nuijten et al., 2016 / the statcheck R package).

It scans text for null-hypothesis-significance-test (NHST) results in roughly APA
format, e.g. ``t(28) = 2.20, p = .03`` or ``F(1, 38) = 2.06, p < .05``, recomputes
the p-value from the test statistic and degrees of freedom (two-sided for t/r/z,
upper-tail for F/chi-square), and compares it with the reported p.

Two kinds of problem are reported:
  * ``inconsistent``   — the recomputed p disagrees with the reported p (beyond
                         rounding) given the reported comparator.
  * ``decision_error`` — a *gross* inconsistency: the reported and recomputed
                         p-values fall on opposite sides of alpha=0.05, i.e. the
                         significance decision itself flips. These matter most.

Honest limits (same as the original tool, ~60% test-recognition, APA-dependent):
  * assumes two-sided tests; one-sided or corrected p-values will misflag;
  * cannot read statistics embedded in tables/figures or non-APA phrasing;
  * does not prove fraud — it flags arithmetic that does not add up, for a human.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from . import stats_engine as se

ALPHA = 0.05

# A reported p-value, e.g. "p = .034", "p < .05", "p=0.6", "ns"
_P_RE = re.compile(
    r"\bp\s*(?P<op>[<>=]|<=|>=)\s*(?P<val>\d*\.?\d+)",
    re.IGNORECASE,
)

# Test-statistic patterns. Each yields a dict with kind/df/comparator/value and the
# match span so we can find the p-value that follows it.
_STAT_PATTERNS = [
    # t(df) = val
    ("t", re.compile(
        r"\bt\s*\(\s*(?P<df>\d+(?:\.\d+)?)\s*\)\s*(?P<op>[<>=]|<=|>=)\s*(?P<val>-?\d*\.?\d+)",
        re.IGNORECASE)),
    # F(df1, df2) = val
    ("F", re.compile(
        r"\bF\s*\(\s*(?P<df1>\d+(?:\.\d+)?)\s*,\s*(?P<df2>\d+(?:\.\d+)?)\s*\)\s*(?P<op>[<>=]|<=|>=)\s*(?P<val>\d*\.?\d+)",
        re.IGNORECASE)),
    # chi-square: X2(df) = val  or  χ²(df, N = n) = val
    ("chi2", re.compile(
        r"(?:\u03c7\u00b2|\u03c72|chi[\s-]*square|chi2|X2|X\u00b2)\s*\(\s*(?P<df>\d+(?:\.\d+)?)\s*(?:,\s*N\s*=\s*\d+\s*)?\)\s*(?P<op>[<>=]|<=|>=)\s*(?P<val>\d*\.?\d+)",
        re.IGNORECASE)),
    # r(df) = val
    ("r", re.compile(
        r"\br\s*\(\s*(?P<df>\d+(?:\.\d+)?)\s*\)\s*(?P<op>[<>=]|<=|>=)\s*(?P<val>-?\d*\.?\d+)",
        re.IGNORECASE)),
    # z = val  (no df)
    ("z", re.compile(
        r"\bz\s*(?P<op>[<>=]|<=|>=)\s*(?P<val>-?\d*\.?\d+)",
        re.IGNORECASE)),
]

# Window (characters after the test statistic) within which a p-value is paired.
_PAIR_WINDOW = 60


@dataclass
class StatCheckItem:
    kind: str                 # t / F / chi2 / r / z
    raw: str                  # the matched text (stat + p)
    reported_stat: float
    df1: Optional[float]
    df2: Optional[float]
    reported_p_op: str
    reported_p: float
    computed_p: float
    consistent: bool
    decision_error: bool
    detail: str = ""


@dataclass
class StatCheckReport:
    items: List[StatCheckItem] = field(default_factory=list)

    @property
    def n_tests(self) -> int:
        return len(self.items)

    @property
    def n_inconsistent(self) -> int:
        return sum(1 for i in self.items if not i.consistent)

    @property
    def n_decision_errors(self) -> int:
        return sum(1 for i in self.items if i.decision_error)


def _compute_p(kind: str, stat: float, df1: Optional[float], df2: Optional[float]) -> float:
    if kind == "t":
        return se.p_from_t(stat, df1)
    if kind == "F":
        return se.p_from_f(stat, df1, df2)
    if kind == "chi2":
        return se.p_from_chi2(stat, df1)
    if kind == "r":
        return se.p_from_r(stat, df1)
    if kind == "z":
        return se.p_from_z(stat)
    raise ValueError(f"unknown kind {kind}")


def _reported_significant(op: str, val: float) -> Optional[bool]:
    """Does the *reported* p claim significance at alpha? None if ambiguous (p==alpha)."""
    if op in ("<", "<="):
        return True if val <= ALPHA else None if val > ALPHA else None
    if op in (">", ">="):
        return False if val >= ALPHA else None
    # '='
    if val < ALPHA:
        return True
    if val > ALPHA:
        return False
    return None


def _is_consistent(op: str, reported: float, computed: float) -> bool:
    """Consistency of recomputed p with the reported comparator/value."""
    # Round the computed value to the precision the author reported it to.
    s = f"{reported:.10f}".rstrip("0")
    decimals = len(s.split(".", 1)[1]) if "." in s else 2
    decimals = max(decimals, 2)
    comp_round = round(computed, decimals)
    tol = 0.5 / (10 ** decimals)
    if op == "=":
        return abs(comp_round - reported) <= tol + 1e-12
    if op in ("<", "<="):
        return computed <= reported + tol
    if op in (">", ">="):
        return computed >= reported - tol
    return False


def check_text(text: str) -> StatCheckReport:
    """Extract NHST results from ``text`` and check each one."""
    report = StatCheckReport()
    if not text:
        return report

    for kind, pat in _STAT_PATTERNS:
        for m in pat.finditer(text):
            # z has no df; skip a bare "z" that is actually part of a word was handled by \bz
            df1 = df2 = None
            if kind == "F":
                df1 = float(m.group("df1"))
                df2 = float(m.group("df2"))
            elif kind in ("t", "chi2", "r"):
                df1 = float(m.group("df"))
            stat_op = m.group("op")
            if stat_op != "=":
                # statcheck only checks exactly-reported statistics (stat "=" value)
                continue
            try:
                stat_val = float(m.group("val"))
            except ValueError:
                continue

            # find the p-value following this statistic within the window
            tail = text[m.end(): m.end() + _PAIR_WINDOW]
            pm = _P_RE.search(tail)
            if not pm:
                continue
            p_op = pm.group("op")
            p_val = float(pm.group("val"))

            try:
                computed = _compute_p(kind, stat_val, df1, df2)
            except (ValueError, ZeroDivisionError) as exc:
                continue

            consistent = _is_consistent(p_op, p_val, computed)

            rep_sig = _reported_significant(p_op, p_val)
            comp_sig = computed < ALPHA
            decision_error = (rep_sig is not None) and (rep_sig != comp_sig)

            raw = text[m.start(): m.end() + (pm.end())].strip()
            detail = (
                f"reported p {p_op} {p_val}; recomputed p = {computed:.4f}"
                + ("" if consistent else "  <-- INCONSISTENT")
                + ("  <-- DECISION ERROR (significance flips at .05)" if decision_error else "")
            )
            report.items.append(StatCheckItem(
                kind=kind, raw=raw, reported_stat=stat_val,
                df1=df1, df2=df2, reported_p_op=p_op, reported_p=p_val,
                computed_p=computed, consistent=consistent,
                decision_error=decision_error, detail=detail,
            ))
    return report
