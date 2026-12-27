"""GRIM test — Granularity-Related Inconsistency of Means (Brown & Heathers, 2017).

Given a reported mean of an integer-valued measure over N items, only certain
mean values are arithmetically achievable (sum must be an integer, so the mean is
some integer/N rounded to the reported number of decimals). If the reported mean
is not among the achievable values, it is mathematically impossible — a GRIM
inconsistency.

This is a pure arithmetic check with a provably correct answer for any input, which
is exactly why it is a good first validator: its output can be unit-tested against
known cases with certainty.

Scope / honest limits:
  * Applies to means of integer data (Likert items, counts). If items > 1 (a scale
    that is the mean of several integer items), the effective granularity is 1/(N*items).
  * Loses power as N grows (almost every 2-dp value becomes achievable for N > ~100).
  * Decimal/continuous measures are out of scope (``applicable=False``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GrimResult:
    reported_mean: float
    n: int
    items: int
    decimals: int
    applicable: bool
    consistent: Optional[bool]          # None when not applicable
    nearest_achievable: List[float] = field(default_factory=list)
    detail: str = ""

    @property
    def flagged(self) -> bool:
        return self.applicable and self.consistent is False


def _count_decimals(value_str: str) -> int:
    value_str = value_str.strip()
    if "." in value_str:
        return len(value_str.split(".", 1)[1])
    return 0


def grim_test(
    reported_mean,
    n: int,
    items: int = 1,
    decimals: Optional[int] = None,
) -> GrimResult:
    """Run the GRIM test.

    Args:
        reported_mean: the reported mean (pass as a string like "3.30" to preserve
            the reported precision; a float works too but trailing zeros are lost).
        n: sample size (number of observations averaged).
        items: number of integer items that were averaged to form each observation
            (default 1). The achievable granularity is 1 / (n * items).
        decimals: number of decimal places the mean was reported to. Inferred from
            the string form of ``reported_mean`` when omitted.
    """
    mean_str = str(reported_mean)
    if decimals is None:
        decimals = _count_decimals(mean_str)
    mean = float(reported_mean)

    if n <= 0:
        return GrimResult(mean, n, items, decimals, False, None, detail="n must be > 0")
    if decimals <= 0:
        return GrimResult(
            mean, n, items, decimals, False, None,
            detail="mean reported with no decimals — GRIM is uninformative",
        )

    granularity = n * items
    # Loss-of-power guidance: when granularity >= 10**decimals every value is
    # achievable, so GRIM cannot detect anything. We still report, but say so.
    scale = 10 ** decimals

    # The achievable means are round(k / granularity, decimals) for integer k.
    # Find the integer total nearest to mean*granularity and check both neighbours.
    raw = mean * granularity
    k_low = int(raw // 1)
    candidates = {k_low - 1, k_low, k_low + 1, k_low + 2}
    achievable = set()
    for k in candidates:
        if k < 0:
            continue
        val = round(k / granularity, decimals)
        achievable.add(val)

    target = round(mean, decimals)
    consistent = any(abs(a - target) < 0.5 / scale for a in achievable)

    nearest = sorted(achievable, key=lambda a: abs(a - target))[:3]

    if granularity >= scale:
        detail = (
            f"granularity n*items={granularity} >= 10^{decimals}; GRIM has no power "
            f"here (every {decimals}-dp value is achievable)"
        )
    elif consistent:
        detail = f"mean {target} is achievable as some integer total / {granularity}"
    else:
        detail = (
            f"mean {target} is NOT achievable for n*items={granularity}; "
            f"nearest achievable: {nearest}"
        )

    return GrimResult(
        reported_mean=mean,
        n=n,
        items=items,
        decimals=decimals,
        applicable=True,
        consistent=consistent,
        nearest_achievable=nearest,
        detail=detail,
    )
