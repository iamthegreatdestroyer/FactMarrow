"""Conflict-of-interest (COI) detection over a document's text.

A rule-based pass that flags financial, employment, litigation and funding ties,
and — most importantly — CONTRADICTIONS between a "no competing interests"
declaration and a detected financial/industry tie. Per the FactMarrow design, COI
detection favours RECALL over precision: it is better to surface a possible
conflict for human review than to miss one. Every flag therefore carries the exact
text span that triggered it, so a human can judge.

This is a deliberately small, transparent seed — not a funding-database crawler.
It is honest about being non-exhaustive: ``KNOWN_INDUSTRY`` is a curated starter
list, and absence of a flag is NOT a clean bill of health.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

# Curated, non-exhaustive seed of pharmaceutical / industry funders.
KNOWN_INDUSTRY = [
    "pfizer", "moderna", "glaxosmithkline", "gsk", "merck", "astrazeneca",
    "johnson & johnson", "janssen", "novartis", "sanofi", "roche", "genentech",
    "eli lilly", "lilly", "bristol myers squibb", "bristol-myers", "abbvie",
    "bayer", "boehringer", "gilead", "amgen", "takeda", "teva", "biontech",
    "purdue pharma", "monsanto", "nestlé", "nestle", "coca-cola", "philip morris",
]

# Declaration-of-no-conflict phrasings.
_NO_COI = re.compile(
    r"(?:no\s+(?:competing|conflict(?:s)?\s+of)\s+interest|"
    r"(?:authors?|we)\s+declare\s+(?:that\s+)?(?:they\s+have\s+)?no\s+(?:competing|conflict)|"
    r"nothing\s+to\s+disclose|no\s+financial\s+(?:relationships|disclosures|interest))",
    re.IGNORECASE,
)

# Financial-tie cues (consultancy, equity, honoraria, employment, IP).
_FINANCIAL = [
    (r"\bstock(?:holder)?\b|\bshareholder\b|\bequity\b|\bshares\b", "equity/stock holding"),
    (r"\bconsult(?:ant|ancy|ing)\b", "consultancy"),
    (r"\bhonorari", "honoraria"),
    (r"\bspeaker(?:'s)?\s+(?:fee|bureau)", "speaker fees/bureau"),
    (r"\bemployee\s+of\b|\bemployed\s+by\b", "employment by an interested party"),
    (r"\bpatent(?:s)?\b|\broyalt", "patent/royalty interest"),
    (r"\bgrant(?:s)?\s+from\b|\bfunded\s+by\b|\bfunding\s+(?:from|provided\s+by)\b", "external funding"),
    (r"\badvisory\s+board\b", "advisory-board membership"),
]

# Litigation / expert-witness cues (the Wakefield-style conflict).
_LITIGATION = re.compile(
    r"\b(?:expert\s+witness|retained\s+by|litigation|plaintiff|law\s+firm|"
    r"legal\s+counsel|personal[\s-]*injury|compensation\s+claim)\b",
    re.IGNORECASE,
)


@dataclass
class COIFlag:
    kind: str           # funding_industry / financial_tie / litigation_tie / undisclosed_contradiction
    severity: str       # low / medium / high
    evidence: str       # the text span
    note: str = ""


@dataclass
class COIReport:
    flags: List[COIFlag] = field(default_factory=list)
    declares_none: bool = False

    @property
    def risk(self) -> str:
        if not self.flags:
            return "none-detected"
        sev = {f.severity for f in self.flags}
        if "high" in sev:
            return "high"
        if "medium" in sev:
            return "medium"
        return "low"


def _span(text: str, start: int, end: int, pad: int = 40) -> str:
    a = max(0, start - pad)
    b = min(len(text), end + pad)
    return re.sub(r"\s+", " ", text[a:b]).strip()


def detect_coi(text: str) -> COIReport:
    report = COIReport()
    if not text:
        return report
    lower = text.lower()

    report.declares_none = bool(_NO_COI.search(text))

    industry_hits: List[str] = []
    for name in KNOWN_INDUSTRY:
        idx = lower.find(name)
        if idx >= 0:
            industry_hits.append(name)
            report.flags.append(COIFlag(
                kind="funding_industry", severity="medium",
                evidence=_span(text, idx, idx + len(name)),
                note=f"named industry entity: {name}",
            ))

    financial_hits = False
    for pat, label in _FINANCIAL:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            financial_hits = True
            report.flags.append(COIFlag(
                kind="financial_tie", severity="medium",
                evidence=_span(text, m.start(), m.end()),
                note=label,
            ))

    m = _LITIGATION.search(text)
    if m:
        report.flags.append(COIFlag(
            kind="litigation_tie", severity="high",
            evidence=_span(text, m.start(), m.end()),
            note="possible litigation / expert-witness financial interest",
        ))

    # The most decision-relevant flag: a "no competing interests" declaration that
    # is contradicted by a detected industry or financial tie.
    if report.declares_none and (industry_hits or financial_hits or m):
        report.flags.insert(0, COIFlag(
            kind="undisclosed_contradiction", severity="high",
            evidence="declaration of 'no competing interests' present alongside a detected tie",
            note="declared no conflict, yet a funding/financial/litigation tie was detected — "
                 "verify disclosure completeness",
        ))

    return report
