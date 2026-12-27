"""openFDA access (api.fda.gov) — free, no key (240 req/min, 1000/day).

For a claim of the form "<drug> is FDA-approved / indicated for <condition>", we
fetch the drug's structured product labels and inspect the ``indications_and_usage``
text. If the condition does not appear in ANY label's indications, that is strong
public evidence the drug is not labeled/approved for that use. Labels are cited via
their DailyMed set-id page (the public SPL viewer).

Honest limits: openFDA labeling reflects marketed SPL submissions; it is excellent
for "is this an approved/labeled indication" but it is not a substitute for reading
a specific approval letter. We report what the labels say and link them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List

from .http_cache import HttpCache

_BASE = "https://api.fda.gov/drug/label.json"


@dataclass
class DrugLabel:
    set_id: str
    brand_names: List[str] = field(default_factory=list)
    generic_names: List[str] = field(default_factory=list)
    manufacturer: str = ""
    indications_text: str = ""

    @property
    def url(self) -> str:
        return f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={self.set_id}"


@dataclass
class IndicationCheck:
    drug: str
    indication_terms: List[str]
    n_labels: int
    matched_terms: List[str]
    found: bool
    labels: List[DrugLabel] = field(default_factory=list)
    excerpt: str = ""
    error: str = ""


def search_labels(cache: HttpCache, drug: str, limit: int = 5) -> List[DrugLabel]:
    # Escape quotes in the drug name; search both generic and brand fields.
    safe = re.sub(r'["\\]', " ", drug).strip()
    term = f'openfda.generic_name:"{safe}"+openfda.brand_name:"{safe}"'
    raw = cache.get(_BASE, {"search": term, "limit": limit})
    data = json.loads(raw)
    out: List[DrugLabel] = []
    for res in data.get("results", []):
        ofda = res.get("openfda", {})
        ind = res.get("indications_and_usage", [])
        out.append(DrugLabel(
            set_id=res.get("set_id", res.get("id", "")),
            brand_names=ofda.get("brand_name", []),
            generic_names=ofda.get("generic_name", []),
            manufacturer=(ofda.get("manufacturer_name", [""]) or [""])[0],
            indications_text="\n".join(ind) if isinstance(ind, list) else str(ind),
        ))
    return out


def check_indication(cache: HttpCache, drug: str, indication_terms: List[str],
                     limit: int = 5) -> IndicationCheck:
    chk = IndicationCheck(drug=drug, indication_terms=indication_terms,
                          n_labels=0, matched_terms=[], found=False)
    try:
        labels = search_labels(cache, drug, limit=limit)
    except Exception as exc:  # 404 == no labels found for that drug name
        msg = str(exc)
        if "404" in msg:
            chk.error = f"no openFDA labels found for '{drug}'"
            return chk
        chk.error = msg
        return chk

    chk.labels = labels
    chk.n_labels = len(labels)
    all_text = "\n".join(l.indications_text for l in labels).lower()
    for term in indication_terms:
        if term.lower() in all_text:
            chk.matched_terms.append(term)
    chk.found = bool(chk.matched_terms)

    # Short excerpt around the first match (or the start of the first label).
    if chk.matched_terms:
        t = chk.matched_terms[0].lower()
        idx = all_text.find(t)
        a = max(0, idx - 80)
        b = min(len(all_text), idx + 120)
        chk.excerpt = "..." + all_text[a:b].strip() + "..."
    elif labels:
        chk.excerpt = (labels[0].indications_text[:200] or "").strip()
    return chk
