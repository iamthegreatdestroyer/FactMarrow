"""ClinicalTrials.gov API v2 access (clinicaltrials.gov/api/v2) — free, no key.

Used as corroborating CONTEXT: how much registered trial activity exists for a
claim's topic, and the status of those trials. For the MVP this supplements the
PubMed/openFDA grounding rather than driving the verdict on its own.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List

from .http_cache import HttpCache

_BASE = "https://clinicaltrials.gov/api/v2/studies"


@dataclass
class Study:
    nct_id: str
    title: str = ""
    status: str = ""
    conditions: List[str] = field(default_factory=list)
    interventions: List[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"https://clinicaltrials.gov/study/{self.nct_id}"


@dataclass
class TrialSearch:
    term: str
    total: int
    studies: List[Study] = field(default_factory=list)
    error: str = ""


def search_studies(cache: HttpCache, term: str, page_size: int = 5) -> TrialSearch:
    out = TrialSearch(term=term, total=0)
    try:
        raw = cache.get(_BASE, {
            "query.term": term,
            "pageSize": page_size,
            "countTotal": "true",
        })
        data = json.loads(raw)
    except Exception as exc:
        out.error = str(exc)
        return out

    out.total = int(data.get("totalCount", 0))
    for st in data.get("studies", []):
        ps = st.get("protocolSection", {})
        ident = ps.get("identificationModule", {})
        status = ps.get("statusModule", {})
        cond = ps.get("conditionsModule", {})
        arms = ps.get("armsInterventionsModule", {})
        out.studies.append(Study(
            nct_id=ident.get("nctId", ""),
            title=ident.get("briefTitle", ""),
            status=status.get("overallStatus", ""),
            conditions=cond.get("conditions", []),
            interventions=[i.get("name", "") for i in arms.get("interventions", [])],
        ))
    return out
