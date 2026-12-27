"""Shared data models for the FactMarrow MVP pipeline.

Vocabulary is kept compatible with the existing ``src/agents/orchestrator.py``
(verification_status: supported / contradicted / uncertain / unverifiable) so this
slice can later be wired behind that orchestrator's agent roles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Claim:
    text: str
    kind: str = "unknown"          # drug_approval / causal / statistical / general
    source: str = "user"           # user / llm_extracted / document
    hints: Dict[str, Any] = field(default_factory=dict)   # e.g. {"drug": "...", "pmid": "..."}


@dataclass
class EvidenceItem:
    stance: str                    # supports / contradicts / context
    source: str                    # "PubMed" / "openFDA" / "ClinicalTrials.gov"
    identifier: str                # PMID / set_id / NCT id
    title: str
    url: str
    detail: str = ""


@dataclass
class GroundingResult:
    strategy: str                                  # which source routine ran
    verification_status: str                       # supported/contradicted/uncertain/unverifiable
    verdict: str                                   # SUPPORTED / REFUTED / NOT_SUPPORTED / MIXED / UNVERIFIABLE
    confidence_band: str                           # high / moderate / low
    basis: str                                     # plain-English, provenance-bound reasoning
    evidence: List[EvidenceItem] = field(default_factory=list)
    checked: List[str] = field(default_factory=list)      # what was queried
    not_checked: List[str] = field(default_factory=list)  # honest scope limits
    errors: List[str] = field(default_factory=list)


@dataclass
class ClaimReport:
    claim: Claim
    grounding: Optional[GroundingResult] = None


@dataclass
class EvidenceReport:
    run_id: str
    created_utc: str
    document_name: Optional[str]
    claims: List[ClaimReport] = field(default_factory=list)
    statcheck: Optional[Dict[str, Any]] = None
    grim: Optional[List[Dict[str, Any]]] = None
    coi: Optional[Dict[str, Any]] = None
    llm_enrichment: Optional[Dict[str, Any]] = None
    requires_human_review: bool = True
    notes: List[str] = field(default_factory=list)
