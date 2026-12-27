"""Grounding / verification: route a claim to the right authoritative source(s)
and derive a verdict whose basis is bound to what was actually measured.

Verdict rubric (deterministic — no LLM):

  drug-approval claim ("<drug> is FDA-approved for <condition>")
    * condition term present in a drug label's indications  -> SUPPORTED (high)
    * labels exist but condition absent from all of them     -> NOT_SUPPORTED (high)
    * no labels found for the drug                           -> UNVERIFIABLE (low)

  causal / safety claim grounded in the literature
    * the study that originated the claim (index PMID) is RETRACTED, and no
      authoritative source we checked supports the claim    -> REFUTED (high)
    * otherwise                                              -> UNVERIFIABLE (low),
      with related records surfaced for human/LLM reading

Every GroundingResult lists what was checked, what was NOT, and every source with a
URL. A human review is always required.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .models import Claim, EvidenceItem, GroundingResult
from .sources import ctgov, openfda, pubmed
from .sources.http_cache import HttpCache

# Small, documented synonym expansion for common public-health conditions, so an
# indication match is not defeated by vocabulary. Non-exhaustive by design.
_CONDITION_SYNONYMS = {
    "covid-19": ["covid-19", "covid", "sars-cov-2", "coronavirus disease"],
    "covid": ["covid-19", "covid", "sars-cov-2", "coronavirus disease"],
    "influenza": ["influenza", "flu"],
    "fever": ["fever", "reduction of fever", "temperature", "antipyretic", "febrile"],
    "pain": ["pain", "analgesic", "aches"],
    "autism": ["autism", "autistic", "pervasive developmental"],
}

_DRUG_APPROVAL_RE = re.compile(
    r"(?P<drug>[A-Za-z][\w\-]+)\s+(?:is|was|has\s+been|are)?\s*"
    r"(?:an?\s+)?(?:fda[-\s]*)?(?:approved|indicated)\s+"
    r"(?:for|to\s+treat|in\s+the\s+treatment\s+of|as\s+a\s+treatment\s+for)\s+"
    r"(?P<cond>[A-Za-z0-9][\w\-\s]+?)(?:[.;,]|$)",
    re.IGNORECASE,
)


def classify_claim(claim: Claim) -> str:
    if claim.hints.get("drug") or claim.kind == "drug_approval":
        return "drug_approval"
    if _DRUG_APPROVAL_RE.search(claim.text):
        return "drug_approval"
    if claim.hints.get("pmid") or claim.kind == "causal":
        return "causal_literature"
    # default: treat as a literature claim
    return "causal_literature"


def _indication_terms(condition: str) -> List[str]:
    cond = condition.strip().lower().rstrip(".")
    if cond in _CONDITION_SYNONYMS:
        return _CONDITION_SYNONYMS[cond]
    # include the whole phrase and its head noun
    terms = [cond]
    head = cond.split()[-1] if cond.split() else cond
    if head and head not in terms:
        terms.append(head)
    return terms


def ground_drug_approval(cache: HttpCache, claim: Claim) -> GroundingResult:
    drug = claim.hints.get("drug")
    condition = claim.hints.get("condition")
    terms = claim.hints.get("indication_terms")

    if not (drug and (condition or terms)):
        m = _DRUG_APPROVAL_RE.search(claim.text)
        if m:
            drug = drug or m.group("drug")
            condition = condition or m.group("cond").strip()
    if terms is None:
        terms = _indication_terms(condition or "")

    res = GroundingResult(
        strategy="openfda_drug_label_indication",
        verification_status="unverifiable", verdict="UNVERIFIABLE",
        confidence_band="low", basis="",
    )
    res.checked.append(f"openFDA drug labels for '{drug}', indication terms {terms}")
    res.not_checked.append("FDA approval letters / Drugs@FDA application history (label text only)")

    if not drug:
        res.basis = "Could not identify a drug and condition in the claim."
        res.errors.append("drug/condition extraction failed")
        return res

    chk = openfda.check_indication(cache, drug, terms)
    if chk.error:
        res.errors.append(chk.error)
        res.basis = (f"No authoritative label evidence could be retrieved for "
                     f"'{drug}' ({chk.error}).")
        return res

    for lab in chk.labels:
        name = (lab.generic_names or lab.brand_names or ["label"])[0]
        res.evidence.append(EvidenceItem(
            stance="context", source="openFDA", identifier=lab.set_id,
            title=f"{name} — SPL label", url=lab.url,
            detail=f"manufacturer: {lab.manufacturer}",
        ))

    if chk.found:
        res.verification_status = "supported"
        res.verdict = "SUPPORTED"
        res.confidence_band = "high"
        res.basis = (f"'{drug}' has FDA-regulated labeling whose indications include "
                     f"{chk.matched_terms}. Label excerpt: {chk.excerpt}")
        if res.evidence:
            res.evidence[0].stance = "supports"
    else:
        res.verification_status = "contradicted"
        res.verdict = "NOT_SUPPORTED"
        res.confidence_band = "high"
        res.basis = (f"{chk.n_labels} FDA label(s) were found for '{drug}', and NONE of "
                     f"them list the claimed indication ({terms}) in indications-and-usage. "
                     f"The claim of approval for that use is not supported by the labeling.")
        for ev in res.evidence:
            ev.stance = "contradicts"
    return res


def ground_causal_literature(cache: HttpCache, claim: Claim,
                             with_ctgov: bool = True) -> GroundingResult:
    res = GroundingResult(
        strategy="pubmed_retraction_and_literature",
        verification_status="unverifiable", verdict="UNVERIFIABLE",
        confidence_band="low", basis="",
    )
    index_pmid = claim.hints.get("pmid")
    topic = claim.hints.get("topic") or claim.text

    index_rec: Optional[pubmed.PubMedRecord] = None
    if index_pmid:
        res.checked.append(f"PubMed record for index study PMID {index_pmid} (retraction status)")
        index_rec = pubmed.efetch(cache, str(index_pmid))
        stance = "contradicts" if index_rec.is_retracted else "context"
        detail = ("RETRACTED publication" if index_rec.is_retracted
                  else f"publication types: {index_rec.publication_types}")
        res.evidence.append(EvidenceItem(
            stance=stance, source="PubMed", identifier=index_rec.pmid,
            title=index_rec.title or f"PMID {index_rec.pmid}", url=index_rec.url,
            detail=detail,
        ))

    # Topic search to characterise the standing literature.
    res.checked.append(f"PubMed relevance search for: {topic!r}")
    search = pubmed.esearch(cache, topic, retmax=12)
    recs = pubmed.summarize_records(cache, search["pmids"], limit=6)
    n_retracted = sum(1 for r in recs if r.is_retracted)
    n_notice = sum(1 for r in recs if r.is_retraction_notice)
    for r in recs:
        if index_rec and r.pmid == index_rec.pmid:
            continue
        res.evidence.append(EvidenceItem(
            stance="contradicts" if r.is_retracted else "context",
            source="PubMed", identifier=r.pmid,
            title=r.title or f"PMID {r.pmid}", url=r.url,
            detail=(f"{r.journal} {r.year}" +
                    ("  [RETRACTED]" if r.is_retracted else
                     "  [retraction notice]" if r.is_retraction_notice else "")),
        ))

    if with_ctgov:
        res.checked.append(f"ClinicalTrials.gov registered-trial count for: {topic!r}")
        trials = ctgov.search_studies(cache, topic, page_size=3)
        if trials.error:
            res.errors.append(f"ctgov: {trials.error}")
        else:
            res.evidence.append(EvidenceItem(
                stance="context", source="ClinicalTrials.gov",
                identifier=f"{trials.total} studies",
                title=f"{trials.total} registered studies match {topic!r}",
                url=f"https://clinicaltrials.gov/search?term={topic.replace(' ', '+')}",
                detail="; ".join(f"{s.nct_id} ({s.status})" for s in trials.studies),
            ))

    res.not_checked.append(
        "Full-text reading / meta-analysis of each related study (surfaced for human + LLM review)"
    )

    # Verdict
    if index_rec is not None and index_rec.is_retracted:
        res.verification_status = "contradicted"
        res.verdict = "REFUTED"
        res.confidence_band = "high"
        res.basis = (
            f"The study that originated this claim — '{index_rec.title}' "
            f"(PMID {index_rec.pmid}, {index_rec.journal} {index_rec.year}) — is formally "
            f"RETRACTED in PubMed. A retracted paper is no longer part of the scientific "
            f"record. No authoritative source checked here supports the claim; "
            f"{len(recs)} related records were retrieved ({n_retracted} retracted, "
            f"{n_notice} retraction notices) and are surfaced for human/LLM review."
        )
    elif n_retracted and not index_pmid:
        res.verification_status = "uncertain"
        res.verdict = "MIXED"
        res.confidence_band = "low"
        res.basis = (
            f"The topic search surfaced {n_retracted} RETRACTED record(s) among the top "
            f"results, which is a red flag, but no single index study was supplied to "
            f"anchor the claim. Human/LLM review required."
        )
    else:
        res.basis = (
            f"No deterministic refutation/support signal (no retracted index study, no "
            f"label match). {search['count']} PubMed records exist for the topic; the top "
            f"{len(recs)} are surfaced for human/LLM assessment. Verdict left UNVERIFIABLE "
            f"rather than guessed."
        )
    return res


def ground_claim(cache: HttpCache, claim: Claim) -> GroundingResult:
    strategy = classify_claim(claim)
    if strategy == "drug_approval":
        return ground_drug_approval(cache, claim)
    return ground_causal_literature(cache, claim)
