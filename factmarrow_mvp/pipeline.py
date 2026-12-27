"""End-to-end FactMarrow MVP pipeline.

ingest  ->  extract claims  ->  statistical rigor (statcheck + GRIM)  ->  COI
        ->  authoritative-source grounding  ->  evidence report.

Design:
  * The deterministic stages (validators + grounding) have NO artificial caps and
    always run to completion; every API response is cached to disk so a re-run
    resumes instantly and is replayable offline.
  * The LLM stage is optional, best-effort, and time-bounded: on a saturated/absent
    gateway the run still COMPLETES with a full deterministic verdict — the LLM only
    adds claim extraction and a readable synthesis, never the verdict itself.
"""
from __future__ import annotations

import dataclasses
import json
import re
import time
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from . import grounding
from .models import Claim, ClaimReport, EvidenceReport
from .report import write_report
from .sources.http_cache import HttpCache
from .validators import coi as coi_mod
from .validators import grim as grim_mod
from .validators import statcheck as statcheck_mod

# Light GRIM candidate extractor: "M = 3.45 ... n = 28" (either order).
_GRIM_MN = re.compile(r"\bM\s*=\s*(?P<m>\d+\.\d+)[^.;\n]{0,60}?\b[nN]\s*=\s*(?P<n>\d+)")
_GRIM_NM = re.compile(r"\b[nN]\s*=\s*(?P<n>\d+)[^.;\n]{0,60}?\bM\s*=\s*(?P<m>\d+\.\d+)")


def extract_grim_candidates(text: str) -> List[Tuple[str, int]]:
    out = []
    for pat in (_GRIM_MN, _GRIM_NM):
        for m in pat.finditer(text or ""):
            out.append((m.group("m"), int(m.group("n"))))
    return out


def _checkpoint(run_dir: Path, stage: str, obj) -> None:
    try:
        (run_dir / f"checkpoint_{stage}.json").write_text(
            json.dumps(obj, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass  # checkpoint is best-effort; never fail the run over it


def _llm_extract_claims(llm, document_text: str) -> Tuple[List[Claim], dict]:
    prompt = (
        "You extract check-worthy factual claims from a public-health document. "
        "Return ONLY a JSON array of short claim strings (max 5), no prose.\n\n"
        f"Document:\n{document_text[:3500]}"
    )
    res = llm.chat([{"role": "user", "content": prompt}], max_tokens=300, temperature=0.0)
    if not res.ok:
        return [], {"ok": False, "reason": res.reason, "stage": "extract"}
    claims = []
    try:
        arr = json.loads(res.text[res.text.index("["): res.text.rindex("]") + 1])
        for c in arr[:5]:
            if isinstance(c, str) and c.strip():
                claims.append(Claim(text=c.strip(), source="llm_extracted"))
    except (ValueError, json.JSONDecodeError):
        return [], {"ok": False, "reason": "LLM returned unparseable claim list",
                    "model": res.model, "stage": "extract"}
    return claims, {"ok": True, "model": res.model, "stage": "extract",
                    "n_extracted": len(claims)}


def _llm_synthesis(llm, report: EvidenceReport) -> dict:
    lines = []
    for cr in report.claims:
        g = cr.grounding
        if g:
            lines.append(f"- CLAIM: {cr.claim.text}\n  VERDICT: {g.verdict} ({g.confidence_band})"
                         f"\n  BASIS: {g.basis}")
    prompt = (
        "You are a careful public-health research assistant. Given these ALREADY-DECIDED, "
        "evidence-grounded verdicts, write a 3-5 sentence plain-English summary for a human "
        "reviewer. Do NOT change any verdict; do NOT add facts not present below.\n\n"
        + "\n".join(lines)
    )
    res = llm.chat([{"role": "user", "content": prompt}], max_tokens=350, temperature=0.1)
    if not res.ok:
        return {"ok": False, "reason": res.reason}
    return {"ok": True, "model": res.model, "text": res.text}


def run_pipeline(
    claims: List[Claim],
    document_text: Optional[str] = None,
    document_name: Optional[str] = None,
    out_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    grim_inputs: Optional[List[Tuple[str, int, int]]] = None,
    offline: bool = False,
    use_llm: bool = False,
    llm_timeout: Optional[float] = None,
) -> Tuple[EvidenceReport, dict]:
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    base = Path(out_dir) if out_dir else Path.cwd() / "factmarrow_runs" / run_id
    base.mkdir(parents=True, exist_ok=True)
    cache = HttpCache(cache_dir or str(base.parent / "_cache"), offline=offline)

    report = EvidenceReport(
        run_id=run_id, created_utc=created, document_name=document_name,
    )
    report.notes = [
        "Verdicts are derived deterministically from the authoritative-source checks and the "
        "statistical validators; the optional local LLM never changes a verdict.",
        "Authoritative sources are the free public government APIs (PubMed E-utilities, openFDA, "
        "ClinicalTrials.gov v2). Only the models/infra are local; fetching this public data is "
        "the app's purpose.",
        "statcheck recognises ~APA-format two-sided NHST results only; GRIM applies to means of "
        "integer data and loses power for large n; COI detection is a non-exhaustive recall-first seed.",
    ]

    llm = None
    if use_llm:
        from .llm import LocalLLM
        llm = LocalLLM(timeout=llm_timeout)

    # 1) LLM claim extraction (optional) ------------------------------------
    enrichment = {"extract": None, "synthesis": None}
    if llm is not None and document_text:
        extra, meta = _llm_extract_claims(llm, document_text)
        enrichment["extract"] = meta
        # de-dup against existing claim texts
        existing = {c.text.lower() for c in claims}
        for c in extra:
            if c.text.lower() not in existing:
                claims.append(c)
        _checkpoint(base, "llm_extract", meta)

    # 2) Statistical rigor on the document ----------------------------------
    if document_text is not None:
        sc = statcheck_mod.check_text(document_text)
        report.statcheck = {
            "n_tests": sc.n_tests, "n_inconsistent": sc.n_inconsistent,
            "n_decision_errors": sc.n_decision_errors,
            "items": [dataclasses.asdict(i) for i in sc.items],
        }
        _checkpoint(base, "statcheck", report.statcheck)

        grim_results = []
        all_grim: List[Tuple[str, int, int]] = list(grim_inputs or [])
        for (m, n) in extract_grim_candidates(document_text):
            all_grim.append((m, n, 1))
        for (m, n, items) in all_grim:
            gr = grim_mod.grim_test(m, n, items=items)
            grim_results.append(dataclasses.asdict(gr))
        report.grim = grim_results
        _checkpoint(base, "grim", grim_results)

        # 3) COI pass -------------------------------------------------------
        cr = coi_mod.detect_coi(document_text)
        report.coi = {
            "risk": cr.risk, "declares_none": cr.declares_none,
            "flags": [dataclasses.asdict(f) for f in cr.flags],
        }
        _checkpoint(base, "coi", report.coi)

    # 4) Grounding each claim ----------------------------------------------
    for idx, claim in enumerate(claims):
        g = grounding.ground_claim(cache, claim)
        report.claims.append(ClaimReport(claim=claim, grounding=g))
        _checkpoint(base, f"claim_{idx}", {"claim": dataclasses.asdict(claim),
                                           "grounding": dataclasses.asdict(g)})

    # 5) LLM synthesis (optional) ------------------------------------------
    if llm is not None and report.claims:
        syn = _llm_synthesis(llm, report)
        enrichment["synthesis"] = syn
        report.llm_enrichment = syn
        _checkpoint(base, "llm_synthesis", syn)
    elif use_llm:
        report.llm_enrichment = {"ok": False, "reason": "LLM enabled but no claims/doc to enrich"}

    # 6) Write report -------------------------------------------------------
    paths = write_report(report, str(base))
    meta = {
        "run_dir": str(base),
        "paths": paths,
        "cache": {"live_calls": cache.live_calls, "cache_hits": cache.cache_hits},
        "llm": enrichment if use_llm else {"used": False},
    }
    (base / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return report, meta
