"""Render an EvidenceReport to JSON and Markdown.

Every conclusion is printed next to its evidence (with URLs) and an explicit
statement of what was and was not checked. The report always ends with a
human-review requirement — the MVP never presents a verdict as final.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict

from .models import EvidenceReport

_VERDICT_MARK = {
    "SUPPORTED": "✅ SUPPORTED",
    "REFUTED": "❌ REFUTED",
    "NOT_SUPPORTED": "⚠️ NOT SUPPORTED",
    "MIXED": "🔶 MIXED",
    "UNVERIFIABLE": "❔ UNVERIFIABLE",
}


def report_to_dict(report: EvidenceReport) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "run_id": report.run_id,
        "created_utc": report.created_utc,
        "document_name": report.document_name,
        "requires_human_review": report.requires_human_review,
        "claims": [],
        "statcheck": report.statcheck,
        "grim": report.grim,
        "coi": report.coi,
        "llm_enrichment": report.llm_enrichment,
        "notes": report.notes,
    }
    for cr in report.claims:
        out["claims"].append({
            "claim": dataclasses.asdict(cr.claim),
            "grounding": dataclasses.asdict(cr.grounding) if cr.grounding else None,
        })
    return out


def render_markdown(report: EvidenceReport) -> str:
    L = []
    L.append("# FactMarrow MVP — Evidence Report")
    L.append("")
    L.append(f"- **Run:** `{report.run_id}`  ")
    L.append(f"- **Created (UTC):** {report.created_utc}  ")
    L.append(f"- **Document:** {report.document_name or '(claim only, no document)'}  ")
    L.append(f"- **Human review required:** {'YES' if report.requires_human_review else 'no'}")
    L.append("")

    # Verdict summary table
    L.append("## Verdict summary")
    L.append("")
    L.append("| Claim | Verdict | Confidence | Strategy |")
    L.append("|---|---|---|---|")
    for cr in report.claims:
        g = cr.grounding
        verdict = _VERDICT_MARK.get(g.verdict, g.verdict) if g else "—"
        conf = g.confidence_band if g else "—"
        strat = g.strategy if g else "—"
        claim_short = (cr.claim.text[:70] + "…") if len(cr.claim.text) > 70 else cr.claim.text
        L.append(f"| {claim_short} | {verdict} | {conf} | `{strat}` |")
    L.append("")

    # Per-claim detail
    L.append("## Claims & grounded verdicts")
    for i, cr in enumerate(report.claims, 1):
        g = cr.grounding
        L.append("")
        L.append(f"### Claim {i}: {cr.claim.text}")
        L.append(f"*(kind: {cr.claim.kind}; source: {cr.claim.source})*")
        if not g:
            L.append("_No grounding result._")
            continue
        L.append("")
        L.append(f"**Verdict: {_VERDICT_MARK.get(g.verdict, g.verdict)}** "
                 f"(status `{g.verification_status}`, confidence **{g.confidence_band}**)")
        L.append("")
        L.append(f"**Basis.** {g.basis}")
        if g.evidence:
            L.append("")
            L.append("**Evidence**")
            for ev in g.evidence:
                tag = {"supports": "➕", "contradicts": "➖", "context": "•"}.get(ev.stance, "•")
                L.append(f"- {tag} _{ev.stance}_ — **{ev.source}** [{ev.identifier}]: "
                         f"[{ev.title}]({ev.url})"
                         + (f" — {ev.detail}" if ev.detail else ""))
        if g.checked:
            L.append("")
            L.append("**Checked:** " + "; ".join(g.checked))
        if g.not_checked:
            L.append("**Not checked (scope limit):** " + "; ".join(g.not_checked))
        if g.errors:
            L.append("**Errors:** " + "; ".join(g.errors))

    # statcheck
    sc = report.statcheck
    if sc is not None:
        L.append("")
        L.append("## Statistical rigor — statcheck (recomputed p-values)")
        L.append(f"- tests recognised: **{sc['n_tests']}**, inconsistent: **{sc['n_inconsistent']}**, "
                 f"decision errors (significance flips at α=.05): **{sc['n_decision_errors']}**")
        if sc["items"]:
            L.append("")
            L.append("| Test | Reported | Recomputed p | Consistent? | Decision error? |")
            L.append("|---|---|---|---|---|")
            for it in sc["items"]:
                rep = f"{it['kind']} stat={it['reported_stat']}, p {it['reported_p_op']} {it['reported_p']}"
                L.append(f"| {it['kind']} | {rep} | {it['computed_p']:.4f} | "
                         f"{'yes' if it['consistent'] else '**NO**'} | "
                         f"{'**YES**' if it['decision_error'] else 'no'} |")
        else:
            L.append("- _no APA-format NHST statistics were recognised in the document text._")

    # GRIM
    if report.grim is not None:
        L.append("")
        L.append("## Statistical rigor — GRIM (mean plausibility)")
        if report.grim:
            L.append("")
            L.append("| Reported mean | n | items | Applicable? | Consistent? | Detail |")
            L.append("|---|---|---|---|---|---|")
            for gr in report.grim:
                L.append(f"| {gr['reported_mean']} | {gr['n']} | {gr['items']} | "
                         f"{'yes' if gr['applicable'] else 'no'} | "
                         f"{'—' if gr['consistent'] is None else ('yes' if gr['consistent'] else '**NO**')} | "
                         f"{gr['detail']} |")
        else:
            L.append("- _no (mean, n) pairs were provided to GRIM-check._")

    # COI
    if report.coi is not None:
        c = report.coi
        L.append("")
        L.append("## Conflict-of-interest pass")
        L.append(f"- overall risk: **{c['risk']}**; "
                 f"declares no competing interests: {c['declares_none']}")
        if c["flags"]:
            for f in c["flags"]:
                L.append(f"  - **[{f['severity']}] {f['kind']}** — {f['note']}  \n"
                         f"    > {f['evidence']}")
        else:
            L.append("  - no COI cues detected (NOT a clean bill of health — the detector is a "
                     "non-exhaustive seed).")

    # LLM
    if report.llm_enrichment is not None:
        e = report.llm_enrichment
        L.append("")
        L.append("## LLM enrichment (optional, local model only)")
        if e.get("ok"):
            L.append(f"- model: `{e.get('model')}`")
            L.append("")
            L.append("> " + (e.get("text", "").replace("\n", "\n> ")))
        else:
            L.append(f"- **skipped / unavailable** — {e.get('reason')}")
            L.append("- _(The verdict above does not depend on the LLM; it is derived entirely "
                     "from the deterministic validators and authoritative sources.)_")

    # Scope
    L.append("")
    L.append("## Scope & honest limits")
    for n in report.notes:
        L.append(f"- {n}")
    L.append("")
    L.append("> ⚠️ **Human-in-the-loop required.** This report flags and grounds; it does not "
             "adjudicate. GRIM/statcheck prove arithmetic, not intent; COI detection favours "
             "recall; authoritative-source checks reflect only what those public APIs return at "
             "run time. Every verdict must be confirmed by a human (and, optionally, a local LLM).")
    return "\n".join(L)


def write_report(report: EvidenceReport, out_dir: str) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = report_to_dict(report)
    json_path = out / "report.json"
    md_path = out / "report.md"
    json_path.write_text(json.dumps(d, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}
