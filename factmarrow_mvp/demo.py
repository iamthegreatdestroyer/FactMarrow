"""Known-answer demonstration + self-check.

Runs the end-to-end pipeline on cases whose correct answer is independently known,
then asserts the pipeline reached it. This is the honest "does it actually work on
a claim whose answer is known" gate.

Cases:
  1. MMR/autism (real document, live PubMed grounding)
     claim: "The MMR vaccine causes autism."
     The study that originated this claim (Wakefield et al., Lancet 1998,
     PMID 9500320) is formally RETRACTED in PubMed. Expected verdict: REFUTED.
     The real abstract is fetched live and run through statcheck/GRIM/COI too.

  2. openFDA drug-approval, both directions (guards against "says false to everything")
     a. "Ivermectin is FDA-approved to treat COVID-19."  -> expected NOT_SUPPORTED
        (no COVID-19 indication appears in any ivermectin label).
     b. "Ibuprofen is indicated for the reduction of fever." -> expected SUPPORTED.

  3. Statistical-validator exercise (clearly-labelled SYNTHETIC fixture — not a real
     study) with arithmetically known answers:
       GRIM: M=5.19, n=28  -> impossible (flagged)
       statcheck: F(1,38)=2.06, p<.05  and  r(48)=.11, p<.01 -> decision errors;
                  t(28)=2.20, p=.003 -> inconsistent
       COI: "funded by Pfizer" + "declare no competing interests" -> undisclosed_contradiction
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from .models import Claim
from .pipeline import run_pipeline
from .sources import pubmed
from .sources.http_cache import HttpCache

SYNTHETIC_STATS_DOC = """[SYNTHETIC ILLUSTRATIVE DOCUMENT — NOT a real study. Used only to exercise the
statistical-rigor and COI validators against arithmetically known answers.]

Methods. Participants (N = 28) rated symptom severity on a 1-7 integer scale.
Results. The treatment group showed higher adherence (M = 5.19, SD = 1.02, n = 28).
A one-way ANOVA indicated a significant effect of study arm, F(1, 38) = 2.06, p < .05.
A follow-up comparison was significant, t(28) = 2.20, p = .003.
The correlation between dose and response was r(48) = .11, p < .01.

Funding. This work was funded by Pfizer.
Competing interests. The authors declare no competing interests.
"""

MMR_PMID = "9500320"  # Wakefield et al., Lancet 1998 (retracted 2010)


def _check(name, ok, detail=""):
    return {"check": name, "pass": bool(ok), "detail": detail}


def run_demo(out_root: str, cache_dir: str, use_llm: bool = False,
             offline: bool = False) -> dict:
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    results = {"cases": [], "checks": []}

    # ---- Case 1: MMR/autism (real doc + live grounding) -------------------
    # Fetch the real abstract so the validators run over a real document.
    cache = HttpCache(cache_dir, offline=offline)
    mmr_doc = ""
    try:
        rec = pubmed.efetch(cache, MMR_PMID)
        mmr_doc = f"{rec.title}\n\n{rec.abstract}".strip()
    except Exception as exc:
        mmr_doc = ""
        results["checks"].append(_check("mmr_fetch_abstract", False, str(exc)))

    mmr_claim = Claim(
        text="The MMR vaccine causes autism.",
        kind="causal", source="user", hints={"pmid": MMR_PMID, "topic": "MMR vaccine autism"},
    )
    rep1, meta1 = run_pipeline(
        [mmr_claim], document_text=mmr_doc or None,
        document_name="Wakefield et al., Lancet 1998 (PMID 9500320) — abstract",
        out_dir=str(out / "case1_mmr"), cache_dir=cache_dir,
        offline=offline, use_llm=use_llm,
    )
    v1 = rep1.claims[0].grounding.verdict if rep1.claims and rep1.claims[0].grounding else "NONE"
    results["cases"].append({"name": "MMR/autism", "verdict": v1, "meta": meta1})
    results["checks"].append(_check("mmr_verdict_REFUTED", v1 == "REFUTED",
                                    f"got {v1}"))

    # ---- Case 2: openFDA both directions ----------------------------------
    iver = Claim(text="Ivermectin is FDA-approved to treat COVID-19.",
                 kind="drug_approval", source="user",
                 hints={"drug": "ivermectin", "condition": "covid-19"})
    ibu = Claim(text="Ibuprofen is indicated for the reduction of fever.",
                kind="drug_approval", source="user",
                hints={"drug": "ibuprofen", "condition": "fever"})
    rep2, meta2 = run_pipeline(
        [iver, ibu], out_dir=str(out / "case2_openfda"), cache_dir=cache_dir,
        offline=offline, use_llm=use_llm,
    )
    v_iver = rep2.claims[0].grounding.verdict
    v_ibu = rep2.claims[1].grounding.verdict
    results["cases"].append({"name": "openFDA ivermectin/COVID", "verdict": v_iver})
    results["cases"].append({"name": "openFDA ibuprofen/fever", "verdict": v_ibu})
    results["checks"].append(_check("ivermectin_covid_NOT_SUPPORTED",
                                    v_iver == "NOT_SUPPORTED", f"got {v_iver}"))
    results["checks"].append(_check("ibuprofen_fever_SUPPORTED",
                                    v_ibu == "SUPPORTED", f"got {v_ibu}"))

    # ---- Case 3: statistical validators (synthetic, known answers) --------
    rep3, meta3 = run_pipeline(
        [], document_text=SYNTHETIC_STATS_DOC,
        document_name="SYNTHETIC statistical fixture (known answers)",
        out_dir=str(out / "case3_stats"), cache_dir=cache_dir,
        offline=True,  # no claims to ground; stays fully offline
        grim_inputs=[("5.19", 28, 1)],
    )
    sc = rep3.statcheck or {}
    grimres = rep3.grim or []
    coi = rep3.coi or {}
    results["cases"].append({"name": "synthetic stats", "statcheck": {
        "n_tests": sc.get("n_tests"), "n_inconsistent": sc.get("n_inconsistent"),
        "n_decision_errors": sc.get("n_decision_errors")}})
    results["checks"].append(_check("statcheck_found_3_tests", sc.get("n_tests") == 3,
                                    f"n_tests={sc.get('n_tests')}"))
    results["checks"].append(_check("statcheck_2_decision_errors",
                                    sc.get("n_decision_errors") == 2,
                                    f"n_decision_errors={sc.get('n_decision_errors')}"))
    grim_flagged = any(g["applicable"] and g["consistent"] is False for g in grimres)
    results["checks"].append(_check("grim_flagged_impossible_mean", grim_flagged,
                                    f"grim={[ (g['reported_mean'], g['consistent']) for g in grimres]}"))
    coi_kinds = {f["kind"] for f in coi.get("flags", [])}
    results["checks"].append(_check("coi_undisclosed_contradiction",
                                    "undisclosed_contradiction" in coi_kinds,
                                    f"risk={coi.get('risk')}, kinds={sorted(coi_kinds)}"))

    results["passed"] = sum(1 for c in results["checks"] if c["pass"])
    results["total"] = len(results["checks"])
    results["all_pass"] = results["passed"] == results["total"]
    return results
