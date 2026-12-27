# FactMarrow MVP — a runnable, local-first public-health claim fact-checker

A **scoped, end-to-end slice** of the larger FactMarrow design. It takes a
public-health **claim** (and, optionally, a document), runs **deterministic
statistical-rigor checks** (GRIM + statcheck) and a **conflict-of-interest pass**
over the document, **grounds the claim against free public government APIs**
(PubMed E-utilities, openFDA, ClinicalTrials.gov v2), and emits an **evidence
report** (Markdown + JSON) with a **grounded verdict** that always requires human
review.

This is the MVP the owner framed in 2025: *depth over breadth* — a few claims,
analysed rigorously, every conclusion grounded and human-reviewed. It is **not**
the full 6-agent system; it is the minimal slice that actually runs and produces
correct verdicts on claims whose answers are known.

> Package lives at `factmarrow_mvp/`. It is self-contained (stdlib only at runtime;
> optional `scipy` is used *only* by the test suite as an independent oracle).

---

## What it does (and what it does not)

| Capability | Status | Notes |
|---|---|---|
| GRIM test (impossible means) | ✅ implemented, tested | pure arithmetic; provably correct |
| statcheck (recompute p-values) | ✅ implemented, tested | t / F / χ² / r / z; stdlib p-value engine; cross-checked vs scipy |
| Conflict-of-interest pass | ✅ implemented, tested | rule-based, recall-first; flags "declared none" ⟂ detected tie |
| PubMed grounding (retraction + literature) | ✅ implemented, live | detects "Retracted Publication"; surfaces related studies |
| openFDA grounding (label indications) | ✅ implemented, live | both directions (SUPPORTED / NOT_SUPPORTED) |
| ClinicalTrials.gov context | ✅ implemented, live | registered-trial count/status as context |
| Local-LLM enrichment (gateway :8000) | ✅ optional, graceful | claim extraction + synthesis; **never changes a verdict** |
| Evidence report (MD + JSON) | ✅ implemented | every claim cites its sources; human review required |
| Image forensics (SILA/Proofig), SPRITE, Benford, vector store, 6-agent Cagent, web UI | ❌ not in this MVP | design-doc scope; see "Next steps" |

**The verdict is 100% deterministic** — derived from the authoritative-source checks
and the statistical validators. The local LLM is optional enrichment attempted under
a timeout and **skipped gracefully** if the gateway is slow/absent (it currently is),
so the answer is reproducible and never depends on an LLM.

### Honest limits
- **statcheck** recognises ~APA-format, two-sided NHST results only (≈60% recall in
  the literature); one-sided/corrected p-values can misflag. It proves *arithmetic*,
  not intent.
- **GRIM** applies to means of integer data and loses power for large *n*.
- **COI** detection is a small, non-exhaustive seed; *absence of a flag is not a clean
  bill of health.*
- **Grounding** reflects only what the public APIs return at run time; openFDA shows
  *labeling*, not approval-letter history. Verdicts are evidence-grounded signals for
  a human, not adjudications.

---

## Install & run

No install needed at runtime (stdlib only). On a host that can reach the public APIs:

```bash
# Single claim, grounded against authoritative sources
python -m factmarrow_mvp --claim "Ivermectin is FDA-approved to treat COVID-19." \
      --drug ivermectin --condition covid-19 --out runs/iver

# Causal/literature claim anchored on an index study (retraction-aware)
python -m factmarrow_mvp --claim "The MMR vaccine causes autism." \
      --pmid 9500320 --topic "MMR vaccine autism" --out runs/mmr

# Run a document through the statistical + COI validators, and ground a claim
python -m factmarrow_mvp --claim "<claim>" --document path/to/doc.txt --out runs/doc

# Optional local-LLM enrichment (local gateway only; safe to leave off)
python -m factmarrow_mvp --claim "<claim>" --use-llm --llm-timeout 60 --out runs/x

# Known-answer self-check (the honest "does it work" gate)
python -m factmarrow_mvp --demo --out runs/demo
```

### Tests
```bash
python -m pytest factmarrow_mvp/tests -q      # 32 tests; scipy cross-check + offline replay
```

### Local-LLM configuration (local only, by policy)
- `FACTMARROW_GATEWAY_URL` (default `http://localhost:8000/v1`) — must resolve to a
  loopback/private address; public hosts are **refused** (no paid API is reachable).
- `FACTMARROW_MODEL` (default `granite4:7b-a1b-h`), `FACTMARROW_LLM_TIMEOUT` (default 180s).
- The client asserts the response echoes the requested model (guards gateway
  model-substitution). No API keys anywhere.

---

## Verified known-answer results (2026-12-27, live on sigma-box)

`--demo` self-check: **7/7 pass**, `pytest`: **32/32 pass**.

| Case | Source | Verdict | Known answer |
|---|---|---|---|
| "MMR vaccine causes autism" (PMID 9500320) | PubMed | **REFUTED** (high) | index study is retracted ✓ |
| "Ivermectin FDA-approved for COVID-19" | openFDA | **NOT_SUPPORTED** (high) | no COVID indication on any label ✓ |
| "Ibuprofen indicated for fever" | openFDA | **SUPPORTED** (high) | label lists fever ✓ |
| Synthetic stats fixture | GRIM/statcheck/COI | 3 tests, 2 decision errors, impossible mean, undisclosed COI | arithmetic ✓ |

The MMR report correctly cites the real retracted Wakefield paper plus real
contradicting studies (e.g. Hviid 2019 *Annals* PMID 30831578; JAMA 2015 PMID
25898051; BMJ "fraudulent" PMID 21209060).

---

## How this maps to the full design

| 2025 design layer / agent | MVP module |
|---|---|
| Fact Extractor | explicit claim + optional LLM extraction (`pipeline._llm_extract_claims`) |
| Statistical validation agent | `validators/{grim,statcheck,stats_engine}.py` |
| COI detection agent | `validators/coi.py` |
| Verification specialist | `grounding.py` + `sources/{pubmed,openfda,ctgov}.py` |
| Report writer | `report.py` (Markdown + JSON) |
| Quality reviewer / HITL | `requires_human_review=True` on every report |
| MCP "authoritative sources" | the free public gov APIs, called directly (stdlib) |

It can later be wired behind `src/agents/orchestrator.py` (its vocabulary —
`supported/contradicted/uncertain/unverifiable` — is reused here). Note the existing
orchestrator is currently a **mock** (`_mock_api_call` returns canned JSON); this MVP
is the first part of FactMarrow that does real work end to end.

## Next steps (not built here)
- Additional validators: GRIMMER, SPRITE, Benford's-law digit analysis.
- Image forensics (SILA/copy-move) — needs real figures + GPU.
- A persistent store (fleet **Qdrant**, not the dead sigma-harvest ChromaDB bridge).
- Richer claim extraction + a review UI; wire into the orchestrator's agent roles.
