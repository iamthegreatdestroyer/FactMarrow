"""FactMarrow MVP — a minimal, runnable, local-first public-health claim fact-checker.

This package is a SCOPED, end-to-end slice of the larger FactMarrow design
(see FACTMARROW_README.md and the 2025 design doc). It takes a public-health
claim (and optionally a document), runs deterministic statistical-rigor checks
(GRIM + statcheck) and a conflict-of-interest pass over the document, grounds the
claim against FREE PUBLIC government APIs (PubMed E-utilities, openFDA,
ClinicalTrials.gov v2), and emits an evidence report with a grounded verdict.

Design commitments (owner's rules):
  * LOCAL MODELS ONLY for any LLM step — the Ryzanstein gateway at :8000. The LLM
    is OPTIONAL enrichment; the verdict is fully determined by deterministic
    validators + authoritative sources, so a saturated/absent gateway never
    changes the answer. NO OpenAI / no paid LLM API, ever.
  * The statistical validators are pure-stdlib and independently testable against
    known answers (canonical GRIM/statcheck cases + a scipy cross-check in tests).
  * Every conclusion carries its provenance; nothing is asserted that was not
    measured. A human review is always required (human-in-the-loop by design).
"""

__version__ = "0.1.0-mvp"
