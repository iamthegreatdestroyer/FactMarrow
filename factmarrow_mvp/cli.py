"""Command-line entrypoint for the FactMarrow MVP.

Examples:
  # Ground a single claim against authoritative sources
  python -m factmarrow_mvp --claim "Ivermectin is FDA-approved to treat COVID-19." \
        --drug ivermectin --condition covid-19 --out runs/iver

  # A causal/literature claim anchored on an index study
  python -m factmarrow_mvp --claim "The MMR vaccine causes autism." \
        --pmid 9500320 --topic "MMR vaccine autism" --out runs/mmr

  # Run a document through the statistical + COI validators and ground a claim
  python -m factmarrow_mvp --claim "..." --document path/to/doc.txt --out runs/doc

  # Known-answer self-check (the honest "does it work" gate)
  python -m factmarrow_mvp --demo --out runs/demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import Claim
from .pipeline import run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="factmarrow_mvp", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--claim", help="the public-health claim to check")
    p.add_argument("--document", help="path to a document (.txt) to run validators over")
    p.add_argument("--pmid", help="index-study PMID for a causal/literature claim")
    p.add_argument("--topic", help="topic string for the literature search (defaults to the claim)")
    p.add_argument("--drug", help="drug name (for a drug-approval claim)")
    p.add_argument("--condition", help="claimed indication/condition (for a drug-approval claim)")
    p.add_argument("--out", help="output run directory")
    p.add_argument("--cache", help="HTTP cache directory (defaults beside --out)")
    p.add_argument("--use-llm", action="store_true",
                   help="attempt optional local-LLM enrichment (gateway :8000)")
    p.add_argument("--llm-timeout", type=float, default=None,
                   help="seconds to wait on the local gateway before skipping (default 180)")
    p.add_argument("--offline", action="store_true",
                   help="use only cached API responses (no network)")
    p.add_argument("--demo", action="store_true", help="run the known-answer self-check")
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)

    if args.demo:
        from .demo import run_demo
        out = args.out or "factmarrow_runs/demo"
        cache = args.cache or str(Path(out) / "_cache")
        res = run_demo(out, cache, use_llm=args.use_llm, offline=args.offline)
        print("\n=== FactMarrow MVP — known-answer self-check ===")
        for c in res["cases"]:
            print(f"  case: {c}")
        print("  ---")
        for chk in res["checks"]:
            mark = "PASS" if chk["pass"] else "FAIL"
            print(f"  [{mark}] {chk['check']}  {('' if chk['pass'] else '-> ' + chk['detail'])}")
        print(f"\n  {res['passed']}/{res['total']} checks passed; "
              f"all_pass={res['all_pass']}")
        print(f"  reports under: {out}")
        return 0 if res["all_pass"] else 2

    if not args.claim:
        print("error: provide --claim ... or --demo", file=sys.stderr)
        return 1

    document_text = None
    document_name = None
    if args.document:
        document_text = Path(args.document).read_text(encoding="utf-8", errors="replace")
        document_name = args.document

    hints = {}
    kind = "unknown"
    if args.pmid:
        hints["pmid"] = args.pmid
        kind = "causal"
    if args.topic:
        hints["topic"] = args.topic
    if args.drug:
        hints["drug"] = args.drug
        kind = "drug_approval"
    if args.condition:
        hints["condition"] = args.condition

    claim = Claim(text=args.claim, kind=kind, source="user", hints=hints)
    report, meta = run_pipeline(
        [claim], document_text=document_text, document_name=document_name,
        out_dir=args.out, cache_dir=args.cache,
        offline=args.offline, use_llm=args.use_llm, llm_timeout=args.llm_timeout,
    )
    g = report.claims[0].grounding
    print(f"\nVerdict: {g.verdict}  (status={g.verification_status}, confidence={g.confidence_band})")
    print(f"Basis: {g.basis}")
    print(f"\nReport: {meta['paths']['markdown']}")
    print(f"JSON:   {meta['paths']['json']}")
    print(f"Cache:  live_calls={meta['cache']['live_calls']} hits={meta['cache']['cache_hits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
