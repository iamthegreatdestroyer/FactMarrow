"""Offline replay of the live grounded verdicts against captured API fixtures.

These exercise the REAL grounding logic (retraction detection, label-indication
matching) with no network, by replaying the exact public-API responses captured
during a live run (``fixtures/_cache``). This makes the grounded known-answers
reproducible and guards the grounding routines against regressions.

If the fixture cache is absent the tests skip (never a false pass). To (re)capture:
    python -m factmarrow_mvp --demo --out demo_out
    cp -r demo_out/_cache factmarrow_mvp/tests/fixtures/_cache
"""
from pathlib import Path

import pytest

from factmarrow_mvp import grounding
from factmarrow_mvp.models import Claim
from factmarrow_mvp.sources.http_cache import HttpCache

FIX = Path(__file__).parent / "fixtures" / "_cache"
pytestmark = pytest.mark.skipif(not FIX.exists(), reason="no fixture cache captured")


def _cache():
    return HttpCache(str(FIX), offline=True)


def test_mmr_refuted_offline():
    g = grounding.ground_claim(_cache(), Claim(
        "The MMR vaccine causes autism.", kind="causal",
        hints={"pmid": "9500320", "topic": "MMR vaccine autism"}))
    assert g.verdict == "REFUTED"
    assert g.verification_status == "contradicted"
    assert g.confidence_band == "high"
    # the real retracted index study must be cited as contradicting evidence
    assert any(e.identifier == "9500320" and e.stance == "contradicts" for e in g.evidence)


def test_ivermectin_covid_not_supported_offline():
    g = grounding.ground_claim(_cache(), Claim(
        "Ivermectin is FDA-approved to treat COVID-19.", kind="drug_approval",
        hints={"drug": "ivermectin", "condition": "covid-19"}))
    assert g.verdict == "NOT_SUPPORTED"
    assert g.confidence_band == "high"
    assert any(e.source == "openFDA" for e in g.evidence)


def test_ibuprofen_fever_supported_offline():
    g = grounding.ground_claim(_cache(), Claim(
        "Ibuprofen is indicated for the reduction of fever.", kind="drug_approval",
        hints={"drug": "ibuprofen", "condition": "fever"}))
    assert g.verdict == "SUPPORTED"
    assert any(e.stance == "supports" and e.source == "openFDA" for e in g.evidence)
