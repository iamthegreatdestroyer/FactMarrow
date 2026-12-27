"""COI detection known-answer cases (recall-first; every flag carries its span)."""
from factmarrow_mvp.validators.coi import detect_coi


def test_undisclosed_contradiction():
    r = detect_coi("Funding. This work was funded by Pfizer. "
                   "Competing interests. The authors declare no competing interests.")
    kinds = {f.kind for f in r.flags}
    assert "undisclosed_contradiction" in kinds
    assert "funding_industry" in kinds
    assert r.declares_none is True
    assert r.risk == "high"


def test_clean_declaration_no_flags():
    r = detect_coi("This study received no external funding and the authors report "
                   "no conflicts of interest.")
    assert r.declares_none is True
    assert r.risk == "none-detected"
    assert r.flags == []


def test_litigation_tie():
    r = detect_coi("Dr. Smith served as a paid expert witness in litigation "
                   "concerning the product.")
    kinds = {f.kind for f in r.flags}
    assert "litigation_tie" in kinds
    assert r.risk == "high"


def test_financial_tie_detected():
    r = detect_coi("Author X holds stock in the sponsoring company and received honoraria.")
    kinds = {f.kind for f in r.flags}
    assert "financial_tie" in kinds


def test_empty_text():
    r = detect_coi("")
    assert r.flags == []
    assert r.risk == "none-detected"
