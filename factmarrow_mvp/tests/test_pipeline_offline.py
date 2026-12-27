"""End-to-end pipeline over the synthetic statistics document, fully offline (no
network, no claims to ground). Exercises statcheck + GRIM + COI + report writing
and asserts the arithmetically-known answers."""
import json
from pathlib import Path

from factmarrow_mvp.demo import SYNTHETIC_STATS_DOC
from factmarrow_mvp.pipeline import run_pipeline


def test_synthetic_doc_end_to_end(tmp_path):
    report, meta = run_pipeline(
        claims=[],
        document_text=SYNTHETIC_STATS_DOC,
        document_name="synthetic fixture",
        out_dir=str(tmp_path / "run"),
        cache_dir=str(tmp_path / "cache"),
        grim_inputs=[("5.19", 28, 1)],
        offline=True,
    )

    sc = report.statcheck
    assert sc["n_tests"] == 3
    assert sc["n_decision_errors"] == 2   # F(1,38) and r(48)
    assert sc["n_inconsistent"] == 3

    assert report.grim and any(
        g["applicable"] and g["consistent"] is False for g in report.grim
    )

    assert report.coi["risk"] == "high"
    kinds = {f["kind"] for f in report.coi["flags"]}
    assert "undisclosed_contradiction" in kinds

    # No network calls happened.
    assert meta["cache"]["live_calls"] == 0

    # Report artifacts exist and are non-trivial.
    md = Path(meta["paths"]["markdown"]).read_text(encoding="utf-8")
    js = json.loads(Path(meta["paths"]["json"]).read_text(encoding="utf-8"))
    assert "Evidence Report" in md
    assert "DECISION ERROR" in md or "decision error" in md.lower()
    assert js["requires_human_review"] is True
