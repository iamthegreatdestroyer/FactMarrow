"""statcheck known-answer cases. Recomputed p-values are deterministic, so each
consistency / decision-error verdict is a fixed, checkable fact."""
from factmarrow_mvp.validators.statcheck import check_text


def _only(text):
    rep = check_text(text)
    assert rep.n_tests == 1, f"expected 1 test, got {rep.n_tests}: {text!r}"
    return rep.items[0]


def test_t_inconsistent_not_decision_error():
    # t(28)=2.20 -> p~.036; reported .003 -> inconsistent, but both significant.
    it = _only("A follow-up comparison, t(28) = 2.20, p = .003, was observed.")
    assert it.computed_p > 0.02 and it.computed_p < 0.05
    assert it.consistent is False
    assert it.decision_error is False


def test_t_consistent_after_rounding():
    # t(28)=2.20 -> p~.036 rounds to .04 at 2 dp.
    it = _only("t(28) = 2.20, p = .04")
    assert it.consistent is True
    assert it.decision_error is False


def test_f_decision_error():
    # F(1,100)=2.00 -> p~.16; reported p<.05 claims significance -> flips.
    it = _only("F(1, 100) = 2.00, p < .05")
    assert it.computed_p > 0.05
    assert it.decision_error is True
    assert it.consistent is False


def test_r_decision_error():
    # r(48)=.11 -> p~.45; reported p<.01 -> flips.
    it = _only("r(48) = .11, p < .01")
    assert it.computed_p > 0.05
    assert it.decision_error is True


def test_chi2_decision_error():
    it = _only("chi2(1) = 2.00, p < .05")
    assert it.computed_p > 0.05
    assert it.decision_error is True


def test_z_decision_error():
    it = _only("z = 1.50, p < .05")
    assert it.computed_p > 0.05
    assert it.decision_error is True


def test_consistent_significant():
    # t(30)=3.00 -> p~.0054; reported p<.05 -> consistent, significant, no error.
    it = _only("t(30) = 3.00, p < .05")
    assert it.computed_p < 0.05
    assert it.consistent is True
    assert it.decision_error is False


def test_multiple_tests_counts():
    text = ("Results: F(1, 100) = 2.00, p < .05. Also t(28) = 2.20, p = .003, "
            "and r(48) = .11, p < .01.")
    rep = check_text(text)
    assert rep.n_tests == 3
    assert rep.n_decision_errors == 2   # F and r
    assert rep.n_inconsistent == 3


def test_no_false_positive_on_plain_text():
    rep = check_text("The patients recovered fully and no adverse events occurred.")
    assert rep.n_tests == 0
