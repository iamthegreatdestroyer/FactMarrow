"""GRIM known-answer cases. Each answer is pure arithmetic and independently
verifiable: a mean is achievable iff it equals round(k / (n*items), decimals) for
some integer k."""
from factmarrow_mvp.validators.grim import grim_test


def test_impossible_mean_flagged():
    # 5.19 * 28 = 145.32; neighbours 145/28=5.179->5.18, 146/28=5.214->5.21.
    r = grim_test("5.19", 28)
    assert r.applicable is True
    assert r.consistent is False
    assert r.flagged is True


def test_possible_mean_ok():
    r = grim_test("5.18", 28)          # 145/28 = 5.1786 -> 5.18
    assert r.consistent is True
    assert r.flagged is False


def test_small_n_possible():
    r = grim_test("3.33", 3)           # 10/3 = 3.3333 -> 3.33
    assert r.consistent is True


def test_small_n_impossible():
    r = grim_test("3.30", 3)           # 9.9 not integer; 9->3.00, 10->3.33
    assert r.consistent is False
    assert r.flagged is True


def test_no_decimals_not_applicable():
    r = grim_test("5", 28)
    assert r.applicable is False
    assert r.consistent is None


def test_large_n_no_power_but_consistent():
    r = grim_test("3.33", 500)         # granularity 500 >= 100 -> no power
    assert r.applicable is True
    assert r.consistent is True
    assert "no power" in r.detail


def test_items_scale_granularity():
    # mean of two 1-7 items over n=10 -> granularity 20. 3.35 = 67/20 -> achievable.
    r = grim_test("3.35", 10, items=2)
    assert r.consistent is True
