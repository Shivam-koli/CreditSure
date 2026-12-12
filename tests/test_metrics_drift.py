import numpy as np
import pandas as pd

from lia.drift import drift_report, psi_categorical, psi_numeric
from lia.metrics import breakeven_pd, ece, economics, net_value, reliability_bins, wilson_ci


def test_psi_stable_vs_shifted():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi_numeric(a, pd.Series(rng.normal(0, 1, 5000))) < 0.02
    assert psi_numeric(a, pd.Series(rng.normal(0.8, 1, 5000))) > 0.25
    assert psi_categorical(pd.Series(["a"] * 70 + ["b"] * 30), pd.Series(["a"] * 30 + ["b"] * 70)) > 0.25


def test_drift_report_flags_alert():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000), "c": rng.choice(["u", "v"], 2000)})
    cur = pd.DataFrame({"x": rng.normal(1.0, 1, 2000), "c": rng.choice(["u", "v"], 2000)})
    rep = drift_report(ref, cur, ["x"], ["c"])
    assert rep["overall"] == "alert" and rep["top_drifting"][0] == "x"


def test_money_rule_matches_breakeven():
    df = pd.DataFrame({"loan_amount_inr": [100000.0], "interest_rate_pct": [13.5], "tenure_months": [36]})
    e = economics(df, recovery_ratio=0.25)
    be = breakeven_pd(e)[0]
    # at exactly the break-even PD the expected value of approving is zero
    assert abs((1 - be) * e["margin"].iloc[0] - be * e["loss"].iloc[0]) < 1e-6
    assert net_value([0], [True], e) > 0 and net_value([1], [True], e) < 0 and net_value([1], [False], e) == 0


def test_ece_zero_when_perfectly_calibrated():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)  # outcome drawn exactly from the stated probability
    assert ece(y, p) < 0.02


def test_ece_high_when_overconfident():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 5000)
    p_bad = np.where(y == 1, 0.95, 0.05)          # claims near-certainty but is wrong half the time
    y_noisy = rng.integers(0, 2, 5000)
    assert ece(y_noisy, p_bad) > 0.3


def test_reliability_bins_cover_sample_and_sum_to_n():
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 500)
    y = (rng.uniform(0, 1, 500) < p).astype(int)
    bins = reliability_bins(y, p, n_bins=10)
    assert sum(b["n"] for b in bins) == 500
    assert all(0 <= b["predicted"] <= 1 and 0 <= b["observed"] <= 1 for b in bins)


def test_wilson_ci_contains_true_rate_and_is_native_float():
    lo, hi = wilson_ci(400, 500)   # 80% observed on n=500
    assert isinstance(lo, float) and isinstance(hi, float)
    assert lo < 0.80 < hi
    assert wilson_ci(0, 0) == (0.0, 0.0)
