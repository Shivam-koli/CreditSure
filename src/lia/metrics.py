"""Metrics for the loan decision: ROC-AUC, PR-AUC, MCC, calibration (Brier/ECE) and the money-based approval rule."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef, roc_auc_score

from . import config

GRID = np.round(np.arange(0.03, 0.80, 0.005), 3)


def best_mcc(y, p):
    scores = [matthews_corrcoef(y, p >= t) for t in GRID]
    i = int(np.argmax(scores))
    return float(scores[i]), float(GRID[i])


def economics(df: pd.DataFrame, recovery_ratio: float) -> pd.DataFrame:
    """Per-loan money at stake. margin = net interest earned if the loan is repaid;
    loss = exposure written off if it defaults (net of recoveries)."""
    amt = pd.to_numeric(df["loan_amount_inr"], errors="coerce")
    rate = pd.to_numeric(df["interest_rate_pct"], errors="coerce").fillna(12.0)
    years = (pd.to_numeric(df["tenure_months"], errors="coerce").fillna(48.0)) / 12
    margin = amt * (rate - config.COST_OF_FUNDS_PCT).clip(lower=1.0) / 100 * years * config.MARGIN_LIFE_FACTOR
    loss = amt * max(config.EAD_FACTOR - recovery_ratio, config.MIN_LOSS_FACTOR)
    return pd.DataFrame({"margin": margin.values, "loss": loss.values}, index=df.index)


def breakeven_pd(econ: pd.DataFrame) -> np.ndarray:
    """Approve while PD < margin / (margin + loss): the profit-neutral default probability of that loan."""
    return (econ["margin"] / (econ["margin"] + econ["loss"])).values


def net_value(y, approve, econ) -> float:
    y = np.asarray(y)
    approve = np.asarray(approve, bool)
    gain = (1 - y) * econ["margin"].values - y * econ["loss"].values
    return float((gain * approve).sum())


def best_global_threshold(y, p, econ):
    vals = [net_value(y, p < t, econ) for t in GRID]
    i = int(np.argmax(vals))
    return float(GRID[i]), float(vals[i])


def ece(y, p, n_bins: int = 10) -> float:
    """Expected Calibration Error: bin predictions by predicted probability, weight each bin's
    |observed rate - mean predicted probability| by its share of the sample. Lower is better;
    0 would mean every bin's predicted probability exactly matches what actually happened."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        total += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(total)


def reliability_bins(y, p, n_bins: int = 10) -> list[dict]:
    """Per-bin mean predicted probability, observed rate and sample count - the data behind a
    reliability diagram. A well-calibrated model has observed approx== predicted in every bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        out.append({'bin_mid': round(float((edges[b] + edges[b + 1]) / 2), 3),
                    'predicted': round(float(p[m].mean()), 4),
                    'observed': round(float(y[m].mean()), 4), 'n': int(m.sum())})
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (default 95% confidence). A single
    empirical coverage number (e.g. 80.3%) can't say whether an interval is really calibrated
    or whether that's just sampling noise on a finite test set - this gives the range the true
    coverage plausibly sits in, so a nominal 80% target can be checked against it properly."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    half = (z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def evaluate(y, p, econ, global_thr: float | None = None) -> dict:
    y = np.asarray(y)
    mcc, mcc_thr = best_mcc(y, p)
    out = {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)), "ece": ece(y, p), "mcc_best": mcc, "mcc_threshold": mcc_thr,
        "value_approve_all": net_value(y, np.ones(len(y), bool), econ),
        "value_breakeven_rule": net_value(y, p < breakeven_pd(econ), econ),
    }
    if global_thr is not None:
        out["value_global_threshold"] = net_value(y, p < global_thr, econ)
        out["mcc_at_global_threshold"] = float(matthews_corrcoef(y, p >= global_thr))
        out["approval_rate_global"] = float((p < global_thr).mean())
    out["approval_rate_breakeven"] = float((p < breakeven_pd(econ)).mean())
    return out
