"""Metrics for the loan decision: ROC-AUC, PR-AUC, MCC, calibration (Brier/ECE) and the money-based approval rule."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, matthews_corrcoef, r2_score, roc_auc_score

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


def quartile_labels(series: pd.Series, n: int = 4) -> np.ndarray:
    """Quantile-bin a numeric column into n human-readable range labels (e.g. '32,000-48,000'),
    positionally aligned with the input series - the grouping key behind every segment report below."""
    s = pd.to_numeric(series, errors="coerce")
    cats = pd.qcut(s, min(n, s.nunique()), duplicates="drop")
    return np.array([f"{iv.left:,.0f}-{iv.right:,.0f}" if pd.notna(iv) else None for iv in cats], dtype=object)


def _segment_sort_key(label: str):
    """Sort '15,041-55,427' style range labels by their numeric lower bound, not alphabetically
    (plain string sort would put '124,...' before '15,...')."""
    try:
        return float(str(label).split("-")[0].replace(",", ""))
    except ValueError:
        return label


def segment_report(y, p, thr: float, group_labels, econ: pd.DataFrame | None = None, min_n: int = 20) -> list[dict]:
    """Classification performance (ROC-AUC, MCC, approval rate, business value) computed separately
    within each segment. A model can look fine overall and still be quietly worse for one income
    band or loan-size band - this is how that gets caught instead of averaged away."""
    y = np.asarray(y)
    group_labels = np.asarray(group_labels, dtype=object)
    out = []
    for g in sorted({x for x in group_labels if x is not None}, key=_segment_sort_key):
        m = group_labels == g
        if m.sum() < min_n:
            continue
        yg, pg = y[m], np.asarray(p)[m]
        row = {"segment": str(g), "n": int(m.sum()), "default_rate": round(float(yg.mean()), 4),
              "approval_rate": round(float((pg < thr).mean()), 4)}
        two_classes = len(np.unique(yg)) > 1
        row["roc_auc"] = round(float(roc_auc_score(yg, pg)), 4) if two_classes else None
        row["mcc"] = round(float(matthews_corrcoef(yg, pg >= thr)), 4) if two_classes else None
        if econ is not None:
            row["value_rs_cr"] = round(net_value(yg, pg < thr, econ[m]) / 1e7, 3)
        out.append(row)
    return out


def regression_segment_report(y, p, lo, hi, group_labels, min_n: int = 20) -> list[dict]:
    """RMSE, R2 and interval coverage computed separately within each segment - the regression
    analogue of segment_report, so an interval that's well-calibrated overall can still be checked
    for whether it quietly over- or under-covers one age band or BMI band."""
    y, p, lo, hi = np.asarray(y, float), np.asarray(p, float), np.asarray(lo, float), np.asarray(hi, float)
    group_labels = np.asarray(group_labels, dtype=object)
    out = []
    for g in sorted({x for x in group_labels if x is not None}, key=_segment_sort_key):
        m = group_labels == g
        if m.sum() < min_n:
            continue
        yg, pg = y[m], p[m]
        out.append({"segment": str(g), "n": int(m.sum()),
                    "rmse": round(float(np.sqrt(np.mean((yg - pg) ** 2))), 0),
                    "r2": round(float(r2_score(yg, pg)), 3) if m.sum() > 1 else None,
                    "interval_coverage": round(float(((yg >= lo[m]) & (yg <= hi[m])).mean()), 4)})
    return out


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
