"""Real-label performance monitoring: the deployed champion's performance against actual matured
outcomes, month by month - the complement to data-drift monitoring (that watches the inputs; this
watches whether the model's own calls are still holding up once the truth is known).

Factored out of lia.api so the same computation can run both inside the API process (cached per
request, see /monitor/performance-trend/{kind}) and standalone from the scheduler, which has no
FastAPI app state and needs to decide, on its own, whether the latest matured month looks bad enough
to raise an alert (see check_real_label_degradation, called from lia.scheduler)."""
from __future__ import annotations

import numpy as np

from . import config
from .etl import load_clean
from .features import build_insurance_features, build_loan_features


def performance_trend(kind: str, model, meta: dict) -> dict:
    from sklearn.metrics import matthews_corrcoef, r2_score, roc_auc_score

    trained_through = meta["train_window"][1] if meta.get("train_window") else None
    rows = []
    if kind == "loan":
        df = build_loan_features(load_clean("loan"))
        df["month"] = df["application_date"].dt.to_period("M").astype(str)
        thr = meta["threshold"]
        for m, g in df.groupby("month"):
            rec = {"month": m, "n": int(len(g))}
            lab = g[g["default_flag"].notna()]
            rec["matured"] = int(len(lab))
            if len(lab) >= 30:
                y = lab["default_flag"].astype(int).values
                p = model.predict_proba(lab)
                rec["auc"] = round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None
                rec["mcc"] = round(float(matthews_corrcoef(y, p >= thr)), 4)
                rec["observed_default_rate"] = round(float(y.mean()), 4)
            rows.append(rec)
        out = {"metric": "auc", "metric_label": "ROC-AUC", "secondary": "mcc", "secondary_label": "MCC @ deployed threshold",
               "baseline": round(meta["metrics"]["test"]["roc_auc"], 4), "higher_is_better": True,
               "trained_through": trained_through, "months": rows}
    else:
        df = build_insurance_features(load_clean("insurance"))
        df = df[df["plan_type"] == "Health"]
        df["month"] = df["application_date"].dt.to_period("M").astype(str)
        for m, g in df.groupby("month"):
            rec = {"month": m, "n": int(len(g))}
            if len(g) >= 30:
                y = g["annual_premium_inr"].values
                p = model.predict(g)
                rec["rmse"] = round(float(np.sqrt(np.mean((p - y) ** 2))), 0)
                rec["r2"] = round(float(r2_score(y, p)), 4)
            rows.append(rec)
        out = {"metric": "rmse", "metric_label": "RMSE (Rs)", "secondary": "r2", "secondary_label": "R\u00b2",
               "baseline": round(meta["metrics"]["test"]["rmse"], 0), "higher_is_better": False,
               "trained_through": trained_through, "months": rows}
    return out


def check_real_label_degradation(kind: str) -> dict:
    """Standalone check (no API process required): load the current champion, compute its real-label
    trend, and raise an alert if the most recent fully-matured month has drifted past the degradation
    bar versus the metric the model was trained to hit. Called from the scheduler on every drift tick,
    independent of the monthly retrain cadence, so a real performance drop is caught promptly even
    when no retrain is due yet."""
    from . import alerts, registry

    art = registry.load_champion(kind)
    model, meta = art["model"], art["meta"]
    trend = performance_trend(kind, model, meta)
    metric, baseline, higher_is_better = trend["metric"], trend["baseline"], trend["higher_is_better"]
    matured_months = [m for m in trend["months"] if m.get(metric) is not None]
    if not matured_months:
        return {"kind": kind, "status": "insufficient_data"}
    latest = matured_months[-1]
    value = latest[metric]
    if higher_is_better:
        degraded = value < baseline - config.PERF_DEGRADATION_ABS[kind]
        gap = round(baseline - value, 4)
    else:
        degraded = value > baseline * (1 + config.PERF_DEGRADATION_PCT[kind])
        gap = round((value / baseline - 1) * 100, 1)
    if degraded:
        alerts.raise_alert(
            "real_label_monitoring", "critical", kind=kind,
            message=(f"{kind} champion's real-label {trend['metric_label']} for {latest['month']} is "
                     f"{value} vs a training baseline of {baseline} (gap {gap}) - realized performance "
                     f"has degraded past the alert bar"),
            payload={"month": latest["month"], "metric": metric, "value": value, "baseline": baseline, "gap": gap})
        return {"kind": kind, "status": "degraded", "month": latest["month"], "value": value, "baseline": baseline}
    return {"kind": kind, "status": "ok", "month": latest["month"], "value": value, "baseline": baseline}
