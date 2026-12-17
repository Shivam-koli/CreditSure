"""Data contract validation: declarative checks run on cleaned data before it is allowed to reach
training or the feature store. `lia.cleaning` repairs what it safely can (parses money strings,
nulls out impossible values, rebuilds BMI, ...); this module is the gate that confirms the contract
actually holds afterwards and fails loudly if it does not - the same "clean, then validate the
contract" pattern used ahead of training in production feature pipelines. Kept dependency-free
(plain pandas, no schema library) on purpose: the rules below are small, fully custom to this one
pipeline, and not worth a new dependency for.

Run directly:  python -m lia.validation           (validates whatever is in data/processed/)
Called automatically by `lia.etl.run_etl()` after each dataset is cleaned.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import config, mappings as M


def _report_path():
    return config.REPORTS / "validation_latest.json"  # resolved live, not cached


class DataValidationError(RuntimeError):
    """Raised when a *critical* data-contract check fails. Halts the ETL run on purpose: training on
    data that fails its own contract is worse than failing loudly before any model ever sees it."""


@dataclass
class Check:
    name: str
    critical: bool
    fn: Callable[[pd.DataFrame], tuple[bool, str]]
    passed: bool = field(default=False, init=False)
    detail: str = field(default="", init=False)

    def run(self, df: pd.DataFrame) -> None:
        self.passed, self.detail = self.fn(df)


# ---- reusable check builders -------------------------------------------------------------------
def not_null_rate(col: str, max_rate: float) -> Callable:
    def fn(df):
        if col not in df:
            return False, f"column '{col}' is missing"
        rate = float(df[col].isna().mean())
        return rate <= max_rate, f"null rate {rate:.4f} (limit {max_rate})"
    return fn


def in_range(col: str, lo: float, hi: float) -> Callable:
    def fn(df):
        if col not in df:
            return False, f"column '{col}' is missing"
        s = df[col].dropna()
        bad = int((~s.between(lo, hi)).sum())
        return bad == 0, f"{bad} of {len(s)} non-null rows outside [{lo}, {hi}]"
    return fn


def in_set(col: str, allowed: set) -> Callable:
    def fn(df):
        if col not in df:
            return False, f"column '{col}' is missing"
        s = df[col].dropna()
        bad = s[~s.isin(allowed)]
        return bad.empty, (f"{len(bad)} of {len(s)} non-null rows outside the canonical set "
                           f"(e.g. {sorted(bad.unique())[:3]})" if not bad.empty else "all values canonical")
    return fn


def unique(col: str) -> Callable:
    def fn(df):
        if col not in df:
            return False, f"column '{col}' is missing"
        dup = int(df[col].duplicated().sum())
        return dup == 0, f"{dup} duplicate '{col}' values"
    return fn


def min_rows(n_min: int) -> Callable:
    def fn(df):
        return len(df) >= n_min, f"{len(df)} rows (minimum {n_min})"
    return fn


def no_future_dates(col: str) -> Callable:
    def fn(df):
        if col not in df:
            return False, f"column '{col}' is missing"
        s = pd.to_datetime(df[col], errors="coerce").dropna()
        bad = int((s > pd.Timestamp.today() + pd.Timedelta(days=1)).sum())
        return bad == 0, f"{bad} rows dated in the future"
    return fn


# ---- per-dataset contracts ----------------------------------------------------------------------
def _loan_checks(has_target: bool) -> list[Check]:
    checks = [
        Check("min_rows", True, min_rows(100)),
        Check("application_id_unique", True, unique("application_id")),
        Check("application_date_not_null", True, not_null_rate("application_date", 0.01)),
        Check("application_date_not_future", True, no_future_dates("application_date")),
        Check("age_in_range", True, in_range("age", 18, 70)),
        Check("age_not_null_rate", False, not_null_rate("age", 0.05)),
        Check("tenure_in_range", True, in_range("tenure_months", 6, 360)),
        Check("interest_rate_in_range", True, in_range("interest_rate_pct", 5, 30)),
        Check("cibil_score_in_range", True, in_range("cibil_score", 300, 900)),
        Check("monthly_income_positive", True, in_range("monthly_income_inr", 0.01, 700_000)),
        Check("loan_amount_positive", True, in_range("loan_amount_inr", 20_000, 1e9)),
        Check("employment_type_canonical", True, in_set("employment_type", set(M.EMPLOYMENT.values()))),
        Check("education_canonical", True, in_set("education", set(M.EDUCATION.values()))),
        Check("loan_purpose_canonical", True, in_set("loan_purpose", set(M.PURPOSE.values()))),
    ]
    if has_target:
        checks.append(Check("loan_status_canonical", False, in_set("loan_status", set(M.LOAN_STATUS.values()))))
    return checks


def _insurance_checks(has_target: bool) -> list[Check]:
    checks = [
        Check("min_rows", True, min_rows(100)),
        Check("policy_id_unique", True, unique("policy_id")),
        Check("application_date_not_null", True, not_null_rate("application_date", 0.01)),
        Check("application_date_not_future", True, no_future_dates("application_date")),
        Check("age_in_range", True, in_range("age", 18, 70)),
        Check("bmi_in_range", True, in_range("bmi", 12, 60)),
        Check("bmi_not_null_rate", False, not_null_rate("bmi", 0.05)),
        Check("children_in_range", True, in_range("children", 0, 10)),
        Check("plan_type_canonical", True, in_set("plan_type", set(M.PLAN.values()))),
        Check("sex_canonical", True, in_set("sex", set(M.GENDER.values()))),
        Check("smoker_canonical", True, in_set("smoker", set(M.YES_NO.values()))),
    ]
    if has_target:
        checks.append(Check("annual_premium_positive", False, in_range("annual_premium_inr", 1, 1e8)))
    return checks


CONTRACTS = {
    "loan": lambda: _loan_checks(has_target=True),
    "loan_new": lambda: _loan_checks(has_target=False),
    "insurance": lambda: _insurance_checks(has_target=True),
    "insurance_new": lambda: _insurance_checks(has_target=False),
}


def validate(name: str, df: pd.DataFrame) -> dict:
    """Run `name`'s contract against `df`. Returns a report dict; never raises itself - the caller
    decides whether a critical failure should halt the pipeline (see `validate_or_raise`)."""
    checks = CONTRACTS[name]()
    for c in checks:
        c.run(df)
    results = [{"name": c.name, "critical": c.critical, "passed": c.passed, "detail": c.detail} for c in checks]
    n_failed_critical = sum(1 for r in results if r["critical"] and not r["passed"])
    n_failed_warning = sum(1 for r in results if not r["critical"] and not r["passed"])
    status = "fail" if n_failed_critical else ("warn" if n_failed_warning else "pass")
    return {"name": name, "rows": int(len(df)), "status": status,
            "n_failed_critical": n_failed_critical, "n_failed_warning": n_failed_warning, "checks": results}


def validate_or_raise(name: str, df: pd.DataFrame) -> dict:
    rep = validate(name, df)
    if rep["status"] == "fail":
        from . import alerts
        failed = [c["name"] + ": " + c["detail"] for c in rep["checks"] if c["critical"] and not c["passed"]]
        alerts.raise_alert("validation", "critical", kind=name,
                           message=f"{name} failed its data contract: {'; '.join(failed)}",
                           payload=rep)
        raise DataValidationError(f"{name}: {rep['n_failed_critical']} critical check(s) failed - " + "; ".join(failed))
    return rep


def validate_all(cleaned: dict[str, pd.DataFrame]) -> dict:
    """cleaned: {name: dataframe}, as produced by lia.etl.run_etl(). Writes the combined report and
    raises DataValidationError on the first critical failure (after writing the report, so the
    failure is visible even though the run then stops)."""
    reports = {}
    try:
        for name, df in cleaned.items():
            reports[name] = validate_or_raise(name, df)
    finally:
        config.REPORTS.mkdir(parents=True, exist_ok=True)
        _report_path().write_text(json.dumps(reports, indent=2, default=str))
    return reports


if __name__ == "__main__":
    from .etl import load_clean

    reports = {}
    for name in CONTRACTS:
        df = load_clean(name)
        rep = validate(name, df)
        reports[name] = rep
        print(f"[validation] {name:14s} {rep['status']:5s} "
              f"(critical failed: {rep['n_failed_critical']}, warnings: {rep['n_failed_warning']})")
        for c in rep["checks"]:
            if not c["passed"]:
                tag = "CRIT" if c["critical"] else "warn"
                print(f"   [{tag}] {c['name']}: {c['detail']}")
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    _report_path().write_text(json.dumps(reports, indent=2, default=str))
