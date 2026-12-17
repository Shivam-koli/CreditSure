import pandas as pd

from lia.validation import DataValidationError, validate, validate_all


def _good_loan_df(n=150):
    return pd.DataFrame({
        "application_id": [f"L{i}" for i in range(n)],
        "application_date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "age": [30] * n, "tenure_months": [36] * n, "interest_rate_pct": [12.0] * n,
        "cibil_score": [700] * n, "monthly_income_inr": [40000.0] * n, "loan_amount_inr": [500000.0] * n,
        "employment_type": ["Salaried"] * n, "education": ["Graduate"] * n, "loan_purpose": ["Personal Loan"] * n,
    })


def test_valid_loan_data_passes():
    rep = validate("loan_new", _good_loan_df())
    assert rep["status"] == "pass" and rep["n_failed_critical"] == 0


def test_duplicate_primary_key_is_critical_failure():
    df = _good_loan_df()
    df.loc[1, "application_id"] = df.loc[0, "application_id"]
    rep = validate("loan_new", df)
    assert rep["status"] == "fail"
    assert any(c["name"] == "application_id_unique" and not c["passed"] for c in rep["checks"])


def test_out_of_range_age_is_critical_failure():
    df = _good_loan_df()
    df.loc[0, "age"] = 150
    rep = validate("loan_new", df)
    assert rep["status"] == "fail"
    assert any(c["name"] == "age_in_range" and not c["passed"] for c in rep["checks"])


def test_missing_column_is_critical_failure():
    df = _good_loan_df().drop(columns=["cibil_score"])
    rep = validate("loan_new", df)
    assert rep["status"] == "fail"


def test_too_few_rows_is_critical_failure():
    rep = validate("loan_new", _good_loan_df(n=5))
    assert rep["status"] == "fail"


def test_validate_all_raises_and_still_writes_report(tmp_path, monkeypatch):
    from lia import config
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    bad = _good_loan_df()
    bad.loc[0, "age"] = 999
    try:
        validate_all({"loan_new": bad})
        assert False, "expected DataValidationError"
    except DataValidationError:
        pass
    assert (tmp_path / "validation_latest.json").exists()
