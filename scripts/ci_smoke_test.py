"""CI integration smoke test: boots the real API process (uvicorn, not the FastAPI TestClient used by
tests/test_api.py) and hits it over real HTTP, the way a person or a load balancer actually would.
Unit tests already cover the app's logic in-process; this step exists to catch the class of break a
unit test cannot - the app failing to start at all, a route wired up wrong, a response that isn't
valid JSON on the wire, CORS headers missing, etc. Exits non-zero (and prints what failed) so CI
fails the build, not just this script.

Run:  PYTHONPATH=src python scripts/ci_smoke_test.py
(models must already be trained - the CI job runs this after `lia.loan_train` / `lia.insurance_train`)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

HOST, PORT = "127.0.0.1", 8111
BASE = f"http://{HOST}:{PORT}"


def _get(path: str, timeout: float = 10.0):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _post(path: str, body: dict, timeout: float = 10.0):
    data = json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _get_status(path: str, timeout: float = 10.0) -> int:
    """For a non-JSON route (the static-file dashboard) - just confirm it responds."""
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.status


def _wait_for_health(proc: subprocess.Popen, attempts: int = 30) -> None:
    for _ in range(attempts):
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early with code {proc.returncode} - see server output above")
        try:
            status, body = _get("/health", timeout=2)
            if status == 200 and body.get("status") == "ok":
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(1)
    raise RuntimeError("API did not become healthy in time")


LOAN_APPLICANT = dict(age=34, employment_type="Salaried", years_employed=10, monthly_income_inr=95000,
                      loan_amount_inr=1800000, tenure_months=180, loan_purpose="Home Loan", cibil_score=790,
                      existing_emi_inr=8000, collateral_value_inr=2400000)
INSURANCE_APPLICANT = dict(age=35, sex="Male", height_cm=172, weight_kg=78, children=1)


def main() -> int:
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "lia.api:app", "--host", HOST, "--port", str(PORT)],
        stdout=sys.stdout, stderr=sys.stderr,
    )
    failures = []
    try:
        _wait_for_health(proc)

        checks = [
            ("GET /health", lambda: _get("/health")[0] == 200),
            ("POST /loan/score", lambda: _post("/loan/score", LOAN_APPLICANT)[0] == 200
                and "decision" in _post("/loan/score", LOAN_APPLICANT)[1]),
            ("POST /insurance/quote", lambda: _post("/insurance/quote", INSURANCE_APPLICANT)[0] == 200
                and "annual_premium_inr" in _post("/insurance/quote", INSURANCE_APPLICANT)[1]),
            ("GET /monitor/meta/loan", lambda: _get("/monitor/meta/loan")[0] == 200),
            ("GET /monitor/meta/insurance", lambda: _get("/monitor/meta/insurance")[0] == 200),
            ("GET /monitor/models", lambda: _get("/monitor/models")[0] == 200),
            ("GET /monitor/alerts", lambda: _get("/monitor/alerts")[0] == 200),
            ("GET /monitor/shadow/loan", lambda: _get("/monitor/shadow/loan") == (200, {"active": False})),
            ("GET /loan/queue", lambda: _get("/loan/queue")[0] == 200),
            ("POST /admin/rollback/loan (no history -> 409)", lambda: _post("/admin/rollback/loan", {})[0] == 409),
            ("GET / (dashboard, static files mounted)", lambda: _get_status("/") == 200),
        ]
        for name, check in checks:
            try:
                ok = check()
            except Exception as exc:  # noqa: BLE001 - report every failure, don't stop at the first
                ok, exc_repr = False, repr(exc)
            else:
                exc_repr = None
            print(f"[smoke] {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({exc_repr})" if exc_repr else ""))
            if not ok:
                failures.append(name)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    if failures:
        print(f"\n[smoke] {len(failures)} check(s) failed: {failures}")
        return 1
    print(f"\n[smoke] all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
