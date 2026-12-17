"""Lightweight alerting: every alert is appended to reports/alerts.jsonl (always), and forwarded to
a webhook if ALERT_WEBHOOK_URL is set (a silent no-op otherwise). Keeps this project's zero-cost,
zero-extra-service philosophy: no message queue or SaaS subscription is required to run it locally,
but the hook is a standard Slack/Teams-style incoming webhook, so wiring one up in a real deployment
is a one-line .env change, not a code change."""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone

from . import config


def _alerts_log():
    return config.REPORTS / "alerts.jsonl"  # resolved live, not cached, so it honours LIA_HOME / test overrides


def raise_alert(source: str, severity: str, message: str, kind: str | None = None, payload: dict | None = None) -> dict:
    """source: 'drift' | 'validation' | 'real_label_monitoring' | 'shadow' | 'rollback' | ...
    severity: 'warning' | 'critical'."""
    alert = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "kind": kind,
        "severity": severity,
        "message": message,
        "payload": payload or {},
    }
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    with _alerts_log().open("a") as fh:
        fh.write(json.dumps(alert, default=str) + "\n")
    print(f"[alerts] {severity.upper()} {source}" + (f"/{kind}" if kind else "") + f": {message}", flush=True)
    _notify_webhook(alert)
    return alert


def _notify_webhook(alert: dict) -> None:
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url:
        return
    text = f"[{alert['severity'].upper()}] {alert['source']}" + (f"/{alert['kind']}" if alert["kind"] else "") + f": {alert['message']}"
    body = json.dumps({"text": text}).encode()  # Slack-compatible incoming-webhook payload shape
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
    except Exception as exc:  # noqa: BLE001 - alerting must never break the caller
        print(f"[alerts] webhook delivery failed: {exc!r}", flush=True)


def recent_alerts(limit: int = 50) -> list[dict]:
    log = _alerts_log()
    if not log.exists():
        return []
    lines = log.read_text().splitlines()[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out[::-1]
