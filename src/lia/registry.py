"""Tiny model registry: artifacts + a JSON history, so retrains are auditable (MLflow-lite, zero cost).

Lifecycle for a kind ("loan" | "insurance"):
  trained  -> (promoted challenger) -> shadow (silent, scored alongside the live champion on real
  traffic but never served) -> promoted_from_shadow (becomes the live champion; the outgoing
  champion is archived, never deleted) -> can be rolled_back to restore the archived one.
"""
import json
import shutil
from datetime import datetime, timezone

import joblib

from . import config

REG = config.MODELS / "registry.json"
ARCHIVE = config.MODELS / "archive"


def _read() -> dict:
    reg = json.loads(REG.read_text()) if REG.exists() else {"champions": {}, "history": []}
    reg.setdefault("champions", {})
    reg.setdefault("history", [])
    reg.setdefault("shadow", {})
    return reg


def _write(reg: dict) -> None:
    config.MODELS.mkdir(parents=True, exist_ok=True)
    REG.write_text(json.dumps(reg, indent=2, default=str))


def artifact_path(kind: str):
    return config.MODELS / f"{kind}_champion.joblib"


def shadow_path(kind: str):
    return config.MODELS / f"{kind}_shadow.joblib"


def shadow_reference_path(kind: str):
    return config.MODELS / f"{kind}_shadow_reference.parquet"


def _archive_current(kind: str, version: str) -> None:
    """Copy the outgoing champion artifact aside before it is overwritten, so rollback_champion()
    can restore it later. Best-effort: archiving must never block a promotion."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    dest = ARCHIVE / f"{kind}_{version}.joblib"
    if dest.exists():
        return
    try:
        shutil.copy2(artifact_path(kind), dest)
    except OSError as exc:  # noqa: BLE001
        print(f"[registry] could not archive outgoing {kind} champion {version}: {exc!r}")


def save_champion(kind: str, model, meta: dict, event: str = "trained") -> dict:
    config.MODELS.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {**meta, "kind": kind, "version": version}
    reg = _read()
    prev = reg["champions"].get(kind)
    if prev and prev.get("version") and artifact_path(kind).exists():
        _archive_current(kind, prev["version"])
    joblib.dump({"model": model, "meta": meta}, artifact_path(kind))
    reg["champions"][kind] = {k: meta.get(k) for k in ("version", "name", "rule", "threshold", "train_window", "metrics")}
    reg["champions"][kind]["previous_version"] = prev.get("version") if prev else None
    reg["history"].append({"time": version, "kind": kind, "event": event, "name": meta.get("name"),
                           "metrics": meta.get("metrics")})
    _write(reg)
    return meta


def load_champion(kind: str) -> dict:
    p = artifact_path(kind)
    if not p.exists():
        raise FileNotFoundError(f"No {kind} model at {p}. Run: python -m lia.{kind}_train")
    return joblib.load(p)


def log_event(kind: str, event: str, payload: dict):
    reg = _read()
    reg["history"].append({"time": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "kind": kind,
                           "event": event, **payload})
    _write(reg)


def read_registry() -> dict:
    return _read()


# ------------------------------------------------------------------ rollback
def rollback_champion(kind: str) -> dict:
    """Restore the champion that was live immediately before the current one. A second call rolls
    forward again (the previous_version pointer swaps on every call, like a toggle)."""
    reg = _read()
    cur = reg["champions"].get(kind)
    if not cur or not cur.get("previous_version"):
        raise ValueError(f"no previous {kind} champion on record to roll back to")
    prev_version = cur["previous_version"]
    src = ARCHIVE / f"{kind}_{prev_version}.joblib"
    if not src.exists():
        raise FileNotFoundError(f"archived {kind} champion {prev_version} not found at {src}")
    archived = joblib.load(src)
    model, meta = archived["model"], archived["meta"]
    _archive_current(kind, cur["version"])  # keep the one we're stepping away from too, so this toggles cleanly
    joblib.dump({"model": model, "meta": meta}, artifact_path(kind))
    reg["champions"][kind] = {k: meta.get(k) for k in ("version", "name", "rule", "threshold", "train_window", "metrics")}
    reg["champions"][kind]["previous_version"] = cur["version"]
    reg["history"].append({"time": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "kind": kind,
                           "event": "rolled_back", "name": meta.get("name"), "metrics": meta.get("metrics"),
                           "rolled_back_from": cur["version"]})
    _write(reg)
    from . import alerts
    alerts.raise_alert("rollback", "warning", kind=kind,
                       message=f"{kind} champion rolled back from {cur['version']} to {prev_version}",
                       payload={"from_version": cur["version"], "to_version": prev_version})
    return meta


# ------------------------------------------------------------------ shadow deployment
def start_shadow(kind: str, model, meta: dict, min_requests: int | None = None) -> dict:
    """A challenger that beat the champion on holdout does not go live immediately: it is scored
    silently alongside the champion on real traffic first (see lia.api), and only promoted once
    enough live requests have been observed without excessive disagreement (see finalize_shadow)."""
    config.MODELS.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {**meta, "kind": kind, "version": version}
    joblib.dump({"model": model, "meta": meta}, shadow_path(kind))
    reg = _read()
    reg["shadow"][kind] = {
        "version": version, "name": meta.get("name"), "metrics": meta.get("metrics"),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "min_requests": min_requests or config.SHADOW_MIN_REQUESTS,
        "requests_seen": 0, "agreements": 0,
    }
    reg["history"].append({"time": version, "kind": kind, "event": "shadow_started",
                           "name": meta.get("name"), "metrics": meta.get("metrics")})
    _write(reg)
    return meta


def load_shadow(kind: str) -> dict | None:
    p = shadow_path(kind)
    return joblib.load(p) if p.exists() else None


def shadow_status(kind: str) -> dict | None:
    return _read()["shadow"].get(kind)


def record_shadow_observation(kind: str, agree: bool) -> dict | None:
    """Called once per live request while a shadow challenger is active. A cheap read-modify-write
    of the small registry.json file; the shadow model itself is cached by the caller, not reloaded
    here. Returns the updated shadow state, or None if there is no active shadow for this kind."""
    reg = _read()
    sh = reg["shadow"].get(kind)
    if not sh:
        return None
    sh["requests_seen"] += 1
    sh["agreements"] += int(agree)
    _write(reg)
    return sh


def finalize_shadow(kind: str, disagreement_alert_rate: float | None = None) -> dict:
    """Called on every scheduler drift tick (and at the top of every retrain cycle). If the shadow
    challenger has not yet seen enough live traffic, does nothing. Once it has: promotes it if its
    live behaviour looks sane, or leaves it running and raises an alert for manual review if it
    disagrees with the champion more often than the alert rate - shadow mode exists to catch exactly
    that kind of surprise on real traffic, not to re-prove the statistical case the holdout comparison
    (lia.retrain) already made."""
    disagreement_alert_rate = disagreement_alert_rate if disagreement_alert_rate is not None else config.SHADOW_DISAGREEMENT_ALERT
    reg = _read()
    sh = reg["shadow"].get(kind)
    if not sh:
        return {"status": "none"}
    if sh["requests_seen"] < sh["min_requests"]:
        return {"status": "pending", "shadow": sh}
    disagreement = (1 - sh["agreements"] / sh["requests_seen"]) if sh["requests_seen"] else 0.0
    art = load_shadow(kind)
    if disagreement > disagreement_alert_rate:
        from . import alerts
        alerts.raise_alert("shadow", "warning", kind=kind,
                           message=(f"{kind} shadow challenger flagged for manual review: "
                                    f"{disagreement:.1%} disagreement with the champion over "
                                    f"{sh['requests_seen']} live requests"),
                           payload={"disagreement_rate": round(disagreement, 4), **sh})
        return {"status": "flagged", "disagreement_rate": round(disagreement, 4), "shadow": sh}
    save_champion(kind, art["model"], art["meta"], event="promoted_from_shadow")
    ref = shadow_reference_path(kind)
    if ref.exists():
        ref.replace(config.MODELS / f"{kind}_reference.parquet")
    reg = _read()
    reg["shadow"].pop(kind, None)
    _write(reg)
    shadow_path(kind).unlink(missing_ok=True)
    return {"status": "promoted", "disagreement_rate": round(disagreement, 4)}
