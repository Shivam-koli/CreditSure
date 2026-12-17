"""Rollback and shadow-deployment lifecycle. Needs a trained loan model on disk (same precondition
as test_api.py). These tests mutate the real registry/champion artifact as part of exercising the
lifecycle, so a module-scoped fixture snapshots and restores models/ around the whole file - nothing
here should leave the trained champion any different than it found it."""
import shutil

import pytest

from lia import config, registry

pytestmark = pytest.mark.skipif(not registry.artifact_path("loan").exists(), reason="train the loan model first")


class _FakeModel:
    """Stands in for a real sklearn/pipeline object - the registry only joblib-dumps/loads it."""
    def __init__(self, tag):
        self.tag = tag


@pytest.fixture(scope="module", autouse=True)
def _snapshot_and_restore_models_dir():
    backup = config.MODELS.parent / "_models_test_backup"
    shutil.rmtree(backup, ignore_errors=True)
    shutil.copytree(config.MODELS, backup)
    yield
    shutil.rmtree(config.MODELS, ignore_errors=True)
    shutil.copytree(backup, config.MODELS)
    shutil.rmtree(backup, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clean_shadow_state():
    reg = registry._read()
    reg["shadow"].pop("loan", None)
    registry._write(reg)
    yield
    reg = registry._read()
    reg["shadow"].pop("loan", None)
    registry._write(reg)


def test_rollback_toggles_between_two_versions():
    before = registry.read_registry()["champions"]["loan"]["version"]
    registry.save_champion("loan", _FakeModel("v2"), {"name": "v2", "features": []}, event="trained")
    after = registry.read_registry()["champions"]["loan"]
    assert after["previous_version"] == before

    restored = registry.rollback_champion("loan")
    assert restored["version"] == before
    reg = registry.read_registry()["champions"]["loan"]
    assert reg["version"] == before and reg["previous_version"] == after["version"]

    # roll forward again - a second call toggles back
    forward = registry.rollback_champion("loan")
    assert forward["version"] == after["version"]


def test_rollback_without_history_raises():
    reg = registry._read()
    reg["champions"]["loan"]["previous_version"] = None
    registry._write(reg)
    with pytest.raises(ValueError):
        registry.rollback_champion("loan")


def test_shadow_pending_until_min_requests():
    art = registry.load_champion("loan")
    registry.start_shadow("loan", art["model"], {**art["meta"], "name": "shadow-test"}, min_requests=3)
    assert registry.finalize_shadow("loan")["status"] == "pending"
    registry.record_shadow_observation("loan", True)
    assert registry.finalize_shadow("loan")["status"] == "pending"


def test_shadow_promotes_on_low_disagreement():
    art = registry.load_champion("loan")
    registry.start_shadow("loan", art["model"], {**art["meta"], "name": "shadow-promote"}, min_requests=4)
    for _ in range(4):
        registry.record_shadow_observation("loan", True)
    result = registry.finalize_shadow("loan")
    assert result["status"] == "promoted"
    assert registry.shadow_status("loan") is None
    assert registry.read_registry()["champions"]["loan"]["name"] == "shadow-promote"


def test_shadow_flagged_on_high_disagreement():
    art = registry.load_champion("loan")
    registry.start_shadow("loan", art["model"], {**art["meta"], "name": "shadow-flag"}, min_requests=4)
    for i in range(4):
        registry.record_shadow_observation("loan", agree=(i == 0))  # 75% disagreement
    result = registry.finalize_shadow("loan")
    assert result["status"] == "flagged"
    assert registry.shadow_status("loan") is not None  # left running, not promoted


def test_no_active_shadow_is_a_no_op():
    assert registry.finalize_shadow("loan")["status"] == "none"
    assert registry.record_shadow_observation("loan", True) is None
