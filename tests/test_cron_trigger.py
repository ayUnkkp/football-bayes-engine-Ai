from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.main import create_app


def test_cron_trigger_requires_configured_secret(monkeypatch):
    import app.api.cron as cron

    monkeypatch.setattr(cron, "get_settings", lambda: Settings(_env_file=None))
    with TestClient(create_app(Settings(_env_file=None))) as client:
        response = client.post("/api/internal/cron/sync-fixtures")
    assert response.status_code == 503


def test_cron_trigger_rejects_wrong_secret(monkeypatch):
    import app.api.cron as cron

    settings = Settings(_env_file=None, cron_trigger_secret=SecretStr("correct-secret"))
    monkeypatch.setattr(cron, "get_settings", lambda: settings)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/internal/cron/sync-fixtures",
            headers={"Authorization": "Bearer wrong-secret"},
        )
    assert response.status_code == 401


def test_cron_trigger_starts_one_schedule_run(monkeypatch):
    import app.api.cron as cron

    calls = []

    async def fake_run_sync(mode):
        calls.append(mode)

    settings = Settings(_env_file=None, cron_trigger_secret=SecretStr("correct-secret"))
    monkeypatch.setattr(cron, "get_settings", lambda: settings)
    monkeypatch.setattr(cron, "run_sync", fake_run_sync)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/internal/cron/sync-fixtures",
            headers={"Authorization": "Bearer correct-secret"},
        )
    assert response.status_code == 202
    assert response.json()["job"] == "fixture-history-sync"
    assert calls == ["schedule"]
    assert not cron._schedule_lock.locked()
