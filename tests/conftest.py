"""Keep test runs separate from console and submission logs."""

import pytest


@pytest.fixture(autouse=True)
def isolate_execution_logs(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.events.LOG_DIR", tmp_path / "logs")
