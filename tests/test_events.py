"""Check execution evidence against actual agent decisions and validation results."""

import json
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest

from agent.console import DEFAULT_SCENE, interact
from agent.errors import TemporaryProviderError, ToolInputError
from agent.events import LogError, RunLog
from agent.loop import run_agent
from agent.tools import ToolCall
from navigation.scene import SceneInputError, load_scene
from tests.sample_log import generate_sample


INTERPRET = ToolCall(name="interpret_request", arguments={})
CHECK = ToolCall(name="check_feasibility", arguments={})
DIRECT = ToolCall(name="generate_routes", arguments={"strategy": "direct"})


def read_events(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(datetime.fromisoformat(r["time"]).utcoffset() == timedelta(0) for r in records)
    assert records[0]["event"] == "request_started"
    assert records[-1]["event"] == "decision"
    return records


def test_sample_logs_retry_and_validation_per_candidate(tmp_path):
    path = tmp_path / "sample.jsonl"
    generate_sample(path)
    events = read_events(path)
    assert events[0]["chooser"] == "OfflineChooser"
    calls = [e for e in events if e["event"] == "tool_call"]
    assert [e["tool"] for e in calls] == [
        "interpret_request", "check_feasibility", "generate_routes", "generate_routes", "generate_routes"
    ]
    assert [(e["strategy"], e["retry"]) for e in calls[2:]] == [
        ("direct", 0), ("direct", 1), ("detour", 0),
    ]
    retries = [i for i, e in enumerate(events) if e["event"] == "retry"]
    assert len(retries) == 1
    index = retries[0]
    assert events[index]["cause"] == "ToolExecutionError"
    assert events[index - 1] == calls[2] and events[index + 1] == calls[3]
    reports = [e for e in events if e["event"] == "validation"]
    assert len(reports) == 18 and sum(r["valid"] for r in reports) == 12
    assert reports[0]["failed_checks"] == ["obstacle_clearance"]
    assert [r["candidate"] for r in reports if r["attempt"] == 2] == list(range(1, 18))
    assert events[-1]["attempts"] == 2
    assert events[-1]["ranked_routes"][0] == {"length_m": 10.071, "min_clearance_m": 0.5}


def test_console_prints_separate_log_paths_only_for_requests(monkeypatch, tmp_path, capsys):
    commands = iter(["/scene", "Find routes.", "/reset", "Find routes again.", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    model = Mock()
    model.choose_tool.side_effect = [INTERPRET, CHECK] * 2
    interact(DEFAULT_SCENE.with_name("case_c.json"), model)
    logs = list((tmp_path / "logs").glob("run-*.jsonl"))
    assert len(logs) == 2
    output = capsys.readouterr().out
    for path in logs:
        assert str(path) in output
        events = read_events(path)
        assert events[-2]["proof"] == "WALL_SEPARATES_START_GOAL"
        assert events[-1]["attempts"] == 0 and events[-1]["ranked_routes"] == []


def test_budget_exhaustion_is_distinct_from_infeasibility(tmp_path):
    path = tmp_path / "exhausted.jsonl"
    model = Mock()
    model.choose_tool.side_effect = [INTERPRET] + [DIRECT] * 12
    run_agent("Find routes.", load_scene(DEFAULT_SCENE), DEFAULT_SCENE.parent, model, log_path=path)
    events = read_events(path)
    assert events[-1]["attempts"] == 12
    assert events[-1]["summary"] == "Planning budget exhausted."
    assert sum(e["event"] == "validation" for e in events) == 12
    assert sum(e["event"] == "automatic_check" for e in events) == 1
    assert not any(e["event"] == "retry" for e in events)


def test_proof_after_rejection_preserves_the_attempt_and_skips_more_model_calls(tmp_path):
    path = tmp_path / "distance.jsonl"
    model = Mock()
    limit = ToolCall(name="interpret_request", arguments={"max_distance": 6})
    model.choose_tool.side_effect = [limit, DIRECT]
    state = run_agent("Limit distance to 6 m.", load_scene(DEFAULT_SCENE),
                      DEFAULT_SCENE.parent, model, log_path=path)
    events = read_events(path)
    assert state.proof.code == "DISTANCE_LIMIT" and state.attempts == 1
    assert model.choose_tool.call_count == sum(e["event"] == "model_call" for e in events) == 2
    assert [e["tool"] for e in events if e["event"] == "tool_call"] == [
        "interpret_request", "generate_routes", "check_feasibility",
    ]
    assert events[-4]["event"] == "automatic_check"
    assert events[-2]["proof"] == "DISTANCE_LIMIT"


def test_error_log_omits_prompts_keys_and_untrusted_fields(monkeypatch, tmp_path):
    path = tmp_path / "error.jsonl"
    monkeypatch.setattr("agent.turn.time.sleep", lambda delay: None)
    secret = "PRIVATE-TEST-MARKER"
    model = Mock(api_key=secret)
    model.choose_tool.side_effect = [
        INTERPRET, DIRECT, TemporaryProviderError(secret),
        ToolCall(name=secret, arguments={}),
        ToolCall(name="generate_routes", arguments={"strategy": secret}),
        ToolCall(name=secret, arguments={"private": secret}),
    ]
    with pytest.raises(ToolInputError):
        run_agent(secret, load_scene(DEFAULT_SCENE), DEFAULT_SCENE.parent, model, log_path=path)
    assert secret not in path.read_text()
    events = read_events(path)
    retries = [e for e in events if e["event"] == "retry"]
    assert [e["number"] for e in retries] == [1, 2, 3]
    assert [e["delay_seconds"] for e in retries] == [1, 0, 0]
    assert events[-1]["error"] == "ToolInputError" and events[-1]["attempts"] == 1


def test_missing_obstacle_file_records_failure_before_planning(tmp_path):
    path = tmp_path / "missing.jsonl"
    model = Mock()
    model.choose_tool.return_value = ToolCall(name="interpret_request", arguments={"obstacle_case": "B"})
    with pytest.raises(SceneInputError):
        run_agent("Use B.", load_scene(DEFAULT_SCENE), tmp_path, model, log_path=path)
    events = read_events(path)
    assert events[-1]["attempts"] == 0 and events[-1]["error"] == "SceneInputError"


def test_existing_file_is_never_overwritten(tmp_path):
    path = tmp_path / "existing.jsonl"
    path.write_text("keep this")
    model = Mock()
    with pytest.raises(LogError, match="Cannot create"):
        run_agent("Plan.", load_scene(DEFAULT_SCENE), tmp_path, model, log_path=path)
    model.choose_tool.assert_not_called()
    assert path.read_text() == "keep this"


def test_write_failure_is_reported():
    stream = Mock()
    stream.write.side_effect = OSError("disk full")
    with pytest.raises(LogError, match="Cannot write"):
        RunLog(stream).emit("request_started")
