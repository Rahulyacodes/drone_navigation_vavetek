"""Exercise persistence across independent console runs without a live model."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent.console import DEFAULT_SCENE, interact
from agent.errors import TemporaryProviderError
from agent.session import SessionError, load_session, save_session
from agent.tools import ToolCall
from navigation.scene import load_scene


def run_console(monkeypatch, path, commands, calls=()):
    inputs = iter([*commands, "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    model = Mock()
    model.choose_tool.side_effect = calls
    interact(DEFAULT_SCENE, model, path)
    return [call.args[0] for call in model.choose_tool.call_args_list]


def test_session_flag_across_processes(tmp_path):
    path = tmp_path / "session.json"

    def launch(*args, commands):
        result = subprocess.run(
            [sys.executable, "-m", "agent.console", "--groq", *args],
            env={**os.environ, "GROQ_API_KEY": "offline-placeholder"},
            input=commands + "/quit\n", capture_output=True, text=True, check=True, timeout=10,
        )
        return result.stdout

    launch("--session", path, commands="/start 2 4 2\n")
    assert json.loads(path.read_bytes()) == {
        "version": 1,
        "scene": {**load_scene(DEFAULT_SCENE).model_dump(mode="json"), "start": [2, 4, 2]},
    }
    resumed = launch("--session", path, commands="/scene\n")
    assert "Resumed session" in resumed and "Scene A  |  (2.0, 4.0, 2.0)" in resumed
    assert "Scene A  |  (1.0, 5.0, 2.0)" in launch(commands="/scene\n")


def test_assignment_follow_ups_replan_after_restart(monkeypatch, tmp_path, capsys):
    path = tmp_path / "session.json"
    detour = ToolCall(name="generate_routes", arguments={"strategy": "detour"})

    def request(text, **changes):
        interpret = ToolCall(name="interpret_request", arguments=changes)
        return run_console(monkeypatch, path, [text], [interpret, detour])

    request("Find three routes and recommend the shortest.", preference="shortest")
    assert load_session(path) == load_scene(DEFAULT_SCENE)
    request("Use case B obstacles and limit altitude to 4 m.", obstacle_case="B", max_altitude=4)
    before = load_session(path)
    assert before.id == "A" and before.max_altitude == 4
    assert before.obstacles == load_scene(DEFAULT_SCENE.with_name("case_b.json")).obstacles
    capsys.readouterr()
    interpretation, planning = request(
        "Now find the route with the greatest clearance among the feasible routes.",
        preference="clearance",
    )
    assert interpretation["scene"] == before.model_dump(mode="json")
    assert planning["attempts_remaining"] == 12 and planning["history"] == []
    assert planning["ranked_routes"] == [] and planning["proof"] is None
    assert load_session(path) == before.model_copy(update={"preference": "clearance"})
    assert "Rank 1 (recommended)  |  Length 18.000 m  |  Clearance 3.000 m" in capsys.readouterr().out


def test_infeasible_settings_persist_and_can_be_relaxed(monkeypatch, tmp_path):
    path = tmp_path / "session.json"
    run_console(monkeypatch, path, ["Require 1 m clearance and limit distance to 6 m."], [
        ToolCall(name="interpret_request", arguments={"clearance": 1, "max_distance": 6}),
        ToolCall(name="check_feasibility", arguments={}),
    ])
    assert load_session(path).max_distance == 6
    _, planning = run_console(monkeypatch, path, ["Allow 23 m."], [
        ToolCall(name="interpret_request", arguments={"max_distance": 23}),
        ToolCall(name="generate_routes", arguments={"strategy": "detour"}),
    ])
    assert planning["proof"] is None and planning["feasibility_checked"] is False
    assert load_session(path).clearance == 1
    assert load_session(path).max_distance == 23


def test_local_edits_load_and_reset(monkeypatch, tmp_path):
    path = tmp_path / "sessions" / "manual.json"
    run_console(monkeypatch, path, ["/scene", "/trace", "/goal bad"])
    assert not path.exists()
    run_console(monkeypatch, path, ["/start 2 4 2", "/goal 8 1 3"])
    assert load_session(path).start == (2, 4, 2)
    assert load_session(path).goal == (8, 1, 3)
    run_console(monkeypatch, path, ["/reset"])
    assert load_session(path) == load_scene(DEFAULT_SCENE)
    case_c = DEFAULT_SCENE.with_name("case_c.json")
    run_console(monkeypatch, path, [f"/load {case_c}", "/start 2 2 2", "/reset"])
    assert load_session(path) == load_scene(case_c)


def test_failed_request_preserves_last_save(monkeypatch, tmp_path):
    delays = []
    monkeypatch.setattr("agent.turn.time.sleep", delays.append)
    path = tmp_path / "session.json"
    run_console(monkeypatch, path, ["/start 2 4 2"])
    previous = path.read_bytes()
    run_console(monkeypatch, path, ["Limit altitude to 4 m."], [
        ToolCall(name="interpret_request", arguments={"max_altitude": 4}),
        *(TemporaryProviderError("HTTP 429") for _ in range(4)),
    ])
    assert delays == [1, 2, 4]
    assert path.read_bytes() == previous


@pytest.mark.parametrize("data", [
    b"{", b'{"version":1,"scene":{}}', DEFAULT_SCENE.read_bytes(),
    json.dumps({"version": 2, "scene": json.loads(DEFAULT_SCENE.read_bytes())}).encode(),
])
def test_damaged_or_unrelated_file_is_preserved(monkeypatch, tmp_path, data):
    path = tmp_path / "session.json"
    path.write_bytes(data)
    with pytest.raises(SessionError, match="Invalid session"):
        run_console(monkeypatch, path, ["/reset"])
    assert path.read_bytes() == data


def test_write_failure_preserves_file_and_active_scene(monkeypatch, tmp_path, capsys):
    path = tmp_path / "session.json"
    save_session(path, load_scene(DEFAULT_SCENE))
    previous = path.read_bytes()
    monkeypatch.setattr(Path, "replace", Mock(side_effect=OSError(13, "Permission denied")))
    run_console(monkeypatch, path, ["/start 2 4 2", "/scene"])
    output = capsys.readouterr().out
    assert "Cannot save session" in output
    assert output.count("Scene A  |  (1.0, 5.0, 2.0)") == 2
    assert path.read_bytes() == previous and list(tmp_path.iterdir()) == [path]
