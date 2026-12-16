"""Offline failures at the boundary between model decisions and Python tools."""

from unittest.mock import Mock

import pytest

from agent.console import DEFAULT_SCENE, interact
from agent.errors import TemporaryProviderError, ToolExecutionError
from agent.loop import run_agent
from agent.session import save_session
from agent.tools import ToolCall
from navigation.feasibility import prove_infeasible
from navigation.planner import generate_routes
from navigation.scene import load_scene


INTERPRET = ToolCall(name="interpret_request", arguments={"max_altitude": 4})
DIRECT = ToolCall(name="generate_routes", arguments={"strategy": "direct"})
DETOUR = ToolCall(name="generate_routes", arguments={"strategy": "detour"})
CHECK = ToolCall(name="check_feasibility", arguments={})


def run(model):
    return run_agent("Limit altitude to 4 m.", load_scene(DEFAULT_SCENE), DEFAULT_SCENE.parent, model)


@pytest.mark.parametrize("failures", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("case,changes,proof", [
    ("a", {"clearance": 1}, None),
    ("b", {"preference": "clearance", "max_distance": 23}, None),
    ("c", {}, "WALL_SEPARATES_START_GOAL"),
    ("a", {"max_distance": 6}, "DISTANCE_LIMIT"),
    ("b", {"max_altitude": 1.5}, "START_OR_GOAL_INVALID"),
])
def test_retry_boundaries_across_scenes(monkeypatch, case, changes, proof, failures):
    scene = load_scene(DEFAULT_SCENE.with_name(f"case_{case}.json"))
    model = Mock()
    model.choose_tool.side_effect = [
        ToolCall(name="interpret_request", arguments=changes), CHECK if proof else DETOUR,
    ]
    original = prove_infeasible if proof else generate_routes
    calls = []

    def flaky(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) <= failures:
            raise OSError("temporary tool failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(f"agent.tools.{original.__name__}", flaky)
    if failures == 4:
        with pytest.raises(ToolExecutionError) as error:
            run_agent("Plan a route.", scene, DEFAULT_SCENE.parent, model)
        assert error.value.attempts == 0
    else:
        state = run_agent("Plan a route.", scene, DEFAULT_SCENE.parent, model)
        assert state.scene == scene.model_copy(update=changes)
        if proof:
            assert state.proof.code == proof and state.attempts == 0
        else:
            assert state.attempts == 1 and len(state.selected) == 3
            assert all(route.valid for route in state.selected)
    assert len(calls) == min(failures + 1, 4)
    assert all(call == calls[0] for call in calls)
    assert model.choose_tool.call_count == 2


def test_planner_recovers_on_third_retry(monkeypatch):
    model = Mock()
    model.choose_tool.side_effect = [INTERPRET, DETOUR]
    seeds = []

    def unstable(scene, strategy, *, seed):
        seeds.append(seed)
        if len(seeds) <= 3:
            raise RuntimeError("simulated planner failure")
        return generate_routes(scene, strategy, seed=seed)

    monkeypatch.setattr("agent.tools.generate_routes", unstable)
    state = run(model)
    assert seeds == [0, 0, 0, 0]
    assert model.choose_tool.call_count == 2
    assert state.attempts == 1 and len(state.selected) == 3


def test_planner_stops_after_three_retries_and_keeps_completed_attempts(monkeypatch):
    model = Mock()
    model.choose_tool.side_effect = [INTERPRET, DIRECT, DETOUR]
    seeds = []

    def fails_after_first(scene, strategy, *, seed):
        seeds.append(seed)
        if strategy == "detour":
            raise RuntimeError("simulated planner failure")
        return generate_routes(scene, strategy, seed=seed)

    monkeypatch.setattr("agent.tools.generate_routes", fails_after_first)
    with pytest.raises(ToolExecutionError) as error:
        run(model)
    assert seeds == [0, 1, 1, 1, 1]
    assert model.choose_tool.call_count == 3
    assert error.value.attempts == 1


def test_mixed_failures_share_a_retry_limit(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.turn.time.sleep", delays.append)
    model = Mock()
    model.choose_tool.side_effect = [
        INTERPRET, TemporaryProviderError("HTTP 503"), ToolCall(name="invent", arguments={}), CHECK,
    ]
    check = Mock(side_effect=RuntimeError("simulated check failure"))
    monkeypatch.setattr("agent.tools.prove_infeasible", check)
    with pytest.raises(ToolExecutionError) as error:
        run(model)
    assert error.value.attempts == 0
    assert delays == [1] and check.call_count == 2
    assert model.choose_tool.call_count == 4


def test_retries_do_not_extend_the_twelve_attempt_budget():
    model = Mock()
    invalid = ToolCall(name="generate_routes", arguments={})
    model.choose_tool.side_effect = [INTERPRET] + [invalid, DIRECT] * 12
    state = run(model)
    assert state.attempts == 12 and state.done and not state.selected and not state.proof
    assert model.choose_tool.call_count == 25


def test_exhausted_retries_keep_the_saved_session(monkeypatch, tmp_path, capsys, caplog):
    path = tmp_path / "session.json"
    save_session(path, load_scene(DEFAULT_SCENE))
    previous = path.read_bytes()
    commands = iter(["Limit altitude to 4 m.", "/scene", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    monkeypatch.setattr("agent.tools.generate_routes", Mock(side_effect=RuntimeError("private details")))
    model = Mock()
    model.choose_tool.side_effect = [INTERPRET, DETOUR]
    interact(DEFAULT_SCENE, model, path)
    output = capsys.readouterr().out
    assert "Request failed" in output and output.count("Altitude cap 9 m") == 2
    assert "private details" not in output + caplog.text
    assert "Retry 3/3" in caplog.text and "Retry 4" not in caplog.text
    assert path.read_bytes() == previous
