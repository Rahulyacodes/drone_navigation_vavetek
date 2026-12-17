"""Validate the evaluator summary and optional terminal view with real planner output."""

import io
import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import run
from agent import console, live
from agent.display import format_result
from agent.results import build_result, encode_result, error_result
from agent.state import AgentState, Attempt, MAX_ATTEMPTS
from agent.tools import ToolCall, call_tool
from navigation.scene import load_scene


A = load_scene(console.DEFAULT_SCENE)
INTERPRET = ToolCall(name="interpret_request", arguments={})
DIRECT = ToolCall(name="generate_routes", arguments={"strategy": "direct"})
DETOUR = ToolCall(name="generate_routes", arguments={"strategy": "detour"})
CHECK = ToolCall(name="check_feasibility", arguments={})


@pytest.fixture
def terminal(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setattr(live, "sys", SimpleNamespace(stderr=stream))
    monkeypatch.setattr(live.shutil, "get_terminal_size", lambda: os.terminal_size((80, 24)))
    monkeypatch.setenv("TERM", "xterm-256color")
    # Advance a local playback clock without delaying or modifying the planner.
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda delay: setattr(clock, "now", clock.now + delay)
    monkeypatch.setattr(live, "time", clock)
    return stream


def test_answer_precedes_waypoints_without_changing_result():
    state = call_tool(AgentState("Find routes.", A), DETOUR)
    raw = build_result(state)
    encoded = encode_result(raw)
    assert json.loads(encoded) == raw
    for key in ["status", "recommended_route_id", "explanation", "attempts"]:
        assert encoded.index(f'"{key}"') < encoded.index('"routes"')
    summary = format_result(raw)
    assert summary.count("Recommended") == 1
    assert summary.count(" -> ") == 3
    assert summary.index("10.071") < summary.index("11.602") < summary.index(" -> ")
    assert "R2  (" in format_result(raw, all_paths=True)


def test_partial_and_exhausted_searches_are_not_successes():
    for scene, status in [(A, "NOT FOUND"), (A.model_copy(update={"obstacles": ()}), "PARTIAL")]:
        first = call_tool(AgentState("Plan.", scene), DIRECT)
        state = AgentState("Plan.", scene, first.history + (Attempt("astar", ()),) * (MAX_ATTEMPTS - 1))
        summary = format_result(build_result(state))
        assert summary.startswith(status) and "12/12" in summary and "after all 12" in summary
        assert ("Recommended" in summary) == (status == "PARTIAL")
        assert ("No obstacles" in summary) == (status == "PARTIAL")


def test_failures_have_a_reason_and_no_recommendation():
    wall = load_scene(console.DEFAULT_SCENE.with_name("case_c.json"))
    state = call_tool(AgentState("Plan.", wall), CHECK)
    result = format_result(build_result(state))
    assert result.startswith("INFEASIBLE") and state.proof.reason in result
    assert "Recommended" not in result
    assert "WALL_SEPARATES_START_GOAL" in live.render_search(state, 80, 20)
    failure = format_result(error_result("A", "Plan.", "LLM_FAILURE", "Connection failed."))
    assert "LLM_FAILURE" in failure and "Connection failed." in failure
    assert "Recommended" not in failure


def test_live_cli_uses_actual_batches_and_preserves_result(monkeypatch, tmp_path, capsys, terminal):
    outputs = []
    for flags in ([], ["--live"]):
        model = Mock()
        model.choose_tool.side_effect = [INTERPRET, DIRECT, DETOUR]
        monkeypatch.setattr(run, "configured_provider", lambda: model)
        out = tmp_path / "answer.json"
        assert run.main(["--scene", str(console.DEFAULT_SCENE), "--request", "Find routes.",
                         "--out", str(out), *flags]) == 0
        outputs.append(out.read_bytes())
        assert model.choose_tool.call_count == 3
        if not flags:
            assert "Planning" not in terminal.getvalue()
    assert outputs[0] == outputs[1]
    frames = terminal.getvalue()
    assert frames.index("Planning") < frames.index("direct") < frames.index("detour")
    assert "0/1 valid" in frames and "x rejected example" in frames
    assert "12/17 valid" in frames and "1 best so far" in frames
    assert frames.count("Attempt ") == 2
    assert frames.count("Playback") > 30
    assert live.time.now == pytest.approx(live.PLAYBACK_SECONDS)
    assert frames.count("\033[?25l") == frames.count("\033[?25h") == 1
    assert "\033[22A" in frames
    stdout = capsys.readouterr().out
    assert "Min clearance" in stdout and "rejected example" not in stdout


@pytest.mark.parametrize("tty,width", [(False, 100), (True, 45)])
def test_skip_redirected_or_narrow_view(monkeypatch, tty, width):
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: tty)
    monkeypatch.setattr(live, "sys", SimpleNamespace(stderr=stream))
    monkeypatch.setattr(live.shutil, "get_terminal_size", lambda: os.terminal_size((width, 24)))
    live.LiveSearch()(call_tool(AgentState("Plan.", A), DETOUR))
    assert not stream.getvalue()


def test_console_draws_the_updated_scene_before_planning(monkeypatch):
    frames = []
    monkeypatch.setattr(console, "LiveSearch", lambda: Mock(side_effect=frames.append))
    monkeypatch.setattr("sys.argv", ["agent.console", "--live"])
    commands = iter(["Use case B obstacles and limit altitude to 4 m.", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(commands))
    model = Mock(model="offline")
    model.choose_tool.side_effect = [
        ToolCall(name="interpret_request", arguments={"max_altitude": 4, "obstacle_case": "B"}),
        CHECK, DETOUR,
    ]
    monkeypatch.setattr(console, "configured_provider", lambda: model)
    console.main()
    assert [f.attempts for f in frames] == [0, 0, 1]
    assert frames[1].feasibility_checked
    assert all(len(f.scene.obstacles) == 2 and f.scene.max_altitude == 4 for f in frames)
    colored = live.render_search(frames[-1], 80, 20, color=True)
    assert "\033[92m" in colored and any(0x2800 <= ord(c) <= 0x28ff for c in colored)


def test_flat_scene_and_coincident_endpoints():
    scene = A.model_copy(update={"goal": A.start, "bounds": A.bounds.model_copy(
        update={"min": (0., 0., 2.), "max": (10., 10., 2.)})})
    frame = live.render_search(AgentState("Plan.", scene), 76, 18)
    assert "@ start and goal overlap" in frame
    assert all(len(line) <= 76 for line in frame.splitlines())


def test_motion_uses_segment_distance_and_keeps_bends():
    points = ((0, 0, 0), (0, 0, 0), (0, 0, 3), (4, 0, 3), (4, 6, 3))
    assert live.travelled_path(points, 0) == points[:1]
    assert live.travelled_path(points, 1)[-1] == (0, 0, 1)
    assert live.travelled_path(points, 3) == points[:3]
    assert live.travelled_path(points, 5) == (*points[:3], (2, 0, 3))
    assert live.travelled_path(points, 10) == (*points[:4], (4, 3, 3))
    assert live.travelled_path(points, 15) == points


def test_markers_move_independently_and_stop_at_the_goal():
    state = call_tool(AgentState("Plan.", A), DETOUR)
    mid = live.render_search(state, 80, 22, color=True, distance=5)
    assert mid.count("●") == 3
    assert "X 4.96   Y 2.50   Z 2.00" in mid
    # The two short routes finish while the higher path is still moving.
    late = live.render_search(state, 80, 22, color=True, distance=10.2)
    assert late.count("●") == 1
    assert "X 9.00   Y 5.00   Z 2.00" in late
    assert "●" not in live.render_search(state, 80, 22, color=True, distance=12)
    assert "@" in live.render_search(state, 80, 22, distance=5)


def test_unchanged_route_is_not_replayed(terminal):
    view = live.LiveSearch()
    state = call_tool(AgentState("Plan.", A), ToolCall(name="generate_routes", arguments={"strategy": "astar"}))
    view(state)
    elapsed = live.time.now
    assert 0 < elapsed < live.PLAYBACK_SECONDS
    view(call_tool(state, DIRECT))
    assert live.time.now == elapsed
    view.clear()
    assert terminal.getvalue().endswith("\033[J")


def test_ctrl_c_restores_cursor(terminal, monkeypatch):
    monkeypatch.setattr(live.time, "sleep", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        live.LiveSearch()(call_tool(AgentState("Plan.", A), DETOUR))
    assert terminal.getvalue().endswith("\033[?25h")


def test_resize_stops_motion_without_rewinding_over_previous_messages(terminal, monkeypatch):
    sizes = iter([os.terminal_size((80, 24)), os.terminal_size((80, 24))])
    monkeypatch.setattr(live.shutil, "get_terminal_size", lambda: next(sizes, os.terminal_size((40, 12))))
    view = live.LiveSearch()
    view(call_tool(AgentState("Plan.", A), DETOUR))
    view.clear()
    assert terminal.getvalue().endswith("\033[?25h")
    assert "\033[J" not in terminal.getvalue()


def test_dumb_terminal_only_prints_final_plot(terminal, monkeypatch):
    monkeypatch.setenv("TERM", "dumb")
    view = live.LiveSearch()
    start = AgentState("Plan.", A)
    view(start)
    view(call_tool(start, DETOUR))
    assert "\033" not in terminal.getvalue()
    assert "Planning" not in terminal.getvalue()
    assert "Attempt 1" in terminal.getvalue()
    assert live.time.now == 0
