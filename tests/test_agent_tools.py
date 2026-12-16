"""Offline model decisions with the real planner, validator and route selector."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from agent.errors import ToolExecutionError
from agent.loop import run_agent
from agent.state import MAX_ATTEMPTS, AgentState
from agent.tools import ToolCall, ToolInputError, call_tool, tool_definitions
from agent.turn import run_turn
from navigation.scene import load_scene


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
REQUEST = "Find three routes and recommend the shortest."
CHECK = ToolCall(name="check_feasibility", arguments={})


def new_state(case="a"):
    return AgentState(REQUEST, load_scene(DATASETS / f"case_{case}.json"))


def plan(strategy):
    return ToolCall(name="generate_routes", arguments={"strategy": strategy})


class FeedbackStub:
    """Simulate a model changing its choice after a clearance rejection."""

    def __init__(self):
        self.calls = []

    def choose_tool(self, context, tools):
        assert context["request"] == REQUEST
        if tools[0]["name"] == "interpret_request":
            return ToolCall(name="interpret_request", arguments={"preference": "shortest"})
        assert "generate_routes" in {tool["name"] for tool in tools}
        history = context["history"]
        blocked = history and "obstacle_clearance" in history[-1]["failed_checks"]
        strategy = "detour" if blocked else "direct"
        self.calls.append(strategy)
        return plan(strategy)


def test_full_loop_uses_feedback_to_change_strategy():
    model = FeedbackStub()
    state = run_agent(REQUEST, new_state().scene, DATASETS, model)
    assert state.done and len(state.selected) == 3
    assert model.calls == ["direct", "detour"]


def test_model_observes_a_rejection_and_replans():
    model = FeedbackStub()
    initial = new_state()
    first = run_turn(initial, model)
    assert not first.done and not first.selected
    assert first.history[0].reports[0].failed_checks == ("obstacle_clearance",)
    assert first.context()["history"][0]["failed_checks"] == {"obstacle_clearance": 1}

    final = run_turn(first, model)
    assert final.done and final.attempts == 2
    assert len(final.history[1].reports) > 1
    assert len(final.selected) == 3
    assert all(r.valid for r in final.selected)
    assert final.context()["ranked_routes"][0] == {"length_m": 10.071, "min_clearance_m": 0.5}
    assert initial.attempts == 0 and first.attempts == 1
    assert run_turn(final, model) is final
    assert model.calls == ["direct", "detour"]


def test_model_can_choose_another_first_action():
    class CheckFirst:
        def choose_tool(self, context, tools):
            return CHECK

    blocked = run_turn(new_state("c"), CheckFirst())
    assert blocked.proof.code == "WALL_SEPARATES_START_GOAL"
    assert blocked.done and blocked.attempts == 0
    assert tool_definitions(blocked) == []


def test_inconclusive_check_is_not_proof_and_does_not_spend_an_attempt():
    checked = call_tool(new_state(), CHECK)
    assert checked.feasibility_checked and checked.proof is None
    assert not checked.done and checked.attempts == 0
    assert [t["name"] for t in tool_definitions(checked)] == ["generate_routes"]
    with pytest.raises(ToolInputError):
        call_tool(checked, CHECK)
    assert call_tool(checked, plan("detour")).done


def test_tool_schemas_match_runtime_arguments():
    schemas = {tool["name"]: tool["parameters"] for tool in tool_definitions(new_state())}
    assert set(schemas) == {"check_feasibility", "generate_routes"}
    for schema in schemas.values():
        Draft202012Validator.check_schema(schema)
        assert schema["additionalProperties"] is False
    generate = Draft202012Validator(schemas["generate_routes"])
    for strategy in ("direct", "detour", "astar"):
        assert generate.is_valid({"strategy": strategy})
    assert not generate.is_valid({})
    assert not generate.is_valid({"strategy": "invent"})
    assert not generate.is_valid({"strategy": "direct", "valid": True})


@pytest.mark.parametrize(
    "call",
    [
        ToolCall(name="approve_route", arguments={}),
        ToolCall(name="generate_routes", arguments={}),
        plan("invent"),
        plan(123),
        ToolCall(name="generate_routes", arguments={"strategy": "direct", "waypoints": []}),
        ToolCall(name="generate_routes", arguments={"strategy": "direct", "clearance": 0}),
        ToolCall(name="check_feasibility", arguments={"proof": "blocked"}),
    ],
)
def test_bad_calls_cannot_change_state(call):
    state = new_state()
    with pytest.raises(ToolInputError):
        call_tool(state, call)
    assert not state.history and not state.proof


def test_rejects_extra_fields_on_the_tool_call_itself():
    with pytest.raises(ValidationError):
        ToolCall.model_validate_json('{"name":"check_feasibility","arguments":{},"attempts":0}')


def test_empty_searches_count_but_cannot_prove_impossibility():
    state = new_state("c")
    for _ in range(MAX_ATTEMPTS):
        state = call_tool(state, plan("astar"))
    assert state.attempts == 12 and state.done
    assert not state.selected and state.proof is None
    assert state.context()["attempts_remaining"] == 0
    with pytest.raises(ToolInputError):
        call_tool(state, plan("direct"))


def test_feedback_is_json_serializable_and_isolated_from_the_real_state():
    state = call_tool(new_state(), plan("astar"))
    context = state.context()
    assert "waypoints" not in json.dumps(context, allow_nan=False)
    context["scene"]["obstacles"].clear()
    context["history"].clear()
    assert state.scene.obstacles and state.history
    assert state.history[0].reports[0].waypoints
    assert new_state().attempts == 0


def test_selection_retains_earlier_successes_across_attempts():
    empty = new_state().scene.model_copy(update={"obstacles": ()})
    first = call_tool(AgentState(REQUEST, empty), plan("direct"))
    assert len(first.selected) == 1
    assert first.context()["ranked_routes"][0]["min_clearance_m"] is None
    second = call_tool(first, plan("detour"))
    assert len(second.selected) == 3
    assert second.selected[0] == first.selected[0]
    assert first.selected[0] not in second.history[-1].reports


def test_tool_failure_does_not_record_a_completed_attempt(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("simulated planner failure")

    monkeypatch.setattr("agent.tools.generate_routes", broken)
    state = new_state()
    with pytest.raises(ToolExecutionError, match="generate_routes") as error:
        call_tool(state, plan("direct"))
    assert str(error.value.__cause__) == "simulated planner failure"
    assert state.attempts == 0
