"""Test the evaluator interface with scripted model choices and real navigation."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

import run
from agent.errors import ProviderError
from agent.tools import ToolCall
from navigation.distinctness import are_distinct
from navigation.feasibility import prove_infeasible
from navigation.scene import load_scene
from navigation.validator import validate_route
from tests.compare_providers import CASES
from tests.live_ollama_robustness import check_result


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = Draft202012Validator(json.loads((ROOT / "schema/result.schema.json").read_text()))
A = ROOT / "datasets/case_a.json"
C = ROOT / "datasets/case_c.json"
REQUEST = "Find three routes and recommend the shortest."
CHECK = ToolCall(name="check_feasibility", arguments={})
DIRECT = ToolCall(name="generate_routes", arguments={"strategy": "direct"})
DETOUR = ToolCall(name="generate_routes", arguments={"strategy": "detour"})
ASTAR = ToolCall(name="generate_routes", arguments={"strategy": "astar"})


def interpret(**updates):
    return ToolCall(name="interpret_request", arguments=updates)


@pytest.fixture
def invoke(monkeypatch, tmp_path):
    def execute(calls, *, scene=A, request=REQUEST, session=None, name="result.json"):
        model = Mock()
        model.choose_tool.side_effect = calls
        monkeypatch.setattr(run, "configured_provider", lambda: model)
        out = tmp_path / "results" / name
        args = ["--scene", str(scene), "--request", request, "--out", str(out)]
        if session is not None:
            args.extend(["--session", str(session)])
        assert run.main(args) == 0
        result = json.loads(out.read_text(encoding="utf-8"))
        SCHEMA.validate(result)
        assert result["request"] == request
        assert result["max_attempts"] == 12
        assert model.choose_tool.call_count == len(calls)
        return result
    return execute


def check_routes(result, scene):
    assert result["recommended_route_id"] == "R1"
    paths = []
    for rank, route in enumerate(result["routes"], 1):
        assert route["rank"] == rank and route["id"] == f"R{rank}"
        report = validate_route(scene, route["waypoints"])
        assert report.valid
        assert route["length_m"] == round(report.length_m, 3)
        assert route["min_clearance_m"] == round(report.min_clearance_m, 3)
        assert all(are_distinct(report.waypoints, path) for path in paths)
        paths.append(report.waypoints)


@pytest.mark.parametrize("key", CASES)
def test_submitted_result(key):
    case = CASES[key]
    result = json.loads((ROOT / "results" / f"result_{key}.json").read_text(encoding="utf-8"))
    check_result(case, result)
    scene = case.expected()
    if case.proof:
        proof = prove_infeasible(scene)
        assert proof and result["shortfall"] == {
            "kind": "proven", "code": proof.code, "reason": proof.reason,
        }
    else:
        assert [route["id"] for route in result["routes"]] == ["R1", "R2", "R3"]
    for rejected in result.get("rejected_routes", []):
        report = validate_route(scene, rejected["waypoints"])
        assert not report.valid and list(report.failed_checks) == rejected["failed_checks"]


def test_assignment_sequence(invoke, tmp_path):
    session = tmp_path / "session.json"
    first = invoke([interpret(preference="shortest"), DIRECT, DETOUR],
                   session=session, name="result_A.json")
    assert first["status"] == "ok" and first["attempts"] == 2
    assert first["rejected_routes"][0]["failed_checks"] == ["obstacle_clearance"]
    assert "10.071" in first["explanation"] and "0.500" in first["explanation"]
    check_routes(first, load_scene(A))

    second = invoke([interpret(obstacle_case="B", max_altitude=4), DETOUR], session=session,
                    request="Use case B obstacles and limit altitude to 4 m.", name="result_B.json")
    assert second["scene_id"] == "A" and second["attempts"] == 1
    assert second["constraints_applied"] == {
        **first["constraints_applied"], "max_altitude": 4, "obstacle_ids": ["O1", "O2"],
    }
    scene_b = load_scene(A.with_name("case_b.json"))
    check_routes(second, scene_b)

    third = invoke([interpret(preference="clearance"), CHECK, DETOUR], session=session,
                   request="Now find the route with the greatest clearance among the feasible routes.",
                   name="result_B_clearance.json")
    assert third["constraints_applied"] == second["constraints_applied"]
    assert third["preference"] == "clearance" and third["routes"][0]["min_clearance_m"] == 3
    assert "18.000" in third["explanation"] and "3.000" in third["explanation"]
    check_routes(third, scene_b)

    last = invoke([interpret(), CHECK], scene=C, name="result_C.json")
    assert last["status"] == "infeasible" and last["attempts"] == 0
    assert last["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"
    assert last["shortfall"]["kind"] == "proven" and "wall" in last["explanation"]


@pytest.mark.parametrize("call,status,count", [(DIRECT, "not_found", 0), (ASTAR, "partial", 1)])
def test_exhausted_budget(invoke, call, status, count):
    result = invoke([interpret()] + [call] * 12)
    assert result["status"] == status and len(result["routes"]) == count
    assert result["attempts"] == 12 and result["shortfall"]["kind"] == "budget_exhausted"
    if count:
        check_routes(result, load_scene(A))


def test_changed_distance_can_be_proven_infeasible(invoke):
    result = invoke([interpret(max_distance=6), CHECK], request="  Limit distance to 6 m.  ")
    assert result["shortfall"]["code"] == "DISTANCE_LIMIT"
    assert "8 m" in result["explanation"] and "6 m" in result["explanation"]


def test_clearance_change_closes_passage_and_survives_failure(invoke, tmp_path):
    session = tmp_path / "session.json"
    first = invoke([interpret(obstacle_case="B", max_altitude=4), DETOUR], session=session,
                   request="Use Case B obstacles and limit altitude to 4 m.")
    assert first["routes"][0]["waypoints"][1][1] == 2.5
    wider = invoke([interpret(clearance=0.51), DETOUR], session=session,
                   request="Increase clearance to 0.51 m.")
    assert wider["routes"][0]["waypoints"][1][1] == pytest.approx(7.51)
    assert all(r["min_clearance_m"] >= 0.51 for r in wider["routes"])
    failed = invoke([interpret(obstacle_case="missing")], session=session,
                    request="Use obstacles from the missing case.")
    assert failed["error"]["code"] == "MALFORMED_INPUT"
    resumed = invoke([interpret(preference="clearance"), DETOUR], session=session,
                     request="Now prefer the greatest clearance.")
    assert resumed["constraints_applied"] == wider["constraints_applied"]
    assert resumed["routes"][0]["min_clearance_m"] == 3


@pytest.mark.parametrize("field,point", [
    ("start", [-1, 5, 2]), ("goal", [5, 5, 2]), ("goal", [9, 5, 9.1]),
])
def test_custom_endpoint_proof(invoke, tmp_path, field, point):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({**json.loads(A.read_text()), field: point}))
    result = invoke([interpret(), CHECK], scene=path)
    assert result["status"] == "infeasible" and result["attempts"] == 0
    assert result["shortfall"]["code"] == "START_OR_GOAL_INVALID"
    assert field in result["explanation"].lower()


def test_case_lookup_uses_sibling_of_scene(invoke, tmp_path):
    custom = tmp_path / "custom.json"
    custom.write_bytes(A.read_bytes())
    (tmp_path / "case_b.json").write_bytes(C.read_bytes())
    result = invoke([interpret(obstacle_case="B"), CHECK], scene=custom)
    assert result["constraints_applied"]["obstacle_ids"] == ["wall"]
    assert result["status"] == "infeasible"


def test_empty_obstacle_convention(invoke, tmp_path):
    scene = tmp_path / "empty.json"
    scene.write_text(json.dumps({**json.loads(A.read_text()), "obstacles": []}))
    result = invoke([interpret(preference="clearance"), DETOUR], scene=scene)
    assert result["status"] == "ok"
    assert all(r["clearance_unbounded"] and r["min_clearance_m"] == 0.5 for r in result["routes"])
    assert "no obstacles" in result["explanation"]


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("max_distance", [8, 30])
def test_detour_first_keeps_an_unobstructed_shortest_path(invoke, tmp_path, empty, max_distance):
    data = json.loads(A.read_text())
    if empty:
        data["obstacles"] = []
    else:
        data.update(start=[1, 1, 2], goal=[9, 1, 2])
    data["max_distance"] = max_distance
    path = tmp_path / "open.json"
    path.write_text(json.dumps(data))
    calls = [interpret(), DETOUR]
    if max_distance == 8:
        calls.extend([ASTAR] * 11)
    result = invoke(calls, scene=path)
    assert result["status"] == ("partial" if max_distance == 8 else "ok")
    assert result["routes"][0]["waypoints"] == [data["start"], data["goal"]]
    assert result["routes"][0]["length_m"] == 8


@pytest.mark.parametrize("planning", [[DIRECT], [ASTAR, CHECK]], ids=["automatic", "model"])
def test_failed_tool_keeps_attempts_and_previous_session(invoke, tmp_path, monkeypatch, planning):
    session = tmp_path / "session.json"
    invoke([interpret(), DETOUR], session=session)
    previous = session.read_bytes()
    broken = Mock(side_effect=RuntimeError("private failure"))
    monkeypatch.setattr("agent.tools.prove_infeasible", broken)
    result = invoke([interpret(max_altitude=4), *planning], session=session)
    assert broken.call_count == 4 and result["attempts"] == 1
    assert result["error"]["code"] == "TOOL_FAILURE" and result["routes"] == []
    assert "private failure" not in json.dumps(result)
    assert session.read_bytes() == previous


def test_provider_failure_never_reports_partial_routes(invoke):
    result = invoke([interpret(), ASTAR, ProviderError("HTTP 403")])
    assert result["error"]["code"] == "LLM_FAILURE" and result["attempts"] == 1
    assert result["routes"] == [] and result["recommended_route_id"] is None


def test_malformed_session_and_blank_request(invoke, tmp_path):
    session = tmp_path / "session.json"
    session.write_text("broken")
    assert invoke([], session=session)["error"]["code"] == "MALFORMED_INPUT"
    assert session.read_text() == "broken"
    assert invoke([], request="  ")["error"]["code"] == "MALFORMED_INPUT"


def test_invalid_result_is_replaced_by_a_schema_valid_error(invoke, monkeypatch, tmp_path):
    session = tmp_path / "session.json"
    monkeypatch.setattr(run, "build_result", lambda state: {"status": "ok", "routes": []})
    result = invoke([interpret(), DETOUR], session=session)
    assert result["status"] == "error" and result["attempts"] == 1
    assert result["error"]["code"] == "OTHER" and not session.exists()


def test_session_save_error_is_reported(invoke, monkeypatch, tmp_path):
    session = tmp_path / "session.json"
    monkeypatch.setattr("agent.session.write_text_atomic", Mock(side_effect=PermissionError(13, "Denied")))
    result = invoke([interpret(), DETOUR], session=session)
    assert result["status"] == "error" and result["attempts"] == 1
    assert "Cannot save session" in result["error"]["message"]
    assert not session.exists()


@pytest.mark.parametrize("bad_scene", [True, False])
def test_real_process_writes_error_and_exits_zero(tmp_path, bad_scene):
    scene = tmp_path / "input.json"
    scene.write_bytes(b'{"id":' if bad_scene else A.read_bytes())
    out = tmp_path / "out.json"
    env = {**os.environ, "LLM_PROVIDER": "openai", "OPENAI_API_KEY": ""}
    process = subprocess.run(
        [sys.executable, ROOT / "run.py", "--scene", scene, "--request", REQUEST, "--out", out],
        cwd=tmp_path, capture_output=True, text=True, timeout=15, env=env,
    )
    assert process.returncode == 0 and "Traceback" not in process.stderr
    result = json.loads(out.read_text())
    SCHEMA.validate(result)
    assert result["error"]["code"] == ("MALFORMED_INPUT" if bad_scene else "LLM_FAILURE")


def test_output_cannot_replace_inputs(tmp_path):
    scene = tmp_path / "scene.json"
    scene.write_bytes(A.read_bytes())
    session = tmp_path / "session.json"
    session.write_text("saved")
    for path in (scene, session):
        assert run.main(["--scene", str(scene), "--request", REQUEST, "--session", str(session),
                         "--out", str(path)]) != 0
    assert scene.read_bytes() == A.read_bytes() and session.read_text() == "saved"


def test_unwritable_output_returns_nonzero_and_preserves_session(tmp_path, monkeypatch):
    model = Mock()
    model.choose_tool.side_effect = [interpret(), DETOUR]
    monkeypatch.setattr(run, "configured_provider", lambda: model)
    session = tmp_path / "session.json"
    assert run.main(["--scene", str(A), "--request", REQUEST, "--out", str(tmp_path),
                     "--session", str(session)]) != 0
    assert not session.exists()


def test_missing_shorthand_case_preserves_session(invoke, tmp_path):
    session = tmp_path / "session.json"
    invoke([interpret(), DETOUR], session=session)
    before = session.read_bytes()
    result = invoke([interpret(obstacle_case="Z")], request="Introduce obstacle Z.", session=session)
    assert result["status"] == "error" and result["attempts"] == 0
    assert "case_z.json" in result["error"]["message"]
    assert session.read_bytes() == before
