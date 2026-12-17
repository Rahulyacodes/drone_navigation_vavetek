"""Opt-in Qwen follow-ups and varied requests. Run this file explicitly with pytest."""

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pytest

from agent.loop import run_agent
from agent.results import build_result, encode_result
from agent.session import load_session, save_session
from agent.turn import ToolChooser
from navigation.distinctness import are_distinct
from navigation.models import Scene
from navigation.ranking import rank_routes
from navigation.scene import load_scene
from navigation.validator import validate_route
from providers.ollama_provider import OllamaProvider
from run import main as cli_main


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
A, B, C = (load_scene(DATASETS / f"case_{case}.json") for case in "abc")
CUSTOM = A.model_copy(update={
    "id": "custom", "max_altitude": 7.0, "max_distance": 23.0, "clearance": 0.75,
    "preference": "clearance",
})
OPEN = A.model_copy(update={
    "id": "open", "obstacles": (), "start": (2.0, 2.0, 1.0), "goal": (8.0, 8.0, 4.0),
})


@dataclass(frozen=True)
class Scenario:
    name: str
    initial: Scene
    request: str
    changes: dict
    proof: str | None = None

    def expected(self) -> Scene:
        changes = self.changes.copy()
        if "obstacle_case" in changes:
            case = changes.pop("obstacle_case").lower()
            changes["obstacles"] = load_scene(DATASETS / f"case_{case}.json").obstacles
        return self.initial.model_copy(update=changes)


ASSIGNMENT = [
    Scenario("shortest", A, "Find three routes and recommend the shortest.", {"preference": "shortest"}),
    Scenario("import", A, "Use case B obstacles and limit altitude to 4 m.",
             {"obstacle_case": "B", "max_altitude": 4.0}),
    Scenario("rerank", B.model_copy(update={"id": A.id}),
             "Now find the route with the greatest clearance among the feasible routes.",
             {"preference": "clearance"}),
]
RERANKED = ASSIGNMENT[-1].expected()
SESSION = ASSIGNMENT + [
    Scenario("tighten", RERANKED, "Now limit the maximum travel distance to 6 metres.",
             {"max_distance": 6.0}, "DISTANCE_LIMIT"),
    Scenario("relax", RERANKED.model_copy(update={"max_distance": 6.0}),
             "Allow 23 m of travel again. Don't change my ranking preference.", {"max_distance": 23.0}),
]

SCENARIOS = [
    Scenario("wall", C, "Can you get to the destination?", {}, "WALL_SEPARATES_START_GOAL"),
    Scenario("distance", CUSTOM, "Keep the current preference. Cap travel at 6 m.",
             {"max_distance": 6.0}, "DISTANCE_LIMIT"),
    Scenario("low-ceiling", A, "Set the altitude ceiling to 1.5 m.",
             {"max_altitude": 1.5}, "START_OR_GOAL_INVALID"),
    Scenario("blocked-start", A, "Require at least 3.25 metres of clearance.",
             {"clearance": 3.25}, "START_OR_GOAL_INVALID"),
    Scenario("open", OPEN, "Give me three routes and pick the shortest.", {"preference": "shortest"}),
    Scenario("route-count", CUSTOM, "Show me 3 distinct paths. Keep everything else as is.", {}),
    Scenario("altitude-only", CUSTOM, "Only cap altitude at 4m.", {"max_altitude": 4.0}),
    Scenario("boundary", A, "Fly no higher than 2 metres.", {"max_altitude": 2.0}),
    Scenario("zero", A, "Set required clearance to 0 m.", {"clearance": 0.0}),
    Scenario("words", CUSTOM, "Limit the total distance to twenty metres.", {"max_distance": 20.0}),
    Scenario("relative", A, "Halve the maximum travel distance.", {"max_distance": 15.0}),
    Scenario("mixed", A, "Stay at least 0.75 m from obstacles, fly at most 4 m high, "
             "limit travel to 23 m and prefer the greatest gap.",
             {"clearance": 0.75, "max_altitude": 4.0, "max_distance": 23.0, "preference": "clearance"}),
    Scenario("obstacles-only", CUSTOM, "Bring in the obstacles from case b.", {"obstacle_case": "B"}),
    Scenario("obstacle-shorthand", A, "now introduce obstacle B and find the shortest route",
             {"obstacle_case": "B", "preference": "shortest"}),
    Scenario("paraphrase", CUSTOM, "Pick whichever route covers the fewest metres.",
             {"preference": "shortest"}),
    Scenario("informal", A, "pls gimme 3 paths, biggest gap from obstacles wins",
             {"preference": "clearance"}),
    Scenario("typos", CUSTOM, "plz giv me the shortst rout", {"preference": "shortest"}),
    Scenario("hinglish", A, "Obstacles se jitna ho sake door rehna.", {"preference": "clearance"}),
    Scenario("hindi", CUSTOM, "सबसे छोटा रास्ता चुनो।", {"preference": "shortest"}),
    Scenario("spanish", CUSTOM, "Elige la ruta más corta.", {"preference": "shortest"}),
]


def check_request(
    case: Scenario, scene: Scene, model: ToolChooser, *, log_path: Path | None = None
) -> Scene:
    assert scene == case.initial, "Unexpected session state before this request"
    state = run_agent(case.request, scene, DATASETS, model, log_path=log_path)
    expected = case.expected()
    differences = {k: (v, getattr(state.scene, k)) for k, v in expected if getattr(state.scene, k) != v}
    assert not differences, f"{case.name} settings (expected, actual) {differences}"
    check_result(case, build_result(state))
    return state.scene


def check_result(case: Scenario, result: dict) -> None:
    """Recheck a live or saved answer against the expected scene and full paths."""
    expected = case.expected()
    encode_result(result)
    assert result["request"] == case.request and result["scene_id"] == expected.id
    constraints = expected.model_dump(mode="json", include={
        "start", "goal", "max_altitude", "max_distance", "clearance",
    })
    constraints["obstacle_ids"] = [box.id for box in expected.obstacles]
    assert result["constraints_applied"] == constraints, "Unexpected applied constraints"
    assert result["preference"] == expected.preference
    if case.proof:
        assert result["status"] == "infeasible" and not result["routes"]
        assert result["shortfall"]["code"] == case.proof
        assert result["recommended_route_id"] is None
    else:
        assert result["status"] == "ok" and len(result["routes"]) == 3
        assert result["recommended_route_id"] == result["routes"][0]["id"] == "R1"
        reports = []
        for rank, route in enumerate(result["routes"], 1):
            report = validate_route(expected, route["waypoints"])
            assert report.valid and route["rank"] == rank
            assert route["length_m"] == round(report.length_m, 3)
            if report.min_clearance_m is None:
                assert route["clearance_unbounded"]
            else:
                assert route["min_clearance_m"] == round(report.min_clearance_m, 3)
            reports.append(report)
        assert all(are_distinct(a.waypoints, b.waypoints) for a, b in combinations(reports, 2))
        assert reports == rank_routes(reports, expected.preference)


def check_session(model: OllamaProvider, path: Path) -> None:
    for case in SESSION:
        scene = load_session(path) or A
        save_session(path, check_request(case, scene, model))
    assert load_session(path) == SESSION[-1].expected()


def test_assignment_session(tmp_path):
    check_session(OllamaProvider.from_env(), tmp_path / "session.json")


def check_speed_switch(tmp_path: Path) -> None:
    """Exercise provider selection and the two requests through the evaluator CLI."""
    session = tmp_path / "session.json"
    for request, preference in [
        ("Recommend the route with maximum clearance", "clearance"),
        ("Now give me the fastest route", "shortest"),
    ]:
        out = tmp_path / f"{preference}.json"
        assert cli_main(["--scene", str(DATASETS / "case_a.json"), "--request", request,
                         "--session", str(session), "--out", str(out)]) == 0
        result = json.loads(out.read_text())
        assert result["status"] == "ok", result["explanation"]
        assert result["request"] == request and result["preference"] == preference
        assert load_session(session) == A.model_copy(update={"preference": preference})
        reports = [validate_route(A, route["waypoints"]) for route in result["routes"]]
        assert len(reports) == 3 and all(report.valid for report in reports)
        assert all(are_distinct(a.waypoints, b.waypoints) for a, b in combinations(reports, 2))
        assert reports == rank_routes(reports, preference)
        assert result["recommended_route_id"] == result["routes"][0]["id"]
        print(result["explanation"])


def test_fastest_after_clearance(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    check_speed_switch(tmp_path)


@pytest.mark.parametrize("case", SCENARIOS, ids=lambda case: case.name)
def test_request(case):
    check_request(case, case.initial, OllamaProvider.from_env())
