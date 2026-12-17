"""Exercise real agent decisions and navigation with only Ollama HTTP simulated."""

import json
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from agent.console import main as console_main
from agent.errors import ModelResponseError, ProviderError, TemporaryProviderError
from agent.intent import interpret_request
from agent.loop import run_agent
from agent.results import build_result, encode_result
from agent.session import load_session
from agent.state import AgentState
from agent.tools import ToolCall, tool_definitions
from navigation.scene import load_scene
from providers import configured_provider
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider
from run import main as cli_main
from tests import live_ollama_agent, live_ollama_robustness


DATASETS = live_ollama_agent.DATASETS
SCENE = load_scene(DATASETS / "case_a.json")
STATE = AgentState("Find three routes.", SCENE)
TOOLS = tool_definitions(STATE)


def response(name, **arguments):
    decision = json.dumps({"name": name, "arguments": arguments})
    return {"message": {"content": decision}, "done": True, "done_reason": "stop"}


CHECK = response("check_feasibility")
DIRECT = response("generate_routes", strategy="direct")
DETOUR = response("generate_routes", strategy="detour")
INTERPRET = response("interpret_request")


@pytest.fixture
def endpoint(monkeypatch):
    connection = Mock()
    monkeypatch.setattr("providers.ollama_provider.HTTPConnection", connection)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "private-key")

    def setup(*replies):
        def next_response(item):
            if isinstance(item, Exception):
                raise item
            http = Mock()
            http.status = item if isinstance(item, int) else 200
            http.read.return_value = item if isinstance(item, bytes) else json.dumps(item).encode()
            return http

        connection.return_value.getresponse.side_effect = map(next_response, replies)
        return connection
    return setup


def payloads(connection):
    return [json.loads(c.kwargs["body"]) for c in connection.return_value.request.call_args_list]


def context(payload):
    return json.loads(payload["messages"][1]["content"].removesuffix("\n/no_think"))


def test_provider_switch_uses_only_selected_configuration(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "hosted")
    monkeypatch.setenv("OLLAMA_MODEL", "local")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11435")
    monkeypatch.delenv("OLLAMA_FILTER_STRATEGIES", raising=False)
    default = configured_provider()
    assert isinstance(default, OpenAIProvider) and default.model == "hosted"
    monkeypatch.setenv("LLM_PROVIDER", " Ollama ")
    assert configured_provider() == OllamaProvider("local", "http://localhost:11435")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert configured_provider() == default


def test_ollama_console_resumes_cli_session_without_key(endpoint, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    connection = endpoint(response("interpret_request", obstacle_case="B", max_altitude=4), DETOUR,
                          response("interpret_request", preference="clearance"), DETOUR)
    session, out = tmp_path / "session.json", tmp_path / "result.json"
    assert cli_main(["--scene", str(DATASETS / "case_a.json"), "--session", str(session),
                     "--request", "Use case B obstacles and limit altitude to 4 m.",
                     "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["status"] == "ok" and result["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    monkeypatch.setattr("sys.argv", ["agent.console", "--session", str(session)])
    commands = iter(["Prefer the greatest clearance.", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    console_main()
    resumed = load_session(session)
    assert resumed.preference == "clearance" and resumed.max_altitude == 4
    assert len(resumed.obstacles) == 2
    output = capsys.readouterr().out
    assert "Provider Ollama" in output and "qwen3:4b" in output
    assert "<-- Recommended" in output
    assert connection.call_count == 4
    assert all(p["model"] == "qwen3:4b" and "format" in p for p in payloads(connection))


def test_local_failure_does_not_fall_back_to_hosted_api(endpoint, monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(OpenAIProvider, "_post", lambda *_: pytest.fail("Unexpected hosted call"))
    connection = endpoint(404)
    out = tmp_path / "error.json"
    assert cli_main(["--scene", str(DATASETS / "case_a.json"), "--request", STATE.request,
                     "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["error"]["code"] == "LLM_FAILURE" and "Ollama" in result["error"]["message"]
    connection.assert_called_once()


def test_complete_agent_with_rejection_and_feedback(endpoint):
    connection = endpoint(INTERPRET, CHECK, DIRECT, DETOUR)
    state = run_agent(STATE.request, SCENE, DATASETS, OllamaProvider.from_env())
    result = json.loads(encode_result(build_result(state)))
    assert result["status"] == "ok" and result["attempts"] == 2
    assert result["routes"][0]["length_m"] == 10.071
    assert result["recommended_route_id"] == "R1"
    assert len(result["routes"]) == 3
    assert result["rejected_routes"][0]["failed_checks"] == ["obstacle_clearance"]
    connection.assert_called_with("127.0.0.1", 11434, timeout=180)
    assert connection.return_value.close.call_count == 4
    for post in connection.return_value.request.call_args_list:
        assert post.args == ("POST", "/api/chat")
        assert post.kwargs["headers"] == {"Content-Type": "application/json"}
        assert b"private-key" not in post.kwargs["body"]
    calls = payloads(connection)
    for payload in calls:
        assert payload["model"] == "qwen3:4b" and "tools" not in payload
        assert payload["think"] is False and payload["stream"] is False
        assert payload["options"] == {"num_predict": 256, "num_ctx": 4096, "temperature": 0}
        assert payload["messages"][1]["content"].endswith("\n/no_think")
        assert context(payload)["request"] == STATE.request
    assert "obstacles" not in context(calls[0])["scene"]
    assert context(calls[1])["scene"] == SCENE.model_dump(mode="json")
    check = json.loads(CHECK["message"]["content"])
    assert Draft202012Validator(calls[1]["format"]).is_valid(check)
    assert not Draft202012Validator(calls[2]["format"]).is_valid(check)
    assert context(calls[3])["history"][0]["failed_checks"] == {"obstacle_clearance": 1}


def test_preference_only_preserves_custom_obstacles_and_limits(endpoint):
    scene = SCENE.model_copy(update={
        "max_distance": 23.0, "max_altitude": 7.0, "clearance": 0.75,
        "obstacles": (SCENE.obstacles[0].model_copy(update={"id": "custom"}),),
    })
    # Replay the full response from the original Qwen probe on a different scene.
    connection = endpoint(response("interpret_request", preference="clearance", max_altitude=4.0,
                                   clearance=0.5, max_distance=30.0, obstacle_case="B"),
                          response("interpret_request", preference="clearance"))
    active = interpret_request("Now recommend the route with the greatest gap.",
                               scene, DATASETS, OllamaProvider())
    assert "retry_feedback" in context(payloads(connection)[1])
    assert active == scene.model_copy(update={"preference": "clearance"})


def test_explicit_combined_changes(endpoint):
    endpoint(response("interpret_request", preference="clearance", max_distance=21.0,
                      max_altitude=4.0, clearance=0.75, obstacle_case="B"))
    active = interpret_request(
        "Use case B obstacles, prefer clearance, limit altitude to four metres, keep a "
        "0.75 m gap and limit distance to 21 m.", SCENE, DATASETS, OllamaProvider(),
    )
    assert active == SCENE.model_copy(update={
        "preference": "clearance", "max_distance": 21.0, "max_altitude": 4.0,
        "clearance": 0.75, "obstacles": load_scene(DATASETS / "case_b.json").obstacles,
    })


@pytest.mark.parametrize("decision,preference", [(CHECK, None), (DIRECT, "shortest")])
def test_live_check_offline(endpoint, capsys, decision, preference):
    endpoint(response("interpret_request", preference="clearance"), DETOUR,
             response("interpret_request", obstacle_case="B", max_altitude=4), CHECK, DETOUR,
             response("interpret_request", max_distance=6, preference=preference), decision)
    live_ollama_agent.main()
    assert "Local agent checks passed: 3/3" in capsys.readouterr().out


def test_live_check_catches_wrong_preference(monkeypatch):
    # Test the live check's own assertion independently of provider validation.
    model = Mock(model="offline")
    model.choose_tool.side_effect = [
        ToolCall(name="interpret_request", arguments={}),
        ToolCall(name="generate_routes", arguments={"strategy": "detour"}),
    ]
    monkeypatch.setattr(OllamaProvider, "from_env", lambda: model)
    with pytest.raises(SystemExit, match="Unexpected settings"):
        live_ollama_agent.main()


@pytest.mark.parametrize("case,decisions,expected", [
    ("a", [response("generate_routes", strategy="astar"), DETOUR], "ok"),
    ("b", [DETOUR], "ok"),
    ("c", [CHECK], "infeasible"),
    ("c", [DIRECT], "infeasible"),
])
def test_planning_stops_with_evidence(endpoint, case, decisions, expected):
    connection = endpoint(INTERPRET, *decisions)
    scene = load_scene(DATASETS / f"case_{case}.json")
    state = run_agent(STATE.request, scene, DATASETS, OllamaProvider())
    result = json.loads(encode_result(build_result(state)))
    assert result["status"] == expected
    assert connection.call_count == 1 + len(decisions)
    if expected == "infeasible":
        assert result["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"


@pytest.mark.parametrize("filtered", [False, True])
def test_search_limit_without_proof(endpoint, filtered):
    if filtered:
        # The straight line fits the budget but crosses the box. No detour fits.
        scene = SCENE.model_copy(update={"max_distance": 8.0})
        decisions = [DIRECT, DETOUR] + [response("generate_routes", strategy="astar")] * 10
    else:
        scene = SCENE
        decisions = [DIRECT] * 12
    connection = endpoint(INTERPRET, *decisions)
    state = run_agent(STATE.request, scene, DATASETS, OllamaProvider(filtered_search=filtered))
    result = json.loads(encode_result(build_result(state)))
    assert result["status"] == "not_found" and state.proof is None
    assert result["attempts"] == 12 and connection.call_count == 13
    assert result["shortfall"]["kind"] == "budget_exhausted"


@pytest.mark.parametrize("bad", [
    b"not valid JSON", b"\xff", None, [], {}, {"done": True, "message": None},
    {**CHECK, "done": False}, {**CHECK, "done_reason": "length"},
    {**CHECK, "error": "PRIVATE"}, {**CHECK, "message": {"content": "PRIVATE"}},
    {**CHECK, "message": {"content": "[]"}}, {**CHECK, "message": {"content": CHECK}},
    {**CHECK, "message": {**CHECK["message"], "tool_calls": [{}]}},
    response("invent_route"), response("interpret_request"), response("generate_routes"),
    response("generate_routes", strategy="PRIVATE"), response("check_feasibility", strategy="astar"),
])
def test_rejects_incomplete_or_unauthorized_decisions(endpoint, bad):
    connection = endpoint(bad)
    with pytest.raises(ModelResponseError) as caught:
        OllamaProvider().choose_tool(STATE.context(), TOOLS)
    assert "PRIVATE" not in str(caught.value)
    connection.return_value.close.assert_called_once()


def test_retry_budget_shared_with_existing_loop(endpoint, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("agent.turn.time.sleep", sleep)
    connection = endpoint(TimeoutError("PRIVATE"), 503, b"PRIVATE", INTERPRET, DETOUR)
    state = run_agent(STATE.request, SCENE, DATASETS, OllamaProvider())
    assert state.done and state.attempts == 1 and connection.call_count == 5
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2]
    corrected = context(payloads(connection)[3])
    assert "retry_feedback" in corrected and "PRIVATE" not in str(corrected)


def test_permanent_invalid_decision_stops_after_three_retries(endpoint):
    connection = endpoint(INTERPRET, DIRECT, *([response("invent_route")] * 4))
    with pytest.raises(ModelResponseError) as caught:
        run_agent(STATE.request, SCENE, DATASETS, OllamaProvider())
    assert caught.value.attempts == 1 and connection.call_count == 6


@pytest.mark.parametrize("failure,kind", [
    (400, ProviderError), (404, ProviderError), (PermissionError("PRIVATE"), ProviderError),
    (429, TemporaryProviderError), (503, TemporaryProviderError),
    (ConnectionRefusedError("PRIVATE"), TemporaryProviderError),
])
def test_endpoint_failures(endpoint, failure, kind):
    connection = endpoint(failure)
    with pytest.raises(kind) as caught:
        OllamaProvider().choose_tool(STATE.context(), TOOLS)
    assert type(caught.value) is kind and "PRIVATE" not in str(caught.value)
    connection.return_value.close.assert_called_once()


def test_local_configuration(endpoint, monkeypatch):
    connection = endpoint(CHECK)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11435/")
    monkeypatch.setenv("OLLAMA_MODEL", "local-test")
    model = OllamaProvider.from_env()
    model.choose_tool(STATE.context(), TOOLS)
    connection.assert_called_once_with("localhost", 11435, timeout=180)
    assert payloads(connection)[0]["model"] == "local-test"
    with pytest.raises(ProviderError, match="No tools"):
        model.choose_tool({}, [])
    with pytest.raises(ProviderError, match="OLLAMA_MODEL"):
        OllamaProvider(model=" ")


@pytest.mark.parametrize("url", [
    "http://remote.invalid", "http://user:secret@localhost", "http://127.0.0.1:99999",
    "http://127.0.0.1?key=secret", "http://localhost/api/chat", "file:///tmp",
])
def test_local_only(url):
    with pytest.raises(ProviderError, match="OLLAMA_BASE_URL"):
        OllamaProvider(base_url=url)


@pytest.mark.parametrize("request_text", [
    "Find three routes and prefer the shortest.",
    "Keep the shortest preference and give me 3 paths.",
    "Recommend a route with the shortest distance.",
])
def test_route_count_is_not_a_new_limit(endpoint, request_text):
    endpoint(response("interpret_request", preference="shortest", obstacle_case="A",
                      max_distance=12, max_altitude=4, clearance=2))
    scene = SCENE.model_copy(update={"max_distance": 23.0, "obstacles": ()})
    assert interpret_request(request_text, scene, DATASETS, OllamaProvider()) == scene


@pytest.mark.parametrize("request_text,limit", [
    ("Prefer clearance and set the distance limit to twelve.", 12.0),
    ("Prefer clearance and halve the maximum distance.", 15.0),
    ("Prefer clearance and cap travel at 16m.", 16.0),
])
def test_explicit_and_relative_limits(endpoint, request_text, limit):
    endpoint(response("interpret_request", preference="clearance", max_distance=limit))
    scene = interpret_request(request_text, SCENE, DATASETS, OllamaProvider())
    assert scene == SCENE.model_copy(update={"preference": "clearance", "max_distance": limit})


def test_mismatched_case_gets_a_correction_before_loading(endpoint):
    connection = endpoint(response("interpret_request", obstacle_case="unmentioned"),
                          response("interpret_request", obstacle_case="B"))
    active = interpret_request("Use case b obstacles.", SCENE, DATASETS, OllamaProvider())
    assert active.obstacles == load_scene(DATASETS / "case_b.json").obstacles
    assert "retry_feedback" in context(payloads(connection)[1])


def test_duplicate_tool_names_are_ambiguous(endpoint):
    repeated = '{"name":"generate_routes","name":"check_feasibility","arguments":{}}'
    endpoint({**CHECK, "message": {"content": repeated}})
    with pytest.raises(ModelResponseError):
        OllamaProvider().choose_tool(STATE.context(), TOOLS)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_limits_never_reach_the_planner(endpoint, value):
    endpoint(*([response("interpret_request", max_altitude=value)] * 4))
    with pytest.raises(ModelResponseError):
        interpret_request("Stay below 4 m.", SCENE, DATASETS, OllamaProvider())


def test_article_is_not_a_case_identifier(endpoint):
    endpoint(response("interpret_request", obstacle_case="A"),
             response("interpret_request", obstacle_case="B"))
    active = interpret_request("Use case B obstacles and find a route.", SCENE, DATASETS, OllamaProvider())
    assert active.obstacles == load_scene(DATASETS / "case_b.json").obstacles


@pytest.mark.parametrize("instruction,updates", [
    ("Now limit the maximum travel distance to 6 metres.", {"max_distance": 6}),
    ("Stay below 5 metres.", {"max_altitude": 5}),
    ("Set minimum clearance to 1 m.", {"clearance": 1}),
    ("Use case B obstacles.", {"obstacle_case": "B"}),
    ("Find three routes.", {}),
])
@pytest.mark.parametrize("current,unrequested", [("clearance", "shortest"), ("shortest", "clearance")])
def test_follow_up_keeps_ranking_preference(endpoint, instruction, updates, current, unrequested):
    scene = SCENE.model_copy(update={"preference": current})
    endpoint(response("interpret_request", **updates, preference=unrequested))
    active = interpret_request(instruction, scene, DATASETS, OllamaProvider())
    if "obstacle_case" in updates:
        updates = {"obstacles": load_scene(DATASETS / "case_b.json").obstacles}
    assert active == scene.model_copy(update=updates)


@pytest.mark.parametrize("instruction,current,requested", [
    ("Limit travel to 23 m and give me the shortest.", "clearance", "shortest"),
    ("Cap travel at 23m and minimize route length.", "clearance", "shortest"),
    ("Stay within 23 m and maximize clearance.", "shortest", "clearance"),
    ("Keep the greatest gap and limit distance to 23 m.", "shortest", "clearance"),
])
def test_explicit_ranking_and_limit_can_change_together(endpoint, instruction, current, requested):
    scene = SCENE.model_copy(update={"preference": current})
    endpoint(response("interpret_request", max_distance=23, preference=requested))
    active = interpret_request(instruction, scene, DATASETS, OllamaProvider())
    assert active == scene.model_copy(update={"preference": requested, "max_distance": 23})


@pytest.mark.parametrize("filtered", [False, True])
def test_extended_session_with_simulated_replies(endpoint, tmp_path, filtered):
    endpoint(INTERPRET, DETOUR,
             response("interpret_request", obstacle_case="B", max_altitude=4), DIRECT, DETOUR,
             response("interpret_request", preference="clearance"), DETOUR,
             response("interpret_request", max_distance=6, preference="shortest"), DIRECT,
             response("interpret_request", max_distance=23, preference="shortest"), DETOUR)
    live_ollama_robustness.check_session(OllamaProvider(filtered_search=filtered), tmp_path / "session.json")


@pytest.mark.parametrize("case", live_ollama_robustness.SCENARIOS, ids=lambda case: case.name)
@pytest.mark.parametrize("filtered", [False, True])
def test_valid_interpretation_survives_adapter_and_planning(endpoint, case, filtered):
    # Supply an ideal model interpretation, then exercise the provider, real
    # planner and live test assertions. Only the opt-in suite measures Qwen.
    endpoint(response("interpret_request", **case.changes), DIRECT if filtered else CHECK, DETOUR)
    model = OllamaProvider(filtered_search=filtered)
    live_ollama_robustness.check_request(case, case.initial, model)


@pytest.mark.parametrize("instruction,expected", [
    ("Only cap altitude at 4m.", {"max_altitude": 4.0}),
    ("Limit travel distance to 18 m.", {"max_distance": 18.0}),
    ("Require 1 m of clearance.", {"clearance": 1.0}),
    ("Keep the current preference. Cap travel at 18 m.", {"max_distance": 18.0}),
])
def test_unrelated_fields_in_a_single_limit_reply(endpoint, instruction, expected):
    scene = live_ollama_robustness.CUSTOM
    endpoint(response("interpret_request", preference="shortest", max_altitude=4,
                      max_distance=18, clearance=1))
    updated = interpret_request(instruction, scene, DATASETS, OllamaProvider())
    assert updated == scene.model_copy(update=expected)


@pytest.mark.parametrize("before,instruction,field,value", [
    ({"max_distance": 6.0}, "Allow 23 m of travel again. Don't change my ranking preference.",
     "max_distance", 23.0),
    ({"max_distance": 23.0}, "Keep the current preference. Cap travel at 6 m.", "max_distance", 6.0),
    ({}, "Require at least 3.25 metres of clearance.", "clearance", 3.25),
    ({}, "Set required clearance to 0 m.", "clearance", 0.0),
    ({}, "Please set altitude to 4.75 meters.", "max_altitude", 4.75),
    ({}, "Cap distance at 17.5m.", "max_distance", 17.5),
])
def test_literal_limit_must_survive_interpretation(endpoint, before, instruction, field, value):
    scene = SCENE.model_copy(update={**before, "preference": "clearance"})
    previous = {field: getattr(scene, field)}
    correct = {field: value}
    connection = endpoint(response("interpret_request", **previous), INTERPRET,
                          response("interpret_request", **correct))
    updated = interpret_request(instruction, scene, DATASETS, OllamaProvider())
    assert updated == scene.model_copy(update=correct)
    calls = payloads(connection)
    assert len(calls) == 3 and "retry_feedback" in context(calls[-1])
    schema = Draft202012Validator(calls[0]["format"])
    assert schema.is_valid({"name": "interpret_request", "arguments": correct})
    for stale in ({}, previous, {field: None}):
        assert not schema.is_valid({"name": "interpret_request", "arguments": stale})


def test_unresolved_measurement_never_reaches_planning(endpoint):
    connection = endpoint(*([INTERPRET] * 4))
    with pytest.raises(ModelResponseError):
        run_agent("Set clearance to 1.25 m.", SCENE, DATASETS, OllamaProvider())
    assert connection.call_count == 4
    assert all("history" not in context(p) for p in payloads(connection))


def test_qualitative_separation_cannot_invent_a_distance_limit(endpoint):
    connection = endpoint(response("interpret_request", max_distance=3, preference="shortest"),
                          response("interpret_request", preference="clearance"))
    active = interpret_request("Obstacles se jitna ho sake door rehna.", SCENE, DATASETS, OllamaProvider())
    assert active == SCENE.model_copy(update={"preference": "clearance"})
    assert connection.call_count == 2


@pytest.mark.parametrize("text,arguments", [
    ("Increase altitude by 1 m.", {"max_altitude": 10}),
    ("Do not set clearance to 2 m.", {}),
    ("Set clearance to 0.5 m and limit travel to 19 m.", {"clearance": 0.5, "max_distance": 19}),
    ("What if I set clearance to 1 m?", {}),
    ("Reduce distance by 6 m.", {"max_distance": 24}),
    ("Set altitude to 400 cm.", {"max_altitude": 4}),
    ("Stay 1 m away from obstacles.", {"clearance": 1}),
])
def test_literal_guard_does_not_override_other_intents(endpoint, text, arguments):
    connection = endpoint(response("interpret_request", **arguments))
    active = interpret_request(text, SCENE, DATASETS, OllamaProvider())
    assert active == SCENE.model_copy(update=arguments)
    assert connection.call_count == 1


@pytest.mark.parametrize("instruction,preference", [
    ("Keep as far from obstacles as possible.", "clearance"),
    ("Rukaavaton aur obstacles se dur raho.", "clearance"),
    ("Pick the shortest path away from the obstacles.", "shortest"),
])
def test_qualitative_obstacle_choice_keeps_both_preferences_available(endpoint, instruction, preference):
    connection = endpoint(response("interpret_request", preference=preference))
    active = interpret_request(instruction, SCENE, DATASETS, OllamaProvider())
    assert active == SCENE.model_copy(update={"preference": preference})
    payload, = payloads(connection)
    assert context(payload)["scene"] == {}
    validator = Draft202012Validator(payload["format"])
    for choice in ("clearance", "shortest"):
        args = {"preference": choice}
        assert validator.is_valid({"name": "interpret_request", "arguments": args})
        assert not validator.is_valid({"name": "interpret_request", "arguments": {**args, "max_distance": 3}})


@pytest.mark.parametrize("filtered", ["0", "1"])
def test_fastest_after_clearance_retries_empty_decision(endpoint, tmp_path, monkeypatch, filtered):
    monkeypatch.setenv("OLLAMA_FILTER_STRATEGIES", filtered)
    connection = endpoint(response("interpret_request", preference="clearance"), DETOUR,
                          INTERPRET, response("interpret_request", preference="shortest"), DIRECT, DETOUR)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    live_ollama_robustness.check_speed_switch(tmp_path)
    calls = payloads(connection)
    assert "retry_feedback" in context(calls[3])
    assert context(calls[4])["scene"]["preference"] == "shortest"
    allowed = calls[5]["format"]["properties"]["arguments"]["properties"]["strategy"]["enum"]
    assert ("direct" in allowed) == (filtered == "0")
    first, second = [json.loads((tmp_path / f"{pref}.json").read_text())
                     for pref in ("clearance", "shortest")]
    assert first["constraints_applied"] == second["constraints_applied"]
    assert first["routes"][0]["length_m"] == 18.0
    assert second["routes"][0]["length_m"] == 10.071


@pytest.mark.parametrize("request_text", [
    "find me the fastest route among all", "Quickest path please!", "Now give me the fastest route",
])
def test_direct_speed_choice_requires_shortest(endpoint, request_text):
    scene = live_ollama_robustness.CUSTOM
    connection = endpoint(response("interpret_request", preference="shortest"))
    updated = interpret_request(request_text, scene, DATASETS, OllamaProvider())
    assert updated == scene.model_copy(update={"preference": "shortest"})
    schema = Draft202012Validator(payloads(connection)[0]["format"])
    for arguments in ({}, {"preference": None}, {"preference": "clearance"},
                      {"preference": "shortest", "max_distance": 10}):
        assert not schema.is_valid({"name": "interpret_request", "arguments": arguments})


@pytest.mark.parametrize("request_text,changes", [
    ("Don't pick the fastest route. Keep my preference.", {}),
    ("Choose maximum clearance instead of the fastest path.", {"preference": "clearance"}),
    ("Give me the quickest path with a 1 m gap.", {"preference": "shortest", "clearance": 1.0}),
    ("Give me the fastest route and limit distance to 17 m.", {"preference": "shortest", "max_distance": 17.0}),
])
def test_speed_word_does_not_override_other_instructions(endpoint, request_text, changes):
    scene = live_ollama_robustness.CUSTOM
    endpoint(response("interpret_request", **changes))
    assert interpret_request(request_text, scene, DATASETS, OllamaProvider()) == scene.model_copy(update=changes)


@pytest.mark.parametrize("instruction", [
    "Recommend the route with maximum clearance",
    "Please pick the path with the greatest clearance.",
    "Maximize clearance!",
    "Now give me the widest gap.",
    "Prefer max clearance",
])
def test_clearance_choice_requires_explicit_preference(endpoint, instruction):
    connection = endpoint(response("interpret_request", preference="clearance"))
    scene = SCENE.model_copy(update={"clearance": 0.75, "max_distance": 23.0})
    updated = interpret_request(instruction, scene, DATASETS, OllamaProvider())
    assert updated == scene.model_copy(update={"preference": "clearance"})
    payload, = payloads(connection)
    schema = Draft202012Validator(payload["format"])
    for invalid in ({}, {"preference": None}, {"preference": "shortest"},
                    {"preference": "clearance", "clearance": 2.0}):
        assert not schema.is_valid({"name": "interpret_request", "arguments": invalid})
    assert context(payload)["scene"] == {}


@pytest.mark.parametrize("bad", [INTERPRET, response("interpret_request", preference="shortest")])
def test_stale_clearance_request_is_corrected_before_planning(endpoint, tmp_path, monkeypatch, bad):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    connection = endpoint(bad, response("interpret_request", preference="clearance"), DETOUR,
                          response("interpret_request", preference="shortest"), DETOUR)
    live_ollama_robustness.check_speed_switch(tmp_path)
    calls = payloads(connection)
    assert "retry_feedback" in context(calls[1])
    assert context(calls[2])["scene"]["preference"] == "clearance"
    assert context(calls[4])["scene"]["preference"] == "shortest"


def test_stale_preference_never_reaches_planner_or_saved_session(endpoint, tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    out, session = tmp_path / "out.json", tmp_path / "session.json"
    endpoint(INTERPRET, DETOUR)
    args = ["--scene", str(DATASETS / "case_a.json"), "--session", str(session), "--out", str(out)]
    assert cli_main([*args, "--request", "Find three routes."]) == 0
    original = session.read_bytes()
    connection = endpoint(*[INTERPRET] * 4)
    start = connection.call_count
    assert cli_main([*args, "--request", "Recommend the route with maximum clearance"]) == 0
    result = json.loads(out.read_text())
    assert result["error"]["code"] == "LLM_FAILURE" and result["attempts"] == 0
    assert session.read_bytes() == original and connection.call_count - start == 4


@pytest.mark.parametrize("instruction,updates", [
    ("Don't maximize clearance. Pick the shortest.", {"preference": "shortest"}),
    ("Keep at least 1 m clearance.", {"clearance": 1.0}),
    ("Maximize clearance and stay below 4 m.", {"preference": "clearance", "max_altitude": 4.0}),
    ("Choose the shortest path with 1 m of clearance.", {"preference": "shortest", "clearance": 1.0}),
])
def test_clearance_alias_does_not_constrain_other_intents(endpoint, instruction, updates):
    endpoint(response("interpret_request", **updates))
    active = interpret_request(instruction, SCENE, DATASETS, OllamaProvider())
    assert active == SCENE.model_copy(update=updates)


@pytest.mark.parametrize("previous", ["shortest", "clearance"])
def test_obstacle_shorthand_recovers_from_empty_update(endpoint, previous):
    request = "now introduce obstacle B and find the shortest route"
    scene = SCENE.model_copy(update={"preference": previous})
    connection = endpoint(INTERPRET, response("interpret_request", obstacle_case="B", preference="shortest"),
                          DIRECT, DETOUR)
    state = run_agent(request, scene, DATASETS, OllamaProvider())
    calls = payloads(connection)
    grammar = calls[0]["format"]["properties"]["arguments"]
    assert set(grammar["required"]) == {"obstacle_case", "preference"}
    assert context(calls[0])["request"] == request
    assert "retry_feedback" in context(calls[1])
    assert [o["id"] for o in context(calls[2])["scene"]["obstacles"]] == ["O1", "O2"]
    assert state.scene == SCENE.model_copy(update={"obstacles": load_scene(DATASETS / "case_b.json").obstacles})
    assert state.attempts == 2 and len(state.selected) == 3
    # The 9 m ceiling still permits the overflight. O2 blocks the low-y bypass.
    batch = state.history[-1]
    assert batch.summary()["valid"] == 9
    bypass = (scene.start, (1, 0, 2), (9, 0, 2), scene.goal)
    assert any(r.waypoints == bypass and "obstacle_clearance" in r.failed_checks for r in batch.reports)


def test_missing_obstacle_update_never_plans_with_old_scene(endpoint):
    connection = endpoint(*[INTERPRET] * 4)
    with pytest.raises(ModelResponseError) as error:
        run_agent("Introduce obstacle B.", SCENE, DATASETS, OllamaProvider())
    assert error.value.attempts == 0 and connection.call_count == 4


@pytest.mark.parametrize("request_text", [
    "Don't add obstacle B.", "Introduce obstacle O2.", "Increase obstacle clearance to 2 m.",
    "Use case B obstacles and limit altitude to 4 m.", "Add obstacle B and obstacle C.",
])
def test_shorthand_does_not_force_unrelated_or_mixed_requests(endpoint, request_text):
    connection = endpoint(INTERPRET)
    interpret_request(request_text, SCENE, DATASETS, OllamaProvider())
    schema = payloads(connection)[0]["format"]["properties"]["arguments"]
    assert "obstacle_case" not in schema.get("required", [])
    assert "max_altitude" in schema["properties"]


def test_ollama_console_edits_and_restores_obstacles(endpoint, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    session = tmp_path / "session.json"
    monkeypatch.setattr("sys.argv", ["agent.console", "--session", str(session)])
    commands = iter(["Use case B obstacles and limit altitude to 4 m.", "Remove obstacle O2",
                     "Remove all obstacles", "Restore the original obstacles", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    connection = endpoint(
        response("interpret_request", obstacle_case="B", max_altitude=4), DETOUR,
        response("interpret_request", obstacle_action="remove", obstacle_target="o2"), DETOUR,
        response("interpret_request", obstacle_action="clear"), DETOUR,
        response("interpret_request", obstacle_action="restore"), DETOUR,
    )
    console_main()
    saved = load_session(session)
    assert saved.max_altitude == 4 and saved.obstacles == SCENE.obstacles
    outputs = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Active obstacles")]
    assert outputs == ["Active obstacles  O1, O2", "Active obstacles  O1",
                       "Active obstacles  none", "Active obstacles  O1"]
    assert payloads(connection)[2]["format"]["properties"]["arguments"]["required"] == [
        "obstacle_action", "obstacle_target"
    ]
