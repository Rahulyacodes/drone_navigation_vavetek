"""Exercise the real HTTP client and agent against in-memory response bytes."""

import io
import json
from http.client import HTTPSConnection
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.console import main as console_main
from agent.loop import run_agent
from agent.tools import ToolInputError
from navigation.scene import load_scene
from providers import ProviderError, configured_provider
from providers.openai_provider import OpenAIProvider
from run import main as cli_main
from tests.live_openai import main as live_check


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
REQUEST = "Find three routes and recommend the shortest."


def reply(name, **arguments):
    function = {"name": name, "arguments": json.dumps(arguments)}
    call = {"id": "call_1", "type": "function", "function": function}
    return {"choices": [{"message": {"role": "assistant", "tool_calls": [call]}}]}


@pytest.fixture
def endpoint(monkeypatch):
    """Replace only the socket, so headers, body and HTTP parsing run normally."""
    requests, responses = [], []

    def connect(client):
        wire = bytearray()

        def respond(mode):
            head, body = bytes(wire).split(b"\r\n\r\n", 1)
            requests.append((head.decode(), json.loads(body)))
            status, data = responses.pop(0)
            raw = json.dumps(data).encode()
            headers = f"HTTP/1.1 {status} Test\r\nContent-Length: {len(raw)}\r\n\r\n"
            return io.BytesIO(headers.encode() + raw)

        client.sock = SimpleNamespace(sendall=wire.extend, makefile=respond, close=lambda: None)

    monkeypatch.setattr(HTTPSConnection, "connect", connect)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/custom/v1/")
    monkeypatch.setenv("OPENAI_MODEL", "offline-model")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-value")
    return requests, responses


def test_cli_writes_result_after_simulated_http_recovery(endpoint, tmp_path, monkeypatch):
    requests, responses = endpoint
    monkeypatch.setattr("agent.turn.time.sleep", lambda delay: None)
    responses.extend([
        (200, reply("interpret_request")),
        (503, {"error": "upstream private details"}),
        (200, reply("generate_routes", strategy="detour")),
    ])
    out = tmp_path / "out.json"
    assert cli_main(["--scene", str(DATASETS / "case_a.json"), "--request", REQUEST,
                     "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["status"] == "ok" and result["attempts"] == 1 and len(requests) == 3
    log, = (tmp_path / "logs").glob("*.jsonl")
    assert any(json.loads(row)["event"] == "retry" for row in log.read_text().splitlines())
    for private in ("upstream private details", "offline-test-value"):
        assert private not in out.read_text() + log.read_text()


def test_agent_sends_native_tool_calls_and_replans(endpoint):
    requests, responses = endpoint
    responses.extend([
        (200, reply("interpret_request", preference="shortest")),
        (200, reply("generate_routes", strategy="direct")),
        (200, reply("generate_routes", strategy="detour")),
    ])
    state = run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())
    assert state.attempts == 2 and len(state.selected) == 3
    assert len(requests) == 3
    for headers, payload in requests:
        assert headers.startswith("POST /custom/v1/chat/completions HTTP/1.1")
        assert "Authorization: Bearer offline-test-value" in headers
        assert "offline-test-value" not in json.dumps(payload)
        assert payload["model"] == "offline-model"
        assert payload["tool_choice"] == "required"
        assert payload["parallel_tool_calls"] is False
        assert payload["messages"][0]["role"] == "system"
        assert all(tool["type"] == "function" for tool in payload["tools"])
    assert requests[0][1]["tools"][0]["function"]["name"] == "interpret_request"
    assert {t["function"]["name"] for t in requests[1][1]["tools"]} == {
        "check_feasibility", "generate_routes",
    }
    feedback = json.loads(requests[2][1]["messages"][1]["content"])
    assert feedback["history"][0]["failed_checks"] == {"obstacle_clearance": 1}
    assert feedback["attempts_remaining"] == 11


def test_obstacle_update_then_change_preference(endpoint):
    _, responses = endpoint
    responses.extend([
        (200, reply("interpret_request", obstacle_case="B", max_altitude=4, max_distance=None)),
        (200, reply("generate_routes", strategy="detour")),
        (200, reply("interpret_request", preference="clearance")),
        (200, reply("generate_routes", strategy="detour")),
    ])
    scene = load_scene(DATASETS / "case_a.json").model_copy(update={"max_distance": 23.0})
    model = configured_provider()
    first = run_agent("Use case B obstacles and limit altitude to 4 m.", scene, DATASETS, model)
    second = run_agent("Now find the greatest clearance.", first.scene, DATASETS, model)
    assert first.scene.obstacles == second.scene.obstacles == load_scene(DATASETS / "case_b.json").obstacles
    assert second.scene.max_distance == 23 and second.scene.max_altitude == 4
    assert len(scene.obstacles) == 1 and scene.max_altitude == 9
    assert first.selected[0].min_clearance_m == 0.5
    assert second.selected[0].min_clearance_m == 3
    assert first.attempts == second.attempts == 1


def test_model_can_request_proof_before_any_search(endpoint):
    _, responses = endpoint
    responses.extend([(200, reply("interpret_request")), (200, reply("check_feasibility"))])
    scene = load_scene(DATASETS / "case_c.json")
    state = run_agent(REQUEST, scene, DATASETS, configured_provider())
    assert state.proof.code == "WALL_SEPARATES_START_GOAL"
    assert state.attempts == 0 and not state.selected


def test_loop_stops_at_twelve_batches_even_when_model_keeps_searching(endpoint):
    requests, responses = endpoint
    responses.extend([(200, reply("interpret_request")), (200, reply("check_feasibility"))])
    for strategy in ["direct", "detour"] + ["astar"] * 10:
        responses.append((200, reply("generate_routes", strategy=strategy)))
    scene = load_scene(DATASETS / "case_a.json").model_copy(update={"obstacles": (), "max_distance": 8.0})
    state = run_agent(REQUEST, scene, DATASETS, configured_provider())
    assert len(requests) == 14  # one interpretation, one proof check, twelve attempts
    assert state.done and state.attempts == 12 and state.proof is None
    assert len(state.selected) == 1
    assert requests[-1][1]["tools"][0]["function"]["parameters"]["properties"]["strategy"]["enum"] == ["astar"]


def test_hosted_duplicate_is_retried_before_execution(endpoint):
    requests, responses = endpoint
    responses.append((200, reply("interpret_request")))
    for strategy in ["direct", "direct", "detour"]:
        responses.append((200, reply("generate_routes", strategy=strategy)))
    state = run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())
    assert [batch.strategy for batch in state.history] == ["direct", "detour"]
    assert len(state.selected) == 3
    for _, payload in requests[2:]:
        params = payload["tools"][0]["function"]["parameters"]
        assert params["properties"]["strategy"]["enum"] == ["detour", "astar"]
    feedback = json.loads(requests[-1][1]["messages"][1]["content"])
    assert "retry_feedback" in feedback and feedback["attempts_remaining"] == 11


def test_persistent_hosted_duplicates_stop_after_three_retries(endpoint):
    requests, responses = endpoint
    responses.append((200, reply("interpret_request")))
    responses.extend([(200, reply("generate_routes", strategy="direct"))] * 5)
    with pytest.raises(ProviderError, match="available route strategy") as error:
        run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())
    assert error.value.attempts == 1 and len(requests) == 6


def test_live_check_entry_point_using_simulated_responses(endpoint, capsys):
    _, responses = endpoint
    responses.extend([
        (200, reply("interpret_request")),
        (200, reply("generate_routes", strategy="detour")),
    ])
    live_check()
    output = capsys.readouterr().out
    assert "Case A passed" in output and "Rank 3" in output
    assert "offline-test-value" not in output


def test_timeout_becomes_a_provider_error(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.turn.time.sleep", delays.append)

    def timeout(client):
        raise TimeoutError

    monkeypatch.setattr(HTTPSConnection, "connect", timeout)
    model = OpenAIProvider("offline-model", "https://example.invalid/v1", "offline-test-value")
    with pytest.raises(ProviderError, match="Could not reach"):
        run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, model)
    assert delays == [1, 2, 4]


def test_unknown_tool_cannot_replace_interpretation(endpoint):
    _, responses = endpoint
    responses.extend([(200, reply("generate_routes", strategy="direct"))] * 4)
    with pytest.raises(ToolInputError, match="interpret_request"):
        run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())


@pytest.mark.parametrize("arguments", [
    {"max_altitude": "4"}, {"clearance": -1}, {"max_distance": 0},
    {"obstacle_case": "../other"}, {"attempts": 0}, {"goal": [1, 2, 3]},
])
def test_unsafe_or_invalid_constraint_changes_are_rejected(endpoint, arguments):
    _, responses = endpoint
    responses.extend([(200, reply("interpret_request", **arguments))] * 4)
    with pytest.raises(ToolInputError):
        run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())


@pytest.mark.parametrize("calls", [
    [], [{"type": "function", "function": {"name": "x", "arguments": "{"}}],
    [{"type": "function", "function": {"name": "x", "arguments": "[]"}}],
    [{"type": "function"}, {"type": "function"}],
])
def test_bad_model_output_is_rejected(endpoint, calls):
    _, responses = endpoint
    responses.extend([(200, {"choices": [{"message": {"tool_calls": calls}}]})] * 4)
    with pytest.raises(ProviderError, match="exactly one"):
        run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_errors_hide_credentials_and_stop_immediately(endpoint, status):
    requests, responses = endpoint
    responses.append((status, {"error": "offline-test-value"}))
    model = configured_provider()
    with pytest.raises(ProviderError, match=f"HTTP {status}") as error:
        run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, model)
    assert len(requests) == 1
    assert "offline-test-value" not in str(error.value) + repr(model)


@pytest.mark.parametrize("statuses", [(429, 503, 408), (500, 502, 504)])
def test_temporary_errors_resume_the_same_turn(endpoint, monkeypatch, caplog, statuses):
    requests, responses = endpoint
    delays = []
    monkeypatch.setattr("agent.turn.time.sleep", delays.append)
    responses.extend([
        (200, reply("interpret_request", max_altitude=4)),
        *((status, {"error": "private upstream message"}) for status in statuses),
        (200, reply("generate_routes", strategy="detour")),
    ])
    state = run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())
    assert len(requests) == 5 and delays == [1, 2, 4]
    assert all(body == requests[1][1] for _, body in requests[2:])
    assert state.attempts == 1 and len(state.selected) == 3 and state.scene.max_altitude == 4
    assert "private upstream message" not in caplog.text


def test_model_can_correct_malformed_and_disallowed_calls(endpoint):
    requests, responses = endpoint
    responses.extend([
        (200, {"choices": []}),
        (200, reply("interpret_request", clearance=-1)),
        (200, reply("interpret_request", max_altitude=4)),
        (200, reply("approve_route")),
        (200, reply("generate_routes", strategy="fly")),
        (200, reply("generate_routes", strategy="detour")),
    ])
    state = run_agent(REQUEST, load_scene(DATASETS / "case_a.json"), DATASETS, configured_provider())
    contexts = [json.loads(body["messages"][1]["content"]) for _, body in requests]
    assert [i for i, c in enumerate(contexts) if "retry_feedback" in c] == [1, 2, 4, 5]
    assert state.scene.max_altitude == 4 and state.scene.clearance == 0.5
    assert state.attempts == 1 and len(state.selected) == 3


def test_console_recovers_after_401_without_losing_scene(endpoint, monkeypatch, capsys):
    requests, responses = endpoint
    responses.extend([
        (401, {"error": "rejected-value"}),
        (200, reply("interpret_request")),
        (200, reply("generate_routes", strategy="detour")),
    ])
    monkeypatch.setattr("sys.argv", ["agent.console", "--groq"])
    monkeypatch.setenv("GROQ_API_KEY", "rejected-value")
    monkeypatch.setattr("agent.console.getpass", lambda prompt: " replacement-value ")
    commands = iter(["/trace", "/start 2 5 2", REQUEST, "/key", REQUEST, "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    console_main()
    assert len(requests) == 3
    assert "Bearer rejected-value" in requests[0][0]
    for headers, body in requests[1:]:
        assert "Bearer replacement-value" in headers
        assert json.loads(body["messages"][1]["content"])["scene"]["start"] == [2, 5, 2]
    output = capsys.readouterr().out
    assert "HTTP 401" in output and "Type /key" in output and "<-- Recommended" in output
    assert "rejected-value" not in output and "replacement-value" not in output


def test_configuration_is_explicit(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unknown")
    with pytest.raises(ProviderError, match="LLM_PROVIDER"):
        configured_provider()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        configured_provider()
    with pytest.raises(ProviderError, match="OPENAI_BASE_URL"):
        OpenAIProvider("test", "http://example.invalid/v1", "offline-test-value")


def test_obstacle_shorthand_hosted_retry_and_preserve_limits(endpoint):
    requests, responses = endpoint
    responses.extend([
        (200, reply("interpret_request")),
        (200, reply("interpret_request", obstacle_case="A")),
        (200, reply("interpret_request", obstacle_case="b", preference="shortest", max_altitude=4)),
        (200, reply("generate_routes", strategy="detour")),
    ])
    scene = load_scene(DATASETS / "case_a.json").model_copy(update={"preference": "clearance"})
    state = run_agent("Now introduce obstacle B and find the shortest route", scene,
                      DATASETS, configured_provider())
    assert state.attempts == 1 and len(requests) == 4
    assert state.scene.obstacles == load_scene(DATASETS / "case_b.json").obstacles
    assert state.scene.max_altitude == 9 and state.scene.preference == "shortest"


def test_groq_verification_with_offline_http(endpoint, monkeypatch, capsys):
    from tests.live_groq import main

    requests, responses = endpoint
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("agent.console.getpass", lambda _: "fake-groq-key")
    for changes, tool in [
        ({}, reply("generate_routes", strategy="detour")),
        ({"obstacle_case": "B", "max_altitude": 4}, reply("generate_routes", strategy="detour")),
        ({"preference": "clearance"}, reply("generate_routes", strategy="detour")),
        ({}, reply("check_feasibility")),
        ({"obstacle_case": "B", "preference": "shortest"}, reply("generate_routes", strategy="detour")),
    ]:
        responses.extend([(200, reply("interpret_request", **changes)), (200, tool)])
    responses.append((200, reply("generate_routes", strategy="astar")))
    main()
    captured = capsys.readouterr()
    assert "Groq checks passed: 6/6" in captured.out
    assert "fake-groq-key" not in captured.out + captured.err
    assert len(requests) == 11
    assert all("Host: api.groq.com" in header and "Bearer fake-groq-key" in header
               and body["model"] == "openai/gpt-oss-120b" for header, body in requests)
    params = requests[-1][1]["tools"][0]["function"]["parameters"]
    assert params["properties"]["strategy"]["enum"] == ["detour", "astar"]


def test_groq_verification_stops_on_auth_failure(endpoint, monkeypatch, capsys):
    from tests.live_groq import main

    requests, responses = endpoint
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    responses.append((401, {"message": "fake-groq-key"}))
    with pytest.raises(ProviderError, match="401") as error:
        main()
    assert len(requests) == 1
    output = capsys.readouterr()
    assert "fake-groq-key" not in output.out + output.err + str(error.value)
    assert "PASS" not in output.out


def test_groq_exclude_import_after_restart_and_null_reply(endpoint, tmp_path, monkeypatch, capsys):
    requests, responses = endpoint
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("OPENAI_MODEL", "openai/gpt-oss-120b")
    session, out = tmp_path / "session.json", tmp_path / "result.json"

    def ask(request, **arguments):
        responses.extend([(200, reply("interpret_request", **arguments)),
                          (200, reply("generate_routes", strategy="detour"))])
        assert cli_main(["--scene", str(DATASETS / "case_a.json"), "--session", str(session),
                         "--request", request, "--out", str(out)]) == 0
        return json.loads(out.read_text())

    imported = ask("find the shortest distance with obstacle B", obstacle_case="B", preference="shortest")
    assert imported["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    ask("find the shortest route", preference="shortest")
    wide = ask("now find route with max clearance", preference="clearance")
    assert wide["routes"][0]["waypoints"][1] == [1, 10, 2]
    # Reproduce the exact bad reply from Groq, then answer the retry.
    responses.append((200, reply("interpret_request", obstacle_case=None)))
    result = ask("now exclude obstacle B", obstacle_action="remove", obstacle_target="b")
    schema = requests[-3][1]["tools"][0]["function"]["parameters"]
    assert set(schema["required"]) == {"obstacle_action", "obstacle_target"}
    assert "retry_feedback" in requests[-2][1]["messages"][1]["content"]
    assert result["constraints_applied"] == {**wide["constraints_applied"], "obstacle_ids": ["O1"]}
    assert result["preference"] == "clearance"
    assert result["routes"][0]["waypoints"][1] == [1, 0, 2]
    assert "Active obstacles  O1\n" in capsys.readouterr().out
