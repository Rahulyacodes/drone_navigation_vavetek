"""Offline checks for the opt-in compatibility test, independent of model quality."""

import json
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from tests import live_ollama


def reply(name, **arguments):
    call = {"function": {"name": name, "arguments": arguments}}
    return {"message": {"tool_calls": [call]}, "eval_count": 6, "eval_duration": 500_000_000}


def test_native_requests_and_measurements(monkeypatch, capsys):
    connection = Mock()
    monkeypatch.setattr(live_ollama, "HTTPConnection", connection)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    response.read.side_effect = map(json.dumps, [
        {"version": "offline"},
        reply("interpret_request", obstacle_case="B", max_altitude=4),
        reply("interpret_request", preference="clearance"),
        reply("check_feasibility"),
        reply("generate_routes", strategy="astar"),
        {"models": [{"name": "qwen3:4b", "size": 3_200_000_000, "size_vram": 0}]},
    ])
    live_ollama.main()
    calls = connection.return_value.request.call_args_list
    assert calls[0].args == ("GET", "/api/version")
    assert calls[-1].args == ("GET", "/api/ps")
    payloads = [json.loads(c.args[2]) for c in calls if c.args[:2] == ("POST", "/api/chat")]
    assert len(payloads) == 4
    assert all(p["model"] == "qwen3:4b" for p in payloads)
    assert all(p["options"] == {"temperature": 0, "num_predict": 512, "num_ctx": 4096}
               for p in payloads)
    assert all(p["think"] is False and p["stream"] is False for p in payloads)
    assert [t["function"]["name"] for t in payloads[2]["tools"]] == [
        "generate_routes", "check_feasibility",
    ]
    message = payloads[3]["messages"][1]["content"]
    assert message.endswith("\n/no_think")
    feedback = json.loads(message.removesuffix("\n/no_think"))
    assert feedback["history"][0]["failed_checks"] == {"obstacle_clearance": 1}
    output = capsys.readouterr().out
    assert "4/4" in output and "12.0 tokens/s" in output and "3.20 GB" in output


def test_bad_decisions_fail_independently_without_extra_model_calls(monkeypatch, capsys):
    request = Mock(side_effect=[
        {"version": "offline"},
        reply("interpret_request", max_altitude=4),  # Missed the obstacle change.
        reply("interpret_request", preference="shortest"),
        reply("generate_routes", strategy="invalid"),
        reply("generate_routes", strategy="direct"),  # Repeated the rejected path.
        {"models": []},
    ])
    monkeypatch.setattr(live_ollama, "request", request)
    with pytest.raises(SystemExit) as error:
        live_ollama.main()
    assert error.value.code == 1 and request.call_count == 6
    assert "Native tools first-response checks passed: 0/4" in capsys.readouterr().out


def test_optimized_probe_changes_only_prompt_and_tool_descriptions(monkeypatch):
    def capture(optimized):
        request = Mock(side_effect=[
            {"version": "offline"},
            reply("interpret_request", obstacle_case="B", max_altitude=4),
            reply("interpret_request", preference="clearance"),
            reply("check_feasibility"),
            reply("generate_routes", strategy="detour"),
            {"models": []},
        ])
        monkeypatch.setattr(live_ollama, "request", request)
        live_ollama.main(native_only=True, optimized=optimized)
        return [call.args[1] for call in request.call_args_list if call.args[0] == "/api/chat"]

    baseline, experiment = capture(False), capture(True)
    assert len(baseline) == len(experiment) == 4
    for before, after in zip(baseline, experiment):
        prompt = after["messages"][0]["content"]
        assert len(prompt) < len(before["messages"][0]["content"])
        example = json.loads(prompt.split("<tool_call>\n")[-1].split("\n</tool_call>")[0])
        tools = {t["function"]["name"]: t["function"] for t in after["tools"]}
        Draft202012Validator(tools[example["name"]]["parameters"]).validate(example["arguments"])
        for payload in (before, after):
            del payload["messages"][0]["content"]
            for tool in payload["tools"]:
                del tool["function"]["description"]
        assert before == after


def test_optimized_probe_rejects_text_tags_and_never_switches_to_json(monkeypatch, capsys):
    text_only = {"message": {"content": '<tool_call>{"name":"check_feasibility","arguments":{}}</tool_call>'}}
    request = Mock(side_effect=[{"version": "offline"}, *([text_only] * 4), {"models": []}])
    monkeypatch.setattr(live_ollama, "request", request)
    with pytest.raises(SystemExit) as error:
        live_ollama.main(optimized=True)
    assert error.value.code == 1
    assert request.call_count == 6
    assert "Native tools (optimized prompt) first-response checks passed: 0/4" in capsys.readouterr().out


def structured(name, **arguments):
    return {"message": {"content": json.dumps({"name": name, "arguments": arguments})}}


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_missing_native_call_restarts_as_separate_json_check(monkeypatch, capsys, reason):
    request = Mock(side_effect=[
        {"version": "offline"},
        {"message": {"thinking": "PRIVATE", "content": "plain text"},
         "done_reason": reason, "eval_count": 256},
        structured("interpret_request", obstacle_case="B", max_altitude=4),
        structured("interpret_request", preference="clearance"),
        structured("check_feasibility"),
        structured("generate_routes", strategy="detour"),
        {"models": []},
    ])
    monkeypatch.setattr(live_ollama, "request", request)
    live_ollama.main()
    output = capsys.readouterr().out
    assert f"stop={reason} | generated=256" in output
    assert "PRIVATE" not in output and "plain text" not in output
    assert "Native tools: 0/1" in output and "Structured JSON first-response checks passed: 4/4" in output
    payloads = [call.args[1] for call in request.call_args_list if call.args[0] == "/api/chat"]
    assert len(payloads) == 5 and "tools" in payloads[0]
    assert all("format" in p and "tools" not in p for p in payloads[1:])
    assert all(p["options"]["num_predict"] == 256 for p in payloads[1:])
    choices = Draft202012Validator(payloads[3]["format"])
    assert choices.is_valid({"name": "check_feasibility", "arguments": {}})
    assert choices.is_valid({"name": "generate_routes", "arguments": {"strategy": "astar"}})
    assert not choices.is_valid({"name": "check_feasibility", "arguments": {"strategy": "astar"}})
    assert not choices.is_valid({"name": "invent_route", "arguments": {}})


def test_native_only_measures_all_four_even_after_cutoff(monkeypatch, capsys):
    request = Mock(side_effect=[
        {"version": "offline"},
        {"message": {"content": "PRIVATE <tool_call> interpret_request"},
         "done_reason": "length", "eval_count": 512},
        {**reply("interpret_request", preference="clearance"), "eval_count": 300,
         "done_reason": "stop"},
        reply("check_feasibility"),
        reply("generate_routes", strategy="detour"),
        {"models": []},
    ])
    monkeypatch.setattr(live_ollama, "request", request)
    with pytest.raises(SystemExit) as error:
        live_ollama.main(native_only=True)
    assert error.value.code == 1
    payloads = [c.args[1] for c in request.call_args_list if c.args[0] == "/api/chat"]
    assert len(payloads) == 4
    assert all("tools" in p and "format" not in p for p in payloads)
    assert all(p["model"] == "qwen3:4b" and p["options"]["num_predict"] == 512 for p in payloads)
    output = capsys.readouterr().out
    assert "stop=length | generated=512" in output
    assert "<tool_call>=True" in output and "</tool_call>=False" in output
    assert "PRIVATE" not in output and "Structured JSON" not in output
    assert "Native tools first-response checks passed: 3/4" in output


@pytest.mark.parametrize("bad", [
    {"message": {"content": "just text"}},
    {"message": {"content": "{broken"}},
    {**structured("check_feasibility"), "done_reason": "length"},
    structured("generate_routes", strategy="direct"),
])
def test_json_mode_rejects_invalid_or_wrong_decisions(monkeypatch, capsys, bad):
    request = Mock(side_effect=[
        {"version": "offline"}, {"message": {"content": "no native call"}},
        structured("interpret_request", max_altitude=4, obstacle_case="B"),
        structured("interpret_request", preference="clearance"),
        bad, structured("generate_routes", strategy="astar"), {"models": []},
    ])
    monkeypatch.setattr(live_ollama, "request", request)
    with pytest.raises(SystemExit) as error:
        live_ollama.main()
    assert error.value.code == 1
    assert "Structured JSON first-response checks passed: 3/4" in capsys.readouterr().out
