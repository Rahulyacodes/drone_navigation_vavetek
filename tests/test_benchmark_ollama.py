"""Offline verification of the benchmark and Ollama strategy filtering."""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from agent.loop import run_agent
from agent.results import build_result
from agent.state import MAX_ATTEMPTS, AgentState
from agent.tools import filter_strategies, tool_definitions
from navigation.models import Scene
from providers.ollama_provider import OllamaProvider
from tests import benchmark_ollama as bench
from tests.live_ollama_robustness import A, DATASETS, OPEN


def reply(name, **arguments):
    decision = json.dumps({"name": name, "arguments": arguments})
    return json.dumps({"done": True, "message": {"content": decision},
                       "prompt_eval_count": 123, "eval_count": 19}).encode()


def route(strategy):
    return reply("generate_routes", strategy=strategy)


@pytest.mark.parametrize("history,allowed", [
    ([], {"direct", "astar", "detour"}),
    (["direct"], {"detour", "astar"}),
    (["detour"], {"direct", "astar"}),
    (["astar"], {"direct", "detour"}),
    (["astar", "direct"], {"detour"}),
    (["detour", "direct", "astar"], {"astar"}),
])
def test_filter_preserves_a_search_and_does_not_mutate_tools(history, allowed):
    tools = tool_definitions(AgentState("Find routes.", A))
    original = deepcopy(tools)
    context = {"history": [{"strategy": s} for s in history]}
    filtered = filter_strategies(context, tools)
    assert tools == original
    assert [t["name"] for t in filtered] == ["generate_routes", "check_feasibility"]
    assert set(filtered[0]["parameters"]["properties"]["strategy"]["enum"]) == allowed
    assert filtered[1] == tools[1]


def test_filtered_search_reaches_three_routes_only_after_repeating_astar(monkeypatch):
    scene = Scene(
        id="offset-walls", bounds={"min": [0, 0, 0], "max": [20, 20, 10]},
        start=[1, 11, 2], goal=[19, 1, 8], max_altitude=10, max_distance=30, clearance=0.5,
        obstacles=[
            {"id": "left", "min": [5, 2, 0], "max": [7, 12, 10]},
            {"id": "right", "min": [12, 8, 0], "max": [14, 18, 10]},
        ],
    )
    monkeypatch.delenv("OLLAMA_FILTER_STRATEGIES", raising=False)
    mock = Mock(side_effect=[
        reply("interpret_request"), route("direct"), route("detour"),
        route("astar"), route("astar"), route("astar"),
    ])
    monkeypatch.setattr(OllamaProvider, "_post", mock)
    state = run_agent("Find three routes.", scene, DATASETS, OllamaProvider.from_env())
    assert [a.strategy for a in state.history] == ["direct", "detour", "astar", "astar", "astar"]
    assert len(state.selected) == 3
    assert state.history[-1].reports[0] in state.selected
    for call in mock.call_args_list[-3:]:
        schema = call.args[0]["format"]
        assert schema["properties"]["arguments"]["properties"]["strategy"]["enum"] == ["astar"]


def test_filtered_search_rejects_a_repeated_direct_call_without_spending_an_attempt(monkeypatch):
    monkeypatch.setattr(OllamaProvider, "_post", Mock(side_effect=[
        reply("interpret_request"), route("direct"), route("direct"), route("detour"),
    ]))
    state = run_agent("Find three routes.", A, DATASETS, OllamaProvider())
    assert [a.strategy for a in state.history] == ["direct", "detour"]
    assert len(state.selected) == 3


def test_filtered_search_exhausts_budget_without_claiming_infeasibility(monkeypatch):
    # With exactly the straight-line distance available, all detours are too long.
    scene = OPEN.model_copy(update={"max_distance": 9.0})
    monkeypatch.setattr(OllamaProvider, "_post", Mock(side_effect=[
        reply("interpret_request"), route("direct"), route("detour"),
        *([route("astar")] * (MAX_ATTEMPTS - 2)),
    ]))
    state = run_agent("Find three routes.", scene, DATASETS, OllamaProvider(filtered_search=True))
    result = build_result(state)
    assert state.attempts == MAX_ATTEMPTS
    assert result["status"] == "partial" and len(result["routes"]) == 1
    assert result["shortfall"]["kind"] == "budget_exhausted"


def scripted_search(order, fallback):
    def decide(payload):
        schema = payload["format"]
        choice = schema.get("anyOf", [schema])[0]["properties"]
        if choice["name"]["enum"] == ["interpret_request"]:
            return reply("interpret_request", preference="shortest")
        allowed = choice["arguments"]["properties"]["strategy"]["enum"]
        context = json.loads(payload["messages"][1]["content"].removesuffix("\n/no_think"))
        count = len(context["history"])
        for strategy in (order[count], *fallback):
            if strategy in allowed:
                return route(strategy)
        pytest.fail("No available strategy")

    return Mock(side_effect=decide)


def test_open_scene_comparison_keeps_baseline_independent_of_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("OLLAMA_FILTER_STRATEGIES", "1")
    case = next(c for c in bench.CASES if c.name == "open")

    order = ["direct"] * 9 + ["astar", "detour"]
    monkeypatch.setattr(OllamaProvider, "_post", scripted_search(order, ["detour"]))
    baseline = bench.measure(case, False, tmp_path / "baseline.jsonl")
    filtered = bench.measure(case, True, tmp_path / "filtered.jsonl")
    assert baseline["passed"] and filtered["passed"]
    assert (baseline["calls"], baseline["repeats"]) == (12, 8)
    assert (filtered["calls"], filtered["repeats"]) == (3, 0)


def test_case_a_replay_keeps_the_same_routes(monkeypatch, tmp_path):
    # Simulate a model preferring A* first, then a direct route, then detours.
    order = ["astar", "astar", "astar", "direct", "detour"]
    monkeypatch.setattr(OllamaProvider, "_post", scripted_search(order, ["direct", "detour"]))
    results = []
    for experiment in (False, True):
        model = bench.MeasuredOllama(filtered_search=experiment)
        log = tmp_path / f"{experiment}.jsonl"
        state = run_agent("find me the fastest route among all", A, DATASETS, model, log_path=log)
        metrics = bench.summarize_log(log)
        assert metrics["calls"] == (4 if experiment else 6)
        assert metrics["repeats"] == (0 if experiment else 2)
        assert metrics["strategies"] == (["astar", "direct", "detour"] if experiment else
                                         ["astar", "astar", "astar", "direct", "detour"])
        results.append(build_result(state))
    assert results[0]["routes"] == results[1]["routes"]
    assert results[0]["recommended_route_id"] == results[1]["recommended_route_id"] == "R1"


@pytest.mark.parametrize("setting,mode", [(None, "filtered"), ("1", "filtered"), ("0", "baseline")])
def test_single_benchmark_uses_configured_policy(monkeypatch, capsys, setting, mode):
    if setting is None:
        monkeypatch.delenv("OLLAMA_FILTER_STRATEGIES", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_FILTER_STRATEGIES", setting)
    monkeypatch.setattr(bench, "CASES", bench.CASES[:1])
    monkeypatch.setattr(OllamaProvider, "_post", scripted_search(["direct", "direct", "detour"], ["detour"]))
    assert bench.run(compare=False) == 0
    row = json.loads(capsys.readouterr().out.splitlines()[1])
    assert row["mode"] == mode
    assert row["repeats"] == (1 if mode == "baseline" else 0)


def test_benchmark_covers_all_cases_and_both_modes(monkeypatch, capsys):
    replies = []
    for case in bench.CASES:
        for _ in range(2):
            replies.extend([reply("interpret_request", **case.changes),
                            reply("check_feasibility") if case.proof else route("detour")])
    monkeypatch.setattr(OllamaProvider, "_post", Mock(side_effect=replies))
    assert bench.run(compare=True) == 0
    output = capsys.readouterr().out.splitlines()
    rows = [json.loads(line) for line in output if line.startswith("{")]
    reports = [json.loads(line.removeprefix("Summary ")) for line in output if line.startswith("Summary ")]
    assert [r["mode"] for r in rows[:4]] == ["baseline", "filtered", "filtered", "baseline"]
    assert len(reports) == 2
    for report in reports:
        assert report["passed"] == report["requests"] == 6
        assert report["calls"] == 12 and report["retries"] == report["repeats"] == 0
        assert report["input_tokens"] == 12 * 123 and report["output_tokens"] == 12 * 19


def test_retry_and_missing_token_data_are_visible(monkeypatch, tmp_path):
    monkeypatch.setattr(OllamaProvider, "_post", Mock(side_effect=[
        b"invalid", reply("interpret_request"), route("detour"),
    ]))
    row = bench.measure(bench.CASES[0], False, tmp_path / "retry.jsonl")
    assert row["passed"] and row["calls"] == 3 and row["retries"] == 1
    assert row["input_tokens"] is None and row["output_tokens"] is None
    assert bench.summary([row])["input_tokens"] is None


def test_incorrect_interpretation_fails_benchmark(monkeypatch, capsys):
    monkeypatch.setattr(bench, "CASES", bench.CASES[1:2])
    monkeypatch.setattr(OllamaProvider, "_post", Mock(side_effect=[
        reply("interpret_request"), route("detour"),
    ]))
    assert bench.run(compare=False) == 1
    assert '"passed": 0' in capsys.readouterr().out


def test_incomplete_log_is_not_a_completed_measurement(tmp_path):
    path = tmp_path / "incomplete.jsonl"
    path.write_text('{"event":"request_started"}\n')
    with pytest.raises(ValueError, match="complete"):
        bench.summarize_log(path)
