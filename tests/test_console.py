"""Exercise interactive requests offline with a scripted tool chooser."""

from unittest.mock import Mock

import pytest

from agent.console import DEFAULT_SCENE, interact, main
from agent.tools import ToolCall
from providers import ProviderError


@pytest.mark.parametrize("bad_key", ["  ", "Bearer test-value", '"test-value"', "test-value\x1b"])
def test_malformed_pastes_are_rejected_locally(monkeypatch, bad_key):
    monkeypatch.setattr("sys.argv", ["agent.console", "--groq"])
    monkeypatch.setenv("GROQ_API_KEY", bad_key)
    with pytest.raises(ProviderError, match="Paste only") as error:
        main()
    assert "test-value" not in str(error.value)


def type_commands(monkeypatch, *commands):
    inputs = iter((*commands, "/quit"))
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))


def test_follow_up_uses_previous_settings_and_shows_routes(monkeypatch, capsys):
    first = "Use case B obstacles and limit altitude to 4 m."
    second = "Now recommend the route with the greatest clearance."
    type_commands(monkeypatch, "/trace", first, second)
    model = Mock()
    detour = ToolCall(name="generate_routes", arguments={"strategy": "detour"})
    model.choose_tool.side_effect = [
        ToolCall(name="interpret_request", arguments={"obstacle_case": "B", "max_altitude": 4}),
        detour,
        ToolCall(name="interpret_request", arguments={"preference": "clearance"}),
        detour,
    ]
    interact(DEFAULT_SCENE, model)
    contexts = [call.args[0] for call in model.choose_tool.call_args_list]
    assert [c["request"] for c in contexts] == [first, first, second, second]
    assert contexts[-1]["scene"]["max_altitude"] == 4
    assert len(contexts[-1]["scene"]["obstacles"]) == 2
    assert contexts[-1]["history"] == []
    output = capsys.readouterr().out
    assert "Model input:" in output and '"strategy":"detour"' in output
    assert "1 R1 10.071 m 0.500 m 4 <-- Recommended" in " ".join(output.split())
    assert "1 R1 18.000 m 3.000 m 4 <-- Recommended" in " ".join(output.split())
    assert "(1.0, 5.0, 2.0) -> (1.0, 10.0, 2.0)" in output


def test_point_edits_are_local_and_resettable(monkeypatch, capsys, tmp_path):
    path = tmp_path / "my_scene.json"
    source = DEFAULT_SCENE.read_bytes()
    path.write_bytes(source)
    type_commands(
        monkeypatch, "/start 2 4 2", "/goal 8 1 3", "/goal nan 1 0",
        "/scene", "/reset", f"/load {DEFAULT_SCENE.with_name('case_c.json')}", "/help",
    )
    model = Mock()
    interact(path, model)
    model.choose_tool.assert_not_called()
    assert path.read_bytes() == source
    output = capsys.readouterr().out
    assert "three finite numbers" in output
    assert output.count("(2.0, 4.0, 2.0) -> (8.0, 1.0, 3.0)") == 2
    assert output.count("Scene A  |  (1.0, 5.0, 2.0)") == 2
    assert "Scene C" in output


def test_failed_request_leaves_previous_scene_active(monkeypatch, capsys, tmp_path):
    type_commands(monkeypatch, "Lower altitude to 4", f"/load {tmp_path}/missing.json", "Try again")
    model = Mock()
    model.choose_tool.side_effect = [
        ToolCall(name="interpret_request", arguments={"max_altitude": 4}),
        ProviderError("Model endpoint returned HTTP 403"),
        ToolCall(name="interpret_request", arguments={}),
        ToolCall(name="generate_routes", arguments={"strategy": "detour"}),
    ]
    interact(DEFAULT_SCENE, model)
    assert model.choose_tool.call_args_list[2].args[0]["scene"]["max_altitude"] == 9
    output = capsys.readouterr().out
    assert "HTTP 403" in output and "Cannot read" in output
    assert "<-- Recommended" in output


def test_custom_goal_has_an_explanation_when_blocked(monkeypatch, capsys):
    type_commands(monkeypatch, "/goal 5 5 2", "Find a route")
    model = Mock()
    model.choose_tool.side_effect = [
        ToolCall(name="interpret_request", arguments={}),
        ToolCall(name="check_feasibility", arguments={}),
    ]
    interact(DEFAULT_SCENE, model)
    output = capsys.readouterr().out
    assert "INFEASIBLE" in output and "Goal" in output and "Recommended" not in output


@pytest.mark.parametrize("from_env", [False, True])
def test_groq_shortcut_keeps_key_out_of_output(monkeypatch, capsys, from_env):
    monkeypatch.setattr("sys.argv", ["agent.console", "--groq"])
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-value")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    if from_env:
        monkeypatch.setenv("GROQ_API_KEY", "offline-value")
    prompt = Mock(return_value="offline-value")
    monkeypatch.setattr("agent.console.getpass", prompt)
    run = Mock()
    monkeypatch.setattr("agent.console.interact", run)
    main()
    provider = run.call_args.args[1]
    assert prompt.call_count == int(not from_env)
    assert provider.api_key == "offline-value"
    assert provider.base_url == "https://api.groq.com/openai/v1"
    assert "offline-value" not in capsys.readouterr().out + repr(provider)
