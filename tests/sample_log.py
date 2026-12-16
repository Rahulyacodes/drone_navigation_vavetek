"""Generate a real Case A execution log with offline choices and one injected failure."""

from pathlib import Path
from unittest.mock import patch

from agent.console import DEFAULT_SCENE
from agent.events import new_log_path
from agent.loop import run_agent
from agent.tools import ToolCall
from navigation.planner import generate_routes
from navigation.scene import load_scene


class OfflineChooser:
    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        if tools[0]["name"] == "interpret_request":
            return ToolCall(name="interpret_request", arguments={"preference": "shortest"})
        if not context["feasibility_checked"]:
            return ToolCall(name="check_feasibility", arguments={})
        strategy = "detour" if context["history"] else "direct"
        return ToolCall(name="generate_routes", arguments={"strategy": strategy})


def generate_sample(path: Path) -> None:
    first_call = True

    def fail_once(scene, strategy, *, seed):
        nonlocal first_call
        if first_call:
            first_call = False
            raise RuntimeError("Simulated planner failure")
        return generate_routes(scene, strategy, seed=seed)

    with patch("agent.tools.generate_routes", side_effect=fail_once):
        run_agent(
            "Find three routes and recommend the shortest.", load_scene(DEFAULT_SCENE),
            DEFAULT_SCENE.parent, OfflineChooser(), log_path=path,
        )


if __name__ == "__main__":
    path = new_log_path()
    generate_sample(path)
    print(f"Offline execution log: {path}")
