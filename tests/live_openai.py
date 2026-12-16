"""Opt-in Case A check. Requires network access and may incur API charges."""

from pathlib import Path

from agent.errors import ToolExecutionError
from agent.events import LogError
from agent.loop import run_agent
from agent.tools import ToolInputError
from navigation.scene import SceneInputError, load_scene
from providers import ProviderError, configured_provider


def main() -> None:
    folder = Path(__file__).resolve().parents[1] / "datasets"
    scene = load_scene(folder / "case_a.json")
    request = "Find three routes and recommend the shortest."
    state = run_agent(request, scene, folder, configured_provider())
    print(f"Feasibility checked: {state.feasibility_checked}")
    for i, attempt in enumerate(state.history, 1):
        print(f"Attempt {i}: {attempt.summary()}")
    if state.scene != scene:
        raise SystemExit("Case A failed: the model changed unrelated constraints.")
    if len(state.selected) != 3:
        raise SystemExit("Case A failed: expected three distinct routes.")
    for rank, metrics in enumerate(state.context()["ranked_routes"], 1):
        print(f"Rank {rank}: {metrics}")
    print("Case A passed.")


if __name__ == "__main__":
    try:
        main()
    except (ProviderError, ToolInputError, ToolExecutionError, SceneInputError, LogError) as exc:
        raise SystemExit(str(exc)) from None
