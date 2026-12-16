"""Opt-in local check of three connected requests with real planning and validation."""

from pathlib import Path
from time import perf_counter

from agent.errors import ProviderError, ToolExecutionError, ToolInputError
from agent.events import LogError
from agent.loop import run_agent
from agent.results import build_result, encode_result
from navigation.scene import SceneInputError, load_scene
from providers.ollama_provider import OllamaProvider


DATASETS = Path(__file__).resolve().parents[1] / "datasets"


def main() -> None:
    model = OllamaProvider.from_env()
    print(f"Local agent | {model.model} | structured JSON", flush=True)
    scene = load_scene(DATASETS / "case_a.json").model_copy(update={"max_distance": 23.0})
    obstacles = load_scene(DATASETS / "case_b.json").obstacles
    checks = [
        ("Now recommend the route with the greatest gap.", {"preference": "clearance"}),
        ("Use case B obstacles and limit altitude to 4 m.", {"obstacles": obstacles, "max_altitude": 4.0}),
        ("Now limit the maximum travel distance to 6 metres.", {"max_distance": 6.0}),
    ]
    for index, (request, changes) in enumerate(checks, 1):
        print(f"[{index}/{len(checks)}] {request}", flush=True)
        start = perf_counter()
        state = run_agent(request, scene, DATASETS, model)
        result = build_result(state)
        encode_result(result)  # Validate the assignment schema without writing a result file.
        expected = scene.model_copy(update=changes)
        if state.scene != expected:
            differences = [
                f"{key} expected {value!r}, got {getattr(state.scene, key)!r}"
                for key, value in expected if getattr(state.scene, key) != value
            ]
            raise SystemExit("FAIL | Unexpected settings | " + ", ".join(differences))
        if index == 3:
            if not state.proof or state.proof.code != "DISTANCE_LIMIT" or state.selected:
                raise SystemExit("FAIL | Expected a proven distance shortfall and no routes.")
        elif result["status"] != "ok" or len(state.selected) != 3:
            raise SystemExit("FAIL | Expected three distinct valid routes.")
        scene = state.scene
        strategies = [attempt.strategy for attempt in state.history]
        print(f"  PASS | {perf_counter() - start:.2f} s | {result['status']} | {scene.preference} | {strategies}")
        print(f"  {result['explanation']}", flush=True)
    print("Local agent checks passed: 3/3")


if __name__ == "__main__":
    try:
        main()
    except (ProviderError, ToolInputError, ToolExecutionError, SceneInputError, LogError) as exc:
        raise SystemExit(f"FAIL | {exc}") from None
