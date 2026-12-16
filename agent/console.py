"""Interactive navigation console for inspecting model calls and route results."""

import argparse
import json
import os
from dataclasses import dataclass
from getpass import getpass
from pathlib import Path

from navigation.models import Scene
from navigation.scene import SceneInputError, load_scene
from providers import ProviderError, configured_provider
from providers.openai_provider import OpenAIProvider

from .loop import run_agent
from .state import AgentState
from .tools import ToolCall, ToolInputError
from .turn import ToolChooser


DEFAULT_SCENE = Path(__file__).resolve().parents[1] / "datasets" / "case_a.json"
HELP = """Type a navigation request, for example: Find three routes and prefer the shortest.
Local commands (no model call):
  /scene          Show the current constraints and obstacle coordinates
  /start X Y Z    Set the starting point, e.g. /start 1 2 2
  /goal X Y Z     Set the destination, e.g. /goal 9 8 2
  /load PATH      Load another scene, e.g. /load datasets/case_c.json
  /reset          Restore the last loaded scene
  /trace          Toggle model input and available tools
  /help           Show commands
  /quit           Exit without saving changes"""


@dataclass
class ConsoleChooser:
    """Display the decisions made by the same provider used by the agent."""

    model: ToolChooser
    trace: bool = False

    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        if self.trace:
            print("Model input:", json.dumps(context, indent=2))
            print("Available tools:", ", ".join(tool["name"] for tool in tools))
        call = self.model.choose_tool(context, tools)
        print("Model chose", call.model_dump_json())
        return call


def show_scene(scene: Scene) -> None:
    print(f"Scene {scene.id}  |  {scene.start} -> {scene.goal}  |  {scene.preference}")
    print(f"Bounds {scene.bounds.min} to {scene.bounds.max}")
    print(
        f"Altitude cap {scene.max_altitude:g} m  |  Distance limit {scene.max_distance:g} m"
        f"  |  Required clearance {scene.clearance:g} m"
    )
    for box in scene.obstacles:
        print(f"  {box.id}  {box.min} to {box.max}")


def show_result(state: AgentState) -> None:
    print("\nPython applied")
    show_scene(state.scene)
    for i, attempt in enumerate(state.history, 1):
        summary = attempt.summary()
        print(f"Attempt {i} ({attempt.strategy})  {summary['valid']}/{summary['candidates']} valid")
        if summary["failed_checks"]:
            print("  Failed checks:", summary["failed_checks"])
    if state.proof:
        print("Infeasible.", state.proof.reason)
        return
    if len(state.selected) < 3:
        print(f"Search budget exhausted. Found {len(state.selected)} distinct valid routes.")
    for rank, route in enumerate(state.selected, 1):
        label = " (recommended)" if rank == 1 else ""
        gap = route.min_clearance_m
        clearance = "no obstacles" if gap is None else f"{gap:.3f} m"
        print(f"Rank {rank}{label}  |  Length {route.length_m:.3f} m  |  Clearance {clearance}")
        print("  " + " -> ".join(map(str, route.waypoints)))


def _set_point(scene: Scene, field: str, coordinates: str) -> Scene:
    try:
        point = [float(value) for value in coordinates.split()]
        return Scene.model_validate({**scene.model_dump(), field: point})
    except ValueError:
        raise SceneInputError(f"Use /{field} X Y Z with three finite numbers") from None


def interact(path: Path, model: ToolChooser) -> None:
    scene = original = load_scene(path)
    chooser = ConsoleChooser(model)
    print(HELP)
    show_scene(scene)
    while True:
        try:
            request = input("\nYou> ").strip()
            if not request:
                continue
            if not request.startswith("/"):
                state = run_agent(request, scene, path.parent, chooser)
                scene = state.scene
                show_result(state)
                continue

            command, _, argument = request.partition(" ")
            if command == "/quit":
                return
            if command == "/help":
                print(HELP)
                continue
            if command == "/trace":
                chooser.trace = not chooser.trace
                print("Trace on" if chooser.trace else "Trace off")
                continue
            if command == "/load":
                new_path = Path(argument.strip()).expanduser()
                scene = original = load_scene(new_path)
                path = new_path
            elif command == "/reset":
                scene = original
            elif command in ("/start", "/goal"):
                scene = _set_point(scene, command[1:], argument)
            elif command != "/scene":
                print("Unknown command. Type /help for options.")
                continue
            show_scene(scene)
        except (SceneInputError, ToolInputError, ProviderError) as exc:
            print(f"Request failed. {exc}")
        except (EOFError, KeyboardInterrupt):
            print()
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--groq", action="store_true", help="Use Groq with GPT-OSS 120B")
    args = parser.parse_args()
    if args.groq:
        key = os.getenv("GROQ_API_KEY") or getpass("Groq API key (hidden): ")
        if not key.strip():
            raise SystemExit("A Groq API key is required.")
        model = OpenAIProvider("openai/gpt-oss-120b", "https://api.groq.com/openai/v1", key.strip())
    else:
        model = configured_provider()
    interact(args.scene, model)


if __name__ == "__main__":
    try:
        main()
    except (SceneInputError, ProviderError) as exc:
        raise SystemExit(str(exc)) from None
    except (EOFError, KeyboardInterrupt):
        print()
