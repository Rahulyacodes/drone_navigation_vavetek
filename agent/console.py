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
from providers.openai_provider import AuthenticationError, OpenAIProvider

from .display import format_result
from .errors import ToolExecutionError
from .events import LogError, new_log_path
from .live import LiveSearch
from .loop import run_agent
from .results import build_result
from .session import SessionError, load_saved_session, save_session
from .state import AgentState
from .tools import ToolCall, ToolInputError
from .turn import ToolChooser


DEFAULT_SCENE = Path(__file__).resolve().parents[1] / "datasets" / "case_a.json"
GROQ_URL = "https://api.groq.com/openai/v1"
HELP = """Type a navigation request, for example: Find three routes and prefer the shortest.
Local commands (no model call):
  /scene          Show the current constraints and obstacle coordinates
  /start X Y Z    Set the starting point, e.g. /start 1 2 2
  /goal X Y Z     Set the destination, e.g. /goal 9 8 2
  /load PATH      Load another scene, e.g. /load datasets/case_c.json
  /reset          Restore the last loaded scene
  /trace          Toggle model input and available tools
  /key            Replace the Groq key at a hidden prompt
  /help           Show commands
  /quit           Exit the console"""


def _groq_provider(key: str | None = None) -> OpenAIProvider:
    if key is None:
        key = getpass("Groq API key (hidden): ")
    key = key.strip()
    if not key or not key.isascii() or not key.isprintable() or any(c in key for c in " \"'"):
        raise ProviderError("Paste only the Groq key, without quotes, spaces or a Bearer prefix.")
    return OpenAIProvider("openai/gpt-oss-120b", GROQ_URL, key)


def _uses_groq(model: ToolChooser) -> bool:
    return isinstance(model, OpenAIProvider) and model.base_url.rstrip("/") == GROQ_URL


@dataclass
class ConsoleChooser:
    """Display the decisions made by the same provider used by the agent."""

    model: ToolChooser
    trace: bool = False
    view: LiveSearch | None = None

    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        if self.trace:
            if self.view:
                self.view.clear()
            print("Model input:", json.dumps(context, indent=2))
            print("Available tools:", ", ".join(tool["name"] for tool in tools))
        call = self.model.choose_tool(context, tools)
        if self.view:
            self.view.clear()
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
    print("\n" + format_result(build_result(state), all_paths=True))
    print("\nApplied scene")
    show_scene(state.scene)
    for i, attempt in enumerate(state.history, 1):
        summary = attempt.summary()
        print(f"Attempt {i} ({attempt.strategy})  {summary['valid']}/{summary['candidates']} valid")
        if summary["failed_checks"]:
            print("  Failed checks:", summary["failed_checks"])


def _set_point(scene: Scene, field: str, coordinates: str) -> Scene:
    try:
        point = [float(value) for value in coordinates.split()]
        return Scene.model_validate({**scene.model_dump(), field: point})
    except ValueError:
        raise SceneInputError(f"Use /{field} X Y Z with three finite numbers") from None


def interact(path: Path, model: ToolChooser, session_path: Path | None = None, *, live: bool = False) -> None:
    scene = original = load_scene(path)
    history = None
    chooser = ConsoleChooser(model)
    print(HELP)
    if session_path is not None:
        saved = load_saved_session(session_path)
        if saved is not None:
            scene, history = saved.scene, saved.obstacle_history
            print(f"Resumed session {session_path}")
        else:
            print(f"New session. Changes will be saved to {session_path}")
    show_scene(scene)
    while True:
        try:
            request = input("\nYou> ").strip()
            if not request:
                continue
            if request.startswith("gsk_"):
                print("Use /key by itself. Enter the key only at the hidden prompt.")
                continue
            if not request.startswith("/"):
                log_path = new_log_path()
                print(f"Execution log: {log_path}")
                chooser.view = LiveSearch() if live else None
                state = run_agent(request, scene, path.parent, chooser, log_path=log_path,
                                  on_search=chooser.view, obstacle_history=history)
                save_session(session_path, state.scene, state.obstacle_history)
                scene, history = state.scene, state.obstacle_history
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
            if command == "/key":
                if not _uses_groq(chooser.model):
                    print("Key replacement is available only for Groq.")
                elif argument:
                    print("Type /key alone, then paste the key at the hidden prompt.")
                else:
                    chooser.model = _groq_provider()
                    print("Groq key updated for this session. Enter your request again.")
                continue
            if command == "/scene":
                show_scene(scene)
                continue
            new_path, new_original = path, original
            if command == "/load":
                new_path = Path(argument.strip()).expanduser()
                updated = new_original = load_scene(new_path)
            elif command == "/reset":
                updated = original
            elif command in ("/start", "/goal"):
                updated = _set_point(scene, command[1:], argument)
            else:
                print("Unknown command. Type /help for options.")
                continue
            # Keep the current scene and reset target if saving fails.
            new_history = None if command in ("/load", "/reset") else history
            save_session(session_path, updated, new_history)
            history = new_history
            path, original, scene = new_path, new_original, updated
            show_scene(scene)
        except AuthenticationError as exc:
            print(exc)
            if _uses_groq(chooser.model):
                print("Type /key to enter a valid Groq key without resetting your scene.")
        except (SceneInputError, SessionError, ToolInputError, ToolExecutionError,
                ProviderError, LogError) as exc:
            print(f"Request failed. {exc}")
        except (EOFError, KeyboardInterrupt):
            print()
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--session", type=Path, help="Save and resume scene settings in a JSON file")
    parser.add_argument("--groq", action="store_true", help="Use Groq with GPT-OSS 120B")
    parser.add_argument("--live", action="store_true", help="Animate validated 3D routes in the terminal")
    args = parser.parse_args()
    if args.groq:
        model = _groq_provider(os.getenv("GROQ_API_KEY") or None)
    else:
        model = configured_provider()
    provider = "Groq" if _uses_groq(model) else type(model).__name__.removesuffix("Provider")
    print(f"Provider {provider}  |  Model {model.model}")
    interact(args.scene, model, args.session, live=args.live)


if __name__ == "__main__":
    try:
        main()
    except (SceneInputError, SessionError, ProviderError) as exc:
        raise SystemExit(str(exc)) from None
    except (EOFError, KeyboardInterrupt):
        print()
