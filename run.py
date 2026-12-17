"""Plan routes for one natural-language request and write a validated result."""

import argparse
import sys
from pathlib import Path

from jsonschema import ValidationError

from agent.display import format_result
from agent.errors import ToolExecutionError, ToolInputError
from agent.events import LogError, new_log_path
from agent.files import write_text_atomic
from agent.live import LiveSearch
from agent.loop import run_agent
from agent.results import build_result, encode_result, error_result
from agent.session import SessionError, load_saved_session, save_session
from navigation.scene import SceneInputError, load_scene
from providers import ProviderError, configured_provider


def _run(args: argparse.Namespace) -> dict:
    scene_id = (args.scene.stem if args.scene else "") or "unknown"
    attempts = 0
    try:
        if args.scene is None:
            raise SceneInputError("A scene file is required.")
        scene = load_scene(args.scene)
        scene_id = scene.id
        if not args.request.strip():
            raise SceneInputError("A non-empty navigation request is required.")
        saved = load_saved_session(args.session) if args.session else None
        if saved:
            scene = saved.scene
            scene_id = scene.id
        model = configured_provider()
        log_path = new_log_path()
        print(f"Execution log: {log_path}", file=sys.stderr)
        state = run_agent(args.request, scene, args.scene.parent, model, log_path=log_path,
                          obstacle_history=saved.obstacle_history if saved else None,
                          on_search=LiveSearch() if args.live else None)
        attempts = state.attempts
        result = build_result(state)
        # Publish only schema-valid results. An output failure leaves the session unchanged.
        write_text_atomic(args.out, encode_result(result))
        try:
            save_session(args.session, state.scene, state.obstacle_history)
        except SessionError as exc:
            return error_result(scene_id, args.request, "OTHER", str(exc), attempts)
        return result
    except (SceneInputError, SessionError) as exc:
        return error_result(scene_id, args.request, "MALFORMED_INPUT", str(exc))
    except ProviderError as exc:
        return error_result(scene_id, args.request, "LLM_FAILURE", str(exc), exc.attempts)
    except (ToolInputError, ToolExecutionError) as exc:
        # Unvalidated model output can include arbitrary strings.
        message = "The navigation tool call failed after bounded retries."
        return error_result(scene_id, args.request, "TOOL_FAILURE", message, exc.attempts)
    except LogError as exc:
        return error_result(scene_id, args.request, "OTHER", str(exc), attempts)
    except (ValidationError, ValueError, ArithmeticError):
        return error_result(scene_id, args.request, "OTHER", "Could not build a valid result.", attempts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="Input scene JSON file")
    parser.add_argument("--request", default="", help="Navigation instruction")
    parser.add_argument("--out", required=True, type=Path, help="Result JSON file")
    parser.add_argument("--session", type=Path, help="Optional saved scene settings")
    parser.add_argument("--live", action="store_true", help="Animate validated 3D routes in the terminal")
    args = parser.parse_args(argv)

    try:
        output = args.out.resolve()
        if any(path is not None and output == path.resolve() for path in (args.scene, args.session)):
            print("Use a separate --out path for the result.", file=sys.stderr)
            return 1
        result = _run(args)
        if result["status"] == "error":
            write_text_atomic(args.out, encode_result(result))
    except OSError as exc:
        print(f"Cannot write result {args.out}: {exc.strerror}", file=sys.stderr)
        return 1
    print(format_result(result))
    print(f"\nSaved  {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
