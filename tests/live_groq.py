"""Opt-in Groq verification with the same model and endpoint as the console."""

import os
import warnings
from getpass import GetPassWarning
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import ValidationError

from agent.console import _groq_provider
from agent.errors import ProviderError, ToolExecutionError, ToolInputError
from agent.events import LogError, run_log
from agent.session import SessionError, load_session, save_session
from agent.state import AgentState
from agent.tools import ToolCall, call_tool
from agent.turn import ToolChooser, run_turn
from navigation.scene import SceneInputError
from providers.openai_provider import OpenAIProvider
from tests.benchmark_ollama import summarize_log
from tests.live_ollama_robustness import A, ASSIGNMENT, SCENARIOS, check_request


EXTRA = [case for case in SCENARIOS if case.name in {"wall", "obstacle-shorthand"}]


def check_replanning(model: ToolChooser, path: Path) -> None:
    """Force a real rejection even if Groq chose detour first in every full run."""
    state = AgentState(ASSIGNMENT[0].request, A)
    state = call_tool(state, ToolCall(name="generate_routes", arguments={"strategy": "direct"}))
    assert state.history[0].reports[0].failed_checks == ("obstacle_clearance",)
    state = call_tool(state, ToolCall(name="check_feasibility", arguments={}))
    with run_log(path) as log:
        updated = run_turn(state, model, log)
    strategy = updated.history[-1].strategy
    assert strategy in {"astar", "detour"} and updated.selected, "No alternative valid path"
    print(f"  PASS | direct rejected -> {strategy} | {len(updated.selected)} valid routes")


def groq_provider() -> OpenAIProvider:
    """Use the console's fixed Groq endpoint and refuse an unmasked prompt."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        try:
            return _groq_provider(os.getenv("GROQ_API_KEY") or None)
        except (GetPassWarning, EOFError):
            raise SystemExit("Use an interactive terminal for hidden key entry.") from None


def main() -> None:
    if not __debug__:
        raise SystemExit("Run without -O to enable the correctness checks.")
    model = groq_provider()
    print(f"Groq | {model.model} | native tool calls", flush=True)
    with TemporaryDirectory() as folder:
        session = Path(folder) / "session.json"
        for index, case in enumerate(ASSIGNMENT + EXTRA, 1):
            print(f"[{index}/6] {case.name} | {case.request}", flush=True)
            shared = index <= len(ASSIGNMENT)
            scene = (load_session(session) or A) if shared else case.initial
            path = Path(folder) / f"{index}.jsonl"
            updated = check_request(case, scene, model, log_path=path)
            if shared:
                save_session(session, updated)
            stats = summarize_log(path)
            strategies = stats["strategies"]
            assert all(strategies.count(s) <= 1 for s in ("direct", "detour")), "Duplicate search"
            print(f"  PASS | {case.proof or updated.preference} | {strategies} | "
                  f"{stats['calls']} calls | {stats['retries']} retries", flush=True)
        print("[6/6] Choose a new strategy after a rejected direct path", flush=True)
        check_replanning(model, Path(folder) / "replan.jsonl")
    print("Groq checks passed: 6/6")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, ValidationError, ProviderError, ToolInputError, ToolExecutionError,
            LogError, SessionError, SceneInputError) as exc:
        raise SystemExit(f"FAIL | {type(exc).__name__} | {exc}") from None
