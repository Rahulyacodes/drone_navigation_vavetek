"""Run a single natural-language request against the active scene."""

from collections.abc import Callable
from pathlib import Path

from navigation.models import Scene
from navigation.scene import SceneInputError

from .errors import ProviderError, ToolExecutionError, ToolInputError
from .events import new_log_path, run_log
from .intent import interpret_with_history
from .obstacles import ObstacleHistory
from .state import AgentState
from .tools import ToolCall
from .turn import ToolChooser, run_turn


def run_agent(
    request: str, scene: Scene, scene_dir: Path, model: ToolChooser, *,
    obstacle_history: ObstacleHistory | None = None,
    log_path: Path | None = None, on_search: Callable[[AgentState], None] | None = None,
) -> AgentState:
    """The model chooses search actions. Python verifies feasibility and owns the budget."""
    with run_log(log_path or new_log_path()) as log:
        log.emit("request_started", chooser=type(model).__name__)
        state = None
        try:
            active, history = interpret_with_history(
                request, scene, scene_dir, model, log, obstacle_history
            )
            state = AgentState(request=request, scene=active, obstacle_history=history)
            if on_search:
                on_search(state)
            while not state.done:
                state = run_turn(state, model, log)
                # A rejected batch is not a proof. If the model skipped the check,
                # verify the scene once before spending more attempts on it.
                if not state.feasibility_checked and not state.selected:
                    log.emit("automatic_check", tool="check_feasibility", attempt=state.attempts)
                    check = ToolCall(name="check_feasibility", arguments={})
                    state = run_turn(state, model, log, call=check)
                if on_search:
                    on_search(state)
        except (ProviderError, ToolExecutionError, ToolInputError, SceneInputError) as exc:
            attempts = state.attempts if state else 0
            if not isinstance(exc, SceneInputError):
                exc.attempts = attempts
            log.emit("decision", summary="Request failed.", error=type(exc).__name__,
                     attempts=attempts)
            raise
        log.decision(state)
        return state
