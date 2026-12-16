"""Run a single natural-language request against the active scene."""

from pathlib import Path

from navigation.models import Scene
from navigation.scene import SceneInputError

from .errors import ProviderError, ToolExecutionError, ToolInputError
from .events import new_log_path, run_log
from .intent import interpret_request
from .state import AgentState
from .turn import ToolChooser, run_turn


def run_agent(
    request: str, scene: Scene, scene_dir: Path, model: ToolChooser, *, log_path: Path | None = None
) -> AgentState:
    """The model chooses each action. Python owns the budget and stopping rules."""
    with run_log(log_path or new_log_path()) as log:
        log.emit("request_started", chooser=type(model).__name__)
        state = None
        try:
            active = interpret_request(request, scene, scene_dir, model, log)
            state = AgentState(request=request, scene=active)
            while not state.done:
                state = run_turn(state, model, log)
        except (ProviderError, ToolExecutionError, ToolInputError, SceneInputError) as exc:
            attempts = state.attempts if state else 0
            if not isinstance(exc, SceneInputError):
                exc.attempts = attempts
            log.emit("decision", summary="Request failed.", error=type(exc).__name__,
                     attempts=attempts)
            raise
        log.decision(state)
        return state
