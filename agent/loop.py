"""Run a single natural-language request against the active scene."""

from pathlib import Path

from navigation.models import Scene

from .intent import interpret_request
from .state import AgentState
from .turn import ToolChooser, run_turn


def run_agent(
    request: str, scene: Scene, scene_dir: Path, model: ToolChooser
) -> AgentState:
    """The model chooses each action. Python owns the budget and stopping rules."""
    active = interpret_request(request, scene, scene_dir, model)
    state = AgentState(request=request, scene=active)
    # Each successful turn spends one of 12 attempts or uses the one-off
    # feasibility check. The model cannot extend this budget.
    while not state.done:
        state = run_turn(state, model)
    return state
