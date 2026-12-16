"""One decision and its resulting state, independent of the LLM provider."""

from typing import Protocol

from .state import AgentState
from .tools import ToolCall, call_tool, tool_definitions


class ToolChooser(Protocol):
    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        """Choose one available tool using the request and planning feedback."""
        ...


def run_turn(state: AgentState, model: ToolChooser) -> AgentState:
    """Ask for one decision. Completed requests need no further model calls."""
    if state.done:
        return state
    call = model.choose_tool(state.context(), tool_definitions(state))
    return call_tool(state, call)
