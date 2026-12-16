"""One decision and its resulting state, independent of the LLM provider."""

import logging
import time
from typing import Callable, Protocol, TypeVar

from .errors import ModelResponseError, TemporaryProviderError, ToolExecutionError, ToolInputError
from .state import AgentState
from .tools import ToolCall, call_tool, tool_definitions


MAX_RETRIES = 3
Result = TypeVar("Result")
logger = logging.getLogger(__name__)


class ToolChooser(Protocol):
    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        """Choose one available tool using the request and planning feedback."""
        ...


def run_decision(
    model: ToolChooser, context: dict, tools: list[dict], execute: Callable[[ToolCall], Result]
) -> Result:
    """Share one retry limit across choosing, validating and executing a call."""
    call = None
    retries = 0
    while True:
        try:
            if call is None:
                call = model.choose_tool(context, tools)
            return execute(call)
        except (ToolInputError, ModelResponseError, TemporaryProviderError, ToolExecutionError) as exc:
            if retries >= MAX_RETRIES:
                raise
            retries += 1
            if isinstance(exc, (ToolInputError, ModelResponseError)):
                # Never pass raw model output or exception text back into the prompt.
                call = None
                reason = "Previous call was invalid. Choose one listed tool and follow its JSON schema."
                context = {**context, "retry_feedback": reason}
            else:
                # On an execution failure, reuse the validated choice and the same state.
                reason = str(exc)
            logger.warning("Retry %d/%d. %s", retries, MAX_RETRIES, reason)
            if isinstance(exc, TemporaryProviderError):
                time.sleep(2 ** (retries - 1))


def run_turn(state: AgentState, model: ToolChooser) -> AgentState:
    """Ask for one decision. Completed requests need no further model calls."""
    if state.done:
        return state
    return run_decision(
        model, state.context(), tool_definitions(state), lambda call: call_tool(state, call)
    )
