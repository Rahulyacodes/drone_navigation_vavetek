"""One decision and its resulting state, independent of the LLM provider."""

import logging
import time
from typing import Callable, Protocol, TypeVar

from .errors import ModelResponseError, TemporaryProviderError, ToolExecutionError, ToolInputError
from .events import RunLog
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
    model: ToolChooser, context: dict, tools: list[dict], execute: Callable[[ToolCall], Result],
    log: RunLog = RunLog(), *, call: ToolCall | None = None,
) -> Result:
    """Share one retry limit across choosing, validating and executing a call."""
    retries = 0
    available = [tool["name"] for tool in tools]
    while True:
        try:
            if call is None:
                log.emit("model_call", available_tools=available, retry=retries)
                call = model.choose_tool(context, tools)
            log.tool_call(call, available, retries)
            return execute(call)
        except (ToolInputError, ModelResponseError, TemporaryProviderError, ToolExecutionError) as exc:
            if retries >= MAX_RETRIES:
                raise
            retries += 1
            delay = 2 ** (retries - 1) if isinstance(exc, TemporaryProviderError) else 0
            log.emit("retry", number=retries, limit=MAX_RETRIES, cause=type(exc).__name__,
                     repeat="tool" if isinstance(exc, ToolExecutionError) else "model",
                     delay_seconds=delay)
            if isinstance(exc, (ToolInputError, ModelResponseError)):
                # Never pass raw model output or exception text back into the prompt.
                call = None
                reason = "Previous call was invalid. Choose one listed tool and follow its JSON schema."
                context = {**context, "retry_feedback": reason}
            else:
                # On an execution failure, reuse the validated choice and the same state.
                reason = str(exc)
            logger.warning("Retry %d/%d. %s", retries, MAX_RETRIES, reason)
            if delay:
                time.sleep(delay)


def run_turn(
    state: AgentState, model: ToolChooser, log: RunLog = RunLog(), *, call: ToolCall | None = None
) -> AgentState:
    """Run one model decision or a supplied check through the same retry budget."""
    if state.done:
        return state
    updated = run_decision(
        model, state.context(), tool_definitions(state), lambda choice: call_tool(state, choice),
        log, call=call,
    )
    log.planning_result(updated, state.attempts)
    return updated
