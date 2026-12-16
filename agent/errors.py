"""Failures shared by the agent and provider adapters."""


class ProviderError(RuntimeError):
    """A provider failure safe to report. Only explicit subclasses are retried."""

    attempts: int = 0


class TemporaryProviderError(ProviderError):
    """A network or endpoint failure that may clear after a delay."""


class ModelResponseError(ProviderError):
    """The response could not be decoded as one tool call."""


class ToolInputError(ValueError):
    """The requested tool or its arguments are invalid for this turn."""

    attempts: int = 0


class ToolExecutionError(RuntimeError):
    """A validated tool call failed before returning a result."""

    attempts: int = 0
