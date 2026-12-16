"""Construct the configured tool chooser without storing credentials in project files."""

import os

from agent.turn import ToolChooser

from .openai_provider import OpenAIProvider, ProviderError


def configured_provider() -> ToolChooser:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        return OpenAIProvider.from_env()
    raise ProviderError("Unsupported LLM_PROVIDER")
