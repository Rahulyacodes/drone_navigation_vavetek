"""Construct the configured tool chooser without storing credentials in project files."""

import os

from agent.errors import ProviderError

from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider


def configured_provider() -> OpenAIProvider | OllamaProvider:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        return OpenAIProvider.from_env()
    if provider == "ollama":
        return OllamaProvider.from_env()
    raise ProviderError("Unsupported LLM_PROVIDER. Choose openai or ollama.")
