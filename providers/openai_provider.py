"""OpenAI-compatible Chat Completions tool calls using Python's HTTP client."""

import json
import os
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator

from agent.errors import ModelResponseError, ProviderError, TemporaryProviderError
from agent.prompts import INTERPRET, PLAN
from agent.tools import ToolCall, filter_strategies


class AuthenticationError(ProviderError):
    """The endpoint rejected the credentials. Retrying the same key won't help."""


@dataclass(frozen=True)
class OpenAIProvider:
    model: str
    base_url: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls) -> "OpenAIProvider":
        return cls(
            model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip(),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        )

    def __post_init__(self) -> None:
        if not self.api_key:
            raise ProviderError("Set OPENAI_API_KEY in the environment")
        if not self.model:
            raise ProviderError("OPENAI_MODEL cannot be empty")
        try:
            url = urlsplit(self.base_url)
            local = url.hostname in {"localhost", "127.0.0.1", "::1"}
            secure = url.scheme == "https" or (local and url.scheme == "http")
            if not secure or not url.hostname or url.username is not None or url.query or url.fragment:
                raise ValueError
            if url.port == 0:
                raise ValueError
        except ValueError:
            raise ProviderError("Invalid OPENAI_BASE_URL. Use HTTPS or local HTTP.") from None

    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        if not tools:
            raise ProviderError("No tools available")
        tools = filter_strategies(context, tools)
        prompt = PLAN
        if tools[0]["name"] == "interpret_request":
            fields = tools[0]["parameters"]["properties"]
            prompt = tools[0]["description"] if "obstacle_action" in fields else INTERPRET
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(context, separators=(",", ":"))},
            ],
            "tools": [{"type": "function", "function": tool} for tool in tools],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
        raw = self._post(payload)
        try:
            message = json.loads(raw)["choices"][0]["message"]
            calls = message["tool_calls"]
            if len(calls) != 1 or calls[0]["type"] != "function":
                raise ValueError
            function = calls[0]["function"]
            call = ToolCall(name=function["name"], arguments=json.loads(function["arguments"]))
        except (ValueError, TypeError, KeyError, IndexError):
            raise ModelResponseError("Expected exactly one function call with JSON arguments") from None
        # Hosted endpoints can return a strategy outside the advertised enum.
        # Reject it before the planner spends an attempt on a duplicate.
        for tool in tools:
            if tool["name"] == call.name == "generate_routes":
                if not Draft202012Validator(tool["parameters"]).is_valid(call.arguments):
                    raise ModelResponseError("Expected an available route strategy")
        return call

    def _post(self, payload: dict) -> bytes:
        url = urlsplit(self.base_url)
        client = HTTPSConnection if url.scheme == "https" else HTTPConnection
        connection = client(url.hostname, url.port, timeout=45)
        path = url.path.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            connection.request("POST", path, body=json.dumps(payload).encode(), headers=headers)
            response = connection.getresponse()
            if response.status == 401:
                raise AuthenticationError("HTTP 401. The provider rejected the API key.")
            if response.status in (408, 429, 500, 502, 503, 504):
                raise TemporaryProviderError(f"Model endpoint returned HTTP {response.status}")
            if response.status != 200:
                # An upstream response may echo credentials or the user's input.
                raise ProviderError(f"Model endpoint returned HTTP {response.status}")
            return response.read()
        except (OSError, HTTPException):
            raise TemporaryProviderError("Could not reach the model endpoint") from None
        except ValueError:
            raise ProviderError("Invalid model endpoint or request settings") from None
        finally:
            connection.close()
