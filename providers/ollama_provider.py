"""Choose one navigation tool using local Ollama structured output."""

import json
import math
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator

from agent.errors import ModelResponseError, ProviderError, TemporaryProviderError
from agent.prompts import PLAN, SPEED_GUIDANCE
from agent.tools import ToolCall


EXTRACT = """Extract explicit changes from the navigation request. Return only changed
arguments. Use null or omit everything else. Current settings are context only.
Use metres. Shortest means minimum length. Greatest gap means preference
clearance. Omit preference for limit or obstacle changes unless the user also
asks how to rank routes. A preference alone changes no numeric limits.
For relative changes use the current value. Interpret the user's language
and return the schema's field names and values. Set obstacle_case only
when the user names a case to import. Copy just its identifier."""


# A count of routes is not a measurement. Leave values, units and relative
# changes to Qwen and only guard against unrelated settings on follow-ups.
ROUTE_COUNT = re.compile(
    r"\b(?:\d+|one|two|three)\s+(?:(?:shortest|fastest|quickest|best|valid|distinct|safe)\s+)*"
    r"(?:routes?|paths?|options?)\b", re.I,
)
QUANTITY = re.compile(
    r"\d+(?:\.\d+)?|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"half|double|triple|twice|quarter|halve|increase|decrease|reduce)\b",
    re.I,
)
# Only suppress a preference change on recognizable constraint-only requests.
# An unfamiliar phrase or a different language can still express a valid choice.
RANKING = re.compile(
    r"\b(?:prefer(?:red)?|prioriti[sz]e|rank|shortest|shorter|fastest|quickest|safest|"
    r"widest|greatest|largest|biggest|fewest|farthest|furthest|maximi[sz]e|minimi[sz]e|"
    r"(?:max(?:imum)?|more|most|greater|higher)\s+(?:clearance|gap|separation|space)|"
    r"(?:min(?:imum)?|least|less)\s+(?:distance|length)|as far as possible)\b", re.I,
)
# Only a standalone choice can exclude all other edits. Mixed or negated
# requests still use the full interpretation schema.
PREFERENCE_ONLY = re.compile(
    r"(?:(?:please|now)[,\s]+)*(?:(?:give|show|find|recommend|pick|choose|prefer)"
    r"(?:\s+me)?\s+)?(?:(?:a|the)\s+)?"
    r"(?:(?:route|path|option|one)\s+with\s+(?:the\s+)?)?"
    r"(?:(?P<shortest>shortest|fastest|quickest)|"
    r"(?P<clearance>(?:max(?:imum)?|greatest|widest|largest|biggest|maximi[sz]e)"
    r"\s+(?:minimum\s+)?(?:clearance|gap|separation)))"
    r"(?:\s+(?:route|path|option|one))?(?:\s+(?:among|of)\s+all)?(?:[,\s]+please)?[.!?]*",
    re.I,
)
LIMIT_FIELDS = {
    "max_altitude": re.compile(r"\b(altitude|ceiling|height|higher|high|below)\b", re.I),
    "max_distance": re.compile(r"\b(distance|travel|length|range)\b", re.I),
    "clearance": re.compile(r"\b(clearance|gap|buffer|separation)\b", re.I),
}

# Match only a direct, single measurement in metres. Relative instructions,
# negations, questions and compound limits stay with the model.
_COMMAND = r"(?:(?:please|now|only)\s+)*(?:set|limit|cap|allow|require)\s+"
_FIELD = r"(?:the\s+)?(?:(?:required|minimum|maximum|total)\s+)?(\w+(?:\s+distance)?)"
_METRES = r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)"
_FIELD_FIRST = re.compile(_COMMAND + _FIELD + r"\s+(?:to|at|of)\s+" + _METRES, re.I)
_VALUE_FIRST = re.compile(
    _COMMAND + r"(?:at least\s+|at most\s+)?" + _METRES + r"\s+of\s+" + _FIELD + r"(?:\s+again)?", re.I,
)


def _explicit_limit(request: str) -> tuple[str, float] | None:
    if len(QUANTITY.findall(request)) != 1:
        return None
    for clause in re.split(r"(?<=[.!;])\s+", request.strip()):
        text = clause.rstrip(".!;")
        if match := _FIELD_FIRST.fullmatch(text):
            noun, number = match.groups()
        elif match := _VALUE_FIRST.fullmatch(text):
            number, noun = match.groups()
        else:
            continue
        fields = [key for key, pattern in LIMIT_FIELDS.items() if pattern.search(noun)]
        value = float(number)
        if len(fields) == 1 and math.isfinite(value):
            return fields[0], value
    return None


def _preference_schema(*choices: str) -> dict:
    return {
        "type": "object", "additionalProperties": False, "required": ["preference"],
        "properties": {"preference": {"type": "string", "enum": list(choices)}},
    }


def _constrain_interpretation(schema: dict, request: str) -> str:
    """Narrow this request's output grammar. Never substitute a decision for Qwen."""
    arguments = schema["properties"]["arguments"]
    properties = arguments["properties"]
    if choice := PREFERENCE_ONLY.fullmatch(request.strip()):
        # The named group is the canonical preference. Require the explicit
        # choice before the planner can see the previous session's ranking.
        schema["properties"]["arguments"] = _preference_schema(choice.lastgroup)
        return "\nReturn the requested preference explicitly."

    limit = _explicit_limit(request)
    if limit:
        key, value = limit
        if Draft202012Validator(properties[key]).is_valid(value):
            # Replace the nullable property on a copy, leaving shared tool definitions intact.
            schema["properties"]["arguments"] = {
                **arguments, "required": [key],
                "properties": {key: {"type": "number", "enum": [value]},
                               **{k: v for k, v in properties.items() if k != key}},
            }
            return f"\nInclude the explicit measurement in {key}. Zero is a real value."

    if (not QUANTITY.search(request) and re.search(r"\bobstacles?\b", request, re.I)
            and re.search(r"\b(?:away|far|farthest|door|dur|doori|duri)\b", request, re.I)
            and not re.search(r"\b(?:case|import|load|dataset|keep my preference)\b", request, re.I)):
        schema["properties"]["arguments"] = _preference_schema("shortest", "clearance")
        return ("\nThis is a qualitative route choice. In Hindi written in Latin letters, "
                "'door' or 'dur' means far away. Choose clearance for more separation "
                "from obstacles and shortest for less travel.")
    return ""


def _guard_limits(request: str, changes: dict) -> None:
    """Protect unrelated limits without extracting or computing their values."""
    text, route_counts = ROUTE_COUNT.subn("", request)
    fields = {key for key, pattern in LIMIT_FIELDS.items() if pattern.search(text)}
    quantities = QUANTITY.findall(text)
    ranking = RANKING.search(request)
    case = re.search(r"\bcase[\s_-]+[\w-]+", request, re.I)
    if not ranking and (case or (quantities and fields) or route_counts):
        changes.pop("preference", None)

    if not quantities and (ranking or case or route_counts):
        for key in LIMIT_FIELDS:
            changes.pop(key, None)
    elif not ranking and len(fields) == 1 and len(quantities) == 1 and fields.intersection(changes):
        # A single named measurement cannot reset two other saved limits.
        for key in LIMIT_FIELDS.keys() - fields:
            changes.pop(key, None)


def _requested_changes(call: ToolCall, context: dict) -> ToolCall:
    """Discard copied settings without choosing a preference, quantity or case."""
    scene = context.get("scene", {})
    request = context["request"]
    changes = {k: v for k, v in call.arguments.items() if v is not None and v != scene.get(k)}
    _guard_limits(request, changes)

    case = changes.get("obstacle_case")
    if case:
        # Never load another file just because the model echoed a previous case.
        references = re.findall(r"\bcase[\s_-]+([\w-]+)", request, re.I)
        if references and case.casefold() not in {ref.casefold() for ref in references}:
            raise ModelResponseError("The obstacle case differs from the request")
        if not re.search(r"\b(?:case|scene|dataset|obstacles?|import|load)(?:\b|_)", request, re.I):
            del changes["obstacle_case"]
        elif not references and not re.search(rf"(?<![\w-]){re.escape(case)}(?![\w-])", request, re.I):
            raise ModelResponseError("The obstacle case is absent from the request")
    return ToolCall(name=call.name, arguments=changes)


def decision_schema(tools: list[dict]) -> dict:
    """Allow the model to choose any available tool with its matching arguments."""
    choices = [
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [tool["name"]]},
                "arguments": tool["parameters"],
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for tool in tools
    ]
    return choices[0] if len(choices) == 1 else {"anyOf": choices}


def filter_strategies(context: dict, tools: list[dict]) -> list[dict]:
    """Offer untried searches first, then keep A* available for fresh samples."""
    history = context.get("history", [])
    if not history:
        return tools
    used = {batch["strategy"] for batch in history}
    options = deepcopy(tools)
    for tool in options:
        if tool["name"] != "generate_routes":
            continue
        strategy = tool["parameters"]["properties"]["strategy"]
        # Explore untried methods first. Only A* varies with the seed.
        untried = [s for s in strategy["enum"] if s not in used]
        strategy["enum"] = untried or ["astar"]
    return options


def _payload(model: str, context: dict, tools: list[dict]) -> dict:
    schema = decision_schema(tools)
    prompt = PLAN
    if tools[0]["name"] == "interpret_request":
        prompt = EXTRACT + _constrain_interpretation(schema, context["request"])
        if re.search(r"\b(?:fastest|quickest)\b", context["request"], re.I):
            prompt += "\n" + SPEED_GUIDANCE
        # A qualitative choice needs no old preference to copy. Relative
        # instructions like "lower it by 1 m" still need the current values.
        properties = schema["properties"]["arguments"]["properties"]
        settings = {k: v for k, v in context.get("scene", {}).items() if k in properties}
        context = {**context, "scene": {} if properties.keys() == {"preference"} else settings}
    prompt += (
        "\nRespond only with one JSON object containing name and arguments. "
        "Follow this schema: " + json.dumps(schema, separators=(",", ":"))
    )
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":")) + "\n/no_think"},
        ],
        "format": schema,
        "think": False,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 256, "num_ctx": 4096},
    }


def _unique_fields(pairs: list[tuple]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def _parse(raw: bytes, schema: dict) -> ToolCall:
    try:
        reply = json.loads(raw, object_pairs_hook=_unique_fields)
        if reply["done"] is not True or reply.get("done_reason", "stop") != "stop" or "error" in reply:
            raise ValueError
        message = reply["message"]
        if message.get("tool_calls") or not isinstance(message["content"], str):
            raise ValueError
        decision = json.loads(message["content"], object_pairs_hook=_unique_fields)
        json.dumps(decision, allow_nan=False)
        if not Draft202012Validator(schema).is_valid(decision):
            raise ValueError
        return ToolCall.model_validate(decision)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise ModelResponseError("Expected one complete JSON decision from Ollama") from None


@dataclass(frozen=True)
class OllamaProvider:
    model: str = "qwen3:4b"
    base_url: str = "http://127.0.0.1:11434"
    filtered_search: bool = True

    @classmethod
    def from_env(cls) -> "OllamaProvider":
        return cls(
            model=os.getenv("OLLAMA_MODEL", cls.model).strip(),
            base_url=os.getenv("OLLAMA_BASE_URL", cls.base_url).strip(),
            filtered_search=os.getenv("OLLAMA_FILTER_STRATEGIES", "1").strip() != "0",
        )

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ProviderError("OLLAMA_MODEL cannot be empty")
        try:
            url = urlsplit(self.base_url)
            if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
                    or url.username is not None or url.port == 0 or url.query or url.fragment
                    or url.path not in {"", "/"}):
                raise ValueError
        except ValueError:
            raise ProviderError("Use a local HTTP origin for OLLAMA_BASE_URL") from None

    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        if not tools:
            raise ProviderError("No tools available")
        if self.filtered_search:
            tools = filter_strategies(context, tools)
        payload = _payload(self.model, context, tools)
        call = _parse(self._post(payload), payload["format"])
        if call.name == "interpret_request":
            return _requested_changes(call, context)
        return call

    def _post(self, payload: dict) -> bytes:
        url = urlsplit(self.base_url)
        connection = HTTPConnection(url.hostname, url.port, timeout=180)
        try:
            connection.request("POST", "/api/chat", body=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status == 404:
                raise ProviderError("Ollama model unavailable. Check OLLAMA_MODEL with 'ollama list'.")
            if response.status in (408, 429, 500, 502, 503, 504):
                raise TemporaryProviderError(f"Ollama returned HTTP {response.status}")
            if response.status != 200:
                raise ProviderError(f"Ollama returned HTTP {response.status}")
            return response.read()
        except PermissionError:
            raise ProviderError("Permission denied connecting to local Ollama") from None
        except (OSError, HTTPException):
            raise TemporaryProviderError("Cannot reach local Ollama. Check that it is running.") from None
        finally:
            connection.close()
