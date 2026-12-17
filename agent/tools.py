"""Describe the allowed navigation tools and validate calls before execution."""

from copy import deepcopy
from dataclasses import replace
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

from navigation.feasibility import prove_infeasible
from navigation.planner import Strategy, generate_routes

from .errors import ToolExecutionError, ToolInputError
from .state import AgentState, Attempt


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    arguments: dict[str, object]


class CheckFeasibility(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    description: ClassVar[str] = "Check for an invalid endpoint, distance limit or blocking wall."

    def execute(self, state: AgentState) -> AgentState:
        return replace(state, feasibility_checked=True, proof=prove_infeasible(state.scene))


class GenerateRoutes(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    description: ClassVar[str] = (
        "Generate and validate a straight path (direct), alternatives around obstacles "
        "(detour) or a multi-turn path (astar)."
    )
    strategy: Strategy

    def execute(self, state: AgentState) -> AgentState:
        reports = generate_routes(state.scene, self.strategy, seed=state.attempts)
        attempt = Attempt(self.strategy, reports)
        return replace(state, history=(*state.history, attempt))


Tool = type[GenerateRoutes] | type[CheckFeasibility]


def _available(state: AgentState) -> dict[str, Tool]:
    if state.done:
        return {}
    tools: dict[str, Tool] = {"generate_routes": GenerateRoutes}
    if not state.feasibility_checked:
        tools["check_feasibility"] = CheckFeasibility
    return tools


def tool_definitions(state: AgentState) -> list[dict]:
    """The same models define both the advertised schema and runtime checks."""
    definitions = []
    for name, tool in _available(state).items():
        schema = tool.model_json_schema()
        schema.pop("title", None)
        definitions.append({"name": name, "description": tool.description, "parameters": schema})
    return definitions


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


def call_tool(state: AgentState, call: ToolCall) -> AgentState:
    tool = _available(state).get(call.name)
    if tool is None:
        raise ToolInputError(f"Tool unavailable: {call.name}")
    try:
        arguments = tool.model_validate(call.arguments)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, error["loc"]))
        raise ToolInputError(f"{call.name}.{field}: {error['msg']}") from exc
    try:
        return arguments.execute(state)
    except (RuntimeError, OSError, ArithmeticError, ValueError) as exc:
        raise ToolExecutionError(f"{call.name} failed during execution") from exc
