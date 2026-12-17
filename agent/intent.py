"""Translate a request into a validated update of the active scene."""

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from navigation.models import Number, Preference, Scene
from navigation.scene import load_scene

from .events import RunLog
from .obstacles import ObstacleHistory, edit_obstacles, explicit_edit
from .tools import ToolCall, ToolInputError
from .turn import ToolChooser, run_decision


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


# A short affirmative import may also include a standalone ranking choice.
# Leave negations, individual IDs like O2, and mixed constraints to the model.
OBSTACLE_IMPORT = re.compile(
    r"(?:(?:now|please)[,\s]+)*(?:introduce|add|use|load|import|bring in)\s+(?:the\s+)?"
    r"(?:obstacles?\s+(?:from\s+case\s+)?([a-z])|case\s+([a-z])\s+obstacles?)"
    r"(?:\s+and\s+(.+))?[.!?]*", re.I | re.ASCII,
)


def _explicit_import(request: str) -> tuple[str, str | None] | None:
    match = OBSTACLE_IMPORT.fullmatch(request.strip())
    if not match:
        return None
    after, before, ranking = match.groups()
    choice = PREFERENCE_ONLY.fullmatch(ranking) if ranking else None
    if ranking and not choice:
        return None
    return (after or before).upper(), choice.lastgroup if choice else None


class ConstraintChanges(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    preference: Preference | None = None
    max_altitude: Number | None = None
    max_distance: Number | None = Field(default=None, gt=0)
    clearance: Number | None = Field(default=None, ge=0)
    obstacle_case: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")


def interpret_request(
    request: str, scene: Scene, scene_dir: Path, model: ToolChooser, log: RunLog = RunLog()
) -> Scene:
    """Apply only requested fields. Load obstacle coordinates from a sibling dataset."""
    active, _ = interpret_with_history(request, scene, scene_dir, model, log, None)
    return active


def interpret_with_history(
    request: str, scene: Scene, scene_dir: Path, model: ToolChooser, log: RunLog,
    history: ObstacleHistory | None,
) -> tuple[Scene, ObstacleHistory | None]:
    edit = explicit_edit(request)
    schema = ConstraintChanges.model_json_schema()
    explicit = _explicit_import(request)
    description = "Extract changed constraints and a case identifier for obstacle replacement."
    if edit:
        description = (
            "Call interpret_request once for this obstacle edit. Return the requested "
            "obstacle_action and any required obstacle_target using the listed values."
        )
        fields = {key: {"type": "string", "enum": [value]} for key, value in edit.items()}
        if "obstacle_target" in edit:
            target = edit["obstacle_target"]
            fields["obstacle_target"]["enum"] = sorted({target, target.upper()})
        schema.update(properties=fields, required=list(fields))
    elif explicit:
        case, preference = explicit
        fields = {"obstacle_case": {"type": "string", "enum": [case, case.lower()]}}
        required = ["obstacle_case"]
        if preference:
            fields["preference"] = {"type": "string", "enum": [preference]}
            required.append("preference")
        else:
            # Some models echo the current preference on an obstacle-only edit.
            fields["preference"] = schema["properties"]["preference"]
        schema.update(properties=fields, required=required)
    tool = {
        "name": "interpret_request",
        "description": description,
        "parameters": schema,
    }
    context = {"request": request, "scene": scene.model_dump(mode="json")}
    active, history = run_decision(
        model, context, [tool],
        lambda call: _apply_changes(call, scene, scene_dir, explicit, edit, history), log
    )
    log.emit(
        "tool_result", tool="interpret_request", preference=active.preference,
        max_altitude=active.max_altitude, max_distance=active.max_distance,
        clearance=active.clearance, obstacles=len(active.obstacles),
    )
    return active, history


def _apply_changes(
    call: ToolCall, scene: Scene, scene_dir: Path, explicit: tuple[str, str | None] | None,
    edit: dict[str, str] | None, history: ObstacleHistory | None,
) -> tuple[Scene, ObstacleHistory | None]:
    if call.name != "interpret_request":
        raise ToolInputError("Expected interpret_request before planning")
    if edit:
        arguments = dict(call.arguments)
        if isinstance(arguments.get("obstacle_target"), str):
            arguments["obstacle_target"] = arguments["obstacle_target"].casefold()
        if arguments != edit:
            raise ToolInputError("Expected the requested obstacle edit. No changes applied.")
        return edit_obstacles(scene, history or ObstacleHistory(original=scene.obstacles), edit)
    try:
        changes = ConstraintChanges.model_validate(call.arguments)
    except ValidationError as exc:
        raise ToolInputError("Invalid navigation constraint changes") from exc

    updates = changes.model_dump(exclude_none=True, exclude={"obstacle_case"})
    if explicit:
        case, preference = explicit
        if (changes.obstacle_case or "").upper() != case:
            raise ToolInputError("Expected the requested obstacle case")
        # Ollama omits values already active in the session. Hosted providers
        # can also send unsolicited limits, which must not change this scene.
        if preference and updates.get("preference", scene.preference) != preference:
            raise ToolInputError("Expected the requested ranking preference")
        updates = {"preference": preference} if preference else {}
    if changes.obstacle_case is not None:
        case = changes.obstacle_case.lower()
        history = (history or ObstacleHistory(original=scene.obstacles)).before_import(case, scene)
        source = scene_dir / f"case_{case}.json"
        updates["obstacles"] = load_scene(source).obstacles
    return Scene.model_validate({**scene.model_dump(), **updates}), history
