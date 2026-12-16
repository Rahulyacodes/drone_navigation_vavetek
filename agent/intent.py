"""Translate a request into a validated update of the active scene."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from navigation.models import Number, Preference, Scene
from navigation.scene import load_scene

from .events import RunLog
from .tools import ToolCall, ToolInputError
from .turn import ToolChooser, run_decision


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
    schema = ConstraintChanges.model_json_schema()
    tool = {
        "name": "interpret_request",
        "description": "Extract changed constraints and a case identifier for obstacle replacement.",
        "parameters": schema,
    }
    context = {"request": request, "scene": scene.model_dump(mode="json")}
    active = run_decision(
        model, context, [tool], lambda call: _apply_changes(call, scene, scene_dir), log
    )
    log.emit(
        "tool_result", tool="interpret_request", preference=active.preference,
        max_altitude=active.max_altitude, max_distance=active.max_distance,
        clearance=active.clearance, obstacles=len(active.obstacles),
    )
    return active


def _apply_changes(call: ToolCall, scene: Scene, scene_dir: Path) -> Scene:
    if call.name != "interpret_request":
        raise ToolInputError("Expected interpret_request before planning")
    try:
        changes = ConstraintChanges.model_validate(call.arguments)
    except ValidationError as exc:
        raise ToolInputError("Invalid navigation constraint changes") from exc

    updates = changes.model_dump(exclude_none=True, exclude={"obstacle_case"})
    if changes.obstacle_case is not None:
        source = scene_dir / f"case_{changes.obstacle_case.lower()}.json"
        updates["obstacles"] = load_scene(source).obstacles
    return Scene.model_validate({**scene.model_dump(), **updates})
