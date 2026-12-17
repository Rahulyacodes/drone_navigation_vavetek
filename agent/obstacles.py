"""Explicit obstacle edits and the snapshots needed to undo a case import."""

import re

from pydantic import BaseModel, ConfigDict

from navigation.models import Obstacle, Scene
from navigation.scene import SceneInputError


class ObstacleHistory(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original: tuple[Obstacle, ...]
    # Only the most recent case import can be undone by name.
    imported: str | None = None
    previous: tuple[Obstacle, ...] | None = None

    def before_import(self, case: str, scene: Scene) -> "ObstacleHistory":
        if self.imported == case:
            return self
        return ObstacleHistory(original=self.original, imported=case, previous=scene.obstacles)


def explicit_edit(request: str) -> dict[str, str] | None:
    """Offer destructive actions only for unambiguous, standalone requests."""
    text = " ".join(request.casefold().split()).rstrip(".!?")
    text = re.sub(r"^(?:(?:please|now)[, ]+)+", "", text)
    if "obstacle clearance" in text:
        return None
    if re.fullmatch(r"(?:restore|reset) (?:the )?original obstacles", text):
        return {"obstacle_action": "restore"}
    if re.fullmatch(r"(?:(?:remove|clear|delete|exclude) all|clear) (?:the )?obstacles", text):
        return {"obstacle_action": "clear"}
    match = re.fullmatch(
        r"(remove|exclude|drop|delete|keep only|use only) (?:the )?"
        r"(?:obstacle ([\w-]+)|case ([\w-]+) obstacles?|(o\d+))", text,
    )
    if match:
        verb, identifier, case, short = match.groups()
        action = "keep_only" if verb.endswith("only") else "remove"
        if case:
            if action == "keep_only":
                raise SceneInputError("Specify one obstacle ID to keep.")
            action = "undo_import"
        return {"obstacle_action": action, "obstacle_target": identifier or case or short}
    verb = re.match(r"(?:remove|exclude|drop|delete|clear|keep only|use only|restore|reset)\b", text)
    if verb and re.search(r"\b(?:obstacles?|o\d+)\b", text):
        raise SceneInputError("Specify one edit, e.g. 'Remove obstacle O2' or 'Remove all obstacles'.")
    return None


def edit_obstacles(
    scene: Scene, history: ObstacleHistory, edit: dict[str, str],
) -> tuple[Scene, ObstacleHistory | None]:
    action = edit["obstacle_action"]
    if action == "restore":
        return scene.model_copy(update={"obstacles": history.original}), None
    if action == "clear":
        return scene.model_copy(update={"obstacles": ()}), history

    target = edit["obstacle_target"]
    matches = [o for o in scene.obstacles if o.id.casefold() == target]
    if action == "undo_import":
        matches = []
    undo = (action in ("remove", "undo_import") and history.imported == target
            and history.previous is not None)
    if len(matches) > 1 or (matches and undo):
        raise SceneInputError(f"Ambiguous obstacle target {target}. Check the active IDs.")
    if undo:
        restored = scene.model_copy(update={"obstacles": history.previous})
        return restored, ObstacleHistory(original=history.original)
    if not matches:
        raise SceneInputError(f"Unknown obstacle or import {target}. Check the active IDs.")
    if action == "keep_only":
        obstacles = (matches[0],)
    else:
        obstacles = tuple(o for o in scene.obstacles if o != matches[0])
    return scene.model_copy(update={"obstacles": obstacles}), history
