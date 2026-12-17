"""Persist the active scene between requests, independently of the model."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from navigation.models import Scene

from .files import write_text_atomic
from .obstacles import ObstacleHistory


class SessionError(ValueError):
    """A session could not be read or saved safely."""


class SavedSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    scene: Scene
    obstacle_history: ObstacleHistory | None = None


def load_saved_session(path: Path) -> SavedSession | None:
    """Only a missing file starts a new session."""
    try:
        return SavedSession.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SessionError(f"Cannot read session {path}: {exc.strerror}") from exc
    except ValidationError as exc:
        raise SessionError(f"Invalid session {path}. Check the file or use a new path.") from exc


def load_session(path: Path) -> Scene | None:
    saved = load_saved_session(path)
    return saved.scene if saved else None


def save_session(path: Path | None, scene: Scene, history: ObstacleHistory | None = None) -> None:
    """Replace the previous file only after the whole scene has been written."""
    if path is None:
        return
    saved = SavedSession(version=1, scene=scene, obstacle_history=history)
    data = saved.model_dump_json(indent=2, exclude_none=True)
    try:
        write_text_atomic(path, data)
    except OSError as exc:
        raise SessionError(f"Cannot save session {path}: {exc.strerror}") from exc
