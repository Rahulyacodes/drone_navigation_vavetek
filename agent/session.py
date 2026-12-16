"""Persist the active scene between requests, independently of the model."""

from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from navigation.models import Scene


class SessionError(ValueError):
    """A session could not be read or saved safely."""


class _SessionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    scene: Scene


def load_session(path: Path) -> Scene | None:
    """Only a missing file starts a new session."""
    try:
        return _SessionFile.model_validate_json(path.read_bytes()).scene
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SessionError(f"Cannot read session {path}: {exc.strerror}") from exc
    except ValidationError as exc:
        raise SessionError(f"Invalid session {path}. Check the file or use a new path.") from exc


def save_session(path: Path | None, scene: Scene) -> None:
    """Replace the previous file only after the whole scene has been written."""
    if path is None:
        return
    data = _SessionFile(version=1, scene=scene).model_dump_json(indent=2)
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data.encode("utf-8"))
        temporary.replace(path)
    except OSError as exc:
        if temporary is not None:
            with suppress(OSError):  # Keep the original write error if cleanup also fails.
                temporary.unlink(missing_ok=True)
        raise SessionError(f"Cannot save session {path}: {exc.strerror}") from exc
