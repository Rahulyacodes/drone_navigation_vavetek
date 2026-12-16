"""Load a scene from a JSON file for use by the navigation engine."""

from pathlib import Path

from pydantic import ValidationError

from .models import Scene


class SceneInputError(ValueError):
    """The scene file is unreadable or its contents are malformed."""


def load_scene(path: str | Path) -> Scene:
    """Read and validate a scene, including its bounds and obstacles."""
    path = Path(path)
    try:
        return Scene.model_validate_json(path.read_bytes())
    except OSError as exc:
        raise SceneInputError(f"Cannot read {path}: {exc.strerror}") from exc
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, error["loc"])) or "scene"
        raise SceneInputError(f"{path}: {field}: {error['msg']}") from exc
