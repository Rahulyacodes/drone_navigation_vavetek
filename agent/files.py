"""Shared safe replacement for session and result files."""

from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_text_atomic(path: Path, data: str) -> None:
    """Keep the previous file intact until the full replacement is ready."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data.encode("utf-8"))
        temporary.replace(path)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
