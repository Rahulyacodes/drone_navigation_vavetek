"""One JSON Lines execution log per navigation request."""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, TextIO, get_args
from uuid import uuid4

from navigation.planner import Strategy

from .state import AgentState
from .tools import ToolCall


LOG_DIR = Path("logs")


class LogError(RuntimeError):
    """The request's execution log could not be created or written."""


def new_log_path() -> Path:
    return LOG_DIR / f"run-{uuid4().hex}.jsonl"


@dataclass(frozen=True)
class RunLog:
    stream: TextIO | None = None

    def emit(self, event: str, **fields: object) -> None:
        if self.stream is None:
            return
        record = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        line = json.dumps(record, allow_nan=False, separators=(",", ":"))
        try:
            self.stream.write(line + "\n")
            self.stream.flush()
        except OSError as exc:
            raise LogError("Cannot write execution log") from exc

    def tool_call(self, call: ToolCall, available: list[str], retry: int) -> None:
        # Only record recognized names and strategies, never arbitrary model output.
        name = call.name if call.name in available else "unavailable"
        strategy = call.arguments.get("strategy")
        if name == "generate_routes" and strategy in get_args(Strategy):
            self.emit("tool_call", tool=name, retry=retry, strategy=strategy)
        else:
            self.emit("tool_call", tool=name, retry=retry)

    def planning_result(self, state: AgentState, previous_attempts: int) -> None:
        if state.attempts == previous_attempts:
            self.emit(
                "tool_result", tool="check_feasibility", proof=state.proof.code if state.proof else None
            )
            return
        batch = state.history[-1]
        for index, report in enumerate(batch.reports, 1):
            self.emit(
                "validation", attempt=state.attempts, candidate=index, valid=report.valid,
                failed_checks=report.failed_checks, length_m=round(report.length_m, 3),
                min_clearance_m=round(report.min_clearance_m, 3)
                if report.min_clearance_m is not None else None,
            )
        self.emit(
            "tool_result", tool="generate_routes", attempt=state.attempts,
            **batch.summary(), selected=len(state.selected),
        )

    def decision(self, state: AgentState) -> None:
        if state.proof:
            summary = f"Infeasibility proven by {state.proof.code}."
        elif len(state.selected) == 3:
            summary = "Found three distinct valid routes."
        else:
            summary = "Planning budget exhausted."
        if state.selected:
            best = state.selected[0]
            gap = best.min_clearance_m
            clearance = "no obstacles" if gap is None else f"{gap:.3f} m minimum clearance"
            summary += (
                f" Rank 1 under the {state.scene.preference} preference measures"
                f" {best.length_m:.3f} m with {clearance}."
            )
        self.emit(
            "decision", summary=summary, attempts=state.attempts,
            ranked_routes=state.context()["ranked_routes"],
        )


@contextmanager
def run_log(path: Path) -> Iterator[RunLog]:
    """Open exclusively so another request's records cannot be overwritten."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("x", encoding="utf-8")
    except OSError as exc:
        raise LogError(f"Cannot create execution log {path}: {exc.strerror}") from exc
    try:
        yield RunLog(stream)
    finally:
        try:
            stream.close()
        except OSError as exc:
            raise LogError(f"Cannot close execution log {path}") from exc
