"""Keep the full navigation evidence for one request in Python."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property

from navigation.feasibility import InfeasibilityProof
from navigation.models import Scene
from navigation.planner import Strategy
from navigation.ranking import select_routes
from navigation.validator import RouteValidation

from .obstacles import ObstacleHistory


MAX_ATTEMPTS = 12


@dataclass(frozen=True)
class Attempt:
    strategy: Strategy
    reports: tuple[RouteValidation, ...]

    def summary(self) -> dict:
        failures = Counter(check for r in self.reports for check in r.failed_checks)
        return {
            "strategy": self.strategy,
            "candidates": len(self.reports),
            "valid": sum(r.valid for r in self.reports),
            "failed_checks": dict(failures),
        }


@dataclass(frozen=True)
class AgentState:
    request: str
    scene: Scene
    history: tuple[Attempt, ...] = ()
    feasibility_checked: bool = False
    proof: InfeasibilityProof | None = None
    obstacle_history: ObstacleHistory | None = None

    @property
    def attempts(self) -> int:
        return len(self.history)

    @cached_property
    def selected(self) -> tuple[RouteValidation, ...]:
        reports = (r for attempt in self.history for r in attempt.reports)
        return select_routes(reports, self.scene.preference)

    @property
    def done(self) -> bool:
        return self.proof is not None or len(self.selected) == 3 or self.attempts >= MAX_ATTEMPTS

    def context(self) -> dict:
        """Supply the model with feedback, keeping full candidate paths local."""
        return {
            "request": self.request,
            "scene": self.scene.model_dump(mode="json"),
            "feasibility_checked": self.feasibility_checked,
            "proof": self.proof.reason if self.proof else None,
            "attempts_remaining": MAX_ATTEMPTS - self.attempts,
            "history": [attempt.summary() for attempt in self.history],
            "ranked_routes": [
                {
                    "length_m": round(r.length_m, 3),
                    "min_clearance_m": (
                        None if r.min_clearance_m is None else round(r.min_clearance_m, 3)
                    ),
                }
                for r in self.selected
            ],
        }
