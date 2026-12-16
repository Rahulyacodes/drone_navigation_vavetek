"""Validate candidate waypoints against one immutable navigation scene."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from .geometry import enters_box_interior, route_length, segment_box_distance
from .models import Point, Scene


TOLERANCE_M = 1e-6
MAX_WAYPOINTS = 30
Waypoints = Annotated[tuple[Point, ...], Field(min_length=2, max_length=MAX_WAYPOINTS)]
_waypoints = TypeAdapter(Waypoints)


class RouteInputError(ValueError):
    """The candidate cannot represent a route for the given scene."""


@dataclass(frozen=True)
class RouteValidation:
    waypoints: Waypoints
    length_m: float
    min_clearance_m: float | None
    failed_checks: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.failed_checks


def check_obstacles(scene: Scene, points: Waypoints) -> tuple[float | None, bool]:
    """Return measured minimum clearance and whether all obstacles are clear."""
    if not scene.obstacles:
        return None, True

    minimum = float("inf")
    for start, end in pairwise(points):
        for box in scene.obstacles:
            gap = segment_box_distance(start, end, box)
            minimum = min(minimum, gap)
            if gap == 0 and (
                scene.clearance > TOLERANCE_M or enters_box_interior(start, end, box)
            ):
                return 0.0, False
    return minimum, minimum + TOLERANCE_M >= scene.clearance


def within_bounds(scene: Scene, point: Point) -> bool:
    return all(
        low - TOLERANCE_M <= value <= high + TOLERANCE_M
        for value, low, high in zip(point, scene.bounds.min, scene.bounds.max)
    )


def within_altitude(scene: Scene, point: Point) -> bool:
    return point[2] <= scene.max_altitude + TOLERANCE_M


def validate_route(scene: Scene, waypoints: Sequence[Sequence[float]]) -> RouteValidation:
    """Measure a complete route or raise RouteInputError for malformed candidates."""
    try:
        points = _waypoints.validate_python(waypoints)
    except ValidationError as exc:
        raise RouteInputError(f"Expected 2–{MAX_WAYPOINTS} finite 3D waypoints") from exc
    if points[0] != scene.start or points[-1] != scene.goal:
        raise RouteInputError("First and last waypoints must match the scene start and goal")

    length = route_length(points)
    clearance, clear = check_obstacles(scene, points)

    # Straight segments stay inside the bounds and below the altitude cap
    # whenever both endpoints do. Obstacles need the continuous check above.
    checks = {
        "obstacle_clearance": clear,
        "bounds": all(within_bounds(scene, point) for point in points),
        "altitude": all(within_altitude(scene, point) for point in points),
        "distance": length <= scene.max_distance + TOLERANCE_M,
    }
    failed = tuple(name for name, passed in checks.items() if not passed)
    return RouteValidation(points, length, clearance, failed)
