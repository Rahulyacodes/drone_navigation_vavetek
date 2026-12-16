"""Sufficient conditions for impossibility, independent of the search."""

import math
from dataclasses import dataclass
from itertools import product

from .geometry import enters_box_interior, point_box_distance
from .models import Obstacle, Scene
from .validator import TOLERANCE_M, check_obstacles, within_altitude, within_bounds


@dataclass(frozen=True)
class InfeasibilityProof:
    code: str
    reason: str


def _wall_proof(scene: Scene, box: Obstacle) -> InfeasibilityProof | None:
    # Include the same boundary tolerance as the validator. Even a legal
    # crossing at the edge of the workspace invalidates a wall proof.
    upper = list(scene.bounds.max)
    upper[2] = min(upper[2], scene.max_altitude)
    limits = [
        (low - TOLERANCE_M, high + TOLERANCE_M)
        for low, high in zip(scene.bounds.min, upper)
    ]
    for axis, label in enumerate("xyz"):
        start, end = sorted((scene.start[axis], scene.goal[axis]))
        left = max(start, box.min[axis])
        right = min(end, box.max[axis])
        if left > right:
            continue
        plane = (left + right) / 2
        if not start < plane < end:
            continue

        # All routes must cross this rectangle. Distance to a single convex
        # box is convex, so its maximum over the rectangle occurs at a corner.
        section = limits.copy()
        section[axis] = (plane,)
        corners = list(product(*section))
        max_gap = max(point_box_distance(point, box) for point in corners)
        if max_gap + TOLERANCE_M < scene.clearance:
            reason = (
                f"even with boundary tolerance, the maximum clearance is {max_gap:.9g} m, "
                f"below the required {scene.clearance:g} m"
            )
        elif all(enters_box_interior(p, p, box) for p in corners):
            reason = "the entire allowed cross-section lies inside the obstacle"
        else:
            continue
        return InfeasibilityProof(
            "WALL_SEPARATES_START_GOAL",
            f"Every route crosses {label}={plane:g} m. Obstacle {box.id} blocks "
            f"that plane because {reason}.",
        )
    return None


def prove_infeasible(scene: Scene) -> InfeasibilityProof | None:
    """Return evidence of impossibility, or None when these checks are inconclusive."""
    for name, point in (("Start", scene.start), ("Goal", scene.goal)):
        if not within_bounds(scene, point):
            reason = "is outside the scene bounds"
        elif not within_altitude(scene, point):
            reason = f"exceeds the altitude cap of {scene.max_altitude:g} m"
        elif not check_obstacles(scene, (point, point))[1]:
            reason = "violates obstacle clearance"
        else:
            continue
        return InfeasibilityProof("START_OR_GOAL_INVALID", f"{name} {point} {reason}.")

    shortest_possible = math.dist(scene.start, scene.goal)
    if shortest_possible > scene.max_distance + TOLERANCE_M:
        return InfeasibilityProof(
            "DISTANCE_LIMIT",
            f"Even the straight line is {shortest_possible:.9g} m, "
            f"exceeding the {scene.max_distance:.9g} m distance limit.",
        )

    for obstacle in scene.obstacles:
        proof = _wall_proof(scene, obstacle)
        if proof is not None:
            return proof
    return None
