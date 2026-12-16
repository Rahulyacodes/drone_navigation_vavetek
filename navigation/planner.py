"""Generate and validate one batch of route candidates per planning attempt."""

import heapq
import math
from collections.abc import Iterable, Iterator
from itertools import groupby, product
from random import Random
from typing import Literal

from .models import Point, Scene
from .validator import (
    MAX_WAYPOINTS,
    TOLERANCE_M,
    RouteValidation,
    Waypoints,
    check_obstacles,
    validate_route,
)


Strategy = Literal["direct", "detour", "astar"]
MAX_GRAPH_POINTS = 192
OPEN_SPACE_SAMPLES = 32


def _upper_limits(scene: Scene) -> Point:
    x, y, z = scene.bounds.max
    return x, y, min(z, scene.max_altitude)


def _detours(scene: Scene, *, first_attempt: bool) -> Iterator[Waypoints]:
    """Try passing each obstacle on either side, above, below or diagonally."""
    start, goal = scene.start, scene.goal
    # A full first batch can end the search. Include clear line of sight
    # alongside alternatives so the shortest path can compete on that turn.
    if first_attempt and check_obstacles(scene, (start, goal))[1]:
        yield start, goal
    axis = max(range(3), key=lambda i: abs(goal[i] - start[i]))
    u, v = (i for i in range(3) if i != axis)
    low, high = scene.bounds.min, _upper_limits(scene)
    middle = tuple((a + b) / 2 for a, b in zip(start, goal))

    # A single bend can fit a short distance budget in an open scene.
    for side in (u, v):
        for boundary in (low, high):
            bend = list(middle)
            bend[side] = (middle[side] + boundary[side]) / 2
            if tuple(bend) != middle:
                yield start, tuple(bend), goal

    # The outer limits provide wider alternatives, including in empty scenes.
    corridors = [(low, high)]
    for box in scene.obstacles:
        near = tuple(x - scene.clearance for x in box.min)
        far = tuple(x + scene.clearance for x in box.max)
        corridors.append((near, far))

    for near, far in corridors:
        first = max(near[axis], min(start[axis], goal[axis]))
        last = min(far[axis], max(start[axis], goal[axis]))
        if first > last:
            continue
        if start[axis] > goal[axis]:
            first, last = last, first

        for a, b in product((near[u], middle[u], far[u]), (near[v], middle[v], far[v])):
            if (a, b) == (middle[u], middle[v]):
                continue
            if not (low[u] <= a <= high[u] and low[v] <= b <= high[v]):
                continue
            entry = list(middle)
            entry[axis], entry[u], entry[v] = first, a, b
            exit_point = entry.copy()
            exit_point[axis] = last
            path = (start, tuple(entry), tuple(exit_point), goal)
            # The start or goal might already be on the chosen corridor.
            yield tuple(point for point, _ in groupby(path))


def _graph_points(scene: Scene, seed: int) -> list[Point]:
    """Build a bounded visibility graph's nodes from corners and open space."""
    low, high = scene.bounds.min, _upper_limits(scene)
    middle = tuple((a + b) / 2 for a, b in zip(scene.start, scene.goal))
    nodes = dict.fromkeys((scene.start, scene.goal))
    rng = Random(seed)

    def add(point: Point) -> None:
        if point in nodes:
            return
        lower_bound = math.dist(scene.start, point) + math.dist(point, scene.goal)
        if lower_bound > scene.max_distance + TOLERANCE_M:
            return
        if check_obstacles(scene, (point, point))[1]:
            nodes[point] = None

    for _ in range(OPEN_SPACE_SAMPLES):
        add(tuple(rng.uniform(a, b) for a, b in zip(low, high)))

    # Include projections onto the central planes so a level route need not
    # climb to the top of a box just to turn around its horizontal corner.
    for box in scene.obstacles:
        coordinates = [
            (
                max(low[i], box.min[i] - scene.clearance),
                middle[i],
                min(high[i], box.max[i] + scene.clearance),
            )
            for i in range(3)
        ]
        for point in product(*coordinates):
            if all(a <= x <= b for a, x, b in zip(low, point, high)):
                add(point)
            if len(nodes) >= MAX_GRAPH_POINTS:
                return list(nodes)
    return list(nodes)


def _astar(scene: Scene, seed: int) -> Iterator[Waypoints]:
    """Search visible connections, using straight-line distance as a lower bound."""
    start, goal = scene.start, scene.goal
    nodes = _graph_points(scene, seed)
    remaining = {point: math.dist(point, goal) for point in nodes}
    best = {start: 0.0}
    frontier = [(remaining[start], 0.0, (start,))]
    while frontier:
        _, cost, path = heapq.heappop(frontier)
        here = path[-1]
        if cost > best[here]:
            continue
        if here == goal:
            yield path
            return
        if len(path) >= MAX_WAYPOINTS:
            continue

        for point in nodes:
            travelled = cost + math.dist(here, point)
            estimate = travelled + remaining[point]
            if estimate > scene.max_distance + TOLERANCE_M:
                continue
            if travelled >= best.get(point, math.inf):
                continue
            if not check_obstacles(scene, (here, point))[1]:
                continue
            best[point] = travelled
            heapq.heappush(frontier, (estimate, travelled, (*path, point)))


def generate_routes(
    scene: Scene, strategy: Strategy, *, seed: int = 0
) -> tuple[RouteValidation, ...]:
    """Return all validation reports, including failures for replanning feedback.

    A different seed changes the open-space samples in A*. An empty batch
    means this search found no candidate, never a proof of infeasibility.
    """
    if strategy not in ("direct", "detour", "astar"):
        raise ValueError(f"Unknown planning strategy: {strategy}")
    candidates: Iterable[Waypoints]
    if strategy == "direct" or scene.start == scene.goal:
        candidates = [(scene.start, scene.goal)]
    elif strategy == "detour":
        candidates = _detours(scene, first_attempt=seed == 0)
    else:
        candidates = _astar(scene, seed)
    return tuple(validate_route(scene, path) for path in dict.fromkeys(candidates))
