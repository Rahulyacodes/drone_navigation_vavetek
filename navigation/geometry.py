"""Continuous distances in metres for straight segments and axis-aligned boxes."""

import math
from collections.abc import Sequence
from itertools import pairwise

from .models import Box, Point


def route_length(waypoints: Sequence[Point]) -> float:
    """Sum Euclidean distances without rounding individual segments."""
    return math.fsum(math.dist(a, b) for a, b in pairwise(waypoints))


def point_box_distance(point: Point, box: Box) -> float:
    """Only axes outside the box contribute to the distance."""
    gaps = (
        max(low - value, 0.0, value - high)
        for value, low, high in zip(point, box.min, box.max)
    )
    return math.hypot(*gaps)


def enters_box_interior(start: Point, end: Point, box: Box) -> bool:
    """Distinguish entering the open box from just touching its surface."""
    # Intersect the intervals in which each coordinate is strictly inside.
    enter, leave = 0.0, 1.0
    for a, b, low, high in zip(start, end, box.min, box.max):
        if a == b:
            if not low < a < high:
                return False
            continue
        t1, t2 = (low - a) / (b - a), (high - a) / (b - a)
        enter = max(enter, min(t1, t2))
        leave = min(leave, max(t1, t2))
        if enter >= leave:
            return False
    return True


def segment_box_distance(start: Point, end: Point, box: Box) -> float:
    """Minimize distance over the full segment, including edges and corners."""
    if start == end:
        return point_box_distance(start, box)

    # t runs from 0 at start to 1 at end. Split where a coordinate crosses
    # a face plane, so the same axes stay outside the box within each piece.
    delta = tuple(b - a for a, b in zip(start, end))
    cuts = {0.0, 1.0}
    for a, step, low, high in zip(start, delta, box.min, box.max):
        if step != 0:
            for face in (low, high):
                t = (face - a) / step
                if 0 < t < 1:
                    cuts.add(t)

    best = math.inf
    for left, right in pairwise(sorted(cuts)):
        # The midpoint identifies which faces matter. For each outside axis
        # the signed gap to its nearest face is offset + t * step.
        middle = (left + right) / 2
        gaps = []
        for a, step, low, high in zip(start, delta, box.min, box.max):
            value = a + middle * step
            if value < low:
                gaps.append((a - low, step))
            elif value > high:
                gaps.append((a - high, step))
        if not gaps:
            return 0.0

        # The sum of squared gaps is quadratic. Its minimum is at the
        # stationary point or the nearest end of this piece.
        speed_squared = sum(step * step for _, step in gaps)
        t = left
        if speed_squared:
            t = -sum(offset * step for offset, step in gaps) / speed_squared
            t = max(left, min(t, right))
        distance = math.hypot(*(offset + t * step for offset, step in gaps))
        best = min(best, distance)
    return best
