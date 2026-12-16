"""Compare the shapes of two routes in both directions."""

import math
from collections.abc import Iterator
from itertools import pairwise

from .models import Point
from .validator import Waypoints


SAMPLE_STEP_M = 0.02
MIN_SEPARATION_M = 1.5


def _samples(path: Waypoints) -> Iterator[Point]:
    """Include each corner and sample each straight segment every 2 cm."""
    yield path[0]
    for start, end in pairwise(path):
        length = math.dist(start, end)
        for i in range(1, math.ceil(length / SAMPLE_STEP_M)):
            t = i * SAMPLE_STEP_M / length
            yield tuple(a + t * (b - a) for a, b in zip(start, end))
        yield end


def _has_separated_point(source: Waypoints, target: Waypoints) -> bool:
    # Compare a sample to the entire other path. Checking only its waypoints
    # could mistake a long, straight segment for an opening between points.
    segments = []
    for start, end in pairwise(target):
        delta = tuple(b - a for a, b in zip(start, end))
        segments.append((start, delta, sum(d * d for d in delta)))

    for point in _samples(source):
        for start, delta, squared_length in segments:
            # Project onto the line, then clamp to the ends of the segment.
            t = 0.0
            if squared_length:
                dot = sum((p - a) * d for p, a, d in zip(point, start, delta))
                t = min(1.0, max(0.0, dot / squared_length))
            nearest = tuple(a + t * d for a, d in zip(start, delta))
            if math.dist(point, nearest) < MIN_SEPARATION_M:
                break
        else:
            return True
    return False


def are_distinct(first: Waypoints, second: Waypoints) -> bool:
    """A point on either route must be at least 1.5 m from the other route."""
    if first == second:
        return False
    return _has_separated_point(first, second) or _has_separated_point(second, first)
