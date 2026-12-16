"""Rank valid candidates and choose up to three mutually distinct routes."""

import math
from collections.abc import Iterable
from decimal import Decimal
from functools import cache

from .distinctness import are_distinct
from .models import Preference
from .validator import RouteValidation


PRIMARY_TIE_M = Decimal("0.001")


def rank_routes(
    reports: Iterable[RouteValidation], preference: Preference
) -> list[RouteValidation]:
    """Resolve primary ties against the best value in each group."""
    if preference not in ("shortest", "clearance"):
        raise ValueError(f"Unknown route preference: {preference}")

    def metrics(route: RouteValidation) -> tuple[float, float]:
        # All routes in a scene with no obstacles tie on clearance.
        gap = route.min_clearance_m
        by_clearance = -gap if gap is not None else -math.inf
        if preference == "shortest":
            return route.length_m, by_clearance
        return by_clearance, route.length_m

    ordered = sorted((r for r in reports if r.valid), key=lambda r: metrics(r)[0])
    ranked = []
    start = 0
    while start < len(ordered):
        # Anchoring avoids a chain of near-ties spanning more than 1 mm.
        # Use decimal arithmetic only for the inclusive 1 mm boundary.
        # For example, 1.002 - 1.001 in binary floats is just over 0.001.
        limit = Decimal(str(metrics(ordered[start])[0])) + PRIMARY_TIE_M
        end = start + 1
        while end < len(ordered) and Decimal(str(metrics(ordered[end])[0])) <= limit:
            end += 1
        group = sorted(
            ordered[start:end], key=lambda r: (metrics(r)[1], len(r.waypoints), r.waypoints)
        )
        ranked.extend(group)
        start = end
    return ranked


def select_routes(
    reports: Iterable[RouteValidation], preference: Preference
) -> tuple[RouteValidation, ...]:
    """Prefer a full set, then the best ranks available for that set size."""
    routes = rank_routes(dict.fromkeys(reports), preference)

    @cache
    def distinct(i: int, j: int) -> bool:
        return are_distinct(routes[i].waypoints, routes[j].waypoints)

    # A greedy pick can block a valid triple. Try pairs in rank order and
    # keep the first distinct pair as a fallback if no triple exists.
    fallback = tuple(routes[:1])
    for i, first in enumerate(routes):
        for j in range(i + 1, len(routes)):
            if not distinct(i, j):
                continue
            if len(fallback) == 1:
                fallback = first, routes[j]
            for k in range(j + 1, len(routes)):
                if distinct(i, k) and distinct(j, k):
                    return first, routes[j], routes[k]
    return fallback
