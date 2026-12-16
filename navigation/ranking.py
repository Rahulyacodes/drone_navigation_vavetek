"""Rank valid candidates and choose up to three mutually distinct routes."""

import math
from bisect import bisect_right
from collections.abc import Iterable
from decimal import Decimal
from functools import cache

from .distinctness import are_distinct
from .models import Preference
from .validator import RouteValidation, Waypoints


PRIMARY_TIE_M = Decimal("0.001")


def rank_routes(
    reports: Iterable[RouteValidation], preference: Preference
) -> list[RouteValidation]:
    """Resolve each rank relative to the best remaining primary value."""
    if preference not in ("shortest", "clearance"):
        raise ValueError(f"Unknown route preference: {preference}")

    def by_clearance(route: RouteValidation) -> float:
        # All routes in a scene with no obstacles tie on clearance.
        gap = route.min_clearance_m
        return -gap if gap is not None else -math.inf

    def primary(route: RouteValidation) -> Decimal:
        # Decimal keeps the 1 mm boundary inclusive without rounding metrics.
        value = route.length_m if preference == "shortest" else by_clearance(route)
        return Decimal(str(value))

    def tie_breakers(route: RouteValidation) -> tuple[float, int, Waypoints]:
        other = by_clearance(route) if preference == "shortest" else route.length_m
        return other, len(route.waypoints), route.waypoints

    candidates = sorted((r for r in reports if r.valid), key=primary)
    ranked = []
    while candidates:
        # Recompute the tie window after each pick. Two candidates on
        # opposite sides of a previous cutoff can still be within 1 mm.
        limit = primary(candidates[0]) + PRIMARY_TIE_M
        end = bisect_right(candidates, limit, key=primary)
        winner = min(range(end), key=lambda i: tie_breakers(candidates[i]))
        ranked.append(candidates.pop(winner))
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
                    # Removed near-duplicates must not affect the final ranks.
                    return tuple(rank_routes((first, routes[j], routes[k]), preference))
    return tuple(rank_routes(fallback, preference))
