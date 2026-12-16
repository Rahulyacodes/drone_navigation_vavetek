from itertools import combinations, permutations
from math import sqrt
from pathlib import Path

import pytest

from navigation.distinctness import are_distinct
from navigation.models import Scene
from navigation.planner import generate_routes
from navigation.ranking import rank_routes, select_routes
from navigation.scene import load_scene
from navigation.validator import RouteValidation, validate_route


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
START, GOAL = (0, 0, 0), (10, 0, 0)
DIRECT = (START, GOAL)


@pytest.mark.parametrize("offset, expected", [(0, False), (1.4999, False), (1.5, True)])
def test_separation_threshold_in_either_direction(offset, expected):
    # The detour includes the whole straight route plus an extra excursion.
    detour = (START, START, (5, 0, 0), (5, 0, offset), (5, 0, 0), GOAL)
    assert are_distinct(DIRECT, detour) is expected
    assert are_distinct(detour, DIRECT) is expected


def test_shared_waypoints_can_have_different_segments():
    a, b = (0, 10, 0), (10, 10, 0)
    assert are_distinct((START, a, b, GOAL), (START, b, a, GOAL))


def test_corner_near_the_middle_of_a_segment_is_not_a_new_route():
    assert not are_distinct(DIRECT, (START, (5, 0.1, 0), GOAL))


def test_primary_ties_use_other_metric_then_point_count_then_coordinates():
    short = RouteValidation(DIRECT, 10, 0.5, ())
    left = RouteValidation((START, (5, -1, 0), GOAL), 10.001, 1.0, ())
    right = RouteValidation((START, (5, 1, 0), GOAL), 10.001, 1.0, ())
    extra = RouteValidation((START, START, GOAL), 10, 0.5, ())
    outside = RouteValidation((START, (5, 3, 0), GOAL), 10.0011, 3.0, ())
    reports = [right, extra, outside, short, left]
    expected = [left, right, short, extra, outside]
    assert rank_routes(reports, "shortest") == expected
    assert rank_routes(reversed(reports), "shortest") == expected


@pytest.mark.parametrize("smaller, larger", [(0.999, 1.0), (1.001, 1.002)])
def test_clearance_tie_prefers_shorter_path(smaller, larger):
    short = RouteValidation(DIRECT, 10, smaller, ())
    long = RouteValidation((START, (5, 1, 0), GOAL), 11, larger, ())
    assert rank_routes([long, short], "clearance") == [short, long]


@pytest.mark.parametrize("preference", ["shortest", "clearance"])
@pytest.mark.parametrize("difference, tied", [(0.0009, True), (0.001, True), (0.0011, False)])
def test_only_primary_metric_gets_a_tolerance(preference, difference, tied):
    # The secondary winner has more waypoints and only a 0.1 mm advantage.
    if preference == "shortest":
        primary, secondary = (10, 1), (10 + difference, 1.0001)
    else:
        primary, secondary = (10, 1), (9.9999, 1 - difference)
    a = RouteValidation(DIRECT, *primary, ())
    b = RouteValidation((START, (5, 2, 0), GOAL), *secondary, ())
    expected = [b, a] if tied else [a, b]
    assert rank_routes([a, b], preference) == expected
    assert rank_routes([b, a], preference) == expected


@pytest.mark.parametrize("preference", ["shortest", "clearance"])
def test_waypoint_count_precedes_numeric_lexicographic_order(preference):
    fewer = RouteValidation((START, (5, 9, 0), GOAL), 20, 2, ())
    early = RouteValidation((START, (2, 1, 0), (4, 2, 2), GOAL), 20, 2, ())
    late = RouteValidation((START, (2, 1, 0), (4, 2, 10), GOAL), 20, 2, ())
    for order in permutations([fewer, early, late]):
        assert rank_routes(order, preference) == [fewer, early, late]


@pytest.mark.parametrize("preference", ["shortest", "clearance"])
def test_tie_window_moves_when_a_rank_is_assigned(preference):
    # A beats B. Once A is ranked, C ties B on primary and wins on secondary.
    metrics = (
        [(10, 3), (10.0008, 1), (10.0016, 2)]
        if preference == "shortest" else
        [(10, 3), (12, 2.9992), (11, 2.9984)]
    )
    a, b, c = [
        RouteValidation((START, (5, y, 0), GOAL), length, gap, ())
        for y, (length, gap) in zip((0, 3, -3), metrics)
    ]
    for order in permutations([a, b, c]):
        assert rank_routes(order, preference) == [a, c, b]


def test_removed_near_duplicate_cannot_change_recommended_route():
    scene = Scene(
        id="ties", bounds={"min": [0, -5, 0], "max": [8, 5, 2]},
        start=[0, 0, 1], goal=[8, 0, 1], max_altitude=2, max_distance=15, clearance=0.5,
        obstacles=[{"id": "box", "min": [3.95, 1, 0], "max": [4.05, 1.5, 2]}],
    )

    def detour(length, side):
        # Two equal segments with 4 m of horizontal travel each.
        y = side * sqrt((length / 2) ** 2 - 4 ** 2)
        return validate_route(scene, [scene.start, (4, y, 1), scene.goal])

    a, b, c = detour(10, 1), detour(10.0008, 1), detour(10.0016, -1)
    assert all(route.valid for route in (a, b, c))
    assert a.min_clearance_m < b.min_clearance_m < c.min_clearance_m
    assert not are_distinct(a.waypoints, b.waypoints)
    assert select_routes([a, b, c], "shortest") == (c, b)
    assert select_routes([c, b], "shortest") == (c, b)


def test_skip_failed_and_duplicate_candidates_and_handle_partial_results():
    direct = RouteValidation(DIRECT, 10, None, ())
    invalid = RouteValidation(DIRECT, 10, 0, ("obstacle_clearance",))
    detour = RouteValidation((START, (5, 3, 0), GOAL), 12, None, ())
    assert select_routes([invalid], "shortest") == ()
    assert select_routes([direct, direct], "shortest") == (direct,)
    assert select_routes([detour, direct, invalid], "clearance") == (direct, detour)


def test_selection_finds_a_triple_when_greedy_selection_would_stop_at_two():
    direct = RouteValidation(DIRECT, 10, None, ())
    left = RouteValidation((START, (5, -1, 0), GOAL), 10.2, None, ())
    right = RouteValidation((START, (5, 1, 0), GOAL), 10.2, None, ())
    high = RouteValidation((START, (5, 0, 3), GOAL), 11.66, None, ())
    assert select_routes([direct, left, right, high], "shortest") == (left, right, high)


@pytest.mark.parametrize(
    "case, preference, length, clearance",
    [("a", "shortest", 10.071, 0.5), ("b", "shortest", 10.071, 0.5),
     ("b", "clearance", 18.0, 3.0)],
)
def test_public_route_selection(case, preference, length, clearance):
    scene = load_scene(DATASETS / f"case_{case}.json")
    reports = generate_routes(scene, "direct") + generate_routes(scene, "detour")
    selected = select_routes(reports, preference)
    assert len(selected) == 3
    assert round(selected[0].length_m, 3) == length
    assert selected[0].min_clearance_m == clearance
    assert all(validate_route(scene, r.waypoints).valid for r in selected)
    assert all(are_distinct(a.waypoints, b.waypoints) for a, b in combinations(selected, 2))
    assert select_routes(reversed(reports), preference) == selected
