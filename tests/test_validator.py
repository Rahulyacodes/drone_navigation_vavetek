import json
from pathlib import Path

import pytest

from navigation.models import Scene
from navigation.scene import load_scene
from navigation.validator import RouteInputError, validate_route


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scene():
    return load_scene(ROOT / "datasets/case_a.json")


def test_official_example_routes(scene):
    example = ROOT / "examples/sample_result_case_a.json"
    result = json.loads(example.read_text(encoding="utf-8"))
    for route in result["routes"]:
        report = validate_route(scene, route["waypoints"])
        assert report.valid, route["id"]
        assert round(report.length_m, 3) == route["length_m"]
        assert round(report.min_clearance_m, 3) == route["min_clearance_m"]


def test_direct_segment_has_safe_endpoints_but_crosses_obstacle(scene):
    report = validate_route(scene, [scene.start, scene.goal])
    assert not report.valid
    assert report.failed_checks == ("obstacle_clearance",)
    assert report.length_m == 8
    assert report.min_clearance_m == 0


def test_all_obstacles_are_checked():
    scene = load_scene(ROOT / "datasets/case_b.json")
    # This detour avoids O1 but passes through O2.
    report = validate_route(scene, [scene.start, (3, 1, 2), (7, 1, 2), scene.goal])
    assert report.failed_checks == ("obstacle_clearance",)
    assert report.min_clearance_m == 0


@pytest.mark.parametrize(
    "y, valid", [(7.5, True), (7.5 - 0.5e-6, True), (7.5 - 2e-6, False)]
)
def test_clearance_tolerance_before_rounding(scene, y, valid):
    report = validate_route(scene, [scene.start, (3, y, 2), (7, y, 2), scene.goal])
    assert report.valid is valid
    assert report.min_clearance_m == pytest.approx(y - 7, abs=1e-12)


@pytest.mark.parametrize(
    "point, failures",
    [
        ((5, 10, 9), ()),
        ((5, 10 + 0.5e-6, 9 + 0.5e-6), ()),
        ((5, 10 + 2e-6, 9), ("bounds",)),
        ((5, 0, 9 + 2e-6), ("altitude",)),
        ((5, -1, 20), ("bounds", "altitude", "distance")),
    ],
)
def test_bounds_altitude_and_combined_failures(scene, point, failures):
    report = validate_route(scene, [scene.start, point, scene.goal])
    assert report.failed_checks == failures


@pytest.mark.parametrize(
    "limit, valid", [(8, True), (8 - 0.5e-6, True), (8 - 2e-6, False)]
)
def test_distance_limit_without_obstacles(scene, limit, valid):
    empty = Scene(**{**scene.model_dump(), "obstacles": [], "max_distance": limit})
    report = validate_route(empty, [empty.start, empty.goal])
    assert report.valid is valid
    assert report.min_clearance_m is None
    assert report.failed_checks == (() if valid else ("distance",))


def test_zero_clearance_allows_contact_but_blocks_interior(scene):
    zero = Scene(**{**scene.model_dump(), "clearance": 0})
    touching = validate_route(zero, [zero.start, (3, 7, 2), (7, 7, 2), zero.goal])
    assert touching.min_clearance_m == 0
    assert touching.valid
    assert not validate_route(zero, [zero.start, zero.goal]).valid


def test_waypoint_limit_includes_start_and_goal(scene):
    points = [scene.start] * 27 + [(3, 8, 2), (7, 8, 2), scene.goal]
    assert validate_route(scene, points).valid
    with pytest.raises(RouteInputError):
        validate_route(scene, [scene.start, *points])


@pytest.mark.parametrize(
    "points",
    [
        [],
        [(1, 5, 2)],
        [(0, 5, 2), (9, 5, 2)],
        [(1, 5, 2), (9, 4, 2)],
        [(1, 5, 2), (4, 6), (9, 5, 2)],
        [(1, 5, 2), (4, 6, float("nan")), (9, 5, 2)],
        [(1, 5, 2), (4, "6", 3), (9, 5, 2)],
    ],
)
def test_malformed_candidates_are_rejected(scene, points):
    with pytest.raises(RouteInputError):
        validate_route(scene, points)
