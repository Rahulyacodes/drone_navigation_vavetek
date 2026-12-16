"""Exercise one planning attempt at a time, without an LLM."""

from pathlib import Path

import pytest

from navigation.models import Scene
from navigation.planner import generate_routes
from navigation.scene import load_scene
from navigation.validator import validate_route


DATASETS = Path(__file__).resolve().parents[1] / "datasets"


def test_case_a_direct_attempt_records_rejection():
    scene = load_scene(DATASETS / "case_a.json")
    (report,) = generate_routes(scene, "direct")
    assert report.waypoints == (scene.start, scene.goal)
    assert report.failed_checks == ("obstacle_clearance",)


def test_case_a_detours_include_both_sides_and_over_the_top():
    scene = load_scene(DATASETS / "case_a.json")
    reports = generate_routes(scene, "detour")
    paths = [r.waypoints for r in reports if r.valid]
    assert any(min(y for _, y, _ in path) <= 2.5 for path in paths)
    assert any(max(y for _, y, _ in path) >= 7.5 for path in paths)
    assert any(max(z for _, _, z in path) >= 5.5 for path in paths)
    assert len({r.waypoints for r in reports}) == len(reports)
    assert all(r == validate_route(scene, r.waypoints) for r in reports)


def test_case_b_tight_passage_closes_as_clearance_increases():
    scene = load_scene(DATASETS / "case_b.json")
    valid = [r for r in generate_routes(scene, "detour") if r.valid]
    assert len(valid) >= 3
    assert all(z <= 4 for r in valid for _, _, z in r.waypoints)
    narrow = next(r for r in valid if any(y == 2.5 for _, y, _ in r.waypoints))
    assert narrow.min_clearance_m == pytest.approx(0.5)
    assert max(r.min_clearance_m for r in valid) == pytest.approx(3.0)

    wider = scene.model_copy(update={"clearance": 0.51})
    assert not validate_route(wider, narrow.waypoints).valid
    (alternative,) = generate_routes(wider, "astar")
    assert alternative.valid
    assert max(y for _, y, _ in alternative.waypoints) >= 7.51


@pytest.mark.parametrize("strategy", ["direct", "detour", "astar"])
def test_case_c_no_valid_candidate(strategy):
    scene = load_scene(DATASETS / "case_c.json")
    assert not any(r.valid for r in generate_routes(scene, strategy))


def test_astar_turns_around_alternating_walls():
    scene = Scene(
        id="staggered",
        bounds={"min": [0, 0, 0], "max": [14, 10, 3]},
        start=[1, 5, 1],
        goal=[13, 5, 1],
        max_altitude=2,
        max_distance=40,
        clearance=0.5,
        obstacles=[
            {"id": str(x), "min": [x, y, 0], "max": [x + 1, y + 7, 3]}
            for x, y in [(3, 0), (6, 3), (9, 0)]
        ],
    )
    assert not any(r.valid for r in generate_routes(scene, "detour"))
    (report,) = generate_routes(scene, "astar", seed=8)
    assert report.valid
    assert report == validate_route(scene, report.waypoints)
    assert 4 < len(report.waypoints) <= 30
    assert generate_routes(scene, "astar", seed=8) == (report,)
    assert generate_routes(scene.model_copy(update={"max_distance": 12.0}), "astar") == ()


@pytest.mark.parametrize("strategy", ["detour", "astar"])
def test_descending_vertical_journey_around_a_shelf(strategy):
    scene = Scene(
        id="vertical",
        bounds={"min": [-4, -4, -4], "max": [4, 4, 4]},
        start=[0, 0, 3],
        goal=[0, 0, -3],
        max_altitude=4,
        max_distance=12,
        clearance=0.25,
        obstacles=[{"id": "shelf", "min": [-4, -1, -1], "max": [4, 1, 1]}],
    )
    valid = [r for r in generate_routes(scene, strategy) if r.valid]
    assert valid
    assert all(r.waypoints[0] == scene.start and r.waypoints[-1] == scene.goal for r in valid)


def test_open_scene_with_tight_distance_budget():
    scene = load_scene(DATASETS / "case_a.json").model_copy(
        update={"obstacles": (), "max_distance": 10.0}
    )
    (direct,) = generate_routes(scene, "direct")
    assert direct.valid and direct.length_m == 8
    assert generate_routes(scene, "astar") == (direct,)
    detours = generate_routes(scene, "detour")
    assert sum(r.valid for r in detours) >= 2
    assert any("distance" in r.failed_checks for r in detours)


@pytest.mark.parametrize("strategy", ["direct", "detour", "astar"])
def test_start_equals_goal(strategy):
    original = load_scene(DATASETS / "case_a.json")
    scene = original.model_copy(update={"goal": original.start})
    (report,) = generate_routes(scene, strategy)
    assert report.valid and report.length_m == 0
    assert report.waypoints == (scene.start, scene.goal)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="Unknown planning strategy"):
        generate_routes(load_scene(DATASETS / "case_a.json"), "unknown")
