from pathlib import Path

import pytest

from navigation.feasibility import prove_infeasible
from navigation.models import Obstacle
from navigation.scene import load_scene
from navigation.validator import validate_route


DATASETS = Path(__file__).resolve().parents[1] / "datasets"


@pytest.fixture
def scene():
    return load_scene(DATASETS / "case_c.json")


def test_case_c_is_proven_without_search(scene):
    proof = prove_infeasible(scene)
    assert proof.code == "WALL_SEPARATES_START_GOAL"
    assert "x=5" in proof.reason and "wall" in proof.reason


@pytest.mark.parametrize("case", ["a", "b"])
def test_invalid_direct_route_is_not_a_proof(case):
    scene = load_scene(DATASETS / f"case_{case}.json")
    assert not validate_route(scene, [scene.start, scene.goal]).valid
    assert prove_infeasible(scene) is None


@pytest.mark.parametrize(
    "field, point",
    [("start", (-1, 0, 0)), ("goal", (9, 5, 10)), ("start", (3.7, 5, 2))],
)
def test_endpoint_violations(scene, field, point):
    proof = prove_infeasible(scene.model_copy(update={field: point}))
    assert proof.code == "START_OR_GOAL_INVALID"
    assert field in proof.reason.lower()


def test_distance_lower_bound_obeys_tolerance(scene):
    empty = scene.model_copy(update={"obstacles": (), "max_distance": 8 - 0.5e-6})
    assert prove_infeasible(empty) is None
    proof = prove_infeasible(empty.model_copy(update={"max_distance": 8 - 2e-6}))
    assert proof.code == "DISTANCE_LIMIT"


def test_gap_at_exact_clearance_is_legal(scene):
    wall = Obstacle(id="lower", min=(4, 0, 0), max=(6, 10, 8.5))
    scene = scene.model_copy(update={"obstacles": (wall,)})
    assert prove_infeasible(scene) is None
    assert validate_route(scene, [scene.start, (3, 5, 9), (7, 5, 9), scene.goal]).valid
    lower = scene.model_copy(update={"max_altitude": 8.9})
    assert prove_infeasible(lower).code == "WALL_SEPARATES_START_GOAL"


def test_small_gaps_on_two_axes_can_leave_a_diagonal_opening(scene):
    # The far corner is sqrt(0.4^2 + 0.4^2) metres from the obstacle.
    wall = Obstacle(id="corner", min=(4, 0, 0), max=(6, 9.6, 8.6))
    scene = scene.model_copy(update={"obstacles": (wall,)})
    assert prove_infeasible(scene) is None
    assert validate_route(scene, [scene.start, (3, 10, 9), (7, 10, 9), scene.goal]).valid


def test_floor_separates_vertical_endpoints_in_reverse_order(scene):
    floor = Obstacle(id="floor", min=(0, 0, 4), max=(10, 10, 6))
    vertical = scene.model_copy(update={"obstacles": (floor,), "start": (1, 5, 8)})
    proof = prove_infeasible(vertical)
    assert proof.code == "WALL_SEPARATES_START_GOAL"
    assert "z=5" in proof.reason


def test_wall_beyond_both_endpoints_does_not_separate_them(scene):
    assert prove_infeasible(scene.model_copy(update={"goal": (3, 5, 2)})) is None


def test_zero_clearance_allows_touching_but_not_crossing_the_interior(scene):
    touching = scene.model_copy(update={"clearance": 0})
    assert prove_infeasible(touching) is None
    wall = Obstacle(id="wide", min=(4, -1, -1), max=(6, 11, 11))
    blocked = touching.model_copy(update={"obstacles": (wall,)})
    assert prove_infeasible(blocked).code == "WALL_SEPARATES_START_GOAL"
