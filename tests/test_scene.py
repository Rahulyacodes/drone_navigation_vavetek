"""Exercise the same file loader the CLI will use."""

import json
from pathlib import Path

import pytest

from navigation.scene import SceneInputError, load_scene


DATASETS = Path(__file__).resolve().parents[1] / "datasets"


@pytest.mark.parametrize(
    "case, altitude, obstacle_ids",
    [("A", 9, ["O1"]), ("B", 4, ["O1", "O2"]), ("C", 9, ["wall"])],
)
def test_official_scenes(case, altitude, obstacle_ids):
    scene = load_scene(DATASETS / f"case_{case.lower()}.json")
    assert scene.id == case
    assert scene.start == (1, 5, 2)
    assert scene.goal == (9, 5, 2)
    assert scene.max_altitude == altitude
    assert [obstacle.id for obstacle in scene.obstacles] == obstacle_ids


@pytest.fixture
def scene_data():
    return {
        "id": "custom",
        "bounds": {"min": [-5, -5, -2], "max": [8, 8, 8]},
        "start": [-3, 0, 1.5],
        "goal": [6, 2, 1],
        "max_altitude": 5,
        "max_distance": 18,
        "clearance": 0,
        "obstacles": [],
    }


def write_scene(tmp_path, data):
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_custom_scene_with_default_preference(tmp_path, scene_data):
    scene = load_scene(write_scene(tmp_path, scene_data))
    assert scene.preference == "shortest"
    assert scene.start == (-3, 0, 1.5)
    assert scene.obstacles == ()
    assert scene.clearance == 0


def test_unreachable_goal_is_well_formed(tmp_path, scene_data):
    scene_data.update(goal=[6, 2, 7], preference="clearance")
    scene = load_scene(write_scene(tmp_path, scene_data))
    assert scene.goal[2] > scene.max_altitude
    assert scene.preference == "clearance"


@pytest.mark.parametrize(
    "field, value",
    [
        ("id", "  "),
        ("start", [0, 0, 1, 2]),
        ("start", [True, 0, 1]),
        ("goal", [0, 1, float("nan")]),
        ("max_altitude", "5"),
        ("max_distance", 0),
        ("clearance", -0.1),
        ("clearance", float("inf")),
        ("preference", "fastest"),
        ("bounds", {"min": [0, 3, 0], "max": [4, 2, 4]}),
        ("obstacles", [{"id": "X", "min": [2, 0, 0], "max": [1, 1, 1]}]),
        ("obstacles", [{"min": [0, 0, 0], "max": [1, 1, 1]}]),
    ],
)
def test_invalid_field_is_identified(tmp_path, scene_data, field, value):
    scene_data[field] = value
    with pytest.raises(SceneInputError, match=field):
        load_scene(write_scene(tmp_path, scene_data))


def test_incomplete_goal_explains_expected_format(tmp_path, scene_data):
    scene_data["goal"] = [9, 5]
    with pytest.raises(SceneInputError, match="goal.*exactly 3 coordinates"):
        load_scene(write_scene(tmp_path, scene_data))


def test_missing_required_field(tmp_path, scene_data):
    del scene_data["start"]
    with pytest.raises(SceneInputError, match="start"):
        load_scene(write_scene(tmp_path, scene_data))


def test_broken_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"goal":', encoding="utf-8")
    with pytest.raises(SceneInputError, match="Invalid JSON"):
        load_scene(path)


def test_missing_file(tmp_path):
    with pytest.raises(SceneInputError, match="Cannot read"):
        load_scene(tmp_path / "missing.json")
