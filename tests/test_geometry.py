import math

import pytest

from navigation.geometry import point_box_distance, route_length, segment_box_distance
from navigation.models import Box


BOX = Box(min=(0, 0, 0), max=(1, 1, 1))


def test_length_includes_vertical_motion_and_repeated_waypoints():
    points = [(0, 0, 0), (3, 4, 0), (3, 4, 0), (3, 4, 2)]
    assert route_length(points) == 7


@pytest.mark.parametrize(
    "point, expected",
    [
        ((0.5, 0.5, 0.5), 0),
        ((1, 1, 1), 0),
        ((0.5, 0.5, 3), 2),
        ((-3, 5, 0.5), 5),
        ((-1, -2, -2), 3),
    ],
)
def test_point_and_zero_length_segment(point, expected):
    assert point_box_distance(point, BOX) == pytest.approx(expected)
    assert segment_box_distance(point, point, BOX) == pytest.approx(expected)


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ((-2, 0.5, 0.5), (2, 0.5, 0.5), 0),  # through the interior
        ((-2, 0.5, 1), (2, 0.5, 1), 0),  # along a face
        ((-1, 1, 0), (1, -1, 0), 0),  # touches one corner
        ((-2, 0.5, 1.5), (2, 0.5, 1.5), 0.5),
        ((-3, -1, 0), (-1, -1, 0), math.sqrt(2)),  # closest at the endpoint
        ((-2, 1, 0.5), (2, -3, 0.5), math.sqrt(0.5)),  # closest to an edge
        ((-2, 1, -1), (2, -3, -1), math.sqrt(1.5)),  # closest to a corner
    ],
)
def test_full_segment_distance_in_both_directions(start, end, expected):
    assert segment_box_distance(start, end, BOX) == pytest.approx(expected)
    assert segment_box_distance(end, start, BOX) == pytest.approx(expected)


def test_thin_obstacle_between_sample_positions():
    box = Box(min=(0.1234, 0, 0), max=(0.1235, 1, 1))
    assert segment_box_distance((0, 0.5, 0.5), (1, 0.5, 0.5), box) == 0
