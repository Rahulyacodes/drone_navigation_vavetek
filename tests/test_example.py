"""Check the supplied example against its scene before using it as a reference."""

import json
import math
import unittest
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError


ROOT = Path(__file__).resolve().parents[1]


class CaseAExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = json.loads((ROOT / "datasets/case_a.json").read_text(encoding="utf-8"))
        example = ROOT / "examples/sample_result_case_a.json"
        cls.result = json.loads(example.read_text(encoding="utf-8"))
        schema = json.loads((ROOT / "schema/result.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        cls.validator = Draft202012Validator(schema)

    def test_example_matches_result_schema(self):
        self.validator.validate(self.result)

    def test_schema_rejects_route_with_failed_check(self):
        invalid_result = deepcopy(self.result)
        invalid_result["routes"][0]["validation"]["checks"]["altitude"] = False
        with self.assertRaises(ValidationError):
            self.validator.validate(invalid_result)

    def test_routes_match_scene(self):
        self.assertEqual(self.result["scene_id"], self.scene["id"])
        self.assertEqual(len(self.result["routes"]), 3)
        for route in self.result["routes"]:
            with self.subTest(route=route["id"]):
                self.assertEqual(route["waypoints"][0], self.scene["start"])
                self.assertEqual(route["waypoints"][-1], self.scene["goal"])

    def test_reported_lengths_match_waypoints(self):
        for route in self.result["routes"]:
            with self.subTest(route=route["id"]):
                points = route["waypoints"]
                length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
                self.assertAlmostEqual(length, route["length_m"], delta=0.01)
