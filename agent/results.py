"""Convert a finished search or a request failure to the assignment's result format."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from navigation.models import Scene
from navigation.validator import RouteValidation

from .state import MAX_ATTEMPTS, AgentState


SCHEMA = Path(__file__).resolve().parents[1] / "schema" / "result.schema.json"
VALIDATOR = Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def _base(scene_id: str, request: str, attempts: int) -> dict:
    return {
        "schema_version": "1.0",
        "scene_id": scene_id,
        "request": request,
        "preference": None,
        "constraints_applied": None,
        "routes": [],
        "recommended_route_id": None,
        "attempts": attempts,
        "max_attempts": MAX_ATTEMPTS,
    }


def error_result(scene_id: str, request: str, code: str, message: str, attempts: int = 0) -> dict:
    return {
        **_base(scene_id, request, attempts),
        "status": "error",
        "error": {"code": code, "message": message},
        "explanation": message,
    }


def _route(scene: Scene, report: RouteValidation, rank: int) -> dict:
    if not report.valid:
        raise ValueError("A rejected route cannot be recommended")
    gap = report.min_clearance_m
    route = {
        "id": f"R{rank}",
        "rank": rank,
        "length_m": round(report.length_m, 3),
        "min_clearance_m": round(gap, 3) if gap is not None else round(scene.clearance, 3),
        "waypoints": [list(point) for point in report.waypoints],
        "validation": {
            "status": "valid",
            "checks": {"obstacle_clearance": True, "bounds": True, "altitude": True, "distance": True},
        },
    }
    if gap is None:
        # No obstacle defines a finite minimum. The schema requires a numeric field.
        route["clearance_unbounded"] = True
    return route


def build_result(state: AgentState) -> dict:
    """Use only the agent's validated reports, full-precision ranking and proof."""
    if not state.done:
        raise ValueError("The search is still in progress")
    scene = state.scene
    result = _base(scene.id, state.request, state.attempts)
    result["preference"] = scene.preference
    constraints = scene.model_dump(
        mode="json", include={"start", "goal", "max_altitude", "max_distance", "clearance"}
    )
    constraints["obstacle_ids"] = [box.id for box in scene.obstacles]
    result["constraints_applied"] = constraints
    routes = [_route(scene, report, rank) for rank, report in enumerate(state.selected, 1)]
    result["routes"] = routes
    rejected = dict.fromkeys(
        report for batch in state.history for report in batch.reports if not report.valid
    )
    if rejected:
        result["rejected_routes"] = [
            {"id": f"X{i}", "waypoints": [list(p) for p in report.waypoints],
             "failed_checks": list(report.failed_checks)}
            for i, report in enumerate(rejected, 1)
        ]

    explanation = []
    if state.proof:
        result["status"] = "infeasible"
        result["shortfall"] = {
            "kind": "proven", "code": state.proof.code, "reason": state.proof.reason,
        }
        explanation.append(state.proof.reason)
    elif len(routes) < 3:
        result["status"] = "partial" if routes else "not_found"
        noun = "route" if len(routes) == 1 else "routes"
        reason = f"Found {len(routes)} distinct valid {noun} after all {state.attempts} planning attempts."
        result["shortfall"] = {
            "kind": "budget_exhausted", "code": "SEARCH_BUDGET_EXHAUSTED", "reason": reason,
        }
        explanation.append(reason)
    else:
        result["status"] = "ok"
    if routes:
        first = routes[0]
        result["recommended_route_id"] = first["id"]
        preference = "shortest" if scene.preference == "shortest" else "greatest-clearance"
        explanation.append(f"R1 ranks first under the {preference} preference.")
        if first.get("clearance_unbounded"):
            explanation.append(
                f"It measures {first['length_m']:.3f} m. There are no obstacles, so the "
                "clearance field reports the required lower bound."
            )
        else:
            explanation.append(
                f"It measures {first['length_m']:.3f} m with "
                f"{first['min_clearance_m']:.3f} m minimum clearance."
            )
    result["explanation"] = " ".join(explanation)
    return result


def encode_result(result: dict) -> str:
    """Reject non-finite numbers and invalid output before touching the result file."""
    VALIDATOR.validate(result)
    # Put the decision before long waypoint arrays without changing the schema.
    first = ("schema_version", "scene_id", "status", "request", "preference",
             "recommended_route_id", "explanation", "shortfall", "error", "attempts", "max_attempts")
    overview = {key: result[key] for key in first if key in result}
    return json.dumps(overview | result, allow_nan=False, indent=2) + "\n"
