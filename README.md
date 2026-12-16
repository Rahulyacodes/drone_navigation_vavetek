# Autonomous 3D Navigation Agent

The navigation engine loads scenes, checks feasibility, generates and validates
candidate routes, and selects up to three alternatives. The agent and the
command-line interface are pending.

## Setup

Use Python 3.10 or newer. From the project root, create the environment once.

```sh
python -m venv .venv
```

In Fish, activate the environment for each new terminal session.

```fish
source .venv/bin/activate.fish
```

For Bash or Zsh, use `source .venv/bin/activate`. Install the dependencies
after creating the environment and whenever `requirements.txt` changes.

```sh
python -m pip install -r requirements.txt
```

## Load a scene

From Python at the project root, load a JSON file into a read-only scene.

```python
from navigation.scene import load_scene

scene = load_scene("datasets/case_b.json")
print(scene.max_altitude)     # 4.0
print(scene.obstacles[1].id)  # O2
```

`load_scene` raises `SceneInputError` for unreadable files or malformed data.
Pydantic checks that each point has three finite numbers and each box has
ordered corners. Distance limits must be positive and clearance can be zero.
The preference defaults to `shortest` when omitted.

The loader preserves well-formed constraints even when they prevent a route.
For example, a goal above the altitude cap needs a feasibility check later.

## Validate a route

```python
from navigation.scene import load_scene
from navigation.validator import validate_route

scene = load_scene("datasets/case_a.json")
report = validate_route(scene, [scene.start, scene.goal])
print(report.valid, report.failed_checks)  # False ('obstacle_clearance',)
print(report.length_m, report.min_clearance_m)  # 8.0 0.0
```

Candidates must have 2–30 finite 3D points, beginning and ending exactly at
the scene endpoints. Invalid structure raises `RouteInputError`. For a
well-formed route, the report contains the measured length, minimum obstacle
clearance and all failed checks. Checks use a tolerance of 0.000001 m before
rounding for display.

Straight segments stay within a box and below an altitude cap if both endpoints
do. An obstacle can interrupt a segment between its endpoints. To find the
closest approach, `navigation/geometry.py` splits each segment where it crosses
the planes of the box faces. On each piece, squared distance is a quadratic
function. Checking its minimum on that piece covers the entire path, including
near edges and corners.

Two edge cases affect interpretation. At zero clearance, contact with a surface
is allowed and entering the interior fails. With no obstacles, the clearance
check passes and the internal metric is `None`. The result schema requires a
number, so the output convention for empty scenes is still open.

## Generate candidate routes

```python
from navigation.planner import generate_routes
from navigation.scene import load_scene

scene = load_scene("datasets/case_b.json")
reports = generate_routes(scene, "detour")
for report in reports:
    if report.valid:
        print(report.waypoints, report.length_m, report.min_clearance_m)
```

Each call runs one strategy and validates its candidates. This counts as one
planning attempt even when a batch contains several routes. Reports include
rejected candidates so the caller can inspect the reasons before retrying.

| Strategy | How it works |
| --- | --- |
| `direct` | Test the segment from start to goal. |
| `detour` | Try bends in open space and turns around obstacle faces offset by the required clearance. Include wider paths near the scene boundaries. |
| `astar` | Search for a multi-turn path between obstacle corners offset by the required clearance and sampled points in open space. |

A* checks each proposed connection against the obstacles. It explores paths
in order of distance travelled plus straight-line distance remaining. The
search uses at most 192 points, including the endpoints, and tries 32 open-space
samples. Passing a different integer `seed` changes those samples for a retry.
The same inputs and seed reproduce the same result.

The strategies can miss feasible paths and do not guarantee a global optimum.
A search with no valid candidate cannot establish infeasibility. Exact duplicates
are removed within a batch.

## Select distinct routes

```python
from navigation.feasibility import prove_infeasible
from navigation.planner import generate_routes
from navigation.ranking import select_routes
from navigation.scene import load_scene

scene = load_scene("datasets/case_b.json")
proof = prove_infeasible(scene)
if proof is not None:
    print(proof.code, proof.reason)
else:
    reports = generate_routes(scene, "detour")
    for preference in ("shortest", "clearance"):
        selected = select_routes(reports, preference)
        if selected:
            best = selected[0]
            print(preference, round(best.length_m, 3), best.min_clearance_m)
```

Pass reports from the same scene and constraints. Changing the preference
can reuse those reports. A change to obstacles or limits requires revalidation.

- **Distinctness.** Sample each segment every 0.02 m, including its endpoints.
  Check both directions. A sample must be at least 1.5 m from the entire other
  path, measured to the nearest point on any segment.
- **Ranking.** For each rank, compare candidates within 0.001 m (inclusive)
  of the best remaining primary value. For shortest, greater clearance wins
  the tie. For clearance, shorter length wins. Apply the tolerance only to
  the primary metric. If still tied, prefer fewer waypoints, then compare
  numeric coordinates in order from the first waypoint to the last.
- **Selection.** Exclude invalid routes and choose the highest-ranked mutually
  distinct triple. If no triple exists among the candidates, return the best
  pair, one route or an empty tuple. Re-rank the selected routes so discarded
  candidates cannot affect tie-breaking. Recommend the first returned route.
- **Infeasibility.** A proof requires an invalid endpoint, a straight-line
  distance exceeding the budget, or a single obstacle blocking an entire
  cross-section between start and goal. The wall test checks the furthest
  corners of the allowed crossing plane, including the altitude cap and
  tolerance. Multiple obstacles acting together may escape these checks.
  A return value of `None` means the checks were inconclusive.

## Offline tests

```sh
python -m pytest -q
```

The tests cover the three datasets, malformed inputs, segment geometry, route
limits and tolerances. They compare measured metrics with the Case A example,
check the result schema and exercise pathfinding through a narrow passage,
around staggered walls and during a vertical descent. Selection tests cover
rank ties, separation thresholds, changes of preference and wall proofs.
