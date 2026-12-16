# Development progress

## Step 1 complete — 16 December 2026

- Created an isolated Python 3.14.10 environment and verified Fish activation.
- Added the navigation package, offline tests, setup instructions and ignore rules.
- Recorded the three direct dependencies in `requirements.txt`. All imports
  worked in the shared environment and `pip check` found no conflicts.
- All four tests passed with `python -m pytest -q`. The three sample routes
  match Case A's endpoints and their reported lengths agree within 0.01 m.
  The official schema accepts the example and rejects a copy with a failed
  altitude check.

The development shell could not resolve PyPI. Installation from the user's
terminal succeeded in the shared virtual environment. Tests run offline.

## Step 2 complete — 16 December 2026

- Added read-only Pydantic models for scenes, obstacles and box bounds.
- Added `load_scene` and `SceneInputError`. A malformed point fails during
  loading. A well-formed goal above the altitude limit remains available for
  the feasibility checker.
- All 25 tests passed with `python -m pytest -q`, including 21 scene tests
  covering the official datasets, custom input and failures.

## Step 3 complete — 16 December 2026

- Added continuous segment-to-box distance, route length and route validation.
  The three Case A examples match the published lengths and clearances at
  three decimals. The validator rejected the 8 m direct path through O1.
- All 62 tests passed with `python -m pytest -q`. A separate numerical
  cross-check agreed within 1e-8 m on 2,500 seeded random segments and boxes.
- Provisionally allow contact at zero clearance and reject interior crossings.
  For empty obstacle lists, the validator returns `None` for minimum clearance.
  Resolve the numeric JSON convention when implementing result output.

## Step 4 complete — 16 December 2026

- Added direct, detour and bounded A* strategies in `navigation/planner.py`.
  Each call returns the validator's reports for one attempt. A* uses the
  same segment clearance check as the full route validator.
- The detour strategy found 12 valid candidates in A and 5 in B before
  distinctness checks. No strategy returned a valid candidate in C.
- At 0.5 m clearance the gap in B is usable. At 0.51 m the old path fails
  and A* finds a path around the other side.
- All 76 tests passed. Separately, revalidating 2,255 candidate reports
  across 100 seeded random scenes reproduced their original outcomes.
- A* samples a finite set of points. A missed path is inconclusive.

## Step 5 complete — 16 December 2026

- Added bidirectional route comparison, ranking, selection and proofs for
  invalid endpoints, impossible distance limits and single blocking walls.
- The shortest selected routes in A and B measure 10.071 m with 0.5 m
  clearance. Ranking B by clearance recommends 18 m with 3 m clearance.
  All routes from start to goal in C must cross the blocked plane at x = 5 m.
- Fixed a floating-point error in the inclusive 1 mm ranking tie. All 101
  tests passed. A separate sampled comparison confirmed pairwise separation
  for both preferences on A and B.
- Proofs are conservative. Failure to find a route cannot by itself prove
  infeasibility. The agent will enforce the attempt budget.

## Step 5 ranking review

- Verified the tie-breakers against section 4 of the PDF and DOCX.
  Recalculate the 1 mm threshold after each rank and re-rank the distinct
  routes after filtering. This fixes overlapping ties and near-duplicate removal.
- Added 11 test cases for both preferences, including a three-route example
  measured by the validator. All 112 tests passed. The recommendations for
  cases A and B remain unchanged.

## Step 6 complete — 16 December 2026

- Added per-request state, two validated navigation tools and a provider-neutral
  interface for one model decision. No additional dependencies were required.
- A test chooser reacted to a clearance rejection in A and found three distinct
  routes on the next attempt. A separate test proved C blocked in zero attempts.
- All 128 tests passed offline. Coverage includes invalid tool arguments,
  preserving results across attempts, a simulated tool exception and the
  12-attempt ceiling. A failed tool call currently propagates to the caller.

## Step 7 complete — 16 December 2026

- Added an OpenAI-compatible Chat Completions provider, request interpretation
  and an autonomous planning loop. Python validates the requested changes and
  evaluates tool calls. No additional package installation was required.
- All 148 tests passed offline, including the full feedback loop, preservation
  of unchanged constraints, simulated HTTP errors and the planning budget.
- Live Case A passed on Groq with `openai/gpt-oss-120b`. After checking
  feasibility, the agent chose `detour`. One planning attempt generated 17
  candidates. Five failed obstacle clearance and 12 passed validation.
  The three selected routes measured 10.071, 10.071 and 11.602 m, each
  with 0.5 m minimum clearance. This run required no retries.

## Interactive console — 16 December 2026

- Added an interactive mode for custom requests, local coordinate changes
  and inspection of model calls and computed waypoints. It reuses the agent
  loop and keeps the active scene in memory until reset, load or exit.
- Tested the terminal prompt and local commands manually. Six new offline
  tests cover follow-ups, failed requests, scene edits and key handling.
  The live Case A result above used the separate fixed-request test.

## Console authentication recovery

- Added a hidden `/key` prompt for Groq sessions. HTTP 401 now explains how
  to replace the key. Malformed pastes are rejected before a request.
- Simulated a rejected key followed by a successful request, checked that
  custom coordinates survived, and verified that trace output omitted both
  keys. A live retry requires a valid Groq credential in the user's terminal.

## Step 8.1 — Session persistence, 16 December 2026

- Added optional `--session` support to the console. Python validates and
  saves the active scene after completed requests and local edits. Planning
  history and the attempt budget start fresh on each request.
- All 169 tests and 6 subtests passed offline. Ten new tests cover the
  assignment follow-ups with scripted model calls, restarts in separate
  Python processes, local edits, invalid files and save failures.
- Verified live with Groq after restarting the console. Case B obstacles and
  the 4 m altitude cap persisted. Asking for the greatest gap changed the
  recommendation from 10.071 m with 0.5 m clearance to 18 m with 3 m clearance.

## Step 8.2 — Bounded retries, 16 December 2026

- Each model decision has up to three retries. Invalid calls get correction
  feedback, temporary provider errors get a delay and failed Python tools
  reuse the validated call. Completed planning attempts still cap at 12.
- Verified recovery on the third retry in the terminal. All 205 tests and
  6 subtests passed offline. The expanded checks simulate zero through four
  failures in five scenarios across A, B and C, plus six temporary HTTP
  statuses, mixed failures, rejected keys and session preservation.

## Step 8.3 — Structured execution logs, 16 December 2026

- Added a JSON Lines file per request with tool calls, retries, individual
  validation outcomes and the final decision. The console displays its path.
- Generated `logs/sample_run.jsonl` with an offline chooser and one simulated
  failure. A second run reproduced all 34 events apart from timestamps.
- All 212 tests and 6 subtests passed offline. The console-generated example,
  saved sample and a fresh replay matched apart from timestamps. Rechecked all
  18 validation outcomes and the three ranked metrics against the planner.

## Step 9 — Evaluator CLI and JSON results, 16 December 2026

- Added `run.py` with scene, request, output and optional session arguments.
  The result builder checks all five statuses against the official schema.
  An error result also has exit code 0 when the file is written.
- All 228 tests and 6 subtests passed offline. Four separate processes ran
  the documented A, B, B clearance and C sequence with simulated model
  replies. The first three returned three valid routes each. Case C
  returned a wall proof. Test outputs stayed in a temporary directory.
- For obstacle-free scenes the numeric clearance is a lower bound, flagged
  with `clearance_unbounded`. This convention is documented in the README.
- Verified the live Groq CLI output and stored the original file as
  `results/result_A.json`. Its 17 candidates matched a planner replay.
  All three selected routes passed validation and pairwise separation checks.
- Fixed a first-attempt detour issue that skipped the shortest path when the
  straight segment was clear. Added tests for open scenes, blocked endpoints,
  tighter clearance, saved results and session recovery.
- All 237 tests and 6 subtests passed offline. An additional one-off check
  ran 100 generated scenes with scripted model responses. All results passed
  the schema. Independent segment distance checks covered 196 returned
  routes, and the reported rejection reasons matched 499 rejected candidates.

## Next

Pending approval for local Ollama integration. The remaining live submission
results and final checks follow later.
