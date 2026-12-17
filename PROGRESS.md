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

## Steps 10.1 and 10.2 — Local model compatibility, 17 December 2026

- Confirmed Ollama is installed. The user's terminal reported Qwen3 4B
  loaded on CPU with a 4,096-token context and a 3.2 GB model footprint.
- Added an opt-in local check for four first-response tool decisions using
  the agent's prompts, schemas and validation. All 248 tests and 6 subtests
  passed offline, including simulated successful and failed responses.
- The first live run on Ollama 0.40.21 returned zero native tool calls in
  four requests. Wall times were 34.86–43.41 s, throughput 8.8–9.0 tokens/s
  and model size 3.19 GB on CPU. The first probe did not record the stop
  reason or generated token count, so the cause remains unconfirmed.
- The live rerun with `/no_think` hit the 256-token limit on the first native
  scenario. The separate structured JSON check passed all four scenarios.
- With the same prompts and 4,096-token context, all four native checks
  hit the 512-token response limit. Each response mentioned an available
  tool, but none contained a tool tag or a native call. The four checks
  took 283.67 s total, compared with 59.54 s for structured JSON.
- Experiment 2 adds `--optimized` to the local compatibility check. It changes
  the system prompts and tool descriptions, with one example per task type.
  Offline tests verify all other request fields match the native baseline
  and that tool tags in plain text cannot pass. The live run passed 0/4.
  All four responses reached 512 tokens without a native call or tool tags.
  Total time was 273.36 s, averaging 68.34 s per request. The cause remains
  unconfirmed. Structured JSON is the recommended local approach.

## Step 10.3 complete — Local structured JSON provider, 17 December 2026

- Added an Ollama adapter for the existing agent loop. It shares the tool
  schema builder with the compatibility probe. The adapter rejects incomplete
  or ambiguous decisions and uses the existing retry budget.
- Replayed the earlier Qwen preference response against custom settings.
  Added checks for echoed limits, unrelated obstacle imports, route counts,
  combined changes and relative instructions.
- All 301 tests and 6 subtests passed offline. Simulated HTTP responses
  exercised the real agent, planners and result validation on Cases A, B and C.
  The dependency check found no conflicts.
- The first live run passed two of three requests. On the 6 m follow-up
  the model changed the preference to shortest and searched 12 times
  without checking feasibility.
- Added a guard against unrequested preference changes in the local provider.
  The shared agent now checks feasibility once after an unsuccessful first
  batch if the model skipped the check. It logs the automatic action and
  retries a failed check independently of the completed search.
- The offline replay preserved the clearance preference and proved the
  distance limit after one direct attempt. All 319 tests and 6 subtests
  passed.
- The Qwen3 4B live rerun passed all three connected requests in 79.07 s
  (38.14 s, 20.63 s and 20.30 s). The logs confirm that the first two
  requests retained the 23 m limit and returned three distinct routes each.
  The last request retained the clearance preference, Case B obstacles and
  4 m altitude cap. After Qwen chose a direct path, Python rejected it and
  proved the 6 m distance limit infeasible in one planning attempt.

## Local robustness checks before Step 10.4

- Added 20 opt-in tests covering 24 requests including five saved-session
  requests, independent constraint changes, custom scenes and varied wording.
- Simulated responses exposed dropped preferences on unfamiliar wording and
  unrelated numeric changes on single-limit requests. Adjusted the Ollama
  adapter and preserved the user's Unicode text in the model prompt.
- All 343 offline tests and 6 subtests passed. A separate offline run covered
  480 combinations of scene, preference, altitude, distance and clearance
  with scripted decisions. All 358 returned routes passed validation.
- The first extended Qwen3 4B run passed 15 of 20 tests in 634.54 s.
  Four requests kept the old distance or clearance value, including the
  fifth request in the saved session. The Hinglish request changed the
  distance to 3 m and kept the shortest preference. The logs showed no
  retries. They recorded applied settings, not the original model replies.
- Narrowed the Ollama response schema for explicit single measurements
  and qualitative obstacle separation. Added checks for stale or missing
  limits, zero clearance, mixed-language requests and retry exhaustion.
  All 361 offline tests and 6 subtests passed.
- All five previously failing live tests passed in 252.48 s. The logs
  showed zero retries across nine requests. The saved session recovered
  from 6 m to 23 m with the preference and prior constraints preserved.
  The Hinglish request selected clearance and retained the 30 m limit.
- The full live rerun passed all 20 tests. Execution logs covered 24 requests
  with no retries. Nineteen requests returned three distinct valid routes
  each and five returned proofs of infeasibility.

## Step 10.4 — Provider selection, 17 December 2026

- The evaluator CLI and interactive console now share the `LLM_PROVIDER`
  setting. `ollama` selects local structured JSON without a key. The default
  `openai` selects the compatible API client. The explicit console shortcut
  `--groq` still overrides the environment.
- The console prints the selected provider and model at startup. Confirmed
  local startup without API keys. The default and local configurations each
  passed all 364 offline tests and 6 subtests. Simulated HTTP responses
  verified that the console can resume a CLI session and that a local error
  never sends the request to the hosted API.
- Verified the user's local console run with Qwen3 4B. The log shows six
  model calls and five planning attempts in 55.33 s. Replaying the strategies
  reproduced the same three ranked routes. The first three A* calls returned
  the same path. The scene already preferred shortest, so the run does not
  establish whether "fastest" switches the preference from clearance.
- The follow-up console test confirmed a missed preference change. After
  maximum clearance, "fastest" kept clearance and returned the 18 m route.
  Both providers now receive constant-speed guidance. For standalone speed
  requests the Ollama schema requires an explicit shortest preference.
  The offline CLI replay rejected an empty update and switched from 18 m
  to 10.071 m with all other constraints unchanged.
- All 372 offline tests and 6 subtests passed. The new live CLI test passed
  in 33.56 s with no retries. Both result files passed schema validation,
  all six routes passed validation and the saved session retained shortest.
  The other 20 live tests passed before this fix and were deselected here.
- The full live rerun passed 20 of 21 tests. The first request in the CLI
  preference test kept shortest instead of selecting maximum clearance.
  The test stopped before the fastest request. The log showed no retries.
- Extended the standalone preference check to cover maximum clearance,
  shortest and related phrases. Simulated missing and stale preferences
  triggered retries before planning. Exhausted retries kept the previous
  session intact. All 384 offline tests and 6 subtests passed.
- The targeted live CLI rerun passed without retries. Both files passed
  schema validation and all six routes were valid, distinct within each
  result and correctly ranked. The recommendation changed from 18.000 m
  with 3.000 m clearance to 10.071 m with 0.500 m clearance. The session
  retained shortest and all other settings stayed unchanged. The other
  20 live tests passed in the preceding run and were deselected here.

## Step 10.5 — Performance measurements

- Merged the verified provider changes through GitHub PR #1 and created
  `feature/performance-benchmarking` from merge commit `4759896`.
- In the last live CLI pair, maximum clearance took 13.58 s with two model
  calls and fastest took 27.03 s with three. Over 99% of each interval was
  between a model call and the resulting tool call. Those logs contain no
  token counts. These two samples are not a general latency estimate.
- Added an opt-in six-case comparison that records correctness, time, calls,
  retries, repeated strategies and provider-reported token counts. Filtering
  was initially confined to the experiment.
- In an offline replay of the earlier five-attempt Case A request, the
  experimental policy reduced simulated model calls from six to four with
  identical three ranked routes. All 395 tests and 6 subtests passed.
- In the laptop comparison with Qwen3 4B, both modes passed 6/6 cases
  with zero retries. Filtering reduced calls from 25 to 16, total tokens
  from 12,048 to 7,147 and median time from 22.675 s to 20.573 s.
- The open scene accounted for all nine saved calls and 94% of the net
  time saved. The baseline tried the same straight path nine times.
  Import, wall and mixed ran slower with filtering in this single run.
- Offline replay of the reported strategies on the expected scenes gave
  identical ranked routes, recommendations and infeasibility evidence
  across both modes for all six cases.
- The benchmark and Ollama adapter share the same filter. The initial
  live trial used `env OLLAMA_FILTER_STRATEGIES=1`.
- With simulated replies, a two-wall scene needed three A* searches to
  complete a set of three distinct routes. A separate 9 m open scene
  returned one route after 12 attempts and correctly reported a partial
  result. All 420 offline tests and 6 subtests passed with the switch
  both off and on, including simulated coverage of all 21 live tests.

## Step 10.6 — Ollama strategy filtering

- The laptop run passed all 21 filtered live tests. Filtering is now
  the Ollama default. Set `OLLAMA_FILTER_STRATEGIES=0` for the baseline.
  The OpenAI-compatible adapter is unchanged.
- The benchmark follows the configured mode unless `--compare` selects both.
  The offline suite passed in both configurations with 424 tests and 6
  subtests each. Both modes respect the 12-attempt limit when no route
  is found and no infeasibility proof is available.
- The second laptop comparison passed 6/6 in both modes with zero retries.
  Calls fell from 25 to 16 and tokens from 12,048 to 7,147 again. Mean
  time fell from 33.601 s to 22.727 s. Excluding the open scene, the
  five other requests together took 98.784 s unfiltered and 121.034 s
  filtered. The second mode was faster in all 12 pairs across both runs.
  The benchmark used the same order per case each time.

## Step 11 — Shared search policy and evaluator output

- The benchmarking milestone was pushed to `feature/performance-benchmarking`
  at `3b2156b`. The audit found three missing official output files and
  reproduced repeated rejected searches with a simulated hosted provider.
- Both providers now use the strategy filter in `agent/tools.py`. A hosted
  reply choosing an unavailable strategy uses the existing retry budget
  without executing the duplicate search. A* remains available after all
  three methods have run.
- New JSON files put the decision before route details. Both entry points
  print a comparison table. The optional `--live` view draws the applied
  scene and actual planner batches on an interactive terminal.
- All 434 offline tests and 6 subtests passed with Ollama filtering on and
  off. A simulated model and real planner produced identical result files
  with and without the live view. A separate terminal check exercised both
  colour and ASCII rendering.
- The live console sequence passed for Case A, the Case B obstacle import
  with a 4 m cap, and a maximum-clearance follow-up. Offline replay matched
  all nine displayed paths and all three logged rankings. No retries were
  recorded. The hosted duplicate-search check used simulated HTTP replies.
- Updated `--live` to refresh in place. The moving markers use actual
  segment distances, and R1 shows its current XYZ position. Only new
  sets of validated routes play back. Rejected examples stay static.
  The optional display adds about 0.8 s for intermediate sets and 2.6 s
  for a new final set.
- Both offline configurations passed 440 tests and 6 subtests. An 80x24
  terminal replay with scripted decisions preserved model messages and
  left one final diagram. The motion checks covered bends, vertical travel,
  different route lengths, terminal resizing and cursor restoration.

- The live phrase “now introduce obstacle B and find the shortest route”
  produced an empty update and left only O1 active. Recognized imports now
  require a matching case in the tool call. The original 9 m cap stays
  in effect unless the user changes it. The Case B obstacle set cuts valid
  detours from 12 to 9 at this cap while the top three remain unchanged.
  All 452 offline tests and 6 subtests passed.
- The live retest imported O1 and O2 and retained the 9 m altitude cap.
  Python rejected the direct path and found 9 valid detours out of 17.
  Offline replay matched all three displayed paths, measurements and
  ranks. The live log recorded two planning attempts and zero retries.
- The latest laptop run covered all 22 live tests, including obstacle
  shorthand. Its 27 Ollama requests produced 22 three-route decisions and
  5 expected infeasibility proofs, with zero retries or logged errors.
  Pytest recorded no remaining failures.

## Groq verification

- Added an opt-in six-check Groq command covering the evaluation session,
  Case C, the obstacle shorthand and a forced direct-path rejection.
  Temporary files isolate the run from the official results.
- All 454 offline tests and 6 subtests passed, including simulated Groq
  success and authentication failure. A terminal check confirmed that
  the hidden prompt did not echo the dummy value.
- The laptop run passed all six live Groq checks with `openai/gpt-oss-120b`.
  The first four checks needed no retries. HTTP 429 responses triggered
  nine retries across three decisions in the shorthand check and three
  retries in the replanning check. Each decision recovered within its
  three-retry limit. Groq chose detour after the direct path was rejected
  and Python selected three valid routes.

## Step 12 — Compare the mandatory runs

- Added `python -m tests.compare_providers` to run the four evaluator
  commands per provider and save both sets of results and execution logs.
  Sessions stay separate. The comparison records validation outcomes,
  recommendation metrics, timings, retries and strategy choices.
- The offline suite passed 456 tests and 6 subtests. Scripted HTTP replies
  exercised all eight CLI runs. A deliberately incorrect Groq obstacle
  import failed validation, skipped its dependent ranking request and
  left Case C and Ollama independent.
- Both providers passed all four live cases on 17 December 2026 with
  11 model calls each and zero retries. Ollama took 131.28 s in total
  and Groq took 13.72 s. Replaying the logged planning tools reproduced
  all eight JSON results and matched 94 candidate validations. All nine
  ranked paths and the Case C proof agreed across providers.

## Step 13 — Prepare the required results

- Copied the four verified Qwen outputs to `results/` unchanged. Kept
  Groq's four outputs, both sets of live logs and the timing summary
  under `benchmarks/`. The original Groq Case A answer matched the new
  Groq file field for field.
- Kept `logs/sample_run.jsonl` to demonstrate recovery from a simulated
  failure. Removed 20 earlier development logs.

## Step 14 — Final submission audit

- Checked the evaluator interface, route rules, session updates, status
  handling and required files against sections 4–9 of the assignment.
  The offline suite now checks all four submitted answers, Groq's four
  saved answers and both providers' recorded timings and call counts.
- Replayed the live planning logs. All 94 candidate validations matched.
  Removed the duplicate evaluation directory after verifying the 17
  retained files byte for byte and checking both temporary sessions.
- Rewrote the README around the evaluator command, provider setup and
  offline test command. The Case B diagram plots the two saved R1 paths.
- Extracted the 84-file ZIP and installed the pinned dependencies from
  cached wheels in a fresh Python 3.14 environment. All 460 tests and
  6 subtests passed. The five documented CLI commands also passed with
  simulated HTTP responses for each adapter, including the session changes.
  Live timings come from the earlier laptop runs.
- Kept AGENT.md and PROGRESS.md in the repository only. Excluded temporary
  state, private settings, Git metadata, caches and environments from the ZIP.

## Step 15 — Evaluator guide and merge checks

- Added Windows PowerShell, Linux Bash and Fish setup instructions, a
  workflow diagram, provider switching and a short explanation of the
  local model choice, resource use and dependencies.
- Rechecked the saved logs and results, including the simulated retry
  and 94 live candidate validations. All 460 tests and 6 subtests passed
  offline. No new live calls were needed for these documentation changes.

## Step 16 — Submission archive

- Added the GitHub repository link under the README title and rebuilt
  `drone_navigation_vavetek.zip` with both diagrams. The 85-file archive
  excludes the two development notes, credentials, caches and environments.
- Installed the pinned packages from cached wheels into a fresh environment
  after extraction. All 460 tests and 6 subtests passed. The five documented
  CLI requests passed on each provider adapter with simulated HTTP replies.

## Step 17 — Obstacle edits

- Added removal by ID, keeping one ID, clearing obstacles, restoring the original
  set and undoing the most recent case import. The console and CLI preserve
  other settings and show the active IDs. Saved sessions retain the snapshots.
- Replayed the reported null tool reply. Invalid edits now retry, and a failed
  request leaves the session unchanged. Older sessions can remove IDs directly
  but cannot undo imports made before snapshots were recorded.
- All 471 offline tests and 6 subtests passed. Ran 13 requests per provider
  adapter with simulated responses and replayed the eight recorded runs.
  Live model verification and a new submission archive are pending.
