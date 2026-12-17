# Autonomous 3D Navigation Agent

The navigation engine loads scenes, checks feasibility, generates and validates
candidate routes, and selects up to three alternatives. A local Ollama model
or an OpenAI-compatible provider interprets requests and chooses navigation
tools. The evaluator CLI and interactive console share the same provider
setting, agent loop and optional session files.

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

## Choose a provider

Set `LLM_PROVIDER` before starting the CLI or console. The program reads
environment variables directly. [.env.example](.env.example) lists the
settings for reference and is not loaded automatically.

| `LLM_PROVIDER` | Setup |
| --- | --- |
| `ollama` | Run Ollama locally with `qwen3:4b` installed. No API key is required. `OLLAMA_MODEL` and `OLLAMA_BASE_URL` override the local defaults. |
| `openai` (default) | Set `OPENAI_API_KEY`. Set `OPENAI_BASE_URL` and `OPENAI_MODEL` to use another compatible endpoint such as Groq. |

For example, in Fish, select local inference for this shell with
`set -gx LLM_PROVIDER ollama`. In Bash or Zsh use `export LLM_PROVIDER=ollama`.
To switch back, set the same variable to `openai` and restart the program.
A local provider failure never triggers a hosted request.

## Evaluator command

After selecting a provider, use the same command for either model.
The evaluator never prompts for a key.

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

For Groq in Fish, this block supplies the configuration for one command only.
The hidden prompt takes a Groq key. The adapter uses the OpenAI-compatible
protocol to send the request to Groq.

```fish
begin
    read -lxsP 'Groq API key: ' OPENAI_API_KEY
    and env LLM_PROVIDER=openai \
        OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
        OPENAI_MODEL=openai/gpt-oss-120b \
        .venv/bin/python run.py --scene datasets/case_a.json \
        --request "Find three routes and recommend the shortest." --out result.json
end
```

Each invocation validates the result against [the official schema](schema/result.schema.json).
The file starts with the decision, the recommendation and its explanation.
The terminal compares the valid routes and prints the recommended waypoints.
For example, a Case A search using a single detour batch can produce this table.

```text
OK  |  Shortest  |  Attempts 1/12

Rank  Route     Length    Min clearance   Waypoints
   1  R1     10.071 m          0.500 m           4   <-- Recommended
   2  R2     10.071 m          0.500 m           4
   3  R3     11.602 m          0.500 m           4
```

Read the file's `status` to determine the outcome. Exit code 0 means a
file was written, including an error result. An unusable output path returns
a nonzero exit code. Keep the scene, session and output paths separate.

| Status | Meaning |
| --- | --- |
| `ok` | Three distinct valid routes, ranked with the recommended route first |
| `partial` | One or two distinct routes after 12 attempts |
| `infeasible` | A geometric or constraint check proves that no valid route exists |
| `not_found` | No valid route after 12 attempts and no proof |
| `error` | Invalid input, an unrecovered model or tool failure, or a processing error |

### Required run sequence

With the environment configured, start with a **fresh** session path.
The first three commands share the session. The last command uses Case C
independently. The output directory is created automatically.

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --session evaluation-session.json --out results/result_A.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --session evaluation-session.json --out results/result_B.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --session evaluation-session.json --out results/result_B_clearance.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

The B requests keep scene ID A because the user imports only the obstacles
from the sibling file `case_b.json`. Check `constraints_applied.obstacle_ids`
for both O1 and O2. A failed request leaves the previous session intact.

For single-letter cases, “Introduce obstacle B and find the shortest route”
imports the Case B obstacle set and selects shortest. It keeps the active
altitude cap. Starting from Case A, the cap stays at 9 m and the same three
routes can still win. Ask explicitly for 4 m to reproduce the required B run.

The [saved Case A result](results/result_A.json) comes from a live Groq run.
Recheck it and exercise the CLI offline with
`python -m pytest -q tests/test_cli.py`. The tests use temporary files for new
runs. The four evaluation commands above replace the specified output files.

### Save the four runs from both providers

Start Ollama with the local model installed, then run the comparison from
the project root. It uses the console's Groq model and prompts for a hidden
key unless `GROQ_API_KEY` is set. The hosted requests use Groq quota.

```sh
.venv/bin/python -m tests.compare_providers
```

The command runs the evaluator CLI eight times, alternating providers
for each case. Each provider starts a fresh session for A, reuses it for
both B requests and runs C independently. Every invocation creates a new
directory under `evaluations/`. The top-level submission files stay intact.

```text
evaluations/<run>/
  comparison.json
  ollama/
    results/    result_A.json, result_B.json, result_B_clearance.json, result_C.json
    logs/       one matching .jsonl per request
    session.json
  groq/         same layout
```

The comparison records the provider, model, status, elapsed agent time,
strategies, calls, retries and recommended metrics or proof for each run.
It checks the schema, applied constraints, saved session, route geometry,
distinctness and ranking. A failed session check skips dependent requests
for that provider. Case C still runs. Review `comparison.json` for failures.
Git ignores these local evaluation directories.

#### Live comparison on 17 December 2026

| Provider and model | Passed | Total agent time | Mean per request | Model calls | Retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ollama `qwen3:4b` | 4/4 | 131.28 s | 32.82 s | 11 | 0 |
| Groq `openai/gpt-oss-120b` | 4/4 | 13.72 s | 3.43 s | 11 | 0 |

Both runs produced identical waypoints and rankings for all nine routes
across A, B and B_clearance. Both proved that a wall separates the start
and goal in C. The planning steps differed. In A, Ollama tried the direct
path first. Python rejected it for insufficient clearance. Groq checked
feasibility first and went straight to detours. Only route generation
counts toward the 12-attempt limit.

These times cover one run per case on a local CPU and a hosted service.
Model loading, hardware and network conditions can affect later runs.

## Try your own navigation requests

From the project root, run the console with local Qwen for one session.
The opening line shows the selected provider and model.

```sh
env LLM_PROVIDER=ollama .venv/bin/python -m agent.console
```

The explicit `--groq` shortcut overrides `LLM_PROVIDER` for this command.
Enter your Groq key at the hidden prompt or set
`GROQ_API_KEY` in your shell. The console does not save it.

```sh
.venv/bin/python -m agent.console --groq
```

If Groq returns HTTP 401, type `/key` alone. At the hidden prompt paste a
valid key from the [Groq console](https://console.groq.com/keys), without
quotes or a Bearer prefix. Then repeat the request. This replaces the key
only for the running console and preserves the active scene. Never paste a
key at `You>`. If you set `GROQ_API_KEY`, update it before your next session.

The console starts with Case A. Type one line at a time at the `You>` prompt.
Each natural-language request sends the current scene and request to the
provider. Each model call shows the chosen tool and arguments. Python displays
the applied constraints, validation results, ranked metrics and waypoints.

### Optional live terminal view

Add `--live` to the console or evaluator command to watch the search
update in place and see the validated paths drawn from start to goal.

```sh
env LLM_PROVIDER=ollama .venv/bin/python -m agent.console --live
```

S and G mark the endpoints. Wireframes show obstacle boxes. Each time
the ranked set changes, markers follow the validated 3D segments at the
same simulated speed. The shortest path finishes first. The playback line
shows the distance travelled and current XYZ position of R1. Rejected
paths stay still. A batch with no valid candidates can show one rejected
example in red or with `x` characters.

Playback adds about 0.8 seconds for an intermediate set and 2.6 seconds
for a new final set. It adds no model calls. These durations are display
timings only. Overlapping lines in the projection can be at different
depths. Use the calculated clearance to judge a route.

The view uses standard error on interactive terminals at least 72 columns
wide and 20 lines high. Set `NO_COLOR=1` for ASCII with moving `@` markers.
Terminals with `TERM=dumb` get a static final diagram. Without `--live`,
there is no playback or added wait. Both modes write the same JSON for
the same model decisions.

### Navigation requests

The agent treats “fastest” and “quickest” as requests for the shortest
route, assuming equal, constant speed on every path. The scene has no
speed or acceleration inputs, so the agent reports distance in metres
and does not estimate flight time.

```text
Find three routes and recommend the shortest.
Use case B obstacles and limit altitude to 4 m.
Now prefer the route with the greatest clearance.
/scene
/reset
/start 2 4 2
/goal 8 1 3
Find the shortest route.
/quit
```

Use `/start` and `/goal` to enter exact coordinates. Use `/trace` to toggle
the input context and available tool names before each model call. Slash
commands run locally. Use `/load datasets/case_c.json` to switch scenes,
`/reset` to restore the last loaded file's original settings, or `/help` to
list commands. Each successful request carries the active scene forward in
memory. By default, exiting discards changes. Input datasets stay intact.

Pass `--scene path/to/scene.json` to start with another dataset. Omit
`--groq` to use the [configured provider](#choose-a-provider).

### Resume a session

Run this command twice to test a restart.

```sh
.venv/bin/python -m agent.console --groq --session session.json
```

1. On the first run, enter `Use case B obstacles and limit altitude to 4 m.`
   After planning finishes, type `/quit`.
2. On the second run, type `/scene`. Expect Case A with obstacles O1 and O2
   and a 4 m altitude cap. Only the obstacles were imported from Case B.
3. Enter `Now recommend the route with the greatest clearance.` The agent
   plans again with both obstacles and the same altitude cap.

The file stores the current scene, including coordinates, limits and preference.
Each request starts with an empty route history and 12 planning attempts.
API keys and prompts stay out of the file. Completed requests, including
infeasible ones, and valid `/start`, `/goal`, `/load` and `/reset` commands
save immediately. A failed request leaves the last save intact.

An existing session takes precedence over the initial scene. The scene file
given at startup (Case A by default) or the latest `/load` in this run sets
the source for `/reset` and the folder for obstacle lookups. Use a separate
session file for an independent run. Invalid session files are rejected.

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
number. For this case only, `min_clearance_m` reports the required clearance
as a lower bound and `clearance_unbounded` is true. Ranking treats all those
routes as tied on clearance.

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
| `detour` | Try bends in open space, turns around obstacle faces and wider paths near the scene boundaries. On the first attempt, include the straight route if it clears the obstacles. |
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

## Agent tools and request state

```mermaid
flowchart LR
    S[Request and scene] --> I[Extract and validate constraint changes]
    I --> A[Agent state]
    A -->|Context and available tools| M[Tool chooser]
    M -->|Name and arguments| T[Validate tool call]
    T --> F[Check feasibility]
    T --> G[Generate and validate routes]
    F -->|Proof or inconclusive| A
    G -->|Candidate reports| A
    A -->|Three routes, proof or budget reached| R[Return final state]
```

`agent/turn.py` runs one decision. The chooser receives a JSON-compatible
summary and the available tool definitions. It returns a `ToolCall`. Python
validates the arguments and runs only the named tool. The model cannot supply
waypoints, approve a route, set counters or declare infeasibility.

- `check_feasibility` accepts an empty object. It can run once per request
  and consumes no planning attempts. If the model skips this check and the
  first batch returns no valid routes, Python runs it before another search.
  The log records an `automatic_check` event. An inconclusive check returns
  control to the model with the rejected batch in its history.
- `generate_routes` accepts one strategy, `direct`, `detour` or `astar`.
  Each completed batch counts once, even if empty. Python chooses the seed
  from the number of prior attempts and ranks valid routes across batches.

To inspect the feedback without a model, replay two example calls in Python.

```python
from agent.state import AgentState
from agent.tools import ToolCall, call_tool
from navigation.scene import load_scene

scene = load_scene("datasets/case_a.json")
state = AgentState("Find three routes and recommend the shortest.", scene)
for strategy in ("direct", "detour"):
    call = ToolCall(name="generate_routes", arguments={"strategy": strategy})
    state = call_tool(state, call)
    print(state.context()["history"][-1])
print(state.attempts, len(state.selected))  # 2 3
```

Each call returns a new state. Full routes and validation results stay in
Python. The next decision sees counts, failed checks and ranked metrics.
Planning stops at three distinct routes, a proof of infeasibility or 12
attempts. An exhausted budget alone cannot prove infeasibility.

## Agent decision loop

`agent.loop.run_agent(request, scene, scene_dir, model)` first asks the model
to extract requested changes to the preference, altitude, distance, clearance
or obstacle case. Python validates the fields before constructing a new scene.
For example, "Use case B obstacles" imports only the obstacles from
`scene_dir/case_b.json`. All omitted fields keep their previous values.
The caller can pass the returned state's scene to the next request.

For each search decision, the model receives the updated context and picks
one function. Python evaluates it and supplies fresh feedback for the next
turn. The automatic feasibility check uses no model call. At most 14 model
calls are possible before retries, including one
interpretation, one optional feasibility check and 12 planning attempts.

### Failed calls and retries

Each decision, including request interpretation, allows one initial call and
up to three retries. Different failures within that decision share this limit.

- Invalid arguments, an unavailable tool or malformed model output prompt
  the model to make a corrected call.
- A Python tool failure repeats the validated call with the same scene and
  seed. This requires no extra model call.
- Temporary network failures and HTTP 408, 429, 500, 502, 503 and 504 trigger
  a delay of 1, 2 or 4 seconds according to the retry number. A rejected key
  or invalid configuration stops the request immediately.

If all retries fail, the error carries the number of completed planning
attempts and the console keeps the previous session. A completed batch of
invalid routes spends one planning attempt. Its validation feedback goes
to the next decision, which has its own retry limit.

Watch the simulated planner recover on its third retry without an API key.

```sh
.venv/bin/python -m pytest -q --log-cli-level=WARNING tests/test_retries.py -k third_retry
```

### Execution logs

Each call to `run_agent` creates a separate `logs/run-<id>.jsonl` file.
The console prints its path. Each line is one JSON event with a UTC timestamp.
Follow the model calls, tool calls, validation results for each candidate,
retries and final decision in order. The log omits prompts, API keys,
coordinates, raw model replies and exception messages. If logging fails,
the console reports the error and keeps the previous session.

Inspect [the offline Case A sample](logs/sample_run.jsonl) or generate
a fresh example without a key.

```sh
.venv/bin/python -m tests.sample_log
```

This example uses an offline chooser and deliberately fails the first
planner call. The retry succeeds, but the straight route fails clearance.
The next attempt uses a detour. Python validates all 17 candidates and
selects three routes. The final count is two planning attempts and one retry.
Git ignores individual run files. The sample is included for evaluation.

### Verify Groq tool selection

Run the following command from the project root. It uses the same Groq
endpoint and model as the console's `--groq` shortcut. Enter the key at the
hidden prompt or supply `GROQ_API_KEY`. This check sends the public scenes
and requests to Groq and uses API quota.

```sh
.venv/bin/python -m tests.live_groq
```

The first three requests share a temporary session for Case A, the Case B
obstacle and altitude update, and clearance ranking. Two independent
requests check the Case C wall and the “introduce obstacle B” shorthand.
The final check gives Groq a direct route rejected by the real validator
and verifies that it chooses a different strategy that finds a valid path.
The command stops on failure and prints `Groq checks passed: 6/6` on success.
Temporary sessions and logs are removed on exit. Submission files are untouched.

### Optional live Case A test

The provider uses Python's built-in HTTP client and the
[Chat Completions function calling interface](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/).
The endpoint must accept required tool selection and disabled parallel calls.
The live test sends the request, scene and planning summaries to the configured
provider. API usage may incur charges. See the
[OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) for API key setup.

Run one of the following examples from the project root in Fish. Use the
key for the selected provider. The prompt hides it and the local variable
expires at the end of the block.

**Groq** passed the live Case A check with the following configuration.
`LLM_PROVIDER=openai` selects the compatible API format. The base URL sends
the request to Groq. Obtain a key from the [Groq console](https://console.groq.com/keys).

```fish
begin
    read -lxsP 'Groq API key: ' OPENAI_API_KEY
    and env LLM_PROVIDER=openai \
        OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
        OPENAI_MODEL=openai/gpt-oss-120b \
        .venv/bin/python -m tests.live_openai
end
```

**OpenAI** uses the same client with its own endpoint and key.

```fish
begin
    read -lxsP 'OpenAI API key: ' OPENAI_API_KEY
    and env LLM_PROVIDER=openai \
        OPENAI_BASE_URL=https://api.openai.com/v1 \
        OPENAI_MODEL=gpt-5.4-mini \
        .venv/bin/python -m tests.live_openai
end
```

`.env.example` documents the defaults. Python reads the shell environment
directly. To use another compatible provider, set its base URL, supported
model and matching key. Use HTTPS except for loopback testing. The live test
prints the strategies, route metrics and `Case A passed.` on success. The
model may choose different strategies on different runs.

## Local agent check

With Ollama running and `qwen3:4b` installed, run the following command
from the project root. It needs no API key and downloads nothing.

```sh
.venv/bin/python -m tests.live_ollama_agent
```

The check starts from Case A with a 23 m distance limit. It asks for the
greatest clearance, imports Case B obstacles with a 4 m altitude cap, then
reduces the distance limit to 6 m. It checks retained settings and validates
each result against the assignment schema. Expect three valid routes in each
of the first two requests and a distance proof in the last one. The check
creates execution logs and keeps the scene in memory. It leaves session and
result files untouched.

`providers/ollama_provider.py` sends the request to `/api/chat` with a JSON
schema built from the currently available tools. Qwen chooses one tool and
its arguments. Python checks the response and executes the tool through the
same bounded retry loop used by the OpenAI-compatible adapter. Interpretation
uses the current limits and preference. Planning receives the full scene and
summaries of previous attempts.

`OLLAMA_BASE_URL` defaults to `http://127.0.0.1:11434` and accepts local HTTP
origins only. `OLLAMA_MODEL` defaults to `qwen3:4b`. The adapter uses a
4,096-token context and a 256-token response limit. The opt-in local tests
select Ollama directly, independently of the shell's provider setting.

Both providers offer all three search strategies at the start of each request.
After a search, the model chooses among the remaining strategies. Once
all three have run, it can repeat A* with new samples until it finds three
distinct routes or reaches the 12-attempt limit. Python rejects a choice
outside the current list before it spends a planning attempt. The usual
three-retry limit applies to those invalid replies. Set
`OLLAMA_FILTER_STRATEGIES=0` to allow all strategies on every attempt.
This setting only affects Ollama.

The local adapter filters repeated settings and unintended changes on common
English follow-ups. For instance, a distance cap alone should preserve the
ranking preference. For a clear single instruction such as "Cap travel at
18 m", the JSON schema requires the corresponding field and value. An
omitted or stale value triggers a bounded retry. Standalone requests for
maximum clearance or the shortest route require that exact preference and
cannot change numeric limits. For qualitative requests
to stay far from obstacles, the schema can restrict the reply to a choice
of ranking preference. Relative changes, combined requests and unfamiliar
phrasing still depend on the model's interpretation.
Use explicit measurements and case identifiers and check the applied settings.

### Extended local tests

Run the following command to exercise the installed Ollama model with 22 tests.

```sh
.venv/bin/python -m pytest -v --tb=short tests/live_ollama_robustness.py
```

One test saves and reloads a temporary session across five requests. It
covers the assignment sequence, an impossible limit and recovery after the
limit is relaxed. A second test runs the evaluator CLI twice in a shared
session, switching from maximum clearance to fastest. Add `-k fastest -s`
to run just this check and see both recommendations.
The other 20 tests run independently. They cover obstacle shorthand, custom
settings, a wall, invalid endpoints, boundary values, mixed and relative
limits, typos, informal requests, Hindi, Hinglish and Spanish. Each test
checks the expected scene and result schema, then checks the selected
routes and ranking or the expected proof. Logs and sessions use pytest's
temporary directories. Add `-k hindi` to rerun a single example.
Add `--lf` to rerun the tests that failed in the previous run.

These 27 requests can take several minutes on CPU. The default offline suite
uses simulated replies to exercise the same checks. Only the explicit live
command tests Qwen's interpretation and tool choices on these examples.

### Measure local planning performance

With Ollama running, compare unfiltered and filtered search on the same six
inputs. This runs 12 local requests and uses temporary
logs. It leaves the evaluator, saved sessions and results unchanged.

```sh
.venv/bin/python -m tests.benchmark_ollama --compare
```

The inputs cover shortest and fastest requests, an obstacle update, a wall,
an open scene and mixed constraints. Each starts from a known scene.
With `--compare`, the benchmark runs both modes regardless of the environment
switch. It alternates which mode runs first and uses the same correctness
checks as the live suite. Omit `--compare` to measure only the configured
mode, which defaults to `filtered`. The unfiltered mode is labeled `baseline`.

Check `passed` in both summaries before comparing speed. Times cover the
agent loop from request start to decision, including model loading and
retries. The output includes mean and median seconds, model calls, retries,
repeated strategies and Ollama's input and output token counts. A repeated
strategy can still find a new route. Missing token data appears as `null`.
The command exits unsuccessfully if any correctness check fails. A single
run is exploratory because the model cache and CPU load affect the timings.

#### Local results with Qwen3 4B

Both modes passed all six cases with zero retries in each of two laptop
runs. Counts below are for one six-case run and repeated exactly.

| Metric | Baseline | Filtered |
| --- | ---: | ---: |
| Model calls | 25 | 16 |
| Input and output tokens combined | 12,048 | 7,147 |
| Repeated searches | 8 | 0 |
| Mean seconds per request, run 1 | 32.859 | 21.286 |
| Mean seconds per request, run 2 | 33.601 | 22.727 |

All nine saved calls came from the open scene, where the baseline tried
the straight path nine times. In both runs the second mode tested was
faster in every pair. Each case used the same order in both runs, so the
timings cannot isolate the effect of filtering. The clearest benefit here
is avoiding repeated searches.

## Optional local Qwen3 compatibility check

With Ollama running on `127.0.0.1:11434` and `qwen3:4b` downloaded, run
this standalone check from the project root. It uses no API key and leaves
the navigation session, result files and execution logs untouched.

```sh
.venv/bin/python -m tests.live_ollama
```

To measure all four native decisions without switching to structured JSON,
run the following command. It uses the installed `qwen3:4b` model and never
downloads a model.

```sh
.venv/bin/python -m tests.live_ollama --native-only
```

For the prompt comparison, use the following command. It runs the same four
native scenarios with shorter system instructions, shorter tool descriptions
and a tool-call example for each task type. The observations, available tool
names, parameter schemas and generation settings stay the same. It skips the
structured JSON fallback. Compare its first-response score and times with
the `--native-only` baseline.

```sh
.venv/bin/python -m tests.live_ollama --optimized
```

Native calls have a 512-token response limit, up from 256. The context stays
at 4,096 tokens and the structured JSON comparison keeps its 256-token
response limit. When a native call is missing, the probe reports whether
the text includes tool tags or a known tool name. Text alone cannot pass.

Four scenarios test the first model decision for a Case B update, a change of
preference, an impossible distance limit and a rejected straight route. Python
checks the arguments and verifies the effect of each decision. The last check
accepts a detour or an A* path that produces a valid route.

The default probe starts with native tools and Qwen's `/no_think` instruction. If
Ollama returns no native call, the probe stops that mode early and runs a
separate [structured output](https://docs.ollama.com/capabilities/structured-outputs)
check from the first scenario. In this mode the model chooses a tool and its
arguments in a JSON object constrained by the available tool schemas. Only
complete decisions are executed. The output names the mode for each score.
Exit code 0 requires four passing scenarios in the last mode tested. A JSON
pass leaves the native failure visible.

The output includes wall time per request, generation speed, load time, stop
reason, token count and response field sizes. It omits raw thinking text.
The final memory figures come from the [Ollama running models API](https://docs.ollama.com/api/ps).
They describe the loaded model, not total system RAM usage. The check uses
Ollama's [native chat API](https://docs.ollama.com/api/chat) with thinking and
streaming disabled and a 4,096-token context. The probe leaves the shell's
provider setting unchanged.

## Offline tests

```sh
python -m pytest -q
```

The tests cover the three datasets, malformed inputs, segment geometry, route
limits and tolerances. They compare measured metrics with the Case A example,
check the result schema and exercise pathfinding through a narrow passage,
around staggered walls and during a vertical descent. Selection tests cover
rank ties, separation thresholds, changes of preference and wall proofs.
Agent tests use a feedback-driven stub and simulated HTTP responses to check
the decision loop, tool format, malformed responses, timeouts and attempt limit.
They require no API key or network access.
