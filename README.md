# Autonomous 3D Navigation Agent

Give the agent a scene and a request in plain language. The model chooses how to search. Python checks every route, ranks up to three distinct options and explains the recommendation.

**[Quick start](#quick-start)** · [Required runs](#required-runs) · [How it works](#how-it-works) · [Results](#results-and-logs) · [Limitations](#assumptions-and-limits)

## Quick start

### 1. Install and test offline

From the project folder, use **Python 3.10+**. The commands below use Bash.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

In **Fish**, activate with `source .venv/bin/activate.fish`. In **PowerShell**, use `.\.venv\Scripts\Activate.ps1`.

**No key or running model needed for tests.** The last command uses simulated replies to check successful planning, rejected paths, impossible scenes, malformed input, tool failure and recovery. It also verifies the saved results and logs.

### 2. Choose one provider

**Local · Ollama with Qwen3 4B** — Start Ollama, or run `ollama serve` in another terminal if the service is stopped. Download the model once.

```bash
ollama pull qwen3:4b
export LLM_PROVIDER=ollama
```

**Hosted · OpenAI-compatible API** — This example uses Groq. Enter your own key at the hidden prompt during setup. The CLI itself never prompts.

```bash
export LLM_PROVIDER=openai
export OPENAI_BASE_URL=https://api.groq.com/openai/v1
export OPENAI_MODEL=openai/gpt-oss-120b
read -rs -p "Groq API key: " OPENAI_API_KEY && export OPENAI_API_KEY
echo
```

<details>
<summary><strong>Fish setup and other endpoints</strong></summary>

For Ollama, use `set -gx LLM_PROVIDER ollama`. For Groq, run these commands in Fish.

```fish
set -gx LLM_PROVIDER openai
set -gx OPENAI_BASE_URL https://api.groq.com/openai/v1
set -gx OPENAI_MODEL openai/gpt-oss-120b
read -gx -s -P 'Groq API key: ' OPENAI_API_KEY
```

For another hosted service, set its base URL, model and matching key. The adapter appends `/chat/completions` and requires a model that accepts function tools with `tool_choice=required` and `parallel_tool_calls=false`. Use HTTPS for remote services. Local Ollama defaults to `http://127.0.0.1:11434` and `qwen3:4b`. Override with `OLLAMA_BASE_URL` and `OLLAMA_MODEL`.

</details>

Once configured, switch with **`LLM_PROVIDER`** alone. The default is `openai`. Python reads the shell environment directly. [`.env.example`](.env.example) lists the settings. Keep keys outside the project.

### 3. Run one request

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

Read **`status`**, **`recommended_route_id`** and **`explanation`** first in `result.json`. The terminal shows the ranking and log path. Exit code `0` means the program wrote a [schema-validated result](schema/result.schema.json), including an `error` result. An unusable output path returns a nonzero code.

**Optional live view** · Add `--live` to animate the computed paths in a terminal. For follow-ups, run `python -m agent.console --live` and try `/scene`, `/trace` or `/help`.

## Required runs

The [submitted files](results/) are ready to inspect. To reproduce them without overwriting them, use a fresh `replay/` folder. The first three requests share one session. Case C starts independently.

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --session replay/session.json --out replay/result_A.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --session replay/session.json --out replay/result_B.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --session replay/session.json --out replay/result_B_clearance.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out replay/result_C.json
```

**Why does B still say scene A?** The second request imports only the obstacles from the sibling `case_b.json` and sets a 4 m ceiling. The session keeps A's other settings. The third request changes only the ranking preference.

## How it works

```mermaid
flowchart TD
    A[Request + scene + optional session] --> B[Model proposes constraint changes]
    B --> C[Python validates and applies changes]
    C --> D{Model chooses a tool}
    D --> E[Check feasibility]
    D --> F[Generate routes]
    F --> G[Validate segments and rank distinct routes]
    G -->|Need more routes and budget remains| D
    E -->|No proof| D
    E -->|Proof| H[Write result and decision log]
    G -->|Three routes or budget reached| H
```

- **[Providers](providers/)** return one action at a time. Groq uses native function calls. Qwen uses a JSON schema for the tool name and arguments. Both use the same Python tools.
- **[Agent](agent/loop.py)** sends validation feedback to the model so it can change strategy. If a batch yields no valid route, Python checks feasibility once if needed. Each generator batch counts as one of **12 attempts**. A failed decision allows up to **3 retries**.
- **[Planner](navigation/planner.py)** tries a straight line, detours around boxes or A\* over sampled points. The agent offers untried strategies first, then varies the A\* samples.
- **[Validator](navigation/validator.py)** checks endpoints, at most 30 waypoints, bounds, altitude and total length. It computes the closest distance to each box along **entire segments**. Touching the required clearance is valid within `1e-6 m`.
- **[Ranking](navigation/ranking.py)** minimizes length or maximizes minimum clearance. Within 0.001 m of the best primary value, the other metric breaks ties, then fewer waypoints, then lexicographic waypoint order. A point on either path must be at least 1.5 m from the other path. The test samples every 0.02 m in both directions.

## Results and logs

![Top view of the two Case B recommendations at 2 m altitude. The shortest passes between obstacles, while the widest follows the outer boundary.](docs/case-b.svg)

| Official Qwen output | Decision | Length | Minimum clearance |
| --- | --- | ---: | ---: |
| [A](results/result_A.json) | Shortest · R1 | 10.071 m | 0.500 m |
| [B](results/result_B.json) | Shortest · R1 | 10.071 m | 0.500 m |
| [B with greatest clearance](results/result_B_clearance.json) | Widest gap · R1 | 18.000 m | 3.000 m |
| [C](results/result_C.json) | Infeasible · wall blocks the crossing | — | — |

On 17 December 2026, both models passed **4/4** requests with the same nine ranked paths and wall proof. Each used 11 model calls and zero retries. Mean agent time was **32.82 s** for local CPU inference and **3.43 s** for Groq. These measurements cover one run per case.

[Comparison](benchmarks/comparison.json) · [Qwen logs](benchmarks/ollama/logs/) · [Groq outputs](benchmarks/groq/results/) · [Groq logs](benchmarks/groq/logs/) · [Simulated failure and retry](logs/sample_run.jsonl)

To repeat the live comparison, run `python -m tests.compare_providers` with Ollama running. It prompts for a Groq key unless `GROQ_API_KEY` is set, uses hosted quota and saves both runs under a new `evaluations/` directory.

## Assumptions and limits

- The drone is a point moving at constant speed. “Fastest” means shortest. Use metres and axis-aligned boxes as in [Case A](datasets/case_a.json). With no obstacles, `clearance_unbounded` is true and the numeric field shows the required lower bound.
- Search is bounded and can miss narrow passages or a globally optimal route. **`ok`** means three distinct valid paths. After 12 attempts, **`partial`** means one or two and **`not_found`** means none. Only a [geometric proof](navigation/feasibility.py) permits **`infeasible`**.
- Ambiguous wording can change model decisions. Check `constraints_applied` and `preference`. For **`error`**, inspect `error.message`, the scene, provider settings and service availability. Hosted requests send the request and scene to the configured endpoint.
