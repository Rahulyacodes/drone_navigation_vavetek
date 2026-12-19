# Autonomous 3D Navigation Agent

This app plans routes for a virtual drone through a 3D space. Give it a map with a start point, a destination and obstacles. Then ask in plain English, “Find the shortest route and stay below 4 metres.”

The agent checks each path against your flight limits and shows up to three options. It explains which route it recommends and why. You can change the obstacles or ask for more space around them, and the agent will plan again.

**Steps 1–2** verify the project offline. **Steps 3–5** run a live request. Use the same terminal throughout.

[Switch models](#4-select-or-switch-the-llm) · [Results and logs](#results-and-logs) · [How it works](#how-it-works)

## 1. Create a Python environment

Install **Python 3.10+**. Open a terminal in the folder containing `run.py` and run only the block for your shell.

**Windows · PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If `py` is unavailable, use `python` instead of `py -3`. If activation is blocked, use `.\.venv\Scripts\python.exe` in place of `python` below.

**Linux · Bash**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Linux · Fish**

```fish
python3 -m venv .venv
source .venv/bin/activate.fish
```

## 2. Install dependencies and test offline

These commands work in all three shells.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

**Expected** · All tests pass without a model or key. They cover valid and rejected routes, infeasible scenes, malformed input, tool failures, retries and saved results.

## 3. Set up a model

Choose **A or B**. Configure both to compare them. The agent reads your terminal settings. [`.env.example`](.env.example) is for reference only. Keep keys outside the project.

### A. Local Qwen via Ollama

[Install Ollama](https://ollama.com/download). Start the app on Windows. On Linux, run `ollama serve` in another terminal if needed. In the project terminal, download Qwen once and check that `ollama list` shows `qwen3:4b`.

```sh
ollama pull qwen3:4b
ollama list
```

Using only Qwen? Skip to [step 4](#4-select-or-switch-the-llm). No key is needed.

### B. Hosted model via Groq

[Create a Groq key](https://console.groq.com/keys). Expand your shell and run its commands. Enter the key at the hidden prompt. Groq uses the OpenAI-compatible API.

<details>
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
$env:OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
$env:OPENAI_MODEL = "openai/gpt-oss-120b"
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Groq API key" -AsSecureString)).Password
```

</details>

<details>
<summary><strong>Linux · Bash</strong></summary>

```bash
export OPENAI_BASE_URL=https://api.groq.com/openai/v1
export OPENAI_MODEL=openai/gpt-oss-120b
read -rs -p "Groq API key: " OPENAI_API_KEY && export OPENAI_API_KEY && echo
```

</details>

<details>
<summary><strong>Linux · Fish</strong></summary>

```fish
set -gx OPENAI_BASE_URL https://api.groq.com/openai/v1
set -gx OPENAI_MODEL openai/gpt-oss-120b
read -gx -s -P 'Groq API key: ' OPENAI_API_KEY
```

</details>

## 4. Select or switch the LLM

Run **one command** from your shell's row. To switch providers, run the other command in that row and repeat step 5.

| Terminal | Local Qwen | Hosted Groq |
| --- | --- | --- |
| Windows PowerShell | `$env:LLM_PROVIDER = "ollama"` | `$env:LLM_PROVIDER = "openai"` |
| Linux Bash | `export LLM_PROVIDER=ollama` | `export LLM_PROVIDER=openai` |
| Linux Fish | `set -gx LLM_PROVIDER ollama` | `set -gx LLM_PROVIDER openai` |

New terminal? Reactivate the environment, repeat Groq setup if needed and select your provider. The default is `openai`.

<details>
<summary>Use a different model or endpoint</summary>

**Hosted** · Replace `OPENAI_MODEL` in step 3. For another provider, also change the base URL and key. The client appends `/chat/completions` and needs function calling with `tool_choice=required` and `parallel_tool_calls=false`.

**Local** · Pull a model that supports structured JSON. Using the syntax in your row above, set `OLLAMA_MODEL` to its name from `ollama list`. Keep `LLM_PROVIDER` set to `ollama`.

</details>

## 5. Run and verify one request

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

**Expected** · Look for `OK`, three routes and a log path. Open `result.json` for the recommendation and explanation. Change `--out` to `groq.json` or `qwen.json` to keep both runs.

**Interactive mode** · Run `python -m agent.console --live` to see the provider, model and animated paths. Try “Recommend the route with greatest clearance.” Type `/quit` before switching.

**Edit obstacles** · In the same console, try “Use case B obstacles” followed by “Exclude obstacle B”. The second request undoes the latest B import and keeps your limits and preference. Check **Active obstacles** after each turn.

You can also say “Remove obstacle O2”, “Use only obstacle O1”, “Remove all obstacles” or “Restore the original obstacles”. Send one edit at a time. For separate CLI runs, reuse the same `--session session.json` from the first request.

<details>
<summary><strong>Test a live provider or troubleshoot a failed run</strong></summary>

| Provider selected in step 4 | Live test | Expected final line |
| --- | --- | --- |
| Qwen | `python -m tests.live_ollama_agent` | `Local agent checks passed: 3/3` |
| Groq | `python -m tests.live_openai` | `Case A passed.` |

Exit code 0 means a [result file](schema/result.schema.json) was written. If `status` is `error`, read `error.message`. For Qwen, check `ollama list`. For Groq, verify the endpoint, model and key. Hosted tests use API quota.

</details>

## Results and logs

| Saved Qwen answer | Outcome | Length | Minimum gap |
| --- | --- | ---: | ---: |
| [A](results/result_A.json) | Shortest | 10.071 m | 0.500 m |
| [B](results/result_B.json) | Shortest under a 4 m ceiling | 10.071 m | 0.500 m |
| [B with greatest clearance](results/result_B_clearance.json) | Widest gap | 18.000 m | 3.000 m |
| [C](results/result_C.json) | Infeasible · wall blocks the crossing | — | — |

![Case B from above. The shortest path passes between the obstacles. The widest follows the outer boundary.](docs/case-b.svg)

<details>
<summary><strong>Reproduce the four assignment runs</strong></summary>

Use a fresh `replay/` path. The first three commands share a session. B imports obstacles and sets a 4 m ceiling while keeping A’s scene ID. The third request changes only the preference. C runs independently.

```sh
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --session replay/session.json --out replay/result_A.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --session replay/session.json --out replay/result_B.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --session replay/session.json --out replay/result_B_clearance.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out replay/result_C.json
```

</details>

**Both models passed 4/4** with identical rankings and zero retries. In this run, requests averaged **32.82 s locally** and **3.43 s on Groq**.

**Why the local run took longer** · The test laptop had an Intel Core i5-10310U (4 cores, 8 threads), 16 GB RAM and Intel UHD integrated graphics. Ollama ran Qwen entirely on the CPU. Each request needed two or three model calls, so their processing times added up.

Run `python -m tests.compare_providers` with Ollama running to repeat all eight requests. It asks for a Groq key unless `GROQ_API_KEY` is set, uses hosted quota and saves both runs in `evaluations/`.

[Comparison](benchmarks/comparison.json) · [Qwen logs](benchmarks/ollama/logs/) · [Groq results](benchmarks/groq/results/) · [Groq logs](benchmarks/groq/logs/) · [Retry example](logs/sample_run.jsonl)

## How it works

![The LLM chooses a feasibility check or route generation. Python sends feedback until it finds three distinct valid routes, proves infeasibility or reaches 12 attempts.](docs/workflow.svg)

The [agent](agent/loop.py) can try a straight path, detours or A* search. A rejected route helps the model choose its next strategy. A failed tool call allows up to three retries.

Python [checks entire segments](navigation/validator.py) against obstacles, bounds, altitude and distance limits. It [ranks distinct routes](navigation/ranking.py) by length or clearance. Ties within 0.001 m use the other metric, then fewer waypoints, then coordinate order.

**Assumptions and limits** · The drone is a point moving at constant speed. Distances are in metres. Check `constraints_applied` for misunderstood requests. Search can miss better paths. After 12 attempts, one or two routes give `partial` and none gives `not_found`. Only a [geometric proof](navigation/feasibility.py) permits `infeasible`.

## Local LLM approach

**Why Qwen3 4B fits** · Qwen only needs to interpret requests and choose tools. Python handles geometry, validation and ranking. Both providers produced the same answers on all four required cases.

**Local cost and hardware** · Ollama reported a 3.2 GB model footprint on our 16 GB laptop. After download, Qwen runs offline without a dedicated GPU, API key or per-request fee. The trade-off is slower CPU inference.

**Tool calling** · Qwen hit the 512-token limit without a native tool call. We gave [Ollama](providers/ollama_provider.py) a JSON schema so Qwen returns just the tool name and arguments for Python to validate and execute.

### Tools and libraries

| Tool | Role |
| --- | --- |
| Ollama | Runs Qwen locally with structured JSON output. |
| Groq | Provides hosted inference with native tool calls via an OpenAI-compatible API. |
| Pydantic | Validates scenes, waypoints and tool arguments. |
| jsonschema | Checks each result against the [assignment schema](schema/result.schema.json). |
| pytest | Tests navigation, sessions and failure recovery offline with simulated model replies. |
