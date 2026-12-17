"""Run the four assignment commands with Ollama and Groq, preserving both runs."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from jsonschema import ValidationError

from agent.errors import ProviderError
from agent.files import write_text_atomic
from agent.session import SessionError, load_session
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider
from tests.benchmark_ollama import summarize_log
from tests.live_groq import groq_provider
from tests.live_ollama_robustness import ASSIGNMENT, C, DATASETS, Scenario, check_result


ROOT = DATASETS.parent
CASES = {
    "A": ASSIGNMENT[0],
    "B": ASSIGNMENT[1],
    "B_clearance": ASSIGNMENT[2],
    "C": Scenario("wall", C, ASSIGNMENT[0].request, {}, "WALL_SEPARATES_START_GOAL"),
}


def _environment(model: OllamaProvider | OpenAIProvider) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("GROQ_API_KEY", "OPENAI_API_KEY"):
        env.pop(key, None)
    if isinstance(model, OllamaProvider):
        env.update(LLM_PROVIDER="ollama", OLLAMA_MODEL=model.model, OLLAMA_BASE_URL=model.base_url,
                   OLLAMA_FILTER_STRATEGIES="1" if model.filtered_search else "0")
    else:
        env.update(LLM_PROVIDER="openai", OPENAI_MODEL=model.model, OPENAI_BASE_URL=model.base_url,
                   OPENAI_API_KEY=model.api_key)
    return env


def _evaluate(folder: Path, key: str, model: OllamaProvider | OpenAIProvider) -> dict:
    case = CASES[key]
    scene = DATASETS / ("case_c.json" if key == "C" else "case_a.json")
    out = folder / "results" / f"result_{key}.json"
    log = folder / "logs" / f"result_{key}.jsonl"
    session = folder / "session.json"
    command = [sys.executable, str(ROOT / "run.py"), "--scene", str(scene),
               "--request", case.request, "--out", str(out)]
    if key != "C":
        command.extend(["--session", str(session)])
    row = {"case": key, "provider": folder.name, "model": model.model, "passed": False}
    try:
        # Each provider has its own working directory. run.py writes one new
        # logs/run-*.jsonl there, which we label with the corresponding case.
        process = subprocess.run(command, cwd=folder, env=_environment(model), capture_output=True)
        raw_logs = list(log.parent.glob("run-*.jsonl"))
        if len(raw_logs) == 1:
            raw_logs[0].rename(log)
            row.update(summarize_log(log))
        if process.returncode:
            raise ValueError(f"run.py exited with code {process.returncode}")
        result = json.loads(out.read_text(encoding="utf-8"))
        row.update(status=result["status"], attempts=result["attempts"], preference=result["preference"])
        if result["status"] == "error":
            raise ValueError(result["error"]["message"])
        check_result(case, result)
        assert log.is_file(), "Missing execution log"
        assert len(row["strategies"]) == result["attempts"], "Log and result disagree on attempts"
        if key != "C":
            assert load_session(session) == case.expected(), "Session differs from expected scene"
        if result["routes"]:
            top = result["routes"][0]
            row.update(recommended=top["id"], length_m=top["length_m"],
                       min_clearance_m=top["min_clearance_m"])
        else:
            row["proof"] = result["shortfall"]["code"]
        row["passed"] = True
    except (AssertionError, ValidationError, ValueError, OSError, SessionError, KeyError) as exc:
        row["failure"] = str(exc) or "Unexpected result, route metrics or ranking"
    return row


def main() -> int:
    if not __debug__:
        raise SystemExit("Run without -O so all correctness checks are enabled.")
    models = {"ollama": OllamaProvider.from_env(), "groq": groq_provider()}
    base = ROOT / "evaluations"
    base.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    output = Path(mkdtemp(prefix=stamp + "-", dir=base))
    print(f"Saved runs: {output}", flush=True)
    for name, model in models.items():
        (output / name).mkdir()
        print(f"  {name} | {model.model}")
    rows = []
    blocked = set()
    for key in CASES:
        for name, model in models.items():
            print(f"[{len(rows) + 1}/8] {name} | {key}", flush=True)
            if name in blocked and key != "C":
                row = {"case": key, "provider": name, "model": model.model, "passed": False,
                       "failure": "Skipped because the earlier session check failed"}
            else:
                row = _evaluate(output / name, key, model)
            rows.append(row)
            write_text_atomic(output / "comparison.json", json.dumps(rows, indent=2) + "\n")
            if row["passed"]:
                answer = row.get("proof") or f"R1 {row['length_m']:.3f} m | gap {row['min_clearance_m']:.3f} m"
                print(f"  PASS | {answer} | {row['seconds']:.2f} s | {row['calls']} calls | "
                      f"{row['retries']} retries", flush=True)
            else:
                blocked.add(name)
                print(f"  FAIL | {row['failure']}", flush=True)
    for name in models:
        passed = sum(r["passed"] for r in rows if r["provider"] == name)
        print(f"{name}: {passed}/4 passed")
    print(f"Comparison: {output / 'comparison.json'}")
    return int(bool(blocked))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ProviderError, OSError) as exc:
        raise SystemExit(str(exc)) from None
