"""Benchmark the configured Ollama search or compare both search policies."""

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from jsonschema import ValidationError

from agent.errors import ModelResponseError, ProviderError, ToolExecutionError, ToolInputError
from navigation.scene import SceneInputError
from providers.ollama_provider import OllamaProvider
from tests.live_ollama_robustness import A, SCENARIOS, SESSION, Scenario, check_request


# Each request starts from a known scene. A failed case cannot affect the next.
CASES = (
    SESSION[0], SESSION[1],
    Scenario("fastest", A.model_copy(update={"preference": "clearance"}),
             "Now give me the fastest route", {"preference": "shortest"}),
    *(case for case in SCENARIOS if case.name in {"open", "wall", "mixed"}),
)


@dataclass(frozen=True)
class MeasuredOllama(OllamaProvider):
    tokens: list[tuple[int, int] | None] = field(default_factory=list, compare=False)

    def _post(self, payload: dict) -> bytes:
        # Count failed calls too. Never estimate tokens or retain response text.
        self.tokens.append(None)
        raw = super()._post(payload)
        try:
            data = json.loads(raw)
            counts = data["prompt_eval_count"], data["eval_count"]
            if all(type(n) is int and n >= 0 for n in counts):
                self.tokens[-1] = counts
        except (ValueError, KeyError, TypeError, RecursionError):
            pass  # The provider's own parser decides whether to retry.
        return raw


def summarize_log(path: Path) -> dict:
    """Measure the agent interval, excluding test assertions and CLI startup."""
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if not events or events[0]["event"] != "request_started" or events[-1]["event"] != "decision":
        raise ValueError("Expected a complete execution log")
    elapsed = datetime.fromisoformat(events[-1]["time"]) - datetime.fromisoformat(events[0]["time"])
    strategies = [e["strategy"] for e in events
                  if e["event"] == "tool_result" and e["tool"] == "generate_routes"]
    return {
        "seconds": round(elapsed.total_seconds(), 3),
        "calls": sum(e["event"] == "model_call" for e in events),
        "retries": sum(e["event"] == "retry" for e in events),
        "strategies": strategies,
        "repeats": len(strategies) - len(set(strategies)),
    }


def measure(case: Scenario, filtered: bool, log_path: Path) -> dict:
    configured = OllamaProvider.from_env()
    model = MeasuredOllama(configured.model, configured.base_url, filtered_search=filtered)
    failure = None
    try:
        check_request(case, case.initial, model, log_path=log_path)
    except (AssertionError, ValidationError, ModelResponseError, ToolExecutionError,
            ToolInputError, SceneInputError) as exc:
        failure = type(exc).__name__
    result = summarize_log(log_path)
    known = len(model.tokens) == result["calls"] and None not in model.tokens
    return {
        "case": case.name, "mode": "filtered" if filtered else "baseline",
        "passed": failure is None, "failure": failure, **result,
        "input_tokens": sum(t[0] for t in model.tokens) if known else None,
        "output_tokens": sum(t[1] for t in model.tokens) if known else None,
    }


def summary(rows: list[dict]) -> dict:
    seconds = [row["seconds"] for row in rows]
    totals = {}
    for key in ("calls", "retries", "repeats", "input_tokens", "output_tokens"):
        values = [row[key] for row in rows]
        totals[key] = None if None in values else sum(values)
    return {
        "mode": rows[0]["mode"], "passed": sum(row["passed"] for row in rows),
        "requests": len(rows), "mean_s": round(mean(seconds), 3),
        "median_s": round(median(seconds), 3), **totals,
    }


def run(compare: bool) -> int:
    if not __debug__:
        raise SystemExit("Run without -O so all correctness checks are enabled.")
    configured = OllamaProvider.from_env()
    modes = (False, True) if compare else (configured.filtered_search,)
    results = {mode: [] for mode in modes}
    print(f"Ollama | {configured.model} | {len(CASES)} cases per mode", flush=True)
    with TemporaryDirectory() as folder:
        for index, case in enumerate(CASES):
            # Alternate which mode runs first to reduce the effect of warm caches.
            for mode in (modes if index % 2 == 0 else modes[::-1]):
                path = Path(folder) / f"{index}-{mode}.jsonl"
                row = measure(case, mode, path)
                results[mode].append(row)
                print(json.dumps(row), flush=True)
    for rows in results.values():
        print("Summary", json.dumps(summary(rows)))
    return int(any(not row["passed"] for rows in results.values() for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Run both baseline and filtered search")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.compare))
    except ProviderError as exc:
        raise SystemExit(str(exc)) from None
