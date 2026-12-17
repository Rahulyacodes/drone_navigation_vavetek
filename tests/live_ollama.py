"""Opt-in Qwen3 tool-calling check. Uses only the local Ollama service."""

import argparse
import json
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from agent.intent import interpret_request
from agent.prompts import INTERPRET, PLAN
from agent.state import AgentState
from agent.tools import ToolCall, call_tool
from agent.turn import run_turn
from navigation.scene import load_scene
from providers.ollama_provider import decision_schema


MODEL = "qwen3:4b"
NATIVE_LIMIT = 512
JSON_LIMIT = 256
CONTEXT = 4096
DATASETS = Path(__file__).resolve().parents[1] / "datasets"

# Examples use different requests from the four live scenarios. The tags
# match the tool-call syntax in the installed Qwen3 chat template.
CALL_ONLY = """Call one available tool. Start with <tool_call> and end with </tool_call>.
No explanation or Markdown. Use the current request, not the example.
"""
SHORT_INTERPRET = CALL_ONLY + """Extract only explicit changes. Omit unchanged fields. Use metres.
Example for "Limit travel to 21 metres":
<tool_call>
{"name":"interpret_request","arguments":{"max_distance":21}}
</tool_call>"""
SHORT_PLAN = CALL_ONLY + """Choose the next step toward three valid routes. Change strategy after rejection.
Example for "Test the straight path":
<tool_call>
{"name":"generate_routes","arguments":{"strategy":"direct"}}
</tool_call>"""
SHORT_DESCRIPTIONS = {
    "interpret_request": "Extract changed limits, preference or obstacle case.",
    "check_feasibility": "Check endpoints, distance and blocking walls.",
    "generate_routes": "Test a straight path (direct), alternatives (detour) or multi-turn paths (astar).",
}


class MissingNativeCall(Exception):
    """Ollama did not return a native tool call."""


def request(path: str, payload: dict | None = None) -> dict:
    client = HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        if payload is None:
            client.request("GET", path)
        else:
            client.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status == 404 and path == "/api/chat":
            raise SystemExit(f"Model unavailable. Check 'ollama list' for {MODEL}.")
        if response.status != 200:
            raise SystemExit(f"Ollama returned HTTP {response.status} for {path}.")
        return json.loads(response.read())
    except (OSError, HTTPException, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read local Ollama at 127.0.0.1:11434. {exc}") from None
    finally:
        client.close()


class Probe:
    """Measure the first response to each scenario without a correction round."""

    def __init__(self, structured: bool = False, *, optimized: bool = False):
        self.structured = structured
        self.optimized = optimized
        self.limit = JSON_LIMIT if structured else NATIVE_LIMIT

    def choose_tool(self, context: dict, tools: list[dict]) -> ToolCall:
        if "retry_feedback" in context:
            raise ValueError("The first call failed the agent's tool or argument checks.")
        interpreting = tools[0]["name"] == "interpret_request"
        prompt = INTERPRET if interpreting else PLAN
        user = json.dumps(context, separators=(",", ":"))
        if self.structured:
            schema = decision_schema(tools)
            prompt += (
                "\nRespond only with one JSON object containing name and arguments. "
                "Use only the requested changes. Follow this schema: "
                + json.dumps(schema, separators=(",", ":"))
            )
            mode = {"format": schema}
        else:
            if self.optimized:
                prompt = SHORT_INTERPRET if interpreting else SHORT_PLAN
                tools = [{**tool, "description": SHORT_DESCRIPTIONS[tool["name"]]} for tool in tools]
            else:
                prompt += "\nMake one tool call now. Do not answer in prose."
            mode = {"tools": [{"type": "function", "function": tool} for tool in tools]}
        start = perf_counter()
        reply = request("/api/chat", {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user + "\n/no_think"},
            ],
            **mode,
            "think": False, "stream": False,
            "options": {"temperature": 0, "num_predict": self.limit, "num_ctx": CONTEXT},
        })
        elapsed = perf_counter() - start
        duration = reply.get("eval_duration", 0) / 1e9
        rate = "speed unavailable"
        if duration and "eval_count" in reply:
            rate = f"{reply['eval_count'] / duration:.1f} tokens/s"
        print(f"  {elapsed:.2f} s | {rate} | load {reply.get('load_duration', 0) / 1e9:.2f} s")
        message = reply.get("message")
        if not isinstance(message, dict):
            raise ValueError("Missing Ollama message.")
        calls = message.get("tool_calls") or []
        content = message.get("content") or ""
        reason = reply.get("done_reason", "unknown")
        print(
            f"  stop={reason} | generated={reply.get('eval_count', '?')} | "
            f"thinking chars={len(message.get('thinking') or '')} | "
            f"answer chars={len(content)} | native calls={len(calls)}"
        )
        if not self.structured and not calls:
            # Report signs of a tool call in ordinary text without executing or printing it.
            print(
                f"  text markers | <tool_call>={'<tool_call>' in content} | "
                f"</tool_call>={'</tool_call>' in content} | "
                f"mentions available tool={any(t['name'] in content for t in tools)}"
            )
            raise MissingNativeCall("No native tool call returned.")
        if reason == "length" or reply.get("done") is False:
            raise ValueError("Incomplete generation. No tool executed.")
        if self.structured:
            call = ToolCall.model_validate_json(content)
            print(" ", call.model_dump_json())
            return call
        if len(calls) != 1:
            raise ValueError(f"Expected one native tool call, received {len(calls)}.")
        function = calls[0]["function"]
        call = ToolCall(name=function["name"], arguments=function["arguments"])
        print(" ", call.model_dump_json())
        return call


def run_checks(model: Probe, *, native_only: bool = False) -> bool:
    label_mode = "Structured JSON" if model.structured else "Native tools"
    if model.optimized:
        label_mode = "Native tools (optimized prompt)"
    print(f"--- {label_mode} | context={CONTEXT} | output limit={model.limit} ---")
    scene = load_scene(DATASETS / "case_a.json")
    updated = scene.model_copy(update={
        "obstacles": load_scene(DATASETS / "case_b.json").obstacles, "max_altitude": 4.0,
    })
    preference = updated.model_copy(update={"preference": "clearance"})
    limit = scene.model_copy(update={"max_distance": 6.0})
    blocked = AgentState("Find three routes and recommend the shortest.", scene)
    blocked = call_tool(blocked, ToolCall(name="check_feasibility", arguments={}))
    blocked = call_tool(blocked, ToolCall(name="generate_routes", arguments={"strategy": "direct"}))

    def check_distance():
        state = run_turn(AgentState("Check if a 6 metre distance limit is feasible.", limit), model)
        return state.proof is not None and state.proof.code == "DISTANCE_LIMIT"

    def replan():
        state = run_turn(blocked, model)
        return state.history[-1].strategy != "direct" and bool(state.selected)

    # Independent fixtures keep a failed extraction from cascading into later checks.
    checks = [
        ("Import B obstacles and change altitude", lambda: interpret_request(
            "Use case B obstacles and limit altitude to 4 m.", scene, DATASETS, model
        ) == updated),
        ("Change only the preference", lambda: interpret_request(
            "Now recommend the route with the greatest gap.", updated, DATASETS, model
        ) == preference),
        ("Choose feasibility for an impossible distance", check_distance),
        ("Change strategy after a clearance rejection", replan),
    ]
    passed = 0
    for index, (label, check) in enumerate(checks, 1):
        print(f"[{index}/{len(checks)}] {label}", flush=True)
        try:
            ok = check()
        except MissingNativeCall as exc:
            print(f"  FAIL | {exc}")
            if native_only:
                continue
            print(f"{label_mode}: {passed}/{index} passed. Stopping native checks early.")
            raise
        except ValidationError as exc:
            problem = exc.errors(include_input=False, include_url=False)[0]
            print(f"  FAIL | Invalid tool response ({problem['type']}).")
            continue
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            print(f"  FAIL | {exc}")
            continue
        print("  PASS" if ok else "  FAIL | Unexpected decision or scene changes.")
        passed += int(ok)

    print(f"{label_mode} first-response checks passed: {passed}/{len(checks)}")
    return passed == len(checks)


def main(*, native_only: bool = False, optimized: bool = False) -> None:
    version = request("/api/version")["version"]
    print(f"Ollama {version} | {MODEL} | local tool-calling check")
    try:
        passed = run_checks(Probe(optimized=optimized), native_only=native_only or optimized)
    except MissingNativeCall:
        print("Testing JSON decisions separately. Native tool calling failed.")
        passed = run_checks(Probe(structured=True))
    for item in request("/api/ps").get("models", []):
        if item.get("name") == MODEL:
            print(f"Loaded model {item['size'] / 1e9:.2f} GB | VRAM {item.get('size_vram', 0) / 1e9:.2f} GB")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-only", action="store_true",
        help="Run all four native checks even if a call is missing. Skip structured JSON.",
    )
    parser.add_argument(
        "--optimized", action="store_true",
        help="Run all four native checks with shorter prompts and tool-call examples. Skip JSON.",
    )
    main(**vars(parser.parse_args()))
