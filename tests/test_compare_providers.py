"""Run both CLI sequences in isolated processes with scripted model replies."""

import json

import pytest

from tests import compare_providers as compare


def test_saved_comparison_matches_execution_logs():
    root = compare.ROOT / "benchmarks"
    rows = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    for key, case in compare.CASES.items():
        groq = root / "groq" / "results" / f"result_{key}.json"
        compare.check_result(case, json.loads(groq.read_text(encoding="utf-8")))
        for provider in ("ollama", "groq"):
            row, = [r for r in rows if r["case"] == key and r["provider"] == provider]
            log = root / provider / "logs" / f"result_{key}.jsonl"
            stats = compare.summarize_log(log)
            assert row["passed"] and row["attempts"] == len(stats["strategies"])
            assert all(row[field] == value for field, value in stats.items())


@pytest.fixture
def isolated_run(tmp_path, monkeypatch):
    # Keep the real CLI, provider selection, schemas and planner. Replace only
    # the network calls inside the child processes, never in the live command.
    script = f"import sys\nsys.path.insert(0, {str(compare.ROOT)!r})\n" + """
import json
import os
from run import main
from providers.openai_provider import OpenAIProvider
from providers.ollama_provider import OllamaProvider

def post(self, payload):
    groq = isinstance(self, OpenAIProvider)
    assert 'GROQ_API_KEY' not in os.environ
    if groq:
        assert self.base_url == 'https://api.groq.com/openai/v1'
        assert self.api_key == 'offline-test-only'
    else:
        assert 'OPENAI_API_KEY' not in os.environ
    ctx = json.loads(payload['messages'][1]['content'].removesuffix('\\n/no_think'))
    if 'history' not in ctx:
        name, args = 'interpret_request', {}
        if 'case B' in ctx['request'] and not (groq and os.getenv('SIMULATE_BAD_IMPORT')):
            args = {'obstacle_case': 'B', 'max_altitude': 4}
        if 'greatest clearance' in ctx['request']:
            args = {'preference': 'clearance'}
    elif ctx['scene']['id'] == 'C':
        name, args = 'check_feasibility', {}
    else:
        name, args = 'generate_routes', {'strategy': 'detour'}
    if groq:
        tool = {'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
        response = {'choices': [{'message': {'tool_calls': [tool]}}]}
    else:
        content = json.dumps({'name': name, 'arguments': args})
        response = {'done': True, 'message': {'content': content}}
    return json.dumps(response).encode()

OllamaProvider._post = OpenAIProvider._post = post
raise SystemExit(main())
"""
    (tmp_path / "run.py").write_text(script)
    monkeypatch.setattr(compare, "ROOT", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "offline-test-only")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.delenv("SIMULATE_BAD_IMPORT", raising=False)
    return tmp_path / "evaluations"


def test_eight_isolated_outputs_and_logs(isolated_run, capsys):
    assert compare.main() == 0
    root, = isolated_run.iterdir()
    rows = json.loads((root / "comparison.json").read_text())
    assert len(rows) == 8 and all(row["passed"] for row in rows)
    assert all(row["calls"] == 2 and row["retries"] == 0 for row in rows)
    for provider in ("ollama", "groq"):
        folder = root / provider
        assert len(list((folder / "results").glob("*.json"))) == 4
        assert len(list((folder / "logs").glob("*.jsonl"))) == 4
        assert compare.load_session(folder / "session.json") == compare.ASSIGNMENT[-1].expected()
        for key in compare.CASES:
            assert (folder / "logs" / f"result_{key}.jsonl").is_file()
            assert (folder / "results" / f"result_{key}.json").is_file()
    saved = "".join(p.read_text() for p in root.rglob("*") if p.is_file())
    assert "offline-test-only" not in saved + capsys.readouterr().out
    assert not (isolated_run.parent / "results").exists()


def test_wrong_import_fails_only_dependent_cases(isolated_run, monkeypatch):
    monkeypatch.setenv("SIMULATE_BAD_IMPORT", "1")
    assert compare.main() == 1
    root, = isolated_run.iterdir()
    rows = json.loads((root / "comparison.json").read_text())
    assert [(r["provider"], r["case"]) for r in rows if not r["passed"]] == [
        ("groq", "B"), ("groq", "B_clearance")
    ]
    assert "Skipped" in rows[5]["failure"]
    assert (root / "groq" / "results" / "result_B.json").exists()
    assert not (root / "groq" / "results" / "result_B_clearance.json").exists()
