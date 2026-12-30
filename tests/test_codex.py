from __future__ import annotations

import json
import os
import sys

import pytest

from agentiscode.cli import run


THREAD = "019a3330-ef44-7551-9e29-76f7a4609d42"
START = [{"type": "thread.started", "thread_id": THREAD}, {"type": "turn.started"}]
DONE = {"type": "turn.completed", "usage": {"input_tokens": 120, "cached_input_tokens": 80, "output_tokens": 9}}


def _message(text: str) -> dict:
    return {"type": "item.completed", "item": {"id": "item_2", "type": "agent_message", "text": text}}


@pytest.fixture
def codex(tmp_path, monkeypatch, capsys):
    """Falešný codex přehraje jeden JSONL proud na každé spuštění včetně resume."""
    monkeypatch.delenv("AGENTIS_PROJECT_ID", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    calls = tmp_path / "calls.jsonl"
    executable = tmp_path / "codex"
    if os.name == "nt":
        monkeypatch.setattr(
            "agentiscode.runners.codex.command_argv", lambda cmd, args: [sys.executable, executable, *args]
        )

    def invoke(*streams, args=(), exit_code=0, delay=0):
        executable.write_text(
            f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path

calls = Path({str(calls)!r})
index = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as log:
    print(json.dumps(dict(argv=sys.argv[1:], cwd=os.getcwd(), stdin=sys.stdin.read())), file=log)
time.sleep({delay})
for event in {streams!r}[index]:
    print(json.dumps(event), flush=True)
sys.exit({exit_code})
"""
        )
        executable.chmod(0o755)
        code = run(["--adapter", "codex", "--json", *args, "Zkontroluj změny"])
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        return code, events, [json.loads(line) for line in calls.read_text().splitlines()]

    return invoke


def test_codex_exec_stream_and_outputs(codex, tmp_path) -> None:
    command = {"id": "item_1", "type": "command_execution", "command": "git status --short"}
    started = dict(command, status="in_progress", aggregated_output="", exit_code=None)
    finished = dict(command, status="completed", aggregated_output=" M main.py\n", exit_code=0)
    session = tmp_path / "session"
    final = tmp_path / "final"
    code, events, calls = codex(
        [
            *START,
            {"type": "item.completed", "item": {"id": "item_0", "type": "reasoning", "text": "Kontrola stavu"}},
            {"type": "item.started", "item": started},
            {"type": "item.completed", "item": finished},
            _message("Změněn main.py"),
            DONE,
        ],
        args=[
            "--cwd",
            str(tmp_path),
            "--model",
            "gpt-5",
            "--effort",
            "high",
            "--extra-args-json",
            '["--sandbox", "read-only"]',
            "--session-output",
            str(session),
            "--final-output",
            str(final),
        ],
    )
    assert code == 0
    (call,) = calls
    assert call["cwd"] == str(tmp_path)
    assert call["stdin"].rstrip("\n") == "Zkontroluj změny"
    argv = call["argv"]
    assert argv[0] == "exec" and argv[-1] == "-"
    assert "--json" in argv and "--skip-git-repo-check" in argv
    assert "Zkontroluj změny" not in argv
    for flag, value in [("--model", "gpt-5"), ("--effort", "high"), ("--sandbox", "read-only")]:
        assert argv[argv.index(flag) + 1] == value

    assert [e["type"] for e in events] == ["session", "reasoning", "tool", "tool", "text", "step", "result"]
    init, reasoning, running, completed, text, step, result = events
    assert (init["adapter"], init["provider"], init["session_id"]) == ("codex", "openai", THREAD)
    assert reasoning["text"] == "Kontrola stavu"
    assert running["status"] == "running" and completed["status"] == "completed"
    assert running["input"] == {"command": command["command"]}
    assert running["id"] and running["id"] == completed["id"]
    assert "main.py" in completed["output"]
    assert text["text"] == "Změněn main.py"
    assert result["is_error"] is False
    for usage in (step["usage"], result["usage"]):
        assert usage["input_tokens"] == 40
        assert usage["cache_read_input_tokens"] == 80
        assert usage["output_tokens"] == 9
    assert session.read_text().strip() == THREAD
    assert final.read_text().strip() == "Změněn main.py"


def test_codex_recovers_from_retry_and_tool_failure(codex, tmp_path) -> None:
    final = tmp_path / "final"
    failed = {"id": "item_0", "type": "command_execution", "command": "ls missing", "exit_code": 2}
    comment = {"id": "item_1", "type": "agent_message", "phase": "commentary", "text": "Kontroluji…"}
    code, events, _ = codex(
        [
            *START,
            {"type": "error", "message": "Reconnecting... 1/5"},
            {"type": "item.completed", "item": dict(failed, status="failed", aggregated_output="not found")},
            {"type": "item.completed", "item": comment},
            _message("Soubor chybí."),
            DONE,
        ],
        args=["--final-output", str(final)],
    )
    assert code == 0
    tool = next(event for event in events if event["type"] == "tool")
    assert tool["status"] == "error" and tool["error"] == "not found"
    assert [event["text"] for event in events if event["type"] == "text"] == ["Kontroluji…", "Soubor chybí."]
    assert final.read_text().strip() == "Soubor chybí."


def test_codex_native_schema_retries_invalid_answer_in_same_thread(codex, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    cwd = tmp_path / "project"
    cwd.mkdir()
    schema = tmp_path / "schema.json"
    schema.write_text('{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}')
    final = tmp_path / "final"
    code, _, calls = codex(
        [*START, _message('{"count":"bad"}'), DONE],
        [*START, _message('{"count":2}'), DONE],
        args=["--cwd", str(cwd), "--output-schema", schema.name, "--schema-retries", "1", "--final-output", str(final)],
    )
    assert code == 0
    first, retry = calls
    assert "resume" not in first["argv"]
    assert retry["argv"][-3:] == ["resume", THREAD, "-"]
    assert "count" in retry["stdin"]
    for call in calls:
        argv = call["argv"]
        assert argv[0] == "exec"
        assert argv[argv.index("--output-schema") + 1] == str(schema)
    assert json.loads(final.read_text()) == {"count": 2}


def test_codex_failed_schema_run_does_not_publish_partial_answer(codex, tmp_path) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text('{"type":"object"}')
    final = tmp_path / "final"
    error = {"type": "error", "message": "stream disconnected"}
    code, events, calls = codex(
        [*START, _message("partial"), error, {"type": "turn.failed", "error": error}],
        args=["--output-schema", str(schema), "--final-output", str(final)],
        exit_code=1,
    )
    assert code == 1 and len(calls) == 1
    assert [event["message"] for event in events if event["type"] == "error"] == ["stream disconnected"]
    assert not final.exists()


@pytest.mark.parametrize(
    "tail, exit_code, delay",
    [
        pytest.param([{"type": "turn.failed", "error": {"message": "request failed"}}], 0, 0, id="turn-failed"),
        pytest.param([_message("OK"), DONE], 7, 0, id="nonzero-after-completion"),
        pytest.param([_message("partial")], 0, 0, id="incomplete"),
        pytest.param([_message("OK"), DONE], 0, 3, id="timeout"),
    ],
)
def test_codex_failure_emits_one_error_result(codex, tail, exit_code, delay) -> None:
    args = ["--timeout", "0.5"] if delay else []
    code, events, _ = codex([*START, *tail], args=args, exit_code=exit_code, delay=delay)
    assert code != 0
    assert any(e["type"] == "error" and e["message"] for e in events)
    (result,) = [e for e in events if e["type"] == "result"]
    assert result["is_error"] is True
