from __future__ import annotations

import asyncio
import json
import signal
from typing import Any

import pytest

from agentiscode.runners.opencode import OpenCodeEvent, OpenCodeRunner, OpenCodeRunConfig


# ---------------------------------------------------------------------------
# Fake subprocess plumbing (mirrors tests/test_claude_client.py)
# ---------------------------------------------------------------------------


class _FakeStdin:
    def __init__(self) -> None:
        self.closed = False
        self.data = bytearray()

    def write(self, data: bytes) -> None:
        self.data.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeStream:
    def __init__(self, lines: list[str]) -> None:
        self._buffer = bytearray("".join(lines).encode("utf-8"))

    async def read(self, n: int = -1) -> bytes:
        if not self._buffer:
            return b""
        if n < 0 or n >= len(self._buffer):
            chunk = bytes(self._buffer)
            self._buffer.clear()
            return chunk
        chunk = bytes(self._buffer[:n])
        del self._buffer[:n]
        return chunk


class _FakeProcess:
    def __init__(self, stdout_lines: list[str], stderr_lines: list[str], returncode: int) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _FakeStream(stdout_lines)
        self.stderr = _FakeStream(stderr_lines)
        self.returncode = returncode

    async def wait(self) -> int:
        return self.returncode


# ---------------------------------------------------------------------------
# OpenCodeRunConfig / client
# ---------------------------------------------------------------------------


def test_build_args_places_flags_without_prompt() -> None:
    args = OpenCodeRunConfig(model="openai/gpt-5", agent="build", variant="high").build_args()
    assert args == [
        "run",
        "--format",
        "json",
        "--auto",
        "--model",
        "openai/gpt-5#high",
        "--agent",
        "build",
    ]


def test_build_args_keeps_explicit_model_variant() -> None:
    args = OpenCodeRunConfig(model="openai/gpt-5#low", variant="high").build_args()
    assert args[args.index("--model") + 1] == "openai/gpt-5#low"
    assert "--variant" not in args


def test_build_args_resume_session() -> None:
    args = OpenCodeRunConfig(resume_session_id="ses_42").build_args()
    assert "--session" in args
    assert args[args.index("--session") + 1] == "ses_42"


def test_stream_execs_local_opencode_directly(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        proc = _FakeProcess(stdout_lines=[], stderr_lines=[], returncode=0)
        captured["args"] = args
        captured["cwd"] = kwargs["cwd"]
        captured["proc"] = proc
        return proc

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode", cwd="/work/project", model="haiku"))
        return [{"type": event.type, **event.data} async for event in client.stream("Do X")]

    events = asyncio.run(collect_events())

    assert events == []
    assert captured["args"][:2] == ("bash", "-c")
    assert captured["args"][2].startswith("exec opencode run --format json")
    assert "Do X" not in captured["args"][2]
    assert "--file" not in captured["args"][2]
    assert "--model haiku" in captured["args"][2]
    assert captured["cwd"] == "/work/project"
    assert captured["proc"].stdin.data == b"Do X"
    assert captured["proc"].stdin.closed is True


def test_stream_sends_long_prompt_via_stdin(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    prompt = "x" * 5000

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        proc = _FakeProcess(stdout_lines=[], stderr_lines=[], returncode=0)
        captured["args"] = args
        captured["proc"] = proc
        return proc

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode"))
        return [{"type": event.type, **event.data} async for event in client.stream(prompt)]

    events = asyncio.run(collect_events())

    assert events == []
    assert captured["args"][2].startswith("exec opencode run --format json")
    assert "--file" not in captured["args"][2]
    assert prompt not in captured["args"][2]
    assert captured["proc"].stdin.data == prompt.encode("utf-8")
    assert captured["proc"].stdin.closed is True


def test_stream_includes_stderr_in_nonzero_exit_error(monkeypatch) -> None:
    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(stdout_lines=[], stderr_lines=["boom\n"], returncode=1)

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = OpenCodeRunner(config=OpenCodeRunConfig(command="/usr/bin/opencode"))
        return [{"type": event.type, **event.data} async for event in client.stream("Ahoj")]

    events = asyncio.run(collect_events())

    assert events[0] == {"type": "stderr", "line": "boom"}
    assert events[1]["type"] == "error"
    assert events[1]["exit_code"] == 1
    assert events[1]["message"].startswith("opencode skončil s kódem 1: boom")
    assert "stderr (posledních 20 řádků):\nboom" in events[1]["message"]


def test_stream_failure_message_prefers_context_over_end_marker(monkeypatch) -> None:
    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(
            stdout_lines=["non-json diagnostic\n"],
            stderr_lines=["real failure\n", "--- End ---\n"],
            returncode=1,
        )

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = OpenCodeRunner(config=OpenCodeRunConfig(command="/usr/bin/opencode", cwd="/work/project"))
        return [{"type": event.type, **event.data} async for event in client.stream("tajny prompt")]

    events = asyncio.run(collect_events())
    error = next(event for event in events if event["type"] == "error")

    assert error["message"].startswith("opencode skončil s kódem 1: real failure")
    assert "opencode skončil s kódem 1: --- End ---" not in error["message"]
    assert "příkaz: /usr/bin/opencode run '<stdin>' --format json --auto" in error["message"]
    assert "cwd: /work/project" in error["message"]
    assert "stdout neparsované řádky (posledních 20):\nnon-json diagnostic" in error["message"]
    assert "tajny prompt" not in error["message"]


def test_normalize_emits_session_start_once_then_part() -> None:
    client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode"))

    first = client._normalize(
        {
            "type": "text",
            "sessionID": "ses_1",
            "part": {"id": "prt_1", "messageID": "msg_1", "sessionID": "ses_1", "type": "text", "text": "hello"},
        }
    )
    assert [e.type for e in first] == ["session_start", "part"]
    assert first[0].data == {"session_id": "ses_1"}
    assert all(event.session_id == "ses_1" for event in first)
    assert client.session_id == "ses_1"

    second = client._normalize(
        {
            "type": "text",
            "sessionID": "ses_1",
            "part": {"id": "prt_2", "messageID": "msg_1", "sessionID": "ses_1", "type": "text", "text": " world"},
        }
    )
    assert [e.type for e in second] == ["part"]
    assert second[0].session_id == "ses_1"


def test_normalize_error_extracts_message() -> None:
    client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode"))
    client.session_id = "ses_1"

    events = client._normalize(
        {"type": "error", "sessionID": "ses_1", "error": {"type": "unknown", "message": "no endpoints"}}
    )

    assert [e.type for e in events] == ["error"]
    assert events[0].data["message"] == "no endpoints"


def test_normalize_step_finish_captures_usage_and_cost() -> None:
    client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode"))
    client.session_id = "ses_1"

    client._normalize(
        {
            "type": "step_finish",
            "sessionID": "ses_1",
            "part": {
                "id": "prt_x",
                "messageID": "msg_1",
                "type": "step-finish",
                "tokens": {"input": 100, "output": 5, "reasoning": 0, "cache": {"read": 10, "write": 0}},
                "cost": 0.004,
            },
        }
    )

    assert client.last_cost_usd == 0.004
    assert client.last_usage == {
        "input_tokens": 100,
        "output_tokens": 5,
        "reasoning_tokens": 0,
        "cache_read_input_tokens": 10,
        "cache_write_tokens": 0,
    }


def test_stream_parses_json_lines(monkeypatch) -> None:
    lines = [
        json.dumps(
            {
                "type": "text",
                "sessionID": "ses_1",
                "part": {"id": "prt_1", "messageID": "msg_1", "sessionID": "ses_1", "type": "text", "text": "hello"},
            }
        )
        + "\n",
    ]

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(stdout_lines=lines, stderr_lines=[], returncode=0)

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[OpenCodeEvent]:
        client = OpenCodeRunner(config=OpenCodeRunConfig(command="/usr/bin/opencode"))
        return [event async for event in client.stream("Ahoj")]

    events = asyncio.run(collect_events())
    assert [e.type for e in events] == ["session_start", "part"]


# ---------------------------------------------------------------------------
# Čekání na úlohy na pozadí
# ---------------------------------------------------------------------------

_LIMIT_ERROR = {"type": "provider.chatgpt-limit", "message": "ChatGPT usage limit reached."}


def test_failed_turn_error_reads_leading_idle_run() -> None:
    from agentiscode.runners.opencode import failed_turn_error

    # Skutečný tvar z OpenCode 2.5: po selhání zapíše `failed` a hned `succeeded`.
    messages = [
        {"type": "idle", "outcome": "succeeded"},
        {"type": "idle", "outcome": "failed", "error": _LIMIT_ERROR},
        {"type": "assistant", "finish": "error", "error": _LIMIT_ERROR},
    ]
    assert failed_turn_error(messages) == _LIMIT_ERROR
    assert failed_turn_error([{"type": "idle", "outcome": "interrupted"}]) == {
        "type": "unknown",
        "message": "Session interrupted",
    }


def test_failed_turn_error_ignores_running_or_successful_session() -> None:
    from agentiscode.runners.opencode import failed_turn_error

    old_failure = {"type": "idle", "outcome": "failed", "error": _LIMIT_ERROR}
    assert failed_turn_error([]) is None
    assert failed_turn_error([{"type": "idle", "outcome": "succeeded"}, {"type": "assistant"}, old_failure]) is None
    # Agent už zase pracuje (nejnovější zpráva není idle).
    assert failed_turn_error([{"type": "assistant"}, old_failure]) is None


def test_normalize_background_wait() -> None:
    client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode"))
    client.session_id = "ses_1"

    events = client._normalize(
        {
            "type": "background_wait",
            "sessionID": "ses_1",
            "jobs": [{"id": "sh_1", "kind": "shell", "title": "npm run dev"}],
        }
    )

    assert [(e.type, e.data) for e in events] == [
        ("background_wait", {"jobs": [{"id": "sh_1", "kind": "shell", "title": "npm run dev"}]})
    ]


def test_server_args_forwards_server_selection() -> None:
    from agentiscode.runners.opencode import _server_args

    assert _server_args(["--server", "http://x:1", "--title", "t"]) == ["--server", "http://x:1"]
    assert _server_args(["--server=http://x:1", "--standalone"]) == ["--server=http://x:1", "--standalone"]
    assert _server_args(["--title", "t"]) == []


class _HangingStream(_FakeStream):
    """Vrátí zadané řádky a pak čeká (jako `opencode run` čekající na dev server), dokud se nezavře."""

    def __init__(self, lines: list[str]) -> None:
        super().__init__(lines)
        self.closed = asyncio.Event()

    async def read(self, n: int = -1) -> bytes:
        if not self._buffer:
            await self.closed.wait()
        return await super().read(n)


class _HangingProcess:
    pid = 0

    def __init__(self, stdout_lines: list[str]) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _HangingStream(stdout_lines)
        self.stderr = _HangingStream([])
        self.returncode: int | None = None
        self.signals: list[int] = []

    def end(self, returncode: int) -> None:
        if self.returncode is None:
            self.returncode = returncode
        self.stdout.closed.set()
        self.stderr.closed.set()

    def finish_with_text(self, text: str) -> None:
        event = {"type": "text", "sessionID": "ses_1", "part": {"type": "text", "text": text}}
        self.stdout._buffer.extend((json.dumps(event) + "\n").encode())
        self.end(0)

    def kill(self) -> None:
        self.end(-9)

    async def wait(self) -> int:
        await self.stdout.closed.wait()
        assert self.returncode is not None
        return self.returncode


class _ApiProcess:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.returncode = 0
        self._stdout = json.dumps({"data": messages}).encode()

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, b""


class _StatusProcess(_ApiProcess):
    """`opencode service status`: URL běžící služby, nebo `stopped`."""

    def __init__(self, status: str) -> None:
        self.returncode = 0
        self._stdout = f"{status}\n".encode()

    def kill(self) -> None:
        pass


def _run_hanging(
    monkeypatch,
    api_answers: list[list[dict[str, Any]]],
    *,
    jobs: list[dict[str, Any]] | None = None,
    background_wait: bool = True,
    followup: str | None = None,
) -> dict[str, Any]:
    if jobs is None:
        jobs = [{"id": "sh_1", "kind": "shell", "title": "npm run dev"}]
    step = {"type": "step-finish", "tokens": {}, "reason": "stop" if not background_wait else "tool-calls"}
    lines = [json.dumps({"type": "step_finish", "sessionID": "ses_1", "part": step}) + "\n"]
    if background_wait:
        lines.append(json.dumps({"type": "background_wait", "sessionID": "ses_1", "jobs": jobs}) + "\n")
    run_proc = _HangingProcess(lines)
    api_calls: list[str] = []

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        command = args[-1]
        if " api " not in command:
            return run_proc
        api_calls.append(command)
        if followup is not None and len(api_calls) > len(api_answers):
            # Po poslední kontrole se agent znovu probudí a CLI samo skončí.
            run_proc.finish_with_text(followup)
            return _ApiProcess([])
        return _ApiProcess(api_answers[min(len(api_calls), len(api_answers)) - 1])

    def fake_signal_group(proc: Any, signum: int) -> None:
        proc.signals.append(signum)
        if signum == signal.SIGTERM:
            proc.end(143)

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("agentiscode.runners.opencode.signal_group", fake_signal_group)
    monkeypatch.setattr("agentiscode.runners.opencode.kill_tree", lambda proc: None)
    monkeypatch.setattr("agentiscode.runners.opencode.BACKGROUND_CHECK_INTERVAL_SEC", 0.01)
    monkeypatch.setattr("agentiscode.runners.opencode._FINAL_STEP_GRACE_SEC", 0.01)

    async def collect() -> tuple[list[OpenCodeEvent], OpenCodeRunner]:
        client = OpenCodeRunner(extra_args=["--server", "http://oc:1"], timeout_sec=1)
        events = [event async for event in client.stream("Ahoj")]
        return events, client

    events, client = asyncio.run(asyncio.wait_for(collect(), timeout=5))
    return {"events": events, "client": client, "proc": run_proc, "api_calls": api_calls}


def test_stream_ends_run_waiting_on_background_jobs_after_failed_turn(monkeypatch) -> None:
    failed = [
        {"type": "idle", "outcome": "succeeded"},
        {"type": "idle", "outcome": "failed", "error": _LIMIT_ERROR},
        {"type": "assistant", "error": _LIMIT_ERROR},
    ]
    result = _run_hanging(monkeypatch, [failed])
    events = result["events"]

    assert [e.type for e in events] == ["session_start", "part", "background_wait", "stderr", "error"]
    assert "npm run dev" in events[3].data["line"]
    assert events[4].data == {"message": "ChatGPT usage limit reached.", "error": _LIMIT_ERROR}
    assert result["client"].last_error == _LIMIT_ERROR
    assert result["proc"].signals == [signal.SIGTERM]
    # Exit kód po SIGTERM už nepřidá druhou, obecnou chybu.
    assert sum(e.type == "error" for e in events) == 1
    assert result["api_calls"] == ["exec opencode api --server http://oc:1 GET /api/session/ses_1/message"]


_FINISHED = [
    {"type": "idle", "outcome": "succeeded"},
    {
        "type": "assistant",
        "finish": "stop",
        "content": [{"type": "text", "text": "Hotovo.", "native": {"phase": "final_answer"}}],
    },
]


@pytest.mark.parametrize("background_wait", [True, False])
def test_stream_waits_for_followup_after_successful_turn(monkeypatch, background_wait) -> None:
    jobs = [{"kind": "shell", "title": "node measure.mjs"}, {"kind": "subagent", "title": "Review"}]
    result = _run_hanging(monkeypatch, [_FINISHED], jobs=jobs, background_wait=background_wait, followup="30/30")
    events = result["events"]
    assert events[-1].type == "part"
    assert events[-1].data["part"]["text"] == "30/30"
    assert result["proc"].signals == []
    assert result["client"].last_exit_code == 0
    assert result["client"].last_error is None


def test_stream_recovers_missing_wait_after_stop_without_including_old_jobs(monkeypatch) -> None:
    monkeypatch.setattr("agentiscode.runners.opencode.time.time_ns", lambda: 10_000_000)
    job = {"id": "sh_2", "kind": "shell", "title": "npm run test:browser"}
    jobs = [
        {**job, "status": "running", "time": {"started": 12}},
        {**job, "id": "old", "status": "running", "time": {"started": 1}},
        {**job, "id": "done", "status": "completed", "time": {"started": 11}},
    ]
    result = _run_hanging(monkeypatch, [_FINISHED, jobs, _FINISHED], background_wait=False, followup="done")
    assert "/api/experimental/job?sessionID=ses_1&descendants=true" in result["api_calls"][1]
    assert [e.data["jobs"] for e in result["events"] if e.type == "background_wait"] == [[job]]
    assert result["events"][-1].data["part"]["text"] == "done"


def test_stream_detects_later_failure_after_successful_turn(monkeypatch) -> None:
    running = [_FINISHED[1], *_FINISHED]
    failed = [{"type": "idle", "outcome": "failed", "error": _LIMIT_ERROR}]
    result = _run_hanging(monkeypatch, [_FINISHED, [], running, [{"type": "idle"}], failed])
    assert [e.data["error"] for e in result["events"] if e.type == "error"] == [_LIMIT_ERROR]
    assert result["proc"].signals == [signal.SIGTERM]


def test_stream_timeout_kills_silent_process(monkeypatch) -> None:
    run_proc = _HangingProcess([])

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        return run_proc

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect() -> list[dict[str, Any]]:
        client = OpenCodeRunner(config=OpenCodeRunConfig(command="opencode", timeout_sec=0.05))
        return [{"type": event.type, **event.data} async for event in client.stream("Ahoj")]

    events = asyncio.run(asyncio.wait_for(collect(), timeout=5))

    assert events == [{"type": "error", "message": "timeout po 0.05s"}]
    assert run_proc.returncode == -9


# ---------------------------------------------------------------------------
# Běžící nástroje (start z /api/event)
# ---------------------------------------------------------------------------


def _sse(event_type: str, call_id: str, *, session_id: str = "ses_1", **data: Any) -> str:
    event = {"type": event_type, "data": {"sessionID": session_id, "assistantMessageID": "msg_1", "id": call_id, **data}}
    return f"data: {json.dumps(event)}\n\n"


def _tool_start(call_id: str, command: str, **kwargs: Any) -> list[str]:
    return [
        _sse("session.tool.input.started", call_id, name="shell", **kwargs),
        _sse("session.tool.called", call_id, input={"command": command}, **kwargs),
    ]


def _tool_done(call_id: str, command: str) -> str:
    state = {"status": "completed", "input": {"command": command}, "output": "ok"}
    part = {"type": "tool", "id": call_id, "tool": "shell", "state": state}
    return json.dumps({"type": "tool_use", "sessionID": "ses_1", "part": part}) + "\n"


def _run_with_tool_events(
    monkeypatch, sse_lines: list[str] | None, *, before: list[str], after: list[str], extra_args: list[str] | None = None
) -> dict[str, Any]:
    """`opencode run` vypíše `before`, chvíli mlčí (běží nástroj), pak vypíše `after` a skončí."""
    step_start = {"type": "step_start", "sessionID": "ses_1", "part": {"type": "step-start"}}
    run_proc = _HangingProcess([json.dumps(step_start) + "\n", *before])
    watchers: list[_HangingProcess] = []
    commands: list[str] = []

    # Služba naběhne až po chvíli; do té doby se čtečka nesmí připojit (nastartovala by ji sama).
    statuses = iter(["stopped", "http://127.0.0.1:1"])

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        if " service status" in args[-1]:
            commands.append("status")
            return _StatusProcess(next(statuses))
        if " api " not in args[-1]:
            return run_proc
        commands.append(args[-1])
        if sse_lines is None:
            raise OSError("opencode api nejde spustit")
        watchers.append(_HangingProcess(sse_lines))
        return watchers[-1]

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("agentiscode.runners.opencode.kill_tree", lambda proc: proc.kill())
    monkeypatch.setattr("agentiscode.runners.opencode._TOOL_START_DELAY_SEC", 0.02)
    monkeypatch.setattr("agentiscode.runners.opencode._SERVICE_POLL_SEC", 0.01)

    async def collect() -> list[tuple[str, str]]:
        def finish_run() -> None:
            run_proc.stdout._buffer.extend("".join(after).encode())
            run_proc.end(0)

        asyncio.get_running_loop().call_later(0.15, finish_run)
        client = OpenCodeRunner(extra_args=extra_args or [], timeout_sec=2)
        parts = [e.data["part"] async for e in client.stream("Ahoj") if e.type == "part"]
        return [(p["id"], p["state"]["status"]) for p in parts if p["type"] == "tool"]

    tools = asyncio.run(asyncio.wait_for(collect(), timeout=5))
    return {"tools": tools, "watchers": watchers, "commands": commands}


@pytest.mark.tool_starts
def test_stream_reports_slow_tool_as_running_before_result(monkeypatch) -> None:
    sse = [
        ": heartbeat\n",
        "data: neplatny json\n",
        *_tool_start("call_other", "ls", session_id="ses_2"),
        *_tool_start("call_fast", "true"),
        *_tool_start("call_slow", "sleep 60"),
    ]
    result = _run_with_tool_events(
        monkeypatch, sse, before=[_tool_done("call_fast", "true")], after=[_tool_done("call_slow", "sleep 60")]
    )

    # Rychlý nástroj ani nástroj cizí session `running` nedostane.
    assert result["tools"] == [("call_fast", "completed"), ("call_slow", "running"), ("call_slow", "completed")]
    assert result["commands"] == [
        "status",
        "status",
        "exec opencode api GET '/api/event?types=session.tool.input.started&types=session.tool.called'",
    ]
    # Čtečka eventů nesmí přežít konec běhu.
    assert [w.returncode for w in result["watchers"]] == [-9]


@pytest.mark.tool_starts
def test_stream_opens_tool_events_before_first_run_output(monkeypatch) -> None:
    # Model může zavolat nástroj hned na začátku kroku; čekání na `step_start` by start propáslo.
    order: list[str] = []

    class _LoggedStream(_HangingStream):
        async def read(self, n: int = -1) -> bytes:
            await asyncio.sleep(0.02)
            order.append("run output")
            return await super().read(n)

    run_proc = _HangingProcess([])
    run_proc.stdout = _LoggedStream([_tool_done("call_1", "ls")])

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> Any:
        if " service status" in args[-1]:
            return _StatusProcess("http://127.0.0.1:1")
        if " api " in args[-1]:
            order.append("events")
            return _HangingProcess([])
        order.append("run")
        asyncio.get_running_loop().call_later(0.06, run_proc.end, 0)
        return run_proc

    monkeypatch.setattr("agentiscode.runners.opencode.asyncio.create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("agentiscode.runners.opencode.kill_tree", lambda proc: proc.kill())

    async def collect() -> None:
        async for _ in OpenCodeRunner().stream("Ahoj"):
            pass

    asyncio.run(asyncio.wait_for(collect(), timeout=5))
    assert order[:3] == ["run", "events", "run output"]


@pytest.mark.tool_starts
@pytest.mark.parametrize(("sse", "extra_args"), [(None, []), (_tool_start("call_1", "ls"), ["--standalone"])])
def test_stream_without_tool_events_still_reports_results(monkeypatch, sse, extra_args) -> None:
    result = _run_with_tool_events(
        monkeypatch, sse, before=[], after=[_tool_done("call_1", "ls")], extra_args=extra_args
    )
    assert result["tools"] == [("call_1", "completed")]
    assert result["watchers"] == []
