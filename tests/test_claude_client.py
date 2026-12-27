from __future__ import annotations

import asyncio
import json
from typing import Any

from agentiscode.runners.claude import ClaudeCodeClient, ClaudeRunConfig


class _FakeStdin:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.buffer.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class _FakeStream:
    def __init__(self, lines: list[str]) -> None:
        self._buffer = bytearray("".join(lines).encode("utf-8"))

    async def readline(self) -> bytes:
        if not self._buffer:
            return b""
        separator_at = self._buffer.find(b"\n")
        if separator_at < 0:
            line = bytes(self._buffer)
            self._buffer.clear()
            return line
        line = bytes(self._buffer[: separator_at + 1])
        del self._buffer[: separator_at + 1]
        return line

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


class _ReadOnlyChunkStream(_FakeStream):
    async def readline(self) -> bytes:
        raise ValueError("Separator is found, but chunk is longer than limit")


class _FakeProcess:
    def __init__(self, stdout_lines: list[str], stderr_lines: list[str], returncode: int) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _FakeStream(stdout_lines)
        self.stderr = _FakeStream(stderr_lines)
        self.returncode = returncode

    async def wait(self) -> int:
        return self.returncode


class _HangingStdout:
    """stdout, který vydá jeden řádek a pak už nikdy neuzavře (žádné EOF)."""

    def __init__(self, line: str) -> None:
        self._line = line.encode("utf-8")
        self._emitted = False

    async def read(self, n: int = -1) -> bytes:
        if not self._emitted:
            self._emitted = True
            return self._line
        await asyncio.Event().wait()  # blokuje navždy
        return b""  # pragma: no cover


class _HangingProcess:
    """claude, který po `result` eventu nevyskočí a drží otevřený stdout."""

    def __init__(self, stdout_line: str) -> None:
        self.stdin = _FakeStdin()
        self.stdout = _HangingStdout(stdout_line)
        self.stderr = _FakeStream([])
        self.returncode: int | None = None
        self.pid = 999_999
        self.killed = asyncio.Event()

    async def wait(self) -> int:
        await self.killed.wait()
        if self.returncode is None:
            self.returncode = -9
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9
        self.killed.set()


def _raise_process_lookup(_pid: int) -> int:
    raise ProcessLookupError


def test_build_args_includes_dangerous_permissions_for_root(monkeypatch) -> None:
    monkeypatch.setattr("agentiscode.runners.claude.os.geteuid", lambda: 0)

    args = ClaudeRunConfig(dangerously_skip_permissions=True).build_args()

    assert "--dangerously-skip-permissions" in args


def test_stream_includes_stderr_in_nonzero_exit_error(monkeypatch) -> None:
    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(stdout_lines=[], stderr_lines=["root failure\n"], returncode=1)

    monkeypatch.setattr("agentiscode.runners.claude.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude"))
        return [{"type": event.type, **event.data} async for event in client.stream("Ahoj")]

    events = asyncio.run(collect_events())

    assert events[0] == {"type": "stderr", "line": "root failure"}
    assert events[1]["type"] == "error"
    assert events[1]["exit_code"] == 1
    assert events[1]["stderr"] == "root failure"
    assert events[1]["message"] == "claude skončil s kódem 1: root failure"


def test_stream_execs_local_claude_directly(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured["args"] = args
        captured["cwd"] = kwargs["cwd"]
        return _FakeProcess(stdout_lines=[], stderr_lines=[], returncode=0)

    monkeypatch.setattr("agentiscode.runners.claude.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = ClaudeCodeClient(config=ClaudeRunConfig(command="claude", cwd="/work/project", model="haiku"))
        return [{"type": event.type, **event.data} async for event in client.stream("Ahoj")]

    events = asyncio.run(collect_events())

    assert events == []
    assert captured["args"][:2] == ("bash", "-c")
    assert captured["args"][2].startswith("exec claude --print - --output-format stream-json")
    assert "--model haiku" in captured["args"][2]
    assert captured["cwd"] == "/work/project"


def test_stream_failure_message_uses_last_stderr_line(monkeypatch) -> None:
    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        return _FakeProcess(
            stdout_lines=[],
            stderr_lines=["warning: something\n", "claude: unknown option '--bad'\n"],
            returncode=2,
        )

    monkeypatch.setattr("agentiscode.runners.claude.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude"))
        return [{"type": event.type, **event.data} async for event in client.stream("Ahoj")]

    events = asyncio.run(collect_events())

    assert events[-1]["type"] == "error"
    assert events[-1]["exit_code"] == 2
    assert events[-1]["stderr"] == "warning: something\nclaude: unknown option '--bad'"
    assert events[-1]["message"] == "claude skončil s kódem 2: claude: unknown option '--bad'"


def test_stream_handles_stdout_line_longer_than_asyncio_readline_limit(monkeypatch) -> None:
    long_text = "x" * (70 * 1024)
    long_event = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": long_text}]}})

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        proc = _FakeProcess(stdout_lines=[], stderr_lines=[], returncode=0)
        proc.stdout = _ReadOnlyChunkStream([f"{long_event}\n"])
        return proc

    monkeypatch.setattr("agentiscode.runners.claude.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[dict[str, Any]]:
        client = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude"))
        return [{"type": event.type, **event.data} async for event in client.stream("Ahoj")]

    events = asyncio.run(collect_events())

    assert events[0] == {"type": "text", "text": long_text}
    assert events[1]["type"] == "assistant_message"


def test_result_usage_keeps_cache_creation_tokens() -> None:
    client = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude"))

    events = client._normalize(
        {
            "type": "result",
            "session_id": "sess-usage",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 20,
                "cache_creation_input_tokens": 30,
                "output_tokens": 40,
            },
        }
    )

    assert client.last_usage == {
        "input_tokens": 10,
        "cache_read_input_tokens": 20,
        "cache_creation_input_tokens": 30,
        "cache_write_tokens": 0,
        "output_tokens": 40,
    }
    assert events[0].data["usage"] == client.last_usage


def test_normalize_emits_session_start_for_claude_p_mode_event() -> None:
    # claude-p neposílá `system/init`; úvodní událost je `mode` se session id v
    # camelCase `sessionId`. Z ní musí vzniknout `session_start`, jinak telemetrie
    # nikdy nenaváže run na session a do Agentisu se nic neuloží.
    client = ClaudeCodeClient(config=ClaudeRunConfig(command="claude-p"))

    events = client._normalize({"type": "mode", "mode": "normal", "sessionId": "sess-cp"})

    assert len(events) == 1
    assert events[0].type == "session_start"
    assert events[0].data["session_id"] == "sess-cp"
    assert client.session_id == "sess-cp"

    # Další event se session id už `session_start` nezopakuje.
    again = client._normalize(
        {"type": "permission-mode", "permissionMode": "bypassPermissions", "sessionId": "sess-cp"}
    )
    assert all(e.type != "session_start" for e in again)


def test_normalize_session_start_emitted_once_for_standard_claude() -> None:
    # U `claude` (system/init) se chování nemění a `session_start` padne jen jednou.
    client = ClaudeCodeClient(config=ClaudeRunConfig(command="claude"))

    init = client._normalize({"type": "system", "subtype": "init", "session_id": "sess-cc", "model": "claude-x"})
    assert [e.type for e in init] == ["session_start"]

    follow = client._normalize(
        {
            "type": "assistant",
            "session_id": "sess-cc",
            "message": {"id": "m1", "content": [{"type": "text", "text": "hi"}]},
        }
    )
    assert all(e.type != "session_start" for e in follow)


def test_stream_stops_and_kills_when_process_hangs_after_result(monkeypatch) -> None:
    # Po `result` claude občas neuzavře stdout ani sám neskončí. Stream se na to
    # nesmí zaseknout — musí doběhnout (a viset zůstavší proces ukončit), jinak
    # se výsledek nikdy nezapíše do Agentisu.
    monkeypatch.setattr("agentiscode.runners.claude._PROC_EXIT_GRACE_SEC", 0.05)
    # Lokální mód killuje process group; v testu vynutíme bezpečný fallback na proc.kill().
    monkeypatch.setattr("agentiscode.runners.claude.os.getpgid", _raise_process_lookup)

    result_line = json.dumps({"type": "result", "session_id": "s1", "result": "hotovo", "usage": {}}) + "\n"
    proc = _HangingProcess(result_line)

    async def fake_create_subprocess_exec(*args: Any, **kwargs: Any) -> _HangingProcess:
        return proc

    monkeypatch.setattr("agentiscode.runners.claude.asyncio.create_subprocess_exec", fake_create_subprocess_exec)

    async def collect_events() -> list[str]:
        client = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude"))
        return [event.type async for event in client.stream("Ahoj")]

    types = asyncio.run(asyncio.wait_for(collect_events(), timeout=5.0))

    assert "result" in types
    assert proc.killed.is_set()


class _OpenStdout(_FakeStream):
    """stdout, který po vydání všech řádků zůstane otevřený."""

    async def read(self, n: int = -1) -> bytes:
        if self._buffer:
            return await super().read(n)
        await asyncio.Event().wait()
        return b""  # pragma: no cover


def _turn(text: str, **result: Any) -> list[dict[str, Any]]:
    return [
        {"type": "system", "subtype": "init", "session_id": "s1", "model": "m"},
        {"type": "assistant", "session_id": "s1", "message": {"id": text, "content": [{"type": "text", "text": text}]}},
        {
            "type": "result",
            "session_id": "s1",
            "result": text,
            "num_turns": 1,
            "usage": {"input_tokens": 2, "output_tokens": 5},
            **result,
        },
    ]


def _tasks(*ids: str) -> dict[str, Any]:
    return {"type": "system", "subtype": "background_tasks_changed", "tasks": [{"task_id": i} for i in ids]}


def _collect(monkeypatch, events: list[dict[str, Any]], *, returncode: int | None = 0, timeout_sec: float = 0.0):
    lines = [json.dumps(event) + "\n" for event in events]
    if returncode is None:
        proc: Any = _HangingProcess("")
        proc.stdout = _OpenStdout(lines)
    else:
        proc = _FakeProcess(lines, [], returncode)
    monkeypatch.setattr("agentiscode.runners.claude._PROC_EXIT_GRACE_SEC", 0.05)
    monkeypatch.setattr("agentiscode.runners.claude.os.getpgid", _raise_process_lookup)

    async def fake_exec(*args: Any, **kwargs: Any) -> Any:
        return proc

    monkeypatch.setattr("agentiscode.runners.claude.asyncio.create_subprocess_exec", fake_exec)
    client = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude", timeout_sec=timeout_sec))

    async def run() -> list[Any]:
        return [event async for event in client.stream("Ahoj")]

    return client, asyncio.run(asyncio.wait_for(run(), timeout=5.0))


def test_stream_waits_for_background_task_and_returns_last_result(monkeypatch) -> None:
    client, events = _collect(
        monkeypatch,
        [_tasks("t1"), *_turn("Čekám", total_cost_usd=0.1), _tasks(), *_turn("Hotovo", total_cost_usd=0.3)],
    )

    assert [e.type for e in events].count("session_start") == 1
    assert [e.data["text"] for e in events if e.type == "text"] == ["Čekám", "Hotovo"]
    results = [e.data for e in events if e.type == "result"]
    assert len(results) == 1
    assert results[0]["summary"] == "Hotovo"
    assert results[0]["cost_usd"] == 0.3
    assert results[0]["num_turns"] == 2
    assert results[0]["usage"]["output_tokens"] == 10
    assert client.last_usage == results[0]["usage"]


def test_stream_does_not_cut_off_waiting_after_exit_grace(monkeypatch) -> None:
    # Úloha na pozadí běží déle než _PROC_EXIT_GRACE_SEC → ukončí to až --timeout.
    _, events = _collect(monkeypatch, [_tasks("t1"), *_turn("Čekám")], returncode=None, timeout_sec=0.3)

    assert events[-1].type == "error"
    assert "timeout" in events[-1].data["message"]
    assert all(e.type != "result" for e in events)


def test_stream_returns_result_when_claude_stops_waiting(monkeypatch) -> None:
    _, events = _collect(monkeypatch, [_tasks("t1"), *_turn("Čekám")])

    assert [e.data["summary"] for e in events if e.type == "result"] == ["Čekám"]


def test_stream_does_not_wait_for_background_task_after_error(monkeypatch) -> None:
    _, events = _collect(monkeypatch, [_tasks("t1"), *_turn("limit", is_error=True)], returncode=None)

    assert events[-1].type == "result"
    assert events[-1].data["is_error"] is True


def test_stream_reports_crash_in_follow_up_turn(monkeypatch) -> None:
    follow_up = _turn("Pokračuji")[:-1]
    _, events = _collect(monkeypatch, [_tasks("t1"), *_turn("Čekám"), _tasks(), *follow_up], returncode=1)

    assert all(e.type != "result" for e in events)
    assert events[-1].type == "error"
