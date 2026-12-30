"""Asynchronní wrapper nad `codex exec --json` s promptem na stdin."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Sequence

from agentiscode.procutil import command_argv, kill_tree, spawn_kwargs
from agentiscode.stream_reader import unbounded_line_reader


@dataclass
class CodexEvent:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None


@dataclass
class CodexRunConfig:
    command: str = "codex"
    model: str | None = None
    effort: str | None = None
    cwd: str | None = None
    resume_session_id: str | None = None
    extra_args: Sequence[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 0.0

    def build_args(self) -> list[str]:
        args = ["exec", "--json", "--skip-git-repo-check"]
        if self.model:
            args += ["--model", self.model]
        if self.effort:
            args += ["--effort", self.effort]
        sandbox_flags = {"--sandbox", "--approve-for-me", "--dangerously-bypass-approvals-and-sandbox"}
        if not any(arg.startswith("-s") or arg.partition("=")[0] in sandbox_flags for arg in self.extra_args):
            args += ["--sandbox", "workspace-write"]
        args.extend(self.extra_args)
        # Některé volby (např. --sandbox) zná jen exec, ne resume.
        if self.resume_session_id:
            args += ["resume", self.resume_session_id]
        return [*args, "-"]


class CodexRunner:
    def __init__(self, config: CodexRunConfig | None = None, **kwargs: Any) -> None:
        self.config = config or CodexRunConfig(**kwargs)
        self._reset()

    def _reset(self) -> None:
        self.session_id: str | None = None
        self.last_usage: dict[str, int] | None = None
        self.last_cost_usd: float | None = None
        self.last_error: dict[str, Any] | None = None
        self.last_exit_code: int | None = None
        self._errors: set[str] = set()

    def _error(self, message: str, data: dict[str, Any] | None = None) -> CodexEvent:
        self._errors.add(message)
        self.last_error = {**(data or {}), "message": message}
        return CodexEvent("error", self.last_error, self.session_id)

    @staticmethod
    def _usage(usage: Any) -> dict[str, int]:
        if not isinstance(usage, dict):
            usage = {}

        def count(key: str) -> int:
            value = usage.get(key)
            return max(0, value) if isinstance(value, int) else 0

        cached = count("cached_input_tokens")
        # Codex zahrnuje cache do vstupu, telemetrie ji počítá samostatně.
        tokens = {
            "input_tokens": max(0, count("input_tokens") - cached),
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": count("cache_write_input_tokens"),
            "output_tokens": count("output_tokens"),
        }
        for key in ("reasoning_output_tokens", "reasoning_tokens"):
            if usage.get(key) is not None:
                tokens["reasoning_tokens"] = count(key)
                break
        return tokens

    def _normalize(self, event: Any) -> list[CodexEvent]:
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            return [CodexEvent("raw", {"event": event}, self.session_id)]
        thread_id = event.get("thread_id")
        if isinstance(thread_id, str) and thread_id:
            self.session_id = thread_id

        kind = event["type"]
        if kind == "turn.completed":
            self.last_usage = self._usage(event.get("usage"))
            event = {**event, "usage": self.last_usage}
        elif kind in ("error", "turn.failed"):
            error = event.get("error")
            detail = error.get("message") if isinstance(error, dict) else error
            message = str(event.get("message") or detail or "").strip() or "Codex selhal"
            if kind == "error" and message.startswith("Reconnecting"):
                return [CodexEvent("stderr", {"line": message}, self.session_id)]
            # Stejná chyba často přijde jako error a poté znovu v turn.failed.
            if message in self._errors:
                return []
            return [self._error(message, event)]
        return [CodexEvent(kind, event, self.session_id)]

    @staticmethod
    async def _send_prompt(stdin: asyncio.StreamWriter, prompt: str) -> None:
        try:
            stdin.write(prompt.encode("utf-8"))
            await stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # CLI skončilo dřív; důvod přijde na stderr nebo v JSON.
        finally:
            stdin.close()

    async def stream(
        self,
        prompt: str,
        *,
        on_proc_started: Callable[[asyncio.subprocess.Process], None] | None = None,
    ) -> AsyncIterator[CodexEvent]:
        self._reset()
        cfg = self.config
        try:
            proc = await asyncio.create_subprocess_exec(
                *command_argv(cfg.command, cfg.build_args()),
                cwd=cfg.cwd,
                env={**os.environ, **cfg.env},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs(),
            )
        except OSError as exc:
            yield self._error(f"Nelze spustit {cfg.command}: {exc}")
            return

        pending: dict[asyncio.Future[Any], str | None] = {}
        last_stderr = ""
        failure = ""
        try:
            if on_proc_started is not None:
                with contextlib.suppress(Exception):
                    on_proc_started(proc)

            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            # Velký prompt může zablokovat stdin, dokud nevyčteme oba výstupy.
            readers = {"stdout": unbounded_line_reader(proc.stdout), "stderr": unbounded_line_reader(proc.stderr)}
            for name, read in readers.items():
                pending[asyncio.ensure_future(read())] = name
            pending[asyncio.create_task(self._send_prompt(proc.stdin, prompt))] = None
            pending[asyncio.create_task(proc.wait())] = None
            loop = asyncio.get_running_loop()
            deadline = loop.time() + cfg.timeout_sec if cfg.timeout_sec > 0 else None
            while pending:
                remaining = deadline - loop.time() if deadline is not None else None
                done, _ = await asyncio.wait(pending, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
                if not done or (remaining is not None and remaining <= 0):
                    failure = f"timeout po {cfg.timeout_sec}s"
                    break
                for task in done:
                    source = pending.pop(task)
                    result = task.result()
                    if source is None or not result:
                        continue
                    pending[asyncio.ensure_future(readers[source]())] = source
                    line = result.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line.strip():
                        continue
                    if source == "stderr":
                        last_stderr = line
                        yield CodexEvent("stderr", {"line": line}, self.session_id)
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        yield CodexEvent("raw", {"line": line}, self.session_id)
                        continue
                    for native in self._normalize(event):
                        yield native
        finally:
            if proc.returncode is None:
                kill_tree(proc)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if proc.returncode is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=5)
            self.last_exit_code = proc.returncode

        if self.last_error is not None:
            return
        if not failure:
            if self.last_exit_code:
                failure = f"codex skončil s kódem {self.last_exit_code}"
            elif self.last_usage is None:
                failure = "codex skončil bez turn.completed"
            if failure and last_stderr:
                failure += f": {last_stderr}"
        if failure:
            yield self._error(failure, {"exit_code": self.last_exit_code})
