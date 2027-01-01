"""
Async wrapper around OpenCode v2 (`opencode run --format json`, prompt on stdin).

Spouští `opencode run` jako subprocess pro jedno zadání promptu (bez web REST
API) a čte streamovaný `--format json` výstup po řádcích. Každý řádek je jeden
JSON event ve tvaru::

    {"type": "text", "timestamp": 1779.., "sessionID": "ses_..", "part": {..}}
    {"type": "tool_use", "sessionID": "ses_..", "part": {"type": "tool", "partID": "prt_..", "id": "call_..", ..}}
    {"type": "step_finish", "sessionID": "ses_..", "part": {"type": "step-finish", "tokens": {..}, "cost": 0.4}}
    {"type": "error", "sessionID": "ses_..", "error": {..}}

Eventy se normalizují na ``OpenCodeEvent`` tak, aby šly zpracovat stejnou
session-loop logikou jako Claude Code:

  - session_start: {session_id}              (jakmile je znám sessionID)
  - part: {part}                             (libovolný OpenCode message Part)
  - background_wait: {jobs}                  (agent stojí, `run` čeká na úlohy na pozadí)
  - error: {message, error}
  - stderr: {line}
  - raw: {event}                             (nerozpoznaný řádek)

Prompt se posílá přes stdin, aby se nevešel jen do argv a aby OpenCode dostal
celé zadání přímo jako zprávu, ne jako přílohu.

Úlohy na pozadí: když agentovi skončí turn a v session ještě běží úloha na
pozadí (typicky dev server), ``opencode run`` vypíše ``background_wait`` a čeká,
až úloha skončí a agenta znovu probudí. Chybu turnu (např. vyčerpaný limit
předplatného) přitom vypíše až po doběhnutí všech úloh — u dev serveru tedy
nikdy a běh visí. Runner proto po ``background_wait`` stav session ověřuje přes
``opencode api``. Totéž kontroluje po závěrečném kroku, pokud klient neukončí
stream sám. Po selhání vydá ``error`` a ukončí ``opencode run``. Úspěch turnu
není konec běhu — i po něm čteme stream až do ukončení klienta.

Běžící nástroje: ``opencode run`` vypíše nástroj až po dokončení. Jeho start
(``session.tool.called``) proto čteme souběžně z ``opencode api GET /api/event``
a vydáváme jako ``part`` se ``state.status == "running"`` (viz ``_ToolStartWatcher``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import signal
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence

from agentiscode.procutil import IS_WINDOWS, command_argv, kill_tree, signal_group, spawn_kwargs
from agentiscode.stream_reader import unbounded_line_reader as _unbounded_line_reader

#: Jak často (s) při čekání na úlohy na pozadí ověřit stav turnu.
BACKGROUND_CHECK_INTERVAL_SEC = 30.0
#: Po závěrečném kroku má CLI obvykle už jen vypsat zbytek streamu a skončit.
_FINAL_STEP_GRACE_SEC = 0.5
#: Lhůta (s) na dotaz ``opencode api`` na stav session.
_SESSION_CHECK_TIMEOUT_SEC = 30.0
#: O kolik (s) pozdržet start nástroje. Rychlé nástroje tak přijdou rovnou dokončené
#: a text vypsaný před nástrojem stihne dorazit z druhého procesu dřív.
_TOOL_START_DELAY_SEC = 0.3
#: Jak často (s) se ptát, jestli už běží služba OpenCode.
_SERVICE_POLL_SEC = 0.5
_TOOL_START_EVENTS = ("session.tool.input.started", "session.tool.called")
#: Lhůta (s) mezi SIGTERM a SIGKILL při ukončování ``opencode run``.
_TERMINATE_GRACE_SEC = 5.0


def failed_turn_error(messages: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """Chyba posledního turnu, pokud session stojí po neúspěchu, jinak ``None``.

    ``messages`` jsou zprávy session od nejnovější (``GET /api/session/:id/message``).
    Session stojí, když je nejnovější zpráva ``idle``; jedno ukončení turnu může
    zapsat víc ``idle`` zpráv za sebou (např. ``failed`` a hned ``succeeded``),
    proto rozhoduje celá souvislá řada ``idle`` na začátku. Stejně jako
    ``opencode run`` bere za neúspěch každý výsledek jiný než ``succeeded``.
    """
    for message in messages:
        if not isinstance(message, dict) or message.get("type") != "idle":
            return None
        outcome = message.get("outcome")
        if outcome in (None, "succeeded"):
            continue
        error = message.get("error")
        if isinstance(error, dict) and error.get("message"):
            return error
        return {"type": "unknown", "message": f"Session {outcome}"}
    return None


def _server_args(extra_args: Sequence[str]) -> List[str]:
    """Volby ``--server`` / ``--standalone`` z ``extra_args``, ať ``opencode api`` míří na týž server."""
    picked: List[str] = []
    args = list(extra_args)
    for index, arg in enumerate(args):
        if arg == "--standalone" or arg.startswith("--server="):
            picked.append(arg)
        elif arg == "--server" and index + 1 < len(args):
            picked += [arg, args[index + 1]]
    return picked


# ---------------------------------------------------------------------------
# Eventy
# ---------------------------------------------------------------------------


@dataclass
class OpenCodeEvent:
    """Normalizovaná událost ze streamu `opencode run --format json`."""

    type: str
    data: Dict[str, Any] = field(default_factory=dict)
    raw: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Konfigurace
# ---------------------------------------------------------------------------


@dataclass
class OpenCodeRunConfig:
    command: str = "opencode"
    cwd: Optional[str] = None
    model: Optional[str] = None
    agent: Optional[str] = None
    # Provider-specific reasoning effort. `opencode run` nemá `--variant`;
    # varianta se připojuje k modelu ve tvaru ``provider/model#variant``.
    variant: Optional[str] = None
    resume_session_id: Optional[str] = None
    dangerously_skip_permissions: bool = True
    extra_args: Sequence[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 0.0  # 0 = bez limitu

    def build_args(self) -> List[str]:
        args: List[str] = ["run"]
        args += ["--format", "json"]
        if self.dangerously_skip_permissions:
            args.append("--auto")
        if self.resume_session_id:
            args += ["--session", self.resume_session_id]
        model = self.model
        if model and self.variant and "#" not in model:
            model = f"{model}#{self.variant}"
        if model:
            args += ["--model", model]
        if self.agent:
            args += ["--agent", self.agent]
        if self.extra_args:
            args += list(self.extra_args)
        return args


# ---------------------------------------------------------------------------
# Starty nástrojů
# ---------------------------------------------------------------------------


class _ToolStartWatcher:
    """Čte starty nástrojů jedné session ze streamu ``/api/event``.

    Stream se otevírá hned se startem ``opencode run``, tedy dřív, než známe id nové
    session: model umí zavolat nástroj pár ms po začátku kroku a pozdější připojení
    by start propáslo. Session se proto filtruje až při výdeji.

    Best-effort: když stream nejde otevřít nebo spadne, nástroje se jen ukážou až
    po dokončení. ``ensure_running`` se volá i na začátku každého kroku, takže se
    spadlý stream s dalším krokem obnoví.
    """

    def __init__(self, cfg: OpenCodeRunConfig, session_id: Callable[[], Optional[str]]) -> None:
        self._cfg = cfg
        self._session_id = session_id
        # `--standalone` má soukromý server, ke kterému se druhý klient nepřipojí.
        self._enabled = "--standalone" not in cfg.extra_args
        self._task: Optional["asyncio.Task[None]"] = None
        self._names: Dict[str, str] = {}
        self._finished: set[str] = set()
        self._started: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

    def ensure_running(self) -> None:
        if self._enabled and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._watch())

    def mark_finished(self, call_id: Any) -> None:
        if isinstance(call_id, str):
            self._finished.add(call_id)

    async def next_started(self) -> Dict[str, Any]:
        """Další nástroj, který běží déle než ``_TOOL_START_DELAY_SEC``."""
        while True:
            part = await self._started.get()
            # Stream nese eventy všech session na serveru.
            if part["sessionID"] == self._session_id() and not self.is_finished(part):
                return part

    def is_finished(self, part: Dict[str, Any]) -> bool:
        return part["id"] in self._finished

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _spawn(self, args: List[str]) -> Any:
        cfg = self._cfg
        return await asyncio.create_subprocess_exec(
            *command_argv(cfg.command, args),
            cwd=cfg.cwd,
            env={**os.environ, **cfg.env},
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            **spawn_kwargs(),
        )

    async def _wait_for_service(self) -> bool:
        """Počká, až službu nastartuje ``opencode run``.

        ``opencode api`` by ji spustil sám; dva souběžné starty se perou o port
        a prohrát může i ``run``, tedy celý běh agenta.
        """
        while True:
            proc = await self._spawn(["service", "status"])
            try:
                stdout, _ = await proc.communicate()
            finally:
                kill_tree(proc)  # no-op, pokud už skončil
            if proc.returncode != 0:
                return False
            if stdout.strip().startswith(b"http"):
                return True
            await asyncio.sleep(_SERVICE_POLL_SEC)

    async def _watch(self) -> None:
        cfg = self._cfg
        query = "&".join(f"types={name}" for name in _TOOL_START_EVENTS)
        server_args = _server_args(cfg.extra_args)
        try:
            if not server_args and not await self._wait_for_service():
                return
            proc = await self._spawn(["api", *server_args, "GET", f"/api/event?{query}"])
        except OSError:
            return
        try:
            read_line = _unbounded_line_reader(proc.stdout)
            while line := await read_line():
                self._on_line(line)
        finally:
            kill_tree(proc)
            await proc.wait()

    def _on_line(self, line: bytes) -> None:
        # SSE: `data: {...}`; ostatní řádky jsou heartbeat a oddělovače.
        if not line.startswith(b"data:"):
            return
        try:
            event = json.loads(line[len(b"data:") :])
        except ValueError:
            return
        data = event.get("data") if isinstance(event, dict) else None
        if not isinstance(data, dict):
            return
        call_id = data.get("id")
        if not isinstance(call_id, str) or not call_id:
            return
        if event.get("type") == "session.tool.input.started":
            if isinstance(data.get("name"), str):
                self._names[call_id] = data["name"]
        elif event.get("type") == "session.tool.called" and call_id in self._names:
            part = {
                "type": "tool",
                "id": call_id,
                "tool": self._names.pop(call_id),
                "sessionID": data.get("sessionID"),
                "messageID": data.get("assistantMessageID"),
                "state": {"status": "running", "input": data.get("input")},
            }
            asyncio.get_running_loop().call_later(_TOOL_START_DELAY_SEC, self._started.put_nowait, part)


# ---------------------------------------------------------------------------
# Klient
# ---------------------------------------------------------------------------


class OpenCodeRunner:
    """Tenký asynchronní wrapper na `opencode run`.

    Hlavní metoda ``stream(prompt)`` je async generátor, který emituje
    ``OpenCodeEvent`` objekty postupně, jak chodí ze stdoutu procesu.
    """

    def __init__(self, config: Optional[OpenCodeRunConfig] = None, **kwargs: Any) -> None:
        if config is None:
            config = OpenCodeRunConfig(**kwargs)
        self.config = config
        self.session_id: Optional[str] = None
        self.last_usage: Optional[Dict[str, Any]] = None
        self.last_cost_usd: Optional[float] = None
        self.last_error: Optional[Dict[str, Any]] = None
        # Návratový kód opencode posledního běhu (záporný = ukončen signálem).
        self.last_exit_code: Optional[int] = None

    @staticmethod
    def _failure_stderr_summary(stderr_lines: list[str], returncode: int) -> str:
        lines = [line.strip() for line in stderr_lines if line.strip()]
        if not lines:
            return ""

        for line in reversed(lines):
            if line not in {"--- Start ---", "--- End ---"}:
                return line
        return lines[-1]

    @staticmethod
    def _safe_command_display(command: str, args: Sequence[str]) -> str:
        display_args = [command, *args]
        if len(display_args) >= 2 and display_args[1] == "run":
            display_args.insert(2, "<stdin>")
        return shlex.join(display_args)

    @classmethod
    def _failure_message(
        cls,
        cfg: OpenCodeRunConfig,
        args: Sequence[str],
        *,
        returncode: int,
        stderr_lines: list[str],
        stdout_lines: list[str],
    ) -> str:
        message = f"opencode skončil s kódem {returncode}"
        stderr_summary = cls._failure_stderr_summary(stderr_lines, returncode)
        if stderr_summary:
            message = f"{message}: {stderr_summary}"

        details = [f"příkaz: {cls._safe_command_display(cfg.command, args)}"]
        if cfg.cwd:
            details.append(f"cwd: {cfg.cwd}")

        stderr_tail = [line for line in stderr_lines[-20:] if line.strip()]
        if stderr_tail:
            details.append("stderr (posledních 20 řádků):\n" + "\n".join(stderr_tail))

        stdout_tail = [line for line in stdout_lines[-20:] if line.strip()]
        if stdout_tail:
            details.append("stdout neparsované řádky (posledních 20):\n" + "\n".join(stdout_tail))

        if details:
            message = f"{message}\n\nDetaily:\n" + "\n".join(details)
        return message

    async def stream(
        self,
        prompt: str,
        *,
        on_proc_started: Optional[Callable[[asyncio.subprocess.Process], None]] = None,
    ) -> AsyncIterator[OpenCodeEvent]:
        cfg = self.config
        env = {**os.environ, **cfg.env}
        args = cfg.build_args()
        prompt_stdin = prompt.encode("utf-8")

        if not IS_WINDOWS and not shutil.which("bash"):
            yield OpenCodeEvent("error", {"message": "bash nenalezeno v PATH pro lokální spuštění opencode"})
            return

        run_started_ms = time.time_ns() // 1_000_000
        proc = await asyncio.create_subprocess_exec(
            *command_argv(cfg.command, args),
            cwd=cfg.cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **spawn_kwargs(),
        )

        if on_proc_started is not None:
            try:
                on_proc_started(proc)
            except Exception:
                pass

        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            proc.stdin.write(prompt_stdin)
            await proc.stdin.drain()
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                proc.stdin.close()

        stderr_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        stderr_lines: List[str] = []
        stdout_lines: List[str] = []

        async def _pump_stderr() -> None:
            assert proc.stderr is not None
            read_stderr_line = _unbounded_line_reader(proc.stderr)
            while True:
                line = await read_stderr_line()
                if not line:
                    await stderr_queue.put(None)
                    return
                await stderr_queue.put(line.decode("utf-8", errors="replace").rstrip("\n"))

        stderr_task = asyncio.create_task(_pump_stderr())

        async def _drain_stderr_nonblocking() -> List[OpenCodeEvent]:
            out: List[OpenCodeEvent] = []
            while True:
                try:
                    item = stderr_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return out
                if item is None:
                    return out
                if item.strip():
                    stderr_lines.append(item)
                    out.append(OpenCodeEvent("stderr", {"line": item}))

        produced_error = False
        loop = asyncio.get_running_loop()
        read_stdout_line = _unbounded_line_reader(proc.stdout)
        pending_read: Optional["asyncio.Future[bytes]"] = None
        # Kdy ověřit stav session po background_wait nebo posledním kroku.
        check_at: Optional[float] = None
        waiting_jobs: List[Any] = []
        kill_handle: Optional[asyncio.TimerHandle] = None
        tool_starts = _ToolStartWatcher(cfg, lambda: self.session_id)
        tool_starts.ensure_running()
        pending_start = asyncio.ensure_future(tool_starts.next_started())
        try:
            timeout = cfg.timeout_sec if cfg.timeout_sec and cfg.timeout_sec > 0 else None
            deadline = (loop.time() + timeout) if timeout else None

            while True:
                for ev in await _drain_stderr_nonblocking():
                    yield ev

                # Čtení řádku se při čekání na timeout/kontrolu nepřerušuje — rozečtený
                # řádek zůstane v `pending_read` pro další kolo.
                if pending_read is None:
                    pending_read = asyncio.ensure_future(read_stdout_line())
                wakeups = [at for at in (deadline, check_at) if at is not None]
                wait = max(min(wakeups) - loop.time(), 0.0) if wakeups else None
                done, _ = await asyncio.wait(
                    {pending_read, pending_start}, timeout=wait, return_when=asyncio.FIRST_COMPLETED
                )
                if pending_start in done:
                    part = pending_start.result()
                    pending_start = asyncio.ensure_future(tool_starts.next_started())
                    if not tool_starts.is_finished(part):
                        yield OpenCodeEvent("part", {"part": part}, session_id=self.session_id)
                    continue
                if not done:
                    now = loop.time()
                    if deadline is not None and now >= deadline:
                        proc.kill()
                        produced_error = True
                        yield OpenCodeEvent("error", {"message": f"timeout po {timeout}s"})
                        return
                    if check_at is not None and now >= check_at and self.session_id:
                        messages = await self._api_list(f"/api/session/{self.session_id}/message")
                        # Během dotazu se agent mohl znovu rozběhnout nebo CLI samo skončit.
                        if pending_read.done():
                            continue
                        if proc.returncode is not None:
                            check_at = None
                            continue
                        error = failed_turn_error(messages)
                        if error is None:
                            # CLI hlásí background_wait jen při změně počtu úloh.
                            # Po dalším turnu může pořád čekat na stejný počet.
                            if (
                                not waiting_jobs
                                and messages
                                and isinstance(messages[0], dict)
                                and messages[0].get("type") == "idle"
                                and messages[0].get("outcome") == "succeeded"
                            ):
                                jobs = await self._running_jobs(run_started_ms)
                                if jobs and not pending_read.done() and proc.returncode is None:
                                    waiting_jobs = jobs
                                    yield OpenCodeEvent("background_wait", {"jobs": jobs}, session_id=self.session_id)
                            # I po idle/succeeded může výsledek úlohy spustit další turn.
                            check_at = loop.time() + BACKGROUND_CHECK_INTERVAL_SEC
                            continue
                        check_at = None
                        produced_error = True
                        self.last_error = error
                        titles = ", ".join(
                            str(job.get("title") or job.get("id")) for job in waiting_jobs if isinstance(job, dict)
                        )
                        signal_group(proc, signal.SIGTERM)
                        kill_handle = loop.call_later(_TERMINATE_GRACE_SEC, kill_tree, proc)
                        yield OpenCodeEvent(
                            "stderr",
                            {
                                "line": "[agentiscode] turn agenta selhal, ukončuji opencode run"
                                + (f" ({titles})" if titles else "")
                            },
                            session_id=self.session_id,
                        )
                        yield OpenCodeEvent(
                            "error",
                            {"message": error.get("message") or "OpenCode selhal", "error": error},
                            session_id=self.session_id,
                        )
                    continue

                line_bytes = pending_read.result()
                pending_read = None
                if not line_bytes:
                    break
                if check_at is not None:
                    check_at = loop.time() + BACKGROUND_CHECK_INTERVAL_SEC

                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue

                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    stdout_lines.append(line)
                    yield OpenCodeEvent("raw", {"line": line})
                    continue

                for normalized in self._normalize(event):
                    if normalized.type == "error":
                        produced_error = True
                    elif normalized.type == "background_wait" and self.session_id and kill_handle is None:
                        waiting_jobs = normalized.data.get("jobs") or []
                        check_at = loop.time()
                    elif normalized.type == "part" and self.session_id and kill_handle is None:
                        waiting_jobs = []
                        part = normalized.data["part"]
                        if part.get("type") == "step-start":
                            tool_starts.ensure_running()
                        elif part.get("type") == "tool":
                            tool_starts.mark_finished(part.get("id"))
                        elif part.get("type") == "step-finish" and part.get("reason") == "stop":
                            check_at = loop.time() + _FINAL_STEP_GRACE_SEC
                    yield normalized
        finally:
            pending_start.cancel()
            await tool_starts.close()
            if pending_read is not None and not pending_read.done():
                pending_read.cancel()
                with contextlib.suppress(BaseException):
                    await pending_read
            try:
                await proc.wait()
            except Exception:
                pass
            if kill_handle is not None:
                kill_handle.cancel()
            with contextlib.suppress(BaseException):
                await stderr_task
            self.last_exit_code = proc.returncode

            tail: List[str] = []
            while not stderr_queue.empty():
                item = stderr_queue.get_nowait()
                if item:
                    stderr_lines.append(item)
                    tail.append(item)
            for line in tail:
                yield OpenCodeEvent("stderr", {"line": line})

            if proc.returncode and not produced_error:
                message = self._failure_message(
                    cfg,
                    args,
                    returncode=proc.returncode,
                    stderr_lines=stderr_lines,
                    stdout_lines=stdout_lines,
                )
                yield OpenCodeEvent(
                    "error",
                    {
                        "message": message,
                        "exit_code": proc.returncode,
                        "stderr": "\n".join(stderr_lines[-20:]),
                        "stdout": "\n".join(stdout_lines[-20:]),
                    },
                )

    async def _running_jobs(self, run_started_ms: int) -> List[Dict[str, Any]]:
        """Stejně jako opencode run nezahrnuj při --resume starší úlohy session."""
        jobs = await self._api_list(f"/api/experimental/job?sessionID={self.session_id}&descendants=true")
        running = []
        for job in jobs:
            if not isinstance(job, dict) or job.get("status") != "running":
                continue
            timing = job.get("time")
            started = timing.get("started") if isinstance(timing, dict) else None
            if isinstance(started, (int, float)) and started >= run_started_ms:
                running.append({key: job.get(key) for key in ("id", "kind", "title")})
        return running

    async def _api_list(self, path: str) -> List[Any]:
        """Při chybě API rozhodne až další kontrola."""
        cfg = self.config
        args = ["api", *_server_args(cfg.extra_args), "GET", path]
        try:
            proc = await asyncio.create_subprocess_exec(
                *command_argv(cfg.command, args),
                cwd=cfg.cwd,
                env={**os.environ, **cfg.env},
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                **spawn_kwargs(),
            )
        except OSError:
            return []
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=_SESSION_CHECK_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            return []
        finally:
            kill_tree(proc)  # no-op, pokud už skončil
        if proc.returncode != 0:
            return []
        try:
            payload = json.loads(stdout)
        except ValueError:
            return []
        messages = payload.get("data") if isinstance(payload, dict) else None
        return messages if isinstance(messages, list) else []

    # -- normalizace -------------------------------------------------------

    def _normalize(self, event: Dict[str, Any]) -> List[OpenCodeEvent]:
        out: List[OpenCodeEvent] = []
        if not isinstance(event, dict):
            return [OpenCodeEvent("raw", {"event": event})]

        session_id = event.get("sessionID")
        if not isinstance(session_id, str) or not session_id:
            session_id = None
        elif session_id != self.session_id:
            self.session_id = session_id
            out.append(OpenCodeEvent("session_start", {"session_id": session_id}, raw=event, session_id=session_id))

        part = event.get("part")
        if event.get("type") == "error":
            error = event.get("error")
            if not isinstance(error, dict):
                error = {"message": str(error or "OpenCode selhal")}
            message = error.get("message") or "OpenCode selhal"
            self.last_error = error
            out.append(OpenCodeEvent("error", {"message": message, "error": error}, raw=event, session_id=session_id))
        elif event.get("type") == "background_wait":
            jobs = event.get("jobs")
            out.append(
                OpenCodeEvent(
                    "background_wait",
                    {"jobs": jobs if isinstance(jobs, list) else []},
                    raw=event,
                    session_id=session_id,
                )
            )
        elif isinstance(part, dict):
            if part.get("type") == "step-finish":
                self._capture_usage(part)
            out.append(OpenCodeEvent("part", {"part": part}, raw=event, session_id=session_id))
        else:
            out.append(OpenCodeEvent("raw", {"event": event}, raw=event, session_id=session_id))
        return out

    def _capture_usage(self, part: Dict[str, Any]) -> None:
        tokens = part.get("tokens")
        if isinstance(tokens, dict):
            cache_value = tokens.get("cache")
            cache: Dict[str, Any] = cache_value if isinstance(cache_value, dict) else {}
            self.last_usage = {
                "input_tokens": int(tokens.get("input") or 0),
                "output_tokens": int(tokens.get("output") or 0),
                "reasoning_tokens": int(tokens.get("reasoning") or 0),
                "cache_read_input_tokens": int(cache.get("read") or 0),
                "cache_write_tokens": int(cache.get("write") or 0),
            }
        cost = part.get("cost")
        if isinstance(cost, (int, float)):
            self.last_cost_usd = float(cost)
