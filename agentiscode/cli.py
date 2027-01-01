"""``agentiscode`` — commandline wrapper nad OpenCode, Codexem a Claude Code.

Jeden vstupní bod, který podle ``--adapter`` spustí ``opencode run``, ``codex exec`` nebo
``claude``, nakonfiguruje je z ``--model`` / ``--effort`` a sjednotí jejich
výstup (viz :mod:`agentiscode.core`).

Použití::

    agentiscode --adapter opencode --model openai/gpt-5 --effort high "udelej X"
    agentiscode --adapter codex --effort high "udelej X"
    agentiscode --adapter cloud --model claude-opus-4-8 "udelej X"
    echo "dlouhy prompt" | agentiscode --adapter claude --json

Bez ``--json`` jde odpověď agenta na stdout a aktivita (nástroje, reasoning,
souhrn) na stderr — klasický unixový tvar, kde stdout je výsledek. S ``--json``
jde na stdout postupně proud JSON řádků (JSON Lines) ve sjednoceném formátu.

Volitelně lze běh napojit na Agentis jako telemetrii — ``--task-id`` k tasku
založí run a průběžně do něj posílá aktivitu agenta (viz
:mod:`agentiscode.telemetry`)::

    agentiscode --adapter claude --task-id <TASK_ID> \\
        --agentis-api https://agentis.example/api --agentis-token TOKEN --agentis-service-token SERVICE_TOKEN "udelej X"
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import shlex
import signal
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agentiscode.core import AgentConfig, AgentEvent, AgentWrapper, normalize_adapter
from agentiscode.output_schema import OutputSchema, OutputSchemaError
from agentiscode.procutil import kill_tree, signal_group
from agentiscode.proctree import become_subreaper, die_with_parent, reap_orphans, terminate_descendants
from agentiscode.telemetry import AgentisTelemetry

#: Exit kód, když odpověď agenta neodpovídá ``--output-schema`` ani po opravách.
EXIT_SCHEMA_INVALID = 3
#: Exit kód, když běh zastavil vyčerpaný limit předplatného Claude.
EXIT_RATE_LIMITED = 4

# Rezerva po čase obnovy limitu, než se task v Agentisu znovu spustí.
_RATE_LIMIT_RESCHEDULE_DELAY = timedelta(minutes=1)

#: Jak často nejvýš se posílá aktivita do Agentisu (s); přebije ``AGENTISCODE_PUSH_INTERVAL``.
_TELEMETRY_PUSH_INTERVAL_SEC = 1.0

# Ukončení signálem se musí vejít do lhůty volajícího (agentis-workflow dává
# kroku 5 s mezi SIGTERM a SIGKILL): agent dostane SIGTERM a tuto lhůtu na úklid,
# pak SIGKILL; potom stejně tak zbylí potomci (procesy z Bash toolu, které
# běží ve vlastních sessions a killpg agenta je nezasáhne).
_AGENT_TERM_GRACE_SEC = 2.0
_DESCENDANTS_TERM_GRACE_SEC = 2.0


# ---------------------------------------------------------------------------
# Renderery
# ---------------------------------------------------------------------------


class JsonRenderer:
    """Vypíše každý sjednocený event jako jeden JSON řádek (JSON Lines) na stdout."""

    def handle(self, event: AgentEvent) -> None:
        sys.stdout.write(json.dumps(event.to_payload(), ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def finish(self) -> None:
        return None


class TextRenderer:
    """Lidsky čitelný výstup: odpověď agenta na stdout, aktivita na stderr."""

    def __init__(self) -> None:
        self._tool_names: Dict[str, str] = {}
        self._wrote_text = False
        self._rate_limit_reported = False

    def handle(self, event: AgentEvent) -> None:
        handler = getattr(self, f"_on_{event.type}", None)
        if handler is not None:
            handler(event.data)

    def finish(self) -> None:
        if self._wrote_text:
            sys.stdout.write("\n")
            sys.stdout.flush()

    # -- jednotlivé typy ---------------------------------------------------

    def _on_session(self, data: Dict[str, Any]) -> None:
        parts = [str(data.get("adapter") or "agent")]
        if data.get("model"):
            parts.append(f"model={data['model']}")
        if data.get("session_id"):
            parts.append(f"session={data['session_id']}")
        self._stderr(f"⏺ {'  '.join(parts)}", dim=True)

    def _on_text(self, data: Dict[str, Any]) -> None:
        text = data.get("text") or ""
        if not text:
            return
        if data.get("parent_tool_use_id"):
            # Text subagenta není odpověď agenta.
            self._stderr(f"  {text}", dim=True)
            return
        sys.stdout.write(text)
        if data.get("phase") == "commentary":
            sys.stdout.write("\n")
        sys.stdout.flush()
        self._wrote_text = True

    def _on_reasoning(self, data: Dict[str, Any]) -> None:
        text = (data.get("text") or "").strip()
        if text:
            self._stderr(f"  💭 {text}", dim=True)

    def _on_tool(self, data: Dict[str, Any]) -> None:
        call_id = data.get("id")
        status = data.get("status")
        if status == "running":
            name = data.get("name") or "tool"
            if isinstance(call_id, str):
                self._tool_names[call_id] = name
            title = data.get("title") or name
            label = f"{name}({title})" if title and title != name else name
            self._stderr(f"  ⚙ {label}")
        elif status == "error":
            name = self._tool_names.get(call_id, "tool") if isinstance(call_id, str) else "tool"
            err = (data.get("error") or data.get("output") or "").strip()
            self._stderr(f"  ✗ {name}: {err.splitlines()[0] if err else 'chyba'}")

    def _on_background_wait(self, data: Dict[str, Any]) -> None:
        if data["jobs"]:
            self._stderr("⏳ Čeká na úlohy na pozadí: " + ", ".join(job["title"] for job in data["jobs"]))

    def _on_result(self, data: Dict[str, Any]) -> None:
        usage = data.get("usage") or {}
        bits = []
        if usage:
            inp = usage.get("input_tokens")
            out = usage.get("output_tokens")
            if inp is not None or out is not None:
                bits.append(f"tokens in={inp or 0} out={out or 0}")
        cost = data.get("cost_usd")
        if isinstance(cost, (int, float)):
            bits.append(f"cost=${cost:.4f}")
        suffix = ("  " + "  ".join(bits)) if bits else ""
        state = "error" if data.get("is_error") else "done"
        self._stderr(f"⏺ {state}{suffix}", dim=True)

    def _on_error(self, data: Dict[str, Any]) -> None:
        self._stderr(f"✗ {data.get('message') or 'chyba'}")

    def _on_rate_limit(self, data: Dict[str, Any]) -> None:
        if data.get("status") != "rejected" or self._rate_limit_reported:
            return
        self._rate_limit_reported = True
        resets_at = data.get("resets_at")
        when = f", obnova {datetime.fromtimestamp(resets_at).isoformat(sep=' ', timespec='minutes')}" if resets_at else ""
        self._stderr(f"✗ vyčerpaný limit Claude ({data.get('rate_limit_type') or 'neznámý'}){when}")

    def _on_stderr(self, data: Dict[str, Any]) -> None:
        line = (data.get("line") or "").rstrip()
        if line:
            self._stderr(f"  {line}", dim=True)

    @staticmethod
    def _stderr(text: str, *, dim: bool = False) -> None:
        if dim and sys.stderr.isatty():
            text = f"\033[2m{text}\033[0m"
        sys.stderr.write(text + "\n")
        sys.stderr.flush()


class OutputRecorder:
    """Zapisuje finální odpověď agenta a session id do souborů (workflow outputs).

    ``--session-output`` se zapíše hned, jakmile je session id známé;
    ``--final-output`` až po skončení běhu. Finální text se skládá stejně jako
    v telemetrii: poslední souvislý blok ``text`` eventů (přerušený nástrojem
    nebo reasoningem se začíná skládat znovu). S ``--output-schema`` ho nahradí
    zvalidovaný JSON (:meth:`set_final`), nevalidní odpověď se nezapíše vůbec.
    """

    def __init__(self, final_path: Optional[str] = None, session_path: Optional[str] = None) -> None:
        self._final_path = final_path
        self._session_path = session_path
        self._session_written = False
        self._final_chunks: list[str] = []
        self._final_open = False
        self._final_override: Optional[str] = None
        self._final_discarded = False

    def final_text(self) -> str:
        return "".join(self._final_chunks).strip()

    def set_final(self, text: str) -> None:
        self._final_override = text

    def reset_final(self) -> None:
        """Zahodí složenou odpověď před dalším (opravným) turnem."""
        self._final_chunks.clear()
        self._final_open = False
        self._final_override = None

    def discard_final(self) -> None:
        self._final_discarded = True

    def handle(self, event: AgentEvent) -> None:
        if event.data.get("parent_tool_use_id"):
            # Subagent do finální odpovědi hlavního agenta nepatří.
            return
        if event.type == "text" and event.data.get("phase") != "commentary":
            text = event.data.get("text")
            if isinstance(text, str) and text:
                if not self._final_open:
                    self._final_chunks.clear()
                self._final_chunks.append(text)
                self._final_open = True
        elif event.type in {"reasoning", "tool", "step"}:
            self._final_open = False

        if not self._session_written and event.type in {"session", "result"}:
            session_id = event.data.get("session_id")
            if isinstance(session_id, str) and session_id and self._session_path:
                self._write(self._session_path, session_id + "\n")
                self._session_written = True

    def finish(self) -> None:
        if self._final_path and not self._final_discarded:
            final = self._final_override if self._final_override is not None else self.final_text()
            self._write(self._final_path, final + "\n")

    @staticmethod
    def _write(path: str, content: str) -> None:
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            sys.stderr.write(f"[agentiscode] nelze zapsat output {path}: {exc}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentiscode",
        description="Sjednocený commandline wrapper nad OpenCode, Codexem a Claude Code.",
    )
    parser.add_argument(
        "--adapter",
        "-a",
        required=True,
        metavar="NAME",
        help="Agent runtime: opencode | codex | claude | claude-p (aliasy: cloud, claudecode, oc, cp).",
    )
    parser.add_argument("--model", "-m", help="Model předaný agentovi.")
    parser.add_argument("--effort", "-e", help="Reasoning effort (Claude a Codex: --effort, OpenCode: model#variant).")
    parser.add_argument("--agent", help="Pojmenovaný agent / mode CLI (u Codexu pouze pro telemetrii).")
    parser.add_argument("--cwd", help="Pracovní adresář (default: aktuální).")
    parser.add_argument("--resume", metavar="SESSION_ID", help="Naváže na existující session.")
    parser.add_argument("--timeout", type=float, default=0.0, help="Časový limit běhu v sekundách (0 = bez limitu).")
    parser.add_argument("--json", action="store_true", help="Streamuj sjednocené eventy jako JSON Lines na stdout.")
    parser.add_argument(
        "--die-with-parent",
        action="store_true",
        default=os.environ.get("AGENTISCODE_DIE_WITH_PARENT", "").strip().lower() in {"1", "true", "yes", "on"},
        help="Linux: po smrti rodičovského procesu (i SIGKILL) se ukonči jako po SIGTERM (default: $AGENTISCODE_DIE_WITH_PARENT).",
    )
    parser.add_argument(
        "--permission-mode",
        metavar="MODE",
        help="Claude: --permission-mode (místo výchozího --dangerously-skip-permissions).",
    )
    parser.add_argument(
        "--disallowed-tools",
        metavar="LIST",
        help="Claude: nástroje zakázané navíc k AskUserQuestion (oddělené čárkou).",
    )
    parser.add_argument(
        "--extra-args-json",
        metavar="JSON",
        type=_parse_json_args,
        default=[],
        help='Další argumenty předané přímo runtime CLI jako JSON pole řetězců, např. \'["--json-schema", "{...}"]\'.',
    )
    parser.add_argument(
        "--task-id",
        metavar="TASK_ID",
        help="Agentis task id — založí k němu run a průběžně do něj posílá aktivitu (telemetrie).",
    )
    parser.add_argument(
        "--project-id",
        metavar="PROJECT_ID",
        default=os.environ.get("AGENTIS_PROJECT_ID"),
        help="Agentis project id přidané do promptu (default: $AGENTIS_PROJECT_ID).",
    )
    parser.add_argument(
        "--run-id",
        metavar="RUN_ID",
        help="Existující Agentis run id — telemetry se zapíše do něj místo založení nového runu.",
    )
    parser.add_argument(
        "--task-status",
        type=int,
        metavar="STATUS_ID",
        help="Stav tasku nastavený při finálním task.add_agent_comment (jen s --last-message-to-comment).",
    )
    parser.add_argument(
        "--last-message-to-comment",
        action="store_true",
        help="Po skončení běhu pošli poslední odpověď agenta jako primary komentář do Agentisu.",
    )
    parser.add_argument(
        "--primary-session",
        type=_parse_bool,
        default=True,
        metavar="BOOL",
        help="Označ agent session jako primární v Agentisu (true/false, default: true).",
    )
    parser.add_argument(
        "--session-title",
        metavar="TITLE",
        help="Titulek session zobrazený v Agentisu (např. jméno subagenta workflow).",
    )
    parser.add_argument(
        "--parent-session-id",
        metavar="SESSION_ID",
        help="Session, pod kterou tato session v Agentisu patří (např. session orchestrátoru, který agenta spustil).",
    )
    parser.add_argument(
        "--agentis-api",
        metavar="URL",
        default=os.environ.get("AGENTIS_ENDPOINT"),
        help="Agentis JSON-RPC endpoint (default: $AGENTIS_ENDPOINT). Nutné s --task-id.",
    )
    parser.add_argument(
        "--final-output",
        metavar="PATH",
        help="Po skončení běhu ulož finální odpověď agenta do souboru.",
    )
    parser.add_argument(
        "--output-schema",
        metavar="PATH",
        help="JSON Schema finální odpovědi. Claude a Codex ho dostanou nativně, OpenCode v promptu; "
        "odpověď se validuje a při chybě se agent přes --resume požádá o opravu. --final-output pak obsahuje "
        f"zvalidovaný JSON; když oprava nepomůže, skončí kódem {EXIT_SCHEMA_INVALID}.",
    )
    parser.add_argument(
        "--schema-retries",
        type=int,
        default=2,
        metavar="N",
        help="Kolikrát agenta požádat o opravu odpovědi, která neodpovídá --output-schema (default: 2).",
    )
    parser.add_argument(
        "--session-output",
        metavar="PATH",
        help="Ulož agent session id do souboru, jakmile je známé.",
    )
    parser.add_argument(
        "--agentis-timezone",
        metavar="TZ",
        default=os.environ.get("AGENTIS_TIMEZONE"),
        help="Časová zóna Agentis serveru pro scheduled start tasku po vyčerpání limitu "
        "(default: $AGENTIS_TIMEZONE, jinak lokální zóna).",
    )
    parser.add_argument(
        "--agentis-token",
        metavar="TOKEN",
        default=os.environ.get("AGENTIS_API_TOKEN") or os.environ.get("AGENTIS_TOKEN"),
        help="Agentis user/API auth token (default: $AGENTIS_API_TOKEN, fallback $AGENTIS_TOKEN).",
    )
    parser.add_argument(
        "--agentis-service-token",
        metavar="TOKEN",
        default=os.environ.get("AGENTIS_SERVICE_TOKEN"),
        help="Agentis service token for runtime callbacks (default: $AGENTIS_SERVICE_TOKEN).",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Zadání pro agenta. Když chybí, načte se ze stdin.",
    )
    return parser


def _read_prompt(parts: Sequence[str]) -> str:
    if parts:
        return " ".join(parts).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    return ""


def _append_context_ids(prompt: str, task_id: Optional[str], project_id: Optional[str]) -> str:
    tags = []
    if task_id:
        tags.append(f"<agentis_task_id>{task_id}</agentis_task_id>")
    if project_id:
        tags.append(f"<agentis_project_id>{project_id}</agentis_project_id>")
    if not tags:
        return prompt
    return f"{prompt.rstrip()}\n\n" + "\n".join(tags)


def _parse_json_args(value: str) -> list[str]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"neplatný JSON: {exc}") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise argparse.ArgumentTypeError("očekávám JSON pole řetězců")
    return parsed


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected true/false")


def _command_display(argv: Sequence[str], *, executable: str = "agentiscode") -> str:
    sensitive_options = {"--agentis-token", "--agentis-service-token"}
    display_args = [executable]
    redact_next = False
    for arg in argv:
        if redact_next:
            display_args.append("REDACTED")
            redact_next = False
            continue
        option, separator, _value = arg.partition("=")
        if option in sensitive_options:
            display_args.append(f"{option}=REDACTED" if separator else option)
            redact_next = not separator
            continue
        display_args.append(arg)
    return shlex.join(display_args)


async def _run(
    config: AgentConfig,
    prompt: str,
    json_mode: bool,
    telemetry: Optional[AgentisTelemetry] = None,
    recorder: Optional[OutputRecorder] = None,
    schema: Optional[OutputSchema] = None,
    agentis_timezone: Optional[ZoneInfo] = None,
) -> int:
    renderer: Any = JsonRenderer() if json_mode else TextRenderer()

    proc_holder: Dict[str, Any] = {}
    terminating_signal: Dict[str, int] = {}
    task = asyncio.current_task()

    def _on_proc(proc: asyncio.subprocess.Process) -> None:
        proc_holder["proc"] = proc

    loop = asyncio.get_running_loop()

    def _terminate(signum: int) -> None:
        proc = proc_holder.get("proc")
        if terminating_signal:
            # Opakovaný signál: nečekáme na lhůtu.
            _kill(proc)
            return
        terminating_signal["signum"] = signum
        # Nejdřív SIGTERM, ať agent stihne uklidit své potomky; po lhůtě tvrdě.
        _signal_group(proc, signal.SIGTERM)
        loop.call_later(_AGENT_TERM_GRACE_SEC, _kill, proc)
        if task is not None:
            task.cancel()

    # Osiřelí potomci agenta (Bash tool má vlastní session) přejdou pod nás,
    # takže je po smrti agenta pořád najdeme a ukončíme.
    # Ty, kteří skončí už za běhu, musíme sklízet sami, jinak se hromadí jako zombie.
    reaper = asyncio.create_task(reap_orphans()) if become_subreaper() else None
    installed_handlers: list[int] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signum, _terminate, signum)
            installed_handlers.append(signum)

    if telemetry is not None:
        telemetry.start()

    exit_code = 0
    attempt = 0
    result: Dict[str, Any] = {}
    try:
        while True:
            wrapper = AgentWrapper(config)
            result = {}
            async for event in wrapper.stream(prompt, on_proc_started=_on_proc):
                if event.type == "error":
                    exit_code = 1
                elif event.type == "result":
                    result = event.data
                    if event.data.get("is_error"):
                        exit_code = 1
                renderer.handle(event)
                if recorder is not None:
                    recorder.handle(event)
                if telemetry is not None:
                    telemetry.handle(event)
            if result.get("rate_limited"):
                exit_code = EXIT_RATE_LIMITED
            if schema is None or recorder is None:
                break
            if exit_code:
                recorder.discard_final()
                break

            value, errors = schema.extract(result, recorder.final_text())
            if not errors:
                recorder.set_final(json.dumps(value, ensure_ascii=False, indent=2))
                break
            # Opravný turn naváže na stejnou session, aby agent viděl svou odpověď i chyby.
            session_id = result.get("session_id") or wrapper.session_id
            attempt += 1
            if attempt > schema.retries or not session_id:
                _log_schema_errors("odpověď neodpovídá --output-schema, vzdávám to", errors)
                recorder.discard_final()
                exit_code = EXIT_SCHEMA_INVALID
                break
            _log_schema_errors(f"odpověď neodpovídá --output-schema, oprava {attempt}/{schema.retries}", errors)
            recorder.reset_final()
            config = dataclasses.replace(config, resume_session_id=session_id)
            prompt = schema.repair_prompt(errors)
    except asyncio.CancelledError:
        _kill(proc_holder.get("proc"))
        terminate_descendants(_DESCENDANTS_TERM_GRACE_SEC)
        if terminating_signal:
            return 130 if terminating_signal["signum"] == signal.SIGINT else 143
        raise
    finally:
        interrupted = bool(terminating_signal)
        if reaper is not None:
            reaper.cancel()
        for signum in installed_handlers:
            with contextlib.suppress(Exception):
                loop.remove_signal_handler(signum)
        renderer.finish()
        if recorder is not None and not interrupted:
            recorder.finish()
        if telemetry is not None and not interrupted:
            telemetry.finish()
            if result.get("rate_limited"):
                _reschedule_after_rate_limit(telemetry, result, agentis_timezone)
    return exit_code


def _telemetry_push_interval() -> float:
    """Interval slučování aktivity z ``AGENTISCODE_PUSH_INTERVAL`` (0 = posílat každou změnu hned)."""
    raw = os.environ.get("AGENTISCODE_PUSH_INTERVAL", "").strip()
    if not raw:
        return _TELEMETRY_PUSH_INTERVAL_SEC
    try:
        return max(float(raw), 0.0)
    except ValueError:
        sys.stderr.write(f"[agentiscode] neplatné AGENTISCODE_PUSH_INTERVAL={raw!r}, používám výchozí.\n")
        return _TELEMETRY_PUSH_INTERVAL_SEC


def _reschedule_after_rate_limit(
    telemetry: AgentisTelemetry, result: Dict[str, Any], agentis_timezone: Optional[ZoneInfo]
) -> None:
    """Vrátí task do TODO se scheduled startem na obnovu vyčerpaného limitu."""
    resets_at = result.get("rate_limit_resets_at")
    if not isinstance(resets_at, str) or not resets_at:
        sys.stderr.write("[agentiscode] vyčerpaný limit bez času obnovy, task nepřeplánuji.\n")
        return
    start = datetime.fromisoformat(resets_at.replace("Z", "+00:00")) + _RATE_LIMIT_RESCHEDULE_DELAY
    start = max(start, datetime.now(timezone.utc) + _RATE_LIMIT_RESCHEDULE_DELAY)
    # Agentis ukládá scheduled_at jako naivní čas a porovnává ho se svým lokálním časem.
    local_start = start.astimezone(agentis_timezone).replace(tzinfo=None)
    if telemetry.schedule_retry(local_start):
        sys.stderr.write(f"[agentiscode] vyčerpaný limit: task {telemetry.task_id} → TODO, start {local_start.isoformat(sep=' ')}\n")


def _log_schema_errors(message: str, errors: Sequence[str]) -> None:
    sys.stderr.write(f"[agentiscode] {message}:\n" + "".join(f"  - {error}\n" for error in errors))
    sys.stderr.flush()


def _kill(proc: Optional[asyncio.subprocess.Process]) -> None:
    kill_tree(proc)


def _signal_group(proc: Optional[asyncio.subprocess.Process], signum: int) -> None:
    signal_group(proc, signum)


def run(argv: Optional[Sequence[str]] = None) -> int:
    cli_args = list(sys.argv[1:] if argv is None else argv)
    executable = sys.argv[0] if argv is None else "agentiscode"
    sys.stderr.write(f"[agentiscode] command: {_command_display(cli_args, executable=executable)}\n")
    sys.stderr.flush()

    args = _parser().parse_args(cli_args)

    try:
        adapter = normalize_adapter(args.adapter)
    except ValueError as exc:
        _parser().error(str(exc))

    if args.die_with_parent:
        die_with_parent(signal.SIGTERM)

    prompt = _read_prompt(args.prompt)
    if not prompt:
        _parser().error("Chybí prompt (zadej ho jako argument nebo na stdin).")
    schema: Optional[OutputSchema] = None
    extra_args = list(args.extra_args_json)
    if args.output_schema:
        if args.schema_retries < 0:
            _parser().error("--schema-retries musí být >= 0.")
        try:
            schema = OutputSchema.load(args.output_schema, retries=args.schema_retries)
        except OutputSchemaError as exc:
            _parser().error(str(exc))
        extra_args += schema.runtime_args(adapter)
        prompt += schema.prompt_suffix(adapter)
    if not args.resume:
        prompt = _append_context_ids(prompt, args.task_id, args.project_id)

    agentis_timezone: Optional[ZoneInfo] = None
    if args.agentis_timezone:
        try:
            agentis_timezone = ZoneInfo(args.agentis_timezone)
        except (ZoneInfoNotFoundError, ValueError):
            _parser().error(f"Neznámá časová zóna: {args.agentis_timezone}")

    cwd = args.cwd or os.getcwd()
    config = AgentConfig(
        adapter=args.adapter,
        model=args.model,
        effort=args.effort,
        agent=args.agent,
        cwd=cwd,
        resume_session_id=args.resume,
        timeout_sec=args.timeout,
        extra_args=extra_args,
        permission_mode=args.permission_mode,
        disallowed_tools=[t for t in (args.disallowed_tools or "").split(",") if t.strip()],
    )

    telemetry: Optional[AgentisTelemetry] = None
    if args.task_id or args.run_id:
        if args.run_id and not args.task_id:
            _parser().error("--run-id vyžaduje --task-id kvůli identifikaci tasku.")
        if not args.agentis_api:
            _parser().error("--task-id/--run-id vyžaduje --agentis-api URL (nebo $AGENTIS_ENDPOINT).")

        def _telemetry_error(message: str) -> None:
            sys.stderr.write(f"[agentiscode] {message}\n")

        telemetry = AgentisTelemetry(
            task_id=args.task_id,
            prompt=prompt,
            adapter=adapter,
            mode=args.agent or "build",
            cwd=cwd,
            run_id=args.run_id,
            task_status=args.task_status,
            last_message_to_comment=args.last_message_to_comment,
            primary_session=args.primary_session,
            session_title=args.session_title,
            parent_session_id=args.parent_session_id,
            model=args.model,
            effort=args.effort,
            endpoint=args.agentis_api,
            token=args.agentis_token,
            service_token=args.agentis_service_token,
            push_interval=_telemetry_push_interval(),
            on_error=_telemetry_error,
        )

    recorder: Optional[OutputRecorder] = None
    if args.final_output or args.session_output or schema is not None:
        recorder = OutputRecorder(final_path=args.final_output, session_path=args.session_output)

    try:
        return asyncio.run(_run(config, prompt, args.json, telemetry, recorder, schema, agentis_timezone))
    except KeyboardInterrupt:
        sys.stderr.write("\nPřerušeno.\n")
        return 130
    finally:
        if telemetry is not None:
            telemetry.close()


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()


__all__ = ["run", "main", "JsonRenderer", "TextRenderer", "OutputRecorder"]
