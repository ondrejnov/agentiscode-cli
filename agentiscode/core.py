"""Sjednocená abstrakce nad CLI agenty OpenCode, Codex a Claude Code (``agentiscode``).

Každý agent má vlastní tenký async wrapper na svoje CLI:

  - :class:`agentiscode.runners.opencode.OpenCodeRunner` — ``opencode run --format json``
  - :class:`agentiscode.runners.codex.CodexRunner` — ``codex exec --json``
  - :class:`agentiscode.runners.claude.ClaudeCodeClient` — ``claude --print --output-format stream-json``

Každý z nich streamuje *svoje* eventy, které se tvarem liší. Tenhle modul nad ně přidává jednu
společnou vrstvu: :class:`AgentWrapper` vybere podle ``--adapter`` ten správný
runner, nakonfiguruje ho z ``--model`` / ``--effort`` a jeho výstup přemapuje na
jednotný proud :class:`AgentEvent`.

Jednotný event slovník (``AgentEvent.type``):

  - ``session``   {adapter, session_id, model?, provider?, cwd?}
  - ``text``      {text, message_id?}    (assistant text — vždy *delta*, append-only)
  - ``reasoning`` {text, message_id?}    (reasoning/thinking — vždy delta)
  - ``tool``      {id, name?, status, input?, title?, output?, error?, message_id?}
  - ``step``      {usage?, cost_usd?, message_id?}  (jeden dokončený turn/message — per-turn usage)
  - ``background_wait`` {jobs: [{id, kind, title}]}  (OpenCode; prázdný seznam ukončí čekání)
  - ``result``    {session_id?, usage?, cost_usd?, is_error, rate_limited?, rate_limit_resets_at?, rate_limit_type?}
  - ``rate_limit`` {status, resets_at?, rate_limit_type?, is_using_overage?}  (Claude: stav limitů předplatného)
  - ``error``     {message}
  - ``stderr``    {line}

``message_id`` (u Claude adaptéru) označuje assistant zprávu, do které dílčí
event patří — díky němu lze ``text``/``reasoning``/``tool`` složit do jedné
zprávy a ``step`` (usage) započítat jen jednou per zpráva.

Eventy subagentů (Claude nástroj ``Agent``) nesou navíc ``parent_tool_use_id``
(volání nástroje, které subagenta spustilo), ``agent_id`` a ``model``. Claude pro
ně používá stejné session id jako pro hlavního agenta.

``step`` se vydává po každém dokončeném assistant turnu. OpenCode a Claude
hlásí usage daného turnu, ``codex exec resume`` součet za celou session.

``tool`` event se vydává při startu nástroje (``status="running"``) a znovu při
jeho dokončení (``status="completed"`` / ``"error"``); obě fáze sdílejí ``id``.
U OpenCode je start best-effort a nástroje kratší než zlomek sekundy ho nemají.
Bash přesunutý na pozadí vydá mezi nimi ještě ``running`` s ``output`` a
``background_task_id``; dokončení přijde až s koncem procesu na pozadí.

Tahle vrstva je úmyslně bez závislosti na Agentisu, Settings nebo Kubernetes —
je to čistě lokální wrapper. WebSocket transport (přihazování aktivity do
Agentisu) řeší samostatná aplikace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence

import asyncio
import signal

from agentiscode.rate_limit import RateLimitTracker, parse_resets_at, rate_limit_info_payload
from agentiscode.runners.claude import ClaudeCodeClient, ClaudeEvent, ClaudeRunConfig
from agentiscode.runners.codex import CodexEvent, CodexRunConfig, CodexRunner
from agentiscode.runners.opencode import OpenCodeEvent, OpenCodeRunConfig, OpenCodeRunner
from agentiscode.tool_output import stringify_tool_output


# ---------------------------------------------------------------------------
# Adaptéry
# ---------------------------------------------------------------------------

OPENCODE = "opencode"
CODEX = "codex"
CLAUDE = "claude"
#: Claude Code v "print" režimu — sdílí runner/translator s ``claude``, jen volá
#: binárku ``claude-p`` (viz :meth:`ClaudeRunConfig.build_args`).
CLAUDE_P = "claude-p"

#: Uživatelsky zadané názvy adaptéru → kanonický klíč.
ADAPTER_ALIASES: Dict[str, str] = {
    "opencode": OPENCODE,
    "oc": OPENCODE,
    "codex": CODEX,
    "claude": CLAUDE,
    "claudecode": CLAUDE,
    "claude-code": CLAUDE,
    "cloud": CLAUDE,
    "cc": CLAUDE,
    "claude-p": CLAUDE_P,
    "claudep": CLAUDE_P,
    "cp": CLAUDE_P,
}


def normalize_adapter(name: str) -> str:
    """Přeloží zadaný název adaptéru na kanonický."""
    key = (name or "").strip().lower()
    if key not in ADAPTER_ALIASES:
        choices = ", ".join(sorted(set(ADAPTER_ALIASES)))
        raise ValueError(f"Neznámý adaptér {name!r}. Dostupné: {choices}")
    return ADAPTER_ALIASES[key]


# ---------------------------------------------------------------------------
# Jednotný event a konfigurace
# ---------------------------------------------------------------------------


@dataclass
class AgentEvent:
    """Jedna sjednocená událost z běhu agenta (nezávislá na konkrétním CLI)."""

    type: str
    data: Dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, Any]:
        return {"type": self.type, **self.data}


@dataclass
class AgentConfig:
    """Konfigurace jednoho běhu — společná pro všechny adaptéry.

    ``effort`` je sjednocené reasoning úsilí: u Claude a Codexu se mapuje na ``--effort``,
    u OpenCode na variantu modelu ``provider/model#variant``.
    """

    adapter: str
    model: Optional[str] = None
    effort: Optional[str] = None
    agent: Optional[str] = None
    cwd: Optional[str] = None
    resume_session_id: Optional[str] = None
    timeout_sec: float = 0.0
    extra_args: Sequence[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    # Jen Claude: `--permission-mode` (místo `--dangerously-skip-permissions`)
    # a nástroje zakázané navíc k `AskUserQuestion`.
    permission_mode: Optional[str] = None
    disallowed_tools: Sequence[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Tituly nástrojů (lidsky čitelná hlavička pro tool event)
# ---------------------------------------------------------------------------


def _with_msg_id(data: Dict[str, Any], msg_id: Optional[str]) -> Dict[str, Any]:
    """Přilepí ``message_id`` do payloadu, je-li k dispozici (jinak beze změny)."""
    if msg_id:
        data["message_id"] = msg_id
    return data


def _truncate(value: str, max_len: int = 80) -> str:
    value = (value or "").strip()
    if len(value) <= max_len:
        return value
    return value[: max_len - 1].rstrip() + "…"


def tool_title(name: Optional[str], raw_input: Any) -> str:
    """Vrátí krátký popisný titulek nástroje (cesta, příkaz, dotaz, …).

    Funguje pro Claude (``Read``, ``Bash``, …) i OpenCode (``read``, ``bash``,
    …) — název se porovnává case-insensitive.
    """
    fallback = name or "tool"
    if not isinstance(raw_input, dict):
        return fallback

    nl = (name or "").lower().strip()
    if nl in ("read", "edit", "multiedit", "write", "notebookedit"):
        path = (
            raw_input.get("file_path")
            or raw_input.get("filePath")
            or raw_input.get("notebook_path")
            or raw_input.get("path")
        )
        return _truncate(path) if isinstance(path, str) and path else fallback
    if nl in ("bash", "shell"):
        desc = raw_input.get("description")
        cmd = raw_input.get("command")
        if isinstance(desc, str) and desc.strip():
            return _truncate(desc)
        return _truncate(cmd) if isinstance(cmd, str) and cmd.strip() else fallback
    if nl in ("grep", "glob"):
        pattern = raw_input.get("pattern")
        return _truncate(pattern) if isinstance(pattern, str) and pattern else fallback
    if nl == "webfetch":
        url = raw_input.get("url")
        return _truncate(url, 120) if isinstance(url, str) and url else fallback
    if nl in ("websearch", "toolsearch"):
        query = raw_input.get("query")
        return _truncate(query, 120) if isinstance(query, str) and query else fallback
    if nl in ("task", "agent"):
        desc = raw_input.get("description")
        return _truncate(desc) if isinstance(desc, str) and desc.strip() else fallback
    if nl == "skill":
        skill = raw_input.get("skill") or raw_input.get("name") or raw_input.get("id")
        return _truncate(skill) if isinstance(skill, str) and skill.strip() else fallback
    return fallback


# ---------------------------------------------------------------------------
# Překladače nativních eventů → AgentEvent
# ---------------------------------------------------------------------------


class _ClaudeTranslator:
    """Claude Code stream-json eventy → jednotné :class:`AgentEvent`.

    Claude rozkládá jednu assistant zprávu (stejné ``message.id``) do více
    stream-json řádků a na každém opakuje identický ``usage``. ``client.py``
    proto protahuje ``message_id`` do dílčích eventů; tady ho přilepíme k
    ``text``/``reasoning``/``tool`` (ať konzument pozná, do které zprávy patří)
    a per-message ``usage`` vydáme jako ``step`` jen jednou (``_steps_seen``).
    """

    def __init__(self, adapter: str = CLAUDE) -> None:
        self._adapter = adapter
        self._steps_seen: set[str] = set()

    def __call__(self, event: ClaudeEvent) -> List[AgentEvent]:
        events = self._translate(event)
        raw = event.raw or {}
        if raw.get("parent_tool_use_id"):
            subagent = {
                "parent_tool_use_id": raw["parent_tool_use_id"],
                "agent_id": raw.get("agent_id"),
                "model": (raw.get("message") or {}).get("model"),
            }
            for unified in events:
                unified.data.update({key: value for key, value in subagent.items() if value})
        return events

    def _translate(self, event: ClaudeEvent) -> List[AgentEvent]:
        t = event.type
        d = event.data
        msg_id = d.get("message_id")
        if t == "session_start":
            return [
                AgentEvent(
                    "session",
                    {
                        "adapter": self._adapter,
                        "session_id": d.get("session_id"),
                        "model": d.get("model"),
                        "provider": "anthropic",
                        "cwd": d.get("cwd"),
                    },
                )
            ]
        if t == "text":
            text = d.get("text") or ""
            return [AgentEvent("text", _with_msg_id({"text": text}, msg_id))] if text else []
        if t == "thinking":
            text = d.get("text") or ""
            return [AgentEvent("reasoning", _with_msg_id({"text": text}, msg_id))] if text else []
        if t == "tool_use":
            return [
                AgentEvent(
                    "tool",
                    _with_msg_id(
                        {
                            "id": d.get("id"),
                            "name": d.get("name"),
                            "status": "running",
                            "input": d.get("input"),
                            "title": tool_title(d.get("name"), d.get("input")),
                        },
                        msg_id,
                    ),
                )
            ]
        if t == "tool_result":
            if d.get("background_task_id") and not d.get("is_error"):
                # Nástroj vrátil výsledek, ale proces běží dál na pozadí → konec
                # ohlásí až `task_notification`.
                return [
                    AgentEvent(
                        "tool",
                        {
                            "id": d.get("tool_use_id"),
                            "status": "running",
                            "output": _stringify(d.get("content")),
                            "background_task_id": d.get("background_task_id"),
                        },
                    )
                ]
            return [
                AgentEvent(
                    "tool",
                    {
                        "id": d.get("tool_use_id"),
                        "status": "error" if d.get("is_error") else "completed",
                        "output": _stringify(d.get("content")),
                    },
                )
            ]
        if t == "task_notification":
            if not d.get("tool_use_id"):
                return []
            if d.get("status") == "completed":
                return [AgentEvent("tool", {"id": d.get("tool_use_id"), "status": "completed"})]
            return [AgentEvent("tool", {"id": d.get("tool_use_id"), "status": "error", "error": d.get("summary") or ""})]
        if t == "result":
            payload: Dict[str, Any] = {
                "session_id": d.get("session_id"),
                "usage": d.get("usage"),
                "cost_usd": d.get("cost_usd"),
                "is_error": bool(d.get("is_error")),
                # Finální odpověď a detail ukončení (kvůli konzumentům, kteří
                # potřebují výsledek/strukturovaný výstup a klasifikaci chyb).
                "result": d.get("summary"),
            }
            for key in (
                "subtype",
                "structured_output",
                "num_turns",
                "duration_ms",
                "api_error_status",
                "terminal_reason",
                "errors",
            ):
                if d.get(key) is not None:
                    payload[key] = d.get(key)
            return [AgentEvent("result", payload)]
        if t == "rate_limit":
            payload = rate_limit_info_payload(d.get("rate_limit_info"))
            return [AgentEvent("rate_limit", payload)] if payload else []
        if t == "assistant_message":
            if d.get("error") == "rate_limit":
                # Syntetická zpráva „You've hit your … limit“ — limit je vyčerpaný.
                payload = rate_limit_info_payload(d.get("rate_limit_info"))
                payload["status"] = "rejected"
                if payload.get("resets_at") is None:
                    text = _stringify((d.get("message") or {}).get("content"))
                    resets_at = parse_resets_at(text)
                    if resets_at is not None:
                        payload["resets_at"] = resets_at
                return [AgentEvent("rate_limit", payload)]
            # Každá assistant zpráva nese vlastní `usage` toho turnu → vydáme
            # per-turn `step`, ať jde sčítat napříč turny (text/tool bloky už
            # máme z dílčích eventů, tady bereme jen usage). Tutéž zprávu (stejné
            # `message_id`) ale Claude posílá ve více chuncích s identickým usage,
            # takže `step` vydáme jen jednou per message_id.
            usage = (d.get("message") or {}).get("usage")
            if not isinstance(usage, dict) or not usage:
                return []
            if msg_id is not None:
                if msg_id in self._steps_seen:
                    return []
                self._steps_seen.add(msg_id)
            return [AgentEvent("step", _with_msg_id({"usage": dict(usage), "cost_usd": None}, msg_id))]
        if t == "error":
            payload = {"message": d.get("message")}
            for key in ("exit_code", "stderr"):
                if d.get(key) is not None:
                    payload[key] = d.get(key)
            return [AgentEvent("error", payload)]
        if t == "stderr":
            return [AgentEvent("stderr", {"line": d.get("line")})]
        if t == "raw":
            ev = d.get("event")
            if isinstance(ev, dict) and ev.get("type") == "system" and ev.get("subtype") == "api_retry":
                # Claude sám opakuje API volání — pro konzumenty je to známka života.
                return [
                    AgentEvent(
                        "api_retry",
                        {
                            key: ev.get(key)
                            for key in ("attempt", "max_retries", "retry_delay_ms", "error_status", "error")
                            if ev.get(key) is not None
                        },
                    )
                ]
            return []
        # user_message — vše podstatné už máme z dílčích eventů.
        return []


class _OpenCodeTranslator:
    """OpenCode v2 ``run --format json`` posílá textové delty a výsledky nástrojů; starty nástrojů doplňuje runner."""

    def __init__(self) -> None:
        self._waiting = False

    def __call__(self, event: OpenCodeEvent) -> List[AgentEvent]:
        t = event.type
        d = event.data
        if t == "session_start":
            return [
                AgentEvent(
                    "session",
                    {"adapter": OPENCODE, "session_id": d.get("session_id"), "provider": OPENCODE},
                )
            ]
        if t == "background_wait":
            jobs = []
            for job in d["jobs"]:
                if not isinstance(job, dict):
                    continue
                title = job.get("title") or job.get("kind") or job.get("id")
                if isinstance(title, str) and title.strip():
                    jobs.append({"id": job.get("id"), "kind": job.get("kind"), "title": _truncate(title, 240)})
            self._waiting = bool(jobs)
            return [AgentEvent("background_wait", {"jobs": jobs})]
        if t == "part":
            part = d.get("part")
            events = self._on_part(part) if isinstance(part, dict) else []
            if self._waiting:
                # I step-start bez textu znamená, že agent už zase pracuje.
                self._waiting = False
                events.insert(0, AgentEvent("background_wait", {"jobs": []}))
            return events
        if t == "error":
            return [AgentEvent("error", {"message": d.get("message")})]
        if t == "stderr":
            return [AgentEvent("stderr", {"line": d.get("line")})]
        return []

    def _on_part(self, part: Dict[str, Any]) -> List[AgentEvent]:
        ptype = part.get("type")
        if ptype in ("text", "reasoning"):
            text = part.get("text")
            return [AgentEvent(ptype, {"text": text})] if text else []
        if ptype == "tool":
            return self._tool_event(part)
        if ptype == "step-finish":
            # Per-turn usage — OpenCode posílá `step-finish` na každý turn, takže
            # tokeny lze sčítat (runner.last_usage drží jen poslední turn).
            return self._step_event(part)
        # step-start — souhrn už máme z dílčích eventů.
        return []

    @staticmethod
    def _step_event(part: Dict[str, Any]) -> List[AgentEvent]:
        tokens = part.get("tokens")
        if not isinstance(tokens, dict):
            return []
        cache = tokens.get("cache") if isinstance(tokens.get("cache"), dict) else {}
        usage = {
            "input_tokens": int(tokens.get("input") or 0),
            "output_tokens": int(tokens.get("output") or 0),
            "reasoning_tokens": int(tokens.get("reasoning") or 0),
            "cache_read_input_tokens": int(cache.get("read") or 0),
            "cache_creation_input_tokens": int(cache.get("write") or 0),
        }
        cost = part.get("cost")
        return [
            AgentEvent(
                "step",
                {"usage": usage, "cost_usd": float(cost) if isinstance(cost, (int, float)) else None},
            )
        ]

    @staticmethod
    def _tool_event(part: Dict[str, Any]) -> List[AgentEvent]:
        # `id` identifikuje volání, `partID` samotnou část zprávy.
        call_id = part.get("id")
        name = part.get("tool")
        state = part.get("state")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str):
            return []
        if not isinstance(state, dict) or state.get("status") not in ("running", "completed", "error"):
            return []
        tool_input = state.get("input")
        payload: Dict[str, Any] = {
            "id": call_id,
            "name": name,
            "status": state["status"],
            "input": tool_input,
            "title": tool_title(name, tool_input),
        }
        if state["status"] != "running":
            result_key = "output" if state["status"] == "completed" else "error"
            payload[result_key] = state.get(result_key)
        return [AgentEvent("tool", payload)]


class _CodexTranslator:
    """Codex posílá celé položky, nikoliv delty. Text vydáme až při dokončení."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config

    def __call__(self, event: CodexEvent) -> List[AgentEvent]:
        data = event.data
        if event.type == "thread.started":
            session = {
                "adapter": CODEX,
                "session_id": event.session_id,
                "provider": "openai",
                "model": self._config.model,
                "cwd": self._config.cwd,
            }
            return [AgentEvent("session", session)]
        if event.type == "turn.completed":
            return [AgentEvent("step", {"usage": data["usage"], "cost_usd": None})]
        if event.type == "error":
            return [AgentEvent("error", {"message": data["message"]})]
        if event.type == "stderr":
            return [AgentEvent("stderr", {"line": data.get("line")})]
        item = data.get("item")
        if event.type not in ("item.started", "item.completed") or not isinstance(item, dict):
            return []
        completed = event.type == "item.completed"
        kind = item.get("type")
        if kind in ("agent_message", "reasoning"):
            text = item.get("text")
            if not completed or not isinstance(text, str) or not text:
                return []
            payload = _with_msg_id({"text": text}, item.get("id"))
            if item.get("phase"):
                payload["phase"] = item["phase"]
            return [AgentEvent("text" if kind == "agent_message" else "reasoning", payload)]
        if kind == "error" and completed:
            # Chyba jednotlivé položky není selháním turnu.
            return [AgentEvent("stderr", {"line": str(item.get("message") or "")})]
        return self._tool_event(item, completed)

    @staticmethod
    def _tool_event(item: Dict[str, Any], completed: bool) -> List[AgentEvent]:
        call_id = item.get("id")
        if not isinstance(call_id, str) or not call_id:
            return []
        kind = item.get("type")
        output = None
        failed = item.get("status") in ("failed", "error", "declined")
        if kind == "command_execution":
            name, args = "shell", {"command": item.get("command")}
            output = item.get("aggregated_output")
            failed = failed or item.get("exit_code") not in (0, None)
        elif kind == "file_change":
            changes = item.get("changes") or []
            args = {"changes": changes}
            if isinstance(changes, list) and changes and isinstance(changes[0], dict):
                args["path"] = changes[0].get("path")
            name = "edit"
            output = changes
        elif kind == "mcp_tool_call":
            name = f"mcp__{item.get('server')}__{item.get('tool')}"
            args = item.get("arguments") or {}
            output = item.get("result")
            if isinstance(output, dict):
                output = output.get("content") or output.get("structured_content")
            failed = failed or bool(item.get("error"))
        elif kind == "tool_call":
            name, args = item.get("tool") or "tool", item.get("arguments") or {}
            output = item.get("result")
        elif kind == "web_search":
            name, args = "websearch", {"query": item.get("query")}
        elif kind == "collab_tool_call":
            name, args = "task", {"description": item.get("tool"), "prompt": item.get("prompt")}
            output = item.get("agents_states")
        elif kind == "todo_list":
            name, args = "todowrite", {"todos": item.get("items")}
        else:
            return []

        payload = {"id": call_id, "name": name, "input": args, "title": tool_title(name, args), "status": "running"}
        if completed:
            if failed:
                error = item.get("error")
                if isinstance(error, dict):
                    error = error.get("message")
                payload.update(status="error", error=stringify_tool_output(error or output) or f"{name} selhal")
            else:
                payload.update(status="completed", output=stringify_tool_output(output))
        return [AgentEvent("tool", payload)]


def _stringify(content: Any) -> str:
    """Sjednotí různé tvary tool výstupu Claude (str / list bloků / dict) na text; obrázky nahradí zástupcem."""
    return stringify_tool_output(content)


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


class AgentWrapper:
    """Společné rozhraní nad runnery.

    ``stream(prompt)`` je async generátor jednotných :class:`AgentEvent`. Na konci
    proudu vždy zazní právě jeden ``result`` event — buď nativní (Claude), nebo
    dopočítaný z ``runner.last_usage`` / ``last_cost_usd`` (OpenCode, Codex).
    """

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.adapter = normalize_adapter(config.adapter)
        self._runner, self._translate = self._build_adapter()

    # -- veřejné read-only summary z posledního běhu -----------------------

    @property
    def session_id(self) -> Optional[str]:
        return self._runner.session_id

    @property
    def last_usage(self) -> Optional[Dict[str, Any]]:
        return self._runner.last_usage

    @property
    def last_cost_usd(self) -> Optional[float]:
        return self._runner.last_cost_usd

    # -- runner ------------------------------------------------------------

    def _build_adapter(self) -> tuple[Any, Callable[[Any], List[AgentEvent]]]:
        cfg = self.config
        common = dict(
            cwd=cfg.cwd,
            model=cfg.model,
            resume_session_id=cfg.resume_session_id,
            extra_args=cfg.extra_args,
            env={"IS_SANDBOX": "1", **cfg.env},
            timeout_sec=cfg.timeout_sec,
        )
        if self.adapter == CODEX:
            codex = CodexRunConfig(**common, effort=cfg.effort)
            return CodexRunner(config=codex), _CodexTranslator(cfg)
        if self.adapter == OPENCODE:
            opencode = OpenCodeRunConfig(**common, agent=cfg.agent, variant=cfg.effort)
            return OpenCodeRunner(config=opencode), _OpenCodeTranslator()
        claude = ClaudeRunConfig(
            **common,
            command="claude-p" if self.adapter == CLAUDE_P else "claude",
            agent=cfg.agent,
            effort=cfg.effort,
            permission_mode=cfg.permission_mode,
            disallowed_tools=cfg.disallowed_tools,
        )
        return ClaudeCodeClient(config=claude), _ClaudeTranslator(self.adapter)

    # -- stream ------------------------------------------------------------

    async def stream(
        self,
        prompt: str,
        *,
        on_proc_started: Optional[Callable[[asyncio.subprocess.Process], None]] = None,
    ) -> AsyncIterator[AgentEvent]:
        emitted_result = False
        saw_error = False
        rate_limits = RateLimitTracker()
        async for native in self._runner.stream(prompt, on_proc_started=on_proc_started):
            for unified in self._translate(native):
                if unified.type == "error":
                    saw_error = True
                elif unified.type == "rate_limit":
                    rate_limits.observe(unified.data)
                if self.adapter in (OPENCODE, CODEX):
                    session_id = native.session_id or self._runner.session_id
                    if session_id:
                        unified.data.setdefault("session_id", session_id)
                if unified.type == "result":
                    emitted_result = True
                    unified.data.update(rate_limits.result_fields(failed=saw_error or bool(unified.data.get("is_error"))))
                yield unified

        if not emitted_result:
            is_error = saw_error or getattr(self._runner, "last_error", None) is not None
            yield AgentEvent(
                "result",
                {
                    "session_id": self._runner.session_id,
                    "usage": self._runner.last_usage,
                    "cost_usd": self._runner.last_cost_usd,
                    "is_error": is_error,
                    # Runtime nevydal vlastní `result` (pád, timeout, …) — dopočítaný.
                    "synthetic": True,
                    # Jak runtime skončil — i „čistý“ exit 0 bez resultu se musí dát odlišit od kill signálem.
                    **_exit_info(getattr(self._runner, "last_exit_code", None)),
                    **rate_limits.result_fields(failed=is_error),
                },
            )


def _exit_info(returncode: Optional[int]) -> Dict[str, Any]:
    """`exit_code` / `exit_signal` pro syntetický result (asyncio: záporný kód = signál)."""
    if returncode is None:
        return {"exit_code": None, "exit_signal": None}
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"SIG{-returncode}"
        return {"exit_code": None, "exit_signal": name}
    return {"exit_code": returncode, "exit_signal": None}


__all__ = [
    "OPENCODE",
    "CODEX",
    "CLAUDE",
    "CLAUDE_P",
    "ADAPTER_ALIASES",
    "normalize_adapter",
    "AgentEvent",
    "AgentConfig",
    "AgentWrapper",
    "tool_title",
]
