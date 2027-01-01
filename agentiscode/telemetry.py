"""Volitelná telemetrie pro ``agentiscode``.

Když ``agentiscode`` dostane ``--task-id`` + ``--agentis-api``, založí v Agentisu
přes JSON-RPC nový **run** k danému tasku a průběžně do něj forwarduje aktivitu
agenta pro sjednocený :class:`~agentiscode.core.AgentEvent` proud.

Posloupnost RPC volání zrcadlí websocket flow:

  1. ``task.start_run``        — založí run (bez spouštění adapteru) → ``run_id``
  2. ``run.store_session_id``  — naváže run na session agenta (nutné, než půjde
                                  ukládat aktivitu — Agentis hledá run podle session_id)
  3. ``session.store_activity_log`` — průběžně posílá transcript (OpenCode tvar)
  4. ``run.adapter_event``     — ``started`` na začátku, ``idle`` na konci běhu

Telemetrie je **best-effort**: žádná RPC chyba nesmí shodit samotný běh agenta,
proto se všechna volání obalují a případná chyba se jen ohlásí přes ``on_error``.

Zátěž Agentisu drží na uzdě dvě věci:

- **delta** — do ``session.store_activity_log`` jdou jen zprávy změněné od
  posledního úspěšného odeslání (Agentis je upsertuje podle id), ne celý
  transcript při každém eventu;
- **slučování** — s ``push_interval > 0`` odesílá aktivitu vlákno na pozadí
  nejvýš jednou za interval, takže proud drobných eventů (textové delty) skončí
  v jednom požadavku a HTTP neblokuje čtení výstupu agenta.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional
from uuid import uuid4

from agentiscode.activity_mapper import ClaudeActivityMapper
from agentiscode.agentis import AgentisJsonRpcClient, AgentisJsonRpcError
from agentiscode.core import AgentEvent
from agentiscode.runners.claude import ClaudeEvent

#: Agentis ``Task.STATUS_TODO``.
TASK_STATUS_TODO = 2


@dataclass
class _SessionTelemetryState:
    mapper: ClaudeActivityMapper
    bound: bool = False
    step_seen: bool = False
    model: Optional[str] = None
    # Jen subagent Claude: titulek a session, ze které byl spuštěn.
    title: Optional[str] = None
    parent_session_id: Optional[str] = None


def _unified_to_native(event: AgentEvent) -> Optional[ClaudeEvent]:
    """Přemapuje sjednocený ``AgentEvent`` na nativní tvar pro ``ClaudeActivityMapper``.

    Mapper umí skládat transcript z Claude-stream-json eventů; sjednocený proud má
    jiné názvy typů, ale tytéž datové klíče, takže stačí jednoduché přejmenování.
    Vrací ``None`` pro eventy, které do transcriptu nepatří (``error`` / ``stderr``).
    """
    t = event.type
    d = event.data
    if t == "session":
        return ClaudeEvent(
            "session_start",
            {"session_id": d.get("session_id"), "model": d.get("model"), "cwd": d.get("cwd")},
        )
    if t == "text":
        return ClaudeEvent("text", {"text": d.get("text") or ""})
    if t == "reasoning":
        return ClaudeEvent("thinking", {"text": d.get("text") or ""})
    if t == "background_wait":
        return ClaudeEvent("background_wait", {"titles": [job["title"] for job in d["jobs"]]})
    if t == "tool":
        status = d.get("status")
        if status == "running" and d.get("background_task_id"):
            return ClaudeEvent(
                "tool_result",
                {"tool_use_id": d.get("id"), "content": d.get("output"), "background_task_id": d.get("background_task_id")},
            )
        if status == "running":
            return ClaudeEvent("tool_use", {"id": d.get("id"), "name": d.get("name"), "input": d.get("input")})
        if status in ("completed", "error"):
            is_error = status == "error"
            content = d.get("error") if is_error else d.get("output")
            result_data = {"tool_use_id": d.get("id"), "content": content, "is_error": is_error}
            for key in ("name", "input", "message_id"):
                if key in d:
                    result_data[key] = d[key]
            return ClaudeEvent("tool_result", result_data)
        return None
    if t == "step":
        # OpenCode posílá `step` až po doběhnutí nástrojů kroku. Claude ho posílá s prvním
        # kouskem zprávy (nese `message_id`), kdy její nástroje teprve začínají běžet.
        return ClaudeEvent(
            "step_finish",
            {"usage": d.get("usage"), "cost_usd": d.get("cost_usd"), "tools_done": not d.get("message_id")},
        )
    if t == "result":
        return ClaudeEvent(
            "result",
            {
                "session_id": d.get("session_id"),
                "usage": d.get("usage"),
                "cost_usd": d.get("cost_usd"),
                "is_error": bool(d.get("is_error")),
            },
        )
    return None


class AgentisTelemetry:
    """Forwarduje aktivitu jednoho ``agentiscode`` běhu do Agentis runu.

    Použití::

        with AgentisTelemetry(task_id=..., prompt=..., adapter="claude",
                              endpoint=..., token=...) as telemetry:
            telemetry.start()
            async for event in wrapper.stream(prompt):
                telemetry.handle(event)
            telemetry.finish()

    Pokud ``task.start_run`` nevrátí run id, telemetrie se tiše vypne
    (``handle`` / ``finish`` se stanou no-opem) a běh agenta pokračuje dál.
    """

    def __init__(
        self,
        *,
        task_id: str,
        prompt: str,
        adapter: str,
        mode: str = "build",
        cwd: Optional[str] = None,
        run_id: Optional[str] = None,
        task_status: Optional[int] = None,
        last_message_to_comment: bool = False,
        primary_session: bool = True,
        session_title: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        model: Optional[str] = None,
        effort: Optional[str] = None,
        endpoint: Optional[str] = None,
        token: Optional[str] = None,
        service_token: Optional[str] = None,
        timeout: float = 10.0,
        push_interval: float = 0.0,
        client: Optional[AgentisJsonRpcClient] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        normalized_task_id = (task_id or "").strip()
        if not normalized_task_id:
            raise ValueError("task_id must not be empty")

        self.task_id = normalized_task_id
        self.adapter = adapter
        self.timeout = timeout
        self.run_id = run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
        self._owns_run = self.run_id is None
        self.task_status = task_status
        self.last_message_to_comment = last_message_to_comment
        self.primary_session = primary_session
        self.session_title = (session_title or "").strip() or None
        self.parent_session_id = (parent_session_id or "").strip() or None
        self.model = (model or "").strip() or None
        self.effort = (effort or "").strip() or None
        self._on_error = on_error or (lambda message: None)

        self._client = client
        self._owns_client = client is None
        if client is None:
            if not endpoint:
                raise ValueError("endpoint must not be empty")
            self._client = AgentisJsonRpcClient(
                endpoint=endpoint,
                token=token,
                service_token=service_token,
                timeout=timeout,
            )

        self._prompt = prompt
        self._mode = mode
        self._cwd = cwd
        self._sessions: dict[str, _SessionTelemetryState] = {}
        self.session_id: Optional[str] = None
        self._is_error = False
        self._final_text_chunks: list[str] = []
        self._final_text_open = False

        # Odesílání aktivity: 0 = synchronně při každé změně, > 0 = vlákno na
        # pozadí s nejvýš jedním pushem za interval (viz docstring modulu).
        self._push_interval = max(float(push_interval), 0.0)
        self._lock = threading.RLock()  # stav sessions + mapperů (hlavní vlákno × pusher)
        self._client_lock = threading.Lock()  # RPC klient není určený pro souběžná volání
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pusher: Optional[threading.Thread] = None
        self._last_push = 0.0

    def __enter__(self) -> "AgentisTelemetry":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._stop_pusher()
        if self._owns_client and self._client is not None:
            self._client.close()

    @property
    def active(self) -> bool:
        return self.run_id is not None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> Optional[str]:
        """Založí run k tasku (bez spuštění adapteru) a vrátí jeho ``run_id``."""
        if self.run_id is None:
            result = self._call("task.start_run", {"id": self.task_id, "start_adapter": False})
            if isinstance(result, dict):
                item = result.get("item")
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
                    self.run_id = item["id"]
        if self.run_id is None:
            self._on_error("Agentis task.start_run nevrátil run id; telemetrie je vypnutá.")
            return None
        self._emit_adapter_event("success", kind="agentiscode", message="běh spuštěn.")
        return self.run_id

    def handle(self, event: AgentEvent) -> None:
        """Zpracuje jeden sjednocený event z běhu agenta."""
        if self.run_id is None:
            return
        with self._lock:
            self._handle(event)

    def _handle(self, event: AgentEvent) -> None:
        event_session_id = event.data.get("session_id")
        if not isinstance(event_session_id, str) or not event_session_id:
            event_session_id = self._claude_event_session(event)

        state = self._sessions.get(event_session_id) if event_session_id else None
        if event.type == "session" and event_session_id and state is None:
            is_primary = self.session_id is None
            state = _SessionTelemetryState(
                mapper=ClaudeActivityMapper(
                    prompt=self._prompt if is_primary else "",
                    mode=self._mode,
                    agent=self.adapter,
                    provider_id=event.data.get("provider") or "anthropic",
                    cwd=self._cwd,
                    session_id_hint=event_session_id,
                )
            )
            if isinstance(event.data.get("model"), str):
                state.model = event.data["model"].strip() or None
            self._sessions[event_session_id] = state
            if is_primary:
                self.session_id = event_session_id

        # Codex může skončit chybou ještě před thread.started (např. při načítání konfigurace).
        is_primary_event = event_session_id == self.session_id
        if is_primary_event and (event.type == "error" or (event.type == "result" and event.data.get("is_error"))):
            self._is_error = True

        if state is None:
            return
        assert event_session_id is not None

        if not state.bound:
            self._bind_session(
                event_session_id,
                state,
                primary=self.primary_session if event_session_id == self.session_id else False,
            )

        if is_primary_event and event.type == "text" and event.data.get("phase") != "commentary":
            text = event.data.get("text")
            if isinstance(text, str) and text:
                if not self._final_text_open:
                    self._final_text_chunks.clear()
                self._final_text_chunks.append(text)
                self._final_text_open = True
        elif is_primary_event and event.type in {"reasoning", "tool", "step"}:
            self._final_text_open = False

        if event.type == "step":
            state.step_seen = True
        elif event.type == "result" and state.step_seen:
            # Per-turn tokeny už máme z `step` eventů; finální `result` by je jen
            # zopakoval (u OpenCode dokonce jen poslední turn) → do transcriptu
            # ho už nepouštíme. Run-end (is_error) je zachycen výše, zbytek řeší
            # finish().
            return

        native = _unified_to_native(event)
        if native is None:
            return
        if state.mapper.consume(native) and state.bound:
            self._schedule_push(event_session_id, state)
        if event.type == "tool" and event.data.get("status") in ("completed", "error"):
            self._mark_subagent_finished(state, event.data.get("id"))

    def _claude_event_session(self, event: AgentEvent) -> Optional[str]:
        """Session, do které patří event bez vlastního ``session_id``.

        Claude posílá eventy subagentů se session id hlavního agenta a odlišuje je
        jen přes ``parent_tool_use_id``. Každý subagent tu proto dostane vlastní
        session, kterou Agentis zobrazí pod nástrojem, jenž ho spustil.
        """
        data = event.data
        if self.session_id is None or event.type not in {"text", "reasoning", "tool", "step"}:
            return self.session_id
        parent_tool_id = data.get("parent_tool_use_id")
        if not parent_tool_id:
            # Konec úlohy na pozadí neříká, že ji spustil subagent → najdi ji podle id nástroje.
            owner = self._tool_session(data.get("id")) if event.type == "tool" else None
            return owner or self.session_id

        session_id = data.get("agent_id") or parent_tool_id
        if session_id not in self._sessions:
            parent_session_id = self._tool_session(parent_tool_id) or self.session_id
            parent = self._sessions[parent_session_id]
            tool_state = parent.mapper.tool_state(parent_tool_id) or {}
            prompt = (tool_state.get("input") or {}).get("prompt")
            mapper = ClaudeActivityMapper(
                prompt=prompt if isinstance(prompt, str) else "",
                mode=self._mode,
                agent=self.adapter,
                provider_id=parent.mapper.provider_id,
                cwd=parent.mapper.cwd,
                session_id_hint=session_id,
            )
            mapper.model_id = data.get("model")
            self._sessions[session_id] = _SessionTelemetryState(
                mapper=mapper,
                model=data.get("model"),
                title=tool_state.get("title"),
                parent_session_id=parent_session_id,
            )
            parent.mapper.link_subagent(parent_tool_id, session_id)
            if parent.bound and parent.mapper.has_dirty:
                self._schedule_push(parent_session_id, parent)
        return session_id

    def _tool_session(self, tool_id: Any) -> Optional[str]:
        if not isinstance(tool_id, str):
            return None
        for session_id, state in self._sessions.items():
            if state.mapper.tool_state(tool_id) is not None:
                return session_id
        return None

    def _mark_subagent_finished(self, parent: _SessionTelemetryState, tool_id: Any) -> None:
        tool_state = parent.mapper.tool_state(tool_id) or {}
        session_id = (tool_state.get("metadata") or {}).get("sessionId")
        child = self._sessions.get(session_id) if session_id else None
        if child is not None and child.mapper.mark_finished() and child.bound:
            self._schedule_push(session_id, child)

    def finish(self) -> None:
        """Dopošle zbylou aktivitu a uzavře run.

        Uzavření zrcadlí websocket flow a hlavně **zastaví točící se ikonku**:

          1. volitelně ``task.add_agent_comment`` — uloží finální odpověď do tasku,
          2. ``{adapter}_run`` ``success``/``failed`` se **stejným event_id** jako
             úvodní ``started`` — tím se rozpracovaný krok přepne z točícího se
             spinneru na hotovo,
          3. pro vlastní run ``idle`` ``success``/``failed`` — dotlačí
             ``adapter_state`` do koncového stavu (``starting`` je pořád
             „aktivní“) a vyšle ``run.finished``. Externí ``--run-id`` uvnitř
             workflow uzavírá až workflow orchestrátor.
        """
        if self.run_id is None:
            return
        # Od teď se posílá synchronně: závěrečný stav musí být v Agentisu dřív,
        # než run uzavřeme.
        self._stop_pusher()
        for session_id, state in self._sessions.items():
            state.mapper.close_running_tools()
            state.mapper.mark_finished()
            if not state.bound:
                self._bind_session(
                    session_id,
                    state,
                    primary=self.primary_session if session_id == self.session_id else False,
                )
            if state.bound and state.mapper.has_dirty:
                self._push_activity_log(session_id, state)

        status = "failed" if self._is_error else "success"
        message = "agentiscode běh selhal." if self._is_error else "agentiscode běh doběhl."

        if self.last_message_to_comment:
            self._post_final_comment()
        # Stejný event_id jako úvodní `started` → karta "běh spuštěn" se přepne
        # ze spinneru na hotovo/selhalo.
        # self._emit_adapter_event(status, kind="agentiscode", message="běh selhal." if self._is_error else "běh doběhl.")
        # Koncový stav adapteru + run.finished (kind musí být přesně "idle").
        # Když agentiscode běží uvnitř workflow s předaným --run-id, celý run
        # uzavírá až WorkflowManager po aplikaci závěrečných outputs/komentáře.
        if self._owns_run:
            self._emit_adapter_event(status, kind="idle", message=message)

    def schedule_retry(self, scheduled_at: datetime) -> bool:
        """Vrátí task do TODO s odloženým startem (např. na obnovu limitu Claude).

        ``scheduled_at`` musí být naivní čas v časové zóně Agentis serveru — ten ho
        porovnává s ``datetime.now()``. Volat až po :meth:`finish`: ``failed`` run
        přepíná aktivní task do In Review a přepsal by ho.
        """
        return self._call_succeeded(
            "task.save",
            {
                "data": {
                    "id": self.task_id,
                    "status": TASK_STATUS_TODO,
                    "scheduled_at": scheduled_at.isoformat(timespec="seconds"),
                }
            },
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _bind_session(self, session_id: str, state: _SessionTelemetryState, *, primary: bool) -> None:
        # Agentis hledá run podle session_id, takže binding musí proběhnout dřív,
        # než dává smysl posílat `session.store_activity_log`.
        params: dict[str, Any] = {"run_id": self.run_id, "session_id": session_id, "primary": primary}
        # Titulek a rodič z CLI patří jen hlavní session tohoto běhu (ne vnořeným subagentům uvnitř ní).
        if session_id == self.session_id:
            if self.session_title:
                params["title"] = self.session_title
            if self.parent_session_id:
                params["parent_session_id"] = self.parent_session_id
            # skutečný model z init eventu má přednost před aliasem z CLI (např. `opus`)
            if state.model or self.model:
                params["model"] = state.model or self.model
            if self.effort:
                params["effort"] = self.effort
        elif state.parent_session_id:
            params["parent_session_id"] = state.parent_session_id
            if state.title:
                params["title"] = state.title
            if state.model:
                params["model"] = state.model
        state.bound = self._call_succeeded("run.store_session_id", params)
        if state.bound and state.mapper.has_dirty:
            self._schedule_push(session_id, state)

    def _schedule_push(self, session_id: str, state: _SessionTelemetryState) -> None:
        """Odešle změny hned, nebo je (s ``push_interval``) přenechá vláknu na pozadí."""
        if self._push_interval <= 0 or self._stop.is_set():
            self._push_activity_log(session_id, state)
            return
        if self._pusher is None:
            self._pusher = threading.Thread(target=self._pusher_loop, name="agentis-telemetry", daemon=True)
            self._pusher.start()
        self._wake.set()

    def _push_activity_log(self, session_id: str, state: _SessionTelemetryState) -> None:
        # Jen zprávy změněné od posledního úspěšného odeslání; Agentis je upsertuje podle id.
        with self._lock:
            indices, messages = state.mapper.take_dirty()
        if not messages:
            return
        if not self._call_succeeded("session.store_activity_log", {"session_id": session_id, "messages": messages}):
            # Nepovedlo se → pošlou se znovu s dalším pushem (nejpozději ve finish()).
            with self._lock:
                state.mapper.mark_dirty(indices)

    def _pusher_loop(self) -> None:
        while True:
            self._wake.wait()
            if self._stop.is_set():
                return
            # První změna po klidu jde ven hned, další nejdřív za `push_interval`
            # od konce předchozího pushe → pomalý server si tempo zpomalí sám.
            delay = self._last_push + self._push_interval - time.monotonic()
            if delay > 0 and self._stop.wait(delay):
                return
            self._wake.clear()
            with self._lock:
                pending = [(sid, st) for sid, st in self._sessions.items() if st.bound and st.mapper.has_dirty]
            for session_id, state in pending:
                self._push_activity_log(session_id, state)
            self._last_push = time.monotonic()

    def _stop_pusher(self) -> None:
        """Zastaví vlákno na pozadí; rozpracovaný push nechá doběhnout."""
        self._stop.set()
        self._wake.set()
        pusher, self._pusher = self._pusher, None
        if pusher is not None and pusher is not threading.current_thread():
            pusher.join()

    def _post_final_comment(self) -> None:
        # Doručí finální odpověď do tasku jen na explicitní požadavek CLI.
        body = self._final_text()
        if not body:
            return
        params: dict[str, Any] = {"run_id": self.run_id, "body": body, "comment_type": "primary"}
        if self.task_status is not None:
            params["status"] = self.task_status
        self._call(
            "task.add_agent_comment",
            params,
        )

    def _final_text(self) -> str:
        return "".join(self._final_text_chunks).strip()

    def _emit_adapter_event(
        self,
        status: str,
        *,
        kind: Optional[str] = None,
        message: Optional[str] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> None:
        event_kind = kind
        # Stabilní event_id (bez statusu) → started a success/failed se trefí do
        # stejného kroku, takže se spinner přepne na hotovo místo dvou karet.
        self._call(
            "run.adapter_event",
            {
                "run_id": self.run_id,
                "kind": event_kind,
                "status": status,
                "event_id": f"{event_kind}:{self.run_id}",
                "message": message,
                "data": data or {},
            },
        )

    def _call(self, method: str, params: dict[str, Any]) -> Any:
        if self._client is None:
            return None
        try:
            with self._client_lock:
                return self._client.call(
                    method=method, params=params, request_id=f"agentiscode-{method}-{uuid4().hex}"
                )
        except AgentisJsonRpcError as exc:
            self._on_error(f"Agentis {method} selhalo: {exc}")
        except Exception as exc:  # noqa: BLE001
            self._on_error(f"Agentis {method} nečekaná chyba: {exc!r}")
        return None

    def _call_succeeded(self, method: str, params: dict[str, Any]) -> bool:
        result = self._call(method, params)
        if result is None:
            return False
        if isinstance(result, dict) and result.get("ok") is False:
            detail = result.get("error") or "Agentis vrátil ok=false"
            self._on_error(f"Agentis {method} selhalo: {detail}")
            return False
        return True


__all__ = ["AgentisTelemetry"]
