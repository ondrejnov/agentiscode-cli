from __future__ import annotations

from typing import Any

import pytest

from agentiscode.cli import OutputRecorder
from agentiscode.core import AgentEvent, _ClaudeTranslator, _OpenCodeTranslator
from agentiscode.runners.claude import ClaudeCodeClient
from agentiscode.runners.opencode import OpenCodeRunner
from agentiscode.telemetry import AgentisTelemetry, _unified_to_native


class FakeClient:
    """In-memory AgentisJsonRpcClient náhrada — zaznamenává volání a vrací nakonfigurované výsledky."""

    def __init__(self, results: dict[str, Any] | None = None, *, fail_methods: set[str] | None = None) -> None:
        self.results = results or {}
        self.fail_methods = fail_methods or set()
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def call(self, *, method: str, params: dict[str, Any], request_id: Any | None = None) -> Any:
        self.calls.append({"method": method, "params": params})
        if method in self.fail_methods:
            from agentiscode.agentis import AgentisJsonRpcError

            raise AgentisJsonRpcError(f"{method} boom")
        return self.results.get(method, {"ok": True})

    def close(self) -> None:
        self.closed = True

    def methods(self) -> list[str]:
        return [c["method"] for c in self.calls]

    def params_for(self, method: str) -> dict[str, Any]:
        return next(c["params"] for c in self.calls if c["method"] == method)

    def transcripts(self, session_id: str | None = None) -> list[list[dict[str, Any]]]:
        """Stav transcriptu v Agentisu po každém `session.store_activity_log`.

        Telemetrie posílá jen změněné zprávy; Agentis je upsertuje podle id
        (pořadí = první výskyt). Tady skládáme totéž.
        """
        stored: dict[str, dict[str, Any]] = {}
        states: list[list[dict[str, Any]]] = []
        for call in self.calls:
            if call["method"] != "session.store_activity_log":
                continue
            if session_id is not None and call["params"]["session_id"] != session_id:
                continue
            for message in call["params"]["messages"]:
                stored[message["info"]["id"]] = message
            states.append(list(stored.values()))
        return states

    def transcript(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """Výsledný transcript, jak ho po všech pushích vidí Agentis."""
        return self.transcripts(session_id)[-1]


def _stream() -> list[AgentEvent]:
    return [
        AgentEvent("session", {"adapter": "claude", "session_id": "ses_1", "model": "claude-x", "cwd": "/w"}),
        AgentEvent("text", {"text": "Hello"}),
        AgentEvent("tool", {"id": "t1", "name": "Read", "status": "running", "input": {"file_path": "/w/a.py"}}),
        AgentEvent("tool", {"id": "t1", "status": "completed", "output": "data"}),
        AgentEvent(
            "result", {"session_id": "ses_1", "usage": {"input_tokens": 3}, "cost_usd": 0.02, "is_error": False}
        ),
    ]


def test_unified_to_native_maps_event_types() -> None:
    assert _unified_to_native(AgentEvent("session", {"session_id": "s"})).type == "session_start"
    assert _unified_to_native(AgentEvent("text", {"text": "x"})).type == "text"
    assert _unified_to_native(AgentEvent("reasoning", {"text": "y"})).type == "thinking"
    running = _unified_to_native(AgentEvent("tool", {"id": "t", "name": "Read", "status": "running"}))
    assert running.type == "tool_use" and running.data["id"] == "t"
    completed = _unified_to_native(AgentEvent("tool", {"id": "t", "status": "completed", "output": "ok"}))
    assert completed.type == "tool_result" and completed.data == {
        "tool_use_id": "t",
        "content": "ok",
        "is_error": False,
    }
    errored = _unified_to_native(AgentEvent("tool", {"id": "t", "status": "error", "error": "bad"}))
    assert errored.data == {"tool_use_id": "t", "content": "bad", "is_error": True}
    assert _unified_to_native(AgentEvent("result", {"is_error": False})).type == "result"
    # error / stderr do transcriptu nepatří
    assert _unified_to_native(AgentEvent("error", {"message": "x"})) is None
    assert _unified_to_native(AgentEvent("stderr", {"line": "x"})) is None


def test_telemetry_full_run_creates_run_binds_session_and_pushes_logs() -> None:
    client = FakeClient(results={"task.start_run": {"item": {"id": "run-9"}}})
    telemetry = AgentisTelemetry(task_id="task-1", prompt="udelej X", adapter="claude", client=client)

    run_id = telemetry.start()
    assert run_id == "run-9"

    for event in _stream():
        telemetry.handle(event)
    telemetry.finish()

    methods = client.methods()
    # run založen, hned za ním adapter_event started
    assert methods[0] == "task.start_run"
    assert methods[1] == "run.adapter_event"
    # session binding proběhne při session eventu, před prvním store_activity_log
    assert "run.store_session_id" in methods
    assert methods.index("run.store_session_id") < methods.index("session.store_activity_log")
    assert client.params_for("run.store_session_id") == {
        "run_id": "run-9",
        "session_id": "ses_1",
        "primary": True,
        "model": "claude-x",
    }

    adapter_events = [c["params"] for c in client.calls if c["method"] == "run.adapter_event"]
    # běh spuštěn — agentiscode krok se posílá rovnou jako success (bez started spinneru)
    started = adapter_events[0]
    assert started["status"] == "success" and started["kind"] == "agentiscode"
    # koncový idle event uzavře adapter_state a vyšle run.finished
    idle = adapter_events[1]
    assert idle["kind"] == "idle" and idle["status"] == "success"

    # finální odpověď se bez explicitního opt-in neposílá jako task komentář
    assert "task.add_agent_comment" not in methods

    # uložená aktivita nese prompt i text agenta ve správném tvaru
    last_log = [c for c in client.calls if c["method"] == "session.store_activity_log"][-1]["params"]
    assert last_log["session_id"] == "ses_1"
    roles = [m["info"]["role"] for m in client.transcript()]
    assert roles[0] == "user" and "assistant" in roles


def test_telemetry_records_per_turn_tokens_across_messages() -> None:
    # Dva turny, každý s vlastním `step` usage. Tokeny musí sednout per-message,
    # ať jdou sčítat — finální `result` je už nesmí zopakovat.
    client = FakeClient(results={"task.start_run": {"item": {"id": "run-1"}}})
    telemetry = AgentisTelemetry(task_id="task-1", prompt="udelej X", adapter="claude", client=client)
    telemetry.start()

    telemetry.handle(AgentEvent("session", {"adapter": "claude", "session_id": "ses_1"}))
    telemetry.handle(AgentEvent("text", {"text": "First"}))
    telemetry.handle(AgentEvent("step", {"usage": {"input_tokens": 10, "output_tokens": 4}, "cost_usd": 0.01}))
    telemetry.handle(AgentEvent("text", {"text": "Second"}))
    telemetry.handle(AgentEvent("step", {"usage": {"input_tokens": 20, "output_tokens": 6}, "cost_usd": 0.02}))
    telemetry.handle(
        AgentEvent(
            "result", {"session_id": "ses_1", "usage": {"input_tokens": 20}, "cost_usd": 0.02, "is_error": False}
        )
    )
    telemetry.finish()

    messages = client.transcript()
    assistant = [m for m in messages if m["info"]["role"] == "assistant"]
    # Každý turn = vlastní assistant zpráva s vlastními tokeny (žádná navíc z result).
    assert len(assistant) == 2
    assert assistant[0]["info"]["tokens"]["input"] == 10
    assert assistant[0]["info"]["tokens"]["output"] == 4
    assert assistant[1]["info"]["tokens"]["input"] == 20
    assert assistant[1]["info"]["tokens"]["output"] == 6
    # Součet napříč turny dává reálnou spotřebu, ne jen poslední kontext.
    assert sum(m["info"]["tokens"]["input"] for m in assistant) == 30


def test_telemetry_uses_existing_run_id_without_starting_new_run() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="udelej X", adapter="claude", run_id="run-existing", client=client
    )

    run_id = telemetry.start()

    assert run_id == "run-existing"
    assert client.methods() == ["run.adapter_event"]
    assert client.calls[0]["params"]["run_id"] == "run-existing"


def test_telemetry_does_not_finish_existing_run_id() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="udelej X", adapter="claude", run_id="run-existing", client=client
    )

    telemetry.start()
    for event in _stream():
        telemetry.handle(event)
    telemetry.finish()

    adapter_events = [c["params"] for c in client.calls if c["method"] == "run.adapter_event"]
    assert [event["kind"] for event in adapter_events] == ["agentiscode"]


def test_telemetry_can_bind_secondary_session() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1",
        prompt="udelej X",
        adapter="claude",
        run_id="run-existing",
        primary_session=False,
        client=client,
    )

    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses-secondary"}))

    assert client.params_for("run.store_session_id") == {
        "run_id": "run-existing",
        "session_id": "ses-secondary",
        "primary": False,
    }


def test_telemetry_binds_title_and_parent_only_to_own_session() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1",
        prompt="udelej X",
        adapter="claude",
        run_id="run-existing",
        primary_session=False,
        session_title=" [Fix] fix:auth #7 ",
        parent_session_id="ses-orchestrator",
        client=client,
    )

    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses-agent"}))
    telemetry.handle(AgentEvent("session", {"session_id": "ses-nested"}))

    bindings = [call["params"] for call in client.calls if call["method"] == "run.store_session_id"]
    assert bindings == [
        {
            "run_id": "run-existing",
            "session_id": "ses-agent",
            "primary": False,
            "title": "[Fix] fix:auth #7",
            "parent_session_id": "ses-orchestrator",
        },
        {"run_id": "run-existing", "session_id": "ses-nested", "primary": False},
    ]


def test_telemetry_binds_model_and_effort_to_own_session() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1",
        prompt="udelej X",
        adapter="claude",
        run_id="run-existing",
        primary_session=False,
        model="opus",
        effort="high",
        client=client,
    )

    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses-agent", "model": "claude-opus-5-5"}))
    telemetry.handle(AgentEvent("session", {"session_id": "ses-nested", "model": "claude-haiku-5-5"}))

    bindings = [call["params"] for call in client.calls if call["method"] == "run.store_session_id"]
    assert bindings == [
        {
            "run_id": "run-existing",
            "session_id": "ses-agent",
            "primary": False,
            "model": "claude-opus-5-5",
            "effort": "high",
        },
        {"run_id": "run-existing", "session_id": "ses-nested", "primary": False},
    ]


def test_telemetry_binds_configured_model_when_session_event_has_none() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="udelej X", adapter="claude", run_id="run-existing", model="sonnet", client=client
    )

    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses-agent"}))

    assert client.params_for("run.store_session_id")["model"] == "sonnet"
    assert "effort" not in client.params_for("run.store_session_id")


def test_telemetry_stores_subagent_messages_under_its_own_session() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="Delegate work", adapter="opencode", run_id="run-existing", client=client
    )
    telemetry.start()

    events = [
        AgentEvent("session", {"session_id": "ses-main"}),
        AgentEvent("text", {"text": "Delegating", "session_id": "ses-main"}),
        AgentEvent("session", {"session_id": "ses-child"}),
        AgentEvent("text", {"text": "Subtask result", "session_id": "ses-child"}),
        AgentEvent(
            "step",
            {"usage": {"input_tokens": 2, "output_tokens": 1}, "cost_usd": 0.01, "session_id": "ses-child"},
        ),
        AgentEvent("session", {"session_id": "ses-main"}),
        AgentEvent("text", {"text": "Done", "session_id": "ses-main"}),
    ]
    for event in events:
        telemetry.handle(event)
    telemetry.finish()

    bindings = [call["params"] for call in client.calls if call["method"] == "run.store_session_id"]
    assert bindings == [
        {"run_id": "run-existing", "session_id": "ses-main", "primary": True},
        {"run_id": "run-existing", "session_id": "ses-child", "primary": False},
    ]

    logs = [call["params"] for call in client.calls if call["method"] == "session.store_activity_log"]
    child_log = next(log for log in reversed(logs) if log["session_id"] == "ses-child")
    main_log = next(log for log in reversed(logs) if log["session_id"] == "ses-main")

    assert any(part.get("text") == "Subtask result" for message in child_log["messages"] for part in message["parts"])
    assert not any(
        part.get("text") == "Subtask result" for message in main_log["messages"] for part in message["parts"]
    )
    for log in (main_log, child_log):
        assert all(message["info"]["sessionID"] == log["session_id"] for message in log["messages"])
        assert all(part["sessionID"] == log["session_id"] for message in log["messages"] for part in message["parts"])


def test_telemetry_final_comment_can_set_task_status() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1",
        prompt="udelej X",
        adapter="claude",
        run_id="run-existing",
        task_status=4,
        last_message_to_comment=True,
        client=client,
    )

    telemetry.start()
    for event in _stream():
        telemetry.handle(event)
    telemetry.finish()

    assert client.params_for("task.add_agent_comment") == {
        "run_id": "run-existing",
        "body": "Hello",
        "comment_type": "primary",
        "status": 4,
    }


def test_telemetry_final_comment_uses_only_last_text_message() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1",
        prompt="udelej X",
        adapter="claude",
        run_id="run-existing",
        last_message_to_comment=True,
        client=client,
    )

    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    telemetry.handle(AgentEvent("text", {"text": "Starsi odpoved."}))
    telemetry.handle(AgentEvent("reasoning", {"text": "premyslim"}))
    telemetry.handle(AgentEvent("text", {"text": "Final"}))
    telemetry.handle(AgentEvent("text", {"text": "ni odpoved."}))
    telemetry.finish()

    assert client.params_for("task.add_agent_comment")["body"] == "Finalni odpoved."


def test_codex_telemetry_uses_session_provider_and_only_posts_final_answer() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="x", adapter="codex", run_id="run-1", client=client, last_message_to_comment=True
    )
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "thread-1", "provider": "openai", "model": "gpt-5"}))
    telemetry.handle(AgentEvent("text", {"phase": "commentary", "text": "Pracuji…"}))
    telemetry.handle(AgentEvent("text", {"phase": "final_answer", "text": "Hotovo."}))
    telemetry.handle(AgentEvent("step", {"usage": {"input_tokens": 10}}))
    telemetry.finish()
    assert client.transcript()[-1]["info"]["providerID"] == "openai"
    assert client.params_for("task.add_agent_comment")["body"] == "Hotovo."


@pytest.mark.parametrize("with_session", [True, False])
def test_telemetry_marks_failed_run_on_error_result(with_session, capsys) -> None:
    client = FakeClient(results={"task.start_run": {"item": {"id": "run-err"}}})
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", client=client)
    telemetry.start()
    if with_session:
        telemetry.handle(AgentEvent("session", {"session_id": "ses_2"}))
    telemetry.handle(AgentEvent("result", {"is_error": True}))
    telemetry.finish()

    finish = next(c["params"] for c in reversed(client.calls) if c["method"] == "run.adapter_event")
    assert finish["status"] == "failed"
    assert not capsys.readouterr().out


def test_telemetry_disables_itself_when_run_id_missing() -> None:
    client = FakeClient(results={"task.start_run": {"item": {}}})
    errors: list[str] = []
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", client=client, on_error=errors.append)

    assert telemetry.start() is None
    assert telemetry.active is False
    # handle/finish jsou no-op, žádné další RPC se neposílá
    for event in _stream():
        telemetry.handle(event)
    telemetry.finish()
    assert client.methods() == ["task.start_run"]
    assert errors  # ohlásilo, že je telemetrie vypnutá


def test_telemetry_swallows_rpc_errors() -> None:
    client = FakeClient(
        results={"task.start_run": {"item": {"id": "run-1"}}},
        fail_methods={"session.store_activity_log"},
    )
    errors: list[str] = []
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", client=client, on_error=errors.append)
    telemetry.start()
    # nesmí vyhodit výjimku, jen ohlásit přes on_error
    for event in _stream():
        telemetry.handle(event)
    telemetry.finish()
    assert any("session.store_activity_log" in message for message in errors)


def test_telemetry_retries_completed_snapshot_after_transient_store_failure() -> None:
    class FlakyStoreClient(FakeClient):
        failed_completed_snapshot = False

        def call(self, *, method: str, params: dict[str, Any], request_id: Any | None = None) -> Any:
            self.calls.append({"method": method, "params": params})
            has_completed_tool = any(
                part.get("state", {}).get("status") == "completed"
                for message in params.get("messages", [])
                for part in message.get("parts", [])
                if isinstance(part.get("state"), dict)
            )
            if method == "session.store_activity_log" and has_completed_tool and not self.failed_completed_snapshot:
                self.failed_completed_snapshot = True
                from agentiscode.agentis import AgentisJsonRpcError

                raise AgentisJsonRpcError("temporary failure")
            return self.results.get(method, {"ok": True})

    client = FlakyStoreClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", run_id="run-existing", client=client)
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    telemetry.handle(
        AgentEvent("tool", {"id": "t1", "name": "bash", "status": "running", "input": {"command": "true"}})
    )
    telemetry.handle(AgentEvent("tool", {"id": "t1", "status": "completed", "output": "ok"}))
    telemetry.finish()

    completed_calls = [
        call
        for call in client.calls
        if call["method"] == "session.store_activity_log"
        and any(
            part.get("state", {}).get("status") == "completed"
            for message in call["params"]["messages"]
            for part in message["parts"]
            if isinstance(part.get("state"), dict)
        )
    ]
    assert len(completed_calls) == 2


@pytest.mark.parametrize(
    "tool, arguments, title, result",
    [
        ("read", {"path": "Makefile"}, "Makefile", {"status": "completed", "output": "install:", "title": "read"}),
        ("shell", {"command": "false"}, "false", {"status": "error", "error": "exit 1"}),
    ],
)
def test_opencode_v2_tool_use_reaches_agentis(tool, arguments, title, result) -> None:
    # `opencode run --format json` v2 posílá až výsledek, bez předchozího `running`.
    event = {
        "type": "tool_use",
        "sessionID": "ses_1",
        "part": {
            "type": "tool",
            "partID": "prt_1",
            "id": "call_1",
            "tool": tool,
            "state": {"input": arguments, **result},
        },
    }
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", run_id="run-1", client=client)
    telemetry.start()
    translate = _OpenCodeTranslator()
    for native in OpenCodeRunner()._normalize(event):
        for unified in translate(native):
            if unified.type == "tool":
                assert unified.data["title"] == title
            telemetry.handle(unified)

    parts = [p for m in client.transcript("ses_1") for p in m["parts"] if p["type"] == "tool"]
    assert len(parts) == 1
    part = parts[0]
    assert (part["callID"], part["tool"]) == ("call_1", tool)
    assert part["state"]["status"] == result["status"]
    assert arguments.items() <= part["state"]["input"].items()
    if result["status"] == "completed":
        assert part["state"]["title"] == title
        assert part["state"]["output"] == result["output"]
    else:
        assert part["state"]["error"] == result["error"]


def test_opencode_background_wait_updates_last_message_until_resume_or_exit() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", run_id="run-1", client=client)
    telemetry.start()
    runner = OpenCodeRunner()
    translate = _OpenCodeTranslator()

    def send(**event):
        events = []
        for native in runner._normalize({"sessionID": "ses_1", **event}):
            for unified in translate(native):
                events.append(unified)
                telemetry.handle(unified)
        return events

    send(type="text", part={"type": "text", "text": "OK"})
    send(type="step_finish", part={"type": "step-finish", "tokens": {"output": 7}})
    jobs = [{"id": "sh_1", "kind": "shell", "title": "npm run test:browser"}, {"id": "sub", "title": "Review"}]
    wait = send(type="background_wait", jobs=jobs)
    assert wait[0].to_payload()["jobs"][0] == jobs[0]
    messages = client.transcript()
    assert len(messages) == 2
    assert messages[-1]["info"]["background_wait"] == ["npm run test:browser", "Review"]
    assert messages[-1]["info"]["tokens"]["output"] == 7
    send(type="background_wait", jobs=jobs[:1])
    assert client.transcript()[-1]["info"]["background_wait"] == ["npm run test:browser"]
    resume = send(type="step_start", part={"type": "step-start"})
    assert resume[0].to_payload() == {"type": "background_wait", "jobs": []}
    assert "background_wait" not in client.transcript()[-1]["info"]
    send(type="text", part={"type": "text", "text": "Done"})
    send(type="step_finish", part={"type": "step-finish", "tokens": {}})
    send(type="background_wait", jobs=jobs[1:])
    telemetry.finish()
    info = client.transcript()[-1]["info"]
    assert "background_wait" not in info
    assert info["finish"] == "stop"


def test_telemetry_stores_completed_tool_without_running_event() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", run_id="run-existing", client=client)
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    telemetry.handle(
        AgentEvent(
            "tool",
            {
                "id": "t1",
                "name": "bash",
                "status": "completed",
                "input": {"command": "true"},
                "output": "ok",
            },
        )
    )

    messages = [call for call in client.calls if call["method"] == "session.store_activity_log"][-1]["params"][
        "messages"
    ]
    tool = next(part for message in messages for part in message["parts"] if part.get("callID") == "t1")
    assert tool["tool"] == "bash"
    assert tool["state"]["status"] == "completed"
    assert tool["state"]["output"] == "ok"


def test_telemetry_retries_failed_session_binding_on_next_event() -> None:
    class FlakyBindingClient(FakeClient):
        binding_attempts = 0

        def call(self, *, method: str, params: dict[str, Any], request_id: Any | None = None) -> Any:
            self.calls.append({"method": method, "params": params})
            if method == "run.store_session_id":
                self.binding_attempts += 1
                if self.binding_attempts == 1:
                    from agentiscode.agentis import AgentisJsonRpcError

                    raise AgentisJsonRpcError("temporary failure")
            return self.results.get(method, {"ok": True})

    client = FlakyBindingClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", run_id="run-existing", client=client)
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    telemetry.handle(AgentEvent("text", {"session_id": "ses_1", "text": "done"}))

    assert client.binding_attempts == 2
    assert "session.store_activity_log" in client.methods()


def test_telemetry_treats_ok_false_as_failed_store() -> None:
    client = FakeClient(results={"session.store_activity_log": {"ok": False, "error": "run not found"}})
    errors: list[str] = []
    telemetry = AgentisTelemetry(
        task_id="task-1",
        prompt="x",
        adapter="opencode",
        run_id="run-existing",
        client=client,
        on_error=errors.append,
    )
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    attempts_before_finish = client.methods().count("session.store_activity_log")
    telemetry.finish()

    assert client.methods().count("session.store_activity_log") == attempts_before_finish + 1
    assert any("run not found" in message for message in errors)


def test_telemetry_requires_task_id_and_endpoint() -> None:
    with pytest.raises(ValueError, match="task_id"):
        AgentisTelemetry(task_id=" ", prompt="x", adapter="claude", endpoint="http://x")
    with pytest.raises(ValueError, match="endpoint"):
        AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude")


def _background_bash_run(*, notification_status: str | None) -> dict[str, Any]:
    """Prožene reálné Claude stream-json řádky Bashe přesunutého na pozadí všemi vrstvami."""
    from agentiscode.core import _ClaudeTranslator
    from agentiscode.runners.claude import ClaudeCodeClient, ClaudeRunConfig

    lines: list[dict[str, Any]] = [
        {"type": "system", "subtype": "init", "session_id": "ses_bg", "model": "claude-x"},
        {
            "type": "assistant",
            "message": {
                "id": "msg_1",
                "content": [{"type": "tool_use", "id": "toolu_bg", "name": "Bash", "input": {"command": "ultracode run x"}}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_bg",
                        "content": "Command did not complete within its 600s timeout and was moved to the background (ID: b1).",
                        "is_error": False,
                    }
                ]
            },
            "tool_use_result": {"stdout": "", "stderr": "", "interrupted": False, "backgroundTaskId": "b1"},
        },
        # další turn agenta = hranice kroku; nástroj na pozadí se nesmí uzavřít
        {
            "type": "assistant",
            "message": {
                "id": "msg_2",
                "content": [{"type": "text", "text": "Čekám."}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        },
    ]
    if notification_status:
        lines.append(
            {
                "type": "system",
                "subtype": "task_notification",
                "task_id": "b1",
                "tool_use_id": "toolu_bg",
                "status": notification_status,
                "summary": "Background command was stopped",
            }
        )
    lines.append({"type": "result", "session_id": "ses_bg", "usage": {}, "is_error": False})

    native = ClaudeCodeClient(config=ClaudeRunConfig(command="/usr/bin/claude"))
    translate = _ClaudeTranslator()
    client = FakeClient(results={"task.start_run": {"item": {"id": "run-bg"}}})
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", client=client)
    telemetry.start()

    def tool_part() -> dict[str, Any]:
        return next(p for m in client.transcript() for p in m["parts"] if p.get("callID") == "toolu_bg")

    states: list[str] = []
    for line in lines:
        for claude_event in native._normalize(line):
            for event in translate(claude_event):
                telemetry.handle(event)
        if line["type"] == "assistant" and line["message"]["id"] == "msg_2":
            states.append(tool_part()["state"]["status"])
    telemetry.finish()
    return {"running_after_step": states[0], "final": tool_part()["state"]}


def test_telemetry_keeps_backgrounded_bash_running_until_task_notification() -> None:
    result = _background_bash_run(notification_status="completed")

    assert result["running_after_step"] == "running"
    final = result["final"]
    assert final["status"] == "completed"
    assert "moved to the background" in final["output"]
    assert final["metadata"]["background_task_id"] == "b1"


def test_telemetry_marks_stopped_background_bash_as_error() -> None:
    final = _background_bash_run(notification_status="stopped")["final"]

    assert final["status"] == "error"
    assert final["error"] == "Background command was stopped"


def test_telemetry_closes_background_bash_without_notification_at_finish() -> None:
    final = _background_bash_run(notification_status=None)["final"]

    assert final["status"] == "error"


def _is_session_finished(messages: list[dict[str, Any]]) -> bool:
    """Stejná podmínka jako `isRunSessionFinished` ve frontendu Agentisu."""
    info = messages[-1]["info"]
    return info["role"] == "assistant" and bool(info["time"].get("completed")) and info.get("finish") != "tool-calls"


def test_telemetry_marks_session_finished_only_when_agent_ends() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", client=client, run_id="run-1")
    usage = {"usage": {"input_tokens": 1}, "cost_usd": None}

    telemetry.start()
    for event in [
        AgentEvent("session", {"session_id": "ses_1", "model": "m", "cwd": "/w"}),
        AgentEvent("step", usage),
        AgentEvent("tool", {"id": "t1", "name": "Read", "status": "running", "input": {"file_path": "/a"}}),
        AgentEvent("tool", {"id": "t1", "status": "completed", "output": "data"}),
        AgentEvent("step", usage),
        AgentEvent("tool", {"id": "t2", "name": "StructuredOutput", "status": "running", "input": {"a": 1}}),
        AgentEvent("tool", {"id": "t2", "status": "completed", "output": "ok"}),
        AgentEvent("result", {"session_id": "ses_1", "usage": {"input_tokens": 2}, "is_error": False}),
    ]:
        telemetry.handle(event)

    snapshots = client.transcripts()
    assert snapshots
    assert not any(_is_session_finished(snapshot) for snapshot in snapshots)

    telemetry.finish()

    final = client.transcript()
    assert _is_session_finished(final)
    # koncová značka je jen na poslední zprávě, mezikroky dál hlásí pokračování
    assert [m["info"].get("finish") for m in final if m["info"]["role"] == "assistant"] == [
        "tool-calls",
        "tool-calls",
        "stop",
    ]


def _turn(index: int) -> list[AgentEvent]:
    return [
        AgentEvent("text", {"text": f"turn {index}"}),
        AgentEvent("tool", {"id": f"t{index}", "name": "Read", "status": "running", "input": {"file_path": "/a"}}),
        AgentEvent("tool", {"id": f"t{index}", "status": "completed", "output": "data"}),
        AgentEvent("step", {"usage": {"input_tokens": 1, "output_tokens": 1}}),
    ]


def test_telemetry_pushes_only_changed_messages() -> None:
    # Dřív šel s každým eventem celý transcript (O(n²) dat i zápisů v Agentisu).
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", run_id="run-1", client=client)
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    for index in range(5):
        for event in _turn(index):
            telemetry.handle(event)
    telemetry.finish()

    pushes = [c["params"]["messages"] for c in client.calls if c["method"] == "session.store_activity_log"]
    # uživatelský prompt jde jen jednou, hotové turny se už znovu neposílají
    assert sum(1 for push in pushes for m in push if m["info"]["role"] == "user") == 1
    assert max(len(push) for push in pushes) <= 2
    # a přesto se v Agentisu poskládá celý transcript
    final = client.transcript()
    assert [m["info"]["role"] for m in final] == ["user"] + ["assistant"] * 5
    tools = [p for m in final for p in m["parts"] if p.get("type") == "tool"]
    assert [p["state"]["status"] for p in tools] == ["completed"] * 5


def test_telemetry_resends_earlier_message_when_its_tool_finishes_later() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", run_id="run-1", client=client)
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    telemetry.handle(
        AgentEvent("tool", {"id": "t1", "name": "Bash", "status": "running", "input": {}, "message_id": "m1"})
    )
    telemetry.handle(AgentEvent("text", {"text": "mezitím", "message_id": "m2"}))
    telemetry.handle(AgentEvent("tool", {"id": "t1", "status": "completed", "output": "ok"}))

    last_push = [c for c in client.calls if c["method"] == "session.store_activity_log"][-1]["params"]["messages"]
    assert [p["state"]["status"] for m in last_push for p in m["parts"] if p.get("type") == "tool"] == ["completed"]
    telemetry.finish()


def test_telemetry_push_interval_coalesces_event_bursts() -> None:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="x", adapter="opencode", run_id="run-1", client=client, push_interval=30.0
    )
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    for _ in range(200):
        telemetry.handle(AgentEvent("text", {"text": "slovo "}))
    telemetry.finish()

    # nejvýš úvodní push z vlákna + závěrečný flush, ne 200 požadavků
    assert client.methods().count("session.store_activity_log") <= 2
    text = [p["text"] for m in client.transcript() for p in m["parts"] if m["info"]["role"] == "assistant"]
    assert text[0] == "slovo " * 200


def test_telemetry_push_interval_sends_first_change_without_waiting() -> None:
    import time

    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="x", adapter="claude", run_id="run-1", client=client, push_interval=30.0
    )
    telemetry.start()
    telemetry.handle(AgentEvent("session", {"session_id": "ses_1"}))
    telemetry.handle(AgentEvent("tool", {"id": "t1", "name": "Bash", "status": "running", "input": {}}))

    deadline = time.monotonic() + 5.0
    while "session.store_activity_log" not in client.methods() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "session.store_activity_log" in client.methods()
    telemetry.close()


def test_telemetry_shows_running_opencode_tool_and_closes_it_when_run_dies() -> None:
    from agentiscode.runners.opencode import OpenCodeEvent

    translate = _OpenCodeTranslator()
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="opencode", client=client, run_id="run-1")

    def tool(call_id: str, state: dict[str, Any]) -> OpenCodeEvent:
        part = {"type": "tool", "id": call_id, "tool": "shell", "state": {"input": {"command": call_id}, **state}}
        return OpenCodeEvent("part", {"part": part})

    def tool_states() -> list[tuple[str, str]]:
        parts = [part for message in client.transcript() for part in message["parts"]]
        return [(p["callID"], p["state"]["status"]) for p in parts if p["type"] == "tool"]

    def handle(native: OpenCodeEvent) -> None:
        for event in translate(native):
            telemetry.handle(event)

    telemetry.start()
    handle(OpenCodeEvent("session_start", {"session_id": "ses_1"}))
    handle(tool("c1", {"status": "running"}))
    assert tool_states() == [("c1", "running")]
    handle(tool("c1", {"status": "completed", "output": "ok"}))
    # Dokončení doplní tutéž kartu, nezaloží druhou.
    assert tool_states() == [("c1", "completed")]

    handle(tool("c2", {"status": "running"}))
    telemetry.finish()
    assert tool_states() == [("c1", "completed"), ("c2", "error")]


def test_telemetry_keeps_claude_tool_running_until_its_result() -> None:
    from agentiscode.core import _ClaudeTranslator
    from agentiscode.runners.claude import ClaudeCodeClient

    runner, translate = ClaudeCodeClient(), _ClaudeTranslator()
    client = FakeClient()
    telemetry = AgentisTelemetry(task_id="task-1", prompt="x", adapter="claude", client=client, run_id="run-1")

    def feed(raw: dict[str, Any]) -> dict[str, str]:
        for native in runner._normalize(raw):
            for event in translate(native):
                telemetry.handle(event)
        parts = [part for message in client.transcript() for part in message["parts"]]
        return {p["callID"]: p["state"]["status"] for p in parts if p["type"] == "tool"}

    def tool_use(call_id: str) -> dict[str, Any]:
        # Zpráva jen s nástrojem: `usage` (→ `step`) přijde hned s ním.
        block = {"type": "tool_use", "id": call_id, "name": "Bash", "input": {"command": "sleep 15s"}}
        message = {"id": "msg_1", "content": [block], "usage": {"input_tokens": 1, "output_tokens": 1}}
        return {"type": "assistant", "session_id": "s1", "message": message}

    def tool_result(call_id: str) -> dict[str, Any]:
        block = {"type": "tool_result", "tool_use_id": call_id, "content": "ok"}
        return {"type": "user", "session_id": "s1", "message": {"content": [block]}}

    telemetry.start()
    runner._normalize({"type": "system", "subtype": "init", "session_id": "s1"})
    telemetry.handle(AgentEvent("session", {"session_id": "s1", "model": "m", "cwd": "/w"}))
    assert feed(tool_use("t1")) == {"t1": "running"}
    assert feed(tool_use("t2")) == {"t1": "running", "t2": "running"}
    assert feed(tool_result("t2")) == {"t1": "running", "t2": "completed"}
    assert feed(tool_result("t1")) == {"t1": "completed", "t2": "completed"}


def _claude_line(kind: str, block: dict[str, Any], *, parent: str | None = None, agent: str | None = None, msg: str = "") -> dict[str, Any]:
    message: dict[str, Any] = {"role": kind, "content": [block]}
    if kind == "assistant":
        message.update(id=msg, model="haiku" if parent else "opus", usage={"input_tokens": 1, "output_tokens": 1})
    line = {"type": kind, "message": message, "session_id": "ses-main", "parent_tool_use_id": parent}
    return {**line, "agent_id": agent} if agent else line


def _tool_use(tool_id: str, name: str, **tool_input: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def _tool_result(tool_id: str, content: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tool_id, "content": content}


def _run_claude_lines(lines: list[dict[str, Any]]) -> tuple[FakeClient, AgentisTelemetry]:
    client = FakeClient()
    telemetry = AgentisTelemetry(
        task_id="task-1", prompt="Delegate", adapter="claude", run_id="run-1", last_message_to_comment=True, client=client
    )
    telemetry.start()
    runner, translate = ClaudeCodeClient(), _ClaudeTranslator()
    for line in [{"type": "system", "subtype": "init", "session_id": "ses-main", "model": "opus"}, *lines]:
        for native in runner._normalize(line):
            for event in translate(native):
                telemetry.handle(event)
    return client, telemetry


def _tools(client: FakeClient, session_id: str) -> dict[str, dict[str, Any]]:
    return {
        part["callID"]: part
        for message in client.transcript(session_id)
        for part in message["parts"]
        if part["type"] == "tool"
    }


@pytest.mark.parametrize("with_agent_id", [True, False])
def test_claude_parallel_subagents_get_own_sessions_linked_to_their_tool(with_agent_id) -> None:
    a, b = ("agent-a", "agent-b") if with_agent_id else (None, None)
    client, telemetry = _run_claude_lines(
        [
            _claude_line("assistant", _tool_use("call-a", "Agent", description="Walls", prompt="Do walls"), msg="m1"),
            _claude_line("assistant", _tool_use("call-b", "Agent", description="Garage", prompt="Do garage"), msg="m1"),
            # druhý subagent začne dřív a eventy se prokládají
            _claude_line("assistant", _tool_use("bash-b", "Bash", command="b"), parent="call-b", agent=b, msg="m2"),
            _claude_line("assistant", _tool_use("bash-a", "Bash", command="a"), parent="call-a", agent=a, msg="m3"),
            _claude_line("user", _tool_result("bash-b", "out b"), parent="call-b", agent=b),
            _claude_line("user", _tool_result("bash-a", "out a"), parent="call-a", agent=a),
            _claude_line("assistant", {"type": "text", "text": "subagent text"}, parent="call-a", agent=a, msg="m4"),
        ]
    )
    session_a, session_b = a or "call-a", b or "call-b"

    main = _tools(client, "ses-main")
    assert {call: (part["tool"], part["state"]["status"]) for call, part in main.items()} == {
        "call-a": ("task", "running"),
        "call-b": ("task", "running"),
    }
    assert main["call-a"]["state"]["metadata"]["sessionId"] == session_a
    assert main["call-b"]["state"]["metadata"]["sessionId"] == session_b
    assert {call: part["state"]["output"] for call, part in _tools(client, session_a).items()} == {"bash-a": "out a"}
    assert {call: part["state"]["output"] for call, part in _tools(client, session_b).items()} == {"bash-b": "out b"}
    assert client.transcript(session_a)[0]["parts"][0]["text"] == "Do walls"
    assert [c["params"] for c in client.calls if c["method"] == "run.store_session_id"][1:] == [
        {
            "run_id": "run-1",
            "session_id": session_id,
            "primary": False,
            "parent_session_id": "ses-main",
            "title": title,
            "model": "haiku",
        }
        for session_id, title in ((session_b, "Garage"), (session_a, "Walls"))
    ]

    assert not _is_session_finished(client.transcript(session_a))
    for native in ClaudeCodeClient()._normalize(_claude_line("user", _tool_result("call-a", "report"))):
        for event in _ClaudeTranslator()(native):
            telemetry.handle(event)
    assert _is_session_finished(client.transcript(session_a))
    assert _tools(client, "ses-main")["call-a"]["state"]["metadata"]["sessionId"] == session_a

    telemetry.finish()
    assert "task.add_agent_comment" not in client.methods()  # text subagenta není finální odpověď


def test_claude_nested_subagent_and_its_background_bash_stay_in_their_session() -> None:
    launched = _claude_line("user", _tool_result("bash", "started"), parent="call-inner", agent="inner")
    launched["tool_use_result"] = {"backgroundTaskId": "bg-1"}
    client, _ = _run_claude_lines(
        [
            _claude_line("assistant", _tool_use("call-outer", "Agent", prompt="outer"), msg="m1"),
            _claude_line("assistant", _tool_use("call-inner", "Agent", prompt="inner"), parent="call-outer", agent="outer", msg="m2"),
            _claude_line("assistant", _tool_use("bash", "Bash", command="x"), parent="call-inner", agent="inner", msg="m3"),
            launched,
            # konec úlohy na pozadí přijde bez parent_tool_use_id
            {"type": "system", "subtype": "task_notification", "task_id": "bg-1", "tool_use_id": "bash", "status": "completed"},
        ]
    )

    assert _tools(client, "outer")["call-inner"]["state"]["metadata"]["sessionId"] == "inner"
    assert _tools(client, "inner")["bash"]["state"]["status"] == "completed"
    parents = {
        c["params"]["session_id"]: c["params"].get("parent_session_id")
        for c in client.calls
        if c["method"] == "run.store_session_id"
    }
    assert parents == {"ses-main": None, "outer": "ses-main", "inner": "outer"}


def test_subagent_text_is_not_final_output(tmp_path) -> None:
    recorder = OutputRecorder(final_path=str(tmp_path / "final"))
    recorder.handle(AgentEvent("text", {"text": "Answer"}))
    recorder.handle(AgentEvent("text", {"text": "subagent", "parent_tool_use_id": "call-a"}))
    assert recorder.final_text() == "Answer"
