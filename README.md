# agentiscode

`agentiscode` is a standalone command-line wrapper for OpenCode, Codex CLI, Claude Code, and `claude-p`. It normalizes their
streamed events, writes workflow-friendly output files, and can optionally report progress to an Agentis task.

The package is independent from Agentis Adapter. A workflow can use `agentiscode` as one optional step, just like any
other executable; installing the adapter does not install this CLI.

## Installation

`agentiscode` requires Python 3.13. The recommended installation uses
[`pipx`](https://pipx.pypa.io/), which keeps the package in an isolated environment while making the command available
outside the project's Poetry environment.

From the repository root, install it for the current user:

```bash
pipx install --python python3.13 .
pipx ensurepath
agentiscode --help
```

Open a new shell after `pipx ensurepath`. If the command is still not found, add pipx's default binary directory to
`PATH` explicitly:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Add that export to the shell profile used by the processes that need `agentiscode` (for example `~/.profile`). Services
and other non-interactive processes may not load a user shell profile; configure their `PATH` explicitly instead.

To expose the command system-wide through `/usr/local/bin`, install it with a shared pipx location:

```bash
sudo env PIPX_HOME=/opt/pipx PIPX_BIN_DIR=/usr/local/bin \
  pipx install --python "$(command -v python3.13)" .
/usr/local/bin/agentiscode --help
```

The selected runtime executable must also be available in the target process's `PATH`: `opencode` (v2), `codex`,
`claude`, or `claude-p`. For Codex, install `@openai/codex` and run `codex login` before the first use.

For development, keep the Poetry-managed environment instead:

```bash
poetry install
poetry run agentiscode --help
```

## Usage

```bash
agentiscode --adapter opencode --model openai/gpt-5 "fix the failing test"
agentiscode --adapter codex --effort high --session-output thread.txt "fix the failing test"
agentiscode --adapter codex --resume "$(cat thread.txt)" "explain the fix"
agentiscode --adapter claude --model claude-sonnet-4-5 "review the API"
printf '%s' "continue the task" | agentiscode --adapter claude-p --resume SESSION_ID --json
```

Without `--json`, assistant text is written to stdout and activity is written to stderr. With `--json`, stdout is a
stream of flattened JSON Lines objects such as `{"type":"text","text":"..."}`.

Event types: `session`, `text`, `reasoning`, `tool` (`status` `running` → `completed`/`error`), `step` (token
usage), `background_wait` (OpenCode waiting for background jobs), `api_retry` (Claude retrying an API call),
`rate_limit` (Claude subscription limit state: `status`, `resets_at`
unix seconds, `rate_limit_type`), `stderr`, `error`, and exactly one final `result`. For Claude the
`result` also carries the final answer (`result`), `structured_output` (with `--json-schema`), `subtype`, `num_turns`,
`duration_ms` and, on failure, `api_error_status` / `terminal_reason` / `errors`. A `result` with `"synthetic": true`
was computed by the wrapper because the runtime did not emit one (crash, timeout); it is `is_error: true` whenever an
`error` event preceded it.

A `tool` event's `output` is plain text. Image and document blocks (base64 screenshots read through `Read`, PDFs) are
replaced by a short placeholder such as `[image image/jpeg, 210 KB]`.

The `codex` adapter runs `codex exec --json` with the prompt on stdin. It uses `--skip-git-repo-check` and defaults to
`--sandbox workspace-write`. To restrict it to reading files, pass `--extra-args-json '["--sandbox","read-only"]'`.
Use a Codex model name without a provider prefix, or omit `--model` to use the Codex default. Codex reports complete
message items; `commentary` is streamed but excluded from `--final-output` and the final Agentis comment. The thread
ID is the session ID. On resume, Codex can report cumulative token counts for the whole thread in `step` and `result`.

OpenCode v2 reports tool calls through `run --format json` only when they finish. To show a call while it runs,
`agentiscode` also reads tool starts from the OpenCode server (`opencode api GET /api/event`) and emits a `running`
event for calls that take longer than about 0.3 s. This is best-effort: if the event stream is unavailable, and always
with `--standalone`, a call appears only once it is `completed` or `error`.

`agentiscode` waits for `opencode run` to exit before emitting `result`. A successful turn (`idle` with
`succeeded`) can still be followed by results from background commands or subagents and another agent turn.
`background_wait` lists the current `jobs` (`id`, `kind`, `title`); an empty list means the agent resumed.
The final `result` also ends any wait. Agentis displays the job titles while waiting.
While waiting, `agentiscode` checks for failed turns so a background job cannot hide a failure. A persistent
process such as a dev server can keep the run open indefinitely; use `--timeout SECONDS` to limit the whole run.

When Claude ends a turn while a background task (Monitor, background Bash, subagent) is still running, `agentiscode`
keeps the run open. Claude starts another turn when the task reports, and only the last turn's `result` is emitted, with
usage summed over all turns. Claude Code itself limits how long it waits; set `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`
(milliseconds, `0` = no limit) to change that. `--timeout` still applies to the whole run.

Claude reports subagent activity under the main agent's session ID. Events from a subagent therefore carry
`parent_tool_use_id` (the `Agent` call that started it), `agent_id`, and `model`. In Agentis each subagent gets its own
session nested under that call, and its text is never part of the final answer.

When a Claude run fails because the subscription limit is exhausted, the `result` carries `"rate_limited": true`,
`rate_limit_resets_at` (ISO 8601 UTC) and `rate_limit_type`, and the command exits with code `4` (see
[Usage Limits](#usage-limits)).

## Options

| Option | Purpose |
| --- | --- |
| `-a`, `--adapter NAME` | Required runtime: `opencode`, `codex`, `claude`, or `claude-p`; aliases include `oc`, `cloud`, `cc`, and `cp`. |
| `-m`, `--model MODEL` | Model passed to the selected runtime. |
| `-e`, `--effort VALUE` | Claude and Codex `--effort`; for OpenCode appended to the model as `provider/model#variant` (requires `--model`). |
| `--agent NAME` | Named agent or CLI mode. For Codex, sets the Agentis telemetry mode only. |
| `--cwd PATH` | Working directory; defaults to the current directory. |
| `--resume SESSION_ID` | Resume an existing coding-agent session. |
| `--timeout SECONDS` | Whole-run timeout; `0` means no timeout. |
| `--json` | Emit normalized flattened JSON Lines on stdout. |
| `--die-with-parent` | Linux: terminate (as on SIGTERM) when the parent process dies, even by SIGKILL. Default from `$AGENTISCODE_DIE_WITH_PARENT`; ultracode sets it for its agents. |
| `--permission-mode MODE` | Claude only: pass `--permission-mode MODE` instead of the default `--dangerously-skip-permissions`. |
| `--disallowed-tools LIST` | Claude only: comma-separated tools disallowed in addition to `AskUserQuestion` (merged into one `--disallowedTools`). |
| `--extra-args-json JSON` | JSON array of strings appended verbatim to the runtime CLI arguments, e.g. `'["--json-schema","{...}"]'`. |
| `--task-id TASK_ID` | Attach telemetry to an Agentis task and create a run unless `--run-id` is supplied. |
| `--project-id PROJECT_ID` | Append Agentis project context to a new prompt; defaults to `AGENTIS_PROJECT_ID`. |
| `--run-id RUN_ID` | Report into an existing Agentis run; requires `--task-id`. |
| `--task-status STATUS_ID` | Status used by the optional final Agentis comment. |
| `--last-message-to-comment` | Send the final assistant response as a primary Agentis comment. |
| `--primary-session BOOL` | Mark the first session as primary; defaults to `true`. |
| `--session-title TITLE` | Title of the agent's session shown in Agentis (e.g. the name of a workflow subagent). |
| `--parent-session-id SESSION_ID` | Session the agent's session belongs under in Agentis (e.g. the orchestrator that started it). |
| `--agentis-api URL` | Agentis JSON-RPC endpoint; defaults to `AGENTIS_ENDPOINT`. Activity is sent as deltas (only messages changed since the last push), at most once per `$AGENTISCODE_PUSH_INTERVAL` seconds (default `1`; `0` = push every change immediately). |
| `--agentis-timezone TZ` | Time zone of the Agentis server used for the rescheduled start after a usage limit; defaults to `AGENTIS_TIMEZONE`, then the local zone. |
| `--agentis-token TOKEN` | User token; defaults to `AGENTIS_API_TOKEN`, then `AGENTIS_TOKEN`. |
| `--agentis-service-token TOKEN` | Service callback token; defaults to `AGENTIS_SERVICE_TOKEN`. |
| `--final-output PATH` | Write the final contiguous assistant text block to a file. |
| `--session-output PATH` | Write the coding-agent session ID as soon as it is known. |
| `--output-schema PATH` | JSON Schema the final answer must satisfy (see [Structured Output](#structured-output)). |
| `--schema-retries N` | How many times to ask the agent to fix an answer that fails `--output-schema`; defaults to `2`. |
| `PROMPT ...` | Prompt words; when omitted, the prompt is read from stdin. |

For a new session, `--task-id` and `--project-id` are appended to the prompt as `agentis_task_id` and
`agentis_project_id` XML tags. They are not appended when `--resume` is used.

## Termination

On SIGTERM/SIGINT the agent gets SIGTERM and 2 s to clean up, then SIGKILL. After that every remaining descendant gets SIGTERM, then SIGKILL after another 2 s. Descendants are found under agentiscode because it is a child subreaper on Linux. This covers processes that the agent's Bash tool started in their own sessions (for example `ultracode run` and its subagents), which a `killpg` of the agent's group does not reach. The whole shutdown fits into the 5 s grace period that `agentis-workflow` gives a step. A second signal kills the agent immediately.

As a subreaper, `agentiscode` also adopts processes orphaned while the agent is still running. It reaps the finished ones every 5 s, so they do not pile up as zombies during long runs.

## Structured Output

```bash
agentiscode --adapter claude --model claude-sonnet-5-5 \
  --output-schema .agentis/schemas/selection.schema.json \
  --final-output outputs/selection.json < prompt.md
```

`--output-schema` makes the final answer a JSON document validated against the schema:

- Claude and `claude-p` receive the schema natively (`--json-schema`); the answer is taken from `structured_output`.
  The top-level `$schema` key is not forwarded (Claude Code's validator only knows its default draft); local
  validation still honours it.
- Codex receives the schema file via its native `--output-schema` option, including on resume. Use a schema compatible
  with the model's strict structured output format; the final text is parsed as JSON.
- OpenCode has no native support, so the schema is appended to the prompt and the JSON is parsed from the final text
  (Markdown code fences and surrounding prose are tolerated).
- The answer is always validated locally as well. When it does not match, the same session is resumed (`--resume`)
  with the list of validation errors and the agent is asked to answer again, up to `--schema-retries` times.
- `--final-output` then contains the validated, pretty-printed JSON. If the answer still does not match, nothing is
  written and the command exits with code `3`; runtime failures keep exit code `1`.

## Usage Limits

Claude Code reports an exhausted subscription limit (session / weekly) as a `rate_limit_event` with
`status: "rejected"` and `resetsAt`, followed by a synthetic assistant message with `error: "rate_limit"`
(`You've hit your session limit · resets 3:40pm (Europe/Prague)`). `claude-p` forwards the same message from the
transcript including `apiErrorParams.rate_limit_info`; when no exact time is available, it is parsed from the text.
A rejected limit that does not end the run (e.g. covered by overage) is ignored.

Such a run exits with code `4`. With `--task-id`, after the run is closed in Agentis, the task is moved back to
`TODO` (`task.save`, requires `--agentis-token`) with `scheduled_at` set one minute after the limit resets, so the
Agentis auto queue starts it again once the limit is available. `scheduled_at` is sent as a naive time in
`--agentis-timezone`, because Agentis compares it with its local time. Inside a workflow (`--run-id`) the
orchestrator decides about the task afterwards and may still change its status.

## Agentis Reporting

```bash
agentiscode --adapter opencode \
  --task-id "$AGENTIS_TASK_ID" \
  --run-id "$AGENTIS_RUN_ID" \
  --agentis-api "$AGENTIS_ENDPOINT" \
  --final-output .agentis/outputs/final-comment.md \
  --session-output .agentis/outputs/session-id \
  < "$AGENTIS_PROMPT_FILE"
```

Telemetry stores the session ID and activity stream in Agentis. Each tool output or error sent there is cut to 32,000
characters (the start and the end are kept). When `--run-id` is supplied, `agentiscode` does not
finish that run; the workflow orchestrator remains responsible for applying outputs and completing the run.

## Runtime Image

`agent-container/` contains the optional workflow image with `agentiscode`, OpenCode, Claude Code, and related coding
tools. Its build script stages this project into the Docker context and installs the standalone package rather than the
Agentis Adapter:

```bash
./agent-container/build
```

The image is a deployment option for agent-oriented workflows, not a requirement of the Agentis Adapter or this Python
package.

## Development

```bash
poetry run pytest -q
poetry run ruff check .
poetry build
```
