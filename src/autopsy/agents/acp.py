"""Run an Agent Client Protocol agent on owned stdio pipes."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import acp
from acp import schema
from anyio import CancelScope

from autopsy.agents.base import (
    BaseAgentHarness,
    HarnessCapabilities,
    HarnessChatRequest,
    HarnessModel,
    HarnessStatus,
)
from autopsy.agents.context import chat_prompt, state_directory, storage_state_root
from autopsy.agents.mcp import (
    CHAT_ALLOWED_MCP_TOOLS,
    bundled_skills,
    extract_charts_from_payload,
    mcp_command,
    mcp_environment,
)
from autopsy.agents.process import _collect_stderr, _reap_descendants, stop_managed_process
from autopsy.config import Settings
from autopsy.loop import ErrorAnalysisLoop
from autopsy.store import DatasetStore


def _opencode_permission_config() -> str:
    # Route all non-Autopsy tools through ACP request_permission (which denies them fail-closed)
    # without stripping built-in tool schemas that OpenCode's gateway requires.
    rules = {"*": "ask", **{f"autopsy_{tool}": "allow" for tool in CHAT_ALLOWED_MCP_TOOLS}}
    return json.dumps({"permission": rules})


@dataclass(frozen=True)
class AcpHarnessSpec:
    harness_id: str
    display_name: str
    command: tuple[str, ...]
    fallback_commands: tuple[tuple[str, ...], ...] = ()
    include_skills_in_prompt: bool = True
    handshake_timeout_s: float = 15.0
    model_discovery_timeout_s: float = 20.0
    launch_env: tuple[tuple[str, str], ...] = ()


BUILTIN_ACP_SPECS: tuple[AcpHarnessSpec, ...] = (
    AcpHarnessSpec("pi-acp", "Pi (ACP)", ("pi-acp",)),
    AcpHarnessSpec(
        "opencode",
        "OpenCode (ACP)",
        ("opencode", "acp", "--pure"),
        launch_env=(("OPENCODE_CONFIG_CONTENT", _opencode_permission_config()),),
    ),
    AcpHarnessSpec("gemini", "Gemini CLI (ACP)", ("gemini", "--acp")),
    AcpHarnessSpec("codex-acp", "Codex (ACP)", ("codex-acp",)),
    AcpHarnessSpec(
        "claude-acp", "Claude Code (ACP)", ("claude-agent-acp",), (("claude-code-acp",),)
    ),
)


def parse_acp_harnesses_config(raw: str | None) -> list[AcpHarnessSpec]:
    if raw is None or raw == "":
        return []
    data = json.loads(raw)
    if isinstance(data, dict):
        entries = [
            (key, value if isinstance(value, dict) else {"command": value})
            for key, value in data.items()
        ]
    elif isinstance(data, list) and all(isinstance(item, dict) for item in data):
        entries = [(item.get("id"), item) for item in data]
    else:
        raise ValueError("ACP harnesses must be a JSON object or a list of harness definitions.")
    specs = []
    ids = set()
    for key, item in entries:
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", key)
            or key == "auto"
        ):
            raise ValueError(f"Invalid ACP harness ID: {key!r}")
        if key in ids:
            raise ValueError(f"Duplicate ACP harness ID: {key!r}")
        ids.add(key)
        command = item.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(arg, str) and arg.strip() and "\0" not in arg for arg in command)
        ):
            raise ValueError(f"ACP harness {key} requires a non-empty command argument list.")
        name = item.get("display_name", key)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid display name for ACP harness {key}.")
        raw_env = item.get("env", {})
        if not isinstance(raw_env, dict) or not all(
            isinstance(k, str)
            and k
            and "\0" not in k
            and isinstance(v, str)
            and "\0" not in v
            for k, v in raw_env.items()
        ):
            raise ValueError(f"Invalid env map for ACP harness {key}.")
        specs.append(AcpHarnessSpec(key, name, tuple(command), launch_env=tuple(raw_env.items())))
    return specs


def _strip_autopsy_prefix(name: str) -> str:
    for prefix in (
        "mcp__autopsy__",
        "autopsy__",
        "autopsy_",
        "autopsy:",
        "autopsy/",
        "autopsy.",
        "mcp:autopsy:",
    ):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _display_tool_name(call) -> str:
    return _strip_autopsy_prefix(call.name if call.name is not None else (call.title or ""))


def _permission_tool_name(call) -> str | None:
    """Extract only programmatic tool identity for authorization; never trust display title."""
    if isinstance(call.name, str) and call.name.strip():
        return _strip_autopsy_prefix(call.name.strip())
    meta = getattr(call, "field_meta", None)
    if isinstance(meta, dict):
        for candidate in (
            meta.get("toolName"),
            meta.get("tool_name"),
            meta.get("claudeCode", {}).get("toolName")
            if isinstance(meta.get("claudeCode"), dict)
            else None,
            meta.get("mcp", {}).get("toolName") if isinstance(meta.get("mcp"), dict) else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return _strip_autopsy_prefix(candidate.strip())
    return None


class _Client(acp.Client):
    def __init__(self):
        self.accept_updates = False
        self.session_id: str | None = None
        self.queue = asyncio.Queue()

    async def session_update(self, session_id, update, **kwargs):
        if self.accept_updates and session_id == self.session_id:
            self.queue.put_nowait(update)

    async def request_permission(self, options, session_id, tool_call, **kwargs):
        args = tool_call.raw_input
        prog_name = _permission_tool_name(tool_call)
        allowed = (
            self.accept_updates
            and session_id == self.session_id
            and tool_call.kind not in {"edit", "delete", "move"}
            and prog_name in CHAT_ALLOWED_MCP_TOOLS
            and (args is None or isinstance(args, dict))
            and not {
                "command",
                "cmd",
                "file_path",
                "filePath",
                "path",
                "shell",
                "argv",
            }.intersection(args or ())
        )
        kinds = ("reject_once", "reject_always")
        if allowed:
            kinds = ("allow_once", "allow_always", *kinds)
        for kind in kinds:
            for option in options:
                if option.kind == kind:
                    return schema.RequestPermissionResponse(
                        outcome=schema.AllowedOutcome(
                            outcome="selected", option_id=option.option_id
                        )
                    )
        return schema.RequestPermissionResponse(outcome=schema.DeniedOutcome(outcome="cancelled"))

    async def read_text_file(self, **kwargs):
        raise acp.RequestError.method_not_found("fs/read_text_file")

    async def write_text_file(self, **kwargs):
        raise acp.RequestError.method_not_found("fs/write_text_file")

    async def create_terminal(self, **kwargs):
        raise acp.RequestError.method_not_found("terminal/create")

    async def terminal_output(self, **kwargs):
        raise acp.RequestError.method_not_found("terminal/output")

    async def wait_for_terminal_exit(self, **kwargs):
        raise acp.RequestError.method_not_found("terminal/wait_for_exit")

    async def kill_terminal(self, **kwargs):
        raise acp.RequestError.method_not_found("terminal/kill")

    async def release_terminal(self, **kwargs):
        raise acp.RequestError.method_not_found("terminal/release")


class _HandshakeReader(asyncio.StreamReader):
    """The SDK skips malformed frames. During startup they usually mean interactive login."""

    def __init__(self, source: asyncio.StreamReader):
        super().__init__()
        self.source = source
        self.check_frames = True
        self.error: str | None = None

    async def readuntil(self, separator=b"\n"):
        if not self.check_frames:
            return await self.source.readuntil(separator)
        # Some interactive CLIs leave the cursor on the same line as the question.
        first = await self.source.readexactly(1)
        while first in (b" ", b"\t", b"\r"):
            first = await self.source.readexactly(1)
        if first == separator:
            return first
        if first == b"{":
            try:
                line = first + await self.source.readuntil(separator)
            except asyncio.IncompleteReadError as exc:
                line = first + exc.partial
            except asyncio.LimitOverrunError:
                self.error = "ACP startup frame exceeded the 10 MiB limit."
                raise asyncio.IncompleteReadError(b"", None) from None
            try:
                frame = json.loads(line)
            except ValueError:
                frame = None
            if (
                isinstance(frame, dict)
                and frame.get("jsonrpc") == "2.0"
                and ("method" in frame or "id" in frame and ("result" in frame or "error" in frame))
            ):
                return line
        self.error = (
            "Agent printed non-JSON-RPC output during ACP startup. Check its login and ACP command."
        )
        raise asyncio.IncompleteReadError(b"", None)

    async def readexactly(self, n):
        return await self.source.readexactly(n)


def _select_options(session):
    model = thinking = None
    for option in session.config_options or ():
        if isinstance(option, schema.SessionConfigOptionSelect):
            if option.category == "model" or option.id == "model":
                model = option
            elif option.category == "thought_level" or option.id in {
                "thought_level",
                "reasoning_effort",
                "thinking",
            }:
                thinking = option
    return model, thinking


def _choices(option):
    if option is not None:
        for entry in option.options:
            if isinstance(entry, schema.SessionConfigSelectGroup):
                for choice in entry.options:
                    yield entry.name, choice
            else:
                yield None, entry


class _Events:
    def __init__(self):
        self.last_status = None
        self.has_text = False
        self.paragraph = False
        self.tools = {}
        self.sql_seen = set()
        self.charts_seen = set()

    def status(self, value, call_id=None):
        if self.last_status != (value, call_id):
            self.last_status = (value, call_id)
            event = {"type": "status", "status": value}
            if call_id is not None:
                event["call_id"] = call_id
            yield event

    def events(self, update) -> Iterator[dict[str, Any]]:
        if isinstance(update, schema.AgentMessageChunk):
            if isinstance(update.content, schema.TextContentBlock) and update.content.text:
                yield from self.status("streaming…")
                prefix = "\n\n" if self.has_text and self.paragraph else ""
                self.has_text = True
                self.paragraph = False
                yield {"type": "delta", "text": prefix + update.content.text}
        elif isinstance(update, schema.AgentThoughtChunk):
            self.paragraph = True
            yield from self.status("thinking…")
        elif isinstance(update, (schema.ToolCallStart, schema.ToolCallProgress)):
            self.paragraph = True
            call_id = update.tool_call_id
            name = self.tools.get(call_id) or _display_tool_name(update) or "tool"
            identity = {"name": name, "call_id": call_id}
            if call_id not in self.tools:
                self.tools[call_id] = name
                yield {"type": "tool", **identity}
            sql = update.raw_input.get("sql") if isinstance(update.raw_input, dict) else None
            if isinstance(sql, str) and sql.strip() and (call_id, sql.strip()) not in self.sql_seen:
                self.sql_seen.add((call_id, sql.strip()))
                yield {"type": "tool_sql", **identity, "sql": sql.strip()}
            status = {"completed": f"finished {name}", "failed": f"{name} failed"}
            yield from self.status(status.get(update.status, f"running {name}…"), call_id)
            charts = extract_charts_from_payload(update.raw_output)
            for block in update.content or ():
                payload = (
                    block.model_dump()
                    if isinstance(block, schema.ContentToolCallContent)
                    else block
                )
                charts.extend(extract_charts_from_payload(payload))
            for chart in charts:
                key = (call_id, chart["title"], chart["sql"])
                if key not in self.charts_seen:
                    self.charts_seen.add(key)
                    yield {"type": "chart", "chart": chart, "call_id": call_id}


async def _wait_for_leader_exit(proc: asyncio.subprocess.Process) -> int:
    """Resolve once the leader exits, even if a detached helper still holds inherited pipes."""
    while proc.returncode is None:
        await asyncio.sleep(0.05)
    return proc.returncode


async def _await_or_exit(coro, proc: asyncio.subprocess.Process, label: str):
    """Await an ACP RPC while ensuring leader process exit wakes it even if helpers hold stdout."""
    req_task = asyncio.create_task(coro)
    exit_task = asyncio.create_task(_wait_for_leader_exit(proc))
    try:
        done, _ = await asyncio.wait(
            {req_task, exit_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if req_task in done:
            return req_task.result()
        with suppress(TimeoutError):
            return await asyncio.wait_for(asyncio.shield(req_task), timeout=0.05)
        req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)
        raise RuntimeError(f"{label} exited unexpectedly (exit code {proc.returncode}).")
    finally:
        for pending in (req_task, exit_task):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(req_task, exit_task, return_exceptions=True)


class AcpAgentHarness(BaseAgentHarness):
    def __init__(
        self, settings: Settings, loop: ErrorAnalysisLoop | None = None, *, spec: AcpHarnessSpec
    ):
        super().__init__(settings, loop)
        self.spec = spec
        self.harness_id = spec.harness_id
        self.display_name = spec.display_name
        self.binary_name = spec.command[0]
        self._model_lock = asyncio.Lock()
        self._model_cache: tuple[float, list[HarnessModel]] | None = None
        self._negotiated_resume: bool | None = None

    def _command(self):
        for command in (self.spec.command, *self.spec.fallback_commands):
            if path := shutil.which(command[0]):
                return command, path
        return self.spec.command, None

    def status(self) -> HarnessStatus:
        command, path = self._command()
        names = ", ".join(c[0] for c in (self.spec.command, *self.spec.fallback_commands))
        return HarnessStatus(
            self.harness_id,
            self.display_name,
            command[0],
            path,
            bool(path),
            None if path else f"No ACP executable found on PATH ({names}).",
            HarnessCapabilities(
                session_resume=self._negotiated_resume
                if self._negotiated_resume is not None
                else True,
                skills=self.spec.include_skills_in_prompt,
            ),
        )

    @asynccontextmanager
    async def _connection(self, cwd: Path, client: _Client):
        command, path = self._command()
        if path is None:
            raise RuntimeError(self.status().reason)
        env = os.environ.copy()
        if self.spec.launch_env:
            env.update(self.spec.launch_env)
        proc = await asyncio.create_subprocess_exec(
            path,
            *command[1:],
            cwd=cwd,
            env=env,
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=10 * 1024 * 1024,
        )
        assert proc.stdin and proc.stdout and proc.stderr
        stderr = asyncio.create_task(_collect_stderr(proc.stderr))
        reap = asyncio.create_task(_reap_descendants(proc))
        reader = _HandshakeReader(proc.stdout)
        conn = None
        cancelled_session = False
        try:
            try:
                conn = acp.connect_to_agent(client, proc.stdin, reader)
                yield conn, reader, proc
            except (GeneratorExit, asyncio.CancelledError):
                if conn is not None and client.session_id is not None:
                    cancelled_session = True
                    with CancelScope(shield=True), suppress(Exception):
                        await asyncio.wait_for(
                            conn.cancel(session_id=client.session_id), timeout=1.5
                        )
                raise
            finally:
                with CancelScope(shield=True):
                    if conn is not None:
                        with suppress(Exception):
                            await asyncio.wait_for(conn.close(), timeout=1.0)
                    if cancelled_session:
                        # Give the peer a chance to process session/cancel and EOF before SIGTERM.
                        with suppress(TimeoutError):
                            await asyncio.wait_for(proc.wait(), timeout=0.25)
                    await stop_managed_process(proc, stderr, (reap,))
        except Exception as exc:
            detail = reader.error or str(exc) or type(exc).__name__
            if isinstance(exc, ConnectionError) and not reader.error:
                detail = f"ACP connection closed before the request completed (exit code {proc.returncode})."
            tail = (
                stderr.result()
                if stderr.done() and not stderr.cancelled() and stderr.exception() is None
                else ""
            )
            raise RuntimeError(f"{detail}\n{tail}" if tail else detail) from exc

    async def _session(self, conn, reader, proc, cwd, servers, sid, timeout):
        try:
            async with asyncio.timeout(timeout):
                init = await _await_or_exit(
                    conn.initialize(
                        protocol_version=acp.PROTOCOL_VERSION,
                        client_capabilities=schema.ClientCapabilities(),
                        client_info=schema.Implementation(name="autopsy", version="0.1.0"),
                    ),
                    proc,
                    self.display_name,
                )
                if init.protocol_version != acp.PROTOCOL_VERSION:
                    raise RuntimeError(f"Unsupported ACP protocol version {init.protocol_version}.")
                can_resume = bool(getattr(init.agent_capabilities, "load_session", False))
                self._negotiated_resume = can_resume
                if sid is None:
                    session = await _await_or_exit(
                        conn.new_session(cwd=str(cwd), mcp_servers=servers),
                        proc,
                        self.display_name,
                    )
                else:
                    if not can_resume:
                        raise RuntimeError(
                            f"{self.display_name} does not support loading sessions."
                        )
                    session = await _await_or_exit(
                        conn.load_session(cwd=str(cwd), mcp_servers=servers, session_id=sid),
                        proc,
                        self.display_name,
                    )
        except TimeoutError as exc:
            raise RuntimeError(
                f"{self.display_name} ACP startup timed out after {timeout:g}s."
            ) from exc
        reader.check_frames = False
        return session, can_resume

    async def list_models(self) -> tuple[list[HarnessModel], str | None]:
        async with self._model_lock:
            if self._model_cache and self._model_cache[0] > time.monotonic():
                return list(self._model_cache[1]), None
            try:
                cwd = storage_state_root(self.settings) / "_agent_state" / "_probe"
                cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
                async with self._connection(cwd, _Client()) as (conn, reader, proc):
                    session, _ = await self._session(
                        conn, reader, proc, cwd, [], None, self.spec.model_discovery_timeout_s
                    )
                    model, thinking = _select_options(session)
                    levels = tuple(choice.value for _, choice in _choices(thinking))
                    models = []
                    for group, choice in _choices(model):
                        provider = group or (
                            choice.value.partition("/")[0] if "/" in choice.value else None
                        )
                        models.append(
                            HarnessModel(
                                choice.value,
                                choice.name or choice.value,
                                provider,
                                thinking_levels=levels,
                            )
                        )
                    if not models:
                        raise ValueError(f"{self.display_name} reported no available models.")
            except (OSError, ValueError, RuntimeError) as exc:
                return [], str(exc)
            self._model_cache = time.monotonic() + 60, models
            return list(models), None

    async def chat_stream(
        self, store: DatasetStore, request: HarnessChatRequest
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"type": "status", "status": f"starting {self.display_name}…"}
        try:
            cwd = state_directory(self.settings, self.harness_id, store.slug)
            binary, *args = mcp_command()
            env = mcp_environment(
                self.settings, request.server_origin, dataset=store.slug, chat_mode=True
            )
            server = schema.McpServerStdio(
                name="autopsy",
                command=binary,
                args=args,
                env=[schema.EnvVariable(name=k, value=v) for k, v in env.items()],
            )
            client = _Client()
            async with self._connection(cwd, client) as (conn, reader, proc):
                session, can_resume = await self._session(
                    conn,
                    reader,
                    proc,
                    cwd,
                    [server],
                    request.session_id,
                    self.spec.handshake_timeout_s,
                )
                sid = request.session_id if request.session_id is not None else session.session_id
                client.session_id = sid
                yield {"type": "session", "session_id": sid, "resumable": can_resume}
                model, thinking = _select_options(session)
                if request.model:
                    value = request.model
                    values = {choice.value for _, choice in _choices(model)}
                    qualified = f"{request.provider}/{value}"
                    if value not in values and request.provider and qualified in values:
                        value = qualified
                    result = await _await_or_exit(
                        conn.set_config_option(
                            config_id=model.id if model else "model", session_id=sid, value=value
                        ),
                        proc,
                        self.display_name,
                    )
                    if result.config_options:
                        _, thinking = _select_options(result)
                if request.thinking and thinking:
                    await _await_or_exit(
                        conn.set_config_option(
                            config_id=thinking.id, session_id=sid, value=request.thinking
                        ),
                        proc,
                        self.display_name,
                    )
                text = chat_prompt(store, request)
                if self.spec.include_skills_in_prompt and request.include_context:
                    text = bundled_skills() + "\n\n" + text
                client.accept_updates = True
                task = asyncio.create_task(
                    conn.prompt(
                        session_id=sid, prompt=[schema.TextContentBlock(type="text", text=text)]
                    )
                )
                # The SDK awaits in-flight session_update handlers before prompt() returns.
                task.add_done_callback(lambda _: client.queue.put_nowait(None))
                leader_exited: list[int | None] = []

                async def _watch_leader() -> None:
                    rc = await _wait_for_leader_exit(proc)
                    if not task.done():
                        await asyncio.sleep(0.05)
                        if not task.done():
                            leader_exited.append(rc)
                            task.cancel()

                leader_task = asyncio.create_task(_watch_leader())
                events = _Events()
                try:
                    while (update := await client.queue.get()) is not None:
                        for event in events.events(update):
                            yield event
                    if leader_exited:
                        raise RuntimeError(
                            f"{self.display_name} exited before completing the turn (exit code {leader_exited[0]})."
                        )
                    response = await task
                finally:
                    with CancelScope(shield=True):
                        client.accept_updates = False
                        leader_task.cancel()
                        task.cancel()
                        await asyncio.gather(leader_task, task, return_exceptions=True)
            if response.stop_reason in {"end_turn", "max_tokens", "max_turn_requests"}:
                yield {"type": "done", "session_id": sid, "resumable": can_resume}
            else:
                yield {
                    "type": "error",
                    "error": f"{self.display_name} stopped ({response.stop_reason}).",
                }
        except (OSError, ValueError, RuntimeError) as exc:
            yield {"type": "error", "error": str(exc)}
