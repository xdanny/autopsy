"""Pi print-mode adapter using the user's model catalog and owned session directories."""

from __future__ import annotations

import json
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from autopsy.agents.base import HarnessCapabilities, HarnessChatRequest, HarnessModel
from autopsy.agents.context import chat_prompt, state_directory
from autopsy.agents.mcp import (
    CHAT_ALLOWED_MCP_TOOLS,
    bundled_skills,
    extract_charts_from_payload,
    mcp_command,
    mcp_environment,
)
from autopsy.agents.process import CLIHarness, EventParser, Invocation, tool_events
from autopsy.store import DatasetStore


class PiEvents(EventParser):
    def __init__(self, session_id: str | None):
        super().__init__(session_id)
        self.streamed = False
        self.has_text = False
        self.break_before_text = False

    def _emit_text(self, value: str) -> dict[str, Any]:
        text = ("\n\n" if self.has_text and self.break_before_text else "") + value
        self.has_text = True
        self.break_before_text = False
        return {"type": "delta", "text": text}

    def events(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        kind = event.get("type")
        if kind == "session" and event.get("id"):
            self.session_id = event["id"]
            yield {"type": "session", "session_id": self.session_id}
        elif kind in {"agent_start", "turn_start", "auto_retry_start", "compaction_start"}:
            self.completed = False
            if kind in {"auto_retry_start", "agent_start"}:
                self.error = None
            yield {
                "type": "status",
                "status": {
                    "agent_start": "starting…",
                    "turn_start": "thinking…",
                    "auto_retry_start": "retrying…",
                    "compaction_start": "compacting context…",
                }[kind],
            }
        elif kind == "message_start":
            self.streamed = False
            if self.has_text:
                self.break_before_text = True
        elif kind == "message_update":
            delta = event.get("assistantMessageEvent") or {}
            subtype = delta.get("type", "")
            if subtype == "text_delta" and delta.get("delta"):
                self.streamed = True
                yield self._emit_text(delta["delta"])
            elif subtype.startswith("thinking_"):
                yield {"type": "status", "status": "thinking…"}
            elif subtype == "toolcall_start":
                if self.has_text:
                    self.break_before_text = True
                yield {
                    "type": "status",
                    "status": f"preparing {delta.get('toolName') or 'tool'}…",
                    "call_id": delta.get("id"),
                }
        elif kind == "message_end":
            message = event.get("message") or {}
            if message.get("role") == "assistant":
                if message.get("stopReason") in {"error", "aborted"}:
                    self.error = message.get("errorMessage") or message["stopReason"]
                if not self.streamed:
                    for part in message.get("content") or []:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "text"
                            and part.get("text")
                        ):
                            yield self._emit_text(part["text"])
                self.streamed = False
        elif kind in {"tool_execution_start", "tool_execution_update", "tool_execution_end"}:
            call_id = event.get("toolCallId")
            name = (event.get("toolName") or "tool").removeprefix("mcp__autopsy__")
            if kind == "tool_execution_start":
                yield from tool_events(name, call_id, event.get("args"))
            if kind == "tool_execution_end":
                for chart in extract_charts_from_payload(event.get("result")):
                    yield {"type": "chart", "chart": chart, "call_id": call_id}
                status = f"{name} failed" if event.get("isError") else "processing tool result…"
            else:
                status = f"running {name}…"
            yield {"type": "status", "status": status, "call_id": call_id}
        elif kind == "agent_end":
            self.completed = not event.get("willRetry", False)
            if self.completed:
                for message in reversed(event.get("messages") or []):
                    if message.get("role") == "assistant":
                        if message.get("stopReason") in {"error", "aborted"}:
                            self.error = message.get("errorMessage") or message["stopReason"]
                        break
        elif kind == "auto_retry_end":
            if event.get("success") is False:
                self.error = event.get("finalError") or "Pi exhausted automatic retries."
            else:
                self.error = None
        elif kind == "agent_settled":
            self.completed = True
            if event.get("aborted"):
                self.error = self.error or "Pi aborted the turn."


def _parse_models(output: str) -> list[HarnessModel]:
    models = []
    header: list[str] = []
    for line in output.splitlines():
        fields = line.split()
        if {"provider", "model", "thinking"}.issubset(fields):
            header = fields
        elif header and len(fields) == len(header):
            row = dict(zip(header, fields, strict=True))
            if row["thinking"] not in {"yes", "no"}:
                continue
            provider, model = row["provider"], row["model"]
            levels = (
                ("off", "minimal", "low", "medium", "high", "xhigh", "max")
                if row["thinking"] == "yes"
                else ()
            )
            models.append(
                HarnessModel(model, f"{provider}/{model}", provider, thinking_levels=levels)
            )
    return models


class PiHarness(CLIHarness):
    harness_id = binary_name = "pi"
    display_name = "Pi"
    capabilities = HarnessCapabilities(thinking_selection=True, skills=True)
    parser = PiEvents

    def _agent_dir(self) -> list[str]:
        directory = getattr(self.settings, "pi_agent_dir", None)
        return ["--agent-dir", str(Path(directory).expanduser())] if directory else []

    async def list_models(self) -> tuple[list[HarnessModel], str | None]:
        return await self.discover_models(
            ["pi", *self._agent_dir(), "--no-extensions", "--no-approve", "--list-models"],
            _parse_models,
        )

    def invocation(
        self, store: DatasetStore, request: HarnessChatRequest, files: ExitStack
    ) -> Invocation:
        root = state_directory(self.settings, "pi", store.slug)
        cwd, sessions = root / "cwd", root / "sessions"
        cwd.mkdir(mode=0o700, exist_ok=True)
        sessions.mkdir(mode=0o700, exist_ok=True)
        skills = files.enter_context(
            tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".md")
        )
        skills.write(bundled_skills())
        skills.flush()
        command = [
            "pi",
            "--mode",
            "json",
            "-p",
            *self._agent_dir(),
            "--session-dir",
            str(sessions),
            *(
                ["--session", request.session_id]
                if request.session_id
                else ["--session-id", str(uuid.uuid4())]
            ),
            "--no-extensions",
            "-e",
            "builtin:mcp",
            "-e",
            str(Path(__file__).with_name("pi_mcp_extension.js")),
            "--no-approve",
            "--no-context-files",
            "--no-prompt-templates",
            "--no-skills",
            "--no-themes",
            "--no-builtin-tools",
            "--tools",
            ",".join(f"mcp__autopsy__{t}" for t in CHAT_ALLOWED_MCP_TOOLS),
            "--append-system-prompt",
            skills.name,
        ]
        if request.model:
            provider, model = request.provider, request.model
            if not provider and "/" in model:
                provider, model = model.split("/", 1)
            if provider:
                command.extend(["--provider", provider])
            command.extend(["--model", model])
        if request.thinking:
            command.extend(["--thinking", request.thinking])
        binary, *args = mcp_command()
        env = {
            "AUTOPSY_MCP_COMMAND": binary,
            "AUTOPSY_MCP_ARGS_JSON": json.dumps(args),
            "AUTOPSY_MCP_ENV_JSON": json.dumps(
                mcp_environment(
                    self.settings,
                    request.server_origin,
                    dataset=store.slug,
                    chat_mode=True,
                )
            ),
        }
        return Invocation(command, cwd, env, chat_prompt(store, request))
