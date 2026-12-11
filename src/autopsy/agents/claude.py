"""Claude Code stream-json adapter and plugin integration."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from autopsy.agents.base import HarnessCapabilities, HarnessChatRequest, HarnessModel
from autopsy.agents.context import chat_prompt
from autopsy.agents.mcp import (
    CHAT_ALLOWED_MCP_TOOLS,
    bundled_skills,
    extract_charts_from_payload,
    mcp_command,
    mcp_environment,
)
from autopsy.agents.process import CLIHarness, EventParser, Invocation, tool_events
from autopsy.store import DatasetStore


class ClaudeEvents(EventParser):
    def __init__(self, session_id: str | None):
        super().__init__(session_id)
        self.emitted_session: str | None = None
        self.partial = False
        self.has_text = False
        self.break_before_text = False
        self.started: set[str] = set()

    def text(self, value: str) -> dict[str, Any]:
        text = ("\n\n" if self.has_text and self.break_before_text else "") + value
        self.has_text = True
        self.break_before_text = False
        return {"type": "delta", "text": text}

    def events(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        if event.get("session_id") and event["session_id"] != self.emitted_session:
            self.session_id = self.emitted_session = event["session_id"]
            yield {"type": "session", "session_id": self.session_id}
        kind = event.get("type")
        if kind == "stream_event":
            inner = event.get("event") or {}
            if inner.get("type") == "message_start":
                self.partial = False
            elif inner.get("type") == "content_block_delta":
                delta = inner.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    self.partial = True
                    yield self.text(delta["text"])
                elif delta.get("type") == "thinking_delta":
                    yield {"type": "status", "status": "thinking…"}
                elif delta.get("type") == "input_json_delta":
                    yield {"type": "status", "status": "preparing tool call…"}
            elif inner.get("type") == "content_block_start":
                part = inner.get("content_block") or {}
                if part.get("type") == "tool_use":
                    yield from tool_events(part.get("name", "tool"), part.get("id"), None)
                    if part.get("id"):
                        self.started.add(part["id"])
                elif part.get("type") == "thinking":
                    yield {"type": "status", "status": "thinking…"}
                elif part.get("type") == "text":
                    self.break_before_text = self.has_text
        elif kind == "assistant":
            if not self.partial and self.has_text:
                self.break_before_text = True
            for part in (event.get("message") or {}).get("content") or []:
                if part.get("type") == "tool_use":
                    name = part.get("name", "tool").removeprefix("mcp__autopsy__")
                    for update in tool_events(name, part.get("id"), part.get("input")):
                        if update["type"] != "tool" or part.get("id") not in self.started:
                            yield update
                    self.break_before_text = self.has_text
                    yield {
                        "type": "status",
                        "status": f"running {name}…",
                        "call_id": part.get("id"),
                    }
                elif part.get("type") == "text" and part.get("text") and not self.partial:
                    yield self.text(part["text"])
            self.partial = False
        elif kind == "user":
            content = (event.get("message") or {}).get("content") or []
            for part in content if isinstance(content, list) else []:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    for chart in extract_charts_from_payload(part):
                        yield {"type": "chart", "chart": chart, "call_id": part.get("tool_use_id")}
                    yield {
                        "type": "status",
                        "status": "processing tool result…",
                        "call_id": part.get("tool_use_id"),
                    }
        elif kind == "result":
            self.completed = True
            if event.get("is_error") or event.get("subtype", "").startswith("error"):
                self.error = str(
                    event.get("result")
                    or event.get("errors")
                    or event.get("subtype")
                    or "Claude turn failed."
                )
            elif event.get("result") and not self.has_text:
                yield self.text(event["result"])


class ClaudeHarness(CLIHarness):
    harness_id = binary_name = "claude"
    display_name = "Claude Code"
    capabilities = HarnessCapabilities(skills=True)
    parser = ClaudeEvents

    async def list_models(self) -> tuple[list[HarnessModel], str | None]:
        aliases = ["sonnet", "opus", "haiku"]
        configured = getattr(self.settings, "agent_model", None)
        if configured and (
            configured.startswith("claude-")
            or getattr(self.settings, "agent_harness", None) == "claude"
        ):
            aliases.insert(0, configured)
        return [
            HarnessModel(alias, alias, source="bundled") for alias in dict.fromkeys(aliases)
        ], None

    def invocation(
        self, store: DatasetStore, request: HarnessChatRequest, files: ExitStack
    ) -> Invocation:
        binary, *args = mcp_command()
        env = mcp_environment(
            self.settings,
            request.server_origin,
            dataset=store.slug,
            chat_mode=True,
        )
        config = files.enter_context(
            tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json")
        )
        json.dump(
            {"mcpServers": {"autopsy": {"command": binary, "args": args, "env": env}}}, config
        )
        config.flush()
        command = [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--mcp-config",
            config.name,
            "--allowedTools",
            ",".join(f"mcp__autopsy__{t}" for t in CHAT_ALLOWED_MCP_TOOLS),
        ]
        root = Path(__file__).resolve().parents[3]
        if (root / ".claude-plugin" / "plugin.json").exists():
            command.extend(["--plugin-dir", str(root)])
        else:
            command.extend(["--append-system-prompt", bundled_skills()])
        if request.session_id:
            command.extend(["--resume", request.session_id])
        if request.model:
            command.extend(["--model", request.model])
        return Invocation(
            command,
            env={"AUTOPSY_URL": env["AUTOPSY_URL"]},
            prompt=chat_prompt(store, request),
        )
