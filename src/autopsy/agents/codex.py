"""Codex exec JSONL adapter."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import ExitStack
from typing import Any

from autopsy.agents.base import HarnessCapabilities, HarnessChatRequest, HarnessModel
from autopsy.agents.context import chat_prompt, state_directory
from autopsy.agents.mcp import (
    CHAT_ALLOWED_MCP_TOOLS,
    extract_charts_from_payload,
    mcp_command,
    mcp_environment,
)
from autopsy.agents.process import CLIHarness, EventParser, Invocation, tool_events
from autopsy.store import DatasetStore


class CodexEvents(EventParser):
    def __init__(self, session_id: str | None):
        super().__init__(session_id)
        self.started: set[str] = set()
        self.has_text = False

    def events(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        kind = event.get("type")
        if kind == "thread.started":
            self.session_id = event.get("thread_id")
            yield {"type": "session", "session_id": self.session_id}
        elif kind == "turn.started":
            yield {"type": "status", "status": "thinking…"}
        elif kind in {"error", "turn.failed"}:
            error = event.get("error") or event.get("message") or "Codex turn failed."
            self.error = str(error.get("message", error) if isinstance(error, dict) else error)
        elif kind == "turn.completed":
            self.completed = True
        elif kind in {"item.started", "item.completed"}:
            item = event.get("item") or {}
            subtype = item.get("type")
            if subtype == "mcp_tool_call":
                ident = item.get("id")
                name = item.get("tool") or "tool"
                if ident not in self.started:
                    yield from tool_events(name, ident, item.get("arguments"))
                    if ident:
                        self.started.add(ident)
                if kind == "item.completed":
                    for chart in extract_charts_from_payload(item.get("result")):
                        yield {"type": "chart", "chart": chart, "call_id": ident}
                    yield {"type": "status", "status": "processing tool result…", "call_id": ident}
                else:
                    yield {"type": "status", "status": f"running {name}…", "call_id": ident}
            elif subtype == "agent_message" and kind == "item.completed" and item.get("text"):
                prefix = "\n\n" if self.has_text else ""
                self.has_text = True
                yield {"type": "delta", "text": prefix + item["text"]}
            elif subtype == "reasoning":
                yield {"type": "status", "status": "thinking…"}
            elif subtype == "error":
                yield {"type": "status", "status": str(item.get("message") or "Codex notice")}


def _parse_models(output: str) -> list[HarnessModel]:
    catalog = json.loads(output)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("models"), list):
        raise ValueError("Invalid Codex model catalog.")
    return [
        HarnessModel(
            row["slug"],
            row.get("display_name") or row["slug"],
            source="bundled",
            thinking_levels=tuple(
                level["effort"]
                for level in row.get("supported_reasoning_levels", [])
                if isinstance(level, dict) and level.get("effort")
            ),
        )
        for row in catalog["models"]
        if isinstance(row, dict) and row.get("slug") and row.get("visibility", "list") == "list"
    ]


class CodexHarness(CLIHarness):
    harness_id = binary_name = "codex"
    display_name = "Codex"
    capabilities = HarnessCapabilities(streaming_deltas=False, thinking_selection=True)
    parser = CodexEvents

    async def list_models(self) -> tuple[list[HarnessModel], str | None]:
        return await self.discover_models(["codex", "debug", "models", "--bundled"], _parse_models)

    def invocation(
        self, store: DatasetStore, request: HarnessChatRequest, files: ExitStack
    ) -> Invocation:
        cwd = state_directory(self.settings, "codex", store.slug) / "cwd"
        cwd.mkdir(mode=0o700, exist_ok=True)
        binary, *args = mcp_command()
        env = mcp_environment(
            self.settings,
            request.server_origin,
            dataset=store.slug,
            chat_mode=True,
        )
        command = [
            "codex",
            "exec",
            "--json",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "-C",
            str(cwd),
            "-s",
            "read-only",
        ]
        for key, value in {
            "command": binary,
            "args": args,
            "env_vars": list(env),
            "required": True,
            "tool_timeout_sec": 600,
            "enabled_tools": list(CHAT_ALLOWED_MCP_TOOLS),
            "default_tools_approval_mode": "approve",
        }.items():
            command.extend(
                ["-c", f"mcp_servers.autopsy.{key}={json.dumps(value, ensure_ascii=False)}"]
            )
        if request.model:
            command.extend(["-m", request.model])
        if request.thinking:
            command.extend(["-c", "model_reasoning_effort=" + json.dumps(request.thinking)])
        if request.session_id:
            command.extend(["resume", request.session_id])
        command.append("-")
        return Invocation(command, cwd, env, chat_prompt(store, request))
