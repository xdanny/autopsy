"""Compatibility interface for existing Claude runner and dataset helpers."""

from __future__ import annotations

import shutil
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from autopsy.agents import (
    AgentHarnessError,
    AgentHarnessRegistry,
    AgentManager,
    BaseAgentHarness,
    HarnessCapabilities,
    HarnessChatRequest,
    HarnessModel,
    HarnessStatus,
    PreparedChatTurn,
    default_registry,
)
from autopsy.agents.claude import ClaudeHarness
from autopsy.agents.context import (
    build_agent_context,
    build_charts_payload,
    propose_axial_codes_with_agent,
)
from autopsy.agents.mcp import extract_charts_from_payload
from autopsy.config import Settings
from autopsy.loop import ErrorAnalysisLoop
from autopsy.store import DatasetStore

__all__ = [
    "AgentHarnessError",
    "AgentHarnessRegistry",
    "AgentManager",
    "BaseAgentHarness",
    "HarnessCapabilities",
    "HarnessChatRequest",
    "HarnessModel",
    "HarnessStatus",
    "PreparedChatTurn",
    "default_registry",
    "ClaudeCodeAgentRunner",
    "_charts_from_tool_results",
    "build_agent_context",
    "build_charts_payload",
    "propose_axial_codes_with_agent",
]


def _charts_from_tool_results(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    return extract_charts_from_payload(
        [part for part in content if isinstance(part, dict) and part.get("type") == "tool_result"]
    )


class ClaudeCodeAgentRunner:
    def __init__(self, settings: Settings, loop: ErrorAnalysisLoop) -> None:
        self.settings = settings
        self.loop = loop
        self._harness = ClaudeHarness(settings, loop)

    @staticmethod
    def status() -> dict[str, Any]:
        path = shutil.which("claude")
        return {
            "claude_cli_available": bool(path),
            "claude_path": path,
            "mcp_available": bool(shutil.which("autopsy-mcp")),
        }

    async def chat_stream(
        self,
        store: DatasetStore,
        *,
        message: str,
        session_id: str | None = None,
        panel_path: str | None = None,
        server_origin: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        request = HarnessChatRequest(
            message, session_id, panel_path, server_origin, include_context=session_id is None
        )
        async with aclosing(self._harness.chat_stream(store, request)) as stream:
            async for event in stream:
                yield event
