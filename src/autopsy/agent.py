"""Compatibility interface for existing Claude runner and dataset helpers."""

from __future__ import annotations

import shutil
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any

from autopsy.agents import (
    BUILTIN_ACP_SPECS,
    AcpAgentHarness,
    AcpHarnessSpec,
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
    parse_acp_harnesses_config,
)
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
    "BUILTIN_ACP_SPECS",
    "AcpAgentHarness",
    "AcpHarnessSpec",
    "parse_acp_harnesses_config",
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
        self._manager = AgentManager(settings, loop)

    @staticmethod
    def status() -> dict[str, Any]:
        path = (
            shutil.which("claude-agent-acp")
            or shutil.which("claude-code-acp")
            or shutil.which("claude")
        )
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
        stream = self._manager.chat_stream(
            store,
            harness="claude-acp",
            message=message,
            session_id=session_id,
            panel_path=panel_path,
            server_origin=server_origin,
        )
        async with aclosing(stream):
            async for event in stream:
                yield event
