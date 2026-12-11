"""Contracts shared by the built-in and third-party agent harnesses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar

from autopsy.config import Settings
from autopsy.loop import ErrorAnalysisLoop
from autopsy.store import DatasetStore


@dataclass(frozen=True)
class HarnessCapabilities:
    streaming_deltas: bool = True
    session_resume: bool = True
    model_selection: bool = True
    thinking_selection: bool = False
    mcp_tools: bool = True
    skills: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HarnessStatus:
    id: str
    display_name: str
    binary_name: str
    path: str | None
    available: bool
    reason: str | None = None
    capabilities: HarnessCapabilities = field(default_factory=HarnessCapabilities)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HarnessModel:
    id: str
    label: str
    provider: str | None = None
    source: str = "discovered"
    thinking_levels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "thinking_levels": list(self.thinking_levels)}


@dataclass(frozen=True)
class HarnessChatRequest:
    message: str
    session_id: str | None = None
    panel_path: str | None = None
    server_origin: str | None = None
    model: str | None = None
    provider: str | None = None
    thinking: str | None = None
    include_context: bool = True


class AgentHarnessError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class BaseAgentHarness(ABC):
    harness_id: ClassVar[str]
    display_name: ClassVar[str]
    binary_name: ClassVar[str]

    def __init__(self, settings: Settings, loop: ErrorAnalysisLoop | None = None) -> None:
        self.settings = settings
        self.loop = loop

    @abstractmethod
    def status(self) -> HarnessStatus: ...

    @abstractmethod
    async def list_models(self) -> tuple[list[HarnessModel], str | None]: ...

    @abstractmethod
    def chat_stream(
        self, store: DatasetStore, request: HarnessChatRequest
    ) -> AsyncIterator[dict[str, Any]]: ...
