"""Registration and opt-in Python entry-point discovery."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib.metadata import entry_points

from autopsy.agents.acp import BUILTIN_ACP_SPECS, AcpAgentHarness, parse_acp_harnesses_config
from autopsy.agents.base import AgentHarnessError, BaseAgentHarness
from autopsy.agents.pi import PiHarness
from autopsy.config import Settings
from autopsy.loop import ErrorAnalysisLoop

HarnessFactory = Callable[[Settings, ErrorAnalysisLoop | None], BaseAgentHarness]


DEFAULT_AUTO_ORDER = ("pi-acp", "pi", "opencode", "gemini", "codex-acp", "claude-acp")


class AgentHarnessRegistry:
    DEFAULT_AUTO_ORDER = DEFAULT_AUTO_ORDER

    def __init__(self) -> None:
        self._factories: dict[str, HarnessFactory] = {}
        self.revision = 0

    def register(self, harness_id: str, factory: HarnessFactory, *, override: bool = False) -> None:
        if not harness_id or harness_id == "auto" or not callable(factory):
            raise ValueError(f"Invalid harness registration: {harness_id!r}")
        if harness_id in self._factories and not override:
            raise ValueError(f"Harness already registered: {harness_id}")
        self._factories[harness_id] = factory
        self.revision += 1

    def unregister(self, harness_id: str) -> None:
        self._factories.pop(harness_id, None)
        self.revision += 1

    def ids(self) -> list[str]:
        return list(self._factories)

    def has(self, harness_id: str) -> bool:
        return harness_id in self._factories

    def create(
        self, harness_id: str, settings: Settings, loop: ErrorAnalysisLoop | None = None
    ) -> BaseAgentHarness:
        if not self.has(harness_id):
            raise AgentHarnessError(f"Unknown agent harness: {harness_id}")
        return self._factories[harness_id](settings, loop)

    def load_entry_points(self, group: str = "autopsy.agent_harnesses") -> list[str]:
        loaded = []
        for point in entry_points(group=group):
            self.register(point.name, point.load())
            loaded.append(point.name)
        return loaded


def default_registry(
    *, settings: Settings | None = None, load_entry_points: bool = False
) -> AgentHarnessRegistry:
    registry = AgentHarnessRegistry()
    registry.register(PiHarness.harness_id, PiHarness)
    for spec in BUILTIN_ACP_SPECS:
        registry.register(spec.harness_id, partial(AcpAgentHarness, spec=spec))
    if settings and settings.acp_harnesses:
        for spec in parse_acp_harnesses_config(settings.acp_harnesses):
            registry.register(spec.harness_id, partial(AcpAgentHarness, spec=spec), override=True)
    if load_entry_points:
        registry.load_entry_points()
    return registry
