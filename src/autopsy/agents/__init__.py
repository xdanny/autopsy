"""Public interface for Autopsy agent harnesses and plugins."""

from autopsy.agents.acp import (
    BUILTIN_ACP_SPECS,
    AcpAgentHarness,
    AcpHarnessSpec,
    parse_acp_harnesses_config,
)
from autopsy.agents.base import (
    AgentHarnessError,
    BaseAgentHarness,
    HarnessCapabilities,
    HarnessChatRequest,
    HarnessModel,
    HarnessStatus,
)
from autopsy.agents.manager import AgentManager, PreparedChatTurn
from autopsy.agents.registry import AgentHarnessRegistry, HarnessFactory, default_registry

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
    "HarnessFactory",
    "HarnessModel",
    "HarnessStatus",
    "PreparedChatTurn",
    "default_registry",
]
