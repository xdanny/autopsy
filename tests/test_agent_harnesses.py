"""Offline contract tests for native agent protocols, process ownership and MCP routing."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import shutil
import sys
import tomllib
import uuid
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import anyio
import httpx
import pytest

from autopsy import mcp_server
from autopsy.agent import ClaudeCodeAgentRunner, _charts_from_tool_results
from autopsy.agents import (
    AgentHarnessError,
    AgentHarnessRegistry,
    AgentManager,
    default_registry,
    mcp,
    registry,
)
from autopsy.agents.claude import ClaudeHarness
from autopsy.agents.codex import CodexHarness
from autopsy.agents.pi import PiHarness
from autopsy.agents.process import _iter_stream_lines, run_process
from autopsy.config import Settings
from autopsy.sql_service import execute_agent_sql


class Store:
    slug = "test-dataset"

    def describe_tables(self):
        return {"traces": ["trace_id", "outcome"]}


CHART = {"title": "Count", "description": "Events", "sql": "SELECT 1", "mosaic_spec": {"plot": []}}
FAST_MCP = {"result": json.dumps({"chart": CHART})}
SQL = {"sql": "SELECT 1"}
TOOL = "mcp__autopsy__ea_run_sql"


@pytest.fixture
def cfg(tmp_path):
    return Settings(
        storage_uri=str(tmp_path), agent_harness="auto", agent_model=None, agent_thinking=None
    )


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    monkeypatch.setenv("PATH", str(binaries))
    program = tmp_path / "program.json"
    capture = tmp_path / "capture.json"
    monkeypatch.setenv("CLI_PROGRAM", str(program))
    monkeypatch.setenv("CLI_CAPTURE", str(capture))

    def install(name, *, events=(), catalog=None, stderr="", rc=0):
        binary = binaries / name
        binary.write_text(
            f"#!{sys.executable}\n"
            + """
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
program = json.loads(Path(os.environ["CLI_PROGRAM"]).read_text())
capture = {"args": args, "stdin": sys.stdin.read(), "cwd": os.getcwd()}
if "--mcp-config" in args:
    capture["mcp"] = json.loads(Path(args[args.index("--mcp-config") + 1]).read_text())
if "--append-system-prompt" in args and Path(sys.argv[0]).name == "pi":
    capture["skills"] = Path(args[args.index("--append-system-prompt") + 1]).read_text()
capture["mcp_env"] = json.loads(os.environ.get("AUTOPSY_MCP_ENV_JSON", "{}"))
Path(os.environ["CLI_CAPTURE"]).write_text(json.dumps(capture))
sys.stderr.write(program["stderr"])
if program["catalog"] is not None:
    print(program["catalog"])
else:
    for event in program["events"]:
        print(json.dumps(event))
sys.exit(program["rc"])
"""
        )
        binary.chmod(0o700)
        program.write_text(
            json.dumps({"events": events, "catalog": catalog, "stderr": stderr, "rc": rc})
        )
        return capture

    return install


def test_registry_and_discovery(cfg, monkeypatch):
    reg = default_registry()
    assert reg.ids() == ["pi", "codex", "claude"]
    with pytest.raises(ValueError):
        reg.register("pi", CodexHarness)
    reg.register("pi", CodexHarness, override=True)
    assert isinstance(reg.create("pi", cfg), CodexHarness)
    reg.unregister("pi")
    assert not reg.has("pi")
    point = SimpleNamespace(name="custom", load=lambda: PiHarness)
    discovery = Mock(return_value=[point])
    monkeypatch.setattr(registry, "entry_points", discovery)
    assert not AgentManager(cfg).registry.has("custom")
    cfg.agent_entry_points = True
    assert AgentManager(cfg).registry.has("custom")
    discovery.assert_called_once_with(group="autopsy.agent_harnesses")
    assert not AgentManager(cfg, registry=AgentHarnessRegistry()).registry.has("custom")


def test_launch_resolution_and_env(tmp_path, cfg, monkeypatch):
    python_path = tmp_path / "env with space" / "bin/python"
    python_path.parent.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(python_path))
    monkeypatch.setattr(mcp.shutil, "which", lambda name: "/path/mcp")
    sibling = python_path.with_name("autopsy-mcp")
    sibling.touch()
    sibling.chmod(0o700)
    assert mcp.mcp_command() == [str(sibling)]
    sibling.chmod(0o600)
    assert mcp.mcp_command() == ["/path/mcp"]
    monkeypatch.setattr(mcp.shutil, "which", lambda name: None)
    assert mcp.mcp_command() == [str(python_path), "-m", "autopsy.mcp_server"]
    assert AgentManager(cfg).status()["mcp_available"] is False
    assert AgentManager(cfg).status()["mcp_launch_available"] is True
    for name in (
        "quail_endpoint",
        "omlx_base_url",
        "omlx_api_key",
        "quail_server_token",
        "splash_model_dir",
        "splash_draft_model",
        "splash_cache_dir",
    ):
        setattr(cfg, name, f"test-{name}")
    cfg.splash_max_concurrent = 4
    env = mcp.mcp_environment(cfg, "http://example.test/")
    assert env == {
        "AUTOPSY_STORAGE_URI": str(tmp_path),
        "AUTOPSY_URL": "http://example.test",
        **{
            "AUTOPSY_" + key.upper(): str(getattr(cfg, key))
            for key in (
                "quail_backend",
                "quail_model",
                "quail_device",
                "quail_max_tokens",
                "quail_endpoint",
                "omlx_base_url",
                "omlx_api_key",
                "quail_server_token",
                "splash_max_concurrent",
                "splash_model_dir",
                "splash_draft_model",
                "splash_cache_dir",
            )
        },
    }


@pytest.mark.parametrize(
    "wrapper",
    [
        {
            "type": "tool_execution_end",
            "result": {
                "structuredContent": {"structuredContent": FAST_MCP},
                "content": [{"text": "... truncated ..."}],
            },
        },
        {"item": {"result": {"structured_content": FAST_MCP, "content": [{"text": "duplicate"}]}}},
        [
            {
                "type": "tool_result",
                "content": [
                    {"type": "text", "text": "noise"},
                    {"type": "text", "text": json.dumps(FAST_MCP)},
                ],
            }
        ],
        {"result": {"content": [{"type": "text", "text": json.dumps({"chart": CHART})}]}},
    ],
)
def test_chart_envelopes(wrapper):
    assert mcp.extract_charts_from_payload(wrapper) == [CHART]


def test_claude_chart_compatibility():
    assert _charts_from_tool_results([{"type": "text", "text": json.dumps(CHART)}]) == []
    assert _charts_from_tool_results([{"type": "tool_result", "content": json.dumps(CHART)}]) == [
        CHART
    ]
    assert mcp.extract_charts_from_payload({"content": [{"text": "{"}]}) == []


async def test_pi_protocol_and_argv(cfg, fake_cli):
    events = [
        {"type": "session", "id": "pi-native"},
        {"type": "agent_start"},
        {"type": "turn_start"},
        {"type": "compaction_start"},
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "thinking_delta", "delta": "private"},
        },
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "toolcall_start", "id": "c1", "toolName": TOOL},
        },
        {"type": "tool_execution_start", "toolName": TOOL, "toolCallId": "c1", "args": SQL},
        {"type": "tool_execution_update", "toolName": TOOL, "toolCallId": "c1"},
        {
            "type": "tool_execution_end",
            "toolName": TOOL,
            "toolCallId": "c1",
            "result": {
                "structuredContent": {"structuredContent": FAST_MCP},
                "content": [{"text": "incomplete"}],
            },
        },
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "text_delta", "delta": "hello"},
        },
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        },
        {
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "world"}]},
        },
        {"type": "agent_end", "willRetry": False},
        {"type": "agent_settled", "aborted": False},
    ]
    capture = fake_cli("pi", events=events)
    mgr = AgentManager(cfg)
    updates = [
        e
        async for e in mgr.chat_stream(
            Store(), message="question", model="p/model", thinking="high"
        )
    ]
    assert [e["text"] for e in updates if e["type"] == "delta"] == ["hello", "world"]
    assert updates[-1] == {
        "type": "done",
        "session_id": "pi-native",
        "harness": "pi",
        "model": "p/model",
    }
    assert [e["call_id"] for e in updates if e["type"] in {"tool", "tool_sql", "chart"}] == [
        "c1"
    ] * 3
    assert next(e["chart"] for e in updates if e["type"] == "chart") == CHART
    assert "private" not in json.dumps(updates)
    launched = json.loads(capture.read_text())
    args = launched["args"]
    assert args[:3] == ["--mode", "json", "-p"]
    assert uuid.UUID(args[args.index("--session-id") + 1])
    root = Path(cfg.storage_uri) / "_agent_state/pi/test-dataset"
    assert Path(launched["cwd"]) == root / "cwd"
    assert args[args.index("--session-dir") + 1] == str(root / "sessions")
    assert "--agent-dir" not in args and "--session" not in args
    for flag in (
        "--no-extensions",
        "builtin:mcp",
        "--no-approve",
        "--no-context-files",
        "--no-prompt-templates",
        "--no-skills",
        "--no-themes",
        "--no-builtin-tools",
    ):
        assert flag in args
    expected_tools = ",".join(f"mcp__autopsy__{t}" for t in mcp.CHAT_ALLOWED_MCP_TOOLS)
    assert args[args.index("--tools") + 1] == expected_tools
    assert args[-6:] == ["--provider", "p", "--model", "model", "--thinking", "high"]
    assert launched["stdin"].startswith("[autopsy context:") and launched["stdin"].endswith(
        "question"
    )
    assert "error-analysis" in launched["skills"] and "quail-sql-traces" in launched["skills"]
    assert not Path(args[args.index("--append-system-prompt") + 1]).exists()
    assert launched["mcp_env"]["AUTOPSY_STORAGE_URI"] == str(Path(cfg.storage_uri).resolve())
    assert launched["mcp_env"]["AUTOPSY_LOCKED_DATASET"] == "test-dataset"
    assert launched["mcp_env"]["AUTOPSY_MCP_PROFILE"] == "chat"
    cfg.pi_agent_dir = str(Path(cfg.storage_uri) / "custom")
    updates = [e async for e in mgr.chat_stream(Store(), message="next", session_id="pi-native")]
    launched = json.loads(capture.read_text())
    assert launched["stdin"] == "next" and "--session-id" not in launched["args"]
    assert launched["args"][launched["args"].index("--session") + 1] == "pi-native"
    assert launched["args"][launched["args"].index("--agent-dir") + 1] == cfg.pi_agent_dir


async def test_codex_protocol_and_toml(cfg, fake_cli, monkeypatch):
    event_item = {"type": "mcp_tool_call", "id": "item-1", "tool": "ea_run_sql", "arguments": SQL}
    events = [
        {"type": "thread.started", "thread_id": "codex-native"},
        {"type": "turn.started"},
        {"type": "item.started", "item": event_item},
        {
            "type": "item.completed",
            "item": {**event_item, "result": {"structured_content": FAST_MCP}},
        },
        {"type": "item.completed", "item": {"type": "reasoning", "text": "private"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}},
        {"type": "turn.completed"},
    ]
    capture = fake_cli("codex", events=events)
    monkeypatch.setattr(
        "autopsy.agents.codex.mcp_command",
        lambda: ['/path/with "quotes"/é', "-m", "autopsy.mcp_server"],
    )
    mgr = AgentManager(cfg)
    updates = [
        e async for e in mgr.chat_stream(Store(), message="first", model="demo", thinking="high")
    ]
    assert [e["type"] for e in updates if e["type"] != "status"] == [
        "session",
        "tool",
        "tool_sql",
        "chart",
        "delta",
        "done",
    ]
    assert next(e["chart"] for e in updates if e["type"] == "chart") == CHART
    assert "private" not in json.dumps(updates)
    launched = json.loads(capture.read_text())
    args = launched["args"]
    assert args[:4] == ["exec", "--json", "--ignore-user-config", "--skip-git-repo-check"]
    assert args[args.index("-s") + 1] == "read-only"
    assert args[-1] == "-" and "resume" not in args and launched["stdin"].endswith("first")
    toml = tomllib.loads("\n".join(args[i + 1] for i, v in enumerate(args) if v == "-c"))
    assert toml["model_reasoning_effort"] == "high"
    mcp_cfg = toml["mcp_servers"]["autopsy"]
    assert mcp_cfg["command"] == '/path/with "quotes"/é'
    assert mcp_cfg["args"] == ["-m", "autopsy.mcp_server"] and mcp_cfg["required"] is True
    assert mcp_cfg["tool_timeout_sec"] == 600
    assert mcp_cfg["enabled_tools"] == list(mcp.CHAT_ALLOWED_MCP_TOOLS)
    assert mcp_cfg["default_tools_approval_mode"] == "approve"
    assert "AUTOPSY_URL" in mcp_cfg["env_vars"]
    updates = [
        e async for e in mgr.chat_stream(Store(), session_id="codex-native", message="follow up")
    ]
    launched = json.loads(capture.read_text())
    assert (
        launched["args"][-3:] == ["resume", "codex-native", "-"]
        and launched["stdin"] == "follow up"
    )


async def test_claude_protocol_and_facade(cfg, fake_cli):
    def stream(inner):
        return {"type": "stream_event", "event": inner}

    tool = {"type": "tool_use", "name": TOOL, "id": "c-1", "input": SQL}
    events = [
        {"type": "system", "session_id": "claude-native"},
        stream({"type": "content_block_start", "content_block": tool}),
        {"type": "assistant", "message": {"content": [tool]}},
        {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c-1",
                        "content": [{"type": "text", "text": json.dumps(FAST_MCP)}],
                    }
                ]
            },
        },
        stream({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "answer"}}),
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "answer"}]}},
        {"type": "result", "subtype": "success", "session_id": "claude-native", "result": "answer"},
    ]
    capture = fake_cli("claude", events=events)
    cfg.agent_model = "sonnet"
    mgr = AgentManager(cfg)
    updates = [e async for e in mgr.chat_stream(Store(), message="first")]
    assert [e["type"] for e in updates if e["type"] != "status"] == [
        "session",
        "tool",
        "tool_sql",
        "chart",
        "delta",
        "done",
    ]
    assert [e["call_id"] for e in updates if e["type"] in {"tool", "tool_sql", "chart"}] == [
        "c-1"
    ] * 3
    assert next(e["chart"] for e in updates if e["type"] == "chart") == CHART
    launched = json.loads(capture.read_text())
    args = launched["args"]
    expected_tools = ",".join(f"mcp__autopsy__{t}" for t in mcp.CHAT_ALLOWED_MCP_TOOLS)
    assert "--strict-mcp-config" in args
    assert "--plugin-dir" not in args
    assert args[args.index("--allowedTools") + 1] == expected_tools
    assert args[args.index("--model") + 1] == "sonnet"
    assert "error-analysis" in args[args.index("--append-system-prompt") + 1]
    assert "first" not in args
    assert launched["stdin"].startswith("[autopsy context:") and launched["stdin"].endswith("first")
    mcp_env = launched["mcp"]["mcpServers"]["autopsy"]["env"]
    assert mcp_env["AUTOPSY_STORAGE_URI"] == str(Path(cfg.storage_uri).resolve())
    assert mcp_env["AUTOPSY_LOCKED_DATASET"] == "test-dataset"
    assert mcp_env["AUTOPSY_MCP_PROFILE"] == "chat"
    assert not Path(args[args.index("--mcp-config") + 1]).exists()
    runner = ClaudeCodeAgentRunner(cfg, None)
    assert runner.status()["claude_cli_available"]
    assert [
        e async for e in runner.chat_stream(Store(), session_id="claude-native", message="next")
    ][-1]["type"] == "done"
    resumed = json.loads(capture.read_text())
    args = resumed["args"]
    assert args[args.index("--resume") + 1] == "claude-native"
    assert "next" not in args and resumed["stdin"] == "next"


@pytest.mark.parametrize(
    ("name", "events", "rc", "message"),
    [
        (
            "pi",
            [
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": "error",
                        "errorMessage": "quota",
                    },
                },
                {"type": "agent_end", "willRetry": False},
            ],
            0,
            "quota",
        ),
        (
            "pi",
            [
                {"type": "agent_end", "willRetry": True},
                {"type": "auto_retry_end", "success": False, "finalError": "retry exhausted"},
            ],
            0,
            "retry exhausted",
        ),
        ("pi", [{"type": "agent_end", "willRetry": True}], 0, "before completing"),
        (
            "codex",
            [
                {"type": "error", "message": "provider failed"},
                {"type": "turn.failed", "error": {"message": "provider failed"}},
            ],
            1,
            "provider failed",
        ),
        ("codex", [{"type": "turn.completed"}], 2, "exit tail"),
        ("claude", [{"type": "result", "is_error": True, "result": "no login"}], 1, "no login"),
        ("claude", [{"type": "result", "result": "answer"}], 1, "exit tail"),
        ("claude", [], 0, "before completing"),
    ],
)
async def test_single_terminal_error(cfg, fake_cli, name, events, rc, message):
    fake_cli(name, events=events, stderr="X" * 250000 + "exit tail", rc=rc)
    async with asyncio.timeout(5):
        updates = [e async for e in AgentManager(cfg).chat_stream(Store(), message="go")]
    terminal = [e for e in updates if e["type"] in {"done", "error"}]
    assert len(terminal) == 1 and terminal[0]["type"] == "error"
    assert message in terminal[0]["error"] and len(terminal[0]["error"]) <= 16384


async def test_retry_recovery(cfg, fake_cli):
    fake_cli(
        "pi",
        events=[
            {
                "type": "message_end",
                "message": {"role": "assistant", "stopReason": "error", "errorMessage": "busy"},
            },
            {"type": "agent_end", "willRetry": True},
            {"type": "auto_retry_start"},
            {"type": "agent_start"},
            {"type": "agent_end", "willRetry": False},
            {"type": "auto_retry_end", "success": True},
            {"type": "agent_settled", "aborted": False},
        ],
    )
    updates = [e async for e in AgentManager(cfg).chat_stream(Store(), message="retry")]
    assert [e["type"] for e in updates if e["type"] in {"error", "done"}] == ["done"]


async def test_model_discovery_and_cache(cfg, fake_cli):
    pi = PiHarness(cfg)
    cfg.pi_agent_dir = "/a custom dir"
    capture = fake_cli(
        "pi",
        catalog="provider  model  context  max-out  thinking images\np1 x/id 32K 4K yes no\np2 y 8K 2K no yes\n",
    )
    models, error = await pi.list_models()
    assert error is None
    assert [(m.id, m.provider, m.label) for m in models] == [
        ("x/id", "p1", "p1/x/id"),
        ("y", "p2", "p2/y"),
    ]
    assert "high" in models[0].thinking_levels and not models[1].thinking_levels
    assert json.loads(capture.read_text())["args"] == [
        "--agent-dir",
        "/a custom dir",
        "--no-extensions",
        "--no-approve",
        "--list-models",
    ]
    capture.unlink()
    assert (await pi.list_models())[0] == models and not capture.exists()
    codex = CodexHarness(cfg)
    catalog = {
        "models": [
            {
                "slug": "one",
                "display_name": "One",
                "supported_reasoning_levels": [{"effort": "high"}],
            },
            {"slug": "two", "visibility": "hide"},
        ]
    }
    capture = fake_cli("codex", catalog=json.dumps(catalog))
    models, error = await codex.list_models()
    assert error is None and [m.to_dict() for m in models] == [
        {
            "id": "one",
            "label": "One",
            "source": "bundled",
            "provider": None,
            "thinking_levels": ["high"],
        }
    ]
    assert json.loads(capture.read_text())["args"] == ["debug", "models", "--bundled"]
    capture.unlink()
    assert (await codex.list_models())[0] == models and not capture.exists()
    fake_cli("codex", catalog="{}")
    assert (await CodexHarness(cfg).list_models())[1]
    cfg.agent_harness = "claude"
    cfg.agent_model = "test-alias"
    aliases, error = await ClaudeHarness(cfg).list_models()
    assert not error and [m.id for m in aliases] == ["test-alias", "sonnet", "opus", "haiku"]


@pytest.mark.parametrize("uri", ["local", "s3://bucket/prefix"])
async def test_manager_ownership_defaults_and_lock(cfg, fake_cli, tmp_path, monkeypatch, uri):
    if uri != "local":
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
        cfg.storage_uri = uri
    for name in ("pi", "codex", "claude"):
        fake_cli(name)
    cfg.agent_harness = "claude"
    cfg.agent_model, cfg.agent_thinking = "claude-alias", "high"
    mgr = AgentManager(cfg)
    assert mgr.status()["active_harness"] == "claude" and mgr.resolve_harness_id("auto") == "pi"
    turn = await mgr.prepare_chat(Store(), harness="pi", message="first")
    assert turn.request.model is None and turn.request.thinking is None
    assert (await mgr.prepare_chat(Store(), message="first")).request.model == "claude-alias"
    with pytest.raises(AgentHarnessError) as err:
        await mgr.prepare_chat(Store(), harness="bad", message="x")
    assert err.value.status_code == 400
    with pytest.raises(AgentHarnessError) as err:
        await mgr.prepare_chat(Store(), harness="pi", session_id="unknown", message="x")
    assert err.value.status_code == 409
    fake_cli("claude", events=[{"type": "system", "session_id": "sid"}, {"type": "result"}])
    stream = mgr.chat_stream(Store(), message="first", model="chosen", provider="custom")
    async with aclosing(stream):
        async for event in stream:
            if event["type"] == "session":
                break
        with pytest.raises(AgentHarnessError, match="already running") as err:
            await mgr.prepare_chat(Store(), session_id="sid", message="collision")
        assert err.value.status_code == 409
    mgr = AgentManager(cfg)
    follow = await mgr.prepare_chat(Store(), session_id="sid", message="follow")
    assert not follow.request.include_context and not follow.is_new_session
    assert follow.request.model == "chosen" and follow.request.provider == "custom"
    with pytest.raises(AgentHarnessError, match="already running"):
        await mgr.prepare_chat(Store(), session_id="sid", message="collision before streaming")
    for store, harness in [(SimpleNamespace(slug="elsewhere"), "claude"), (Store(), "codex")]:
        with pytest.raises(AgentHarnessError) as err:
            await mgr.prepare_chat(store, harness=harness, session_id="sid", message="no")
        assert err.value.status_code == 409
    updates = [e async for e in mgr.stream_prepared(Store(), follow)]
    assert updates[-1]["type"] == "done" and not follow.lock.locked()
    mgr.registry.unregister("claude")
    with pytest.raises(AgentHarnessError):
        mgr.get_harness("claude")


async def test_unavailable_default_and_legacy_binding(cfg, fake_cli, tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    proj = fake_home / ".claude" / "projects" / "demo"
    proj.mkdir(parents=True)
    # Place marker inside a real JSONL user message past 32 KiB to prove full structured transcript scanning
    (proj / "legacy.jsonl").write_text(
        json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "x" * 40000}})
        + "\n"
        + json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "[autopsy context: dataset='test-dataset']\nhi"},
            }
        )
        + "\n"
    )
    # Tool-result-only marker or mixed-dataset transcript must both be rejected with 409
    (proj / "tool-only.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "content": "[autopsy context: dataset='test-dataset']",
                        }
                    ],
                },
            }
        )
        + "\n"
    )
    (proj / "mixed-ds.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "[autopsy context: dataset='test-dataset']\n1"},
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "[autopsy context: dataset='other-dataset']\n2"},
            }
        )
        + "\n"
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    mgr = AgentManager(cfg)
    assert mgr.status()["active_harness"] is None
    with pytest.raises(AgentHarnessError) as err:
        await mgr.list_models("auto")
    assert err.value.status_code == 503
    cfg.agent_harness = "pi"
    cfg.agent_model = "pi-model"
    fake_cli(
        "claude",
        events=[{"type": "system", "session_id": "legacy"}, {"type": "result", "is_error": True}],
    )
    # Missing, tool-result-only, and mixed-dataset transcripts must all fail closed with 409
    for bad_sid in ("unverified-missing", "tool-only", "mixed-ds"):
        with pytest.raises(AgentHarnessError) as bad_err:
            await mgr.prepare_chat(Store(), harness="claude", session_id=bad_sid, message="hi")
        assert bad_err.value.status_code == 409

    updates = [
        e
        async for e in mgr.chat_stream(
            Store(), harness="claude", session_id="legacy", message="follow up"
        )
    ]
    assert updates[-1]["type"] == "error" and "model" not in updates[0]
    assert not (Path(cfg.storage_uri) / "_agent_sessions.json").exists()
    fake_cli("claude", events=[{"type": "result", "session_id": "legacy"}])
    updates = [
        e
        async for e in mgr.chat_stream(
            Store(), harness="claude", session_id="legacy", message="next"
        )
    ]
    assert updates[-1]["type"] == "done"
    assert (
        json.loads((Path(cfg.storage_uri) / "_agent_sessions.json").read_text())["legacy"][
            "dataset"
        ]
        == Store.slug
    )


async def test_large_lines_and_concurrent_pipes():
    script = "import sys; sys.stderr.write('e'*200000); print('x'*200000); print(len(sys.stdin.read()), end='')"
    async with (
        asyncio.timeout(5),
        run_process([sys.executable, "-c", script], prompt="p" * 200000) as stdout,
    ):
        assert [line async for line in _iter_stream_lines(stdout)] == [b"x" * 200000, b"200000"]


@pytest.mark.parametrize("cleanup", ["close", "cancel", "disconnect", "exception", "leader_exit"])
async def test_group_cleanup(cleanup):
    # Both processes hold stdout/stderr. The descendant ignores TERM and records readiness first.
    child = (
        "import os,signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        "print(os.getpid(), flush=True); time.sleep(120)"
    )
    leader = (
        "import os,subprocess,sys,time; print(os.getpid(),flush=True); "
        "p=subprocess.Popen([sys.executable,'-c',sys.argv[1]], stdout=subprocess.PIPE); "
        "print(p.stdout.readline().decode().strip(),flush=True); "
        + ("sys.exit(0)" if cleanup == "leader_exit" else "time.sleep(120)")
    )
    pids = []

    async def stream():
        async with run_process([sys.executable, "-c", leader, child]) as stdout:
            for _ in range(2):
                pids.append(int(await stdout.readline()))
            yield "ready"
            if cleanup == "exception":
                raise ValueError("consumer error")
            await stdout.read()

    gen = stream()
    async with asyncio.timeout(8):
        assert await anext(gen) == "ready"
        assert os.getpgid(pids[1]) == pids[0]
        if cleanup == "cancel":
            task = asyncio.create_task(anext(gen))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif cleanup == "disconnect":
            with anyio.CancelScope() as scope:
                scope.cancel()
                await anext(gen)
        elif cleanup == "exception":
            with pytest.raises(ValueError, match="consumer error"):
                await anext(gen)
        elif cleanup == "leader_exit":
            with pytest.raises(StopAsyncIteration):
                await anext(gen)
        else:
            await gen.aclose()
        for pid in pids:
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                # Container PID 1 may defer reaping an exited grandchild.
                if sys.platform == "linux":
                    stat = Path(f"/proc/{pid}/stat")
                    try:
                        if stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                            break
                    except FileNotFoundError:
                        break
                await asyncio.sleep(0.02)


async def test_complete_sql_summary(cfg):
    progress = AsyncMock()
    rows = [
        {"trace_id": str(i), "model": "a" if i < 100 else "b", "hit": i >= 100} for i in range(125)
    ]

    class Executor:
        async def execute_stream(self, **kwargs):
            yield rows[:64], {}
            yield rows[64:], {}

    store = Mock()
    store.build_quail_tables.return_value = {"traces": SimpleNamespace(num_rows=125)}
    store.execute_datafusion_sql.return_value = (["n"], [{"n": 125}])
    result = await execute_agent_sql(
        store,
        Executor(),
        cfg,
        dataset="ds",
        sql="SELECT AI.IF(content) FROM traces",
        emit_progress=progress,
    )
    assert result["total_rows"] == 125 and len(result["rows"]) == 100 and result["truncated"]
    counts = result["summary"]["column_counts"]
    assert counts["hit"] == {"true": 25, "false": 100, "true_pct": 20.0}
    assert counts["model"] == {"a": 100, "b": 25}
    assert result["summary"]["breakdowns"]["hit_by_model"] == [
        {"model": "a", "total": 100, "true": 0, "true_pct": 0},
        {"model": "b", "total": 25, "true": 25, "true_pct": 100},
    ]
    assert progress.await_args.args[0]["status"] == "done"
    assert progress.await_args.args[0]["rows_done"] == 125


async def test_remote_mcp_routes_and_failure(monkeypatch):
    calls = []
    fail = False

    def route(request):
        calls.append(request)
        if fail:
            raise httpx.ReadTimeout("backend timeout", request=request)
        if request.url.path.endswith("divergence"):
            payload = {
                "structural_div_turn": 4,
                "comparisons": [{"structural_div_turn": 4, "divergence_summary": "turn four"}],
            }
        else:
            payload = {"from_server": True}
        return httpx.Response(200, json=payload)

    monkeypatch.setenv("AUTOPSY_URL", "http://server.test/")
    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(route), **kw)
    )
    for helper in ("_local_executor", "_local_loop"):
        monkeypatch.setattr(
            mcp_server, helper, Mock(side_effect=AssertionError("accessed local Quail"))
        )
    monkeypatch.setattr(mcp_server, "_registry", None)
    assert json.loads(await mcp_server.ea_run_sql("ds", "SELECT 1", dry_run=True)) == {
        "from_server": True
    }
    assert calls[-1].url.path == "/api/v1/datasets/ds/agent/sql"
    assert json.loads(calls[-1].content) == {"sql": "SELECT 1", "dry_run": True}
    assert calls[-1].extensions["timeout"]["read"] >= 600
    for mode, run_type in [
        ("refresh_all", "open_code_refresh"),
        ("uncoded_first", "open_code_uncoded"),
    ]:
        assert json.loads(await mcp_server.ea_start_open_coding("ds", mode, 11, True)) == {
            "from_server": True
        }
        assert calls[-1].url.path.endswith("/runs")
        assert json.loads(calls[-1].content) == {
            "run_type": run_type,
            "limit": 11,
            "dry_run": True,
            "await_completion": True,
        }
    assert json.loads(await mcp_server.ea_apply_axial_codes("ds")) == {"from_server": True}
    assert calls[-1].url.path.endswith("/axial-codes/apply")
    comparison = json.loads(await mcp_server.ea_compare_traces("ds", "org/l", "org/r"))
    assert calls[-1].url.path.endswith("/compare/divergence")
    assert dict(calls[-1].url.params) == {"left_id": "org/l", "right_id": "org/r"}
    assert comparison == {
        "left_trace_id": "org/l",
        "right_trace_id": "org/r",
        "structural_div_turn": 4,
        "semantic_divergence": "turn four",
        "ui_url": "http://server.test/ui/?dataset=ds&compare=org/l,org/r",
    }
    fail = True
    before = len(calls)
    assert json.loads(await mcp_server.ea_run_sql("ds", "SELECT 1")) == {"error": "backend timeout"}
    assert len(calls) == before + 1


async def test_session_lease_across_server_workers(cfg, fake_cli):
    fake_cli("claude", events=[{"type": "system", "session_id": "shared"}, {"type": "result"}])
    first, second = AgentManager(cfg), AgentManager(cfg)
    async with aclosing(first.chat_stream(Store(), message="go")) as stream:
        async for event in stream:
            if event["type"] == "session":
                break
        with pytest.raises(AgentHarnessError, match="already running"):
            await second.prepare_chat(Store(), message="race", session_id="shared")
    turn = await second.prepare_chat(Store(), message="allowed", session_id="shared")
    with pytest.raises(AgentHarnessError, match="already running"):
        await first.prepare_chat(Store(), message="collision", session_id="shared")
    del turn
    gc.collect()
    assert [e async for e in first.chat_stream(Store(), message="again", session_id="shared")][-1][
        "type"
    ] == "done"


async def test_pi_extension_registers_actual_launch(cfg):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to exercise the JavaScript extension")
    extension = Path(mcp.__file__).with_name("pi_mcp_extension.js")
    script = """
        import register from %s;
        register({registerMcpServer: (name, config) => console.log(JSON.stringify({name, config}))});
    """ % json.dumps(extension.as_uri())
    env = {
        "AUTOPSY_MCP_COMMAND": "/path with spaces/mcp",
        "AUTOPSY_MCP_ARGS_JSON": '["-m", "module"]',
        "AUTOPSY_MCP_ENV_JSON": '{"AUTOPSY_URL": "http://host.test"}',
    }
    async with run_process([node, "--input-type=module", "-e", script], env=env) as stdout:
        registration = json.loads(await stdout.read())
    assert registration == {
        "name": "autopsy",
        "config": {
            "command": "/path with spaces/mcp",
            "args": ["-m", "module"],
            "env": {"AUTOPSY_URL": "http://host.test"},
            "exposure": "direct",
            "timeout": 600,
            "description": "Autopsy trace error-analysis SQL and chart tools",
        },
    }


async def test_pi_explicit_provider_with_namespaced_id(cfg, fake_cli):
    capture = fake_cli("pi", events=[{"type": "agent_end", "willRetry": False}])
    updates = [
        e
        async for e in AgentManager(cfg).chat_stream(
            Store(), message="hi", provider="hub", model="hub/model"
        )
    ]
    assert updates[-1]["type"] == "done"
    args = json.loads(capture.read_text())["args"]
    assert args[-4:] == ["--provider", "hub", "--model", "hub/model"]


async def test_mcp_import_does_not_create_quail_executor(tmp_path):
    script = """
from autopsy.quail_exec import QuailExecutor
def unexpected(*args):
    raise AssertionError("MCP startup initialized Quail")
QuailExecutor.__init__ = unexpected
from autopsy import mcp_server
assert mcp_server._loop is None and mcp_server._executor is None
"""
    async with run_process(
        [sys.executable, "-c", script],
        env={
            "AUTOPSY_URL": "http://server.test",
            "AUTOPSY_STORAGE_URI": str(tmp_path),
        },
    ) as stdout:
        await stdout.read()


async def test_signal_group_handles_macos_zombie_eperm(cfg, fake_cli, monkeypatch):
    fake_cli("claude", events=[{"type": "system", "session_id": "eperm-s"}, {"type": "result"}])

    def _raise_eperm(_pid: int, _sig: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr("autopsy.agents.process.os.killpg", _raise_eperm)
    mgr = AgentManager(cfg)
    async with aclosing(mgr.chat_stream(Store(), message="go")) as stream:
        async for event in stream:
            if event["type"] == "session":
                break


async def test_pi_and_codex_multi_message_paragraph_breaks(cfg, fake_cli):
    fake_cli(
        "pi",
        events=[
            {"type": "session", "id": "pi-para"},
            {"type": "message_start"},
            {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "Checking SQL."}},
            {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "Checking SQL."}]}},
            {"type": "tool_execution_start", "toolName": TOOL, "toolCallId": "c1", "args": SQL},
            {"type": "tool_execution_end", "toolName": TOOL, "toolCallId": "c1", "result": {"content": []}},
            {"type": "message_start"},
            {"type": "message_update", "assistantMessageEvent": {"type": "text_delta", "delta": "Done."}},
            {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}},
            {"type": "agent_end", "willRetry": False},
        ],
    )
    pi_deltas = [
        e["text"]
        async for e in AgentManager(cfg).chat_stream(Store(), harness="pi", message="q")
        if e["type"] == "delta"
    ]
    assert "".join(pi_deltas) == "Checking SQL.\n\nDone."

    fake_cli(
        "codex",
        events=[
            {"type": "thread.started", "thread_id": "codex-para"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "First."}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Second."}},
            {"type": "turn.completed"},
        ],
    )
    codex_deltas = [
        e["text"]
        async for e in AgentManager(cfg).chat_stream(Store(), harness="codex", message="q")
        if e["type"] == "delta"
    ]
    assert "".join(codex_deltas) == "First.\n\nSecond."


async def test_codex_item_error_is_nonfatal_and_claude_fallback_messages_break(cfg, fake_cli):
    fake_cli(
        "codex",
        events=[
            {"type": "thread.started", "thread_id": "codex-warn"},
            {"type": "item.completed", "item": {"type": "error", "message": "minor warning"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "All good."}},
            {"type": "turn.completed"},
        ],
    )
    codex_updates = [
        e async for e in AgentManager(cfg).chat_stream(Store(), harness="codex", message="q")
    ]
    assert codex_updates[-1]["type"] == "done"
    assert any(e["type"] == "status" and "minor warning" in e["status"] for e in codex_updates)
    assert "".join(e["text"] for e in codex_updates if e["type"] == "delta") == "All good."

    fake_cli(
        "claude",
        events=[
            {"type": "system", "session_id": "cl-fb"},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "One."}]}},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "Two."}]}},
            {"type": "result", "subtype": "success", "session_id": "cl-fb"},
        ],
    )
    claude_deltas = [
        e["text"]
        async for e in AgentManager(cfg).chat_stream(Store(), harness="claude", message="q")
        if e["type"] == "delta"
    ]
    assert "".join(claude_deltas) == "One.\n\nTwo."


async def test_relative_storage_resolved_and_remote_persists_across_managers(
    tmp_path, fake_cli, monkeypatch
):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    rel_cfg = Settings(storage_uri="./rel_data")
    env = mcp.mcp_environment(rel_cfg, "http://127.0.0.1:8420")
    assert env["AUTOPSY_STORAGE_URI"] == str((tmp_path / "rel_data").resolve())

    remote_uri = f"s3://bucket/prefix-{uuid.uuid4().hex}"
    remote_cfg = Settings(storage_uri=remote_uri)
    assert mcp.mcp_environment(remote_cfg, "http://127.0.0.1:8420")["AUTOPSY_STORAGE_URI"] == remote_uri

    fake_cli("pi", events=[{"type": "session", "id": "pi-remote"}, {"type": "agent_end", "willRetry": False}])
    first, second = AgentManager(remote_cfg), AgentManager(remote_cfg)
    ev1 = [e async for e in first.chat_stream(Store(), harness="pi", message="turn 1")]
    assert ev1[-1]["type"] == "done"
    # Second manager on same host sees persisted binding for s3:// URI and resolves harness automatically
    ev2 = [e async for e in second.chat_stream(Store(), session_id="pi-remote", message="turn 2")]
    assert ev2[-1]["type"] == "done" and ev2[-1]["harness"] == "pi"


async def test_resume_without_harness_and_legacy_claude_dataset_check(
    tmp_path, cfg, fake_cli, monkeypatch
):
    fake_cli("pi", events=[{"type": "session", "id": "pi-s"}, {"type": "agent_end", "willRetry": False}])
    fake_cli("claude", events=[{"type": "system", "session_id": "cl-s"}, {"type": "result"}])
    mgr = AgentManager(cfg)
    # Create a Claude session while Pi is the default auto harness
    ev1 = [e async for e in mgr.chat_stream(Store(), harness="claude", message="hello")]
    assert ev1[-1]["type"] == "done"
    # Resuming without explicit harness routes via stored binding to Claude (not Pi)
    ev2 = [e async for e in mgr.chat_stream(Store(), session_id="cl-s", message="next")]
    assert ev2[-1]["type"] == "done" and ev2[-1]["harness"] == "claude"

    # Legacy unbound Claude session belonging to dataset 'other-ds' is rejected on 'test-dataset'
    fake_home = tmp_path / "home"
    proj = fake_home / ".claude" / "projects" / "demo"
    proj.mkdir(parents=True)
    (proj / "legacy-other.jsonl").write_text(
        json.dumps(
            {
                "type": "user",
                "message": {"role": "user", "content": "[autopsy context: dataset='other-ds']\nhello"},
            }
        )
        + "\n"
    )
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    with pytest.raises(AgentHarnessError) as exc:
        await mgr.prepare_chat(Store(), session_id="legacy-other", message="hijack")
    assert exc.value.status_code == 409


async def test_mcp_dataset_scope_and_chat_tool_guards(monkeypatch):
    monkeypatch.setenv("AUTOPSY_LOCKED_DATASET", "ds-allowed")
    monkeypatch.setenv("AUTOPSY_MCP_PROFILE", "chat")

    err_cross = json.loads(await mcp_server.ea_run_sql("ds-other", "SELECT 1"))
    assert "scoped to dataset 'ds-allowed'" in err_cross["error"]

    err_import = json.loads(mcp_server.ea_import_traces("/etc/passwd", "ds-allowed"))
    assert "disabled in browser chat" in err_import["error"]

    err_del = json.loads(await mcp_server.ea_delete_note("ds-allowed", "ann-1"))
    assert "disabled in browser chat" in err_del["error"]

    err_merge = json.loads(await mcp_server.ea_merge_axial_codes("ds-allowed", ["a", "b"]))
    assert "disabled in browser chat" in err_merge["error"]


async def test_local_cuda_worker_lock_never_leaks_on_cancel_while_queued(tmp_path, monkeypatch):
    import pyarrow as pa

    from autopsy.quail_exec import QuailExecutor

    cfg = Settings(storage_uri=str(tmp_path), quail_backend="quail")
    ex = QuailExecutor(cfg)
    monkeypatch.setattr(QuailExecutor, "_has_local_cuda_quail", staticmethod(lambda: True))

    # Hold _worker_lock so the streaming CUDA branch queues waiting for it
    assert ex._worker_lock.acquire(blocking=False)
    try:
        async def _consume():
            async for _ in ex.execute_stream(
                query_id="q-queued",
                sql="SELECT 1",
                tables={"traces": pa.table({"trace_id": ["t1"]})},
                task_kind="sql",
            ):
                pass

        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        ex._worker_lock.release()

    # Give the worker thread a moment to observe aborted/release if it raced acquire
    await asyncio.sleep(0.15)
    assert ex._worker_lock.acquire(blocking=False), "Worker lock leaked after cancellation!"
    ex._worker_lock.release()


async def test_executor_cancel_is_idempotent_under_concurrent_calls(tmp_path, monkeypatch):
    from autopsy.quail_exec import QuailExecutor

    cfg = Settings(storage_uri=str(tmp_path), quail_endpoint="https://modal.example.test")
    ex = QuailExecutor(cfg)
    posts: list[str] = []

    def _fake_post(url, **kwargs):
        posts.append(url)
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr("autopsy.quail_exec.httpx.post", _fake_post)
    await asyncio.gather(
        asyncio.to_thread(ex.cancel, "q-once"),
        asyncio.to_thread(ex.cancel, "q-once"),
        asyncio.to_thread(ex.cancel, "q-once"),
    )
    assert len(posts) == 1


async def test_local_cuda_cancel_during_open_stream_holds_lock_until_native_work_ends(
    tmp_path, monkeypatch
):
    import threading

    import pyarrow as pa

    from autopsy.quail_exec import QuailExecutor

    cfg = Settings(storage_uri=str(tmp_path), quail_backend="quail")
    ex = QuailExecutor(cfg)
    monkeypatch.setattr(QuailExecutor, "_has_local_cuda_quail", staticmethod(lambda: True))

    opening = threading.Event()
    release_open = threading.Event()
    closed = threading.Event()

    class _FakeSession:
        def __init__(self, config=None):
            pass

        def __enter__(self):
            return self

        def register(self, name, tbl, id_col=""):
            pass

        def sql(self, _sql):
            opening.set()
            release_open.wait(timeout=5.0)
            return SimpleNamespace(execute_stream=lambda batch_rows=32: SimpleNamespace(close=lambda: None))

        def close(self):
            closed.set()

    monkeypatch.setattr(ex, "_build_engine_config", lambda: SimpleNamespace())
    monkeypatch.setitem(sys.modules, "quail", SimpleNamespace(Session=_FakeSession))

    async def _consume():
        async for _ in ex.execute_stream(
            query_id="q-open",
            sql="SELECT 1",
            tables={"traces": pa.table({"trace_id": ["t1"]})},
            task_kind="sql",
        ):
            pass

    task = asyncio.create_task(_consume())
    await asyncio.to_thread(opening.wait, 5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Lock MUST STILL BE HELD while native _open_stream is still running!
    assert not ex._worker_lock.acquire(blocking=False), "Worker lock released while native call active!"

    release_open.set()
    assert await asyncio.to_thread(closed.wait, 5.0), "Native session was not closed after exit!"
    await asyncio.sleep(0.1)
    assert ex._worker_lock.acquire(blocking=False), "Worker lock leaked after native call finished!"
    ex._worker_lock.release()


async def test_flight_cancel_still_sends_remote_rpc_on_task_cancel(tmp_path, monkeypatch):
    import threading

    import pyarrow as pa

    from autopsy.quail_exec import QuailExecutor

    cfg = Settings(storage_uri=str(tmp_path), quail_endpoint="grpc://127.0.0.1:50051")
    ex = QuailExecutor(cfg)
    submitted = threading.Event()
    allow_read_finish = threading.Event()
    cancelled_remote: list[str] = []
    closed_client = False

    class _FakeFlight:
        def __init__(self, endpoint, token=None):
            pass

        def upload_table(self, name, tbl, id_col=None):
            pass

        def submit(self, sql, query_id):
            submitted.set()
            return {"id": "remote-42"}

        def stream_batches(self, remote_id):
            class _Reader:
                def read_next_batch(self):
                    allow_read_finish.wait(timeout=5.0)
                    raise StopIteration

            return _Reader()

        def cancel(self, remote_id):
            assert not closed_client, "Flight cancel called after client.close()!"
            cancelled_remote.append(remote_id)

        def close(self):
            nonlocal closed_client
            closed_client = True

    monkeypatch.setattr("autopsy.quail_exec.QuailFlightClient", _FakeFlight)

    async def _consume():
        async for _ in ex.execute_stream(
            query_id="q-flight",
            sql="SELECT 1",
            tables={"traces": pa.table({"trace_id": ["t1"]})},
            task_kind="sql",
        ):
            pass

    task = asyncio.create_task(_consume())
    await asyncio.to_thread(submitted.wait, 5.0)
    await asyncio.sleep(0.05)
    # Cancel task directly BEFORE calling ex.cancel(); finally must send Flight cancel RPC before close
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    allow_read_finish.set()
    assert cancelled_remote == ["remote-42"]
    # Subsequent ex.cancel must be idempotent and NOT send a duplicate RPC
    ex.cancel("q-flight")
    assert cancelled_remote == ["remote-42"]
