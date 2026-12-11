"""Offline contract tests for native agent protocols, process ownership and MCP routing."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import shutil
import sys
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
    BUILTIN_ACP_SPECS,
    AcpAgentHarness,
    AcpHarnessSpec,
    AgentHarnessError,
    AgentHarnessRegistry,
    AgentManager,
    HarnessChatRequest,
    default_registry,
    mcp,
    parse_acp_harnesses_config,
    registry,
)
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
    assert set(reg.ids()) == {"pi", *(s.harness_id for s in BUILTIN_ACP_SPECS)}
    with pytest.raises(ValueError):
        reg.register("pi", PiHarness)
    reg.register("pi", PiHarness, override=True)
    assert isinstance(reg.create("pi", cfg), PiHarness)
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


@pytest.mark.parametrize("uri", ["local", "s3://bucket/prefix"])
async def test_manager_ownership_defaults_and_lock(cfg, fake_cli, fake_acp, tmp_path, monkeypatch, uri):
    if uri != "local":
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
        cfg.storage_uri = uri
    fake_cli("pi")
    fake_acp("claude-agent-acp")
    cfg.agent_harness = "claude-acp"
    cfg.agent_model, cfg.agent_thinking = "claude-alias", "high"
    mgr = AgentManager(cfg)
    assert mgr.status()["active_harness"] == "claude-acp" and mgr.resolve_harness_id("auto") == "pi"
    turn = await mgr.prepare_chat(Store(), harness="pi", message="first")
    assert turn.request.model is None and turn.request.thinking is None
    assert (await mgr.prepare_chat(Store(), message="first")).request.model == "claude-alias"
    with pytest.raises(AgentHarnessError) as err:
        await mgr.prepare_chat(Store(), harness="bad", message="x")
    assert err.value.status_code == 400
    with pytest.raises(AgentHarnessError) as err:
        await mgr.prepare_chat(Store(), harness="pi", session_id="unknown", message="x")
    assert err.value.status_code == 409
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
    for store, harness in [(SimpleNamespace(slug="elsewhere"), "claude-acp"), (Store(), "codex-acp")]:
        with pytest.raises(AgentHarnessError) as err:
            await mgr.prepare_chat(store, harness=harness, session_id="sid", message="no")
        assert err.value.status_code == 409
    updates = [e async for e in mgr.stream_prepared(Store(), follow)]
    assert updates[-1]["type"] == "done" and not follow.lock.locked()
    mgr.registry.unregister("claude-acp")
    with pytest.raises(AgentHarnessError):
        mgr.get_harness("claude-acp")


async def test_unavailable_default_and_unbound_session(cfg, fake_cli, tmp_path, monkeypatch):
    projects = tmp_path / ".claude" / "projects"
    projects.mkdir(parents=True)
    (projects / "legacy.jsonl").write_text(json.dumps({
        "type": "user", "message": {"role": "user", "content": "[autopsy context: dataset='test-dataset']"}
    }))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    mgr = AgentManager(cfg)
    assert mgr.status()["active_harness"] is None
    with pytest.raises(AgentHarnessError) as err:
        await mgr.list_models("auto")
    assert err.value.status_code == 503
    for harness in (None, "pi", "claude-acp"):
        with pytest.raises(AgentHarnessError, match="Unknown session for this harness") as err:
            await mgr.prepare_chat(Store(), harness=harness, session_id="legacy", message="hi")
        assert err.value.status_code == 409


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
    fake_cli("pi", events=[{"type": "session", "id": "shared"}, {"type": "agent_end"}])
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
    fake_cli("pi", events=[{"type": "session", "id": "eperm-s"}, {"type": "agent_end"}])

    def _raise_eperm(_pid: int, _sig: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr("autopsy.agents.process.os.killpg", _raise_eperm)
    mgr = AgentManager(cfg)
    async with aclosing(mgr.chat_stream(Store(), message="go")) as stream:
        async for event in stream:
            if event["type"] == "session":
                break


async def test_pi_multi_message_paragraph_breaks(cfg, fake_cli):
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


# This is an independent ACP peer. Every interaction below crosses OS pipes.
FAKE_ACP = r"""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import acp
from acp import schema as s

mode = os.environ.get("TEST_ACP_MODE", "")
sid = os.environ.get("TEST_ACP_SID", "sid")

def record(method, **params):
    with open(os.environ["TEST_ACP_LOG"], "a") as out:
        print(json.dumps({"method": method, **params}), file=out)

def text(value):
    return s.TextContentBlock(type="text", text=value)

def config():
    choices = [s.SessionConfigSelectOption(value="org/x", name="Model X"),
               s.SessionConfigSelectOption(value="plain", name="Plain")]
    if mode == "group":
        choices = [s.SessionConfigSelectGroup(group="org", name="Group Name", options=choices)]
    return [
        s.SessionConfigOptionSelect(id="model-choice", category="model", name="Model",
                                    current_value="plain", options=choices),
        s.SessionConfigOptionSelect(id="effort", category="thought_level", name="Thinking",
                                    current_value="high", options=[s.SessionConfigSelectOption(value="high", name="High")]),
    ]

class Peer(acp.Agent):
    def on_connect(self, conn):
        self.conn = conn

    async def initialize(self, protocol_version, client_capabilities, client_info, **kw):
        record(
            "initialize",
            version=protocol_version,
            capabilities=client_capabilities.model_dump(),
            client=client_info.model_dump(),
            pid=os.getpid(),
            argv=sys.argv[1:],
            opencode_config=os.environ.get("OPENCODE_CONFIG_CONTENT"),
        )
        return s.InitializeResponse(protocol_version=1, agent_capabilities=s.AgentCapabilities(load_session=mode != "no-load"))

    async def new_session(self, cwd, mcp_servers, **kw):
        record("new", cwd=cwd, process_cwd=os.getcwd(), servers=[v.model_dump() for v in mcp_servers])
        return s.NewSessionResponse(session_id=sid, config_options=config())

    async def load_session(self, cwd, mcp_servers, session_id, **kw):
        record("load", cwd=cwd, session=session_id, servers=[v.model_dump() for v in mcp_servers])
        await self.conn.session_update(session_id, s.AgentMessageChunk(content=text("historical replay")))
        return s.LoadSessionResponse(config_options=config())

    async def set_config_option(self, config_id, session_id, value, **kw):
        record("config", id=config_id, value=value, sid=session_id)
        return s.SetSessionConfigOptionResponse(config_options=config())

    async def cancel(self, session_id, **kw):
        record("cancel", sid=session_id)

    async def prompt(self, session_id, prompt, **kw):
        record("prompt", text=prompt[0].text, session=session_id)
        async def emit(update):
            await self.conn.session_update(session_id, update)
        if mode == "permissions":
            for case in json.loads(os.environ["TEST_ACP_CASES"]):
                opts = [s.PermissionOption(option_id=k, name=k, kind=k) for k in case["options"]]
                call = s.ToolCallUpdate(tool_call_id="t", **case["call"])
                answer = await self.conn.request_permission(session_id=session_id, tool_call=call, options=opts)
                record("permission", outcome=getattr(answer.outcome, "option_id", answer.outcome.outcome))
            for method, params in [
                ("read_text_file", {"path": "/test"}),
                ("write_text_file", {"path": "/test", "content": ""}),
                ("create_terminal", {"command": "ignored"}),
                *((name, {"terminal_id": "t"}) for name in
                  ["terminal_output", "wait_for_terminal_exit", "kill_terminal", "release_terminal"]),
            ]:
                try:
                    await getattr(self.conn, method)(session_id=session_id, **params)
                except acp.RequestError as exc:
                    record("unavailable", name=method, code=exc.code)
        elif mode == "detached-exit":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"], start_new_session=True)
            record("detached", pid=child.pid)
            os._exit(3)
        elif mode == "hang":
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            record("processes", leader=os.getpid(), child=child.pid, pgid=os.getpgid(child.pid))
            await emit(s.AgentMessageChunk(content=text("ready")))
            await asyncio.sleep(120)
        elif mode == "stream":
            await emit(s.AgentMessageChunk(content=text("Checking")))
            await emit(s.AgentMessageChunk(content=text(" SQL.")))
            for _ in range(2):
                await emit(s.AgentThoughtChunk(content=text("private")))
            await emit(s.AgentMessageChunk(content=text("Running.")))
            args = {"sql": "SELECT 1"}
            await emit(s.ToolCallStart(tool_call_id="t", title="Run query", name="autopsy_ea_run_sql", raw_input=args))
            chart = {"title": "Count", "sql": "SELECT 1", "mosaic_spec": {"plot": []}}
            content = s.ContentToolCallContent(type="content", content=text(json.dumps(dict(chart, title="Trend"))))
            for _ in range(2):
                await emit(s.ToolCallProgress(tool_call_id="t", status="completed", raw_input=args,
                                              raw_output={"chart": chart}, content=[content]))
            await emit(s.AgentMessageChunk(content=text("Finished.")))
        else:
            await emit(s.AgentMessageChunk(content=text("Answer")))
        return s.PromptResponse(stop_reason=os.environ.get("TEST_ACP_STOP", "end_turn"))

if mode in {"auth", "silent", "exit"}:
    print("diagnostic tail", file=sys.stderr, flush=True)
    if mode == "exit":
        sys.exit(7)
    if mode == "auth":
        print("Please visit the following URL to authorize the application:", end="", flush=True)
    time.sleep(120)
else:
    asyncio.run(acp.run_agent(Peer()))
"""


@pytest.fixture
def fake_acp(tmp_path, monkeypatch):
    binaries = tmp_path / "bin"
    binaries.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(binaries))
    log = tmp_path / "acp.jsonl"
    monkeypatch.setenv("TEST_ACP_LOG", str(log))

    def install(name="opencode"):
        binary = binaries / name
        binary.write_text(f"#!{sys.executable}\n" + FAKE_ACP)
        binary.chmod(0o700)
        return log

    return install


def calls(log, method):
    return [
        c for line in log.read_text().splitlines() if (c := json.loads(line))["method"] == method
    ]


async def test_acp_chat_and_resume(cfg, fake_acp, monkeypatch):
    log = fake_acp("claude-code-acp")
    monkeypatch.setenv("TEST_ACP_SID", "session:123")
    runner = ClaudeCodeAgentRunner(cfg, None)
    mgr = AgentManager(cfg)
    assert runner.status()["claude_cli_available"] and mgr.status()["claude_cli_available"]
    assert mgr.get_harness().status().binary_name == "claude-code-acp"
    origin = "http://example.test"
    events = [
        e
        async for e in mgr.chat_stream(
            Store(),
            message="question",
            server_origin=origin,
            model="x",
            provider="org",
            thinking="high",
        )
    ]
    assert events[-1]["type"] == "done", events
    assert events[1]["type"] == "session" and events[1]["session_id"] == "session:123"
    (init,) = calls(log, "initialize")
    assert init["version"] == 1 and init["client"]["name"] == "autopsy"
    caps = init["capabilities"]
    assert not caps["terminal"] and not any((caps["fs"] or {}).values())
    (new,) = calls(log, "new")
    assert (
        new["cwd"]
        == new["process_cwd"]
        == str(Path(cfg.storage_uri) / "_agent_state/claude-acp" / Store.slug)
    )
    (server,) = new["servers"]
    assert [server["command"], *server["args"]] == mcp.mcp_command()
    env = {v["name"]: v["value"] for v in server["env"]}
    assert env["AUTOPSY_URL"] == origin and env["AUTOPSY_STORAGE_URI"] == str(
        Path(cfg.storage_uri).resolve()
    )
    assert env["AUTOPSY_LOCKED_DATASET"] == Store.slug and env["AUTOPSY_MCP_PROFILE"] == "chat"
    assert [(c["id"], c["value"]) for c in calls(log, "config")] == [
        ("model-choice", "org/x"),
        ("effort", "high"),
    ]
    (first,) = calls(log, "prompt")
    assert "quail-sql-traces" in first["text"] and "[autopsy context:" in first["text"]
    assert first["text"].endswith("question")

    # The manager must choose the bound ACP harness even if Pi becomes available.
    pi = Path(os.environ["PATH"]) / "pi"
    pi.touch(mode=0o700)
    assert mgr.resolve_harness_id() == "pi"
    turn = await mgr.prepare_chat(
        Store(), session_id="session:123", message="follow up", server_origin=origin
    )
    assert turn.harness_id == "claude-acp" and not turn.request.include_context
    events = [e async for e in mgr.stream_prepared(Store(), turn)]
    assert events[-1]["type"] == "done", events
    assert calls(log, "load")[-1]["servers"] == new["servers"]
    assert calls(log, "prompt")[-1]["text"] == "follow up"
    assert [e["text"] for e in events if e["type"] == "delta"] == ["Answer"]
    monkeypatch.setenv("TEST_ACP_MODE", "no-load")
    events = [
        e async for e in runner.chat_stream(Store(), message="again", session_id="session:123")
    ]
    assert events[-1]["type"] == "error" and "does not support loading" in events[-1]["error"]
    assert len(calls(log, "load")) == 1


@pytest.mark.parametrize("grouped", [False, True])
async def test_acp_model_catalog(cfg, fake_acp, monkeypatch, grouped):
    log = fake_acp()
    if grouped:
        monkeypatch.setenv("TEST_ACP_MODE", "group")
    harness = AgentManager(cfg).get_harness("opencode")
    results = await asyncio.gather(harness.list_models(), harness.list_models())
    assert results[0] == results[1]
    models, error = results[0]
    assert error is None
    assert [(m.id, m.label, m.provider, m.thinking_levels) for m in models] == [
        ("org/x", "Model X", "Group Name" if grouped else "org", ("high",)),
        ("plain", "Plain", "Group Name" if grouped else None, ("high",)),
    ]
    assert len(calls(log, "initialize")) == 1
    (new,) = calls(log, "new")
    assert new["servers"] == [] and new["cwd"] == str(Path(cfg.storage_uri) / "_agent_state/_probe")


@pytest.mark.parametrize(
    ("mode", "error"), [("silent", "timed out"), ("auth", "non-JSON-RPC"), ("exit", "exit code 7")]
)
async def test_acp_startup_failures(cfg, fake_acp, monkeypatch, mode, error):
    fake_acp()
    monkeypatch.setenv("TEST_ACP_MODE", mode)
    timeout = 0.8 if mode == "silent" else 15
    spec = AcpHarnessSpec(
        "test",
        "Test",
        ("opencode",),
        handshake_timeout_s=timeout,
        model_discovery_timeout_s=timeout,
    )
    harness = AcpAgentHarness(cfg, spec=spec)
    loop = asyncio.get_running_loop()
    unhandled: list[dict] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))
    try:
        async with asyncio.timeout(6):
            models, message = await harness.list_models()
            assert models == [] and error in message and "diagnostic tail" in message
            events = [e async for e in harness.chat_stream(Store(), HarnessChatRequest("hello"))]
        await asyncio.sleep(0)
        import gc

        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(prev_handler)
    assert events[-1]["type"] == "error" and error in events[-1]["error"]
    assert "diagnostic tail" in events[-1]["error"]
    assert not unhandled, f"Unretrieved background task exceptions: {unhandled}"


async def test_acp_permissions(cfg, fake_acp, monkeypatch):
    log = fake_acp()
    monkeypatch.setenv("TEST_ACP_MODE", "permissions")
    opts = ["allow_always", "reject_always", "allow_once", "reject_once"]
    cases = [
        ({"name": "ea_run_sql", "title": "Run query", "raw_input": SQL}, opts, "allow_once"),
        ({"name": "mcp__autopsy__ea_create_chart"}, ["allow_always"], "allow_always"),
        ({"field_meta": {"toolName": "autopsy_ea_run_sql"}}, opts, "allow_once"),
        # Display titles without programmatic tool identity must be denied (fail-closed)
        ({"title": "mcp__autopsy__ea_create_chart"}, ["allow_always"], "cancelled"),
        ({"title": "autopsy_ea_run_sql"}, opts, "reject_once"),
        ({"title": "Run ea_run_sql"}, opts, "reject_once"),
        (
            {
                "name": "bash",
                "title": "ea_run_sql",
                "kind": "execute",
                "raw_input": {"command": "ignored"},
            },
            opts,
            "reject_once",
        ),
        ({"name": "ea_run_sql", "raw_input": {"command": "ignored"}}, opts, "reject_once"),
        ({"name": "ea_run_sql", "raw_input": {"file_path": "/test"}}, opts, "reject_once"),
        ({"name": "ea_run_sql", "kind": "edit"}, opts, "reject_once"),
        ({"name": "ea_delete_note"}, ["reject_always"], "reject_always"),
        ({"name": "ea_import_traces"}, ["allow_once"], "cancelled"),
        ({"name": "ea_run_sql"}, ["reject_once"], "reject_once"),
    ]
    monkeypatch.setenv(
        "TEST_ACP_CASES", json.dumps([{"call": c, "options": o} for c, o, _ in cases])
    )
    events = [e async for e in AgentManager(cfg).chat_stream(Store(), message="permissions")]
    assert events[-1]["type"] == "done", events
    assert [c["outcome"] for c in calls(log, "permission")] == [
        expected for _, _, expected in cases
    ]
    assert [c["code"] for c in calls(log, "unavailable")] == [-32601] * 7
    # OpenCode preset must launch in --pure mode routing non-Autopsy tools to ACP permission denial
    (init,) = calls(log, "initialize")
    assert init["argv"] == ["acp", "--pure"]
    oc_policy = json.loads(init["opencode_config"])
    assert oc_policy["permission"]["*"] == "ask"
    assert oc_policy["permission"]["autopsy_ea_run_sql"] == "allow"
    assert "autopsy_ea_delete_note" not in oc_policy["permission"]


async def test_acp_update_stream(cfg, fake_acp, monkeypatch):
    fake_acp()
    monkeypatch.setenv("TEST_ACP_MODE", "stream")
    events = [e async for e in AgentManager(cfg).chat_stream(Store(), message="stream")]
    assert events[-1]["type"] == "done", events
    assert [e["text"] for e in events if e["type"] == "delta"] == [
        "Checking",
        " SQL.",
        "\n\nRunning.",
        "\n\nFinished.",
    ]
    assert [e["status"] for e in events if e["type"] == "status"][1:] == [
        "streaming…",
        "thinking…",
        "streaming…",
        "running ea_run_sql…",
        "finished ea_run_sql",
        "streaming…",
    ]
    assert [
        (e["type"], e["call_id"], e["name"], e.get("sql"))
        for e in events
        if e["type"] in ("tool", "tool_sql")
    ] == [
        ("tool", "t", "ea_run_sql", None),
        ("tool_sql", "t", "ea_run_sql", "SELECT 1"),
    ]
    assert [e["chart"]["title"] for e in events if e["type"] == "chart"] == ["Count", "Trend"]
    assert "private" not in json.dumps(events)


@pytest.mark.parametrize("reason", ["max_tokens", "max_turn_requests", "refusal", "cancelled"])
async def test_acp_stop_reasons(cfg, fake_acp, monkeypatch, reason):
    fake_acp()
    monkeypatch.setenv("TEST_ACP_STOP", reason)
    events = [e async for e in AgentManager(cfg).chat_stream(Store(), message="go")]
    terminal = [e for e in events if e["type"] in ("error", "done")]
    assert len(terminal) == 1
    if reason in ("refusal", "cancelled"):
        assert terminal[0]["error"] == f"OpenCode (ACP) stopped ({reason})."
    else:
        assert terminal[0]["type"] == "done"


@pytest.mark.parametrize("disconnect", ["aclose", "task_cancel", "cancel_scope"])
async def test_acp_disconnect(cfg, fake_acp, monkeypatch, disconnect):
    log = fake_acp()
    monkeypatch.setenv("TEST_ACP_MODE", "hang")
    async with asyncio.timeout(6):
        async with aclosing(AgentManager(cfg).chat_stream(Store(), message="wait")) as stream:
            async for event in stream:
                if event["type"] == "delta":
                    break
            if disconnect == "task_cancel":
                pending = asyncio.create_task(anext(stream))
                await asyncio.sleep(0)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            elif disconnect == "cancel_scope":
                with anyio.CancelScope() as scope:
                    scope.cancel()
                    await anext(stream)
        assert calls(log, "cancel") == [{"method": "cancel", "sid": "sid"}]
        (pids,) = calls(log, "processes")
        assert pids["leader"] == pids["pgid"]
        for pid in (pids["leader"], pids["child"]):
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                if sys.platform == "linux":
                    stat = Path(f"/proc/{pid}/stat")
                    if not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                        break
                await asyncio.sleep(0.02)


def test_acp_config_and_auto_order(cfg, fake_cli, monkeypatch):
    expected = ("pi-acp", "pi", "opencode", "gemini", "codex-acp", "claude-acp")
    assert registry.DEFAULT_AUTO_ORDER == expected
    mgr = AgentManager(cfg)
    for hid in reversed(expected):
        fake_cli("claude-code-acp" if hid == "claude-acp" else hid)
        assert mgr.resolve_harness_id() == hid
    for raw in (
        '{"my-agent":["custom","--acp"]}',
        '{"my-agent":{"command":["custom","--acp"],"display_name":"Custom"}}',
        '[{"id":"my-agent","command":["custom","--acp"],"display_name":"Custom"}]',
    ):
        (spec,) = parse_acp_harnesses_config(raw)
        assert spec.harness_id == "my-agent" and spec.command == ("custom", "--acp")
        monkeypatch.setenv("AUTOPSY_ACP_HARNESSES", raw)
        assert AgentManager(Settings()).registry.has("my-agent")
    cfg.acp_harnesses = '{"gemini":["custom","--acp"]}'
    assert default_registry(settings=cfg).create("gemini", cfg).binary_name == "custom"
    for raw in (
        "[]oops",
        "42",
        '{"auto":["x"]}',
        '{"../bad":["x"]}',
        '{"ok":[]}',
        '{"ok":"x"}',
        '[{"id":"ok","command":[" "]}]',
        '[{"command":["x"]}]',
    ):
        with pytest.raises(ValueError):
            parse_acp_harnesses_config(raw)


@pytest.mark.parametrize(
    ("harness", "invalid"),
    [
        ("pi", "pi:123"),
        ("pi", ""),
        ("opencode", ""),
        ("opencode", "a" * 257),
        ("opencode", "bad\x7f"),
        ("opencode", "bad\x00"),
        ("opencode", "a/b"),
        ("opencode", "a\\b"),
        ("opencode", "a..b"),
    ],
)
async def test_session_id_validation(cfg, harness, invalid):
    with pytest.raises(AgentHarnessError, match="Invalid session ID") as exc:
        await AgentManager(cfg).prepare_chat(
            Store(), harness=harness, session_id=invalid, message="resume"
        )
    assert exc.value.status_code == 409


async def test_detached_grandchild_cannot_block_pipe_teardown():
    # The intentionally detached helper holds both output pipes past process-group death.
    child = "import time; time.sleep(15)"
    leader = (
        "import os,subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c',sys.argv[1]],start_new_session=True); "
        "print(p.pid,flush=True); time.sleep(15)"
    )

    async def stream():
        async with run_process([sys.executable, "-c", leader, child]) as stdout:
            yield int(await stdout.readline())

    detached = None
    try:
        async with asyncio.timeout(6), aclosing(stream()) as events:
            detached = await anext(events)
            assert os.getpgid(detached) == detached
    finally:
        if detached is not None:
            try:
                os.kill(detached, 15)
            except ProcessLookupError:
                pass


async def test_acp_disconnect_after_session_binding(cfg, fake_acp):
    log = fake_acp()
    async with aclosing(AgentManager(cfg).chat_stream(Store(), message="question")) as stream:
        async for event in stream:
            if event["type"] == "session":
                break
    assert calls(log, "cancel") == [{"method": "cancel", "sid": "sid"}]
    assert calls(log, "prompt") == []


async def test_acp_leader_exit_with_detached_helper_does_not_hang(cfg, fake_acp, monkeypatch):
    log = fake_acp()
    monkeypatch.setenv("TEST_ACP_MODE", "detached-exit")
    detached_pid = None
    try:
        async with asyncio.timeout(5):
            events = [e async for e in AgentManager(cfg).chat_stream(Store(), message="crash")]
        assert events[-1]["type"] == "error"
        assert "exited before completing the turn (exit code 3)" in events[-1]["error"]
        detached_pid = calls(log, "detached")[0]["pid"]
    finally:
        if detached_pid is not None:
            try:
                os.kill(detached_pid, 15)
            except ProcessLookupError:
                pass


async def test_acp_non_resumable_capability_propagated(cfg, fake_acp, monkeypatch):
    fake_acp()
    monkeypatch.setenv("TEST_ACP_MODE", "no-load")
    mgr = AgentManager(cfg)
    events = [e async for e in mgr.chat_stream(Store(), message="one shot")]
    session_ev = next(e for e in events if e["type"] == "session")
    assert session_ev["resumable"] is False
    assert events[-1]["type"] == "done" and events[-1]["resumable"] is False
    assert mgr.get_harness("opencode").status().capabilities.session_resume is False
