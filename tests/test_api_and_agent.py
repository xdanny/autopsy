"""End-to-end FastAPI tests: Datasette URLs (.json/.csv/.jsonl/.parquet), Compare, Axial Codes, Agent."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from autopsy.config import Settings
from autopsy.server import create_app


def test_datasette_endpoints_and_agent_panel(tmp_path: Path) -> None:
    app = create_app(Settings(storage_uri=str(tmp_path)))
    client = TestClient(app)

    # Seed demo dataset
    r = client.post("/api/v1/datasets/swe-bench-qwen/seed-demo")
    assert r.status_code == 200
    tids = r.json()["trace_ids"]

    # Datasets list
    assert client.get("/d.json").status_code == 200

    # Traces in all 4 Datasette formats
    rj = client.get("/d/swe-bench-qwen/traces.json?outcome=fail")
    assert rj.status_code == 200
    assert rj.json()["total_count"] >= 30

    rcsv = client.get("/d/swe-bench-qwen/traces.csv?outcome=fail")
    assert rcsv.status_code == 200
    assert "trace_id" in rcsv.text

    rjsonl = client.get("/d/swe-bench-qwen/traces.jsonl")
    assert rjsonl.status_code == 200
    assert len(rjsonl.text.strip().splitlines()) == 60

    rparq = client.get("/d/swe-bench-qwen/traces.parquet")
    assert rparq.status_code == 200
    assert rparq.content[:4] == b"PAR1"

    # Full trace detail + note add/delete
    qwen_id = tids["django__14915_qwen"]
    sonnet_id = tids["django__14915_sonnet"]
    det = client.get(f"/d/swe-bench-qwen/traces/{qwen_id}.json").json()
    assert len(det["turns"]) == 8
    assert [t["turn"] for t in det["turns"]] == [1, 2, 3, 4, 5, 6, 7, 8]

    add_note = client.post(
        "/api/v1/datasets/swe-bench-qwen/annotations",
        json={"trace_id": qwen_id, "note_text": "Skipped test at turn 6", "trigger_rerun": False},
    )
    assert add_note.status_code == 200
    ann_id = add_note.json()["annotation_id"]
    del_note = client.delete(f"/api/v1/datasets/swe-bench-qwen/annotations/{ann_id}")
    assert del_note.status_code == 200

    # Compare endpoint
    cmp = client.get(f"/d/swe-bench-qwen/compare/{qwen_id}/{sonnet_id}.json")
    assert cmp.status_code == 200
    assert cmp.json()["structural_div_turn"] == 5
    assert cmp.json()["semantic_divergence"] is not None

    # Unified DataFusion SQL endpoint
    sql_r = client.get("/d/swe-bench-qwen/sql.json", params={"sql": "SELECT COUNT(*) AS c FROM traces"})
    assert sql_r.status_code == 200
    assert sql_r.json()["rows"][0]["c"] == 60

    # Agent status + honest response when local `claude` CLI is not present, plus Dashboard pin/unpin & UI focus
    st_r = client.get("/api/v1/agent/status")
    assert st_r.status_code == 200
    assert "claude_cli_available" in st_r.json()

    focus_r = client.post(
        "/api/v1/datasets/swe-bench-qwen/ui/focus",
        json={"tab": "traces", "axial_code": "masked_test_failure"},
    )
    assert focus_r.status_code == 200
    assert focus_r.json()["pushed"] is True

    # Pin & unpin a chart on the Dashboard
    charts_r = client.get("/d/swe-bench-qwen/charts.json")
    assert charts_r.status_code == 200
    spec = charts_r.json()["charts"]["model-breakdown"]["mosaic_spec"]

    pin_r = client.post(
        "/api/v1/datasets/swe-bench-qwen/charts/pin",
        json={"title": "Failure Breakdown", "sql": "SELECT 1", "mosaic_spec": spec},
    )
    assert pin_r.status_code == 200
    pinned_slug = pin_r.json()["slug"]
    dash = client.get("/d/swe-bench-qwen/dashboard.json").json()
    assert any(c["slug"] == pinned_slug for c in dash["pinned_charts"])
    assert client.delete(f"/api/v1/datasets/swe-bench-qwen/charts/{pinned_slug}").status_code == 200

    mosaic_r = client.post(
        "/api/v1/datasets/swe-bench-qwen/mosaic",
        json={"type": "arrow", "sql": "SELECT axial_code, COUNT(*) AS n FROM trace_analysis GROUP BY axial_code"},
    )
    assert mosaic_r.status_code == 200
    assert mosaic_r.headers["content-type"].startswith("application/vnd.apache.arrow.stream")
    import pyarrow.ipc as pa_ipc

    with pa_ipc.open_stream(mosaic_r.content) as reader:
        tbl = reader.read_all()
    assert tbl.num_rows >= 3

    # Human view counter + open-code review (accept single + bulk accept by raw_code)
    vw = client.post(f"/api/v1/datasets/swe-bench-qwen/traces/{qwen_id}/view")
    assert vw.status_code == 200
    assert vw.json()["human_views"] == 1

    det_after = client.get(f"/d/swe-bench-qwen/traces/{qwen_id}.json").json()
    assert det_after["human_views"] == 1
    assert det_after["ai_review_count"] >= 1

    bulk_acc = client.post(
        "/api/v1/datasets/swe-bench-qwen/codes/review",
        json={"raw_code": "blind_retry_loop", "status": "accepted"},
    )
    assert bulk_acc.status_code == 200
    assert bulk_acc.json()["updated"] >= 1

    acc_traces = client.get("/d/swe-bench-qwen/traces.json?review_status=accepted").json()
    assert acc_traces["total_count"] >= bulk_acc.json()["updated"]

    # Without a Quail GPU backend connected, starting an AI-SQL run returns HTTP 503 (never simulates)
    if client.get("/api/health").json()["backend"] == "unconfigured":
        no_gpu = client.post("/api/v1/datasets/swe-bench-qwen/runs", json={"run_type": "open_code_uncoded"})
        assert no_gpu.status_code == 503
        assert "No Quail GPU backend" in no_gpu.json()["detail"]

    # Runtime Quail GPU server connect / status / disconnect endpoints
    qst = client.get("/api/v1/quail/status")
    assert qst.status_code == 200
    assert "modal_cli_available" in qst.json()

    conn = client.post(
        "/api/v1/quail/connect",
        json={"endpoint": "grpc://127.0.0.1:50051", "model": "qwen4-35b-a3b-fp8", "warm": False},
    )
    assert conn.status_code == 200
    assert conn.json()["backend"] == "quail-flight"
    assert client.get("/api/health").json()["backend"] == "quail-flight"

    disc = client.post("/api/v1/quail/disconnect")
    assert disc.status_code == 200
    assert disc.json()["endpoint"] == ""


def test_pluggable_agent_api_and_agent_sql_endpoints(tmp_path: Path) -> None:
    import json
    from typing import Any, AsyncIterator

    from fake_quail import FakeQuailExecutor

    from autopsy.agents.base import (
        BaseAgentHarness,
        HarnessCapabilities,
        HarnessChatRequest,
        HarnessModel,
        HarnessStatus,
    )
    from autopsy.cli import _apply_agent_cli_options

    cfg = Settings(storage_uri=str(tmp_path))
    _apply_agent_cli_options(cfg, agent_harness="stub", agent_model="stub-pro", agent_thinking="high")
    assert cfg.agent_harness == "stub"
    assert cfg.agent_model == "stub-pro"
    assert cfg.agent_thinking == "high"

    seen_requests: list[HarnessChatRequest] = []

    class _StubHarness(BaseAgentHarness):
        harness_id = "stub"
        display_name = "Stub Agent"
        binary_name = "stub-cli"

        def status(self) -> HarnessStatus:
            return HarnessStatus(
                id=self.harness_id,
                display_name=self.display_name,
                binary_name=self.binary_name,
                path="/usr/local/bin/stub-cli",
                available=True,
                capabilities=HarnessCapabilities(thinking_selection=True, skills=True),
            )

        async def list_models(self) -> tuple[list[HarnessModel], str | None]:
            return (
                [
                    HarnessModel(
                        id="stub-pro",
                        provider="local",
                        label="local/stub-pro",
                        source="discovered",
                        thinking_levels=("low", "high"),
                    )
                ],
                None,
            )

        async def chat_stream(self, store, request: HarnessChatRequest) -> AsyncIterator[dict[str, Any]]:
            seen_requests.append(request)
            sid = request.session_id or "stub-sess-1"
            yield {"type": "session", "session_id": sid}
            yield {"type": "status", "status": "working…"}
            yield {"type": "tool", "name": "ea_run_sql", "call_id": "call-1"}
            yield {"type": "tool_sql", "name": "ea_run_sql", "call_id": "call-1", "sql": "SELECT COUNT(*) FROM traces"}
            yield {"type": "delta", "text": f"echo:{request.message}|ctx={request.include_context}|model={request.model}"}
            yield {"type": "done", "session_id": sid}

    class _UnavailableHarness(BaseAgentHarness):
        harness_id = "missing_harness"
        display_name = "Missing Harness"
        binary_name = "no-such-bin"

        def status(self) -> HarnessStatus:
            return HarnessStatus(
                id=self.harness_id,
                display_name=self.display_name,
                binary_name=self.binary_name,
                path=None,
                available=False,
                reason="Binary 'no-such-bin' not found on PATH.",
            )

        async def list_models(self) -> tuple[list[HarnessModel], str | None]:
            return ([], "unavailable")

        async def chat_stream(self, store, request: HarnessChatRequest) -> AsyncIterator[dict[str, Any]]:
            if False:
                yield {}

    app = create_app(cfg)
    app.state.agent_manager.registry.register("stub", _StubHarness)
    app.state.agent_manager.registry.register("missing_harness", _UnavailableHarness)

    client = TestClient(app)
    assert client.post("/api/v1/datasets/ds-a/seed-demo").status_code == 200
    assert client.post("/api/v1/datasets/ds-b/seed-demo").status_code == 200

    # Status exposes legacy + pluggable harness metadata
    st = client.get("/api/v1/agent/status").json()
    assert st["default_harness"] == "stub"
    assert st["active_harness"] == "stub"
    assert st["any_available"] is True
    assert "claude_cli_available" in st
    assert any(h["id"] == "stub" and h["available"] for h in st["harnesses"])
    assert any(h["id"] == "pi" for h in st["harnesses"])
    assert any(h["id"] == "pi-acp" for h in st["harnesses"])
    assert any(h["id"] == "opencode" for h in st["harnesses"])
    assert any(h["id"] == "gemini" for h in st["harnesses"])
    assert any(h["id"] == "codex-acp" for h in st["harnesses"])
    assert any(h["id"] == "claude-acp" for h in st["harnesses"])

    # Models endpoint
    m_ok = client.get("/api/v1/agent/models", params={"harness": "stub"})
    assert m_ok.status_code == 200
    assert m_ok.json()["models"][0]["id"] == "stub-pro"

    assert client.get("/api/v1/agent/models", params={"harness": "does_not_exist"}).status_code == 400
    assert client.get("/api/v1/agent/models", params={"harness": "missing_harness"}).status_code == 503

    # Pre-flight validation before streaming
    assert (
        client.post("/api/v1/datasets/ds-a/agent/chat/stream", json={"message": "hi", "harness": "nope"}).status_code
        == 400
    )
    assert (
        client.post(
            "/api/v1/datasets/ds-a/agent/chat/stream",
            json={"message": "hi", "harness": "missing_harness"},
        ).status_code
        == 503
    )

    # Turn 1: fresh chat
    r1 = client.post(
        "/api/v1/datasets/ds-a/agent/chat/stream",
        json={"message": "hello", "harness": "stub", "model": "stub-pro", "provider": "local"},
    )
    assert r1.status_code == 200
    events1 = [json.loads(line) for line in r1.text.strip().splitlines() if line.strip()]
    assert events1[0]["type"] == "session"
    assert events1[0]["session_id"] == "stub-sess-1"
    assert events1[0]["harness"] == "stub"
    assert any(e["type"] == "tool_sql" and e.get("call_id") == "call-1" for e in events1)
    assert any(e["type"] == "delta" and "ctx=True" in e["text"] for e in events1)
    assert events1[-1]["type"] == "done"

    # Turn 2: resumed chat skips first-turn context
    r2 = client.post(
        "/api/v1/datasets/ds-a/agent/chat/stream",
        json={"message": "follow up", "harness": "stub", "session_id": "stub-sess-1"},
    )
    assert r2.status_code == 200
    events2 = [json.loads(line) for line in r2.text.strip().splitlines() if line.strip()]
    assert any(e["type"] == "delta" and "ctx=False" in e["text"] for e in events2)
    assert len(seen_requests) == 2

    # Session conflict: same session on different dataset returns 409
    r_conflict = client.post(
        "/api/v1/datasets/ds-b/agent/chat/stream",
        json={"message": "wrong ds", "harness": "stub", "session_id": "stub-sess-1"},
    )
    assert r_conflict.status_code == 409

    # Server-owned agent SQL endpoint (plain DataFusion + Quail AI-SQL)
    sql_df = client.post(
        "/api/v1/datasets/ds-a/agent/sql",
        json={"sql": "SELECT COUNT(*) AS n FROM traces"},
    )
    assert sql_df.status_code == 200
    assert sql_df.json()["engine"] == "datafusion"
    assert sql_df.json()["rows"][0]["n"] == 60

    # Swap server executor with FakeQuailExecutor to test AI-SQL path + SSE progress without GPU
    app.state.executor = FakeQuailExecutor(cfg)
    sql_dry = client.post(
        "/api/v1/datasets/ds-a/agent/sql",
        json={"sql": "SELECT trace_id FROM traces WHERE AI.IF(PROMPT('fail? {0}', behavior_text))", "dry_run": True},
    )
    assert sql_dry.status_code == 200
    assert sql_dry.json()["engine"] == "quail"
    assert "explain" in sql_dry.json()

    q_events = app.state.bus.subscribe("ds-a")
    try:
        sql_live = client.post(
            "/api/v1/datasets/ds-a/agent/sql",
            json={"sql": "SELECT trace_id, AI.MAP(behavior_text, 'label', 16) AS open_code FROM traces LIMIT 5"},
        )
        assert sql_live.status_code == 200
        live_body = sql_live.json()
        assert live_body["engine"] == "quail"
        assert "summary" in live_body
        seen_bus: list[dict[str, Any]] = []
        while not q_events.empty():
            seen_bus.append(q_events.get_nowait())
        assert any(ev["event"] == "sql_progress" and ev["data"].get("status") == "done" for ev in seen_bus)
    finally:
        app.state.bus.unsubscribe("ds-a", q_events)


def test_internal_server_origin_and_agent_sql_disconnect_cancellation(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace
    from typing import Any

    from autopsy.quail_exec import QuailExecutor
    from autopsy.server import _internal_server_origin

    cfg = Settings(storage_uri=str(tmp_path), host="0.0.0.0", port=9123)
    # Ignores spoofed Host header port; prefers ASGI scope['server']
    spoof_req = SimpleNamespace(
        scope={"server": ("127.0.0.1", 9123)},
        url=SimpleNamespace(hostname="127.0.0.1", port=9999, scheme="http"),
    )
    assert _internal_server_origin(spoof_req, cfg) == "http://127.0.0.1:9123"

    # Brackets IPv6 listener addresses
    ipv6_req = SimpleNamespace(scope={"server": ("::", 9123)})
    assert _internal_server_origin(ipv6_req, cfg) == "http://[::1]:9123"

    # Falls back to cfg.host/cfg.port when ASGI server is testserver
    test_req = SimpleNamespace(scope={"server": ("testserver", 80)})
    assert _internal_server_origin(test_req, cfg) == "http://127.0.0.1:9123"

    # Honors explicit operator AUTOPSY_INTERNAL_URL
    monkeypatch.setenv("AUTOPSY_INTERNAL_URL", "http://127.0.0.1:7777/")
    assert _internal_server_origin(spoof_req, cfg) == "http://127.0.0.1:7777"
    monkeypatch.delenv("AUTOPSY_INTERNAL_URL")

    # Verify ASGI disconnect on /agent/sql cancels the running executor query promptly
    app = create_app(cfg)
    client = TestClient(app)
    assert client.post("/api/v1/datasets/cancel-ds/seed-demo").status_code == 200

    started = asyncio.Event()
    cancelled_ids: list[str] = []

    class _SlowExecutor(QuailExecutor):
        @property
        def backend_mode(self) -> str:
            return "quail-local"

        def cancel(self, query_id: str) -> bool:
            cancelled_ids.append(query_id)
            return super().cancel(query_id)

        async def execute_stream(self, *, query_id: str, **kwargs: Any):
            started.set()
            try:
                await asyncio.sleep(30)
                yield [], {}
            finally:
                pass

    app.state.executor = _SlowExecutor(cfg)

    async def _exercise_disconnect() -> None:
        disconnect_now = asyncio.Event()
        sent_body = False
        bus_q = app.state.bus.subscribe("cancel-ds")

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                body = (
                    b'{"sql": "SELECT trace_id FROM traces WHERE AI.IF(PROMPT(\'fail? {0}\', behavior_text))"}'
                )
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect_now.wait()
            return {"type": "http.disconnect"}

        async def send(_msg):
            pass

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/datasets/cancel-ds/agent/sql",
            "raw_path": b"/api/v1/datasets/cancel-ds/agent/sql",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "server": ("127.0.0.1", 9123),
            "client": ("127.0.0.1", 50000),
        }
        task = asyncio.create_task(app(scope, receive, send))
        await asyncio.wait_for(started.wait(), timeout=5.0)
        disconnect_now.set()
        await asyncio.wait_for(task, timeout=3.0)
        assert len(cancelled_ids) >= 1
        seen: list[dict[str, Any]] = []
        while not bus_q.empty():
            seen.append(bus_q.get_nowait())
        app.state.bus.unsubscribe("cancel-ds", bus_q)
        assert any(
            ev["event"] == "sql_progress"
            and ev["data"].get("status") == "error"
            and "cancelled" in str(ev["data"].get("error", "")).lower()
            for ev in seen
        )

    asyncio.run(_exercise_disconnect())


def test_flight_cancel_during_submit_close_race_and_idempotency(
    tmp_path: Path, monkeypatch
) -> None:
    """Regression tests for all 3 Arrow Flight cancellation races:
    1. Cancel arriving while client.submit() is in flight must cancel on the open client before close.
    2. Explicit cancel() racing with close() must complete before client.close() runs.
    3. Repeated cancel/cleanup triggers must invoke client.cancel() at most once and client.close() once.
    """
    import asyncio
    import threading
    import time

    import pyarrow as pa

    from autopsy import quail_exec
    from autopsy.quail_exec import QuailExecutor, _FlightQueryHandle

    # ── Case 1: Cancel during client.submit() ──
    submit_entered = threading.Event()
    allow_submit_return = threading.Event()
    worker_closed = threading.Event()
    events: list[str] = []

    class _FakeFlightClient:
        def __init__(self, endpoint: str, token: str | None = None) -> None:
            self.closed = False

        def upload_table(self, name: str, table: pa.Table, id_col: str | None = None) -> None:
            events.append(f"upload:{name}")

        def submit(self, sql: str, query_id: str | None = None) -> dict[str, str]:
            events.append("submit:enter")
            submit_entered.set()
            assert allow_submit_return.wait(timeout=5.0)
            events.append("submit:return")
            return {"id": "remote-q1"}

        def stream_batches(self, remote_id: str):
            events.append("stream_batches")
            raise AssertionError("stream_batches must not run after cancel during submit")

        def cancel(self, remote_id: str) -> None:
            assert not self.closed, "cancel() called on a closed Flight client"
            events.append(f"cancel:{remote_id}")

        def close(self) -> None:
            assert not self.closed, "close() called more than once"
            self.closed = True
            events.append("close")
            worker_closed.set()

    monkeypatch.setattr(quail_exec, "QuailFlightClient", _FakeFlightClient)
    cfg = Settings(storage_uri=str(tmp_path), quail_endpoint="grpc://127.0.0.1:50051")
    executor = QuailExecutor(cfg)

    async def _run_cancel_during_submit() -> None:
        stream = executor.execute_stream(
            query_id="q-submit",
            sql="SELECT 1",
            tables={"traces": pa.table({"trace_id": ["t1"]})},
        )
        consumer = asyncio.create_task(stream.__anext__())
        assert await asyncio.to_thread(submit_entered.wait, 5.0)
        # Cancel both via explicit executor.cancel() AND task cancellation while submit() is still blocked
        executor.cancel("q-submit")
        consumer.cancel()
        try:
            await consumer
        except (asyncio.CancelledError, StopAsyncIteration):
            pass
        # Now let submit() return its remote_id; worker must cancel before closing
        allow_submit_return.set()
        assert await asyncio.to_thread(worker_closed.wait, 5.0)

    asyncio.run(_run_cancel_during_submit())
    assert events.count("cancel:remote-q1") == 1
    assert events.count("close") == 1
    assert events.index("cancel:remote-q1") < events.index("close")

    # ── Case 2 & 3: Explicit cancel() racing with close(), plus repeated cancel/close idempotency ──
    cancel_started = threading.Event()
    allow_cancel_finish = threading.Event()
    race_events: list[str] = []

    class _RaceClient:
        def __init__(self) -> None:
            self.closed = False

        def cancel(self, remote_id: str) -> None:
            assert not self.closed, "cancel() ran after close()"
            race_events.append(f"cancel:start:{remote_id}")
            cancel_started.set()
            assert allow_cancel_finish.wait(timeout=5.0)
            race_events.append(f"cancel:end:{remote_id}")

        def close(self) -> None:
            assert not self.closed, "close() ran twice"
            self.closed = True
            race_events.append("close")

    race_client = _RaceClient()
    handle = _FlightQueryHandle(race_client)  # type: ignore[arg-type]
    assert handle.register_remote_id("remote-q2") is True

    t_cancel = threading.Thread(target=handle.request_cancel)
    t_cancel.start()
    assert cancel_started.wait(timeout=5.0)

    # Start two concurrent close() calls and a second request_cancel() while the first cancel RPC is in flight
    t_close1 = threading.Thread(target=handle.close)
    t_close2 = threading.Thread(target=handle.close)
    t_cancel2 = threading.Thread(target=handle.request_cancel)
    t_close1.start()
    t_close2.start()
    t_cancel2.start()
    time.sleep(0.05)
    assert not race_client.closed, "close() must wait for in-flight cancel() RPC to finish"

    allow_cancel_finish.set()
    for t in (t_cancel, t_close1, t_close2, t_cancel2):
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert race_events == ["cancel:start:remote-q2", "cancel:end:remote-q2", "close"]


def test_cancel_active_run_offloads_rpc_and_flight_lost_submit_and_backpressure(
    tmp_path: Path, monkeypatch
) -> None:
    """Regression tests for:
    1. ErrorAnalysisLoop.cancel_active_run() never stalls the asyncio event loop during a slow Flight cancel RPC.
    2. A lost submit() reply after the server accepted query_id still issues best-effort cancel before close.
    3. Flight streaming bounds producer read-ahead when the consumer pauses, and wakes promptly on cancel.
    """
    import asyncio
    import threading
    import time

    import pyarrow as pa

    from autopsy import quail_exec
    from autopsy.loop import ErrorAnalysisLoop, EventBus
    from autopsy.quail_exec import QuailExecutor, _FlightQueryHandle
    from autopsy.store import StoreRegistry

    # ── 1. cancel_active_run() does not block the event loop ──
    cfg = Settings(storage_uri=str(tmp_path), quail_endpoint="grpc://127.0.0.1:50051")
    executor = QuailExecutor(cfg)
    cancel_calls: list[str] = []

    class _SlowCancelClient:
        def cancel(self, rid: str) -> None:
            time.sleep(0.18)
            cancel_calls.append(rid)

        def close(self) -> None:
            pass

    handle = _FlightQueryHandle(_SlowCancelClient())  # type: ignore[arg-type]
    assert handle.register_remote_id("slow-remote-id") is True
    executor._active_flight_handles["live-q"] = handle

    store = StoreRegistry(str(tmp_path)).create_dataset("cancel-loop-ds")
    loop_mgr = ErrorAnalysisLoop(cfg, executor, EventBus())

    async def _exercise_nonblocking_cancel() -> None:
        loop_mgr._active_state[store.slug] = {"quail_query_id": "live-q"}
        loop_mgr._running_tasks[store.slug] = ("live-q", asyncio.create_task(asyncio.sleep(30)))
        t0 = time.monotonic()
        timer_elapsed: list[float] = []

        async def _timer() -> None:
            await asyncio.sleep(0.01)
            timer_elapsed.append(time.monotonic() - t0)

        t_timer = asyncio.create_task(_timer())
        t_cancel = asyncio.create_task(loop_mgr.cancel_active_run(store))
        await t_timer
        assert timer_elapsed[0] < 0.1, f"Event loop stalled during cancel: {timer_elapsed[0]:.3f}s"
        await t_cancel
        assert cancel_calls == ["slow-remote-id"]

    asyncio.run(_exercise_nonblocking_cancel())

    # ── 2. Lost submit() reply still cancels the client-supplied query_id before close() ──
    lost_events: list[str] = []
    lost_closed = threading.Event()

    class _LostReplyClient:
        def __init__(self, endpoint: str, token: str | None = None) -> None:
            self.closed = False

        def upload_table(self, name: str, table: pa.Table, id_col: str | None = None) -> None:
            pass

        def submit(self, sql: str, query_id: str | None = None) -> dict[str, str]:
            lost_events.append(f"accepted:{query_id}")
            raise ConnectionError("reply lost after server accepted query")

        def cancel(self, remote_id: str) -> None:
            assert not self.closed
            lost_events.append(f"cancel:{remote_id}")

        def close(self) -> None:
            self.closed = True
            lost_events.append("close")
            lost_closed.set()

    monkeypatch.setattr(quail_exec, "QuailFlightClient", _LostReplyClient)
    exec_lost = QuailExecutor(cfg)

    async def _run_lost_reply() -> None:
        stream = exec_lost.execute_stream(
            query_id="q-lost",
            sql="SELECT 1",
            tables={"traces": pa.table({"trace_id": ["t1"]})},
        )
        try:
            await stream.__anext__()
            raise AssertionError("Expected ConnectionError from lost submit reply")
        except ConnectionError:
            pass
        assert await asyncio.to_thread(lost_closed.wait, 5.0)

    asyncio.run(_run_lost_reply())
    assert lost_events == ["accepted:q-lost", "cancel:q-lost", "close"]

    # ── 3. Bounded backpressure on Flight streaming + instant wakeup on cancel ──
    batches_read = 0
    bp_closed = threading.Event()

    class _ManyBatchReader:
        def read_next_batch(self):
            nonlocal batches_read
            if batches_read >= 64:
                raise StopIteration
            batches_read += 1
            return pa.RecordBatch.from_pydict({"trace_id": [f"t{batches_read}"]})

    class _BackpressureClient:
        def __init__(self, endpoint: str, token: str | None = None) -> None:
            self.cancelled: list[str] = []

        def upload_table(self, name: str, table: pa.Table, id_col: str | None = None) -> None:
            pass

        def submit(self, sql: str, query_id: str | None = None) -> dict[str, str]:
            return {"id": "bp-remote"}

        def stream_batches(self, remote_id: str):
            return _ManyBatchReader()

        def cancel(self, remote_id: str) -> None:
            self.cancelled.append(remote_id)

        def close(self) -> None:
            bp_closed.set()

    monkeypatch.setattr(quail_exec, "QuailFlightClient", _BackpressureClient)
    exec_bp = QuailExecutor(cfg)

    async def _run_backpressure() -> None:
        stream = exec_bp.execute_stream(
            query_id="q-bp",
            sql="SELECT 1",
            tables={"traces": pa.table({"trace_id": ["t1"]})},
        )
        first_rows, _ = await stream.__anext__()
        assert len(first_rows) == 1
        # Pause consumer briefly; producer must stop at bounded buffer rather than reading all 64 batches
        await asyncio.sleep(0.1)
        assert batches_read <= 6, f"Producer ignored backpressure: read {batches_read}/64 batches"
        await stream.aclose()
        assert await asyncio.to_thread(bp_closed.wait, 5.0)
        assert batches_read < 64

    asyncio.run(_run_backpressure())

    # ── 4. Hanging submit() reply: cancel_active_run() sends remote cancel IMMEDIATELY while submit() is pending ──
    hang_entered = threading.Event()
    release_hang = threading.Event()
    hang_cancelled = threading.Event()
    hang_closed = threading.Event()
    hang_events: list[str] = []

    class _HangingSubmitClient:
        def __init__(self, endpoint: str, token: str | None = None) -> None:
            self.closed = False

        def upload_table(self, name: str, table: pa.Table, id_col: str | None = None) -> None:
            pass

        def submit(self, sql: str, query_id: str | None = None) -> dict[str, str]:
            hang_events.append(f"accepted:{query_id}")
            hang_entered.set()
            assert release_hang.wait(timeout=5.0)
            return {"id": str(query_id)}

        def cancel(self, remote_id: str) -> None:
            assert not self.closed
            hang_events.append(f"cancel:{remote_id}")
            hang_cancelled.set()

        def close(self) -> None:
            self.closed = True
            hang_events.append("close")
            hang_closed.set()

    monkeypatch.setattr(quail_exec, "QuailFlightClient", _HangingSubmitClient)
    exec_hang = QuailExecutor(cfg)
    loop_hang = ErrorAnalysisLoop(cfg, exec_hang, EventBus())

    async def _run_hanging_submit_cancel() -> None:
        stream = exec_hang.execute_stream(
            query_id="review-id",
            sql="SELECT 1",
            tables={"traces": pa.table({"trace_id": ["t1"]})},
        )
        run_task = asyncio.create_task(stream.__anext__())
        loop_hang._active_state[store.slug] = {"quail_query_id": "review-id"}
        loop_hang._running_tasks[store.slug] = ("review-id", run_task)
        assert await asyncio.to_thread(hang_entered.wait, 5.0)

        # Cancel while submit() is STILL blocked — server must receive cancel("review-id") BEFORE submit returns!
        cancelled = await loop_hang.cancel_active_run(store)
        assert cancelled == "review-id"
        assert await asyncio.to_thread(hang_cancelled.wait, 2.0), (
            f"Remote cancel was not sent while submit() was still pending: {hang_events}"
        )
        assert hang_events == ["accepted:review-id", "cancel:review-id"]

        # Now release submit(); handle must NOT send a second cancel and must close cleanly once
        release_hang.set()
        try:
            await run_task
        except (asyncio.CancelledError, StopAsyncIteration):
            pass
        assert await asyncio.to_thread(hang_closed.wait, 5.0)

    asyncio.run(_run_hanging_submit_cancel())
    assert hang_events == ["accepted:review-id", "cancel:review-id", "close"]

    # ── 5. Failed early cancel retries while submit stays blocked (immune to spurious cancel wakes),
    #       handle.submit() atomically refuses submit after cancel, close() notifies register waiters
    #       and only records successful cancels ──
    retry_events: list[str] = []
    early_submit_started = threading.Event()
    early_cancel_ok = threading.Event()
    early_release_submit = threading.Event()

    class _EarlyRejectClient:
        def __init__(self) -> None:
            self.registered = False
            self.closed = False
            self.submit_calls = 0

        def submit(self, sql: str, *, query_id: str) -> dict[str, str]:
            self.submit_calls += 1
            early_submit_started.set()
            assert early_release_submit.wait(timeout=5.0)
            return {"id": query_id}

        def cancel(self, remote_id: str) -> None:
            assert not self.closed
            if not self.registered:
                retry_events.append(f"cancel:not_found:{remote_id}")
                raise RuntimeError("query not registered yet")
            retry_events.append(f"cancel:ok:{remote_id}")
            early_cancel_ok.set()

        def close(self) -> None:
            self.closed = True
            retry_events.append("close")

    early_client = _EarlyRejectClient()
    early_handle = _FlightQueryHandle(early_client)  # type: ignore[arg-type]
    orig_wait = early_handle._cond.wait
    wait_entered = threading.Event()
    wait_timeouts: list[float | None] = []

    def _tracked_wait(timeout: float | None = None) -> bool:
        wait_timeouts.append(timeout)
        wait_entered.set()
        return orig_wait(timeout=timeout)

    monkeypatch.setattr(early_handle._cond, "wait", _tracked_wait)
    t_submit = threading.Thread(target=lambda: early_handle.submit("SELECT 1", query_id="early-q"))
    t_submit.start()
    assert early_submit_started.wait(timeout=5.0)
    # Start early cancel while server has NOT registered yet, then confirm wait() entry and fire
    # repeated mark_cancel_requested() wakes: wait_for() must re-enter wait() after every wakeup
    # (including the 4th) with decreasing remaining timeout and STILL only 1 cancel attempt.
    t_early_cancel = threading.Thread(target=early_handle.request_cancel)
    t_early_cancel.start()
    for _ in range(4):
        assert wait_entered.wait(timeout=2.0)
        wait_entered.clear()
        early_handle.mark_cancel_requested()
    assert wait_entered.wait(timeout=2.0), "Worker failed to re-enter wait() after 4th wakeup"
    assert len(wait_timeouts) >= 5
    assert retry_events == ["cancel:not_found:early-q"], (
        f"Spurious wakes exhausted retry budget early: {retry_events}"
    )
    early_client.registered = True
    # Must succeed via scheduled retry WHILE submit() reply is still blocked!
    assert early_cancel_ok.wait(timeout=2.0), f"Retry did not succeed while submit hung: {retry_events}"
    early_release_submit.set()
    t_submit.join(timeout=5.0)
    t_early_cancel.join(timeout=5.0)
    assert early_handle.register_remote_id("early-q") is False
    early_handle.close()
    assert "cancel:not_found:early-q" in retry_events
    assert retry_events.count("cancel:ok:early-q") == 1
    assert retry_events[-1] == "close"

    # Atomic refusal: once cancelled, handle.submit() never invokes client.submit()
    refused_client = _EarlyRejectClient()
    refused_handle = _FlightQueryHandle(refused_client)  # type: ignore[arg-type]
    refused_handle.mark_cancel_requested()
    assert refused_handle.submit("SELECT 1", query_id="late-q") is None
    assert refused_client.submit_calls == 0

    # Bookkeeping + waiter wakeup: close() notifies register_remote_id() waiters and never records failed cancel
    close_cancel_entered = threading.Event()
    allow_close_cancel = threading.Event()
    reg_waiting = threading.Event()

    class _CloseWaitClient:
        def cancel(self, remote_id: str) -> None:
            close_cancel_entered.set()
            assert allow_close_cancel.wait(timeout=5.0)
            raise RuntimeError("cancel rpc failed")

        def close(self) -> None:
            pass

    cw_handle = _FlightQueryHandle(_CloseWaitClient())  # type: ignore[arg-type]
    cw_handle._submitted_id = "cw-q"
    cw_orig_wait = cw_handle._cond.wait

    def _cw_tracked_wait(timeout: float | None = None) -> bool:
        reg_waiting.set()
        return cw_orig_wait(timeout=timeout)

    monkeypatch.setattr(cw_handle._cond, "wait", _cw_tracked_wait)
    t_cw_close = threading.Thread(target=cw_handle.close, daemon=True)
    t_cw_close.start()
    assert close_cancel_entered.wait(timeout=5.0)
    # Concurrent register_remote_id() enters Condition.wait() on cw-q; release close only after confirmed wait
    reg_result: list[bool] = []
    t_cw_reg = threading.Thread(
        target=lambda: reg_result.append(cw_handle.register_remote_id("cw-q")),
        daemon=True,
    )
    t_cw_reg.start()
    assert reg_waiting.wait(timeout=2.0)
    allow_close_cancel.set()
    t_cw_close.join(timeout=5.0)
    t_cw_reg.join(timeout=2.0)
    try:
        assert not t_cw_reg.is_alive(), "register_remote_id() remained blocked after close() finished"
        assert reg_result == [False]
        assert "cw-q" not in cw_handle._cancelled_ids
    finally:
        with cw_handle._lock:
            cw_handle._cond.notify_all()
