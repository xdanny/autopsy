"""Tests for local oMLX Quail integration, request-backend query adaptations, and CLI/config."""

from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from autopsy.cli import _apply_quail_cli_options
from autopsy.config import (
    LOCAL_OMLX_DEFAULT_DEVICE,
    LOCAL_OMLX_DEFAULT_MODEL,
    Settings,
    load_saved_connection,
    save_connection,
)
from autopsy.demo_data import seed_demo_dataset
from autopsy.loop import ErrorAnalysisLoop, EventBus, PromptCompiler
from autopsy.quail_exec import (
    _BATCH_END,
    ExplainSummary,
    QuailExecutor,
    _read_next_batch,
)
from autopsy.server import create_app
from autopsy.store import DatasetStore


class _FakeRequestExecutor(QuailExecutor):
    """Deterministic request-backend executor recording every SQL statement executed."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.executed: list[tuple[str, str, list[str], int]] = []

    @property
    def backend_mode(self) -> str:
        return "quail-local"

    @property
    def is_request_backend(self) -> bool:
        return True

    def explain(self, sql: str, tables: dict[str, pa.Table]) -> ExplainSummary:
        return ExplainSummary(
            plan_text=f"request_plan({sql.splitlines()[0]})",
            estimated_rows=sum(t.num_rows for t in tables.values()),
            estimated_tokens=512,
            estimated_wall_s=0.4,
            estimated_usd=0.0,
            model=self.settings.quail_model,
            device=self.settings.quail_device,
            backend="quail-local",
        )

    async def execute_stream(
        self,
        *,
        query_id: str,
        sql: str,
        tables: dict[str, pa.Table],
        batch_rows: int = 32,
        task_kind: str = "open_code",
        context: dict[str, Any] | None = None,
    ) -> AsyncIterator[tuple[list[dict[str, Any]], dict[str, Any]]]:
        total = sum(t.num_rows for t in tables.values())
        self.executed.append((query_id, sql, sorted(tables.keys()), total))

        if "AI.CLASSIFY" in sql and "trace_windows" in tables:
            rows = tables["trace_windows"].to_pylist()
            out: list[dict[str, Any]] = []
            for idx, r in enumerate(rows):
                if idx % 3 == 0:
                    code = "blind_retry_loop"
                elif idx % 3 == 1:
                    code = "other_new_issue"
                else:
                    code = "no_issue"
                out.append(
                    {
                        "window_id": r["window_id"],
                        "trace_id": r["trace_id"],
                        "start_turn": r["start_turn"],
                        "end_turn": r["end_turn"],
                        "known_code": code,
                    }
                )
            yield out, {
                "backend": "quail-local",
                "engine_backend": "omlx",
                "fresh_tokens": 100,
                "cached_tokens": 40,
                "requests": len(rows),
                "usd_per_query": 0.0,
            }
            return

        if "AI.MAP" in sql and "other_windows" in tables:
            rows = tables["other_windows"].to_pylist()
            out = [
                {
                    "window_id": r["window_id"],
                    "trace_id": r["trace_id"],
                    "start_turn": r["start_turn"],
                    "end_turn": r["end_turn"],
                    "open_code": f"novel_failure | turn {r['start_turn']} | Novel issue in {r['window_id']}.",
                }
                for r in rows
            ]
            yield out, {
                "backend": "quail-local",
                "engine_backend": "omlx",
                "fresh_tokens": 60,
                "cached_tokens": 80,
                "requests": len(rows),
                "usd_per_query": 0.0,
            }
            return

        if "coding_windows" in tables and "WHERE AI.IF" in sql:
            rows = tables["coding_windows"].to_pylist()
            hits: list[dict[str, Any]] = []
            if "Alpha Failure" in sql:
                # Matches traces 0 and 1
                hits = [{"trace_id": rows[i]["trace_id"]} for i in range(min(2, len(rows)))]
            elif "Beta Failure" in sql:
                # Matches traces 1 and 2 (trace 1 matches BOTH independently; trace 3+ matches NEITHER)
                hits = [{"trace_id": rows[i]["trace_id"]} for i in range(1, min(3, len(rows)))]
            yield hits, {
                "backend": "quail-local",
                "engine_backend": "omlx",
                "fresh_tokens": 50,
                "cached_tokens": 120,
                "requests": len(rows),
                "usd_per_query": 0.0,
            }
            return

        yield [], {"backend": "quail-local", "engine_backend": "omlx", "usd_per_query": 0.0}


def test_saved_connection_precedence_and_cli_defaults(tmp_path: Path) -> None:
    remote_cfg = Settings(
        storage_uri=str(tmp_path),
        quail_endpoint="https://example--autopsy.modal.run",
        quail_model="qwen4-35b-a3b-fp8",
        quail_device="h100-sxm",
    )
    save_connection(remote_cfg)

    # Explicit local backend must override saved remote endpoint
    local_cfg = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        quail_model=LOCAL_OMLX_DEFAULT_MODEL,
        quail_device=LOCAL_OMLX_DEFAULT_DEVICE,
    )
    load_saved_connection(local_cfg)
    assert local_cfg.quail_backend == "omlx"
    assert local_cfg.quail_endpoint is None
    assert local_cfg.quail_model == LOCAL_OMLX_DEFAULT_MODEL

    # Saving local omlx connection restores cleanly on subsequent boot
    save_connection(local_cfg)
    restored = Settings(storage_uri=str(tmp_path))
    load_saved_connection(restored)
    assert restored.quail_backend == "omlx"
    assert restored.quail_endpoint is None
    assert restored.quail_model == LOCAL_OMLX_DEFAULT_MODEL
    assert restored.quail_device == LOCAL_OMLX_DEFAULT_DEVICE

    # CLI helper defaults model/device for omlx while preserving explicit overrides
    cli_cfg = Settings(storage_uri=str(tmp_path))
    _apply_quail_cli_options(
        cli_cfg,
        storage=None,
        quail_endpoint=None,
        backend="omlx",
        omlx_url="http://127.0.0.1:8000",
        model=None,
        device=None,
    )
    assert cli_cfg.quail_backend == "omlx"
    assert cli_cfg.quail_model == LOCAL_OMLX_DEFAULT_MODEL
    assert cli_cfg.quail_device == LOCAL_OMLX_DEFAULT_DEVICE
    assert cli_cfg.omlx_base_url == "http://127.0.0.1:8000"


def test_read_next_batch_returns_sentinel_on_stop_iteration() -> None:
    tbl = pa.table({"id": [1, 2]})
    reader = tbl.to_reader(max_chunksize=1)
    b1 = _read_next_batch(reader)
    b2 = _read_next_batch(reader)
    b3 = _read_next_batch(reader)
    assert b1.num_rows == 1
    assert b2.num_rows == 1
    assert b3 is _BATCH_END


@pytest.mark.asyncio
async def test_request_backend_stabilized_open_coding_two_step_merge(tmp_path: Path) -> None:
    cfg = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        quail_model=LOCAL_OMLX_DEFAULT_MODEL,
        quail_device=LOCAL_OMLX_DEFAULT_DEVICE,
    )
    store = DatasetStore("two-step", str(tmp_path / "two-step"))
    await seed_demo_dataset(store)

    executor = _FakeRequestExecutor(cfg)
    loop = ErrorAnalysisLoop(cfg, executor, EventBus())

    preview = loop.preview_open_coding(store, include_explain=True)
    assert preview["is_two_step"] is True
    assert "CASE WHEN" not in preview["classify_sql"]
    assert "other_windows" in preview["map_sql"]

    run = await loop.start_open_coding_run(
        store, mode="uncoded_first", limit=6, await_completion=True
    )
    assert run["status"] == "succeeded"
    assert len(executor.executed) == 2
    assert executor.executed[0][2] == ["trace_windows"]
    assert executor.executed[1][2] == ["other_windows"]
    assert executor.executed[1][3] < executor.executed[0][3]

    # Metrics accumulated across Step 1 + Step 2
    import json

    metrics = json.loads(run["metrics_json"])
    assert metrics["fresh_tokens"] == 160
    assert metrics["cached_tokens"] == 120
    assert metrics["usd_per_query"] == 0.0

    # Both known_code hits and newly mapped novel_failure codes persisted
    active_codes = {c["raw_code"] for c in store.list_active_open_codes()}
    assert "blind_retry_loop" in active_codes
    assert "novel_failure" in active_codes


@pytest.mark.asyncio
async def test_request_backend_axial_apply_independent_queries(tmp_path: Path) -> None:
    cfg = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        quail_model=LOCAL_OMLX_DEFAULT_MODEL,
        quail_device=LOCAL_OMLX_DEFAULT_DEVICE,
    )
    store = DatasetStore("axial-req", str(tmp_path / "axial-req"))
    await seed_demo_dataset(store)
    await store.clear_axial_codes()
    await store.upsert_axial_code(
        {"name": "Alpha Failure", "definition": "Alpha condition", "status": "active", "open_codes": []}
    )
    await store.upsert_axial_code(
        {"name": "Beta Failure", "definition": "Beta condition", "status": "active", "open_codes": []}
    )

    executor = _FakeRequestExecutor(cfg)
    loop = ErrorAnalysisLoop(cfg, executor, EventBus())
    res = await loop.apply_axial_codes_with_quail(store)

    assert res["run"]["status"] == "succeeded"
    assert len(executor.executed) == 2
    assert all("WHERE AI.IF" in q[1] for q in executor.executed)
    assert "AS ax_" not in res["run"]["sql_text"]
    # Trace 0 -> Alpha; Trace 1 -> Alpha + Beta (2 links); Trace 2 -> Beta; total = 4 links
    assert res["links_written"] == 4

    traces = store.read_rows("traces")
    t1_detail = store.get_trace_detail(traces[1]["trace_id"])
    assert t1_detail is not None
    t1_slugs = {a["slug"] for a in t1_detail["axial_codes"]}
    assert t1_slugs == {"alpha_failure", "beta_failure"}

    t3_detail = store.get_trace_detail(traces[3]["trace_id"])
    assert t3_detail is not None
    assert t3_detail["axial_codes"] == []


def test_api_connect_local_omlx_and_disconnect(tmp_path: Path) -> None:
    app = create_app(Settings(storage_uri=str(tmp_path)))
    client = TestClient(app)

    conn = client.post(
        "/api/v1/quail/connect",
        json={
            "backend": "omlx",
            "omlx_base_url": "http://127.0.0.1:8000",
            "model": "qwen4-35b-oq6e-mtp",
            "device": "apple-m5-pro-64gb",
            "warm": False,
        },
    )
    assert conn.status_code == 200
    body = conn.json()
    assert body["backend"] == "quail-local"
    assert body["quail_backend"] == "omlx"
    assert body["model"] == "qwen4-35b-oq6e-mtp"
    assert body["device"] == "apple-m5-pro-64gb"

    health = client.get("/api/health").json()
    assert health["backend"] == "quail-local"
    assert health["quail_backend"] == "omlx"

    status = client.get("/api/v1/quail/status").json()
    assert status["quail_backend"] == "omlx"
    assert "qwen4-35b-oq6e-mtp" in status["local_models"]
    assert "inkling-2-mini-native" in status["local_models"]

    disc = client.post("/api/v1/quail/disconnect").json()
    assert disc["quail_backend"] == "quail"


def test_prompt_compiler_request_backend_helpers() -> None:
    compiler = PromptCompiler()
    res = compiler.compile_open_coding(
        [], ["code_a", "code_b"], request_backend=True
    )
    assert res["is_two_step"] is True
    assert "CASE WHEN" not in res["classify_sql"]
    assert "FROM other_windows w" in res["map_sql"]

    single = compiler.compile_axial_apply_single(
        {"name": "Policy Skip", "definition": "Skipped checking policy", "slug": "policy_skip"}
    )
    assert "WHERE AI.IF" in single
    assert "AS ax_" not in single


def test_render_trace_turns_populates_divergence_when_behavior_text_absent() -> None:
    from autopsy.loop import _render_trace_turns

    detail = {
        "trace_id": "tr_1",
        "turns": [
            {
                "turn": 1,
                "role": "User",
                "spans": [{"kind": "user", "name": "user", "content": "Cancel booking ABC"}],
            },
            {
                "turn": 2,
                "role": "Assistant",
                "spans": [
                    {"kind": "tool_call", "name": "lookup_booking", "content": '{"id": "ABC"}'},
                    {"kind": "tool_result", "name": "lookup_booking", "content": "not found", "is_error": True},
                ],
            },
        ],
    }
    rendered = _render_trace_turns(detail)
    assert "[TURN 1 User]" in rendered
    assert "Cancel booking ABC" in rendered
    assert "TOOL_CALL lookup_booking" in rendered
    assert "TOOL_ERR lookup_booking: not found" in rendered


def test_explicit_cli_backend_and_model_never_overwritten_by_saved_connection(tmp_path: Path) -> None:
    saved = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        quail_model="qwen4-35b-oq6e-mtp",
        quail_device="apple-m5-pro-64gb",
    )
    save_connection(saved)

    # Explicit `--backend quail` must not be overwritten by saved omlx connection
    cfg_quail = Settings(storage_uri=str(tmp_path))
    _apply_quail_cli_options(
        cfg_quail,
        storage=None,
        quail_endpoint=None,
        backend="quail",
        omlx_url=None,
        model=None,
        device=None,
    )
    load_saved_connection(cfg_quail)
    assert cfg_quail.quail_backend == "quail"

    # Explicit `--model inkling-2-mini-native` must survive saved qwen4 connection
    cfg_ink = Settings(storage_uri=str(tmp_path))
    _apply_quail_cli_options(
        cfg_ink,
        storage=None,
        quail_endpoint=None,
        backend=None,
        omlx_url=None,
        model="inkling-2-mini-native",
        device=None,
    )
    load_saved_connection(cfg_ink)
    assert cfg_ink.quail_backend == "omlx"
    assert cfg_ink.quail_model == "inkling-2-mini-native"


@pytest.mark.asyncio
async def test_cancelled_axial_apply_preserves_existing_links(tmp_path: Path) -> None:
    cfg = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        quail_model=LOCAL_OMLX_DEFAULT_MODEL,
        quail_device=LOCAL_OMLX_DEFAULT_DEVICE,
    )
    store = DatasetStore("cancel-axial", str(tmp_path / "cancel-axial"))
    await seed_demo_dataset(store)
    before_links = len(store.read_rows("trace_axial_codes"))
    assert before_links > 0

    class _CancellingExecutor(_FakeRequestExecutor):
        async def execute_stream(self, **kwargs):
            # Simulate parent query cancellation mid-run
            parent_qid = kwargs["query_id"].rsplit(":", 1)[0]
            self.cancel(parent_qid)
            async for item in super().execute_stream(**kwargs):
                yield item

    executor = _CancellingExecutor(cfg)
    loop = ErrorAnalysisLoop(cfg, executor, EventBus())
    with pytest.raises(BaseException):
        await loop.apply_axial_codes_with_quail(store)
    assert len(store.read_rows("trace_axial_codes")) == before_links


@pytest.mark.asyncio
async def test_unmatched_classify_raises_instead_of_marking_clean(tmp_path: Path) -> None:
    cfg = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        quail_model=LOCAL_OMLX_DEFAULT_MODEL,
        quail_device=LOCAL_OMLX_DEFAULT_DEVICE,
    )
    store = DatasetStore("unmatched-cls", str(tmp_path / "unmatched-cls"))
    await seed_demo_dataset(store)

    class _UnmatchedExecutor(_FakeRequestExecutor):
        async def execute_stream(self, **kwargs):
            yield [], {
                "backend": "quail-local",
                "engine_backend": "omlx",
                "unmatched": 2,
                "usd_per_query": 0.0,
            }

    loop = ErrorAnalysisLoop(cfg, _UnmatchedExecutor(cfg), EventBus())
    run = await loop.start_open_coding_run(store, mode="uncoded_first", limit=2, await_completion=True)
    assert run["status"] == "failed"
    assert "unmatched" in run["error_message"].lower()


