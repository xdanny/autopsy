"""Offline tests for Autopsy's direct Splash native Quail backend integration."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from autopsy.cli import _apply_quail_cli_options
from autopsy.config import (
    LOCAL_OMLX_DEFAULT_DEVICE,
    LOCAL_OMLX_DEFAULT_MODEL,
    Settings,
    load_saved_connection,
    save_connection,
)
from autopsy.loop import _merge_metrics
from autopsy.quail_exec import QuailExecutor, _extract_local_metrics
from autopsy.server import create_app


def test_cli_defaults_for_splash_and_precedence(tmp_path) -> None:
    saved = Settings(
        storage_uri=str(tmp_path),
        quail_backend="omlx",
        omlx_base_url="http://127.0.0.1:8000",
        quail_model="qwen4-35b-oq6e-mtp",
        quail_device="apple-m5-pro-64gb",
    )
    save_connection(saved)

    cfg = Settings(storage_uri=str(tmp_path))
    _apply_quail_cli_options(
        cfg,
        storage=str(tmp_path),
        quail_endpoint=None,
        backend="splash",
        omlx_url=None,
        model=None,
        device=None,
        splash_max_concurrent=8,
    )
    load_saved_connection(cfg)
    assert cfg.quail_backend == "splash"
    assert cfg.quail_model == LOCAL_OMLX_DEFAULT_MODEL
    assert cfg.quail_device == LOCAL_OMLX_DEFAULT_DEVICE
    assert cfg.splash_max_concurrent == 8

    # Saved Splash connection persists and restores when CLI passes defaults
    save_connection(cfg)
    restored = Settings(storage_uri=str(tmp_path))
    load_saved_connection(restored)
    assert restored.quail_backend == "splash"
    assert restored.splash_max_concurrent == 8
    assert restored.quail_model == LOCAL_OMLX_DEFAULT_MODEL


def test_splash_env_scoping_and_backend_state_reset(monkeypatch) -> None:
    monkeypatch.delenv("QUAIL_SPLASH_MAX_CONCURRENT", raising=False)
    monkeypatch.delenv("QUAIL_OMLX_BASE_URL", raising=False)

    cfg = Settings(
        quail_backend="splash",
        quail_model="qwen4-35b-oq6e-mtp",
        quail_device="apple-m5-pro-64gb",
        omlx_base_url="http://127.0.0.1:9999",
        splash_max_concurrent=4,
    )
    ex = QuailExecutor(cfg)
    closed_calls = 0

    def _fake_close() -> None:
        nonlocal closed_calls
        closed_calls += 1

    monkeypatch.setattr(ex, "_close_quail_backend_state", _fake_close)

    ec1 = ex._build_engine_config()
    assert ec1.backend == "splash"
    assert os.environ.get("QUAIL_SPLASH_MAX_CONCURRENT") == "4"
    assert "QUAIL_OMLX_BASE_URL" not in os.environ
    assert closed_calls == 0

    # Changing concurrency invalidates process-wide cached backend
    cfg.splash_max_concurrent = 8
    ec2 = ex._build_engine_config()
    assert ec2.backend == "splash"
    assert os.environ.get("QUAIL_SPLASH_MAX_CONCURRENT") == "8"
    assert closed_calls == 1


def test_extract_and_merge_splash_native_metrics() -> None:
    fake_result = SimpleNamespace(
        region_results={
            "r0": SimpleNamespace(
                report={
                    "fresh_tokens": 1200,
                    "cached_tokens": 4800,
                    "usd_per_query": 0.0,
                    "backend_metrics": {
                        "requests": 24,
                        "matched_prompt_tokens": 4200,
                        "prefix_tokens": 4500,
                        "deduplicated_tokens": 300,
                        "drafted_tokens": 110,
                        "accepted_draft_tokens": 88,
                        "draft_cycles": 14,
                        "forced_tokens": 42,
                        "scored_requests": 16,
                        "prefill_micros": 125000,
                        "decode_micros": 64000,
                        "wall_micros": 195000,
                        "steps": [
                            {
                                "unmatched": 0,
                                "drafted_tokens": 110,  # must NOT double-count top-level key
                            }
                        ],
                    },
                }
            )
        }
    )
    m1 = _extract_local_metrics(fake_result)
    assert m1["fresh_tokens"] == 1200
    assert m1["cached_tokens"] == 4800
    assert m1["requests"] == 24
    assert m1["matched_prompt_tokens"] == 4200
    assert m1["deduplicated_tokens"] == 300
    assert m1["drafted_tokens"] == 110
    assert m1["accepted_draft_tokens"] == 88
    assert m1["forced_tokens"] == 42
    assert m1["scored_requests"] == 16

    merged = _merge_metrics(m1, {"fresh_tokens": 300, "cached_tokens": 200, "drafted_tokens": 40, "forced_tokens": 10}, 1.25)
    assert merged["fresh_tokens"] == 1500
    assert merged["cached_tokens"] == 5000
    assert merged["drafted_tokens"] == 150
    assert merged["forced_tokens"] == 52
    assert merged["wall_s"] == 1.25


def test_connect_splash_endpoint_and_lifespan_shutdown(tmp_path) -> None:
    cfg = Settings(storage_uri=str(tmp_path))
    app = create_app(cfg)
    ex: QuailExecutor = app.state.executor

    fake_splash_backend = SimpleNamespace(requires_cuda=False, request_settings={"backend_name": "splash"})
    probe_mock = MagicMock(
        return_value={
            "ok": True,
            "backend": "splash",
            "model": "qwen4-35b-oq6e-mtp",
            "device": "apple-m5-pro-64gb",
            "matched_rows": 1,
            "wall_s": 0.12,
            "metrics": {"fresh_tokens": 12, "cached_tokens": 0, "scored_requests": 1},
        }
    )
    reset_calls = 0
    orig_reset = ex.reset_local_backend

    def _counting_reset() -> None:
        nonlocal reset_calls
        reset_calls += 1
        orig_reset()

    with (
        patch.object(ex, "_get_registered_backend", side_effect=lambda name: fake_splash_backend if name == "splash" else None),
        patch.object(ex, "probe_splash_warm", probe_mock),
        patch.object(ex, "reset_local_backend", side_effect=_counting_reset),
        patch("httpx.AsyncClient.get", side_effect=AssertionError("Splash connect must not call oMLX HTTP /health")),
    ):
        with TestClient(app) as client:
            r = client.post(
                "/api/v1/quail/connect",
                json={
                    "backend": "splash",
                    "model": "qwen4-35b-oq6e-mtp",
                    "splash_max_concurrent": 8,
                    "warm": True,
                },
            )
            assert r.status_code == 200, r.text
            data = r.json()
            assert data["backend"] == "quail-local"
            assert data["quail_backend"] == "splash"
            assert data["splash_max_concurrent"] == 8
            assert data["probe"]["ok"] is True
            assert probe_mock.call_count == 1

            st = client.get("/api/v1/quail/status").json()
            assert st["quail_backend"] == "splash"
            assert st["splash_max_concurrent"] == 8

            h = client.get("/api/health").json()
            assert h["quail_backend"] == "splash"
            assert h["splash_max_concurrent"] == 8

    # Lifespan exit must have called reset_local_backend() to reap any native Splash child
    assert reset_calls >= 1


def test_connect_splash_rejected_when_unregistered(tmp_path) -> None:
    cfg = Settings(storage_uri=str(tmp_path))
    app = create_app(cfg)
    ex: QuailExecutor = app.state.executor

    with patch.object(ex, "_get_registered_backend", return_value=None):
        with TestClient(app) as client:
            r = client.post("/api/v1/quail/connect", json={"endpoint": "local://splash", "warm": False})
            assert r.status_code == 400
            assert "splash" in r.json()["detail"].lower()


def test_demo_forwards_splash_max_concurrent_without_option_info(tmp_path, monkeypatch) -> None:
    from typer.testing import CliRunner

    from autopsy import cli

    captured: dict = {}

    def _fake_serve(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli, "serve", _fake_serve)
    runner = CliRunner()
    res = runner.invoke(
        cli.app,
        [
            "demo",
            "--offline-synthetic",
            "--storage",
            str(tmp_path),
            "--backend",
            "splash",
            "--splash-max-concurrent",
            "2",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["backend"] == "splash"
    assert captured["splash_max_concurrent"] == 2
    assert isinstance(captured["splash_max_concurrent"], int)


def test_superseded_splash_probe_does_not_warm_wrong_backend(tmp_path) -> None:
    cfg = Settings(storage_uri=str(tmp_path), quail_backend="splash")
    ex = QuailExecutor(cfg)
    gen, _snap = ex.reconfigure(lambda: setattr(cfg, "quail_backend", "splash"))
    # Simulate a concurrent remote connect bumping generation before probe runs
    ex.reconfigure(
        lambda: (
            setattr(cfg, "quail_backend", "quail"),
            setattr(cfg, "quail_endpoint", "https://example.modal.run"),
        )
    )
    probe = ex.probe_splash_warm(expected_generation=gen)
    assert probe["ok"] is False
    assert probe["superseded"] is True


def test_status_and_health_reflect_env_splash_lanes(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONCURRENT", "2")
    cfg = Settings(storage_uri=str(tmp_path), quail_backend="splash")
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["splash_max_concurrent"] == 2
        assert client.get("/api/v1/quail/status").json()["splash_max_concurrent"] == 2

    monkeypatch.setenv("QUAIL_SPLASH_MAX_CONCURRENT", "typo")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["splash_max_concurrent"] is None
        assert client.get("/api/v1/quail/status").json()["splash_max_concurrent"] is None


async def test_queued_local_query_aborts_if_reconfigured_before_lock(tmp_path) -> None:
    import asyncio

    import pyarrow as pa
    import pytest

    cfg = Settings(storage_uri=str(tmp_path), quail_backend="splash")
    ex = QuailExecutor(cfg)
    fake_backend = SimpleNamespace(requires_cuda=False, request_settings={"backend_name": "splash"})
    opened_session = False

    def _fail_session(*args, **kwargs):
        nonlocal opened_session
        opened_session = True
        raise AssertionError("Must not open local quail.Session after reconfigure to HTTP")

    with (
        patch.object(ex, "_get_registered_backend", return_value=fake_backend),
        patch("quail.Session", side_effect=_fail_session),
    ):
        # Hold worker lock while a local query queues up, then switch to HTTP before releasing
        ex._worker_lock.acquire()
        try:
            async def _run_query():
                async for _ in ex.execute_stream(
                    sql="SELECT 1",
                    tables={"t": pa.table({"id": ["1"]})},
                    query_id="q-race",
                    task_kind="sql",
                ):
                    pass

            task = asyncio.create_task(_run_query())
            await asyncio.sleep(0.05)
            cfg.quail_backend = "quail"
            cfg.quail_endpoint = "https://example.modal.run"
            ex._config_generation += 1
        finally:
            ex._worker_lock.release()

        with pytest.raises(RuntimeError, match="configuration changed"):
            await task
    assert not opened_session


