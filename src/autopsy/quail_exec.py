"""Quail AI-SQL execution bridge: local GPU Session, Arrow Flight gRPC, and Modal HTTPS."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import pyarrow as pa
import pyarrow.ipc as ipc

from autopsy.config import Settings

AI_FUNC_PATTERN = re.compile(
    r"\bAI\.(IF|SCORE|CLASSIFY|EXTRACT|EXTRACT_SPAN|MAP|PARSE_DOCUMENT|PDF_PAGES|IMAGE|SAE_FEATURES)\b"
    r"|\bAI_(FILTER|SCORE|CLASSIFY|EXTRACT|EXTRACT_SPAN|MAP)\b",
    re.IGNORECASE,
)


class QuailUnavailableError(RuntimeError):
    """Raised when an AI-SQL query is executed without a connected Quail GPU backend."""


def is_ai_sql(sql: str) -> bool:
    return bool(AI_FUNC_PATTERN.search(sql))


def _table_to_ipc_b64(tbl: pa.Table) -> str:
    sink = pa.BufferOutputStream()
    with ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)
    return base64.b64encode(sink.getvalue().to_pybytes()).decode("ascii")


def parse_ai_open_code_text(text: str, default_turn: int = 0) -> tuple[str, int, str]:
    """Parse Quail AI.MAP open-code output (`slug | turn N | explanation` or `slug: explanation`)."""
    raw = (text or "").strip()
    if not raw:
        return ("", default_turn, "")

    if "|" in raw:
        parts = [p.strip() for p in raw.split("|", 2)]
        slug = re.sub(r"[^a-z0-9_]+", "_", parts[0].lower()).strip("_")[:64]
        turn = default_turn
        explanation = ""
        if len(parts) >= 2:
            m = re.search(r"(\d+)", parts[1])
            if m:
                turn = int(m.group(1))
            else:
                explanation = parts[1]
        if len(parts) == 3:
            explanation = parts[2]
        return (slug or "unspecified_issue", turn, explanation)

    if ":" in raw:
        left, right = raw.split(":", 1)
        slug = re.sub(r"[^a-z0-9_]+", "_", left.lower()).strip("_")[:64]
        m = re.search(r"\bturn\s+(\d+)\b", right, re.IGNORECASE)
        turn = int(m.group(1)) if m else default_turn
        return (slug or "unspecified_issue", turn, right.strip())

    slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_")[:48] or "unspecified_issue"
    return (slug, default_turn, raw)


def normalize_open_code_row(row: dict[str, Any], row_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Normalize a raw Quail SQL row (AI.MAP / AI.CLASSIFY) into autopsy's open-code schema."""
    if "state" in row and "raw_code" in row:
        return row

    trace_id = str(row.get("trace_id") or "")
    src = row_lookup.get(trace_id) or {}
    start_turn = int(row.get("start_turn") or 0)
    end_turn = int(row.get("end_turn") or 0)
    default_turn = start_turn if start_turn > 0 else (max(1, int(src.get("turn_count") or 1) - 1) if src else 0)

    known_code = (row.get("known_code") or "").strip()
    open_code_text = (row.get("open_code") or "").strip()
    evidence_quote = (row.get("evidence_quote") or "").strip()

    def _clamp_window_turn(t_val: int) -> int:
        if start_turn > 0 and end_turn >= start_turn:
            if t_val < start_turn or t_val > end_turn:
                return start_turn
        return t_val

    if known_code.lower() == "no_issue":
        return {
            "trace_id": trace_id,
            "state": "no_issue",
            "raw_code": "",
            "explanation": "Classified as no behavioral issue by Quail AI.CLASSIFY.",
            "evidence_turn": 0,
            "evidence_quote": "",
        }

    if known_code and known_code.lower() != "other_new_issue":
        slug = re.sub(r"[^a-z0-9_]+", "_", known_code.lower()).strip("_")
        turn = _clamp_window_turn(default_turn)
        if evidence_quote and src.get("behavior_text"):
            turn = _clamp_window_turn(_locate_quote_turn(src.get("behavior_text", ""), evidence_quote, default_turn))
        return {
            "trace_id": trace_id,
            "state": "coded",
            "raw_code": slug,
            "explanation": f"Matched existing open code `{slug}` via Quail AI.CLASSIFY.",
            "evidence_turn": turn,
            "evidence_quote": evidence_quote,
        }

    slug, turn, explanation = parse_ai_open_code_text(open_code_text, default_turn=default_turn)
    if not slug or slug == "no_issue":
        return {
            "trace_id": trace_id,
            "state": "no_issue",
            "raw_code": "",
            "explanation": explanation or "No behavioral issue detected.",
            "evidence_turn": 0,
            "evidence_quote": "",
        }
    return {
        "trace_id": trace_id,
        "state": "coded",
        "raw_code": slug,
        "explanation": explanation or open_code_text,
        "evidence_turn": _clamp_window_turn(turn),
        "evidence_quote": evidence_quote,
    }


def _locate_quote_turn(outcome_text: str, quote: str, default_turn: int) -> int:
    if not outcome_text or not quote:
        return default_turn
    needle = quote.strip().lower()[:60]
    parts = re.split(r"\[turn\s+(\d+)[^\]]*\]", outcome_text.lower())
    for i in range(1, len(parts) - 1, 2):
        if needle in parts[i + 1]:
            return int(parts[i])
    return default_turn


def normalize_axial_apply_row(
    row: dict[str, Any],
    axial_codes: list[dict[str, Any]],
    row_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Unpack boolean `ax_<slug>` columns from Quail fused multi-AI.IF into axial links."""
    if "matches" in row:
        return row

    trace_id = str(row.get("trace_id") or "")
    src = row_lookup.get(trace_id) or {}
    matches: list[dict[str, Any]] = []
    for ac in axial_codes:
        col = f"ax_{ac['slug']}"
        val = row.get(col)
        if val is None:
            for k, v in row.items():
                if k.lower() == col.lower():
                    val = v
                    break
        if bool(val):
            matches.append(
                {
                    "axial_code_id": ac["axial_code_id"],
                    "axial_slug": ac["slug"],
                    "confidence": 1.0,
                    "evidence_turn": src.get("evidence_turn") or 0,
                    "evidence_quote": src.get("evidence_quote") or "",
                }
            )
    return {"trace_id": trace_id, "matches": matches}


def normalize_divergence_row(row: dict[str, Any], pair_lookup: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """Normalize a Quail AI.MAP divergence row."""
    if "structural_div_turn" in row and "semantic_div_turn" in row:
        return row
    left_id = str(row.get("left_trace_id") or "")
    right_id = str(row.get("right_trace_id") or "")
    pair = pair_lookup.get((left_id, right_id)) or {}
    structural_turn = int(pair.get("structural_div_turn") or 1)
    summary = str(row.get("divergence_summary") or "").strip()
    m = re.search(r"\bturn\s+(\d+)\b", summary, re.IGNORECASE)
    semantic_turn = int(m.group(1)) if m else structural_turn
    return {
        "left_trace_id": left_id,
        "right_trace_id": right_id,
        "task_id": str(row.get("task_id") or pair.get("left", {}).get("task_id") or ""),
        "structural_div_turn": structural_turn,
        "semantic_div_turn": semantic_turn,
        "divergence_summary": summary,
    }


@dataclass
class ExplainSummary:
    plan_text: str
    estimated_rows: int
    estimated_tokens: int
    estimated_wall_s: float
    estimated_usd: float
    model: str
    device: str
    backend: str


class QuailFlightClient:
    """Pure-Python Arrow Flight gRPC client matching `fsdatalab/quail`'s `quail/remote/client.py`."""

    def __init__(self, endpoint: str, token: str | None = None) -> None:
        import pyarrow.flight as flight

        self.endpoint = endpoint
        self._flight = flight.FlightClient(endpoint)
        tok = token if token is not None else os.environ.get("QUAIL_SERVER_TOKEN")
        self._headers = [] if not tok else [(b"authorization", f"Bearer {tok}".encode())]
        self._options = flight.FlightCallOptions(headers=self._headers)

    def close(self) -> None:
        self._flight.close()

    def _act(self, name: str, body: Any, *, timeout: float | None = None) -> bytes:
        import pyarrow.flight as flight

        text = body if isinstance(body, str) else json.dumps(body)
        opts = (
            flight.FlightCallOptions(headers=self._headers, timeout=timeout)
            if timeout is not None
            else self._options
        )
        (answer,) = self._flight.do_action(flight.Action(name, text.encode()), opts)
        return answer.body.to_pybytes()

    def upload_table(self, name: str, tbl: pa.Table, id_col: str | None = None) -> None:
        import pyarrow.flight as flight

        path = (name, id_col) if id_col else (name,)
        descriptor = flight.FlightDescriptor.for_path(*path)
        writer, _ = self._flight.do_put(descriptor, tbl.schema, self._options)
        try:
            for batch in tbl.to_batches():
                writer.write_batch(batch)
        finally:
            writer.close()

    def explain(self, sql: str, dialect: str | None = None) -> str:
        payload = {"sql": sql} if dialect is None else {"sql": sql, "dialect": dialect}
        return self._act("explain", payload).decode("utf-8")

    def submit(self, sql: str, *, query_id: str, dialect: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"sql": sql, "id": query_id}
        if dialect is not None:
            payload["dialect"] = dialect
        return json.loads(self._act("submit", payload, timeout=30.0))

    def stream_batches(self, query_id: str) -> pa.RecordBatchReader:
        import pyarrow.flight as flight

        ticket = flight.Ticket(json.dumps({"query_id": query_id, "stream": True}).encode())
        return self._flight.do_get(ticket, self._options).to_reader()

    def cancel(self, query_id: str) -> None:
        self._act("cancel", query_id, timeout=10.0)

    def report(self, query_id: str) -> list[dict[str, Any]]:
        return json.loads(self._act("report", query_id)).get("regions", [])


def _table_id_col(tbl: pa.Table) -> str | None:
    for col in ("window_id", "span_id", "trace_id"):
        if col in tbl.column_names:
            return col
    return None


def _strip_table_prefixes(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        short = k.rsplit(".", 1)[-1] if "." in k else k
        out[short if short not in out else k] = v
    return out


_BATCH_END = object()


def _read_next_batch(reader: Any) -> Any:
    """Read one Arrow batch inside a worker thread, avoiding StopIteration across asyncio Futures."""
    try:
        return reader.read_next_batch()
    except StopIteration:
        return _BATCH_END


_EXTRA_ADDITIVE_METRIC_KEYS = (
    "matched_prompt_tokens",
    "prefix_tokens",
    "deduplicated_tokens",
    "drafted_tokens",
    "accepted_draft_tokens",
    "draft_cycles",
    "forced_tokens",
    "scored_requests",
    "prefill_micros",
    "decode_micros",
    "wall_micros",
)


def _extract_local_metrics(result: Any) -> dict[str, Any]:
    """Aggregate execution metrics (fresh/cached tokens, requests, Splash counters, cost) from a Quail QueryResult."""
    region_results = getattr(result, "region_results", None) or {}
    reports: list[dict[str, Any]] = []
    if region_results:
        for rr in region_results.values():
            rep = getattr(rr, "report", None)
            if isinstance(rep, dict) and rep:
                reports.append(rep)
    if not reports:
        rep = getattr(result, "report", None)
        if isinstance(rep, dict) and rep:
            reports.append(rep)

    fresh = 0
    cached = 0
    requests = 0
    unmatched = 0
    usd = 0.0
    extra: dict[str, int] = {}
    for rep in reports:
        fresh += int(rep.get("fresh_tokens") or 0)
        cached += int(rep.get("cached_tokens") or 0)
        usd += float(rep.get("usd_per_query") or 0.0)
        bm = rep.get("backend_metrics")
        if isinstance(bm, dict):
            requests += int(bm.get("requests") or 0)
            unmatched += int(bm.get("unmatched") or 0)
            top_keys_present: set[str] = set()
            for key in _EXTRA_ADDITIVE_METRIC_KEYS:
                if key in bm and bm[key] is not None:
                    extra[key] = extra.get(key, 0) + int(bm[key])
                    top_keys_present.add(key)
            for step in bm.get("steps") or ():
                if isinstance(step, dict):
                    unmatched += int(step.get("unmatched") or 0)
                    for key in _EXTRA_ADDITIVE_METRIC_KEYS:
                        if key not in top_keys_present and key in step and step[key] is not None:
                            extra[key] = extra.get(key, 0) + int(step[key])
    out: dict[str, Any] = {
        "fresh_tokens": fresh,
        "cached_tokens": cached,
        "usd_per_query": round(usd, 6),
    }
    if requests:
        out["requests"] = requests
    if unmatched:
        out["unmatched"] = unmatched
    out.update(extra)
    return out


class _FlightQueryHandle:
    """Single-query Flight lifecycle coordinator ensuring cancel-before-close and at-most-once RPC."""

    def __init__(self, client: QuailFlightClient, on_cancel: Any = None) -> None:
        self.client = client
        self._on_cancel = on_cancel
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._submitted_id: str | None = None
        self._submitting = False
        self._remote_id: str | None = None
        self._cancel_requested = False
        self._cancel_in_flight: set[str] = set()
        self._cancelled_ids: set[str] = set()
        self._completed = False
        self._closing = False
        self._closed = False
        self._in_flight_cancels = 0

    def submit(self, sql: str, *, query_id: str) -> dict[str, Any] | None:
        """Atomically refuse submit if cancelled; otherwise record query_id and invoke client.submit()."""
        with self._lock:
            if self._cancel_requested or self._closing or self._closed:
                return None
            self._submitted_id = query_id
            self._submitting = True
        try:
            return self.client.submit(sql, query_id=query_id)
        finally:
            with self._lock:
                self._submitting = False
                self._cond.notify_all()

    def _notify_cancel_hook(self) -> None:
        if self._on_cancel is not None:
            try:
                self._on_cancel()
            except Exception:
                pass

    def _run_cancel(self, rid: str, *, retry_while_submitting: bool = False) -> None:
        succeeded = False
        try:
            for delay in (0.0, 0.05, 0.15, 0.35, 0.75):
                if delay > 0.0:
                    with self._lock:
                        if (
                            not self._submitting
                            or rid in self._cancelled_ids
                            or self._closing
                            or self._closed
                        ):
                            break
                        self._cond.wait(timeout=delay)
                        if (
                            not self._submitting
                            or rid in self._cancelled_ids
                            or self._closing
                            or self._closed
                        ):
                            break
                try:
                    self.client.cancel(rid)
                    succeeded = True
                    break
                except Exception:
                    if not retry_while_submitting:
                        break
                    with self._lock:
                        if not self._submitting or self._closing or self._closed:
                            break
        finally:
            with self._lock:
                self._cancel_in_flight.discard(rid)
                if succeeded:
                    self._cancelled_ids.add(rid)
                self._in_flight_cancels -= 1
                self._cond.notify_all()

    def register_remote_id(self, remote_id: str) -> bool:
        """Record remote_id after submit(). Returns False if already cancelled (cancelling remotely first)."""
        do_cancel = False
        with self._lock:
            self._remote_id = remote_id
            if self._cancel_requested:
                while remote_id in self._cancel_in_flight:
                    self._cond.wait()
                if (
                    remote_id not in self._cancelled_ids
                    and not self._closing
                    and not self._closed
                ):
                    self._cancel_in_flight.add(remote_id)
                    self._in_flight_cancels += 1
                    do_cancel = True
                else:
                    return False
        if do_cancel:
            self._run_cancel(remote_id)
            return False
        return True

    def mark_cancel_requested(self) -> None:
        """Synchronously record cancellation intent before dispatching any remote cancel RPC."""
        with self._lock:
            self._cancel_requested = True
            self._cond.notify_all()
        self._notify_cancel_hook()

    def request_cancel(self) -> None:
        """Request remote cancellation before client close (retriable if an early attempt races submit)."""
        rid: str | None = None
        submitting = False
        with self._lock:
            self._cancel_requested = True
            target_rid = self._remote_id or self._submitted_id
            submitting = self._submitting
            if (
                target_rid is not None
                and not self._completed
                and target_rid not in self._cancelled_ids
                and target_rid not in self._cancel_in_flight
                and not self._closing
                and not self._closed
            ):
                self._cancel_in_flight.add(target_rid)
                self._in_flight_cancels += 1
                rid = target_rid
        self._notify_cancel_hook()
        if rid is not None:
            self._run_cancel(rid, retry_while_submitting=submitting)

    def mark_completed(self) -> None:
        with self._lock:
            self._completed = True

    def close(self) -> None:
        """Await in-flight cancel attempts, retry once if none succeeded, then close client once."""
        rid_to_cancel: str | None = None
        with self._lock:
            if self._closing or self._closed:
                return
            self._closing = True
            self._cancel_requested = True
            self._cond.notify_all()
            while self._in_flight_cancels > 0:
                self._cond.wait()
            target_rid = self._remote_id or self._submitted_id
            if (
                target_rid is not None
                and not self._completed
                and target_rid not in self._cancelled_ids
            ):
                self._cancel_in_flight.add(target_rid)
                rid_to_cancel = target_rid
        self._notify_cancel_hook()
        try:
            if rid_to_cancel is not None:
                succeeded = False
                try:
                    self.client.cancel(rid_to_cancel)
                    succeeded = True
                except Exception:
                    pass
                finally:
                    with self._lock:
                        self._cancel_in_flight.discard(rid_to_cancel)
                        if succeeded:
                            self._cancelled_ids.add(rid_to_cancel)
            try:
                self.client.close()
            except Exception:
                pass
        finally:
            with self._lock:
                self._closed = True


class QuailExecutor:
    """Dispatches AI-SQL queries to Quail (local Session, Arrow Flight gRPC, or Modal HTTPS).

    - `grpc://...` / `grpc+tls://...` -> Arrow Flight gRPC (`quail-server` on remote GPU box)
    - `https://...` / `http://...` -> Modal H100 ASGI worker (`modal_worker/app.py`)
    - local non-CUDA backend (e.g. `omlx` on Apple Silicon) or local CUDA GPU + `quail` installed
      -> in-process `quail.Session` (`quail-local`)
    - otherwise -> `unconfigured` (raises `QuailUnavailableError` on AI-SQL execution)
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._active_flight_handles: dict[str, _FlightQueryHandle] = {}
        self._cancel_flags: set[str] = set()
        self._remote_cancelled: set[str] = set()
        self._cancel_lock = threading.Lock()
        self._worker_lock = threading.Lock()
        self._active_local_conn: tuple[Any, ...] | None = None
        self._config_generation: int = 0

    def effective_splash_max_concurrent(self) -> int | None:
        """Return effective Splash lane count (1..8), or None if env override is invalid."""
        val = getattr(self.settings, "splash_max_concurrent", None)
        if val is not None:
            return min(8, max(1, int(val)))
        raw = os.environ.get("QUAIL_SPLASH_MAX_CONCURRENT")
        if raw is not None and raw.strip():
            try:
                return min(8, max(1, int(raw.strip())))
            except ValueError:
                return None
        return 4

    def _local_backend_name(self) -> str:
        return (getattr(self.settings, "quail_backend", None) or "quail").strip() or "quail"

    def _apply_omlx_env(self) -> tuple[str, str]:
        base_url = (getattr(self.settings, "omlx_base_url", None) or "").strip()
        if base_url:
            os.environ["QUAIL_OMLX_BASE_URL"] = base_url
        api_key = (getattr(self.settings, "omlx_api_key", None) or "").strip()
        if api_key:
            os.environ["QUAIL_OMLX_API_KEY"] = api_key
        return (
            os.environ.get("QUAIL_OMLX_BASE_URL", ""),
            os.environ.get("QUAIL_OMLX_API_KEY", ""),
        )

    def _apply_splash_env(self) -> tuple[str, str, str, str]:
        max_concurrent = getattr(self.settings, "splash_max_concurrent", None)
        if max_concurrent is not None:
            os.environ["QUAIL_SPLASH_MAX_CONCURRENT"] = str(int(max_concurrent))
        model_dir = (getattr(self.settings, "splash_model_dir", None) or "").strip()
        if model_dir:
            os.environ["QUAIL_SPLASH_MODEL_DIR"] = model_dir
        draft_model = (getattr(self.settings, "splash_draft_model", None) or "").strip()
        if draft_model:
            os.environ["QUAIL_SPLASH_DRAFT_MODEL"] = draft_model
        cache_dir = (getattr(self.settings, "splash_cache_dir", None) or "").strip()
        if cache_dir:
            os.environ["QUAIL_SPLASH_CACHE_DIR"] = cache_dir
        return (
            os.environ.get("QUAIL_SPLASH_MAX_CONCURRENT", ""),
            os.environ.get("QUAIL_SPLASH_MODEL_DIR", ""),
            os.environ.get("QUAIL_SPLASH_DRAFT_MODEL", ""),
            os.environ.get("QUAIL_SPLASH_CACHE_DIR", ""),
        )

    def _apply_local_backend_env(self, backend_name: str) -> tuple[Any, ...]:
        if backend_name == "omlx":
            return ("omlx", *self._apply_omlx_env())
        if backend_name == "splash":
            return ("splash", *self._apply_splash_env())
        return (backend_name,)

    def registered_local_backends(self) -> list[str]:
        """Return installed local non-CUDA Quail backends (e.g. ['splash', 'omlx'])."""
        try:
            from quail.builtins import built_in_registry

            reg = built_in_registry()
        except Exception:
            return []
        found: list[str] = []
        for name in ("splash", "omlx"):
            backend = reg.backends.get(name)
            if backend is not None and not bool(getattr(backend, "requires_cuda", True)):
                found.append(name)
        return found

    @staticmethod
    def _close_quail_backend_state() -> None:
        try:
            from quail.api.execute import _BACKEND_STATE

            _BACKEND_STATE.close()
        except Exception:
            pass

    def _get_registered_backend(self, backend_name: str) -> Any | None:
        try:
            from quail.builtins import built_in_registry

            reg = built_in_registry()
            return reg.backends.get(backend_name)
        except Exception:
            return None

    def _is_non_cuda_local_backend(self) -> bool:
        backend_name = self._local_backend_name()
        if backend_name == "quail":
            return False
        backend = self._get_registered_backend(backend_name)
        return backend is not None and not bool(getattr(backend, "requires_cuda", True))

    @property
    def is_request_backend(self) -> bool:
        """True when executing via a registered Quail request backend (e.g. local oMLX)."""
        if self.backend_mode != "quail-local":
            return False
        backend_name = self._local_backend_name()
        if backend_name == "quail":
            return False
        backend = self._get_registered_backend(backend_name)
        return backend is not None and getattr(backend, "request_settings", None) is not None

    @staticmethod
    def _has_local_cuda_quail() -> bool:
        try:
            import quail  # noqa: F401
        except ImportError:
            return False
        if os.environ.get("AUTOPSY_QUAIL_LOCAL") == "1":
            return True
        return shutil.which("nvidia-smi") is not None

    def _build_engine_config(self) -> Any:
        import quail

        backend_name = self._local_backend_name()
        conn = self._apply_local_backend_env(backend_name)
        if self._active_local_conn is not None and self._active_local_conn != conn:
            self._close_quail_backend_state()
        self._active_local_conn = conn
        return quail.EngineConfig(
            model=self.settings.quail_model,
            device=self.settings.quail_device,
            backend=backend_name,
        )

    def probe_splash_warm(self, *, expected_generation: int | None = None) -> dict[str, Any]:
        """Warm and verify direct Splash native execution with a real 1-row AI.IF score query."""
        import quail

        t0 = time.monotonic()
        probe_tbl = pa.table({"doc_id": ["probe-0"], "body": ["The answer is yes."]})
        probe_sql = (
            "SELECT d.doc_id FROM probe_docs d "
            "WHERE AI.IF(PROMPT('{0} Does this text say yes?', d.body));"
        )
        with self._worker_lock:
            if expected_generation is not None and expected_generation != self._config_generation:
                return {
                    "ok": False,
                    "superseded": True,
                    "error": "Connection changed before Splash warm probe ran.",
                }
            if self.backend_mode != "quail-local" or self._local_backend_name() != "splash":
                return {
                    "ok": False,
                    "superseded": True,
                    "error": f"Active backend is now {self.backend_mode} ({self._local_backend_name()}), not splash.",
                }
            cfg = self._build_engine_config()
            model_name = self.settings.quail_model
            device_name = self.settings.quail_device
            with quail.Session(config=cfg) as session:
                session.register("probe_docs", probe_tbl, id_col="doc_id")
                result = session.sql(probe_sql).run()
                rows = result.collect().to_pylist()
                metrics = _extract_local_metrics(result)
        return {
            "ok": True,
            "backend": "splash",
            "model": model_name,
            "device": device_name,
            "matched_rows": len(rows),
            "wall_s": round(time.monotonic() - t0, 3),
            "metrics": metrics,
        }

    def reset_local_backend(self) -> None:
        """Release any process-wide cached Quail client/model after URL, backend, or model changes."""
        with self._worker_lock:
            self._close_quail_backend_state()
            self._active_local_conn = None

    def reconfigure(self, apply_fn: Any) -> tuple[int, dict[str, Any]]:
        """Atomically mutate Quail settings and release cached local backends under the worker lock."""
        with self._worker_lock:
            self._close_quail_backend_state()
            self._active_local_conn = None
            apply_fn()
            self._config_generation += 1
            snapshot = {
                "backend": self.backend_mode,
                "quail_backend": self.settings.quail_backend,
                "endpoint": self.settings.quail_endpoint or "",
                "omlx_base_url": self.settings.omlx_base_url or "",
                "splash_max_concurrent": self.effective_splash_max_concurrent(),
                "model": self.settings.quail_model,
                "device": self.settings.quail_device,
            }
            return self._config_generation, snapshot

    def close_local_session(self) -> None:
        self.reset_local_backend()

    def is_cancelled(self, query_id: str) -> bool:
        """True if `query_id` or a parent query prefix (`parent:sub`) has been cancelled."""
        with self._cancel_lock:
            if query_id in self._cancel_flags:
                return True
            return any(query_id.startswith(flag + ":") for flag in self._cancel_flags)

    @property
    def backend_mode(self) -> str:
        ep = (self.settings.quail_endpoint or "").strip().lower()
        if ep.startswith("grpc://") or ep.startswith("grpc+tls://"):
            return "quail-flight"
        if ep.startswith("http://") or ep.startswith("https://"):
            return "quail-modal-http"
        if self._is_non_cuda_local_backend() or self._has_local_cuda_quail():
            return "quail-local"
        return "unconfigured"

    @property
    def is_available(self) -> bool:
        return self.backend_mode != "unconfigured"

    def require_available(self) -> None:
        if not self.is_available:
            raise QuailUnavailableError(
                "No Quail GPU backend is connected. Run autopsy on a CUDA GPU machine, "
                "pass `--backend splash` (direct native Splash) or `--backend omlx` for local Apple Silicon open models, "
                "pass `--quail-endpoint grpc://127.0.0.1:50051` for a remote `quail-server`, "
                "or deploy `modal_worker/app.py` and pass `--quail-endpoint https://...modal.run`."
            )

    def _token(self) -> str | None:
        return self.settings.quail_server_token or os.environ.get("QUAIL_SERVER_TOKEN")

    def _http_headers(self) -> dict[str, str]:
        tok = self._token()
        return {"Authorization": f"Bearer {tok}"} if tok else {}

    def explain(self, sql: str, tables: dict[str, pa.Table]) -> ExplainSummary:
        """Zero-GPU cost and plan preview via Quail's real Rust/DataFusion planner."""
        total_rows = sum(tbl.num_rows for tbl in tables.values())
        if "trace_windows" in tables:
            target_tbl = tables["trace_windows"]
            text_col = "window_text"
        elif "failed_traces" in tables:
            target_tbl = tables["failed_traces"]
            text_col = "outcome_text"
        elif "coding_windows" in tables:
            target_tbl = tables["coding_windows"]
            text_col = "span_window"
        elif "trace_pairs" in tables:
            target_tbl = tables["trace_pairs"]
            text_col = "pair_text"
        elif "behavior_traces" in tables:
            target_tbl = tables["behavior_traces"]
            text_col = "behavior_text"
        elif "spans" in tables:
            target_tbl = tables["spans"]
            text_col = "content"
        else:
            target_tbl = next(iter(tables.values()), pa.table({}))
            text_col = "behavior_text" if "behavior_text" in target_tbl.column_names else ""
        target_rows = target_tbl.num_rows

        total_chars = 0
        if text_col and text_col in target_tbl.column_names and target_rows > 0:
            vals = target_tbl.column(text_col).to_pylist()
            total_chars = sum(len(v or "") for v in vals)
        est_tokens = max(target_rows * 120, total_chars // 4)
        is_local_free = self._is_non_cuda_local_backend() or self.settings.quail_device.startswith("apple-")
        if is_local_free:
            est_wall_s = round(max(0.25, est_tokens / 2_500.0), 2)
            est_usd = 0.0
        else:
            est_wall_s = round(max(0.15, est_tokens / 125_000.0), 2)
            est_usd = round((est_wall_s / 3600.0) * 3.10, 5)

        if self.backend_mode == "quail-flight":
            client = QuailFlightClient(self.settings.quail_endpoint or "", token=self._token())
            try:
                for name, tbl in tables.items():
                    id_col = _table_id_col(tbl)
                    client.upload_table(name, tbl, id_col=id_col)
                plan_text = client.explain(sql)
                return ExplainSummary(
                    plan_text=plan_text,
                    estimated_rows=target_rows,
                    estimated_tokens=est_tokens,
                    estimated_wall_s=est_wall_s,
                    estimated_usd=est_usd,
                    model=self.settings.quail_model,
                    device=self.settings.quail_device,
                    backend="quail-flight",
                )
            finally:
                client.close()

        if self.backend_mode == "quail-modal-http":
            ep = (self.settings.quail_endpoint or "").rstrip("/")
            payload = {
                "sql": sql,
                "model": self.settings.quail_model,
                "device": self.settings.quail_device,
                "tables": {
                    name: {
                        "id_col": _table_id_col(tbl),
                        "ipc_b64": _table_to_ipc_b64(tbl),
                    }
                    for name, tbl in tables.items()
                },
            }
            resp = httpx.post(f"{ep}/v1/explain", json=payload, headers=self._http_headers(), timeout=60)
            if resp.status_code >= 400:
                raise RuntimeError(f"Quail explain HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            return ExplainSummary(
                plan_text=data.get("plan_text", ""),
                estimated_rows=target_rows,
                estimated_tokens=int(data.get("estimated_tokens", est_tokens)),
                estimated_wall_s=float(data.get("estimated_wall_s", est_wall_s)),
                estimated_usd=float(data.get("estimated_usd", est_usd)),
                model=self.settings.quail_model,
                device=self.settings.quail_device,
                backend="quail-modal-http",
            )

        # Real Quail Rust planner works on CPU without touching a GPU
        try:
            import quail

            cfg = self._build_engine_config()
            with quail.Session(config=cfg) as session:
                for name, tbl in tables.items():
                    id_col = _table_id_col(tbl)
                    session.register(name, tbl, id_col=id_col or "")
                plan_text = str(session.sql(sql).explain())
            return ExplainSummary(
                plan_text=plan_text,
                estimated_rows=target_rows or total_rows,
                estimated_tokens=est_tokens,
                estimated_wall_s=est_wall_s,
                estimated_usd=est_usd,
                model=self.settings.quail_model,
                device=self.settings.quail_device,
                backend=self.backend_mode,
            )
        except Exception as exc:
            return ExplainSummary(
                plan_text=f"Quail planner unavailable: {exc}",
                estimated_rows=target_rows or total_rows,
                estimated_tokens=est_tokens,
                estimated_wall_s=est_wall_s,
                estimated_usd=est_usd,
                model=self.settings.quail_model,
                device=self.settings.quail_device,
                backend=self.backend_mode,
            )

    def mark_cancelled(self, query_id: str) -> None:
        """Synchronously record local cancellation intent without blocking on network I/O."""
        with self._cancel_lock:
            self._cancel_flags.add(query_id)
            flight_handle = self._active_flight_handles.get(query_id)
        if flight_handle is not None:
            flight_handle.mark_cancel_requested()

    def cancel(self, query_id: str) -> bool:
        flight_handle: _FlightQueryHandle | None = None
        send_modal = False
        with self._cancel_lock:
            self._cancel_flags.add(query_id)
            flight_handle = self._active_flight_handles.get(query_id)
            if flight_handle is None and self.backend_mode == "quail-modal-http":
                if query_id not in self._remote_cancelled:
                    self._remote_cancelled.add(query_id)
                    send_modal = True

        if flight_handle is not None:
            flight_handle.request_cancel()
        elif send_modal:
            ep = (self.settings.quail_endpoint or "").rstrip("/")
            try:
                httpx.post(f"{ep}/v1/cancel/{query_id}", headers=self._http_headers(), timeout=10)
            except Exception:
                pass
        return True

    def _normalize_batch(
        self,
        raw_rows: list[dict[str, Any]],
        task_kind: str,
        ctx: dict[str, Any],
    ) -> list[dict[str, Any]]:
        cleaned = [_strip_table_prefixes(r) for r in raw_rows]
        if task_kind == "open_code":
            lookup = {r["trace_id"]: r for r in ctx.get("rows", []) if "trace_id" in r}
            return [normalize_open_code_row(r, lookup) for r in cleaned]
        if task_kind == "axial_apply":
            lookup = {r["trace_id"]: r for r in ctx.get("rows", []) if "trace_id" in r}
            axial_codes = ctx.get("axial_codes", [])
            return [normalize_axial_apply_row(r, axial_codes, lookup) for r in cleaned]
        if task_kind == "divergence":
            pair_lookup = {
                (p["left"]["trace_id"], p["right"]["trace_id"]): p for p in ctx.get("pairs", [])
            }
            return [normalize_divergence_row(r, pair_lookup) for r in cleaned]
        return cleaned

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
        """Yield (normalized_rows, metrics) from a real Quail GPU backend."""
        self.require_available()
        with self._cancel_lock:
            self._cancel_flags.discard(query_id)
            self._remote_cancelled.discard(query_id)
        t0 = time.monotonic()
        ctx = context or {}

        # ── Mode 1: Real Quail Server over Arrow Flight gRPC (self-hosted GPU box) ──
        if self.backend_mode == "quail-flight":
            client = QuailFlightClient(self.settings.quail_endpoint or "", token=self._token())
            cancel_event = threading.Event()
            max_buffered_batches = 4
            buf_cond = threading.Condition()
            buffered_batches = 0

            def _wake_producer() -> None:
                cancel_event.set()
                with buf_cond:
                    buf_cond.notify_all()

            handle = _FlightQueryHandle(client, on_cancel=_wake_producer)
            with self._cancel_lock:
                if query_id in self._cancel_flags:
                    handle.close()
                    return
                self._active_flight_handles[query_id] = handle

            out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            ev_loop = asyncio.get_running_loop()
            completed = False

            def _push_flight(kind: str, payload: Any = None) -> None:
                try:
                    ev_loop.call_soon_threadsafe(out_queue.put_nowait, (kind, payload))
                except RuntimeError:
                    pass

            def _flight_worker() -> None:
                nonlocal buffered_batches
                try:
                    for name, tbl in tables.items():
                        if cancel_event.is_set() or self.is_cancelled(query_id):
                            return
                        id_col = _table_id_col(tbl)
                        client.upload_table(name, tbl, id_col)

                    if cancel_event.is_set() or self.is_cancelled(query_id):
                        return
                    status = handle.submit(sql, query_id=query_id)
                    if status is None:
                        return
                    rid = status.get("id") or query_id
                    if not handle.register_remote_id(rid):
                        return
                    if cancel_event.is_set() or self.is_cancelled(query_id):
                        handle.request_cancel()
                        return

                    reader = client.stream_batches(rid)
                    while not cancel_event.is_set() and not self.is_cancelled(query_id):
                        with buf_cond:
                            while (
                                buffered_batches >= max_buffered_batches
                                and not cancel_event.is_set()
                                and not self.is_cancelled(query_id)
                            ):
                                buf_cond.wait(timeout=0.05)
                            if cancel_event.is_set() or self.is_cancelled(query_id):
                                return
                        batch = _read_next_batch(reader)
                        if batch is _BATCH_END:
                            break
                        raw_rows = batch.to_pylist()
                        if raw_rows and not cancel_event.is_set() and not self.is_cancelled(query_id):
                            with buf_cond:
                                buffered_batches += 1
                            _push_flight("batch", raw_rows)
                    else:
                        return

                    handle.mark_completed()
                    try:
                        regions = client.report(rid)
                        if regions and not cancel_event.is_set() and not self.is_cancelled(query_id):
                            _push_flight("report", regions)
                    except Exception:
                        pass
                except BaseException as exc:
                    if not cancel_event.is_set() and not self.is_cancelled(query_id):
                        _push_flight("error", exc)
                finally:
                    with self._cancel_lock:
                        if self._active_flight_handles.get(query_id) is handle:
                            self._active_flight_handles.pop(query_id, None)
                    handle.close()
                    _push_flight("done", None)

            worker = threading.Thread(target=_flight_worker, daemon=True)
            worker.start()
            try:
                while True:
                    if self.is_cancelled(query_id):
                        cancel_event.set()
                        with buf_cond:
                            buf_cond.notify_all()
                        return
                    kind, payload = await out_queue.get()
                    if kind == "batch":
                        with buf_cond:
                            buffered_batches = max(0, buffered_batches - 1)
                            buf_cond.notify_all()
                    if kind == "done":
                        completed = True
                        break
                    if kind == "error":
                        raise payload
                    if self.is_cancelled(query_id):
                        cancel_event.set()
                        with buf_cond:
                            buf_cond.notify_all()
                        return
                    if kind == "batch":
                        normalized = self._normalize_batch(payload, task_kind, ctx)
                        yield normalized, {
                            "wall_s": round(time.monotonic() - t0, 3),
                            "backend": "quail-flight",
                            "model": self.settings.quail_model,
                            "device": self.settings.quail_device,
                        }
                    elif kind == "report":
                        fresh = sum(int(r.get("fresh_tokens", 0)) for r in payload)
                        cached = sum(int(r.get("cached_tokens", 0)) for r in payload)
                        usd = sum(float(r.get("usd_per_query", 0.0)) for r in payload)
                        yield [], {
                            "wall_s": round(time.monotonic() - t0, 3),
                            "backend": "quail-flight",
                            "model": self.settings.quail_model,
                            "device": self.settings.quail_device,
                            "fresh_tokens": fresh,
                            "cached_tokens": cached,
                            "usd_per_query": round(usd, 6),
                        }
            finally:
                cancel_event.set()
                with buf_cond:
                    buf_cond.notify_all()
                if not completed:
                    handle.mark_cancel_requested()
                    threading.Thread(target=handle.request_cancel, daemon=True).start()
            return

        # ── Mode 2: Real Quail Server on Modal H100 over authenticated HTTPS NDJSON ──
        if self.backend_mode == "quail-modal-http":
            ep = (self.settings.quail_endpoint or "").rstrip("/")
            payload = {
                "query_id": query_id,
                "sql": sql,
                "batch_rows": batch_rows,
                "model": self.settings.quail_model,
                "device": self.settings.quail_device,
                "tables": {
                    name: {
                        "id_col": _table_id_col(tbl),
                        "ipc_b64": _table_to_ipc_b64(tbl),
                    }
                    for name, tbl in tables.items()
                },
            }
            async with httpx.AsyncClient(timeout=None) as http:
                async with http.stream(
                    "POST",
                    f"{ep}/v1/execute",
                    json=payload,
                    headers=self._http_headers(),
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if query_id in self._cancel_flags:
                            return
                        if not line.strip():
                            continue
                        frame = json.loads(line)
                        if frame.get("type") == "error":
                            raise RuntimeError(frame.get("error") or "Quail Modal worker error")
                        raw_rows = frame.get("rows") or []
                        normalized = self._normalize_batch(raw_rows, task_kind, ctx) if raw_rows else []
                        metrics = {
                            "wall_s": round(time.monotonic() - t0, 3),
                            "backend": "quail-modal-http",
                            "model": self.settings.quail_model,
                            "device": self.settings.quail_device,
                            **(frame.get("metrics") or {}),
                        }
                        if normalized or frame.get("type") == "report":
                            yield normalized, metrics
            return

        # ── Mode 3: Real in-process Quail Session (local oMLX or CUDA GPU) ──
        if self.backend_mode == "quail-local":
            import quail

            engine_backend = self._local_backend_name()
            model_name = self.settings.quail_model
            device_name = self.settings.quail_device
            use_request_backend = self.is_request_backend

            if use_request_backend:
                expected_gen = self._config_generation

                def _run_request_isolated() -> tuple[list[list[dict[str, Any]]], dict[str, Any], tuple[str, str, str]]:
                    with self._worker_lock:
                        if self.is_cancelled(query_id):
                            return (
                                [],
                                {},
                                (
                                    self._local_backend_name(),
                                    self.settings.quail_model,
                                    self.settings.quail_device,
                                ),
                            )
                        if (
                            self._config_generation != expected_gen
                            or self.backend_mode != "quail-local"
                            or not self.is_request_backend
                        ):
                            raise RuntimeError(
                                "Quail backend configuration changed before local query started."
                            )
                        cfg = self._build_engine_config()
                        actual_meta = (
                            self._local_backend_name(),
                            self.settings.quail_model,
                            self.settings.quail_device,
                        )
                        with quail.Session(config=cfg) as session:
                            for name, tbl in tables.items():
                                id_col = _table_id_col(tbl) or ""
                                session.register(name, tbl, id_col=id_col)
                            result = session.sql(sql).run()
                            metrics_out = _extract_local_metrics(result)
                            batches_out: list[list[dict[str, Any]]] = []
                            reader = result.execute_stream(batch_rows=batch_rows)
                            try:
                                while True:
                                    batch = _read_next_batch(reader)
                                    if batch is _BATCH_END:
                                        break
                                    raw = batch.to_pylist()
                                    if raw:
                                        batches_out.append(raw)
                            finally:
                                reader.close()
                            return batches_out, metrics_out, actual_meta

                if self.is_cancelled(query_id):
                    return
                batches, report_metrics, (engine_backend, model_name, device_name) = await asyncio.to_thread(_run_request_isolated)
                if self.is_cancelled(query_id):
                    return
                emitted_any = False
                for raw_rows in batches:
                    if self.is_cancelled(query_id):
                        return
                    emitted_any = True
                    normalized = self._normalize_batch(raw_rows, task_kind, ctx)
                    yield normalized, {
                        "wall_s": round(time.monotonic() - t0, 3),
                        "backend": "quail-local",
                        "engine_backend": engine_backend,
                        "model": model_name,
                        "device": device_name,
                        **report_metrics,
                    }
                if not emitted_any and report_metrics:
                    yield [], {
                        "wall_s": round(time.monotonic() - t0, 3),
                        "backend": "quail-local",
                        "engine_backend": engine_backend,
                        "model": model_name,
                        "device": device_name,
                        **report_metrics,
                    }
                return

            # Streaming local CUDA Quail backend: single worker thread owns lock, Session, and reader end-to-end
            cancel_event = threading.Event()
            out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            ev_loop = asyncio.get_running_loop()

            def _push(kind: str, payload: Any = None) -> None:
                try:
                    ev_loop.call_soon_threadsafe(out_queue.put_nowait, (kind, payload))
                except RuntimeError:
                    pass

            def _cuda_worker() -> None:
                acquired = False
                try:
                    while not cancel_event.is_set() and not self.is_cancelled(query_id):
                        if self._worker_lock.acquire(timeout=0.05):
                            acquired = True
                            break
                    if not acquired:
                        return
                    if cancel_event.is_set() or self.is_cancelled(query_id):
                        return
                    cfg = self._build_engine_config()
                    session = quail.Session(config=cfg)
                    session.__enter__()
                    reader = None
                    try:
                        for name, tbl in tables.items():
                            id_col = _table_id_col(tbl) or ""
                            session.register(name, tbl, id_col=id_col)
                        if cancel_event.is_set() or self.is_cancelled(query_id):
                            return
                        reader = session.sql(sql).execute_stream(batch_rows=batch_rows)
                        while not cancel_event.is_set() and not self.is_cancelled(query_id):
                            batch = _read_next_batch(reader)
                            if batch is _BATCH_END:
                                break
                            raw_rows = batch.to_pylist()
                            if raw_rows and not cancel_event.is_set() and not self.is_cancelled(query_id):
                                _push("batch", raw_rows)
                    finally:
                        if reader is not None:
                            try:
                                reader.close()
                            except Exception:
                                pass
                        try:
                            session.close()
                        except Exception:
                            pass
                except BaseException as exc:
                    _push("error", exc)
                finally:
                    if acquired:
                        self._worker_lock.release()
                    _push("done", None)

            worker = threading.Thread(target=_cuda_worker, daemon=True)
            worker.start()
            try:
                while True:
                    if self.is_cancelled(query_id):
                        cancel_event.set()
                        return
                    kind, payload = await out_queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        raise payload
                    if self.is_cancelled(query_id):
                        cancel_event.set()
                        return
                    normalized = self._normalize_batch(payload, task_kind, ctx)
                    yield normalized, {
                        "wall_s": round(time.monotonic() - t0, 3),
                        "backend": "quail-local",
                        "engine_backend": engine_backend,
                        "model": model_name,
                        "device": device_name,
                    }
            finally:
                cancel_event.set()
            return
