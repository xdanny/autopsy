"""Shared SQL execution and complete-result statistics for agent queries."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from typing import Any

from autopsy.config import Settings, load_saved_connection
from autopsy.quail_exec import QuailExecutor, is_ai_sql
from autopsy.store import DatasetStore


def _estimate_ai_sql_rows(ds: Any, sql: str, fallback: int) -> int:
    """Estimate filtered row count for an AI-SQL query using local DataFusion (0 GPU).

    When `WHERE` mixes deterministic predicates with `AI.*`, strips the `AI.*` clause(s)
    so the denominator reflects the real pre-filtered input count (never raw `spans` count).
    Returns `0` (rendered as `?`) if no accurate estimate can be computed.
    """
    clean = sql.strip().rstrip(";")
    limit_m = re.search(r"\bLIMIT\s+(\d+)\b", clean, re.IGNORECASE)
    limit_cap = int(limit_m.group(1)) if limit_m else None

    # Handle simple CTEs or direct FROM clauses without AI.* in FROM
    from_m = re.search(
        r"\bFROM\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)",
        clean,
        re.IGNORECASE | re.DOTALL,
    )
    if from_m and not re.search(r"\bWITH\b", clean[: from_m.start()], re.IGNORECASE):
        from_clause = from_m.group(1)
        if re.search(r"\bAI\.", from_clause, re.IGNORECASE):
            # Keep only the deterministic prefix of WHERE before the first AI.* predicate
            where_m = re.search(r"\bWHERE\b", from_clause, re.IGNORECASE)
            if where_m:
                before_where = from_clause[: where_m.start()]
                where_body = from_clause[where_m.end() :]
                # Split top-level AND clauses and keep those without AI.*
                parts = re.split(r"\bAND\b", where_body, flags=re.IGNORECASE)
                det_parts = [
                    p.strip()
                    for p in parts
                    if p.strip() and not re.search(r"\bAI\.", p, re.IGNORECASE)
                ]
                if det_parts:
                    from_clause = f"{before_where} WHERE " + " AND ".join(det_parts)
                else:
                    from_clause = before_where
        if not re.search(r"\bAI\.", from_clause, re.IGNORECASE):
            try:
                _, cnt_rows = ds.execute_datafusion_sql(f"SELECT COUNT(*) AS n FROM {from_clause}")
                if cnt_rows:
                    n = int(next(iter(cnt_rows[0].values())))
                    if n > 0:
                        return min(n, limit_cap) if limit_cap is not None else n
            except Exception:
                pass
    if limit_cap is not None and limit_cap > 0:
        return min(fallback, limit_cap) if fallback > 0 else limit_cap
    # Never display an absurd unfiltered fallback (like 35k spans) when a WHERE/CTE exists
    if re.search(r"\b(WHERE|WITH)\b", clean, re.IGNORECASE):
        return 0
    return fallback


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"total_rows": len(rows)}
    if rows:
        cols = list(rows[0].keys())
        val_counts: dict[str, dict[str, int]] = {}
        bool_cols: list[str] = []
        group_cols = [c for c in ("model", "domain", "outcome", "status", "persona") if c in cols]
        for c in cols:
            if c in (
                "trace_id",
                "window_id",
                "task_id",
                "behavior_text",
                "outcome_text",
                "content",
                "window_text",
                "summary",
            ):
                continue
            vals = [r.get(c) for r in rows]
            if all(isinstance(v, bool) or v is None for v in vals) and any(
                isinstance(v, bool) for v in vals
            ):
                bool_cols.append(c)
                t_cnt = sum(1 for v in vals if v is True)
                f_cnt = sum(1 for v in vals if v is False)
                val_counts[c] = {
                    "true": t_cnt,
                    "false": f_cnt,
                    "true_pct": round(100.0 * t_cnt / max(1, t_cnt + f_cnt), 2),
                }
            else:
                cnt = Counter(str(v) for v in vals)
                if len(cnt) <= 20:
                    val_counts[c] = dict(cnt.most_common(20))
        if val_counts:
            summary["column_counts"] = val_counts
        if bool_cols and group_cols:
            breakdowns: dict[str, list[dict[str, Any]]] = {}
            for bcol in bool_cols[:3]:
                for gcol in group_cols[:3]:
                    grp: dict[str, list[bool]] = {}
                    for r in rows:
                        v = r.get(bcol)
                        if isinstance(v, bool):
                            grp.setdefault(str(r.get(gcol)), []).append(v)
                    breakdowns[f"{bcol}_by_{gcol}"] = [
                        {
                            gcol: gk,
                            "total": len(gvals),
                            "true": sum(1 for x in gvals if x),
                            "true_pct": round(
                                100.0 * sum(1 for x in gvals if x) / max(1, len(gvals)), 1
                            ),
                        }
                        for gk, gvals in sorted(grp.items())
                    ]
            summary["breakdowns"] = breakdowns

    return summary


async def execute_agent_sql(
    store: DatasetStore,
    executor: QuailExecutor,
    settings: Settings,
    *,
    dataset: str,
    sql: str,
    dry_run: bool = False,
    query_id: str | None = None,
    emit_progress: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    reload_saved_connection: bool = False,
) -> dict[str, Any]:
    try:
        if not is_ai_sql(sql):
            columns, rows = await asyncio.to_thread(store.execute_datafusion_sql, sql)
            return {"engine": "datafusion", "columns": columns, "rows": _json_rows(rows[:200])}
        if reload_saved_connection:
            load_saved_connection(settings, force=not bool(settings.quail_endpoint))
        tables = await asyncio.to_thread(store.build_quail_tables, sql)
        if dry_run:
            explain = await asyncio.to_thread(executor.explain, sql, tables)
            return {"engine": "quail", "explain": explain.__dict__}
        qid = query_id or f"{dataset}:mcp_sql:{uuid.uuid4().hex}"
        start = time.monotonic()
        fallback = max((t.num_rows for t in tables.values()), default=0)
        aggregate = re.search(r"\bGROUP\s+BY\b", sql, re.IGNORECASE)
        estimate = 0 if aggregate else await asyncio.to_thread(_estimate_ai_sql_rows, store, sql, fallback)
        rows = []

        async def progress(status: str, **extra: Any) -> None:
            if emit_progress is None:
                return
            total = max(estimate, len(rows)) if estimate or status == "error" else 0
            await emit_progress(
                {
                    "query_id": qid,
                    "status": status,
                    "sql": sql.strip(),
                    "rows_done": len(rows),
                    "total_rows": len(rows) if status == "done" else total,
                    "elapsed_s": round(time.monotonic() - start, 1),
                    "model": settings.quail_model,
                    "sample_rows": _json_rows(rows[-6:]),
                    **extra,
                }
            )

        async def heartbeat() -> None:
            while True:
                await progress("streaming" if rows else "running")
                await asyncio.sleep(5)

        beat = asyncio.create_task(heartbeat()) if emit_progress else None
        last_emit = 0.0
        try:
            async with aclosing(
                executor.execute_stream(
                    query_id=qid,
                    sql=sql,
                    tables=tables,
                    batch_rows=64,
                    task_kind="sql",
                )
            ) as stream:
                async for batch, _ in stream:
                    rows.extend(batch)
                    now = time.monotonic()
                    if now - last_emit >= 0.4 or len(rows) <= 64:
                        last_emit = now
                        await progress("streaming")
        except asyncio.CancelledError:
            try:
                await asyncio.shield(asyncio.to_thread(executor.cancel, qid))
            except Exception:
                pass
            try:
                await asyncio.shield(progress("error", error="Query cancelled."))
            except Exception:
                pass
            raise
        except Exception as exc:
            await progress("error", error=str(exc))
            raise
        finally:
            if beat:
                beat.cancel()
                await asyncio.gather(beat, return_exceptions=True)
        await progress("done")
        return {
            "engine": "quail",
            "total_rows": len(rows),
            "elapsed_s": round(time.monotonic() - start, 1),
            "summary": _summarize(rows),
            "truncated": len(rows) > 100,
            "rows": _json_rows(rows[:100]),
        }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return {"error": str(exc)}


def _json_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return json.loads(json.dumps(rows, default=str))
