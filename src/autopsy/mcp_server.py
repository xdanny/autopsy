"""FastMCP stdio server for Autopsy agent tools."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import quote

import httpx

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore

from autopsy.agent import build_charts_payload, propose_axial_codes_with_agent
from autopsy.config import get_settings, load_saved_connection
from autopsy.importers import import_path_into_store
from autopsy.loop import ErrorAnalysisLoop, EventBus, compute_structural_divergence
from autopsy.quail_exec import QuailExecutor
from autopsy.sql_service import execute_agent_sql
from autopsy.store import StoreRegistry

mcp = _MCPServer("autopsy")

_settings = get_settings()
load_saved_connection(_settings)
_registry = StoreRegistry(_settings.storage_uri)
_bus = EventBus()
_executor: QuailExecutor | None = None
_loop: ErrorAnalysisLoop | None = None


def _local_executor() -> QuailExecutor:
    global _executor
    if _executor is None:
        _executor = QuailExecutor(_settings)
    return _executor


def _local_loop() -> ErrorAnalysisLoop:
    global _loop
    if _loop is None:
        _loop = ErrorAnalysisLoop(_settings, _local_executor(), _bus)
    return _loop


async def _post(base: str, dataset: str, action: str, **kwargs: Any) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=600) as client:
        response = await client.post(f"{base}/api/v1/datasets/{quote(dataset, safe='')}/{action}", **kwargs)
        response.raise_for_status()
        return response.json()


def _remote_base() -> str | None:
    url = os.environ.get("AUTOPSY_URL", "").strip().rstrip("/")
    return url or None


def _locked_dataset() -> str | None:
    locked = os.environ.get("AUTOPSY_LOCKED_DATASET", "").strip()
    return locked or None


def _is_chat_mode() -> bool:
    return os.environ.get("AUTOPSY_MCP_PROFILE", "").strip().lower() == "chat"


def _guard_dataset(dataset: str) -> str | None:
    locked = _locked_dataset()
    if locked and dataset != locked:
        return json.dumps(
            {"error": f"This agent session is scoped to dataset '{locked}' (got '{dataset}')."},
            indent=2,
        )
    return None


def _guard_chat_tool(tool_name: str) -> str | None:
    if _is_chat_mode():
        return json.dumps(
            {
                "error": (
                    f"Tool '{tool_name}' is disabled in browser chat sessions. "
                    "Use the web UI or a standalone `autopsy mcp` session instead."
                )
            },
            indent=2,
        )
    return None


def _ui_link(path: str) -> str:
    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"
    return f"{base}{path}"


@mcp.tool()
def ea_list_datasets() -> str:
    """List all LanceDB datasets available in autopsy."""
    locked = _locked_dataset()
    if _remote_base():
        r = httpx.get(f"{_remote_base()}/d.json", timeout=15)
        r.raise_for_status()
        if not locked:
            return r.text
        payload = r.json()
        payload["datasets"] = [d for d in payload.get("datasets", []) if d.get("slug") == locked]
        return json.dumps(payload, indent=2)
    datasets = _registry.list_datasets()
    if locked:
        datasets = [d for d in datasets if d.get("slug") == locked]
    return json.dumps({"datasets": datasets}, indent=2)


@mcp.tool()
def ea_import_traces(path: str, dataset: str, fmt: str = "auto", scrub_secrets: bool = True) -> str:
    """Batch-import dumped trace files (Claude Code JSONL, OTLP JSON, Langfuse, Braintrust, generic JSONL) into a LanceDB dataset."""
    if err := _guard_chat_tool("ea_import_traces") or _guard_dataset(dataset):
        return err
    ds = _registry.create_dataset(dataset)
    res = import_path_into_store(ds, path, fmt=fmt, scrub_secrets=scrub_secrets)
    res["ui_url"] = _ui_link(f"/ui/?dataset={dataset}")
    res["json_url"] = _ui_link(f"/d/{dataset}/traces.json")
    return json.dumps(res, indent=2)


@mcp.tool()
def ea_list_traces(
    dataset: str,
    outcome: str | None = None,
    axial_code: str | None = None,
    open_code_state: str | None = None,
    model: str | None = None,
    q: str | None = None,
    limit: int = 25,
) -> str:
    """List traces with optional filters for outcome, axial_code, open_code_state (coded|uncoded|no_issue), model, and full-text search q."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    res = ds.query_traces(
        outcome=outcome,
        axial_code=axial_code,
        open_code_state=open_code_state,
        model=model,
        q=q,
        limit=limit,
    )
    res["ui_url"] = _ui_link(f"/ui/?dataset={dataset}")
    return json.dumps(res, indent=2, default=str)


@mcp.tool()
def ea_get_trace(dataset: str, trace_id: str) -> str:
    """Fetch a trace with all sequential turns (1..N), tool calls, thinking, notes, open code, and axial codes."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    det = ds.get_trace_detail(trace_id)
    if not det:
        return json.dumps({"error": f"Trace not found: {trace_id}"})
    det["ui_url"] = _ui_link(f"/ui/?dataset={dataset}&trace={trace_id}")
    return json.dumps(det, indent=2, default=str)


@mcp.tool()
async def ea_add_note(
    dataset: str,
    trace_id: str,
    note_text: str,
    turn_number: int = 0,
    suggested_code: str = "",
) -> str:
    """Attach an analyst note to a trace (or specific turn) to guide Quail background open coding."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    ann = await ds.add_annotation(
        {
            "trace_id": trace_id,
            "note_text": note_text,
            "turn_number": turn_number,
            "suggested_code": suggested_code,
            "is_exemplar": True,
        }
    )
    return json.dumps(ann, indent=2)


@mcp.tool()
async def ea_delete_note(dataset: str, annotation_id: str) -> str:
    """Delete an analyst note by ID."""
    if err := _guard_chat_tool("ea_delete_note") or _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    deleted = await ds.delete_annotation(annotation_id)
    return json.dumps({"deleted": deleted, "annotation_id": annotation_id})


@mcp.tool()
async def ea_start_open_coding(
    dataset: str,
    mode: str = "uncoded_first",
    limit: int | None = None,
    dry_run: bool = False,
) -> str:
    """Run Quail open coding over traces using current analyst notes (mode: uncoded_first | refresh_all; dry_run=True shows explain cost preview)."""
    if err := _guard_dataset(dataset):
        return err
    if base := _remote_base():
        run = await _post(base, dataset, "runs", json={
            "run_type": "open_code_refresh" if mode == "refresh_all" else "open_code_uncoded",
            "limit": limit, "dry_run": dry_run, "await_completion": True,
        })
        return json.dumps(run)
    ds = _registry.get_dataset(dataset)
    run = await _local_loop().start_open_coding_run(
        ds, mode=mode, limit=limit, dry_run=dry_run, await_completion=True
    )
    return json.dumps(run, indent=2, default=str)


@mcp.tool()
def ea_list_open_codes(dataset: str) -> str:
    """List active open codes grouped by frequency."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    return json.dumps({"dataset": dataset, "open_codes": ds.list_active_open_codes()}, indent=2)


@mcp.tool()
async def ea_propose_axial_codes(dataset: str) -> str:
    """Synthesize active open codes and notes into candidate Axial Codes."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    items = await propose_axial_codes_with_agent(ds)
    return json.dumps({"dataset": dataset, "axial_codes": items}, indent=2)


@mcp.tool()
async def ea_merge_axial_codes(
    dataset: str,
    source_ids: list[str],
    target_name: str | None = None,
    target_definition: str | None = None,
) -> str:
    """Merge 2 or more Axial Codes into one and remap linked traces."""
    if err := _guard_chat_tool("ea_merge_axial_codes") or _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    merged = await ds.merge_axial_codes(
        source_ids, target_name=target_name, target_definition=target_definition
    )
    return json.dumps(merged, indent=2)


@mcp.tool()
async def ea_apply_axial_codes(dataset: str) -> str:
    """Run Quail to apply all active Axial Codes across every trace's open code + evidence span/message window."""
    if err := _guard_dataset(dataset):
        return err
    if base := _remote_base():
        return json.dumps(await _post(base, dataset, "axial-codes/apply"))
    ds = _registry.get_dataset(dataset)
    res = await _local_loop().apply_axial_codes_with_quail(ds)
    return json.dumps(res, indent=2, default=str)


@mcp.tool()
async def ea_compare_traces(dataset: str, left_trace_id: str, right_trace_id: str) -> str:
    """Compare two traces side-by-side with structural turn alignment + Quail AI.MAP semantic divergence."""
    if err := _guard_dataset(dataset):
        return err
    if base := _remote_base():
        try:
            res = await _post(
                base,
                dataset,
                "compare/divergence",
                params={"left_id": left_trace_id, "right_id": right_trace_id},
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return json.dumps({"error": "One or both trace IDs were not found"})
            raise
        cmp = res["comparisons"][0] if res.get("comparisons") else None
        div_turn = (
            cmp.get("structural_div_turn")
            if isinstance(cmp, dict) and cmp.get("structural_div_turn") is not None
            else res.get("structural_div_turn")
        )
    else:
        ds = _registry.get_dataset(dataset)
        left = ds.get_trace_detail(left_trace_id)
        right = ds.get_trace_detail(right_trace_id)
        if not left or not right:
            return json.dumps({"error": "One or both trace IDs were not found"})
        div_turn = compute_structural_divergence(left, right)
        res = await _local_loop().run_semantic_divergence(ds, left_id=left_trace_id, right_id=right_trace_id)
        cmp = res["comparisons"][0] if res["comparisons"] else None
    return json.dumps(
        {
            "left_trace_id": left_trace_id,
            "right_trace_id": right_trace_id,
            "structural_div_turn": div_turn,
            "semantic_divergence": cmp["divergence_summary"] if cmp else None,
            "ui_url": _ui_link(f"/ui/?dataset={dataset}&compare={left_trace_id},{right_trace_id}"),
        },
        indent=2,
    )


async def _emit_sql_progress(dataset: str, payload: dict[str, Any]) -> None:
    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            await client.post(
                f"{base}/api/v1/datasets/{dataset}/ui/sql-progress",
                json=payload,
            )
    except Exception:
        pass


@mcp.tool()
async def ea_run_sql(dataset: str, sql: str, dry_run: bool = False) -> str:
    """Execute DataFusion SQL or Quail AI-SQL over a dataset. Use dry_run for an explain preview."""
    if err := _guard_dataset(dataset):
        return err
    try:
        if base := _remote_base():
            result = await _post(base, dataset, "agent/sql", json={"sql": sql, "dry_run": dry_run})
        else:
            result = await execute_agent_sql(
                _registry.get_dataset(dataset), _local_executor(), _settings,
                dataset=dataset, sql=sql, dry_run=dry_run, reload_saved_connection=True,
                emit_progress=lambda payload: _emit_sql_progress(dataset, payload),
            )
        return json.dumps(result, indent=2, default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, indent=2)


@mcp.tool()
def ea_get_charts(dataset: str) -> str:
    """Return structured chart series (axial counts, model breakdown, saturation curve) and Mosaic specs."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    return json.dumps(build_charts_payload(ds), indent=2)


@mcp.tool()
def ea_show_in_ui(
    dataset: str,
    tab: str | None = None,
    trace_id: str | None = None,
    turn: int | None = None,
    compare: list[str] | None = None,
    axial_code: str | None = None,
) -> str:
    """Navigate the user's open autopsy browser tab live via SSE to a specific trace, turn, comparison, or filtered slice."""
    if err := _guard_dataset(dataset):
        return err
    payload: dict[str, Any] = {}
    if tab:
        payload["tab"] = tab
    if trace_id:
        payload["trace_id"] = trace_id
    if turn is not None:
        payload["turn"] = turn
    if compare:
        payload["compare"] = compare
    if axial_code:
        payload["axial_code"] = axial_code

    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"
    try:
        r = httpx.post(f"{base}/api/v1/datasets/{dataset}/ui/focus", json=payload, timeout=10)
        r.raise_for_status()
        return r.text
    except Exception as exc:
        return json.dumps({"pushed": False, "note": f"No live UI server reachable at {base}: {exc}", "focus": payload})


_TRACE_ANALYSIS_COLS = {
    "trace_id",
    "task_id",
    "model",
    "outcome",
    "duration_s",
    "turn_count",
    "tool_error_count",
    "open_code_state",
    "review_status",
    "open_code",
    "axial_code",
    "axial_slug",
}


@mcp.tool()
async def ea_create_chart(
    dataset: str,
    title: str,
    chart_type: str = "barX",
    x: str = "count",
    y: str = "axial_code",
    color: str | None = "outcome",
    sql: str = "",
    rows: list[dict[str, Any]] | None = None,
    description: str = "",
    pin: bool = False,
) -> str:
    """Create an interactive Mosaic chart and push it live to the UI as a draggable Dashboard card.

    Three data modes:
    1. `trace_analysis` columns (`trace_id`, `task_id`, `model`, `outcome`, `duration_s`,
       `turn_count`, `tool_error_count`, `open_code_state`, `review_status`, `open_code`,
       `axial_code`, `axial_slug`) with `x="count"` or `y="count"`.
    2. Custom DataFusion `sql` whose SELECT columns match `x`, `y`, and optional `color`.
    3. Inline `rows` (list of dicts) — ideal for charting aggregated results from a Quail AI-SQL
       query (e.g. `[{"main_issue": "tool_blocker", "outcome": "fail", "count": 14}, ...]`).

    When pin=False, the chart appears as a live draggable card ready to drop onto the Dashboard.
    """
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    uses_trace_analysis = (
        rows is None
        and (x == "count" or x in _TRACE_ANALYSIS_COLS)
        and (y == "count" or y in _TRACE_ANALYSIS_COLS)
        and (not color or color in _TRACE_ANALYSIS_COLS)
    )

    has_color_field = False
    if rows is not None:
        inline_rows = json.loads(json.dumps(rows[:500], default=str))
        if color and inline_rows and color in inline_rows[0]:
            inline_rows.sort(key=lambda r: str(r.get(color, "")))
            has_color_field = True
        mark: dict[str, Any] = {
            "mark": chart_type,
            "data": inline_rows,
            "x": x,
            "y": y,
        }
        if has_color_field and color:
            mark["fill"] = color
        elif color and color.startswith("#"):
            mark["fill"] = color
        else:
            mark["fill"] = "#c41230"
        if chart_type == "barX" and inline_rows:
            mark["sort"] = {"y": "-x"}
    elif not uses_trace_analysis and sql.strip():
        try:
            _, raw_rows = ds.execute_datafusion_sql(sql)
            inline_rows = json.loads(json.dumps(raw_rows[:500], default=str))
        except Exception:
            inline_rows = []
        if color and inline_rows and color in inline_rows[0]:
            inline_rows.sort(key=lambda r: str(r.get(color, "")))
            has_color_field = True
        mark = {
            "mark": chart_type,
            "data": inline_rows,
            "x": x,
            "y": y,
        }
        if has_color_field and color:
            mark["fill"] = color
        elif color and color.startswith("#"):
            mark["fill"] = color
        else:
            mark["fill"] = "#c41230"
    else:
        mark = {
            "mark": chart_type,
            "data": {"from": "trace_analysis"},
            "x": {"count": None} if x == "count" else x,
            "y": {"count": None} if y == "count" else y,
        }
        if color:
            mark["fill"] = color
            has_color_field = not color.startswith("#")
        if chart_type == "barX" and x == "count":
            mark["sort"] = {"y": "-x"}

    plot_entries: list[dict[str, Any]] = [mark]
    if has_color_field:
        plot_entries.append({"legend": "color"})

    spec: dict[str, Any] = {
        "plot": plot_entries,
        "width": 520,
        "height": 220,
        "marginLeft": 135 if chart_type == "barX" else 50,
    }
    if chart_type == "barY":
        spec["xScale"] = "band"
    elif chart_type == "barX":
        spec["yScale"] = "band"
    if color == "outcome":
        spec["colorDomain"] = ["fail", "pass", "unknown"]
        spec["colorRange"] = ["#c41230", "#137a45", "#8a8787"]

    preview = {"title": title, "description": description, "sql": sql, "mosaic_spec": spec}
    base = _remote_base() or f"http://{_settings.host}:{_settings.port}"

    if pin:
        saved = await ds.save_pinned_chart(title=title, sql=sql, mosaic_spec=spec, description=description)
        try:
            httpx.post(f"{base}/api/v1/datasets/{dataset}/ui/focus", json={"tab": "dashboard"}, timeout=10)
        except Exception:
            pass
        return json.dumps({"pinned": True, "chart": saved}, indent=2)

    try:
        httpx.post(
            f"{base}/api/v1/datasets/{dataset}/ui/focus",
            json={"tab": "dashboard", "preview_chart": preview},
            timeout=10,
        )
    except Exception:
        pass
    return json.dumps(
        {
            "pinned": False,
            "preview_pushed": True,
            "chart": preview,
            "hint": "Chart is now visible in the user's Dashboard preview. Ask if they want to pin it with ea_pin_chart.",
        },
        indent=2,
    )


@mcp.tool()
async def ea_pin_chart(
    dataset: str,
    title: str,
    mosaic_spec: dict[str, Any],
    sql: str = "",
    description: str = "",
) -> str:
    """Pin an interactive Mosaic chart permanently to the dataset's Dashboard tab in LanceDB."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    saved = await ds.save_pinned_chart(title=title, sql=sql, mosaic_spec=mosaic_spec, description=description)
    return json.dumps(saved, indent=2)


@mcp.tool()
def ea_list_pinned_charts(dataset: str) -> str:
    """List all charts currently pinned to the dataset's Dashboard."""
    if err := _guard_dataset(dataset):
        return err
    ds = _registry.get_dataset(dataset)
    return json.dumps({"dataset": dataset, "pinned_charts": ds.list_pinned_charts()}, indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
