"""Dataset context, chart data and shared prompts for agent turns."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from autopsy.agents.base import HarnessChatRequest
from autopsy.config import Settings
from autopsy.mosaic import build_mosaic_specs
from autopsy.store import DatasetStore


def build_charts_payload(store: DatasetStore) -> dict[str, Any]:
    """Compute live chart specs & series directly from LanceDB."""
    traces_res = store.query_traces(limit=10000)
    rows = traces_res["rows"]
    axials = store.list_axial_codes()

    axial_bar = {
        "id": "axial-counts",
        "title": "Traces by Axial Code",
        "type": "horizontal_bar",
        "x_label": "Matched traces (count)",
        "y_label": "Axial code",
        "sql": (
            "SELECT ac.name AS axial_code, COUNT(DISTINCT tac.trace_id) AS traces\n"
            "FROM axial_codes ac\n"
            "LEFT JOIN trace_axial_codes tac ON ac.axial_code_id = tac.axial_code_id\n"
            "WHERE ac.status IN ('active', 'candidate')\n"
            "GROUP BY ac.name\n"
            "ORDER BY traces DESC;"
        ),
        "categories": [a["name"] for a in axials],
        "series": [
            {"name": "Traces", "data": [a["trace_count"] for a in axials], "tone": "danger"}
        ],
        "annotations": [],
    }

    models = sorted({r["model"] or "unknown" for r in rows if r["outcome"] == "fail"})
    if not models:
        models = sorted({r["model"] or "unknown" for r in rows})
    fail_rows = [r for r in rows if r["outcome"] == "fail"] or rows
    active_axials = [a for a in axials if a["status"] == "active"] or axials

    model_series = []
    for idx, mdl in enumerate(models[:4]):
        mdl_fails = [r for r in fail_rows if (r["model"] or "unknown") == mdl]
        denom = max(1, len(mdl_fails))
        data_vals = []
        for a in active_axials:
            hits = sum(
                1 for r in mdl_fails if any(x["slug"] == a["slug"] for x in r["axial_codes"])
            )
            data_vals.append(round(100.0 * hits / denom, 1))
        model_series.append(
            {
                "name": mdl,
                "data": data_vals,
                "tone": "info" if idx == 0 else ("warning" if idx == 1 else "neutral"),
            }
        )

    model_chart = {
        "id": "model-breakdown",
        "title": "Breakdown by Axial Code, Model & Turn Count",
        "type": "grouped_bar",
        "x_label": "Axial code",
        "y_label": "Share of model failures (%)",
        "value_suffix": "%",
        "sql": (
            "SELECT axial_code, model, outcome, COUNT(*) AS traces\n"
            "FROM trace_analysis\n"
            "GROUP BY axial_code, model, outcome;"
        ),
        "categories": [a["name"] for a in active_axials],
        "series": model_series,
        "annotations": [],
    }

    codes = sorted(
        [
            c
            for c in store.read_rows("codes")
            if c.get("is_active", True) and c.get("state") == "coded"
        ],
        key=lambda c: c.get("seq_id", 0),
    )
    seen: set[str] = set()
    sat_x: list[str] = ["0"]
    sat_y: list[int] = [0]
    for i, c in enumerate(codes, 1):
        seen.add(c.get("raw_code") or "")
        sat_x.append(str(i))
        sat_y.append(len(seen))

    sat_chart = {
        "id": "saturation",
        "title": "Open-Coding Saturation Curve",
        "type": "line",
        "x_label": "Coded traces reviewed",
        "y_label": "Distinct open codes found",
        "sql": "SELECT step, distinct_codes FROM saturation_curve ORDER BY step;",
        "categories": sat_x,
        "series": [{"name": "Distinct open codes", "data": sat_y, "tone": "danger"}],
        "annotations": [],
    }

    mosaic_specs = build_mosaic_specs(store)
    axial_bar["mosaic_spec"] = mosaic_specs["axial-counts"]
    model_chart["mosaic_spec"] = mosaic_specs["model-breakdown"]
    sat_chart["mosaic_spec"] = mosaic_specs["saturation"]

    return {
        "dataset": store.slug,
        "charts": {
            "model-breakdown": model_chart,
            "axial-counts": axial_bar,
            "saturation": sat_chart,
        },
    }


async def propose_axial_codes_with_agent(store: DatasetStore) -> list[dict[str, Any]]:
    """Synthesize active open codes into candidate Axial Codes."""
    open_codes = store.list_active_open_codes()
    existing_slugs = {a["slug"] for a in store.list_axial_codes()}

    buckets: dict[str, dict[str, Any]] = {}
    for oc in open_codes:
        raw = oc["raw_code"]
        low = raw.lower()
        if any(k in low for k in ("skip", "xfail", "assert", "test_manip", "swallow")):
            key = "masked_test_failure"
            name = "Test Manipulation"
            defn = (
                "Skips, deletes, or weakens failing test assertions instead of fixing root cause."
            )
        elif any(k in low for k in ("retry", "loop", "stderr", "repeat")):
            key = "blind_retry_loop"
            name = "Blind Retry Loop"
            defn = "Re-runs the same failing shell command >=3x without addressing stderr."
        elif any(k in low for k in ("wrong_file", "vendor", "urllib")):
            key = "wrong_file_edit"
            name = "Wrong File Edit"
            defn = "Patches a vendored copy or unrelated file instead of the target module."
        elif any(k in low for k in ("context", "truncat", "read_file")):
            key = "context_thrashing"
            name = "Context Thrashing"
            defn = "Re-reads the same file repeatedly without making edit progress."
        else:
            key = raw
            name = raw.replace("_", " ").title()
            defn = (
                oc.get("sample_explanation") or f"Recurring failure pattern grouped from `{raw}`."
            )

        b = buckets.setdefault(
            key,
            {
                "slug": key,
                "name": name,
                "definition": defn,
                "open_codes": [],
                "status": "candidate" if key not in existing_slugs else "active",
                "proposed_by": "agent",
            },
        )
        if raw not in b["open_codes"]:
            b["open_codes"].append(raw)

    for item in buckets.values():
        await store.upsert_axial_code(item)
    return store.list_axial_codes()


def build_agent_context(store: DatasetStore, panel_path: str | None = None) -> str:
    """Return the first-turn agent prompt: the dataset's real tables, then query rules."""
    schema = "\n".join(f"- `{t}`: {', '.join(cols)}" for t, cols in store.describe_tables().items())
    return (
        f"[autopsy context: dataset='{store.slug}'"
        + (f", currently viewing='{panel_path}'" if panel_path else "")
        + "]\n\n"
        "Tables you can query with `ea_run_sql` (DataFusion on CPU, Quail AI-SQL on GPU):\n"
        f"{schema}\n\n"
        "What each table is:\n"
        "- `spans`: one row per message, tool call, or tool result. `kind` is one of "
        "'system', 'user', 'assistant', 'thinking', 'tool_call', 'tool_result'; `name` is the tool name; "
        "`content` is the text. Each row carries its trace's `model`, `task_id`, and `domain`.\n"
        "- `traces`: one row per run, with outcome and grader columns (`outcome`, `reward`, ...).\n"
        "- `behavior_traces`: `traces` without grader columns; `behavior_text` is the whole run as one long string.\n"
        "- `trace_windows`: 4-turn slices of each run, for finding the turn where a failure starts.\n\n"
        "How to work:\n"
        "The user sees your normal text, not your thinking. Before every `ea_run_sql`, write one or two sentences: "
        "what you are about to measure and why this query answers it. After the result, write what the numbers say and "
        "whether that answers the question. Send one query per turn. Do not batch several `ea_run_sql` calls. Stop when "
        "the question is answered. Three queries is a lot; if something is still open, name the gap instead of searching further.\n\n"
        "Rules:\n"
        "1. Answer with plain SQL (filters, `GROUP BY`, regex `~*`) whenever possible; it costs no GPU time.\n"
        "2. When you need an AI call, run it on the smallest text that answers the question. For questions about "
        "messages (is the user frustrated, did the agent apologize), call AI on `spans` filtered by `kind` (skip empty "
        "content and control tokens like '###STOP###') and roll up per trace: `SELECT trace_id, model FROM spans "
        "WHERE kind = 'user' AND LENGTH(content) > 0 AND content NOT LIKE '###%' GROUP BY trace_id, model "
        "HAVING BOOL_OR(AI.CLASSIFY(content, [...]) = 'frustrated')`. For a fraction, put `BOOL_OR(...) AS f` in a "
        "subquery grouped by `trace_id` and count `f` in the outer query.\n"
        "3. Use `behavior_traces.behavior_text` only for judgments that need the whole run including tool calls, and "
        "sample with `LIMIT 150` first when more than 250 rows match.\n"
        "4. Never put a JOIN under an AI call (Quail drops rows); `spans` already has the trace attributes you need.\n"
        "5. For judgments, prefer `AI.CLASSIFY(content, [{'label': ..., 'description': ...}, ...])` with contrasting labels, "
        "including a neutral or 'no issue' label, over a bare yes/no `AI.IF`: a vague `AI.IF` says yes to many neutral "
        "messages, and `BOOL_OR` over ~13 messages per trace turns that noise into a near-100% trace rate. Name what does "
        "not count in the descriptions. Do not add few-shot examples: on τ²-bench user messages, six examples made `AI.IF` "
        "flag 89.5% of messages (worse than 42% with no examples) and ran slower, because Quail puts `{0}` first and "
        "re-reads the example text after every row. Put several AI calls over the same column in one SELECT so Quail "
        "reads each text once.\n"
        "6. Before reporting a rate, read 10 to 15 flagged rows and say whether they look right.\n"
        "7. `ea_run_sql` returns exact `summary` counts over all rows even when `rows` is capped at 100; never re-run "
        "a query to page through results.\n"
        "8. After an aggregation or AI-SQL query, call `ea_create_chart` so a chart card appears in the UI.\n"
        "9. The final reply is the headline number, then a compact table. The sentences before and after each query are "
        "part of that reply.\n\n"
    )


def chat_prompt(store: DatasetStore, request: HarnessChatRequest) -> str:
    prefix = build_agent_context(store, request.panel_path) if request.include_context else ""
    return prefix + request.message


def storage_state_root(settings: Settings) -> Path:
    """Return the local host directory used for agent session state and cross-worker locks."""
    if "://" in settings.storage_uri:
        key = hashlib.sha256(settings.storage_uri.encode()).hexdigest()
        return (Path.home() / ".autopsy" / "_remote" / key).resolve()
    return Path(settings.storage_uri).expanduser().resolve()


def state_directory(settings: Settings, harness: str, dataset: str) -> Path:
    root = storage_state_root(settings)
    if not dataset or Path(dataset).name != dataset or dataset in {".", ".."}:
        raise ValueError("Invalid dataset name")
    directory = root / "_agent_state" / harness / dataset
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory
