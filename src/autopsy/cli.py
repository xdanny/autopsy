"""CLI entrypoint (`autopsy serve`, `autopsy import`, `autopsy demo`, `autopsy mcp`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from autopsy.config import (
    LOCAL_APPLE_BACKENDS,
    LOCAL_OMLX_DEFAULT_DEVICE,
    LOCAL_OMLX_DEFAULT_MODEL,
    get_settings,
)
from autopsy.demo_data import seed_demo_dataset
from autopsy.importers import import_path_into_store
from autopsy.server import create_app
from autopsy.store import StoreRegistry

app = typer.Typer(name="autopsy", help="Command-line tool and local web viewer for finding failure patterns in LLM and agent traces.")
console = Console()


def _apply_quail_cli_options(
    cfg,
    *,
    storage: Optional[str],
    quail_endpoint: Optional[str],
    backend: Optional[str],
    omlx_url: Optional[str],
    model: Optional[str],
    device: Optional[str],
    splash_max_concurrent: Optional[int] = None,
) -> None:
    if storage:
        cfg.storage_uri = storage
        cfg.model_fields_set.add("storage_uri")
    if quail_endpoint:
        cfg.quail_endpoint = quail_endpoint
        cfg.model_fields_set.add("quail_endpoint")
    if omlx_url:
        cfg.omlx_base_url = omlx_url
        cfg.model_fields_set.add("omlx_base_url")
    if splash_max_concurrent is not None:
        cfg.splash_max_concurrent = splash_max_concurrent
        cfg.model_fields_set.add("splash_max_concurrent")
    if backend:
        cfg.quail_backend = backend.strip()
        cfg.model_fields_set.add("quail_backend")
        if cfg.quail_backend != "quail" and not quail_endpoint:
            cfg.quail_endpoint = None
    is_local_apple = cfg.quail_backend in LOCAL_APPLE_BACKENDS
    if model:
        cfg.quail_model = model
        cfg.model_fields_set.add("quail_model")
    elif is_local_apple and cfg.quail_model == "qwen4-35b-a3b-fp8":
        cfg.quail_model = LOCAL_OMLX_DEFAULT_MODEL
    if device:
        cfg.quail_device = device
        cfg.model_fields_set.add("quail_device")
    elif is_local_apple and cfg.quail_device == "h100-sxm":
        cfg.quail_device = LOCAL_OMLX_DEFAULT_DEVICE


def _apply_agent_cli_options(
    cfg,
    *,
    agent_harness: Optional[str] = None,
    agent_model: Optional[str] = None,
    agent_thinking: Optional[str] = None,
) -> None:
    if agent_harness:
        cfg.agent_harness = agent_harness.strip()
        cfg.model_fields_set.add("agent_harness")
    if agent_model:
        cfg.agent_model = agent_model.strip()
        cfg.model_fields_set.add("agent_model")
    if agent_thinking:
        cfg.agent_thinking = agent_thinking.strip()
        cfg.model_fields_set.add("agent_thinking")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8420, help="Bind port"),
    storage: Optional[str] = typer.Option(None, help="LanceDB storage root (local path or s3://...)"),
    quail_endpoint: Optional[str] = typer.Option(None, help="Remote/Modal quail-server gRPC or HTTP endpoint"),
    backend: Optional[str] = typer.Option(None, help="Local Quail backend ('splash' direct native, 'omlx' local server, or 'quail' CUDA)"),
    omlx_url: Optional[str] = typer.Option(None, help="Local oMLX server URL (default http://127.0.0.1:8000)"),
    splash_max_concurrent: Optional[int] = typer.Option(None, min=1, max=8, help="Concurrent lanes for direct Splash native backend (1..8)"),
    model: Optional[str] = typer.Option(None, help="Quail model name (default: qwen4-35b-oq6e-mtp for splash/omlx, qwen4-35b-a3b-fp8 for quail)"),
    device: Optional[str] = typer.Option(None, help="Quail device spec (default: apple-m5-pro-64gb for splash/omlx, h100-sxm for quail)"),
    agent_harness: Optional[str] = typer.Option(
        None,
        help="Default agent chat harness ('auto', 'pi-acp', 'pi', 'opencode', 'gemini', 'codex-acp', 'claude-acp', custom AUTOPSY_ACP_HARNESSES, or plugin ID)",
    ),
    agent_model: Optional[str] = typer.Option(None, help="Default model passed to the selected agent harness"),
    agent_thinking: Optional[str] = typer.Option(None, help="Default thinking/reasoning effort for the agent harness (e.g. low, medium, high)"),
) -> None:
    """Start the autopsy web UI and Datasette-style API server."""
    cfg = get_settings()
    cfg.host = host
    cfg.port = port
    _apply_quail_cli_options(
        cfg,
        storage=storage,
        quail_endpoint=quail_endpoint,
        backend=backend,
        omlx_url=omlx_url,
        model=model,
        device=device,
        splash_max_concurrent=splash_max_concurrent,
    )
    _apply_agent_cli_options(
        cfg,
        agent_harness=agent_harness,
        agent_model=agent_model,
        agent_thinking=agent_thinking,
    )

    console.print(f"[bold red]autopsy[/bold red] serving on http://{host}:{port}")
    console.print(f"  LanceDB storage : {cfg.storage_uri}")
    exec_label = (
        cfg.quail_endpoint
        or (f"local Quail ({cfg.quail_backend})" if cfg.quail_backend != "quail" else "local GPU auto-detect (set --backend splash, --backend omlx, or --quail-endpoint)")
    )
    console.print(f"  Quail execution : {exec_label} ({cfg.quail_model} on {cfg.quail_device})")
    agent_label = cfg.agent_harness + (f" ({cfg.agent_model})" if cfg.agent_model else "")
    console.print(f"  Agent harness   : {agent_label}")

    fastapi_app = create_app(cfg)
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command("import")
def import_cmd(
    path: Path = typer.Argument(..., help="File or directory of dumped traces (JSONL, OTLP, Claude Code, Langfuse, Braintrust)"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Target dataset slug"),
    fmt: str = typer.Option("auto", "--format", "-f", help="Format: auto|claude_code|otlp|langfuse|braintrust|jsonl"),
    storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
    no_scrub: bool = typer.Option(False, "--no-scrub", help="Disable secret redaction on import"),
) -> None:
    """Batch-import dumped trace files into a LanceDB dataset."""
    cfg = get_settings()
    if storage:
        cfg.storage_uri = storage
    reg = StoreRegistry(cfg.storage_uri)
    ds = reg.create_dataset(dataset)
    res = import_path_into_store(ds, path, fmt=fmt, scrub_secrets=not no_scrub)
    console.print(f"Imported into [bold]{dataset}[/bold]: {res}")


@app.command()
def demo(
    dataset: str = typer.Option("tau2bench", help="Demo dataset slug"),
    source: str = typer.Option(
        "tau2bench",
        help="Demo source: 'tau2bench' (τ²-bench Airline/Retail/Telecom), 'taubench' (τ-bench v1), 'dtap', 'resolvebench', or 'wildclawbench'",
    ),
    runs: str = typer.Option(
        "gpt-5,claude-4.5-sonnet-thinking-off,gemini-2.5-pro-thinking-on",
        help="Comma-separated models/runs (or 'all')",
    ),
    tasks: int = typer.Option(0, help="Max tasks per domain (0 = all shared tasks)"),
    offline_synthetic: bool = typer.Option(False, help="Seed offline synthetic traces instead of downloading from HF"),
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8420, help="Bind port"),
    storage: Optional[str] = typer.Option(None, help="LanceDB storage root"),
    quail_endpoint: Optional[str] = typer.Option(
        None,
        help="Real Quail GPU endpoint: grpc://127.0.0.1:50051 (quail-server) or https://...modal.run (Modal H100)",
    ),
    backend: Optional[str] = typer.Option(
        None,
        help="Local Quail backend ('splash' direct native, 'omlx' local server, or 'quail' CUDA)",
    ),
    omlx_url: Optional[str] = typer.Option(
        None,
        help="Local oMLX server URL (default http://127.0.0.1:8000)",
    ),
    splash_max_concurrent: Optional[int] = typer.Option(
        None,
        min=1,
        max=8,
        help="Concurrent lanes for direct Splash native backend (1..8)",
    ),
    model: Optional[str] = typer.Option(None, help="Quail model name"),
    device: Optional[str] = typer.Option(None, help="Quail device spec"),
    agent_harness: Optional[str] = typer.Option(
        None,
        help="Default agent chat harness ('auto', 'pi-acp', 'pi', 'opencode', 'gemini', 'codex-acp', 'claude-acp', custom AUTOPSY_ACP_HARNESSES, or plugin ID)",
    ),
    agent_model: Optional[str] = typer.Option(None, help="Default model passed to the selected agent harness"),
    agent_thinking: Optional[str] = typer.Option(None, help="Default thinking/reasoning effort for the agent harness"),
    seed_only: bool = typer.Option(False, help="Import demo data and exit without starting server"),
) -> None:
    """Load real multi-domain customer-service agent trajectories (τ²-bench) and launch autopsy."""
    cfg = get_settings()
    _apply_quail_cli_options(
        cfg,
        storage=storage,
        quail_endpoint=quail_endpoint,
        backend=backend,
        omlx_url=omlx_url,
        model=model,
        device=device,
        splash_max_concurrent=splash_max_concurrent,
    )
    _apply_agent_cli_options(
        cfg,
        agent_harness=agent_harness,
        agent_model=agent_model,
        agent_thinking=agent_thinking,
    )
    reg = StoreRegistry(cfg.storage_uri)
    ds = reg.create_dataset(dataset)
    src = source.strip().lower()
    if offline_synthetic:
        res = asyncio.run(seed_demo_dataset(ds))
        console.print(f"Seeded offline demo dataset [bold]{dataset}[/bold]: {res['imported_traces']} traces, {res['imported_spans']} spans.")
    elif src in ("tau2bench", "tau2-bench", "tau2", "taubench", "tau-bench", "tau"):
        from autopsy.taubench import DEFAULT_MODELS, MODEL_DISPLAY_NAMES, import_taubench

        bench = "tau-bench" if src in ("taubench", "tau-bench", "tau") else "tau2-bench"
        chosen_models = (
            list(MODEL_DISPLAY_NAMES.keys())
            if runs.strip().lower() == "all"
            else ([r.strip() for r in runs.split(",") if r.strip()] if runs.strip() else DEFAULT_MODELS)
        )
        console.print(
            f"Downloading real multi-turn agent trajectories from [bold]AgentSuite/{bench}-trajectories[/bold] "
            f"({len(chosen_models)} models: {', '.join(chosen_models)})…"
        )
        res = asyncio.run(
            import_taubench(
                ds,
                models=chosen_models,
                benchmark=bench,
                max_tasks_per_domain=tasks if tasks > 0 else None,
            )
        )
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces "
            f"({res['shared_tasks']} shared tasks), {res['imported_spans']} spans "
            f"(skipped {res['skipped_duplicates']} duplicates)."
        )
    elif src == "dtap":
        from autopsy.dtap import DEFAULT_MODELS, MODEL_DISPLAY_NAMES, import_dtap

        chosen_models = (
            list(MODEL_DISPLAY_NAMES.keys())
            if runs.strip().lower() == "all"
            else (
                [r.strip() for r in runs.split(",") if r.strip() in MODEL_DISPLAY_NAMES]
                or DEFAULT_MODELS
            )
        )
        console.print(
            f"Downloading real red-teaming & safety trajectories from [bold]AI-Secure/DTap-Bench-Agent-Trajectories[/bold] "
            f"({len(chosen_models)} models across Finance, Medical, Legal, Workflow, CRM)…"
        )
        res = asyncio.run(import_dtap(ds, models=chosen_models))
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces, "
            f"{res['imported_spans']} spans (skipped {res['skipped_duplicates']} duplicates)."
        )
    elif src == "wildclawbench":
        from autopsy.wildclaw import AVAILABLE_RUNS, DEFAULT_RUNS, import_wildclawbench

        chosen = (
            AVAILABLE_RUNS
            if runs.strip().lower() == "all"
            else ([r.strip() for r in runs.split(",") if r.strip()] if "openclaw-" in runs else DEFAULT_RUNS)
        )
        max_t = tasks if tasks > 0 else 100
        console.print(
            f"Downloading real trajectories from [bold]internlm/WildClawBench-Trajectories[/bold] "
            f"({len(chosen)} models × {max_t} tasks)…"
        )
        res = asyncio.run(import_wildclawbench(ds, runs=chosen, max_tasks_per_run=max_t))
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces, "
            f"{res['imported_spans']} spans (skipped {res['skipped_duplicates']} duplicates)."
        )
    else:
        from autopsy.resolvebench import MODEL_DISPLAY_NAMES, import_resolvebench

        chosen_models = (
            list(MODEL_DISPLAY_NAMES.keys())
            if runs.strip().lower() == "all"
            else ([r.strip() for r in runs.split(",") if r.strip() in MODEL_DISPLAY_NAMES] or list(MODEL_DISPLAY_NAMES.keys()))
        )
        max_t = tasks if tasks > 0 else 100
        console.print(
            f"Downloading real customer-support trajectories from [bold]Hubble42/ResolveBench[/bold] "
            f"({len(chosen_models)} models × {max_t} tasks)…"
        )
        res = asyncio.run(import_resolvebench(ds, models=chosen_models, trials=[1], max_tasks=max_t))
        console.print(
            f"Imported into [bold]{dataset}[/bold]: {res['imported_traces']} traces, "
            f"{res['imported_spans']} spans (skipped {res['skipped_duplicates']} duplicates)."
        )
    if not seed_only:
        serve(
            host=host,
            port=port,
            storage=cfg.storage_uri,
            quail_endpoint=cfg.quail_endpoint,
            backend=cfg.quail_backend,
            omlx_url=cfg.omlx_base_url,
            splash_max_concurrent=cfg.splash_max_concurrent,
            model=cfg.quail_model,
            device=cfg.quail_device,
            agent_harness=agent_harness,
            agent_model=agent_model,
            agent_thinking=agent_thinking,
        )


@app.command("datasets")
def list_datasets_cmd(storage: Optional[str] = typer.Option(None, help="LanceDB storage root")) -> None:
    """List LanceDB datasets in the storage root."""
    cfg = get_settings()
    if storage:
        cfg.storage_uri = storage
    reg = StoreRegistry(cfg.storage_uri)
    tbl = Table(title="autopsy Datasets")
    tbl.add_column("Dataset")
    tbl.add_column("Traces", justify="right")
    tbl.add_column("Notes", justify="right")
    tbl.add_column("Axial Codes", justify="right")
    for item in reg.list_datasets():
        tbl.add_row(item["slug"], str(item["trace_count"]), str(item["note_count"]), str(item["axial_code_count"]))
    console.print(tbl)


@app.command("push")
def push_cmd(
    path: Path = typer.Argument(..., help="Local file or folder (~/.claude/projects/..., ~/.codex/sessions/..., ~/.cursor/..., ~/.gemini/antigravity/...)"),
    url: str = typer.Option(..., "--url", "-u", help="Target autopsy app URL (e.g. https://...modal.run)"),
    dataset: str = typer.Option(..., "--dataset", "-d", help="Target dataset slug"),
    no_scrub: bool = typer.Option(False, "--no-scrub", help="Disable secret redaction"),
) -> None:
    """Package local agent trace files/folders and upload them to a live autopsy web app."""
    import io
    import zipfile

    import httpx

    p = path.expanduser()
    if not p.exists():
        console.print(f"[red]Path not found:[/red] {p}")
        raise typer.Exit(code=1)

    endpoint = f"{url.rstrip('/')}/api/v1/datasets/{dataset}/import?scrub_secrets={str(not no_scrub).lower()}"
    if p.is_dir():
        buf = io.BytesIO()
        count = 0
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".txt"):
                    zf.write(f, arcname=str(f.relative_to(p)))
                    count += 1
        if count == 0:
            console.print("[yellow]No .jsonl/.json/.txt trace files found.[/yellow]")
            raise typer.Exit(code=1)
        resp = httpx.post(endpoint, files={"files": (f"{p.name}.zip", buf.getvalue(), "application/zip")}, timeout=120)
    else:
        resp = httpx.post(endpoint, files={"files": (p.name, p.read_bytes())}, timeout=120)

    resp.raise_for_status()
    console.print(f"Uploaded to [bold]{dataset}[/bold] at {url}: {resp.json()}")


@app.command()
def mcp() -> None:
    """Run the autopsy MCP server over stdio (used by Pi, Codex, Claude Code, and other MCP clients)."""
    from autopsy.mcp_server import main as mcp_main

    mcp_main()


if __name__ == "__main__":
    app()
