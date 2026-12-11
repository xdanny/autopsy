# autopsy

`autopsy` is an interactive tool to help you find failure patterns in LLM agent traces. You read failed traces and write notes on individual turns in the UI. `autopsy` turns your notes into [Quail](https://github.com/fsdatalab/quail) queries over traces stored in [LanceDB](https://lancedb.com). Quail labels every remaining trace with open codes (i.e., short labels for single failures). `autopsy` groups open codes into axial codes (named failure categories). You can also chat with your preferred local agent harness (**Pi**, **Codex**, **Claude Code**, or custom registered plugins) in `autopsy` to query traces and create interactive [Mosaic](https://idl.uw.edu/mosaic/) charts.

![Traces table with turn sparklines, open codes, and axial code filters](assets/traces.png)

## Quickstart

You need Python 3.12+, [`uv`](https://docs.astral.sh/uv/), and Node.js 18+. Clone the repository, install dependencies, build the web viewer, and run the demo:

```bash
git clone https://github.com/ai-evals-course/autopsy.git
cd autopsy
./tools/install.sh
cd web && npm install && npm run build && cd ..
uv run --no-sync autopsy demo
```

`autopsy demo` downloads 834 paired traces from [`AgentSuite/tau2-bench-trajectories`](https://huggingface.co/datasets/AgentSuite/tau2-bench-trajectories) (278 Airline, Retail, and Telecom tasks across GPT-5, Claude 4.5 Sonnet, and Gemini 2.5 Pro). Pass `--source dtap`, `--source resolvebench`, or `--source wildclawbench` to load a different public benchmark. The demo opens the web viewer at `http://127.0.0.1:8420`.

`tools/install.sh` installs a prebuilt Rust wheel for Quail. Run `./tools/install.sh --compile` to build Quail from source.

## Workflow

1. **Read traces and write notes.** Open any failed trace in the web viewer to inspect turns, tool calls, and exit codes. Click `+ Note` beside a turn to record a failure you spot.

![Trace reader with turn-aligned notes and open code](assets/trace-reader.png)

2. **Compare paired traces.** Select two traces from the same task to inspect shared opening turns side by side. The compare view highlights the first turn where the two models diverge.

![Side-by-side compare view showing shared turns and the first divergent turn](assets/compare.png)

3. **Run open coding and axial coding.** `autopsy` compiles your notes into Quail `AI.IF`, `AI.CLASSIFY`, and `AI.MAP` queries over 4-turn windows and hides grader labels (pass or fail) from the LLM. Review the generated open codes, group open codes into axial codes, and filter traces by axial code, model, or turn count.

![Axial codes table and cross-filtered charts](assets/axial-codes.png)

4. **Build charts with your local agent harness.** Pick **Pi**, **Codex**, or **Claude Code** (and a model) in the **Dashboard** tab to inspect traces, run SQL/Quail queries, and generate interactive [Mosaic](https://idl.uw.edu/mosaic/) charts. Drag chart cards onto the dashboard to pin and reorder charts.

![Dashboard tab with agent chat and pinned Mosaic charts](assets/dashboard.png)

## Import Your Own Traces

`autopsy` imports files, folders, and `.zip` archives from Claude Code (`~/.claude/projects/`), Codex CLI (`~/.codex/sessions/`), Cursor (`~/.cursor/`), OpenTelemetry (OTLP JSON), Langfuse, Braintrust, and generic JSONL. Upload files with **Upload traces** in the web viewer, or import files from the command line:

```bash
uv run --no-sync autopsy import ~/.claude/projects/my-project/ --dataset my-traces
uv run --no-sync autopsy serve
```

## Connect a Quail GPU

Trace browsing, notes, SQL queries, and charts run locally on CPU. Quail AI-SQL queries (`AI.MAP`, `AI.CLASSIFY`, and `AI.IF`) require a CUDA GPU (H100, B200, RTX PRO 6000, or L40S). `autopsy` detects a local GPU automatically or connects to a remote GPU worker through `--quail-endpoint`.

### Modal H100 Worker

Click **Connect Quail GPU** in the web viewer to deploy `modal_worker/app.py` on a Modal H100 (`qwen4-35b-a3b-fp8`). The GPU worker scales to zero (shuts down) after 15 minutes of idle time. Deploy the GPU worker from the command line instead:

```bash
modal deploy modal_worker/app.py
AUTOPSY_QUAIL_SERVER_TOKEN=<token> \
  uv run --no-sync autopsy serve --quail-endpoint https://<workspace>--autopsy-gpu-quailworker-web.modal.run
```

### Self-Hosted GPU Machine

Install and start `quail-server` from [`fsdatalab/quail`](https://github.com/fsdatalab/quail) on your GPU machine:

```bash
git clone https://github.com/fsdatalab/quail.git
cd quail && tools/build.sh
uv run --no-sync quail-server --model qwen4-35b-a3b-fp8 --device h100-sxm --listen 127.0.0.1:50051
```

Forward port `50051` to your laptop over SSH or Tailscale. Point `autopsy` at the forwarded port:

```bash
uv run --no-sync autopsy serve --quail-endpoint grpc://127.0.0.1:50051 --model qwen4-35b-a3b-fp8
```

## Local Agent Harnesses (No Claude Lock-In)

`autopsy` ships a pluggable `BaseAgentHarness` interface (`autopsy.agents`) with built-in adapters for **Pi** (`pi`), **Codex** (`codex`), and **Claude Code** (`claude`). When `AUTOPSY_AGENT_HARNESS=auto` (default), `autopsy` selects the first installed harness in `pi -> codex -> claude` order and lets you switch harnesses or models directly in the **Dashboard** chat header.

Override defaults from the CLI or environment:

```bash
uv run --no-sync autopsy serve --agent-harness pi --agent-model google-ai-ultra/gemini-4-neon
uv run --no-sync autopsy serve --agent-harness codex --agent-model gpt-5.4 --agent-thinking high
uv run --no-sync autopsy serve --agent-harness claude
```

All browser-connected harnesses share the FastAPI server's live Quail/Splash executor via `autopsy-mcp` (`POST /api/v1/datasets/{dataset}/agent/sql`) in single-worker `autopsy serve` (the CLI default), so running `ea_run_sql` from Pi, Codex, or Claude never spawns duplicate local GPU/Splash workers. Multi-worker ASGI deployments run per-worker executors and event buses.

To register a custom harness, subclass `BaseAgentHarness` (`autopsy.agents.base`) and register it on `AgentHarnessRegistry` (or expose a Python entry point under `autopsy.agent_harnesses` and set `AUTOPSY_AGENT_ENTRY_POINTS=true`).

### Terminal / Standalone MCP & Claude Code Plugin

Connect any terminal MCP client directly via `uv run --no-sync autopsy mcp` (with `AUTOPSY_URL=http://127.0.0.1:8420` to drive the live browser UI), or launch Claude Code with the repository plugin:

```bash
claude --plugin-dir /path/to/autopsy
```

Any connected MCP agent shares the local LanceDB database and pushes live charts or trace views into open web viewer tabs.

## Export Data

Every dataset view exposes `.json`, `.csv`, `.jsonl`, and `.parquet` URLs (inspired by [Datasette](https://datasette.io)):

- `/d.json` — datasets
- `/d/{dataset}/traces.json?outcome=fail` — filtered traces
- `/d/{dataset}/traces/{trace_id}.json` — turns, spans, notes, open code, and axial codes
- `/d/{dataset}/compare/{left_id}/{right_id}.json` — paired trace diff
- `/d/{dataset}/axial-codes.json`, `/d/{dataset}/open-codes.json`, `/d/{dataset}/charts.json`, `/d/{dataset}/sql.json?sql=...`
