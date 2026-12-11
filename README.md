# autopsy-mlx

`autopsy-mlx` finds failure patterns in LLM agent traces locally on Apple Silicon Macs using MLX open models (`Qwen/Qwen4-35B-A3B`) through [`quail-mlx`](https://github.com/xdanny/quail-mlx) (Splash 1.8.0 native or oMLX) and [LanceDB](https://lancedb.com) — at `$0` cloud GPU cost.

![Live terminal demo running Quail + Autopsy on local Qwen4 MLX via Splash 1.8.0](assets/demo-splash-mlx.gif)

## Quickstart (Apple Silicon Mac · MLX)

Requires an Apple Silicon Mac with enough unified memory for your model (examples below use `apple-m5-pro-64gb` with a 64 GB Mac and Qwen4-35B oQ6e; adjust `QUAIL_SPLASH_MAX_MEMORY` or use a smaller 4-bit checkpoint on smaller Macs), Python 3.12, [`uv`](https://docs.astral.sh/uv/), Node.js 18+, and Splash 1.8.0 (or oMLX).

1. Download the tested MLX checkpoint [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) (quantized from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)), its `tokenizer-compat/*` files, and Splash 1.8.0's native draft [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) into `~/.omlx/` (exact `hf download` commands are in [docs/apple-silicon-mlx.md](docs/apple-silicon-mlx.md); review and enable **Trust Remote Code** if loading in oMLX).
2. Install, build the viewer, and launch on `tau2-bench`:

```bash
git clone https://github.com/xdanny/autopsy-mlx.git
cd autopsy-mlx
./tools/install.sh
cd web && npm install && npm run build && cd ..

# Stop/unload oMLX first if your Mac can hold only one resident Qwen4 instance
.venv/bin/autopsy demo --dataset tau2bench --source tau2bench \
  --backend splash --splash-max-concurrent 4 \
  --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

This loads 834 paired traces from [`AgentSuite/tau2-bench-trajectories`](https://huggingface.co/datasets/AgentSuite/tau2-bench-trajectories) and opens `http://127.0.0.1:8420`.

To reuse an already-running **oMLX** server instead of direct Splash, run `omlx serve --base-path ~/.omlx --headless` in a separate terminal (if not already running), then start Autopsy:

```bash
.venv/bin/autopsy serve --backend omlx --omlx-url http://127.0.0.1:8000 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

See [docs/apple-silicon-mlx.md](docs/apple-silicon-mlx.md) for KV/activation/cached-state precision settings (`nvfp4` vs `bf16` + `exact`), custom checkpoints, and 24-window `tau2-bench` benchmarks.

![Traces table with turn sparklines, open codes, and axial code filters](assets/traces.png)

## Workflow

1. **Read traces and write notes.** Open any failed trace in the web viewer to inspect turns, tool calls, and exit codes. Click `+ Note` beside a turn to record a failure you spot.

![Trace reader with turn-aligned notes and open code](assets/trace-reader.png)

2. **Compare paired traces.** Select two traces from the same task to inspect shared opening turns side by side. The compare view highlights the first turn where the two models diverge.

![Side-by-side compare view showing shared turns and the first divergent turn](assets/compare.png)

3. **Run open coding and axial coding.** `autopsy` compiles your notes into Quail `AI.IF`, `AI.CLASSIFY`, and `AI.MAP` queries over 4-turn windows and hides grader labels (pass or fail) from the LLM. Review the generated open codes, group open codes into axial codes, and filter traces by axial code, model, or turn count.

![Axial codes table and cross-filtered charts](assets/axial-codes.png)

4. **Build charts with Claude Code.** Ask Claude Code to create interactive [Mosaic](https://idl.uw.edu/mosaic/) charts in the **Dashboard** tab. Drag chart cards onto the dashboard to pin and reorder charts.

![Dashboard tab with agent chat and pinned Mosaic charts](assets/dashboard.png)

## Import Your Own Traces

`autopsy` imports files, folders, and `.zip` archives from Claude Code (`~/.claude/projects/`), Codex CLI (`~/.codex/sessions/`), Cursor (`~/.cursor/`), OpenTelemetry (OTLP JSON), Langfuse, Braintrust, and generic JSONL. Upload files with **Upload traces** in the web viewer, or import files from the command line:

```bash
uv run --no-sync autopsy import ~/.claude/projects/my-project/ --dataset my-traces
uv run --no-sync autopsy serve
```

## Connect a Quail Engine

Trace browsing, notes, standard SQL queries, and charts run locally on CPU. Quail AI-SQL (`AI.IF`, `AI.CLASSIFY`, `AI.EXTRACT`, `AI.MAP`) runs either **locally on Apple Silicon MLX** (recommended on Mac) or on a remote CUDA GPU.

### Local Apple Silicon MLX (Splash Native or oMLX)

Open **Connect Quail GPU** in the web viewer to switch between **Direct Splash Native** (`1–8` lanes) and **Local oMLX HTTP**, or start from the CLI:

```bash
.venv/bin/autopsy serve --backend splash --splash-max-concurrent 4 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb

# Tighter cold-vs-warm logit consistency on Qwen4 (bf16 KV + exact fp32 cached GDN states):
QUAIL_SPLASH_KV_FORMAT=bf16 QUAIL_SPLASH_CACHED_STATES=exact \
  .venv/bin/autopsy serve --backend splash --splash-max-concurrent 4 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

Details on base models, KV precision (`nvfp4` is Qwen4-35B-A3B-only), and benchmarks: [docs/apple-silicon-mlx.md](docs/apple-silicon-mlx.md).

### Remote CUDA GPU (Modal H100 or Self-Hosted `quail-server`)

Click **Connect Quail GPU** in the web viewer to deploy `modal_worker/app.py` on a Modal H100 (`qwen4-35b-a3b-fp8`), or deploy from the CLI:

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

## Use the Claude Code Plugin

Launch Claude Code with the repository path to load the `autopsy` MCP server (Model Context Protocol server), slash commands (`/ea:import`, `/ea:code`, `/ea:axial`, `/ea:query`), and skills (`error-analysis`, `quail-sql-traces`):

```bash
claude --plugin-dir /path/to/autopsy
```

Claude Code shares the local LanceDB database and pushes live charts or trace views into any open web viewer tab.

## Export Data

Every dataset view exposes `.json`, `.csv`, `.jsonl`, and `.parquet` URLs (inspired by [Datasette](https://datasette.io)):

- `/d.json` — datasets
- `/d/{dataset}/traces.json?outcome=fail` — filtered traces
- `/d/{dataset}/traces/{trace_id}.json` — turns, spans, notes, open code, and axial codes
- `/d/{dataset}/compare/{left_id}/{right_id}.json` — paired trace diff
- `/d/{dataset}/axial-codes.json`, `/d/{dataset}/open-codes.json`, `/d/{dataset}/charts.json`, `/d/{dataset}/sql.json?sql=...`
