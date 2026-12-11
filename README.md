# autopsy-mlx

`autopsy-mlx` is an interactive tool to help you find failure patterns in LLM agent traces — running **locally on Apple Silicon Macs with MLX open models (`Qwen4-35B-A3B`) via Splash 1.8.0 or oMLX** at `$0/hr`. You read failed traces and write notes on individual turns in the UI. `autopsy` turns your notes into [Quail (`quail-mlx`)](https://github.com/xdanny/quail-mlx) AI-SQL queries over traces stored in [LanceDB](https://lancedb.com), labels traces with open codes, groups open codes into axial codes, and builds interactive [Mosaic](https://idl.uw.edu/mosaic/) charts.

![Live terminal demo running Quail + Autopsy on local Qwen4 MLX via Splash 1.8.0](assets/demo-splash-mlx.gif)

## Quickstart (Apple Silicon Mac · MLX + Splash)

You need an Apple Silicon Mac (64 GB unified memory for `Qwen4-35B-A3B` oQ6e, or 32 GB+ for `inkling-2-mini-native`), Python 3.12, [`uv`](https://docs.astral.sh/uv/), Node.js 18+, and [Splash 1.8.0](https://github.com/xdanny/quail-mlx/blob/main/docs/apple-silicon-mlx.md) (or oMLX).

1. **Have your local MLX Qwen4 model and Splash 1.8.0 native DFlash2 draft ready:**
   - Base model checkpoint: `~/.omlx/models/qwen4-35b-oq6e-mtp` (`Qwen4-35B-A3B-oQ6e-mtp`, MLX quantization of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B); Splash 1.8.0 also supports `mlx-community/Qwen4-35B-A3B-4bit` and other MLX/GGUF checkpoints)
   - Splash native draft model: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (auto-resolved by Splash 1.8.0, or cached locally at `~/.omlx/drafts/qwen4-35b-dflash2`)

2. **Clone, install, build the UI, and launch on `tau2-bench` with direct Splash native:**

```bash
git clone https://github.com/xdanny/autopsy-mlx.git
cd autopsy-mlx
./tools/install.sh
cd web && npm install && npm run build && cd ..

# Stop/unload oMLX first on 64 GB Macs so only one ~40 GB Qwen4 instance is resident
.venv/bin/autopsy demo \
  --dataset tau2bench \
  --source tau2bench \
  --backend splash \
  --splash-max-concurrent 4 \
  --model qwen4-35b-oq6e-mtp \
  --device apple-m5-pro-64gb
```

`autopsy demo` downloads 834 paired traces from [`AgentSuite/tau2-bench-trajectories`](https://huggingface.co/datasets/AgentSuite/tau2-bench-trajectories) (278 Airline, Retail, and Telecom tasks across GPT-5, Claude 4.5 Sonnet, and Gemini 2.5 Pro) and opens the web viewer at `http://127.0.0.1:8420`. Pass `--source taubench`, `--source dtap`, `--source resolvebench`, or `--source wildclawbench` for other benchmarks.

Want to use an already-running **oMLX server** instead of direct Splash?

```bash
omlx serve --base-path ~/.omlx --headless
.venv/bin/autopsy serve --backend omlx --omlx-url http://127.0.0.1:8000 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

See the full **[Apple Silicon MLX Guide (Qwen4 base model, Splash native, oMLX, tuning & benchmarks)](docs/apple-silicon-mlx.md)** for custom checkpoints, `QUAIL_SPLASH_*` knobs (`bf16` + `exact` cached states, 4 vs 8 lanes), and `inkling-2-mini-native`.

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

Click **Connect Quail GPU** in the web viewer and pick **Direct Splash Native** (`backend=splash`, 1–8 lanes) or **Local oMLX HTTP** (`backend=omlx`), or launch from the CLI:

```bash
# Recommended: direct Splash 1.8.0 native (zero-decode AI.IF, token-mask AI.CLASSIFY/AI.EXTRACT, GDN head_tokens cache)
.venv/bin/autopsy serve --backend splash --splash-max-concurrent 4 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb

# Optional higher cold/warm consistency (bf16 KV + exact fp32 cached GDN states):
QUAIL_SPLASH_KV_FORMAT=bf16 QUAIL_SPLASH_CACHED_STATES=exact \
  .venv/bin/autopsy serve --backend splash --splash-max-concurrent 4 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

Full setup, base model details, and 24-window `tau2-bench` benchmarks: [docs/apple-silicon-mlx.md](docs/apple-silicon-mlx.md).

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
