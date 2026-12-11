# Running Autopsy on Apple Silicon with Local MLX Models (Qwen4, Splash, and oMLX)

Run full `autopsy` open coding, axial coding, semantic divergence, and ad-hoc AI-SQL locally on Apple Silicon at **$0 cloud GPU cost** using [`xdanny/quail-mlx`](https://github.com/xdanny/quail-mlx).

You can run local MLX checkpoints through two backends:

| Backend | Flag | How it runs | Best for |
| --- | --- | --- | --- |
| **Splash 1.8.0 Native** *(recommended)* | `--backend splash` | Talks directly to `splash serve-native` over binary wire v18 (`score_tokens`, `TOKEN_MASK` + forced continuations, `head_tokens` GDN checkpoints, DFlash2 speculative decoding) | Fastest throughput (`2.15×–2.39×` faster than oMLX), zero boolean retries, zero unaligned `AI.EXTRACT` drops |
| **Local oMLX HTTP** | `--backend omlx` | Sends OpenAI-compatible completion requests to an already-running `omlx serve` on `http://127.0.0.1:8000` | Sharing one resident model server across Autopsy and other local tools |

> **64 GB Unified Memory Rule:** One resident `Qwen4-35B-A3B` (`qwen4-35b-oq6e-mtp`) uses ~40.5 GB of Metal memory (against an ~51.8 GB Metal cap on a 64 GB Mac). **Never run `omlx serve` with Qwen4 loaded at the same time as `--backend splash`.** Unload the model in oMLX or stop `omlx serve` before starting Splash native.

---

## 1. Base Model and Local MLX Files

### Base Model: `Qwen/Qwen4-35B-A3B`

[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a 35B-parameter Mixture-of-Experts model (3B active parameters per token) plus a 20B n-gram embedding table and 2B MTP head. Its backbone pairs **30 Gated DeltaNet (GDN) recurrent layers** with **10 Qwen Sparse Attention (QSA) full-attention layers**.

On a 64 GB Apple Silicon Mac, use the mixed-precision MLX quantization alongside its DFlash2 speculative draft model:

| Role | Local folder | Source / Format | Disk size | Notes |
| --- | --- | --- | --- | --- |
| **Target model** (`qwen4-35b-oq6e-mtp`) | `~/.omlx/models/qwen4-35b-oq6e-mtp` | `Qwen4-35B-A3B-oQ6e-mtp` (oMLX `oQ6e` MLX quantization of `Qwen/Qwen4-35B-A3B`, 6.665 effective bits/weight backbone) | 45.4 GiB (28.7 GiB weights with SSD n-gram offload in oMLX) | Uses `tokenizer-compat/tokenizer.json` for fast Rust/Python tokenization; enable **Trust Remote Code** in oMLX |
| **Draft model** (`qwen4-35b-dflash2`) | `~/.omlx/drafts/qwen4-35b-dflash2` | Splash 1.8.0's first-party [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | ~1.5 GB | Inco AI's native long-context DFlash2 block-diffusion drafter for Splash 1.8.0 (auto-downloaded by Splash if no local draft dir is passed; replaces the older pre-1.8.0 RadixArk draft; Splash uses DFlash2 rather than Qwen4's built-in 1-token MTP head) |
| **Smaller alternative** (`inkling-2-mini-native`) | `~/.omlx/models/inkling-2-mini-native` | Thinking Machines Lab Inkling 2 Mini + Splash native [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`~/.omlx/drafts/inkling-2-mini-dflash2`) | ~19 GB | Lighter footprint for 32 GB Macs or multitasking |

### Using Another Base Model or MLX Quantization

You can point `--backend splash` at any Splash-supported local MLX checkpoint of `Qwen/Qwen4-35B-A3B` (such as `qwen4-35b-oq8e-mtp` or another local directory):

- **Different models directory:** set `QUAIL_SPLASH_MODELS_DIR=/path/to/models` (Quail looks for `$QUAIL_SPLASH_MODELS_DIR/<model>`).
- **Pre-resolved Splash assembly:** set `QUAIL_SPLASH_MODEL_DIR="/path/to/.resolved/<hash>"` to skip `install.local` preparation.
- **Explicit draft override:** set `QUAIL_SPLASH_DRAFT_MODEL=/path/to/draft` (or `off` to omit the `--draft-model` flag; note Splash's `install.local` may still attach a cached family draft if one exists).
- **Custom model name / architecture:** add a TOML model spec under `quail/specs/data/models/<name>.toml` in [`xdanny/quail-mlx`](https://github.com/xdanny/quail-mlx) matching your model's vocab size, layer counts, and chat turn format, and ensure a Hugging Face `tokenizer.json` exists in the model root or `tokenizer-compat/tokenizer.json`.

---

## 2. Install `autopsy-mlx`

Prerequisites on Apple Silicon macOS:
- **Python 3.12** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 18+** (for the React web viewer)
- **Splash 1.8.0** (`/opt/homebrew/Cellar/splash/1.8.0/libexec`, installed via Homebrew) for `--backend splash`, **or** **oMLX** for `--backend omlx`

```bash
git clone https://github.com/xdanny/autopsy-mlx.git
cd autopsy-mlx
./tools/install.sh
cd web && npm install && npm run build && cd ..
```

`./tools/install.sh` fetches [`xdanny/quail-mlx`](https://github.com/xdanny/quail-mlx) (`main`), installs Python dependencies without Linux-only `vllm`, and builds or installs `_quail_native`. Confirm both local backends are registered:

```bash
.venv/bin/python -c "from quail.builtins import built_in_registry; print(sorted(b for b in ('splash','omlx') if b in built_in_registry().backends))"
# ['omlx', 'splash']
```

---

## 3. Run with Direct Splash 1.8.0 Native (Recommended)

Make sure `omlx serve` does not have `qwen4-35b-oq6e-mtp` loaded, then launch `autopsy` on real `tau2-bench` traces:

```bash
# Download 834 paired tau2-bench trajectories and start the web viewer at http://127.0.0.1:8420
.venv/bin/autopsy demo \
  --dataset tau2bench \
  --source tau2bench \
  --backend splash \
  --splash-max-concurrent 4 \
  --model qwen4-35b-oq6e-mtp \
  --device apple-m5-pro-64gb
```

If `~/.autopsy` already holds your datasets, start the server directly:

```bash
.venv/bin/autopsy serve \
  --backend splash \
  --splash-max-concurrent 4 \
  --model qwen4-35b-oq6e-mtp \
  --device apple-m5-pro-64gb \
  --host 127.0.0.1 \
  --port 8420
```

You can also switch between **Direct Splash Native** (1–8 lanes), **Local oMLX HTTP**, and **Modal H100** at any time in the web viewer via **Connect Quail GPU**. Closing or disconnecting `autopsy serve` automatically shuts down and reaps the `splash serve-native` child process and releases its assembly lock.

### Why Splash Native Is Faster on Qwen4

1. **Zero-decode `AI.IF` (`score_tokens -> option_logits`):** Filter gates and axial-code queries evaluate raw final-position logits for true/false token IDs with `logical_max_output_tokens=0` (`0` decode steps, `0` retries).
2. **Document-boundary GDN checkpointing (`head_tokens = len(body)`):** Splash's `--cache-history-spacing` floor is 4,096 tokens, which is larger than typical 400–700-token `tau2bench` turn windows. Passing `head_tokens = len(body)` checkpoints Qwen4's 30 GDN recurrent layers right at the end of each trace window so follow-up axial codes, classifications, extractions, and maps hit **86%–96% GDN state cache** instead of re-prefilling every window.
3. **Constrained decoding + forced continuations over DFlash2 trees:** `AI.CLASSIFY` uses `LabelTrieMaskProvider` (admitting bare + space-prefixed spellings, forcing unambiguous continuations, `0` unmatched rows); `AI.EXTRACT` uses `DocumentCopyMaskProvider` over original UTF-8/character offsets (`0` unaligned drops).

### Measured Benchmark on 24 Frozen `tau2-bench` Windows

Apple M5 Pro 64 GB, `qwen4-35b-oq6e-mtp` + `qwen4-35b-dflash2`, identical 24 real `tau2-bench` windows:

| Query | `omlx` (4L) | `splash` (4L, `head=0`) | `splash` (4L, `head=1`) | `splash` (8L, `head=1`) | `splash` (8L, `bf16+exact`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. `AI.IF` open-code gate (cold, 24w) | 6.58 s | 6.04 s | 6.24 s | **6.20 s** | 6.55 s |
| 2. `AI.IF` axial policy (24w) | 6.43 s (15% hit) | 5.39 s (7% hit) | 1.93 s (90% hit) | **1.53 s** (90% hit) | 1.58 s (90% hit) |
| 3. `AI.IF` axial tool (24w) | 6.57 s (32% hit) | 5.29 s (11% hit) | 1.89 s (90% hit) | **1.50 s** (90% hit) | 1.66 s (90% hit) |
| 4. `AI.CLASSIFY` 6-way (24w) | 6.39 s (7% hit) | 6.11 s | 2.30 s (88% hit) | **1.93 s** (88% hit) | 2.50 s (88% hit) |
| 5. `AI.EXTRACT` 2-field (16w × 2) | 8.86 s (1 drop) | 9.13 s (0 drops) | 3.81 s (0 drops) | **3.08 s** (0 drops) | 4.64 s (0 drops) |
| 6. `AI.IF` gate + `AI.MAP` (24w) | 4.33 s | 2.52 s | **2.04 s** (96% hit) | 2.12 s (96% hit) | 2.48 s (97% hit) |
| **Total (6 queries)** | **39.15 s** | **34.49 s** | **18.21 s (2.15×)** | **16.37 s (2.39×)** | **19.41 s (2.02×)** |
| **Warm queries 2–6** | **32.57 s** | **28.45 s** | **11.97 s (2.72×)** | **10.17 s (3.20×)** | **12.86 s (2.53×)** |
| Cold boot (1-row warmup) | 1.07 s *(pre-warmed)* | 7.89 s | 11.90 s | 29.06 s | 29.54 s |
| Wasted boolean retries / extract drops | 18 / 1 | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |

### Tuning Speed vs. Precision

- **Fast interactive default (4 lanes, `nvfp4` KV):** ~12 s cold boot, ~18.2 s total across 6 queries. Use `--splash-max-concurrent 8` for long batch runs (faster per-query throughput at ~29 s cold boot).
- **Tighter cold-vs-warm logit consistency (`bf16` KV + exact fp32 GDN states):**
  ```bash
  QUAIL_SPLASH_KV_FORMAT=bf16 \
  QUAIL_SPLASH_CACHED_STATES=exact \
    .venv/bin/autopsy serve --backend splash --splash-max-concurrent 4
  ```
  Splash's default `--cached-states int8` quantizes saved GDN checkpoints ("a restored state can differ at near ties"). Passing `bf16` + `exact` eliminates int8 checkpoint drift at ~12% higher latency and automatically sets context to `auto` (795K tokens on 64 GB).
- **Disable SSD cache:** pass `QUAIL_SPLASH_MAX_CACHE_DISK=0` (sets `--persistent-cache off` cleanly).

---

## 4. Run with Local oMLX Server (`--backend omlx`)

Use `--backend omlx` when you want to share one already-running oMLX server across Autopsy and other local clients:

```bash
# Terminal 1: start oMLX headless against ~/.omlx
omlx serve --base-path ~/.omlx --headless

# Terminal 2: launch Autopsy pointing at oMLX
.venv/bin/autopsy serve \
  --backend omlx \
  --omlx-url http://127.0.0.1:8000 \
  --model qwen4-35b-oq6e-mtp \
  --device apple-m5-pro-64gb
```

If oMLX requires an API key, set `AUTOPSY_OMLX_API_KEY` (or `QUAIL_OMLX_API_KEY`).

**Known oMLX caveats:**
- oMLX's Splash adapter currently omits `logit_bias` when forwarding `/v1/completions` requests. `quail-mlx` works around this with a strict standalone boolean retry fallback (rejecting prose/negated answers), which adds extra HTTP requests on borderline rows.
- oMLX does not send `head_tokens`, so cross-operator GDN cache reuse stays around 7%–32% on 4-turn windows instead of 86%–96%.

---

## 5. Ad-Hoc AI-SQL Tips on Request Backends

When running ad-hoc queries in the SQL tab or `/d/<dataset>/sql.json`:

1. **Always bound large tables in a CTE before calling AI functions.** DataFusion applies outer `LIMIT` *after* `AI.CLASSIFY` / `AI.EXTRACT` / `AI.MAP`. Use a `WITH` subquery to cap rows first:
   ```sql
   WITH sample AS (
     SELECT span_id, content
     FROM spans
     WHERE kind = 'assistant'
     LIMIT 8
   )
   SELECT s.span_id,
          AI.CLASSIFY(s.content, ['tool_call', 'user_support', 'policy_explanation']) AS kind_label
   FROM sample s;
   ```
2. **Qualify column names in `AI.EXTRACT`:** write `AI.EXTRACT(s.content, {'phrase': '...'})`, not bare `AI.EXTRACT(content, ...)`.
3. **Supported operators:** `AI.IF`, `AI.CLASSIFY`, `AI.EXTRACT`, `AI.EXTRACT_SPAN`, `AI.MAP`, and semantic `JOIN ... ON AI.IF(...)` all work natively. SQL `AI.SCORE` is intentionally refused in v1 on request backends (returns HTTP 400).
4. **Switching to Inkling 2 Mini:** pass `--model inkling-2-mini-native` (or select it in **Connect Quail GPU**).
