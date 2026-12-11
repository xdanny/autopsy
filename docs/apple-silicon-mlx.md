# Running Autopsy on Apple Silicon (MLX, Splash, and oMLX)

Run `autopsy` open coding, axial coding, divergence analysis, and ad-hoc AI-SQL locally on any Apple Silicon Mac with enough unified memory, using [`xdanny/quail-mlx`](https://github.com/xdanny/quail-mlx).

Examples below use `device="apple-m5-pro-64gb"` (the bundled Apple Silicon spec we tested on a 64 GB Mac). On another M-series Mac, keep that spec or add your own under `quail/specs/data/devices/`, and set `QUAIL_SPLASH_MAX_MEMORY` to fit your unified memory.

## 1. Base Model and Local MLX Files

Live inference was verified on **Qwen4-35B-A3B** (35B MoE, 3B active, 30 Gated DeltaNet recurrent layers + 10 sparse attention layers).

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Tested MLX checkpoint:** `qwen4-35b-oq6e-mtp` ([`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp), 45.4 GiB on disk / ~40.5 GB resident in Splash) placed at `~/.omlx/models/qwen4-35b-oq6e-mtp`. Needs `tokenizer.json` in the model root or `tokenizer-compat/tokenizer.json` (and **Trust Remote Code** if loaded in oMLX).
- **Splash 1.8.0 native draft:** [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) downloaded locally to `~/.omlx/drafts/qwen4-35b-dflash2` (Splash's local loader only looks for drafts already on disk or in your local HF cache). Splash ignores Qwen4's 1-token MTP head and uses this DFlash2 block-diffusion drafter instead.
- **Download commands:**
  ```bash
  model_dir="$HOME/.omlx/models/qwen4-35b-oq6e-mtp"
  hf download mlx-community/Qwen4-35B-A3B-oQ6e-mtp --local-dir "$model_dir"
  hf download Qwen/Qwen4-35B-A3B --include 'tokenizer-compat/*' --local-dir "$model_dir"
  hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir "$HOME/.omlx/drafts/qwen4-35b-dflash2"
  ```
- **Other checkpoints:** Set `QUAIL_SPLASH_MODELS_DIR` to a parent directory containing raw `<model-name>` checkpoints, or set `QUAIL_SPLASH_MODEL_DIR` to an already-prepared Splash `.resolved/<assembly>` directory (with `model.json`). `inkling-2-mini-native` is included as a spec and verified through SQL planning only — it has **not** been live-tested end-to-end yet, and requires `QUAIL_SPLASH_KV_FORMAT=int8` or `bf16` (see KV precision below).

> **Memory rule:** On a 64 GB Mac, only one ~40 GB Qwen4 instance fits in Metal memory (~51.8 GB cap). Stop or unload `omlx serve` before starting `--backend splash`.

## 2. Install

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), Node.js 18+, and either **Splash 1.8.0** (`/opt/homebrew/Cellar/splash/1.8.0/libexec`) or **oMLX**.

```bash
git clone https://github.com/xdanny/autopsy-mlx.git
cd autopsy-mlx
./tools/install.sh
cd web && npm install && npm run build && cd ..
```

## 3. Run with Direct Splash Native (Recommended)

`--backend splash` talks directly to `splash serve-native` over binary wire v18: zero-decode `AI.IF` option scoring, constrained `AI.CLASSIFY` / `AI.EXTRACT` token masks with forced continuations, and document-boundary GDN caching (`head_tokens`).

```bash
# Download 834 tau2-bench trajectories and open http://127.0.0.1:8420
.venv/bin/autopsy demo \
  --dataset tau2bench \
  --source tau2bench \
  --backend splash \
  --splash-max-concurrent 4 \
  --model qwen4-35b-oq6e-mtp \
  --device apple-m5-pro-64gb
```

To launch against existing `~/.autopsy` datasets without re-importing:

```bash
.venv/bin/autopsy serve --backend splash --splash-max-concurrent 4 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

### KV, Activation, and Cached-State Precision

Getting Qwen4 precision right on Splash matters:

- **Activations (`QUAIL_SPLASH_ACTIVATIONS=bf16`, default):** Keep `bf16` for Qwen4. `auto` (fp16) activations shifted logits by 1–3 points on cached prefix hits.
- **KV format (`QUAIL_SPLASH_KV_FORMAT=nvfp4`, default):** `nvfp4` is **Qwen4-35B-A3B-only** in Splash 1.8.0 (the 4-bit KV format Qwen4 was trained with). For any non-Qwen4 model, set `QUAIL_SPLASH_KV_FORMAT=int8` or `bf16`.
- **Cached GDN states (`QUAIL_SPLASH_CACHED_STATES`):** Splash defaults to `int8`, which can flip borderline `AI.IF` ties on warm cache hits. For tighter cold-vs-warm consistency on Qwen4 (`+11.9%` at 4 lanes: `18.21 s → 20.37 s`; `+18.6%` at 8 lanes: `16.37 s → 19.41 s`, or `+26.5%` on warm queries `10.17 s → 12.86 s`; context switches to `auto`), run:
  ```bash
  QUAIL_SPLASH_KV_FORMAT=bf16 QUAIL_SPLASH_CACHED_STATES=exact \
    .venv/bin/autopsy serve --backend splash --splash-max-concurrent 4
  ```
- **Lanes & disk cache:** 4 lanes boot in ~12 s; 8 lanes run warm batches ~15% faster with ~29 s cold boot. Set `QUAIL_SPLASH_MAX_CACHE_DISK=0` to disable SSD caching.

### Measured Results (24 Frozen `tau2-bench` Windows, 64 GB M5 Pro, Qwen4 oQ6e)

| Backend | 6-query total | Warm queries (2–6) | GDN cache hit | Retries / Extract drops |
| --- | ---: | ---: | ---: | ---: |
| `omlx` (4 lanes) | 39.15 s | 32.57 s | 7%–32% | 18 / 1 |
| `splash` (4L, `head=0`) | 34.49 s | 28.45 s | 7%–11% | 0 / 0 |
| `splash` (4L, `nvfp4`) | 18.21 s (`2.15×`) | 11.97 s (`2.72×`) | 86%–96% | 0 / 0 |
| `splash` (8L, `nvfp4`) | **16.37 s (`2.39×`)** | **10.17 s (`3.20×`)** | 86%–96% | 0 / 0 |
| `splash` (8L, `bf16+exact`) | 19.41 s (`2.02×`) | 12.86 s (`2.53×`) | 86%–97% | 0 / 0 |

## 4. Run with Local oMLX (`--backend omlx`)

Use this when you already run `omlx serve` for other apps. If the server is not already running, start it in a separate terminal (it stays in the foreground):

```bash
# Terminal 1 (skip if oMLX is already running)
omlx serve --base-path ~/.omlx --headless
```

Then start Autopsy in Terminal 2:

```bash
# Terminal 2
.venv/bin/autopsy serve --backend omlx --omlx-url http://127.0.0.1:8000 --model qwen4-35b-oq6e-mtp --device apple-m5-pro-64gb
```

Note: oMLX's Splash adapter omits `logit_bias` (Quail retries non-boolean outputs strictly) and does not send `head_tokens`, which lowers cross-operator GDN cache reuse.

## 5. Ad-Hoc SQL Tips

- **Bound large tables before AI functions:** DataFusion applies an outer `LIMIT` *after* `AI.CLASSIFY` / `AI.EXTRACT` / `AI.MAP`. Wrap large tables in a CTE first:
  ```sql
  WITH sample AS (SELECT span_id, content FROM spans WHERE kind = 'assistant' LIMIT 8)
  SELECT s.span_id, AI.CLASSIFY(s.content, ['tool_call', 'user_support', 'policy_explanation']) AS kind_label
  FROM sample s;
  ```
- **Qualify `AI.EXTRACT` columns:** write `AI.EXTRACT(s.content, {'phrase': '...'})`, not bare `content`.
- **Supported functions:** `AI.IF`, `AI.CLASSIFY`, `AI.EXTRACT`, `AI.EXTRACT_SPAN`, `AI.MAP`, and `JOIN ... ON AI.IF(...)`. SQL `AI.SCORE` returns HTTP 400 in v1.
