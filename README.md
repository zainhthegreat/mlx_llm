# TurboQuant MLX for Qwen3.5

Run `mlx-community/Qwen3.5-35B-A3B-4bit` with an experimental **TurboQuant-inspired KV cache** on Apple Silicon. This repo patches the MLX runtime to compress the KV cache aggressively, reducing memory usage and improving throughput on longer contexts.

> **Model:** [`mlx-community/Qwen3.5-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.5-35B-A3B-4bit)  
> **Repo:** [`flovflo/turboquant-mlx-qwen35-kv`](https://huggingface.co/flovflo/turboquant-mlx-qwen35-kv)

---

## What this gives you

| Backend | What it does |
|---------|--------------|
| `baseline` | Standard MLX KV cache (uncompressed) |
| `mlx_quant` | MLX built-in affine KV quantization |
| `turboquant` | **TurboQuant-inspired** rotated key cache + residual sketch correction |

On a 30 GB Apple Silicon machine, observed results for `2048 prompt / 8 gen`:

```
backend      prompt_tps   generation_tps   gen_wall_s   cache
baseline     514.34       35.67            5.67         80.12 MB
mlx_quant    516.13       38.30            5.16         44.77 MB
turboquant   679.14       44.83            4.20         45.10 MB
```

- **+32%** prompt throughput vs baseline
- **+26%** decode throughput vs baseline
- **-26%** generation wall time vs baseline
- **-44%** KV cache size vs baseline

---

## Requirements

- **macOS** with Apple Silicon (M1/M2/M3/M4)
- **Python ≥ 3.12**
- **~30 GB** of unified memory for the full 4-bit model (you can run shorter prompts with less)

---

## Quickstart

### 1. Clone / download this repo

```bash
cd /path/to/this/project
```

### 2. Create a virtual environment & install

```bash
python3 -m venv .venv
./.venv/bin/pip install --upgrade pip setuptools wheel
./.venv/bin/pip install -e '.[dev]'
```

### 3. Smoke test (no model download yet)

```bash
./.venv/bin/pytest -q
```

You should see `2 passed`.

---

## Run the model locally

### Generate text

**Baseline (standard KV cache):**

```bash
./.venv/bin/tqkv generate \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  "Hi, what can you help me with?" \
  --backend baseline \
  --max-tokens 32
```

**TurboQuant backend:**

```bash
./.venv/bin/tqkv generate \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  "Hi, what can you help me with?" \
  --backend turboquant \
  --max-tokens 32
```

**MLX quantized backend:**

```bash
./.venv/bin/tqkv generate \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  "Hi, what can you help me with?" \
  --backend mlx_quant \
  --max-tokens 32
```

> The first run will download the ~19 GB model weights from Hugging Face. This is cached locally, so subsequent runs are fast.

---

## Benchmarking

Run low-RAM benchmarks **one backend at a time**:

### Short context (128 prompt / 8 gen)

```bash
# Baseline
./.venv/bin/tqkv benchmark \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  --backend baseline \
  --prompt-tokens 128 \
  --generation-tokens 8 \
  --output benchmarks/baseline_128_8.json

# MLX quant
./.venv/bin/tqkv benchmark \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  --backend mlx_quant \
  --prompt-tokens 128 \
  --generation-tokens 8 \
  --output benchmarks/mlx_quant_128_8.json

# TurboQuant
./.venv/bin/tqkv benchmark \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  --backend turboquant \
  --prompt-tokens 128 \
  --generation-tokens 8 \
  --output benchmarks/turboquant_128_8.json
```

### Medium context (1024 prompt / 8 gen)

```bash
./.venv/bin/tqkv benchmark \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  --backend turboquant \
  --prompt-tokens 1024 \
  --generation-tokens 8 \
  --output benchmarks/turboquant_1024_8.json
```

### Longer context (2048 prompt / 8 gen)

```bash
./.venv/bin/tqkv benchmark \
  mlx-community/Qwen3.5-35B-A3B-4bit \
  --backend turboquant \
  --prompt-tokens 2048 \
  --generation-tokens 8 \
  --output benchmarks/turboquant_2048_8.json
```

---

## CLI reference

```bash
./.venv/bin/tqkv --help
```

### `generate`

```bash
tqkv generate MODEL PROMPT [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--backend` | `baseline` | Cache backend: `baseline`, `mlx_quant`, or `turboquant` |
| `--max-tokens` | `16` | Number of tokens to generate |
| `--kv-bits` | `4` | Quantization bit width for KV cache |
| `--kv-group-size` | `64` | Group size for KV quantization |

### `benchmark`

```bash
tqkv benchmark MODEL [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--backend` | `all` | Backend to benchmark (`all` runs all three sequentially) |
| `--prompt-tokens` | `512` | Number of prompt tokens |
| `--generation-tokens` | `32` | Number of tokens to generate |
| `--trials` | `1` | Number of repeated trials |
| `--output` | — | JSON file to save results |

---

## RAM safety tips

The target model is **large** (~19–20 GB in 4-bit). On a machine with ~30 GB unified memory:

1. **Start with short prompts** (`128` or `256` tokens) to verify everything works.
2. **Run one backend at a time** — do not benchmark in parallel.
3. **Keep `--generation-tokens` small** (`8` or `16`) for quick validation.
4. **Close other apps** (browsers, IDEs) to free up unified memory before running.
5. If you see memory pressure warnings, reduce `--prompt-tokens` further.

---

## How it works

1. **Loads the model** via `mlx-lm` (standard MLX model loading).
2. **Patches Qwen3.5 attention dispatch** at runtime so a custom cache backend can be injected without forking `mlx-lm`.
3. **Implements `TurboQuantKVCache`**:
   - Applies a lightweight structured random rotation to keys.
   - Quantizes the rotated keys with MLX affine quantization.
   - Stores a 1-bit residual sign sketch + RMS scaling term for score correction.
   - Optionally quantizes values with the same affine path.

> **Note:** This is a *TurboQuant-inspired* prototype. The main quantizer uses MLX affine quantization (not PolarQuant), and the residual estimator is a lightweight sketch (not a full QJL implementation). It is runnable, benchmarkable, and clearly labeled as experimental.

---

## Project structure

```
.
├── turboquant_mlx/      # Main package
│   ├── attention.py     # Runtime attention patching
│   ├── benchmark.py     # Benchmark logic
│   ├── cache.py         # TurboQuantKVCache implementation
│   ├── cli.py           # Typer CLI (tqkv)
│   ├── generation.py    # Text generation loop
│   ├── loaders.py       # Model loading helpers
│   ├── packing.py       # Bit-packing utilities
│   ├── projection.py    # Random rotation / sketch
│   └── runtime.py       # Dispatch patch
├── tests/               # Pytest tests
├── benchmarks/          # Output directory for benchmark JSONs
├── pyproject.toml       # Package config
└── README.md            # This file
```

---

## Troubleshooting

### `ImportError: No module named 'mlx'`

Make sure you activated the virtual environment:

```bash
./.venv/bin/python -c "import mlx; print(mlx.__version__)"
```

### Model download is slow / stalls

The first run downloads ~19 GB from Hugging Face. If it stalls:

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
```

Or use a Hugging Face mirror if you are behind a firewall.

### Out of memory during generation

- Reduce `--prompt-tokens`
- Reduce `--max-tokens`
- Use `--backend mlx_quant` or `--backend turboquant` (smaller cache footprint)
- Close other applications

---

## License

This project follows the license of the upstream `mlx-community/Qwen3.5-35B-A3B-4bit` model and the original `turboquant-mlx-qwen35-kv` repository.
