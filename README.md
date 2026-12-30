<h1 align="center">mia</h1>

<p align="center">
  <strong>One-command local serving for Qwen3.8-27B with speculative decoding</strong>
  <br>
  OpenAI-compatible · EXL3 · Tool calling · Streaming · Up to 262K context
</p>

<p align="center">
  <a href="https://github.com/iamhsouna/mia/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License">
  </a>
  <a href="https://huggingface.co/Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw">
    <img src="https://img.shields.io/badge/model-EXL3_3.5bpw-green?style=flat-square" alt="Model">
  </a>
  <a href="https://github.com/MiaAI-Lab/exllamav3">
    <img src="https://img.shields.io/badge/engine-exllamav3__fork-orange?style=flat-square" alt="Engine">
  </a>
</p>

---

**mia** is a self-contained deployment kit for running [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) — a 27B hybrid attention model — locally with an OpenAI-compatible API server. It bundles the launcher, server, and configuration so you can go from zero to a working endpoint in one command.

The inference engine is the [MiaAI-Lab exllamav3 fork](https://github.com/MiaAI-Lab/exllamav3), which adds DFlash2/MTP speculative decoding, NVFP4/FP8 KV caches, and aarch64 GB10 support on top of upstream.

## Highlights

| | |
|---|---|
| **One command** | `./start.sh` bootstraps everything: venv, CUDA kernels, model weights, server |
| **Speculative decoding** | MTP (built-in, zero download) or DFlash2 (~+15% vs MTP, +33% vs bf16 draft) |
| **Full 262K context** | Fits on a 24 GB GPU with NVFP4 KV cache |
| **OpenAI API** | Drop-in for any tool that speaks `POST /v1/chat/completions` |
| **Tool calling** | OpenAI `tools`/`tool_choice` with typed parameters |
| **Streaming** | Real-time SSE with reasoning + content separation |
| **KV quantization** | fp16 / int8 / int4 Hadamard / fp8 / NVFP4 |
| **Auto-download** | Weights fetched from Hugging Face on first launch |

## Quick Start

```bash
# Clone and configure
git clone https://github.com/iamhsouna/mia.git
cd mia
cp .env.example .env    # edit: GPU_MEM_GB, CONTEXT_SIZE, CACHE_QUANT

# Launch (first run: builds venv + compiles CUDA + downloads weights)
./start.sh

# Server is now at http://localhost:8888/v1
curl http://localhost:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b-exl3-3.5bpw-wm",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

That's it. `start.sh` is self-bootstrapping — on first run it creates a virtualenv, installs PyTorch + the exllamav3 engine (compiling CUDA kernels), downloads the model weights from Hugging Face, and starts serving. Later runs skip straight to the server.

## What's Inside

```
mia/
├── start.sh              # env-driven launcher (bootstraps on first run)
├── stop.sh               # graceful shutdown (safe to re-run)
├── run.sh                # detached launcher (background via nohup)
├── .env.example          # all configuration knobs documented
├── tools/
│   └── serve_openai.py   # OpenAI-compatible server
├── tests/                # unit tests (no GPU or downloads required)
├── bench_decode.py       # decode tokens/s benchmark tool
├── model-cards/          # Hugging Face model cards
└── models/               # weight directories (auto-downloaded)
```

## Configuration

All knobs live in `.env`. Key settings:

| Variable | Default | Description |
|---|---|---|
| `MODEL_DIR` | `models/Qwen3.8-27B-EXL3-3.5bpw` | Target model path (auto-downloaded if missing) |
| `DRAFT` | `mtp` | Speculative method: `mtp` / `dflash2` / `none` |
| `CONTEXT_SIZE` | `262144` | KV cache in tokens (262K native, 1M via YaRN) |
| `CACHE_QUANT` | `nvfp4` | KV format: `none` / `8` / `8,4` / `4` / `fp8` / `nvfp4` (`.env.example` default; `none` if unset) |
| `GPU_MEM_GB` | auto | GPU memory budget in GB (auto-detected when unset) |
| `PORT` | `8888` | HTTP listen port |
| `HOST` | `0.0.0.0` | Bind address (`127.0.0.1` for local only) |

Run `./start.sh` after editing `.env`. It re-creates `.env` from the example on first run if missing.

## Speculative Decoding

| Method | Extra weights | KV overhead | Best for |
|---|---|---|---|
| **MTP** (default) | ~50 MB (built-in) | ~20% less KV/token | 24 GB GPUs — full 262K context fits |
| **DFlash2** | 1.4 GB draft model | ~5 KB/token draft KV | Max throughput — ~+15% vs MTP (+33% vs bf16 draft) |
| **none** | — | — | Baseline, no speculation |

**MTP** uses the multi-token-prediction head shipped inside the target checkpoint. No download, minimal memory footprint, and the full native 262K context fits on a 24 GB card.

**DFlash2** is a dedicated block-diffusion drafter that drafts up to 7 tokens per pass. At the cost of 1.4 GB of weights + draft KV, the 5.0bpw EXL3 quant delivers ~+15% higher throughput than MTP (+33% over the bf16 draft) with acceptance at parity.

## GPU Recipes

### 24 GB (RTX 3090 / 4090)

```bash
# .env — RTX 4090 / GB10 / Hopper+
GPU_MEM_GB=22
CONTEXT_SIZE=262144
CACHE_QUANT=nvfp4

# .env — RTX 3090 (Ampere can't compile nvfp4 kernels)
GPU_MEM_GB=22
CONTEXT_SIZE=262144
CACHE_QUANT=4
```

| GPU | KV format for 262K | Notes |
|---|---|---|
| RTX 4090, GB10, Hopper+ | `nvfp4` | ~4.5 bits/elem, measured lossless |
| RTX 3090 | `4` (Hadamard int4) | Same density, compiles on Ampere |

Memory math (22 GB budget): target weights 14.2 GB + MTP head 0.05 GB → ~6.7 GB left for KV. NVFP4 costs ~18 KB/token → the full 262K fits with ~1 GB to spare.

### DGX Spark / GB10 (121 GB)

```bash
GPU_MEM_GB=110
CONTEXT_SIZE=262144
CACHE_QUANT=nvfp4
```

The kit targets DGX Spark by default. All context and cache options are available.

## KV Cache Formats

| Format | Bits/elem | @ 128K | @ 262K | @ 1M | GPU requirement |
|---|---|---|---|---|---|
| `none` (fp16) | 16 | 8.4 GB | 17.2 GB | 68.7 GB | Any CUDA |
| `8` / `8,4` | ~8.5 | 4.5 GB | 9.1 GB | 36.4 GB | Any CUDA |
| `fp8` | 8 | 4.2 GB | 8.6 GB | 34.4 GB | sm ≥ 8.9 |
| `nvfp4` | 4.5 | 2.4 GB | 4.8 GB | 19.2 GB | sm ≥ 8.9 |
| `4` (Hadamard) | ~4.5 | 2.4 GB | 4.8 GB | 19.2 GB | Any CUDA |

`nvfp4` and `fp8` use Triton online dequant kernels that require compute capability ≥ 8.9 (Ada / Hopper / Blackwell). Ampere (RTX 3090, sm_86) should use Hadamard `4`.

## API Reference

The server exposes an OpenAI-compatible Chat Completions API:

| Endpoint | Method | Description |
|---|---|---|
| `/v1/chat/completions` | POST | Chat completions (stream + non-stream, tool calling) |
| `/v1/models` | GET | List available models |
| `/health` | GET | Server health + cumulative token stats |

### Tool Calling

```bash
curl http://localhost:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b-exl3-3.5bpw-wm",
    "messages": [{"role": "user", "content": "What is the weather in Lyon?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto",
    "max_tokens": 300
  }'
```

Returns OpenAI-format `tool_calls` array (`finish_reason: "tool_calls"`, `message.content: null`) alongside `reasoning_content`. Tool-call arguments are typed per the request's own JSON schemas.

### Streaming

```bash
curl http://localhost:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b-exl3-3.5bpw-wm",
    "messages": [{"role": "user", "content": "Tell me a story"}],
    "stream": true,
    "max_tokens": 512
  }'
```

SSE chunks include `reasoning_content` deltas (thinking) followed by `content` deltas (visible output), then `tool_calls` if any.

### Reasoning

The server always reasons — thinking cannot be disabled. The reasoning trace comes back in `reasoning_content` (both in the full response and in each streamed delta). It is **not** a separate token budget: reasoning and visible `content` both draw from the same `max_tokens`. Budget generously.

## Client Configuration

### pi (coding agent)

```jsonc
// ~/.pi/agent/models.json
{
  "providers": {
    "llamacpp": {
      "baseUrl": "http://127.0.0.1:8888/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false
      },
      "models": [{
        "id": "qwen3.8-27b-exl3-3.5bpw-wm",
        "contextWindow": 262144,
        "maxTokens": 32768,
        "reasoning": true,
        "thinkingLevelMap": { "off": null },
        "samplingParams": { "temperature": 0.6, "top_p": 0.95, "top_k": 20 }
      }]
    }
  }
}
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8888/v1", api_key="none")
response = client.chat.completions.create(
    model="qwen3.8-27b-exl3-3.5bpw-wm",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=1024,
)
print(response.choices[0].message.content)
```

## Benchmarks

Measured on DGX Spark (GB10, 121 GB LPDDR5x, DFlash2 drafting, T=0.6):

| Workload | Accepted tokens/step | tok/s |
|---|---|---|
| HumanEval-style code | 4.43 | **47.5** |
| Code prose (greedy) | 2.7–2.8 | 40–43 |
| Code prose (T=0.6) | 2.4–2.5 | 38–40 |

Quality (tool-eval-bench 2.5.1, hardmode, T=1.0, seed=42): **87–88 / 100**

Run your own benchmark:

```bash
python3 bench_decode.py 512    # measure decode t/s with 512 output tokens
```

## Architecture

```
                    ┌──────────────────────────┐
  Client ──HTTP──▶  │   serve_openai.py         │
  (pi, curl, SDK)   │   aiohttp · SSE · tools   │
                    └─────────┬────────────────┘
                              │
                    ┌─────────▼────────────────┐
                    │   exllamav3 engine         │
                    │   Generator + Sampler      │
                    ├─────────┬────────────────┤
                    │ Target  │  Draft (opt.)   │
                    │ 27B     │  MTP / DFlash2  │
                    └─────────┴────────────────┘
```

- **Batch-1 generation**: requests are serialized via a threading lock. Concurrent callers queue automatically.
- **KV cache**: only the 16 full-attention layers hold KV (the 48 gated-deltanet layers use a small fixed-size recurrent state), making long context cheap.
- **Speculative decoding**: MTP or DFlash2 drafts multiple tokens per step; the target verifies and accepts/rejects.

## Model Cards

| Model | Type | Size | HF Link |
|---|---|---|---|
| Qwen3.8-27B-EXL3-3.5bpw | Target | 14.2 GB | [Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw](https://huggingface.co/Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw) |
| Qwen3.8-27B-DFlash2-EXL3-5.0bpw | Draft | 1.4 GB | [Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw](https://huggingface.co/Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw) |

Both repos are private — set `HF_TOKEN` in `.env` or run `hf auth login` before the first launch.

## Troubleshooting

**First launch is slow** — `start.sh` compiles CUDA kernels (~5–20 min) and downloads ~14 GB of weights. Subsequent launches start in seconds.

**`nvfp4` / `fp8` fails to compile** — your GPU is Ampere or older (`sm < 8.9`, e.g. RTX 3090). Use `CACHE_QUANT=4` (Hadamard int4) instead.

**Out of memory** — reduce `GPU_MEM_GB` or `CONTEXT_SIZE`. The MTP drafter is the most memory-efficient option.

**Port already in use** — `./stop.sh` gracefully shuts down any server started by `start.sh`.

**Context beyond 262K** — set `CONTEXT_SIZE=1048576`. `start.sh` auto-swaps in the YaRN config variant. Quality past 262K is best-effort (position-level YaRN degradation in the last ~30K tokens).

## Testing

Run the lightweight unit test suite (no GPU, CUDA, or model downloads required):

```bash
python3 -m unittest discover -s tests -v
```

## License

Code in this repo: [MIT](LICENSE). Model weights are Apache-2.0 derivatives (see model cards). [exllamav3](https://github.com/turboderp-org/exllamav3) is MIT.
