# Nefon (`nefon-serve`)

Standalone C++20 / CUDA inference server for **Qwen4-35B-A3B EXL3 4.0bpw** on a single 24 GB+ NVIDIA GPU (zero Python at runtime).

Exposes both **OpenAI-compatible** (`/v1/chat/completions`) and native **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`) HTTP/SSE APIs directly from a single binary.

## Where to Get the Models

1. **Base Model Weights (Required, ~30 GB)** — Qwen4-35B-A3B EXL3 4.0bpw (`mul1` codebook):
   - Hugging Face: [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw)
   ```bash
   hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
     --local-dir ./models/qwen4-35b-a3b-exl3
   ```

2. **Optional Sidecar Adapters (~230 MiB total)** — Pre-distilled for Qwen4-35B-A3B:
   - Hugging Face: [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold)
     - `photon_qwen4_adapter_v3.hfp` (`112.46 MiB`) — **PHOTON v3 (`HFP5`)**: 8× prefill compression (`8.7K–14K tok/s` on 1× RTX 3090)
     - `dfly2_qwen4_130m.hfd` (`116.14 MiB`) — **DFly2**: zero-KV-overhead speculative decoding draft head
   ```bash
   hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
     --local-dir ./models/nefon-adapters
   ```
   Both adapters are **optional** and can be enabled independently (`--photon`, `--dfly2`).

## Requirements

- Linux x86_64 with NVIDIA GPU (`>= 24 GiB` VRAM, e.g. RTX 3090 `sm_86`, RTX 4090 `sm_89`, RTX 5090 `sm_120`)
- CUDA Toolkit (`>= 12.4`, tested with CUDA 13.4)
- CMake `>= 3.24` and a C++20 compiler (`g++` or `clang++`)
- `libpcre2-dev` and `pkg-config` (`sudo apt install libpcre2-dev pkg-config`)
- Host RAM: `>= 32 GiB` minimum (`>= 64 GiB` recommended if enabling `--tier2-kv` and prefix ring cache; optional 2 MB Linux HugePages improve host-to-GPU DMA throughput)

## Build

```bash
cd nefon

# RTX 3090 (sm_86 — default)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j$(nproc)

# RTX 5090 (sm_120)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j$(nproc)
```

This produces `./build/nefon-serve`.

## Quick Start

### Basic launch (single RTX 3090, 24 GB, no adapters)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --host 0.0.0.0 \
  --port 8902
```

### Full serving launch (with PHOTON v3 + DFly2 adapters and Tier-2 host KV)

```bash
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --dfly2 ./models/nefon-adapters/dfly2_qwen4_130m.hfd \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --tier2-kv \
  --host 0.0.0.0 \
  --port 8902
```

### 32 GB GPU (e.g. RTX 5090)

Pass `--vram-arena-mib 30720` to allocate the larger static VRAM arena (use `--no-prefix-ring` on hosts with tighter RAM):

```bash
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --vram-arena-mib 30720 \
  --no-prefix-ring \
  --host 0.0.0.0 \
  --port 8902
```

## CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model`, `-m <dir>` | *(required)* | Path to the EXL3 model directory (`safetensors`, `tiktoken.model`, `tokenizer_config.json`) |
| `--host <addr>` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN access) |
| `--port <port>` | `8902` | HTTP listen port |
| `--model-id <name>` | `qwen4-35b-a3b-heretic-exl3-4bpw` | Model ID reported by `/v1/models` |
| `--device <id>` | `0` | CUDA device ordinal (within `CUDA_VISIBLE_DEVICES`) |
| `--vram-arena-mib <MiB>` | `24256` | Static GPU memory arena size (`24256` for 24 GB, `30720` for 32 GB; `20480` still gives ~200k tokens of KV and frees ~3.8 GiB on shared-memory laptops) |
| `--dfly2 <path.hfd>` | *(off)* | Optional speculative drafter checkpoint (`.hfd`) |
| `--draft-k <1..5>` | `5` | Max speculative draft length when `--dfly2` is enabled |
| `--photon <path.hfp>` | *(off)* | Optional long-context prefill adapter (`.hfp`) |
| `--photon-mode-b` | *(off)* | Enable compressed KV compaction mode when `--photon` is loaded |
| `--mtp` | *(off)* | Enable built-in checkpoint MTP layer for speculative decoding |
| `--tier2-kv` | *(off)* | Enable 20 GiB host-DRAM overflow KV cache beyond VRAM capacity |
| `--no-prefix-ring` | *(enabled)* | Disable the 24 GiB host-DRAM prefix cache ring |
| `--vram-kv-cap <tok>` | `0` (auto) | Optional override for the VRAM KV token cap |
| `--max-context <tok>` | `0` (auto) | Optional override for reported/enforced max context length |
| `--think-budget <tok>` | `0` (auto) | Max `<think>` tokens per request; once spent, thinking is closed so the rest of `max_tokens` goes to the answer / tool call. `0` = half of the request's `max_tokens`, negative = off |

Multi-turn sessions (agent loops) reuse the live KV cache in place: the server keeps two ~62 MiB host recurrent-state checkpoints (end of the system/tools prefix, end of the last prompt), so each turn prefills only the new suffix, with no `--no-prefix-ring` memory cost. The system/tools prefix is always prefilled at exact 1x, even with `--photon`. Small unrelated requests (title generation, prediction; <= 8k tokens, different system prompt) run as guests: the KV they could overwrite is spilled to host RAM (<= ~90 MiB) and put back afterwards, so they do not evict the session. Not available with `--photon-mode-b`.

## API Endpoints

- `GET /health` — Server status, VRAM arena usage, active adapters, and context capacity
- `GET /v1/models` — Available model metadata
- `POST /v1/chat/completions` — OpenAI Chat Completions API (streaming SSE and non-streaming, `reasoning_effort` / `enable_thinking`, function `tools`)
- `POST /v1/messages` — Native Anthropic Messages API (streaming SSE `thinking` / `text` / `tool_use` blocks and non-streaming JSON)
- `POST /v1/messages/count_tokens` — Exact token counter for Anthropic Messages requests

### OpenAI example

```bash
curl -s http://127.0.0.1:8902/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-heretic-exl3-4bpw",
    "messages": [{"role": "user", "content": "Hello!"}],
    "reasoning_effort": "low",
    "max_tokens": 256
  }'
```

### Anthropic Messages / Claude Code example

```bash
curl -s http://127.0.0.1:8902/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b-heretic-exl3-4bpw",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

To point Claude Code directly at `hyperfold-serve` without a proxy, add to `~/.claude/settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8902",
    "ANTHROPIC_AUTH_TOKEN": "local-hyperfold",
    "ANTHROPIC_MODEL": "qwen4-35b-a3b-heretic-exl3-4bpw"
  }
}
```

## Credits & Acknowledgments

This engine builds on and references the work of the following projects, papers, and authors:

- **[turboderp / ExLlamaV3](https://github.com/turboderp/exllamav3)** — EXL3 trellis quantization format (`mul1` codebook, WHT-128 Hadamard transforms, `suh`/`svh`), Qwen4 PLE EXL3-4bpw n-gram codec specification, and reference parity kernels.
- **Qwen Team (Alibaba Cloud)** — Qwen4-35B-A3B hybrid architecture (GatedDeltaNet, QSA block-sparse attention, GatedResidual hyper-connections, PLE n-gram embeddings, chat template and tokenizer format).
- **Fujitsu / PHOTON Authors** (Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai) — *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, which inspired the hierarchical long-context prefill adapter path.
- **Tencent Hunyuan AI Infra ([AngelSlim](https://github.com/Tencent/AngelSlim) / AngelSpec) & [z-lab](https://github.com/z-lab/dflash) (DFlash / DFlash2)** — Speculative draft architecture lineage and distillation methodology behind the `.hfd` drafter path.
- **Flash Linear Attention ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention))** — Chunk-parallel WY representation and GatedDeltaNet recurrence formulation.
- **Foundational Inference Papers**:
  - Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) — exact lossless rejection and residual sampling.
  - Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)* ([arXiv:2309.17453](https://arxiv.org/abs/2309.17453)) — front attention-sink anchoring.
  - Fu et al., *LazyLLM: Dynamic Token Pruning for Efficient Long Context LLM Inference* ([arXiv:2407.14057](https://arxiv.org/abs/2407.14057)) — on-demand decode-time KV refinement.
  - Dao et al., *FlashDecoding* — split-KV parallel attention reduction.
- **Third-Party Libraries & Standards**:
  - [cpp-httplib](https://github.com/yhirose/cpp-httplib) v0.18.3 by Yuji Hirose (MIT License, vendored in `third_party/httplib.h`)
  - [nlohmann/json](https://github.com/nlohmann/json) v3.11.3 by Niels Lohmann (MIT License, vendored in `third_party/json.hpp`)
  - [BLAKE3](https://github.com/BLAKE3-team/BLAKE3) specification (prefix cache hashing)
  - [PCRE2](https://github.com/PCRE2Project/pcre2) (`libpcre2-8`, linked dynamically for UTF-8 pre-tokenization)
- **Model Weights** — Abliterated EXL3 4.0bpw target build published at [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw).

## License

MIT — see root [LICENSE](../LICENSE). Vendored headers in `third_party/` retain their original MIT licenses. No model weights or adapter binaries are included in this repository.
