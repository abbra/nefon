# Nefon (`nefon-serve`)

Standalone C++20 inference server for **Qwen4-35B-A3B EXL3 4.0bpw** on a single 24 GB+ NVIDIA GPU (CUDA) or an AMD GPU / APU with enough memory (HIP). Zero Python at runtime.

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

- Linux x86_64 with NVIDIA GPU (`>= 24 GiB` VRAM, e.g. RTX 3090 `sm_86`, RTX 4090 `sm_89`, RTX 5090 `sm_120`), or an AMD GPU with ROCm (HIP build below)
- CUDA Toolkit (`>= 12.4`, tested with CUDA 13.4); for AMD: ROCm with `hipcc`, `hipblas` (`-DNEFON_USE_HIP=ON`)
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

This produces `./build/nefon-serve`. Run `./build/nefon-serve --version` to confirm the build.

### AMD (HIP)

```bash
# Radeon 780M / Ryzen AI Max class APU (gfx1150); set the architecture of your GPU
cmake -B build-hip -DCMAKE_BUILD_TYPE=Release -DNEFON_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1150
cmake --build build-hip -j$(nproc)
```

The HIP backend brings its own kernels for the codebook, GEMM, attention and recurrence paths
(`include/hip_compat/`, `NEFON_USE_HIP`); the CUDA sources are unchanged by it. On a laptop APU
with shared memory, `--vram-arena-mib 20480` leaves room for the system.

### Tests

```bash
ctest --test-dir build                      # unit tests, no model needed
cmake -B build -DNEFON_TEST_MODEL_DIR=/path/to/model   # also registers the model-backed test
python3 tests/test_photon_prefix_e2e.py --url http://127.0.0.1:8902   # against a running server
```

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
| `--photon-front-exact <tok>` | `512` | Tokens at the start of a PHOTON prompt kept exact. Raise it (`2048`..`10240`) when cold turns must read a large `<tools>` block exactly; it costs cold prefill time on every new prompt. From `2048` on, conversations that share a front restore it |
| `--photon-mode-b` | *(off)* | Enable compressed KV compaction mode when `--photon` is loaded |
| `--mtp` | *(off)* | Enable built-in checkpoint MTP layer for speculative decoding |
| `--tier2-kv` | *(off)* | Enable 20 GiB host-DRAM overflow KV cache beyond VRAM capacity |
| `--no-prefix-ring` | *(enabled)* | Disable the host-DRAM prefix cache ring |
| `--prefix-ring-gib <GiB>` | `24` | Size of the prefix cache ring. PHOTON prefills write their 2,048-token boundaries into it; a later turn restores them instead of re-prefilling. Each 16 GiB holds about 485 boundaries and 88 recurrent states |
| `--session-resume` | *(off)* | In-place session resume and guest requests (see below; off by default) |
| `--version` | | Print the version and exit |
| `--vram-kv-cap <tok>` | `0` (auto) | Optional override for the VRAM KV token cap |
| `--max-context <tok>` | `0` (auto) | Optional override for reported/enforced max context length |
| `--think-budget <tok>` | `-1` (off) | Cap on `<think>` tokens per request. Once spent, thinking is closed so the rest of `max_tokens` goes to the answer / tool call. `0` = half of the request's `max_tokens`, negative = off. Off by default: forcing `</think>` changes what the model writes |

## What runs where

| Machine | Build | Model that fits | Measured |
| :--- | :--- | :--- | :--- |
| NVIDIA 24 GB (RTX 3090, `sm_86`) | CUDA | Qwen4-35B-A3B EXL3 4.0bpw + PHOTON + DFly2, ~455K tokens of KV | prefill 16K tokens in 2.0 s exact-free (PHOTON), decode 125-240 tok/s with DFly2 |
| NVIDIA 32 GB (RTX 5090, `sm_120`) | CUDA, `--vram-arena-mib 30720` | same, larger KV | not measured here |
| AMD APU, shared memory (gfx1150, 62 GiB) | HIP, `--vram-arena-mib 20480` | same weights at a lower arena (~200K tokens of KV) | reported by the HIP port's author on a laptop; slower than a discrete card |

The model side is one checkpoint (EXL3 4.0bpw, ~30 GB of weights and n-gram tables) plus two optional adapters; the machine side only decides the backend, how much KV fits and how fast it runs.

## Multi-turn reuse

A follow-up turn does not re-prefill what the server already holds. Two mechanisms are on by default, a third is opt-in:

- **Pinned system/tools prefix.** The leading `<|im_start|>system` blocks (reasoning effort, tool schemas, system prompt) are always prefilled at exact 1x and checkpointed (~62 MiB of host RAM), so PHOTON never compresses a tool schema.
- **In-place session resume** (`--session-resume`, off by default). The QSA KV cache is append-only, so rolling back to a checkpoint is `kv_.seq_len = P` plus its recurrent state, and a turn that extends a previous prompt prefills only the new suffix. With it on, this covers prompts prefilled exactly (under the PHOTON threshold) and the pinned prefix; the end of a PHOTON-compressed prompt is not a resume point. It is off by default because the 134K-token agent test's last turn kept failing with it on (the model called a tool and named 0 of 3 passkeys, 3 / 3 with it off), and the cause is not pinned down yet.
- **Prefix ring.** A PHOTON prompt's last ring boundary is restored from host memory, the spans the cold prefill made exact are rebuilt, and the last 256 tokens are measured against the compressed range so the tiles the new question looks for are made exact before the answer starts: 134K-token agent prompt 9.7 s cold, 2.5 s on the next turn; 33K-token needle test 24/24 recalled cold and 24/24 after a restore.

With session resume on, a small unrelated request (title generation, prediction; different system prompt, under 8k tokens) runs as a guest while a session is live: the KV it could overwrite (<= ~90 MiB) is set aside and put back. A client that disconnects stops its prefill or generation; nothing is generated for a dead connection. None of this applies with `--photon-mode-b`; session resume and guest requests stay off with `--tier2-kv` even with `--session-resume` (untested there).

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
