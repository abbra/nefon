# Nefon

**Standalone C++20 inference engine (`nefon-serve`) for NVIDIA CUDA and AMD ROCm/HIP — serving 35B–176B MoE models on a single 24 GB GPU and DeepSeek-V4.1-Flash (EXL3 v3, TP=4) on 4× 24 GB GPUs with zero Python at runtime.**

By **catonooka**: [X / Twitter](https://x.com/catonooka) · [GitHub](https://github.com/catonooka) · [Hugging Face](https://huggingface.co/catonooka) · [Latest Release](https://github.com/catonooka/nefon/releases) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

---

## Headline Numbers (Single 24 GB GPU & 4× 24 GB TP=4)

| Capability | Measured Result | Hardware / Engine Path |
| :--- | :--- | :--- |
| **Long-Context Prefill (PHOTON)** | **19,845 tok/s** (142.6K, 6/6 Needle) · **14,419 tok/s** (174K) | RX 7900 XTX (HIP) · RTX 3090 Ti (CUDA) |
| **Lossless Cold Prefill** | **6,895.5 tok/s** at 255K (`36.4 s`, 100% Needle) | RX 7900 XTX (`kvarn-k4v2`, `v0.4.13`) |
| **Single-Stream Speculative Decode** | **291.1 tok/s** (CUDA) · **265.8 tok/s** (HIP, incl. LoRA) | RTX 3090 Ti (DFly2) · RX 7900 XTX (MTP `k=3`) |
| **Continuous Batching (`--max-batch 8`)** | **555.2 tok/s** GPU (**403.9 tok/s** SSE) | RX 7900 XTX (`Qwen4-35B-A3B`) |
| **Multi-Agent Warm Context Switch** | **0.31 ms** 250K restore (`122/122` VRAM skip) · **146.6 tok/s** across 4×35K agents | `PrefixRingCache` + KVarN + tail snapshots |
| **176B MoE on One 24 GB GPU** | **10,300 tok/s** prefill (245K) · **75–123 tok/s** decode | `qwen4exp` GGUF 3-tier VRAM/RAM/NVMe offload |
| **DeepSeek-V4.1-Flash (`TP=4`)** | **76.73 / 100** 10-Gate (`0%` loops, `5/6` Harbor Docker) · **53.4–60.8 tok/s** lossless prose/think (`+48–87%`) · **72.0–95.9 tok/s** code/swarm · **1,804 tok/s** prefill · **500K** 6/6 Needle | 4× RTX 3090 (CUDA), EXL3 v3, Paged FP4 KV (`--max-batch 16`), 4-Head LoRA-MoE + `0.59 MiB` Runtime Unbound, Max-RGB Smart-OCR Vision |
| **Muse-Glimmer-1.5-30B (570K ctx)** | **12,591.9 tok/s** prefill (512K) · **148.6 tok/s** decode (**100–119** @ 2K–285K, **90–100** @ 570K) | RX 7900 XTX (HIP), EXL3 4bpw / GGUF `Q4K_T16`, 3-branch DFlash-2 tree, KVarN, 30/30 Needle |
| **Native PEFT LoRA (`--lora`)** | **15.62 MiB VRAM** (rank-32) · **265.8 tok/s** · **0 overhead** when off | Graph-safe batched `uint4` + pre-rotated `o_proj` |
| **Agent & Tool-Calling APIs** | Native OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` + Web UI | Drop-in for Claude Code, Hermes, Cursor, Cline |

---

## Supported Model Families (Single Binary)

`nefon-serve` auto-detects the model family from the checkpoint directory:

| Model Family | Format | Key Features | Weights on Hugging Face |
| :--- | :---: | :--- | :--- |
| **Qwen4-35B-A3B** *(primary)* | EXL3 4.0bpw (`~30 GB`) | Hybrid GDN + QSA + 256-expert MoE + PLE, PHOTON-DSA v3, KVarN KV (`k4v2`/`k4v4`), DFly2 / DFlash-2 / Native MTP + NanoSpec, PEFT QSA + Shared-Expert LoRA, Vision/Video, `--max-batch 1..8` | [Base EXL3 4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw) · [Swift-Heretic EXL3 4.08bpw](https://huggingface.co/hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw) · [PHOTON + DFly2 Adapters (~230 MiB)](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4bpw-HyperFold) |
| **DeepSeek-V4.1-Flash-1214** | EXL3 v3 `2.9 bpw` (`TP=4`, CUDA) | 4-GPU TP=4 runtime, zero-copy host-mapped AllReduce (`13 µs`), Paged FP4 KV + Radix COW fork + 500K DSA, asymmetric Zipf pinning (`67M` Engram RAM cache), DSpark MTP-3 + `DsmlTrieDrafter` + `MuseDraftEcho`, zero-loss 4-Head LoRA-MoE + Vision Overlay v6 + Runtime Unbound (`0.59 MiB`) with `<350 ms` hot-reload, `Dsv41LoopGuard`, Max-RGB Smart-OCR Vision, `GaaD-lite` Constrained JSON, Web UI, Session v2, `--max-batch 1..16` | [DeepSeek-V4.1-Flash-1214 Antigravity v6 (All-in-One 389 GiB)](https://huggingface.co/catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6) |
| **Qwen3.8-Flash-Next 176B** | GGUF (`IQ3_XXS`–`Q8_0`) | 19 native GGML quant kernels, 3-tier VRAM/RAM/NVMe MoE offload (`--moe-ram-gib`), KVarN KV, PHOTON, Vision `--mmproj`, hybrid GGUF drafters (`--draft-model`), batching | Any standard Qwen3.8-Flash-Next 176B GGUF + `mmproj` |
| **Inkling-2-Mini** | EXL3 4.0bpw / GGUF | 48-pass Looped MoE, Quest / KVarN KV, PHOTON `C=4`, D-Spark / DFlash-2 tree verify, continuous batching | [Inkling-2-Mini EXL3 4.0bpw](https://huggingface.co/catonooka/Inkling-2-Mini-Unbound-EXL3-4.0bpw-h8-Fuego-Logits) |
| **Muse-Glimmer-1.5-30B** | EXL3 4.0bpw / GGUF (`Q4_K`) | 52-layer hybrid SWA-2080 + Global NoPE, paged `int8` / KVarN 4-bit KV (`k4v4`/`k4v2`), auto DFlash-2 + optional MTP-1 (`--mtp1-model`), PHOTON-DSA, RDNA3 WMMA + CUDA `dp4a` `q8_in`, up to 600K ctx | EXL3 4.0bpw Safetensors / GGUF Q4_K + optional DFlash-2 / MTP-1 GGUF |

---

## 60-Second Quick Start

### 1. Download Weights (Qwen4-35B-A3B)

```bash
hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
  --local-dir ./models/qwen4-35b-a3b-exl3

# Alternative community drop-in (~30 GB): concise thinking traces (-32% to -41% thinking chars,
# 1.48x–1.76x faster end-to-end wall-clock on RX 7900 XTX with --mtp --draft-k 3)
hf download hdbenni/Swift-Qwen4-35B-A3B-Uncensored-Heretic-EXL3-4.08bpw \
  --local-dir ./models/swift-qwen4-heretic-exl3

# Optional (~230 MiB): PHOTON v3 (8x prefill) + DFly2 (speculative decode)
hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4bpw-HyperFold \
  --local-dir ./models/nefon-adapters
```

### 2. Build (`nefon-serve`)

Requires CMake `>= 3.24`, C++20 (`g++`/`clang++`), `libpcre2-dev`, `pkg-config`, and CUDA `>= 12.4` or ROCm/HIP.

```bash
cd nefon

# NVIDIA CUDA (sm_86 = RTX 3090/3090 Ti, sm_89 = RTX 4090, sm_120 = RTX 5090)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j$(nproc)

# AMD ROCm / HIP (gfx1100 = RX 7900 XTX, gfx1150 = Radeon 890M APU, gfx1200 = RDNA4)
cmake -B build-hip -DCMAKE_BUILD_TYPE=Release -DNEFON_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip -j$(nproc)
```

### 3. Launch Server

**Option A — Single 24 GB GPU (`Qwen4-35B-A3B`):**

```bash
# Recommended coding-agent launch (24 GB NVIDIA GPU, PHOTON-DSA v2 + DFly2 + PrefixRing)
CUDA_VISIBLE_DEVICES=0 ./build/nefon-serve \
  --model ./models/qwen4-35b-a3b-exl3 \
  --vram-arena-mib 23200 \
  --kv-cache kvarn-k4v2 \
  --photon ./models/nefon-adapters/photon_qwen4_adapter_v3.hfp \
  --prefill-profile photon-dsa \
  --dfly2 ./models/nefon-adapters/dfly2_qwen4_130m.hfd --draft-k 5 \
  --prefix-ring-gib 16 \
  --host 0.0.0.0 --port 8902
```

**Option B — 4× 24 GB NVIDIA GPUs (`DeepSeek-V4.1-Flash-1214 Antigravity v6`, `TP=4`):**

```bash
# All-in-one download (includes all 41 EXL3 shards, both FP8 Engram tables, permanent L20-L39 edits,
# 4-Head LoRA-MoE, Vision Aligner v6, and 0.59 MiB Runtime Unbound Switch):
hf download catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6 \
  --local-dir ./models/dsv41-antigravity-v6

# Launch with bundled 1-command production script (Web UI at http://127.0.0.1:8080/ui)
# Toggle Runtime Unbound per request via model="deepseek-v4.1-flash-unbound" or header x-nefon-unbound: on
NEFON_BIN=./build/nefon-serve bash ./models/dsv41-antigravity-v6/scripts/launch_nefon_v6.sh
```

Open `http://127.0.0.1:8902/` for the built-in **Web UI**, or point **Claude Code** directly at `nefon-serve` (no proxy needed):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8902",
    "ANTHROPIC_AUTH_TOKEN": "local-nefon",
    "ANTHROPIC_MODEL": "qwen4-35b-a3b-heretic-exl3-4bpw"
  }
}
```

See [nefon/README.md](nefon/README.md) for the full CLI flag reference, prefill profiles (Levels 1–4), `--lora`, `--max-batch`, `--mmap-ngram`, and Prometheus `/metrics`.

---

## Core Architecture Highlights

| Component | What It Does |
| :--- | :--- |
| **Static GPU Arena + CUDA/HIP Graphs** | Pre-allocates the entire VRAM budget once and freezes before capturing 40-layer `M=1`, speculative verify, and `B=1..8` batch graphs (zero runtime `cudaMalloc` jitter). |
| **KVarN + Fixed-Frame KV (`kvarn-k4v2` / `k4v4` / `fixed-frame`)** | Hadamard-rotated 4-bit Key / 2-bit or 4-bit Value tiles (`128`-tok tiles) fitting `250K–1M` context on a single card, plus opt-in `O(1)` `--kv-cache fixed-frame` cosine well compaction & Host-RAM Orbital Memory rehydration (`52.2 MiB/slot` flat up to 2M ctx). |
| **Compact `PrefixRingCache` + Tail Snapshots** | Stores KVarN chunks compactly (`+88%` more chunks in RAM, `2.38x` less DMA), skips shared prefixes already in VRAM (`0.31 ms` 250K restore), and caches up to 12 sub-block tail snapshots + L3 NVMe spill (`--prefix-spill-dir`). |
| **PHOTON-DSA v3 + BM25+MMR + LazyPHOTON** | Hierarchical `8x` prefill compression with exact front/system anchoring, shared Okapi BM25+MMR lexical selector, atomic `<tools>` schema pinning, bounded log-mass attention bias, Tri-Signal Split-L2/L3 indexer probe, and on-demand decode tile refresh. |
| **Speculative & Constrained Decoding** | Supports **DFly2** (`.hfd`), **DFlash-2** / **D-Spark** multi-branch trees, **Native EXL3 MTP** (`--mtp`) + **NanoSpec** INT8 sub-vocab head, **GaaD-lite** XML jump-forward, lossless LZ77 suffix drafting, and native offline C++20 **JSON Schema + XML Tool Constrained Decoding** (`0.82 µs/tok`). |
| **Native PEFT LoRA (`--lora`)** | Loads standard HF PEFT LoRA / rsLoRA (`F32`/`F16`/`BF16`, rank `1..128`, `rank_pattern`/`alpha_pattern`) across QSA attention and all 40 MoE Shared-Expert layers with graph-safe batched `uint4` kernels. |
| **Zero-Loss Sidecars & Runtime Unbound (`dsv41`)** | Fused 4-Head Domain-Gated BF16 LoRA-MoE (`K=4, r=24`, baked into `L20–L39` CUDA Graphs), lazy-loaded BF16 Vision Aligner (`0 MiB` static VRAM) + Max-RGB Smart-OCR (`1.25M px`), `Dsv41LoopGuard`, and a `0.59 MiB` Nullspace SVD Runtime Unbound Switch (`0%` bit-exact drift when OFF, isolated via Radix `mode_salt`, `<350 ms` hot-reload). |
| **3-Tier MoE Offload (`qwen4exp`)** | Keeps hot experts in VRAM, warm experts in RAM (`--moe-ram-gib`), and streams cold experts via barrier-free AVX2/AVX-512 CPU workers to serve 176B GGUF models on 24 GB VRAM. |

---

## Best Recorded Speeds by GPU

Verified single-GPU measurements reported across releases, PRs, and [`reports/`](reports/). Want to add your card? Open a PR under `reports/<gpu-rig>/` with your exact launch command, benchmark script, and raw JSON outputs.

### Qwen4-35B-A3B EXL3 4.0bpw (`nefon-serve`)

| GPU | Backend | Config / Power Limit | Best Cold Prefill (PHOTON) | Best Lossless Prefill | Best Decode (Code / Tree Spec) | Best Decode (Prose / General / Batch) | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`, 96 CUs) | ROCm / HIP | PHOTON + KVarN K4V4/K4V2 + DFlash-2 / MTP `k=3` (`v0.4.13`) | **19,845 tok/s** (142.6K, 6/6 Needle) | **6,895.5 tok/s** (255K, K4V2, 36.4s) | **265.8 tok/s** (MTP `k=3`, incl. rank-32 LoRA) / **220.0 tok/s** (DFlash-2 tree) | **135.8 tok/s** M=1 / **555.2 tok/s** B=8 GPU (**403.9** SSE) / **146.6 tok/s** 4×35K agents | [PR #15](https://github.com/catonooka/nefon/pull/15), [#18](https://github.com/catonooka/nefon/pull/18)–[#21](https://github.com/catonooka/nefon/pull/21) |
| **NVIDIA RTX 3090 Ti** (24 GB, `sm_86`) | CUDA | 350 W, PHOTON-DSA + DFly2 (`v0.4.1`) | **14,419 tok/s** (174K) | **~5,500–5,800 tok/s** (52K–137K) | **291.1 tok/s** (252–291) | **191.5 tok/s** (174–191) | [Report](reports/rtx3090ti-tr-pro-5975wx/README.md) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |
| **NVIDIA RTX 3090 Ti** (24 GB, `sm_86`) | CUDA | 225 W, PHOTON-DSA + DFly2 (`v0.4.1`) | **8,606 tok/s** (174K) | — | **198.2 tok/s** (179–198) | **134.4 tok/s** (130–134) | [Report](reports/rtx3090ti-tr-pro-5975wx/README.md) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |
| **NVIDIA RTX 3090** (24 GB, `sm_86`) | CUDA | PHOTON-DSA + DFly2 (`v0.2.5+`) | **11,750 tok/s** (205K) | **3,540 tok/s** (57.6K) | **256.3 tok/s** (mean 190.8) | **145.7 tok/s** (137K agent) | [PR #8](https://github.com/catonooka/nefon/pull/8), [PR #6](https://github.com/catonooka/nefon/pull/6), [PR #1](https://github.com/catonooka/nefon/pull/1) |
| **AMD Radeon 890M** (Ryzen AI 9 HX 370, `gfx1150`, UMA) | ROCm / HIP | PHOTON-DSA-Fast + DFlash-2 + KVarN K4V4 (`v0.4.7`) | **1,553.6 tok/s** (up to 46.2K, 1M KV cap) | **486.3 tok/s** (4K) | **23.8 tok/s** (DFlash-2 greedy) | **30.1 tok/s** (DFlash-2 thinking; 19.7–23.3 long ctx) | [PR #9](https://github.com/catonooka/nefon/pull/9), [#10](https://github.com/catonooka/nefon/pull/10), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15) |

### DeepSeek-V4.1-Flash-1214 EXL3 v3 (`TP=4`, `nefon-serve`)

| GPU Rig | Backend | Config / Quant | Best Cold Prefill | Long-Context & Quality | Best Decode (Code / Prose / Think / Swarm) | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **4× NVIDIA RTX 3090** (24 GB each, `sm_86`) | CUDA (`TP=4`) | **[Antigravity v6](https://huggingface.co/catonooka/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw-Antigravity-v6)** (`2.9bpw` + 4-Head LoRA-MoE + Vision v6 + Unbound `0.59 MiB`), `262K`, `--max-batch 16`, `6,6,3,3` Zipf pinning, `67M` Engram RAM cache, FP32 AllReduce, `tail_skip=0` (`v0.7.0+`) | **1,116 tok/s** (25K Needle PASS, Step-0 Idx Reuse) | **76.73 / 100** 10-Gate (`185/234`, `0%` loops, `20/20` Unbound ON/OFF, `G2 72.2%` `0%` FP, `G8 75%`, `G10A Go 6/6`, **`5/6` Harbor Docker**) | **53.4 tok/s** EN/VI prose (`+48.2%`, peak `58.8`) · **60.8 tok/s** thinking (`+86.8%`) · **59.2 tok/s** Echo · **95.9 tok/s** 4×35K DSML swarm · **100%** valid `GaaD-lite` JSON | [Report](reports/dsv41-antigravity-v6-4x3090/README.md) ([PR #111](https://github.com/catonooka/nefon/pull/111)) |
| **4× NVIDIA RTX 3090** (24 GB each, `sm_86`, PCIe Gen4) | CUDA (`TP=4`) | `EXL3 v3 2.9bpw`, `262K` (`--prefill-chunk 8192 --max-batch 4`), FP4 KV + DSpark + LZ77 + Vision LRU (`v0.5.0`) | **1,804 tok/s** (32K cool) · **1,533 tok/s** (500K standalone) · flat `O(N)` `~1.3K` @ 120K–216K | **6/6** @ 500K (`785 ms` warm) · **18/18** live @ 47K–158K (`0.23–0.38 s` warm TTFT) | **72.0 tok/s** code (**62.8–65.0** mean) · **51.1 tok/s** prose · **92.3 tok/s** `B=4` (**3.7×** Vision LRU) | [PR #65](https://github.com/catonooka/nefon/pull/65) |

### Qwen3.8-Flash-Next 176B GGUF (`qwen4exp`, 3-Tier MoE Offload)

| GPU | Backend | Config / Quant | Best Cold Prefill (PHOTON) | Best Lossless Prefill | Best Decode (M=1 / Spec / Batch) | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB VRAM + 62 GiB RAM, `gfx1100`) | ROCm / HIP | `IQ3_XXS` (75.8 GB), KVarN K4V4/K4V2 + PHOTON C=8/C=4 (`v0.4.9`) | **10,300 tok/s** (245K, 23.8s, 6/6 Needle) | **1,891 tok/s** (8K turbo) / **1,871 tok/s** (8K INT8) | **75 tok/s** M=1 / **123 tok/s** code-spec (turbo); **54.0–63.7 tok/s** at 245K; **76.3 tok/s** B=4 | [PR #16](https://github.com/catonooka/nefon/pull/16) |

### Inkling-2-Mini (`nefon-serve`, 48-pass Looped MoE)

| GPU | Backend | Quant / Config | Best Cold Prefill (PHOTON C=4) | Best Lossless Prefill | Best Decode | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`, 96 CUs) | ROCm / HIP | EXL3 4.0bpw + Quest / K4V4 + D-Spark tree (`v0.4.7`) | **12,390 tok/s** (158K, 12.8s) | **4,027 tok/s** (158K INT8 Quest) / **2,425 tok/s** (158K K4V4) | **191.5 tok/s** (116–191.5 D-Spark tree; **89.7–95.3** M=1; **374.2** B=8 GPU / **245.6** SSE; **68.2** at 128K K4V4) | [PR #15](https://github.com/catonooka/nefon/pull/15) |
| **NVIDIA RTX 3090** (24 GB, `sm_86`) | CUDA | EXL3 4.0bpw, 225 W, n-gram spec (`v0.4.1`) | **640.8 tok/s** (18.9K) | **254.0 tok/s** (1.5K) | **86.2 tok/s** code / **72.2 tok/s** prose | Maintainer baseline (`v0.4.1`) |
| **AMD Radeon 890M** (`gfx1150`, UMA) | ROCm / HIP | EXL3 / GGUF + PHOTON + KVarN K4V4 + DFlash-2 (`v0.4.7`) | **1,254.8 tok/s** (up to 50.1K, 3/3 Needle) | — | **31.48 tok/s** short / **20.8–22.9 tok/s** flat up to 50K | [PR #11](https://github.com/catonooka/nefon/pull/11), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15) |

### Muse-Glimmer-1.5-30B (`nefon-serve`, 52-Layer Hybrid SWA + Global NoPE)

| GPU | Backend | Quant / Config (`--max-context 600000`) | 32K Prefill / Decode | 256K Prefill / Decode | 512K (`570.6K` tok) Prefill / Decode | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`) | ROCm / HIP | EXL3 4.0bpw + `int8` KV + PHOTON-DSA + DFlash-2 (`v0.5.1`) | **6,461.8** / **144.23 tok/s** | **12,698.1** / **92.74 tok/s** | **12,591.9** / **91.45 tok/s** (`10/10` Needle) | [PR #67](https://github.com/catonooka/nefon/pull/67) |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`) | ROCm / HIP | EXL3 4.0bpw + `kvarn-k4v4` + PHOTON-DSA + DFlash-2 (`v0.5.1`) | **5,726.5** / **80.69 tok/s** | **11,703.3** / **90.79 tok/s** | **11,300.7** / **80.45 tok/s** (`10/10` Needle) | [PR #67](https://github.com/catonooka/nefon/pull/67) |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`) | ROCm / HIP | GGUF INT4 `Q4_K` + `int8` KV + PHOTON-DSA + DFlash-2 (`v0.5.1`) | **5,297.6** / **148.64 tok/s** | **10,663.3** / **112.81 tok/s** | **10,742.8** / **99.94 tok/s** (`10/10` Needle) | [PR #67](https://github.com/catonooka/nefon/pull/67) |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`) | ROCm / HIP | GGUF `Q4K_T16_KMAJ` + `kvarn-k4v4` + 3-branch DFlash-2 tree (`v0.5.10`) | **100–119 tok/s** decode (2K–285K) | **100–119 tok/s** decode (`<=285K`) | **90.04 tok/s** decode (`7/7` Needle) | [PR #73](https://github.com/catonooka/nefon/pull/73) |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`) | ROCm / HIP | `GSQ-RCO-IQ3_XXS` GGUF + INT8 WMMA + `kvarn-k4v4` + PHOTON-DSA + DFlash-2 (`v0.5.12`) | **789–9,201** / **99.5–195.7 tok/s** (2K–128K, all Needle PASS) | — | — | [PR #78](https://github.com/catonooka/nefon/pull/78) |

---

## Repository Map (For Contributors & Coding Agents)

> Coding agents: read [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before modifying kernels or opening PRs.

```text
nefon/                       Active C++20/CUDA/HIP engine (nefon-serve, zero Python runtime)
  CMakeLists.txt             Build config (CUDA default, -DNEFON_USE_HIP=ON for AMD ROCm)
  README.md                  Full CLI flags, prefill profiles, API examples & metrics
  include/                   Headers, CLI parser (serve_cli.hpp), KVarN, hip_compat/
  csrc/
    runtime/                 HyperFoldEngine, StaticGpuArena, ModelWeights, PrefixRingCache, DMA
    attention/               QSA sparse attention + LoRA, GatedDeltaNet, PLE Engram, Tier-2 KV
    exl3_sm86/               EXL3 trellis prefill GEMM, MoE verify, fused HC RMSNorm + WHT-128
    photon/                  Post-L2 PHOTON chunker and adapter loader
    spec_decode/             Sampler (248K), Native MTP drafter, DFly2 graph runner
    dsv41/                   Native DeepSeek-V4.1-Flash-1214 TP=4 engine, Paged FP4 KV, 4-Head LoRA-MoE/Unbound sidecars, Max-RGB Vision & DSML/JSON server (CUDA)
    inkling2/                Native Inkling-2-Mini 48-pass Looped MoE engine + D-Spark/DFlash-2
    muse_glimmer/            Native Muse-Glimmer-1.5-30B engine (EXL3 + GGUF, DFlash-2, MTP-1, PHOTON-DSA, KVarN)
    qwen4exp/                Native Qwen3.8-Flash-Next 176B GGUF engine + 3-tier MoE offload
    multimodal/              Vision tower & video ingestion
    tokenizer/               Qwen4 tiktoken/PCRE2 tokenizer & chat/tool encoder
    server/                  OpenAI + Anthropic HTTP/SSE server & embedded Web UI
  tests/                     82 non-model CTest suites on CUDA / 74 on HIP (CPU + GPU parity)
ROADMAP.md                   Tracked architecture & experiment roadmap (Issues #24-#38)
CONTRIBUTING.md              PR rules & mandatory quality gates (CTest, KL, Copy-Context, Tool-Call)
AGENTS.md                    Quick-reference invariants & commands for AI coding agents
reports/                     Hardware & quality reports (4× RTX 3090 DSV41 Antigravity v6, 1× RTX 3090 Ti Qwen4)
docs/LEGACY_DSPINE.md        Legacy Track: original Qwen3.8-27B Python DSpine campaign (engine/, serve/, benches/)
REPORT.md / RESEARCH.md      Deep campaign logs and sourced architecture analyses
```

Run the full weight-free test suite after any build:

```bash
ctest --test-dir nefon/build --output-on-failure -LE model
```

---

## Legacy Track (`Qwen3.8-27B` Python DSpine)

This repository originated as `Dspine-senorita`, a measured speculative decoding campaign for **Qwen3.8-27B EXL3 4.0bpw-h8** on a single RTX 3090 built on top of `exllamav3` (`engine/`, `serve/`, `benches/`). All original results, accepted/rejected levers, and quick-start instructions are preserved in [docs/LEGACY_DSPINE.md](docs/LEGACY_DSPINE.md) and [REPORT.md](REPORT.md).

---

## Contributors

Thank you to everyone who has contributed code, kernels, tooling, and hardware reports to Nefon (see [ROADMAP.md](ROADMAP.md) for open architecture tasks and [CONTRIBUTING.md](CONTRIBUTING.md) for PR guidelines and quality gates):

| Contributor | GitHub | Key Contributions |
| :--- | :--- | :--- |
| **Cato Nooka** | [@catonooka](https://github.com/catonooka) | Project creator & maintainer; native CUDA EXL3 engine (`nefon-serve`), Qwen4-35B-A3B & Qwen3.8-27B EXL3 4.0bpw quantizations, PHOTON v3 & DFly2 adapters, PHOTON-DSA v2/v3, **DeepSeek-V4.1-Flash-1214 TP=4 engine & Antigravity v6** (EXL3 v3, Paged FP4 KV + Radix COW fork, zero-copy AllReduce, DSpark + `DsmlTrieDrafter` + `MuseDraftEcho`, zero-loss 4-Head LoRA-MoE & Runtime Unbound sidecars, `Dsv41LoopGuard`, Max-RGB Smart-OCR Vision, `GaaD-lite` Constrained JSON, Web UI, Session v2, `--max-batch 16`, asymmetric Zipf pinning), Hermes tool-calling parity, OpenAI `logprobs`/`top_logprobs`, `/v1/completions`, `--eval-logits` FP32/PPL dump & `benches/nefon_quality_matrix.py`, Layer-0 lookahead async `io_uring` NVMe PLE prefetch, `LDG.128` `dp4a`/`sudot4` HyperConnections fusion & portable block-scaled FP8/INT8/FP16 streams, graph-captured MTP draft loops + bucketed verify widths & TPOT telemetry, EXL3 half-bit (`1.5–7.5 bpw`) + `mcg` codebook & per-module mixed-bitrate support ([PR #65](https://github.com/catonooka/nefon/pull/65), [#111](https://github.com/catonooka/nefon/pull/111), [#114](https://github.com/catonooka/nefon/pull/114), [#117](https://github.com/catonooka/nefon/pull/117), [#118](https://github.com/catonooka/nefon/pull/118), [#119](https://github.com/catonooka/nefon/pull/119), [#120](https://github.com/catonooka/nefon/pull/120)) |
| **Alexander Bokovoy** | [@abbra](https://github.com/abbra) | AMD ROCm/HIP backend (`gfx1100`/`gfx1150` RDNA3/3.5 zero-spill WMMA & Quest sparse kernels, `hip_compat` fixes), native DFlash-2 & embedded EXL3 D-Spark drafters with multi-branch tree verify & Multi-Slot D-Spark (Gear 2), native Inkling-2-Mini engine (multi-slot KVarN batching, Fixed-Frame BF16 global KV + `INK2SLOT` v2 / `INK2SESS` v3 `--session-resume`, Host-RAM LRU prefix cache, 614K recall), native **Qwen3.8-Flash-Next 176B** GGUF engine (`qwen4exp`, 19 GGML quant kernels, 3-tier VRAM/RAM/NVMe MoE offload, Vision `mmproj`, hybrid GGUF drafters, pipelined Q4_K WMMA prefill & `Qwen4ExpCancelled` fix), native **Muse-Glimmer-1.5-30B** engine (EXL3 3/4-bit + GGUF `Q4K_T16_KMAJ`/`U16`/`X128` + `GSQ-RCO-GGUF` `IQ_T32 SOA32+KMAJ` fused QKV/FFN decode, register-dequant `BM=128` BF16/rocBLAS & INT8 WMMA `IQ1_S`–`Q8_0` decode/prefill & fused `gate_up_silu`, native GGUF `mmproj` Vision & Video with streaming GPU ViT & `VisionDiskCache`, DoSA++ sparse global attention, native FP16 WMMA + `VGroup` + `SK24` + HIP/CUDA `KV32` TC attention, fused quad BF16 QKV & KVarN prefill dequant, CUDA direct-F32/fused BF16 GEMMs & DFlash-2 FFN/spill fixes, `ActiveSplitK` & fused per-128 norm/quant, single-launch WMMA prefill & fused `attn_combine->i8` + inter-layer norms, multi-slot KVarN+DFlash-2 batching & batched KVarN WMMA LDS fix, async L3 NVMe spill, Host-RAM LRU prefix snapshot cache, `MGS2` compacted `--session-resume` & media-omission suffix reuse, adaptive `B=8/16/32` verify + 3-branch & 5-depth DFlash-2 WMMA tree + lattice-only DF2 graph + 128K N-gram + `T>0` DynamicTree+Echo + `--draft-corpus` + MTP-1, dynamic PHOTON-DSA, KVarN 4-bit KV + 128-aligned SWA checkpoints, live SSE keepalive + incremental tool-call streaming & repeat-loop breaker, RDNA3/3.5 WMMA + CUDA `dp4a` `q8_in`, zero-spill FP16 KVarN WMMA & shared RDNA3 LDS barrier (`NefonGpuProfile`), compact 2-bit IQ2 LDS LUTs + `MAX_M=8` GUS + `IQ_T32` PHOTON BF16 WMMA, smoothed EMA DFlash-2 hysteresis + UMA adaptive `B∈{8,16}`, embedded FR-Spec `d2t` + fused DFlash-2 conv+norm & SWA QKV norm/RoPE, 1M ctx, `SignalWatcher`), cross-engine SRPT chunked-prefill scheduler, PHOTON BM25+MMR lexical selector, atomic `<tools>` pinning & bounded log-mass bias, opt-in `O(1)` `--kv-cache fixed-frame` global KV compaction + shared `FixedFrameSlotController` + `WholeSymbolBloom` spill guard + Orbital Memory rehydration (`52.2 MiB/slot`), `p10/p50/p90` context-bucket scalability telemetry, `scripts/model_performance.py` SSE benchmark harness, double-buffered `SafetensorsLoader` & PCRE2 fast-path, `--doctor`/`--preset auto`/Containerfiles/ops docs, cross-engine `/v1/tokenize` + `/api/logs` + `/api/queue` + `X-Nefon-*` + `--max-queue`, KVarN KV cache (`kvarn-k4v2`/`kvarn-k4v4`) + multi-slot batching (`--max-batch 1..8`), embedded multi-thread Web UI (per-session vs global stats), charts & `--ext-tools` + DDG challenge handling, SSD `mmap` memory savings, `/metrics` ([PR #2](https://github.com/catonooka/nefon/pull/2), [#9](https://github.com/catonooka/nefon/pull/9), [#10](https://github.com/catonooka/nefon/pull/10), [#11](https://github.com/catonooka/nefon/pull/11), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15), [#16](https://github.com/catonooka/nefon/pull/16), [#67](https://github.com/catonooka/nefon/pull/67), [#68](https://github.com/catonooka/nefon/pull/68), [#69](https://github.com/catonooka/nefon/pull/69), [#70](https://github.com/catonooka/nefon/pull/70), [#71](https://github.com/catonooka/nefon/pull/71), [#72](https://github.com/catonooka/nefon/pull/72), [#73](https://github.com/catonooka/nefon/pull/73), [#78](https://github.com/catonooka/nefon/pull/78), [#79](https://github.com/catonooka/nefon/pull/79), [#80](https://github.com/catonooka/nefon/pull/80), [#81](https://github.com/catonooka/nefon/pull/81), [#82](https://github.com/catonooka/nefon/pull/82), [#83](https://github.com/catonooka/nefon/pull/83), [#84](https://github.com/catonooka/nefon/pull/84), [#85](https://github.com/catonooka/nefon/pull/85), [#86](https://github.com/catonooka/nefon/pull/86), [#87](https://github.com/catonooka/nefon/pull/87), [#88](https://github.com/catonooka/nefon/pull/88), [#89](https://github.com/catonooka/nefon/pull/89), [#90](https://github.com/catonooka/nefon/pull/90), [#91](https://github.com/catonooka/nefon/pull/91), [#92](https://github.com/catonooka/nefon/pull/92), [#93](https://github.com/catonooka/nefon/pull/93), [#94](https://github.com/catonooka/nefon/pull/94), [#95](https://github.com/catonooka/nefon/pull/95), [#96](https://github.com/catonooka/nefon/pull/96), [#97](https://github.com/catonooka/nefon/pull/97), [#98](https://github.com/catonooka/nefon/pull/98), [#99](https://github.com/catonooka/nefon/pull/99), [#100](https://github.com/catonooka/nefon/pull/100), [#101](https://github.com/catonooka/nefon/pull/101), [#102](https://github.com/catonooka/nefon/pull/102), [#108](https://github.com/catonooka/nefon/pull/108), [#109](https://github.com/catonooka/nefon/pull/109), [#116](https://github.com/catonooka/nefon/pull/116), [#121](https://github.com/catonooka/nefon/pull/121), [#122](https://github.com/catonooka/nefon/pull/122), [#133](https://github.com/catonooka/nefon/pull/133), [#138](https://github.com/catonooka/nefon/pull/138), [#141](https://github.com/catonooka/nefon/pull/141), [#142](https://github.com/catonooka/nefon/pull/142), [#143](https://github.com/catonooka/nefon/pull/143), [#144](https://github.com/catonooka/nefon/pull/144)) |
| **Benjamin Hornung** | [@BenjaminHornung](https://github.com/BenjaminHornung) | 4-bucket `AdaptiveSpecController`, opt-in `EVICT-lite` adaptive draft-k planner (`NEFON_MTP_EVICT`) & RDNA3 `spec/M1` tuning; EXL3 multi-BPW (`K=1..8`) dense/routed dispatch & 5-bit/8-bit MTP fix; compact KVarN `PrefixRingCache` slots (+88% capacity), zero-copy VRAM prefix skip, batched DMA & sub-block tail snapshots; prefix hit telemetry (`X-Nefon-Prefix-*`, `/api/stats`, `/metrics`) & `CacheScout` async disk-spill prefetch (`POST /v1/cache/prefetch`); HIP RDNA3/4 QSA WMMA fused indexer, Union8 mask-grouping, reg-FP16 `dot2` scorer, `Q_F16_DIRECT` & opt-in symmetric INT8 QSA indexer (`NEFON_QSA_IDX_INT8`, +12.2% prefill); HIP GDN prefill fusions, single-pass HC RMSNorm, multi-WHT, EXL3/MoE prefetch, 6-bit multi-linear Split-K scratch guard & MTP norm+WHT; native PEFT QSA LoRA (`--lora`, `--lora-scale`); RDNA3 zero-spill VGPR cleanup in PLE/QSA/KVarN; Swift-Heretic EXL3 4.08bpw community quant; DFlash2 fused Q8 K/V ingest (`NEFON_DF2_FUSED_KV`); GaaD-lite XML tool jump-forward & `ToolChoiceForce` speculation (`NEFON_GAAD_LITE`); >16K speculation unblock, Windowed Sink+Ring MTP KV cache (`NEFON_MTP_RING`) & opt-in MTP Step-0 QSA indexer reuse (`NEFON_MTP_IDX_REUSE`); HIP M=1 MoE router+top8 & WHT128+gate_up fusion (`NEFON_HIP_FUSE_EPILOGUE`, -40 launches/step); STATETIER Value-Axis INT8 resting GDN imprints (4.24x state slots) & prefix-diff telemetry (`NEFON_STATETIER_INT8`); KVarN Octave `s_PP` K row scaling, split-KV WHT hoist & Sinkhorn LDS determinism fix; PEFT Shared-Expert LoRA across all 40 MoE layers; NanoSpec sub-vocab INT8 MTP LM-head (`NEFON_MTP_NANOSPEC`, +4.5%–9.2% lossless MTP decode); UTF-8 split-dump & sibling-server JSON type-guard HTTP 500 fixes + Web UI `include_usage`; v2 checksummed `PrefixDiskSpill` (`.lock`, `model_fp` isolation, flush ack); native C++20 **Constrained Decoding** (JSON Schema + Qwen4 XML tool grammar, `0.82 µs/tok`) ([PR #17](https://github.com/catonooka/nefon/pull/17), [#18](https://github.com/catonooka/nefon/pull/18), [#19](https://github.com/catonooka/nefon/pull/19), [#20](https://github.com/catonooka/nefon/pull/20), [#21](https://github.com/catonooka/nefon/pull/21), [#23](https://github.com/catonooka/nefon/pull/23), [#40](https://github.com/catonooka/nefon/pull/40), [#41](https://github.com/catonooka/nefon/pull/41), [#43](https://github.com/catonooka/nefon/pull/43), [#47](https://github.com/catonooka/nefon/pull/47), [#49](https://github.com/catonooka/nefon/pull/49), [#51](https://github.com/catonooka/nefon/pull/51), [#53](https://github.com/catonooka/nefon/pull/53), [#54](https://github.com/catonooka/nefon/pull/54), [#56](https://github.com/catonooka/nefon/pull/56), [#57](https://github.com/catonooka/nefon/pull/57), [#58](https://github.com/catonooka/nefon/pull/58), [#59](https://github.com/catonooka/nefon/pull/59), [#61](https://github.com/catonooka/nefon/pull/61), [#74](https://github.com/catonooka/nefon/pull/74), [#75](https://github.com/catonooka/nefon/pull/75), [#76](https://github.com/catonooka/nefon/pull/76), [#77](https://github.com/catonooka/nefon/pull/77), [#103](https://github.com/catonooka/nefon/pull/103), [#104](https://github.com/catonooka/nefon/pull/104)) |
| **Yuriy Filatov** | [@yf](https://github.com/yf) | Configurable `--prefix-ring-gib` & `--photon-front-exact`, PHOTON PrefixRing caching, end-to-end multimodal vision/video pipeline, PHOTON eval harness & CUDA test guards, L2/L3 NVMe prefix disk spill & self-eviction fix, 3-tier KV cache (`--min-vram`, GPU CLOCK-LFU hot cache, 4K Local-Tail Ring, INT8 Tier-2 QSA indexer), PHOTON-LSA episodic memory bank + multi-tenant ACL/KVGov Boundary Salting + `/v1/memory/*` API & Hermes plugins; CUDA `M > 8` speculative verify QSA/GDN rollback fix, `sampler_248k` 32 MiB scratch cap & verify CUDA Graph OOM guard; opt-in In-Graph Zero-Copy MoE Cache (`--moe-cache-fit`, `--moe-cache-mib`) for HyperFold EXL3 & Qwen4Exp GGUF ([PR #1](https://github.com/catonooka/nefon/pull/1), [#3](https://github.com/catonooka/nefon/pull/3), [#7](https://github.com/catonooka/nefon/pull/7), [#8](https://github.com/catonooka/nefon/pull/8), [#44](https://github.com/catonooka/nefon/pull/44), [#45](https://github.com/catonooka/nefon/pull/45), [#46](https://github.com/catonooka/nefon/pull/46), [#60](https://github.com/catonooka/nefon/pull/60), [#66](https://github.com/catonooka/nefon/pull/66)) |
| **Simon Epstein** | [@simonepstein](https://github.com/simonepstein) | NVIDIA CUDA build & runtime fixes (`iq_t32_tile_index` cross-backend visibility in `ggml_quants.cu`, 8-byte-safe `mg_store_f4_a8`/`mg_load_f4_a8` split-K partial helpers fixing Muse-Glimmer `misaligned address` crashes on CUDA) ([PR #106](https://github.com/catonooka/nefon/pull/106), [#107](https://github.com/catonooka/nefon/pull/107), [#112](https://github.com/catonooka/nefon/pull/112)) |
| **elderorb** | [@ElderOrb](https://github.com/ElderOrb) | Windows AMD ROCm/HIP backend port (`win_compat.hpp`, `VirtualAlloc`/`CreateFileMapping` arenas & loaders, MSVC CRT disk spill, Winsock `inet_aton` SSRF shim, verified on Radeon 8060S `gfx1151`) ([PR #14](https://github.com/catonooka/nefon/pull/14)) |
| **Tai** | [@taiveo3au-netizen](https://github.com/taiveo3au-netizen) | 1× RTX 3090 Ti / Threadripper PRO 5975WX community hardware report (225 W vs 350 W power scaling, cold prefill up to 174K, multi-turn TTFT, multi-needle recall) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |

## Credits

- **[turboderp](https://github.com/turboderp) and the [exllamav3](https://github.com/turboderp/exllamav3) contributors** — EXL3 quantization format (`mul1` codebook, WHT-128 Hadamard transforms) and reference specifications implemented natively in `nefon/`.
- **Qwen Team (Alibaba Cloud)** — Qwen4-35B-A3B, Qwen3.8-Flash-Next 176B, and Qwen3.8-27B architectures.
- **DeepSeek AI** — DeepSeek-V4.1-Flash-1214 architecture, base weights, FP8 Engram tables, MLA/DSA sparse attention, and DSML tool-calling format.
- **[Mia-AiLab](https://huggingface.co/Mia-AiLab)** — Base `EXL3 v3 2.9 bpw` (`mul1`, `cal_v3.1`) quantization of DeepSeek-V4.1-Flash-1214 (`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`) upon which Antigravity v6 is built.
- **Tencent's DSpine & [AngelSlim](https://github.com/Tencent/AngelSlim) teams** — DSpine ([arXiv:2609.36173](https://arxiv.org/abs/2609.36173)) and AngelSpec / DFly speculative decoding lineage.
- **[z-lab](https://github.com/z-lab/dflash)** — DFlash / DFlash2 block-diffusion drafter architecture.
- **Fujitsu / PHOTON authors** (Ichikawa et al.), **Flash Linear Attention** ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)), **Leviathan et al.** ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), **Xiao et al.** (StreamingLLM, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)), **Fu et al.** (LazyLLM, [arXiv:2407.14057](https://arxiv.org/abs/2407.14057)), and third-party libraries ([cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [BLAKE3](https://github.com/BLAKE3-team/BLAKE3), [PCRE2](https://github.com/PCRE2Project/pcre2)) — see [nefon/README.md#credits--acknowledgments](nefon/README.md#credits--acknowledgments) for full attribution.

## License

MIT — see [LICENSE](LICENSE). No model weights or adapter binaries are included in this repository.
