# Nefon Inference Engine — Architecture Upgrades & Experiments Roadmap

Tracked engineering tasks and R&D experiments mapped against the **`v0.4.13`** codebase.
Want to pick up an item? Comment on its GitHub Issue to claim it and review [`CONTRIBUTING.md`](CONTRIBUTING.md) for our cross-backend (CUDA + ROCm/HIP) and quality-gate requirements (CTest parity, KL Divergence, Verbatim Copy-Context, and Live Tool-Call checks).

## Summary Index

| Issue | Priority | Baseline Status (`v0.4.13`) | Area / Labels | Title |
| :--- | :---: | :---: | :--- | :--- |
| [#24](https://github.com/catonooka/nefon/issues/24) | **P0** | DONE (`v0.7.14`, [PR #124](https://github.com/catonooka/nefon/pull/124)) | `enhancement`, `photon`, `accuracy` | feat(photon): Implement Exact-Tail and Entropy-Gated PHOTON compression (dynamic 1:1 / 4:1 / 8:1 ratios) |
| [#25](https://github.com/catonooka/nefon/issues/25) | **P1** | DONE (`v0.7.17`, [PR #127](https://github.com/catonooka/nefon/pull/127)) | `enhancement`, `photon`, `tooling` | feat(photon): Add on-device CLI self-calibration tool for checkpoint-specific `.hfp` adapters |
| [#26](https://github.com/catonooka/nefon/issues/26) | **P0** | DONE (`PR #120`) | `enhancement`, `kernels`, `quantization` | feat(exl3): Support EXL3 `mul1` half-bit and per-module mixed-bitrate checkpoints |
| [#27](https://github.com/catonooka/nefon/issues/27) | **P0** | 90% DONE in `v0.4.13` | `performance`, `rocm`, `kernels` | perf(hip): Complete RDNA3/4 `sudot4` INT8 intrinsics, `gfx1200` RDNA4 verification, and `kvarn_kv` ROCm parity |
| [#28](https://github.com/catonooka/nefon/issues/28) | **P1** | DONE (`PR #118`) | `performance`, `kernels` | perf(kernels): Fuse 4-stream HyperConnections (gated residual) with block-scaled FP8 residual storage |
| [#29](https://github.com/catonooka/nefon/issues/29) | **P0** | DONE (`PR #119`) | `performance`, `cuda`, `rocm` | perf(runtime): Extend 40-layer CUDA/HIP Graph capture to `--mtp` draft loops, bucketed verify widths, and TPOT jitter metrics |
| [#30](https://github.com/catonooka/nefon/issues/30) | **P0** | DONE (`PR #117`) | `performance`, `memory` | perf(memory): Implement Layer-0 lookahead async `io_uring` NVMe prefetch for 20.5B/51B Engram (PLE) tables |
| [#31](https://github.com/catonooka/nefon/issues/31) | **P1** | DONE (`PR #43, #44`) | `enhancement`, `memory`, `long-context` | feat(kv-cache): Decouple QSA Compressed Index Keys (L1 VRAM) from unselected Main KV (L2 Host RAM) for 512K–1M context |
| [#32](https://github.com/catonooka/nefon/issues/32) | **P2** | DONE (`v0.7.20`, [PR #130](https://github.com/catonooka/nefon/pull/130)) | `experiment`, `memory`, `prefix-cache` | feat(kv-cache): Experiment with Attention-Matching KV compaction for L2/L3 prefix spills |
| [#33](https://github.com/catonooka/nefon/issues/33) | **P1** | DONE (`v0.7.16`, [PR #126](https://github.com/catonooka/nefon/pull/126)) | `enhancement`, `speculative-decoding` | feat(spec): Standalone EXL3 MTP quantizer/exporter, PrefixRing MTP catch-up, and drafter benchmark matrix |
| [#34](https://github.com/catonooka/nefon/issues/34) | **P1** | DONE (`v0.7.18`, [PR #128](https://github.com/catonooka/nefon/pull/128)) | `experiment`, `speculative-decoding`, `performance` | perf(spec): Add recursive self-distillation drafter sweeps and expert-coalesced tree verification |
| [#35](https://github.com/catonooka/nefon/issues/35) | **P2** | DONE (`v0.7.15`, [PR #125](https://github.com/catonooka/nefon/pull/125)) | `enhancement`, `serving`, `performance` | feat(serving): Add Copy-on-Write GDN state and refcounted paged QSA KV to continuous micro-batching (`B=2..8`) |
| [#36](https://github.com/catonooka/nefon/issues/36) | **P1** | DONE (`PR #76`) | `enhancement`, `tool-calling`, `serving` | feat(serving): Integrate zero-overhead CPU-async FSM constrained decoding for JSON Schema and tool calls |
| [#37](https://github.com/catonooka/nefon/issues/37) | **P2** | DONE (`v0.7.19`, [PR #129](https://github.com/catonooka/nefon/pull/129)) | `enhancement`, `offload`, `compatibility` | feat(offload): Support cold-expert CPU offloading for 16 GB GPUs and `config.json`-driven EXL3 model loading |
| [#38](https://github.com/catonooka/nefon/issues/38) | **P1** | DONE (`PR #114`) | `benchmark`, `ci`, `documentation` | bench(quality): Publish unified automated quality and latency matrix (`KLD, Perplexity, RULER, LongCodeBench`) |

## 1. PHOTON Prefill & Long-Context Fidelity

- [x] **[#24](https://github.com/catonooka/nefon/issues/24) — [P0] feat(photon): Implement Exact-Tail and Entropy-Gated PHOTON compression (dynamic 1:1 / 4:1 / 8:1 ratios)** *(DONE in `v0.7.14`, [PR #124](https://github.com/catonooka/nefon/pull/124))*
  - **Labels:** `P0`, `enhancement`, `photon`, `accuracy`
  - **Target:** Retain **>= 98%** variable-name and line-number accuracy vs. uncompressed lossless baseline on **LongCodeBench 128K** while sustaining **> 5,500 tok/s** cold prefill on a single 24 GB GPU.
- [x] **[#25](https://github.com/catonooka/nefon/issues/25) — [P1] feat(photon): Add on-device CLI self-calibration tool for checkpoint-specific `.hfp` adapters** *(DONE in `v0.7.17`, [PR #127](https://github.com/catonooka/nefon/pull/127))*
  - **Labels:** `P1`, `enhancement`, `photon`, `tooling`
  - **Target:** Complete calibration in **< 10 minutes** on a single **24 GB GPU** (CUDA or ROCm) without BF16 base weights, eliminating distribution drift on community fine-tunes and quants (e.g., `MACaQ-R-EXL3`, `Heretic`, `Mia-AiLab`).

## 2. EXL3 Kernels, ROCm/HIP & Graph Execution

- [x] **[#26](https://github.com/catonooka/nefon/issues/26) — [P0] feat(exl3): Support EXL3 `mul1` half-bit and per-module mixed-bitrate checkpoints** *(DONE via PR #120)*
  - **Labels:** `P0`, `enhancement`, `kernels`, `quantization`
  - **Target:** Load community `mul1` mixed-bit quants (such as `5.12 bpw` mixed builds and `3.5 bpw`-expert builds) natively with lower KLD than MCG at equal VRAM footprint and **+10–15%** single-stream decode throughput when routed experts use lower bpw.
- [ ] **[#27](https://github.com/catonooka/nefon/issues/27) — [P0] perf(hip): Complete RDNA3/4 `sudot4` INT8 intrinsics, `gfx1200` RDNA4 verification, and `kvarn_kv` ROCm parity** *(90% DONE in `v0.4.13`)*
  - **Labels:** `P0`, `performance`, `rocm`, `kernels`
  - **Target:** Clean multi-arch HIP build across `gfx1100;gfx1150;gfx1200`, `0 B` register spill, `test_kvarn_kv` + all GPU parity tests green on ROCm without exclusions, and 100% live tool-calling + UTF-8 regression pass.
- [x] **[#28](https://github.com/catonooka/nefon/issues/28) — [P1] perf(kernels): Fuse 4-stream HyperConnections (gated residual) with block-scaled FP8 residual storage** *(DONE via PR #118)*
  - **Labels:** `P1`, `performance`, `kernels`
  - **Target:** Achieve **+8–12%** `batch=1` decode throughput improvement from reduced global-memory activation traffic while keeping **`mean_KL < 0.001`** against the FP32-stream baseline.
- [x] **[#29](https://github.com/catonooka/nefon/issues/29) — [P0] perf(runtime): Extend 40-layer CUDA/HIP Graph capture to `--mtp` draft loops, bucketed verify widths, and TPOT jitter metrics** *(DONE via PR #119)*
  - **Labels:** `P0`, `performance`, `cuda`, `rocm`
  - **Target:** Eliminate remaining eager CPU launch gaps during `--mtp` and adaptive speculative decoding, demonstrably tightening `p99 - p50` token-to-token latency jitter and improving peak `batch=1` decode `tok/s`.

## 3. Hybrid Memory Tiering (GDN + QSA + Engram/PLE)

- [x] **[#30](https://github.com/catonooka/nefon/issues/30) — [P0] perf(memory): Implement Layer-0 lookahead async `io_uring` NVMe prefetch for 20.5B/51B Engram (PLE) tables** *(DONE via PR #117)*
  - **Labels:** `P0`, `performance`, `memory`
  - **Target:** Reduce Layer-2 PLE lookup stall to **~0 ms** (`< 0.15 ms` synchronization wait) even when running `--mmap-ngram` directly from cold NVMe storage.
- [x] **[#31](https://github.com/catonooka/nefon/issues/31) — [P1] feat(kv-cache): Decouple QSA Compressed Index Keys (L1 VRAM) from unselected Main KV (L2 Host RAM) for 512K–1M context** *(DONE via PR #43 & #44)*
  - **Labels:** `P1`, `enhancement`, `memory`, `long-context`
  - **Target:** Enable lossless **512K–1M** context execution on a single **24 GB GPU** (without lossy Mode B compaction) with **< 20%** decode throughput drop and 100% needle recall.
- [x] **[#32](https://github.com/catonooka/nefon/issues/32) — [P2] feat(kv-cache): Experiment with Attention-Matching KV compaction for L2/L3 prefix spills** *(DONE in `v0.7.20`, [PR #130](https://github.com/catonooka/nefon/pull/130))*
  - **Labels:** `P2`, `experiment`, `memory`, `prefix-cache`
  - **Target:** Cut L2 RAM and L3 NVMe prefix spill footprint by **4–8x** while preserving RULER multi-needle retrieval scores within **< 1%** of uncompacted KVarN spills.

## 4. Speculative Decoding, Native MTP & Drafter Calibration

- [x] **[#33](https://github.com/catonooka/nefon/issues/33) — [P1] feat(spec): Standalone EXL3 MTP quantizer/exporter, PrefixRing MTP catch-up, and drafter benchmark matrix** *(DONE in `v0.7.16`, [PR #126](https://github.com/catonooka/nefon/pull/126))*
  - **Labels:** `P1`, `enhancement`, `speculative-decoding`
  - **Target:** Load standalone `~430 MB` EXL3 MTP sidecars cleanly on any checkpoint and publish measured wall-clock `tok/s` + acceptance-rate gains across codegen and `<think>` workloads on CUDA & HIP.
- [x] **[#34](https://github.com/catonooka/nefon/issues/34) — [P1] perf(spec): Add recursive self-distillation drafter sweeps and expert-coalesced tree verification** *(DONE in `v0.7.18`, [PR #128](https://github.com/catonooka/nefon/pull/128))*
  - **Labels:** `P1`, `experiment`, `speculative-decoding`, `performance`
  - **Target:** Increase mean draft acceptance rate by **+10–15%** on quantized EXL3 checkpoints without increasing unique routed-expert weight reads per verification step, translating directly into net wall-clock `tok/s` gains.

## 5. Multi-Agent Serving, Partial Offload & Reproducible Benchmarks

- [x] **[#35](https://github.com/catonooka/nefon/issues/35) — [P2] feat(serving): Add Copy-on-Write GDN state and refcounted paged QSA KV to continuous micro-batching (`B=2..8`)** *(DONE in `v0.7.15`, [PR #125](https://github.com/catonooka/nefon/pull/125))*
  - **Labels:** `P2`, `enhancement`, `serving`, `performance`
  - **Target:** Achieve **>= 2.5x** aggregate decode throughput across **4 concurrent shared-prefix agent streams** compared to sequential `batch=1` execution while avoiding duplicate prefix VRAM allocation.
- [x] **[#36](https://github.com/catonooka/nefon/issues/36) — [P1] feat(serving): Integrate zero-overhead CPU-async FSM constrained decoding for JSON Schema and tool calls** *(DONE via PR #76)*
  - **Labels:** `P1`, `enhancement`, `tool-calling`, `serving`
  - **Target:** Guarantee **100% strict JSON Schema conformance** on complex tool calls and structured outputs (`temperature=0.0` and `0.7`) with **0 ms** measurable decode latency overhead (`< 0.05 ms` delta).
- [x] **[#37](https://github.com/catonooka/nefon/issues/37) — [P2] feat(offload): Support cold-expert CPU offloading for 16 GB GPUs and `config.json`-driven EXL3 model loading** *(DONE in `v0.7.19`, [PR #129](https://github.com/catonooka/nefon/pull/129))*
  - **Labels:** `P2`, `enhancement`, `offload`, `compatibility`
  - **Target:** Run `Qwen4-35B-A3B` EXL3 4bpw smoothly within a **16 GB VRAM** budget (e.g., RTX 4060 Ti 16 GB / RTX 4080 / RX 7800 XT) and dynamically load compatible `config.json` variants without recompilation.
- [x] **[#38](https://github.com/catonooka/nefon/issues/38) — [P1] bench(quality): Publish unified automated quality and latency matrix (`KLD, Perplexity, RULER, LongCodeBench`)** *(DONE via PR #114)*
  - **Labels:** `P1`, `benchmark`, `ci`, `documentation`
  - **Target:** Any contributor or CI GPU runner can execute **one command** to verify `CONTRIBUTING.md` PR quality gates and generate a reproducible release benchmark table covering KLD, PPL, RULER up to 256K+, and LongCodeBench.
