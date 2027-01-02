#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hyperfold_config.hpp"

namespace hf {

struct Exl3Linear;

// Cached environment toggles for NanoSpec Sub-Vocab MTP LM-Head (arXiv:2605.26444):
//   NEFON_MTP_NANOSPEC      (default 0; =1 enables; =0 keeps exact baseline path untouched)
//   NEFON_MTP_NANOSPEC_CAP  (default 3072; rounded to multiple of 128, clamped [512, 8192])
//   NEFON_MTP_NANOSPEC_CORE (optional static core size; default min(cap/2, 2048) clamped [256, cap/2])
bool mtp_nanospec_env_enabled();
int  mtp_nanospec_env_cap();
int  mtp_nanospec_normalize_cap(int raw_cap);
int  mtp_nanospec_default_core(int cap);
int  mtp_nanospec_env_core(int cap);

// Active GPU INT8 sub-vocab LM-head + Host RAM full-vocab INT8 shadow table.
// Cuts MTP draft LM-head VRAM traffic from 363.75 MiB (6-bpw 248K) to <= 6.0 MiB (3072 x 2048 INT8),
// remaining 100% lossless because Target Verify still evaluates the full exact 248,320-vocab lm_head.
struct MtpNanoSpecHead {
    static constexpr int    DEFAULT_CAP       = 3072;
    static constexpr int    MIN_CAP           = 512;
    static constexpr int    MAX_CAP           = 8192;
    static constexpr int    DEFAULT_CORE_SIZE = 512;
    static constexpr size_t SCRATCH_BYTES_MIN = 32768; // 32 KiB scratch for launch_mtp_nanospec_argmax

    // Active GPU sub-vocab buffers (owned via cudaMalloc, freed by destroy()/release()):
    int8_t*  d_w_i8             = nullptr; // [cap, hidden_size] symmetric per-row INT8
    float*   d_scales           = nullptr; // [cap] FP32 per-row scale (amax / 127.0f)
    int32_t* d_active_to_global = nullptr; // [cap] global vocab token ID per active slot

    int vocab_size        = 0;
    int hidden_size       = 0;
    int cap               = 0;
    int static_core_count = 0;
    int active_count      = 0;
    int fifo_cursor       = 0;

    // Full-vocab quantized shadow table stored strictly in Host RAM (ZERO permanent VRAM!):
    std::vector<int8_t> h_w_i8;   // [vocab_size, hidden_size] (~485 MiB for 248,320 x 2048)
    std::vector<float>  h_scales; // [vocab_size] (~970 KiB)

    // O(1) host lookup tables for deduplication and FIFO replacement in [static_core_count .. cap):
    std::vector<int32_t> global_to_slot; // [vocab_size], -1 if not currently in active GPU sub-vocab
    std::vector<int32_t> slot_to_global; // [cap], -1 if slot empty

    // Pinned host staging ring for asynchronous H2D row uploads (falls back to pageable if needed):
    int8_t*     h_stage_w_i8    = nullptr; // [stage_cap, hidden_size]
    float*      h_stage_scales  = nullptr; // [stage_cap]
    int32_t*    h_stage_gids    = nullptr; // [stage_cap]
    int         stage_cap       = 0;
    int         stage_cursor    = 0;
    bool        stage_pinned      = false;
    cudaEvent_t ev_stage_done     = nullptr;
    cudaStream_t last_stage_stream = nullptr;
    bool        stage_in_flight   = false;

    MtpNanoSpecHead() = default;
    ~MtpNanoSpecHead() { destroy(); }
    MtpNanoSpecHead(const MtpNanoSpecHead&) = delete;
    MtpNanoSpecHead& operator=(const MtpNanoSpecHead&) = delete;

    bool valid() const {
        return d_w_i8 != nullptr && d_scales != nullptr && d_active_to_global != nullptr &&
               vocab_size > 0 && hidden_size > 0 && cap > 0 && active_count > 0;
    }

    size_t gpu_vram_bytes() const {
        if (d_w_i8 == nullptr || cap <= 0 || hidden_size <= 0) return 0;
        return static_cast<size_t>(cap) * static_cast<size_t>(hidden_size) * sizeof(int8_t)
             + static_cast<size_t>(cap) * sizeof(float)
             + static_cast<size_t>(cap) * sizeof(int32_t);
    }

    // Fill initial [0 .. min(target_core, cap/2)) slots with common valid token IDs and upload to GPU.
    void seed_static_core(cudaStream_t stream = nullptr, int target_core = DEFAULT_CORE_SIZE);

    // Scan `ids[0..n-1]`, deduplicate in O(1), insert/FIFO-evict in [static_core_count .. cap),
    // and asynchronously copy ONLY new/replaced slots to GPU (zero host stall when all tokens cached).
    // Returns the number of newly inserted/replaced slot writes.
    int ingest_tokens(const int64_t* ids, int n, cudaStream_t stream = nullptr);

    // Free host shadow table, staging buffers, and active GPU buffers cleanly (idempotent).
    void destroy();
    void release() { destroy(); }

private:
    void upload_slot_range(int slot_begin, int count, cudaStream_t stream);
};

// Load-time builder:
//   - When force_enable == false, checks cached NEFON_MTP_NANOSPEC (returns false noop when 0).
//   - Reuses exl3_dequant_wht_svh_f16_kernel in small chunked GPU batches (~10 MiB FP16 temp, freed right after)
//     to build the host INT8 shadow table, allocates the active GPU sub-vocab, and seeds the static core.
bool build_mtp_nanospec_head(
    const Exl3Linear& lm_head,
    MtpNanoSpecHead& head,
    cudaStream_t stream = nullptr,
    int cap_override = 0,
    bool force_enable = false,
    int core_override = -1
);

// Runtime NanoSpec sub-vocab argmax:
//   x_f16 [K] -> lm_head.suh + WHT-128 -> symmetric INT8 activation quantize ->
//   portable INT8 __dp4a GEMV over head.active_count rows -> 2-stage GPU Tile-Argmax
//   mapping active slot -> head.d_active_to_global[slot] -> d_out_tok_i32[0].
//   Optional d_out_logits_debug [head.active_count] stores per-slot FP32 logits when non-null.
void launch_mtp_nanospec_argmax(
    const half* x_f16,
    const Exl3Linear& lm_head,
    const MtpNanoSpecHead& head,
    int32_t* d_out_tok_i32,
    float* d_scratch,
    cudaStream_t stream,
    float* d_out_logits_debug = nullptr
);

// Runtime NanoSpec sub-vocab multi-row Top-16 for DFlash-2 (1 <= M <= 7):
//   Projects x_f16 [M, K] over head.active_count rows via INT8 __dp4a GEMM and extracts exact
//   top-16 (global_token_id = d_active_to_global[slot], logit) into d_cand_ids [M, 16] / d_cand_vals [M, 16].
void launch_mtp_nanospec_topk16(
    const half* x_f16,
    const Exl3Linear& lm_head,
    const MtpNanoSpecHead& head,
    int32_t* d_cand_ids,
    float* d_cand_vals,
    float* d_logits_sub,
    float* d_scratch,
    int M,
    cudaStream_t stream
);

} // namespace hf
