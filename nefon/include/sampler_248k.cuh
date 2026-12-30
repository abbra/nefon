#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "hyperfold_config.hpp"

namespace hf {

struct SamplingParams {
    float temperature = 0.0f; // <= 1e-5f -> exact greedy argmax!
    float top_p       = 1.0f; // (0, 1]
    int   top_k       = 0;    // <= 0 -> disabled
    uint64_t seed     = 42;
};

struct SpeculativeAcceptResult {
    int num_accepted_drafts = 0; // a in [0..K]
    int num_emitted = 1;         // a + 1 in [1..K+1]
    bool skipped_to_m1 = false;  // true when confidence-gated fast-skip ran M=1 instead of verify
    int64_t emitted_tokens[16] = {};
};

// Pure GPU 248,320-vocab Mathematically Lossless Sampler & Speculative Verifier (Philox-4x32-10).
// - Supports greedy (T=0) and stochastic (T>0, top-p, top-k) sampling directly on GPU!
// - Supports BOTH dense full-vocab drafter probs `q_full[K, 248320]` (M2 MTP) AND sparse
//   FlashHead-32K drafter probs `q_sub[K, 32768] + sub_to_full[32768]` (M3 DFly2), always
//   evaluating the residual `max(0, p - q)` across ALL 248,320 target vocabulary tokens!
void launch_sample_single_248k(
    const float* d_logits,       // [248320] FP32
    const SamplingParams& params,
    uint64_t step_counter,
    void* d_scratch,             // >= 4 MiB
    int64_t* d_out_token,        // [1]
    cudaStream_t stream
);

// Evaluate exact Leviathan speculative acceptance for K draft tokens against (K+1) target
// logit rows `[K+1, 248320]`.
//   - If `d_draft_probs_full != nullptr`: uses full-vocab draft probs `[K, 248320]` (or greedy if T<=1e-5).
//   - Else if `d_draft_probs_sub != nullptr`: uses sparse FlashHead-32K probs `[K, sub_vocab]` mapped by `d_sub_to_full[sub_vocab]`.
//   - Else (greedy / point-mass draft): treats draft distribution as one-hot at `d_draft_tokens[i]` (exact greedy verify when T<=1e-5!).
void launch_speculative_verify_248k(
    const float* d_target_logits,     // [K + 1, 248320] FP32
    const int64_t* d_draft_tokens,    // [K]
    const float* d_draft_probs_full,  // [K, 248320] or nullptr
    const float* d_draft_probs_sub,   // [K, sub_vocab] or nullptr
    const int32_t* d_sub_to_full,     // [sub_vocab] (or [K, sub_vocab] when per_slot_sub_ids=true) or nullptr
    int sub_vocab,
    int K,
    const SamplingParams& params,
    uint64_t step_counter,
    void* d_scratch,                  // >= 16 MiB
    int32_t* d_out_num_accepted,      // [1] GPU output: a in 0..K
    int64_t* d_out_emitted_tokens,    // [K + 1] GPU output: accepted drafts + bonus/correction token
    cudaStream_t stream,
    bool per_slot_sub_ids = false
);

// Constrained-decoding bitmask: set every logit whose `d_bitmask` bit is clear to
// -INFINITY in one coalesced pass (`ceil(vocab_size / 32)` uint32 words, i.e.
// 31 KiB for the 248,320-token vocabulary). `d_bitmask == nullptr` returns
// immediately, so an unconstrained step costs zero. Runs in ~2-5 us on gfx1100.
void launch_apply_token_bitmask(
    float* d_logits,
    const uint32_t* d_bitmask,
    int vocab_size,
    cudaStream_t stream
);

} // namespace hf
