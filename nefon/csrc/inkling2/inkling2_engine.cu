#include "inkling2_engine.hpp"
#include "bounded_log_mass_bias.hpp"
#include "inkling2_kernels.cuh"
#include "inkling2_moe.cuh"
#include "kernel_contract.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace hf {
namespace inkling2 {

namespace {

#define HF_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t _st = (call);                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error(std::string("cuBLAS/hipBLAS error at ") +    \
                                     __FILE__ + ":" + std::to_string(__LINE__) +  \
                                     " status=" + std::to_string(int(_st)));      \
        }                                                                         \
    } while (0)

__global__ void embed_lookup_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int vocab_size)
{
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tokens || i >= hidden_size) return;
    int32_t tid = token_ids[t];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    out[(size_t)t * hidden_size + i] = embed_table[(size_t)tid * hidden_size + i];
}

} // namespace

Inkling2Engine::~Inkling2Engine() {
    release();
}

void Inkling2Engine::release() {
    for (int k = 0; k <= MAX_VERIFY_K; ++k) {
        if (verify_graph_execs_[k]) {
            (void)cudaGraphExecDestroy(verify_graph_execs_[k]);
            verify_graph_execs_[k] = nullptr;
        }
        if (verify_graphs_[k]) {
            (void)cudaGraphDestroy(verify_graphs_[k]);
            verify_graphs_[k] = nullptr;
        }
    }
    for (int b = 0; b <= MAX_BATCH_SLOTS; ++b) {
        if (batch_graph_execs_[b]) {
            (void)cudaGraphExecDestroy(batch_graph_execs_[b]);
            batch_graph_execs_[b] = nullptr;
        }
        if (batch_graphs_[b]) {
            (void)cudaGraphDestroy(batch_graphs_[b]);
            batch_graphs_[b] = nullptr;
        }
        for (int m = 0; m <= MAX_VERIFY_K; ++m) {
            if (batch_verify_graph_execs_[b][m]) {
                (void)cudaGraphExecDestroy(batch_verify_graph_execs_[b][m]);
                batch_verify_graph_execs_[b][m] = nullptr;
            }
            if (batch_verify_graphs_[b][m]) {
                (void)cudaGraphDestroy(batch_verify_graphs_[b][m]);
                batch_verify_graphs_[b][m] = nullptr;
            }
        }
    }
    max_batch_slots_ = 1;
    slot_kv_cap_ = 0;
    for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
        slot_pos_[s] = 0;
        slot_cursors_[s].reset();
        slot_compaction_count_[s] = 0;
    }
    active_prefill_slot_ = 0;
    use_fixed_frame_ = false;
    n_global_layers_ = 0;
    ff_layer_stride_tokens_ = 0;
    d_ff_global_k_ = nullptr;
    d_ff_global_v_ = nullptr;
    d_ff_gist_mass_ = nullptr;
    d_swa_pos_ = nullptr;
    d_batch_swa_pos_ = nullptr;
    ff_total_compactions_ = 0;
    ff_total_evicted_tokens_ = 0;
    if (decode_graph_exec_) {
        (void)cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
        (void)cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (stream_) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    logical_states_.clear();
    schedule_.clear();
    arena_.release();
    cur_pos_ = 0;
}

void Inkling2Engine::init(const std::string& model_dir, const Inkling2EngineOptions& opts) {
    release();
    opts_ = opts;

    HF_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    HF_CUBLAS_CHECK(cublasCreate(&cublas_));
    HF_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

    arena_.init(opts_.device_id, opts_.vram_budget_bytes);
    weights_.load(model_dir, arena_, stream_);

    const auto& cfg = weights_.cfg;
    schedule_ = cfg.build_schedule();

    const int H = cfg.hidden_size;
    const int H_q = cfg.num_attention_heads;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const int T = opts_.max_chunk_tokens;

    // Allocate per-logical-layer KV caches and conv states (48 logical layers)
    const char* env_ff = std::getenv("NEFON_FIXED_FRAME_KV");
    const bool ff_explicit_off = (env_ff != nullptr && env_ff[0] != '\0' && std::atoi(env_ff) == 0);
    use_fixed_frame_ = !ff_explicit_off &&
                       (opts_.fixed_frame_kv || hf::fixed_frame::fixed_frame_env_enabled()) &&
                       (D == 128);
    if (use_fixed_frame_) {
        opts_.int8_global_kv = false;
        opts_.kvarn_mode = kvarn::KVarNMode::OFF;
        sparse_global_kv_ = false;
    } else {
        if (opts_.kvarn_mode == kvarn::KVarNMode::OFF) {
            if (const char* env_kv = std::getenv("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
                kvarn::KVarNMode parsed = kvarn::KVarNMode::OFF;
                if (kvarn::parse_kvarn_mode(env_kv, parsed)) {
                    opts_.kvarn_mode = parsed;
                }
            }
        }
        if (const char* env_bf16_kv = std::getenv("NEFON_INK2_BF16_KV"); env_bf16_kv && env_bf16_kv[0] == '1') {
            opts_.int8_global_kv = false;
            opts_.kvarn_mode = kvarn::KVarNMode::OFF;
        }
        sparse_global_kv_ = true;
        if (const char* env_sp = std::getenv("NEFON_INK2_SPARSE_KV"); env_sp && env_sp[0] == '0') {
            sparse_global_kv_ = false;
        }
    }
    const bool use_kvarn_global = !use_fixed_frame_ && (opts_.kvarn_mode != kvarn::KVarNMode::OFF) && (D == 128);
    n_global_layers_ = 0;
    for (const auto& sl : schedule_) {
        if (!sl.is_local) ++n_global_layers_;
    }
    {
        int req_batch = opts_.max_batch_slots;
        if (req_batch == 0) {
            if (const char* env_mb = std::getenv("NEFON_MAX_BATCH"); env_mb && env_mb[0]) {
                req_batch = std::atoi(env_mb);
            }
        }
        const bool batch_supported = (use_kvarn_global || opts_.int8_global_kv || use_fixed_frame_) &&
                                     (D == 128) && (opts_.max_seq_len >= 4096);
        if (!batch_supported) {
            max_batch_slots_ = 1;
        } else {
            if (req_batch == 0) {
                cudaDeviceProp prop{};
                (void)cudaGetDeviceProperties(&prop, opts_.device_id);
                if (use_fixed_frame_) {
                    req_batch = (prop.integrated == 0 && opts_.max_seq_len >= 8192) ? 2 : 1;
                } else {
                    req_batch = (prop.integrated == 0 && opts_.max_seq_len >= 8192) ? 4 : 1;
                }
            }
            max_batch_slots_ = std::clamp(req_batch, 1, MAX_BATCH_SLOTS);
            if (!use_fixed_frame_) {
                const int slot_align = use_kvarn_global ? 128 : 64;
                const int per_slot = (opts_.max_seq_len / max_batch_slots_) & ~(slot_align - 1);
                if (per_slot < 1024) max_batch_slots_ = 1;
            }
        }
        if (use_fixed_frame_) {
            ff_cfg_ = hf::fixed_frame::FixedFrameConfig::from_env(opts_.fixed_frame_cfg);
            const size_t kv_page_bytes_128tok =
                128ULL * static_cast<size_t>(std::max(1, n_global_layers_)) *
                2ULL * static_cast<size_t>(H_kv) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);
            // Reserve non-global-KV arena allocations (SWA rings, conv states, chunk scratch, snaps)
            // before auto-tiering; auto_tier_for_vram adds its own 1.0..2.0 GiB drafter/headroom margin.
            const int n_swa = static_cast<int>(schedule_.size()) - n_global_layers_;
            const size_t swa_ring_per_slot =
                static_cast<size_t>(n_swa) * 2ULL *
                static_cast<size_t>(cfg.sliding_window_size + std::max(opts_.max_chunk_tokens, 2048)) *
                static_cast<size_t>(H_kv) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);
            const size_t non_kv_reserve =
                static_cast<size_t>(max_batch_slots_ + NUM_PREFIX_SNAPS) * swa_ring_per_slot + (512ULL << 20);
            const size_t avail_for_kv = (arena_.capacity() > arena_.used() + non_kv_reserve)
                ? (arena_.capacity() - arena_.used() - non_kv_reserve) : 0ULL;
            if (hf::fixed_frame::FixedFrameConfig::auto_tier_for_vram(
                    ff_cfg_, avail_for_kv, max_batch_slots_, kv_page_bytes_128tok)) {
                std::printf("[Inkling2Engine] Fixed-Frame auto-tiered to %d tok/slot "
                            "(anchor=%d gist=%d recalled=%d bridge=%d window=%d, slots=%d, avail=%.2f GiB)\n",
                            ff_cfg_.frame_cap(), ff_cfg_.anchor_cap, ff_cfg_.gist_cap,
                            ff_cfg_.recalled_cap, ff_cfg_.bridge_cap, ff_cfg_.window_cap,
                            max_batch_slots_, double(avail_for_kv) / (1024.0 * 1024.0 * 1024.0));
            }
            slot_kv_cap_ = ff_cfg_.frame_cap();
            ff_layer_stride_tokens_ = static_cast<size_t>(max_batch_slots_) * static_cast<size_t>(slot_kv_cap_);
        } else {
            // Auto-clamp max_seq_len so global KV + SWA/conv/scratch + reserved drafter bytes fit inside arena_.
            if (opts_.reserve_drafter_bytes > 0) {
                const int n_swa = static_cast<int>(schedule_.size()) - n_global_layers_;
                const size_t swa_ring_per_slot =
                    static_cast<size_t>(n_swa) * 2ULL *
                    static_cast<size_t>(cfg.sliding_window_size + opts_.max_chunk_tokens) *
                    static_cast<size_t>(H_kv) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);
                const size_t non_kv_est =
                    static_cast<size_t>(max_batch_slots_ + NUM_PREFIX_SNAPS) * swa_ring_per_slot +
                    (1400ULL << 20) + opts_.reserve_drafter_bytes;
                const size_t avail_for_kv = (arena_.capacity() > arena_.used() + non_kv_est)
                    ? (arena_.capacity() - arena_.used() - non_kv_est) : 0ULL;
                const int kv_v_bits = (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
                const size_t kvarn_tile_b = kvarn::KVarNTileLayout::make(128, 4, kv_v_bits).tile_bytes;
                const size_t bytes_per_tok = use_kvarn_global
                    ? (static_cast<size_t>(n_global_layers_) * static_cast<size_t>(H_kv) * kvarn_tile_b / 128ULL + 4ULL)
                    : (opts_.int8_global_kv
                        ? (static_cast<size_t>(n_global_layers_) * static_cast<size_t>(H_kv) * (2ULL * D + 16ULL + (sparse_global_kv_ ? 8ULL : 0ULL)))
                        : (static_cast<size_t>(n_global_layers_) * static_cast<size_t>(H_kv) * 2ULL * D * sizeof(__nv_bfloat16)));
                if (bytes_per_tok > 0 && avail_for_kv > 0) {
                    const int slot_align = use_kvarn_global ? 128 : 64;
                    const int align = slot_align * std::max(1, max_batch_slots_);
                    const int max_fit = static_cast<int>((avail_for_kv / bytes_per_tok) & ~static_cast<size_t>(align - 1));
                    if (max_fit >= align && max_fit < opts_.max_seq_len) {
                        std::printf("[Inkling2Engine] Clamping max_seq_len %d -> %d to reserve %.0f MiB for drafter\n",
                                    opts_.max_seq_len, max_fit,
                                    double(opts_.reserve_drafter_bytes) / (1024.0 * 1024.0));
                        opts_.max_seq_len = max_fit;
                    }
                }
            }
            const int slot_align = use_kvarn_global ? 128 : 64;
            slot_kv_cap_ = (max_batch_slots_ > 1) ? ((opts_.max_seq_len / max_batch_slots_) & ~(slot_align - 1)) : opts_.max_seq_len;
        }
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
            slot_pos_[s] = 0;
            slot_cursors_[s].reset();
            slot_compaction_count_[s] = 0;
        }
    }
    const int kvarn_v_bits = (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout kvarn_layout = kvarn::KVarNTileLayout::make(128, 4, kvarn_v_bits);
    if (use_kvarn_global) {
        kvarn_max_batch_tiles_ = std::max({1, (T + 127) / 128, max_batch_slots_});
        d_kvarn_rot_scratch_ = arena_.alloc_typed<float>(
            (size_t)kvarn_max_batch_tiles_ * H_kv * kvarn::KVARN_GROUP * D, "kvarn_rot_scratch");
    }
    if (use_fixed_frame_) {
        const size_t ff_kv_elems = static_cast<size_t>(n_global_layers_) * ff_layer_stride_tokens_ *
                                   static_cast<size_t>(H_kv) * static_cast<size_t>(D);
        d_ff_global_k_ = arena_.alloc_typed<__nv_bfloat16>(ff_kv_elems, "ff_global_k");
        d_ff_global_v_ = arena_.alloc_typed<__nv_bfloat16>(ff_kv_elems, "ff_global_v");
        const size_t ff_mass_elems = static_cast<size_t>(max_batch_slots_) *
                                     static_cast<size_t>(n_global_layers_) *
                                     static_cast<size_t>(H_kv) *
                                     static_cast<size_t>(ff_cfg_.gist_cap);
        d_ff_gist_mass_ = arena_.alloc_typed<float>(ff_mass_elems, "ff_gist_mass");
    }
    logical_states_.resize(schedule_.size());
    int ff_global_idx = 0;
    for (size_t idx = 0; idx < schedule_.size(); ++idx) {
        const auto& sl = schedule_[idx];
        auto& st = logical_states_[idx];
        st.physical_idx = sl.phys_layer;
        st.is_global    = !sl.is_local;
        st.use_kvarn_kv = st.is_global && use_kvarn_global;
        st.use_int8_kv  = st.is_global && !st.use_kvarn_kv && !use_fixed_frame_ && opts_.int8_global_kv && (D == 128);
        // SWA ring must hold `sliding_window_size + max(max_chunk_tokens, recalled_cap)` so writing a chunk
        // or rehydrating [recalled] never overwrites keys still inside the live sliding window.
        const int swa_extra = use_fixed_frame_
            ? std::max(opts_.max_chunk_tokens, ff_cfg_.recalled_cap)
            : opts_.max_chunk_tokens;
        st.cache_slots  = st.is_global
            ? (use_fixed_frame_ ? slot_kv_cap_ : opts_.max_seq_len)
            : (cfg.sliding_window_size + swa_extra);

        const size_t kv_elems = (size_t)st.cache_slots * H_kv * D;
        if (st.is_global && use_fixed_frame_) {
            const size_t layer_off = static_cast<size_t>(ff_global_idx++) * ff_layer_stride_tokens_ * H_kv * D;
            st.k_cache = d_ff_global_k_ + layer_off;
            st.v_cache = d_ff_global_v_ + layer_off;
        } else if (st.use_kvarn_kv) {
            const size_t slot_mult = (max_batch_slots_ > 1) ? (size_t)max_batch_slots_ : 1ULL;
            const int per_slot_tiles = (max_batch_slots_ > 1)
                ? (slot_kv_cap_ >> 7)
                : ((st.cache_slots + kvarn::KVARN_GROUP - 1) / kvarn::KVARN_GROUP);
            st.kvarn_num_tiles  = int(slot_mult) * per_slot_tiles;
            st.kvarn_tile_bytes = kvarn_layout.tile_bytes;
            const size_t tile_pool_bytes = (size_t)st.kvarn_num_tiles * H_kv * st.kvarn_tile_bytes;
            const size_t buf128_elems    = (size_t)kvarn::KVARN_GROUP * H_kv * D * slot_mult;
            const size_t buf256_elems    = (size_t)(2 * kvarn::KVARN_GROUP) * H_kv * D * slot_mult;
            st.kvarn_tiles  = arena_.alloc_typed<uint8_t>(tile_pool_bytes, "kv_global_kvarn");
            st.k_kvarn_sink = arena_.alloc_typed<__nv_bfloat16>(buf128_elems, "kv_kvarn_sink_k");
            st.v_kvarn_sink = arena_.alloc_typed<__nv_bfloat16>(buf128_elems, "kv_kvarn_sink_v");
            st.k_kvarn_tail = arena_.alloc_typed<__nv_bfloat16>(buf256_elems, "kv_kvarn_tail_k");
            st.v_kvarn_tail = arena_.alloc_typed<__nv_bfloat16>(buf256_elems, "kv_kvarn_tail_v");
        } else if (st.use_int8_kv) {
            const size_t sc_elems = (size_t)st.cache_slots * H_kv * 4;
            st.k_cache_i8 = arena_.alloc_typed<int8_t>(kv_elems, "kv_global_k_i8");
            st.v_cache_i8 = arena_.alloc_typed<int8_t>(kv_elems, "kv_global_v_i8");
            st.k_scale    = arena_.alloc_typed<__nv_bfloat16>(sc_elems, "kv_global_k_sc");
            st.v_scale    = arena_.alloc_typed<__nv_bfloat16>(sc_elems, "kv_global_v_sc");
            if (sparse_global_kv_) {
                const size_t max_blks = size_t((st.cache_slots + 63) / 64);
                st.k_blk_min = arena_.alloc_typed<__nv_bfloat16>(max_blks * H_kv * D, "kv_global_k_min");
                st.k_blk_max = arena_.alloc_typed<__nv_bfloat16>(max_blks * H_kv * D, "kv_global_k_max");
            }
        } else {
            const size_t slot_mult = (!st.is_global && max_batch_slots_ > 1) ? (size_t)max_batch_slots_ : 1ULL;
            st.k_cache = arena_.alloc_typed<__nv_bfloat16>(kv_elems * slot_mult, st.is_global ? "kv_global_k" : "kv_swa_k");
            st.v_cache = arena_.alloc_typed<__nv_bfloat16>(kv_elems * slot_mult, st.is_global ? "kv_global_v" : "kv_swa_v");
        }
        const size_t conv_slots = (size_t)max_batch_slots_;
        st.k_conv_state    = arena_.alloc_typed<float>((size_t)H_kv * D * 3 * conv_slots, "k_conv_state");
        st.v_conv_state    = arena_.alloc_typed<float>((size_t)H_kv * D * 3 * conv_slots, "v_conv_state");
        st.attn_conv_state = arena_.alloc_typed<float>((size_t)H * 3 * conv_slots, "attn_conv_state");
        st.mlp_conv_state  = arena_.alloc_typed<float>((size_t)H * 3 * conv_slots, "mlp_conv_state");
        st.k_conv_pre      = arena_.alloc_typed<float>((size_t)H_kv * D * 3 * conv_slots, "k_conv_pre");
        st.v_conv_pre      = arena_.alloc_typed<float>((size_t)H_kv * D * 3 * conv_slots, "v_conv_pre");
        st.attn_conv_pre   = arena_.alloc_typed<float>((size_t)H * 3 * conv_slots, "attn_conv_pre");
        st.mlp_conv_pre    = arena_.alloc_typed<float>((size_t)H * 3 * conv_slots, "mlp_conv_pre");
        st.k_conv_hist     = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H_kv * D, "k_conv_hist");
        st.v_conv_hist     = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H_kv * D, "v_conv_hist");
        st.attn_conv_hist  = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H, "attn_conv_hist");
        st.mlp_conv_hist   = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H, "mlp_conv_hist");
    }

    // Allocate scratch buffers for max_chunk_tokens
    const int batch_vec_cap = std::max(MAX_BATCH_SLOTS, MAX_VERIFY_K);
    d_token_ids_      = arena_.alloc_typed<int32_t>(T, "token_ids");
    d_cur_pos_        = arena_.alloc_typed<int32_t>(1, "cur_pos");
    d_swa_pos_        = arena_.alloc_typed<int32_t>(1, "swa_pos");
    d_branch_b_spec_  = arena_.alloc_typed<int32_t>(1, "branch_b_spec");
    d_batch_slot_ids_ = arena_.alloc_typed<int32_t>(batch_vec_cap, "batch_slot_ids");
    d_batch_pos_      = arena_.alloc_typed<int32_t>(batch_vec_cap, "batch_pos");
    d_batch_swa_pos_  = arena_.alloc_typed<int32_t>(batch_vec_cap, "batch_swa_pos");
    d_group_slots_    = arena_.alloc_typed<int32_t>(MAX_BATCH_SLOTS, "group_slots");
    d_group_offs_     = arena_.alloc_typed<int32_t>(MAX_BATCH_SLOTS, "group_offs");
    d_group_lens_     = arena_.alloc_typed<int32_t>(MAX_BATCH_SLOTS, "group_lens");
    d_group_acc_      = arena_.alloc_typed<int32_t>(MAX_BATCH_SLOTS, "group_acc");
    HF_CUDA_CHECK(cudaMemsetAsync(d_branch_b_spec_, 0, sizeof(int32_t), stream_));
    d_hidden_         = arena_.alloc_typed<float>((size_t)T * H, "hidden");
    d_block_states_   = arena_.alloc_typed<__nv_bfloat16>((size_t)MAX_BLOCKS * T * H, "block_states");
    d_pre_loop_hidden_= arena_.alloc_typed<float>((size_t)T * H, "pre_loop_hidden");
    d_pre_loop_blocks_= arena_.alloc_typed<__nv_bfloat16>((size_t)MAX_BLOCKS * T * H, "pre_loop_blocks");
    d_prev_pass_hidden_= arena_.alloc_typed<float>((size_t)T * H, "prev_pass_hidden");
    d_prev_pass_blocks_= arena_.alloc_typed<__nv_bfloat16>((size_t)MAX_BLOCKS * T * H, "prev_pass_blocks");
    d_messages_       = arena_.alloc_typed<__nv_bfloat16>((size_t)4 * T * H, "messages");
    d_attn_in_        = arena_.alloc_typed<float>((size_t)3 * T * H, "attn_in");
    d_mlp_in_         = arena_.alloc_typed<float>((size_t)T * H, "mlp_in");
    d_residual_       = arena_.alloc_typed<float>((size_t)T * H, "residual");
    d_block_res_      = arena_.alloc_typed<float>((size_t)T * H, "block_res");

    d_norm_q_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "norm_q");
    d_norm_k_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "norm_k");
    d_norm_v_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "norm_v");
    d_q_         = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * D, "q");
    d_k_         = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "k");
    d_v_         = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "v");
    d_k_conv_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "k_conv");
    d_v_conv_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "v_conv");
    d_dyn_w_     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * 4, "dyn_w");
    d_rel_st_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * cfg.d_rel, "rel_st");
    d_rel_log_   = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * cfg.rel_extent, "rel_log");
    d_sinks_     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q, "sinks");
    d_attn_out_      = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * D, "attn_out");
    {
        cudaDeviceProp prop{};
        (void)cudaGetDeviceProperties(&prop, opts_.device_id);
        attn_max_splits_ = (prop.integrated == 0 && prop.multiProcessorCount >= 32) ? 32 : 8;
        if (const char* env_sp = std::getenv("NEFON_INK2_ATTN_SPLITS"); env_sp && env_sp[0]) {
            int v = std::atoi(env_sp);
            if (v >= 1 && v <= 32) attn_max_splits_ = v;
        }
    }
    const int attn_split_max_m = std::max(MAX_VERIFY_K, 16);
    d_attn_split_    = arena_.alloc_typed<float>((size_t)attn_split_max_m * H_q * attn_max_splits_ * 130, "attn_split");
    d_sparse_blocks_ = arena_.alloc_typed<int32_t>((size_t)H_kv * 128, "sparse_blocks");
    const size_t bias_elems = use_fixed_frame_ ? ff_layer_stride_tokens_ : (size_t)opts_.max_seq_len;
    d_kv_logit_bias_ = arena_.alloc_typed<float>(bias_elems, "kv_logit_bias");
    d_gate_out_  = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * D, "gate_out");
    d_proj_bf16_ = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "proj_bf16");
    d_sconv_bf16_= arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "sconv_bf16");

    const size_t mg_slots = (size_t)std::max(T, 24);
    d_mg_concat_ = arena_.alloc_typed<__nv_bfloat16>(mg_slots * 2 * H, "mg_concat");
    d_mg_z_      = arena_.alloc_typed<float>(mg_slots * cfg.gate_rank, "mg_z");
    d_mg_sq_     = arena_.alloc_typed<float>(mg_slots, "mg_sq");
    d_sync_cnt_  = arena_.alloc_typed<int32_t>(64, "sync_cnt");
    HF_CUDA_CHECK(cudaMemsetAsync(d_sync_cnt_, 0, 64 * sizeof(int32_t), stream_));
    d_mg_forget_ = arena_.alloc_typed<float>((size_t)T * H, "mg_forget");
    d_mg_gain_   = arena_.alloc_typed<float>((size_t)T * H, "mg_gain");

    d_router_x_      = arena_.alloc_typed<float>((size_t)T * H, "router_x");
    d_router_logits_ = arena_.alloc_typed<float>((size_t)T * cfg.n_routed_experts, "router_logits");
    d_topk_idx_      = arena_.alloc_typed<int32_t>((size_t)T * cfg.num_experts_per_tok, "topk_idx");
    d_topk_w_        = arena_.alloc_typed<float>((size_t)T * cfg.num_experts_per_tok, "topk_w");
    d_moe_inter_     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * cfg.num_experts_per_tok * cfg.intermediate_size, "moe_inter");
    moe_scratch_.expert_counts  = arena_.alloc_typed<int32_t>((size_t)cfg.n_routed_experts, "moe_exp_cnt");
    moe_scratch_.expert_offsets = arena_.alloc_typed<int32_t>((size_t)cfg.n_routed_experts + 1, "moe_exp_off");
    moe_scratch_.sorted_pairs   = arena_.alloc_typed<int32_t>((size_t)T * cfg.num_experts_per_tok, "moe_sorted");
    moe_scratch_.out_f32        = arena_.alloc_typed<float>((size_t)T * H, "moe_out_f32");
    moe_scratch_.out_f32_bytes  = (size_t)T * H * sizeof(float);
    moe_scratch_.w2_partial     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * cfg.num_experts_per_tok * H, "moe_w2_partial");

    const int logits_stride = std::max(cfg.unpadded_vocab_size, weights_.unembed_exl3.out_features);
    d_logits_     = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * logits_stride, "logits");
    d_argmax_out_ = arena_.alloc_typed<int32_t>(MAX_VERIFY_K, "argmax_out");
    {
        const int kv_dim = H_kv * D;
        std::vector<SconvCommitEntry> h_entries;
        h_entries.reserve(logical_states_.size() * 4);
        for (const auto& st : logical_states_) {
            h_entries.push_back({st.k_conv_pre,    st.k_conv_hist,    st.k_conv_state,    kv_dim});
            h_entries.push_back({st.v_conv_pre,    st.v_conv_hist,    st.v_conv_state,    kv_dim});
            h_entries.push_back({st.attn_conv_pre, st.attn_conv_hist, st.attn_conv_state, H});
            h_entries.push_back({st.mlp_conv_pre,  st.mlp_conv_hist,  st.mlp_conv_state,  H});
        }
        sconv_commit_count_ = static_cast<int>(h_entries.size());
        d_sconv_commit_entries_ = arena_.alloc_typed<SconvCommitEntry>(h_entries.size(), "sconv_commit_tbl");
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_sconv_commit_entries_, h_entries.data(),
            h_entries.size() * sizeof(SconvCommitEntry), cudaMemcpyHostToDevice, stream_));

        std::vector<Ink2BranchBCompactEntry> h_compact;
        h_compact.reserve(logical_states_.size());
        for (const auto& st : logical_states_) {
            h_compact.push_back({
                st.k_cache, st.v_cache,
                st.k_cache_i8, st.v_cache_i8,
                st.k_scale, st.v_scale,
                st.k_blk_min, st.k_blk_max,
                st.k_conv_hist, st.v_conv_hist, st.attn_conv_hist, st.mlp_conv_hist,
                st.cache_slots, st.use_int8_kv ? 1 : 0, st.is_global ? 1 : 0
            });
        }
        d_compact_entries_ = arena_.alloc_typed<Ink2BranchBCompactEntry>(h_compact.size(), "branch_b_compact_tbl");
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_compact_entries_, h_compact.data(),
            h_compact.size() * sizeof(Ink2BranchBCompactEntry), cudaMemcpyHostToDevice, stream_));
    }
    if (weights_.has_exl3_linears()) {
        const size_t max_dim = static_cast<size_t>(std::max(H, H_q * D));
        d_exl3_scratch_ = arena_.alloc(64ULL << 20, "exl3_scratch");
        d_exl3_x_f16_   = arena_.alloc_typed<half>((size_t)T * max_dim, "exl3_x_f16");
        d_exl3_y_f16_   = arena_.alloc_typed<half>((size_t)T * max_dim, "exl3_y_f16");
    }
    for (int ti = 0; ti < 4; ++ti) {
        d_taps_[ti] = arena_.alloc_typed<float>((size_t)T * H, "dspark_tap");
    }

    // Allocate 2 compact prefix snapshots (SWA-512 rings + 48x4 ShortConv states, ~18.9 MiB each)
    {
        const size_t kv_conv_bytes = (size_t)H_kv * D * 3 * sizeof(float);
        const size_t h_conv_bytes  = (size_t)H * 3 * sizeof(float);
        size_t snap_bytes = 0;
        for (const auto& st : logical_states_) {
            if (!st.is_global) {
                snap_bytes += 2 * (size_t)st.cache_slots * H_kv * D * sizeof(__nv_bfloat16);
            } else if (st.use_kvarn_kv) {
                snap_bytes += 2 * (size_t)(2 * kvarn::KVARN_GROUP) * H_kv * D * sizeof(__nv_bfloat16);
            }
            snap_bytes += 2 * kv_conv_bytes + 2 * h_conv_bytes;
        }
        for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
            prefix_snaps_[s].buf   = arena_.alloc_typed<uint8_t>(snap_bytes, "prefix_snap");
            prefix_snaps_[s].bytes = snap_bytes;
            prefix_snaps_[s].pos   = -1;
        }
    }

    // Do not freeze arena yet if a drafter (e.g. DSpark) may allocate from it;
    // Inkling2Engine itself performs zero allocations after init().
    reset_cache();

    const char* kv_label = use_fixed_frame_
        ? "FIXED-FRAME-BF16"
        : (use_kvarn_global
            ? kvarn::kvarn_mode_name(opts_.kvarn_mode)
            : (opts_.int8_global_kv ? "INT8" : "BF16"));
    std::printf("[Inkling2Engine] Ready. Total arena used: %.2f GiB / %.2f GiB (max_seq=%d, chunk=%d, global_kv=%s, max_batch=%d, slot_cap=%d)\n",
                double(arena_.used()) / (1024.0 * 1024.0 * 1024.0),
                double(arena_.capacity()) / (1024.0 * 1024.0 * 1024.0),
                opts_.max_seq_len, opts_.max_chunk_tokens,
                kv_label, max_batch_slots_, slot_kv_cap_);
}

void Inkling2Engine::reset_cache() {
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    for (auto& st : logical_states_) {
        HF_CUDA_CHECK(cudaMemsetAsync(st.k_conv_state, 0, kv_conv_bytes, stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.v_conv_state, 0, kv_conv_bytes, stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.attn_conv_state, 0, h_conv_bytes, stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.mlp_conv_state, 0, h_conv_bytes, stream_));
    }
    const size_t slot0_bias_len = use_fixed_frame_ ? static_cast<size_t>(slot_kv_cap_) : static_cast<size_t>(opts_.max_seq_len);
    HF_CUDA_CHECK(cudaMemsetAsync(d_kv_logit_bias_, 0, slot0_bias_len * sizeof(float), stream_));
    if (use_fixed_frame_ && d_ff_gist_mass_) {
        const int wells_per_slot = n_global_layers_ * cfg.num_key_value_heads * ff_cfg_.gist_cap;
        hf::fixed_frame::launch_fixed_frame_init_mass(d_ff_gist_mass_, wells_per_slot, stream_);
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = 0;
    slot_pos_[0] = 0;
    slot_cursors_[0].reset();
    slot_compaction_count_[0] = 0;
}

void Inkling2Engine::reset_slot(int slot) {
    if (slot == 0) {
        reset_cache();
        return;
    }
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("Inkling2Engine::reset_slot: invalid slot " + std::to_string(slot));
    }
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_elems = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3;
    const size_t h_conv_elems  = (size_t)cfg.hidden_size * 3;
    for (auto& st : logical_states_) {
        HF_CUDA_CHECK(cudaMemsetAsync(st.k_conv_state + (size_t)slot * kv_conv_elems, 0, kv_conv_elems * sizeof(float), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.v_conv_state + (size_t)slot * kv_conv_elems, 0, kv_conv_elems * sizeof(float), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.attn_conv_state + (size_t)slot * h_conv_elems, 0, h_conv_elems * sizeof(float), stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.mlp_conv_state + (size_t)slot * h_conv_elems, 0, h_conv_elems * sizeof(float), stream_));
    }
    slot_pos_[slot] = 0;
    slot_cursors_[slot].reset();
    slot_compaction_count_[slot] = 0;
    if (d_kv_logit_bias_ && (use_fixed_frame_ || max_batch_slots_ > 1)) {
        const size_t bias_cap = use_fixed_frame_ ? ff_layer_stride_tokens_ : (size_t)opts_.max_seq_len;
        const size_t bias_off = (size_t)slot * (size_t)slot_kv_cap_;
        if (bias_off + (size_t)slot_kv_cap_ <= bias_cap) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_kv_logit_bias_ + bias_off, 0, (size_t)slot_kv_cap_ * sizeof(float), stream_));
        }
    }
    if (use_fixed_frame_ && d_ff_gist_mass_) {
        const int wells_per_slot = n_global_layers_ * cfg.num_key_value_heads * ff_cfg_.gist_cap;
        hf::fixed_frame::launch_fixed_frame_init_mass(
            d_ff_gist_mass_ + static_cast<size_t>(slot) * static_cast<size_t>(wells_per_slot),
            wells_per_slot, stream_);
    }
}

void Inkling2Engine::compact_fixed_frame_slot(int slot, int min_needed_tokens) {
    if (!use_fixed_frame_ || slot < 0 || slot >= max_batch_slots_) return;
    const int frame_cap = ff_cfg_.frame_cap();
    const int tail_start = ff_cfg_.tail_start();
    const int phys_pos = slot_cursors_[slot].phys_pos;
    if (phys_pos + min_needed_tokens <= frame_cap) return;

    const int min_need = std::max(0, phys_pos + min_needed_tokens - frame_cap);
    const int step = std::max(ff_cfg_.bridge_cap, min_need);
    const int avail = std::max(0, phys_pos - tail_start);
    const int eff_bridge = std::min(step, avail);
    if (eff_bridge <= 0) return;

    const auto& cfg = weights_.cfg;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const size_t wells_per_slot = static_cast<size_t>(n_global_layers_) * static_cast<size_t>(H_kv) *
                                  static_cast<size_t>(ff_cfg_.gist_cap);
    float* slot_mass = d_ff_gist_mass_ + static_cast<size_t>(slot) * wells_per_slot;
    float* slot_bias = d_kv_logit_bias_ + static_cast<size_t>(slot) * static_cast<size_t>(slot_kv_cap_);

    hf::fixed_frame::launch_fixed_frame_compact_bf16(
        d_ff_global_k_,
        d_ff_global_v_,
        slot_mass,
        slot_bias,
        /*d_page_table=*/nullptr,
        /*bias_capacity=*/slot_kv_cap_,
        n_global_layers_,
        H_kv,
        D,
        ff_layer_stride_tokens_,
        /*slot_base_tok=*/slot * slot_kv_cap_,
        phys_pos,
        eff_bridge,
        ff_cfg_,
        stream_);

    slot_cursors_[slot].on_compact(eff_bridge);
    slot_pos_[slot] = slot_cursors_[slot].phys_pos;
    if (slot == 0) cur_pos_ = slot_cursors_[0].phys_pos;
    ++slot_compaction_count_[slot];
    ++ff_total_compactions_;
    ff_total_evicted_tokens_ += static_cast<uint64_t>(eff_bridge);
}

void Inkling2Engine::rehydrate_fixed_frame_band(
    int slot,
    const int32_t* h_tokens,
    int count,
    int offset_in_band,
    bool mask_tail)
{
    if (!use_fixed_frame_ || slot < 0 || slot >= max_batch_slots_ || ff_cfg_.recalled_cap <= 0) return;
    const int off = std::clamp(offset_in_band, 0, ff_cfg_.recalled_cap);
    const int eff_count = (h_tokens && count > 0) ? std::min(count, ff_cfg_.recalled_cap - off) : 0;
    const auto& cfg = weights_.cfg;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const int H = cfg.hidden_size;
    const size_t kv_conv_elems = (size_t)H_kv * D * 3;
    const size_t h_conv_elems  = (size_t)H * 3;
    const size_t kv_conv_bytes = kv_conv_elems * sizeof(float);
    const size_t h_conv_bytes  = h_conv_elems * sizeof(float);

    if (eff_count > 0) {
        // Save and zero slot ShortConv states so recalled passage does not bleed live tail conv state.
        for (auto& st : logical_states_) {
            const size_t kv_off = (size_t)slot * kv_conv_elems;
            const size_t h_off  = (size_t)slot * h_conv_elems;
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_pre + kv_off, st.k_conv_state + kv_off, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_pre + kv_off, st.v_conv_state + kv_off, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_pre + h_off, st.attn_conv_state + h_off, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_pre + h_off, st.mlp_conv_state + h_off, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemsetAsync(st.k_conv_state + kv_off, 0, kv_conv_bytes, stream_));
            HF_CUDA_CHECK(cudaMemsetAsync(st.v_conv_state + kv_off, 0, kv_conv_bytes, stream_));
            HF_CUDA_CHECK(cudaMemsetAsync(st.attn_conv_state + h_off, 0, h_conv_bytes, stream_));
            HF_CUDA_CHECK(cudaMemsetAsync(st.mlp_conv_state + h_off, 0, h_conv_bytes, stream_));
        }

        const std::vector<LogicalLayerState> saved_states = logical_states_;
        const int saved_cur_pos = cur_pos_;
        const bool saved_taps = capture_taps_;
        struct RehydGuard {
            Inkling2Engine& e;
            const std::vector<LogicalLayerState>& st;
            int pos;
            bool taps;
            ~RehydGuard() {
                e.logical_states_ = st;
                e.cur_pos_ = pos;
                e.capture_taps_ = taps;
                e.active_prefill_slot_ = 0;
            }
        } guard{*this, saved_states, saved_cur_pos, saved_taps};

        if (slot > 0) {
            const size_t glob_tok_off = (size_t)slot * (size_t)slot_kv_cap_;
            for (auto& st : logical_states_) {
                if (!st.is_global) {
                    const size_t swa_off = (size_t)slot * st.cache_slots * H_kv * D;
                    st.k_cache += swa_off;
                    st.v_cache += swa_off;
                } else {
                    st.k_cache += glob_tok_off * H_kv * D;
                    st.v_cache += glob_tok_off * H_kv * D;
                }
                st.k_conv_state    += (size_t)slot * kv_conv_elems;
                st.v_conv_state    += (size_t)slot * kv_conv_elems;
                st.attn_conv_state += (size_t)slot * h_conv_elems;
                st.mlp_conv_state  += (size_t)slot * h_conv_elems;
            }
        }

        active_prefill_slot_ = slot;
        capture_taps_ = false;
        const int global_base = ff_cfg_.recalled_start() + off;
        // Write scratch SWA K/V starting at current monotonic swa_pos (completely disjoint from
        // the live SWA window `[swa_pos - sliding_window .. swa_pos - 1]`).
        const int swa_base = static_cast<int>(slot_cursors_[slot].swa_pos);
        int done = 0;
        while (done < eff_count) {
            const int ch = std::min(opts_.max_chunk_tokens, eff_count - done);
            forward_chunk(h_tokens + done, ch, false, false, /*rehydrate_mode=*/true,
                          global_base + done, swa_base + done);
            done += ch;
        }
        // Guard destructor restores logical_states_, cur_pos_, capture_taps_, active_prefill_slot_.
    }

    if (eff_count > 0) {
        // Restore live ShortConv states so ongoing decode/prefill is bit-exact.
        for (auto& st : logical_states_) {
            const size_t kv_off = (size_t)slot * kv_conv_elems;
            const size_t h_off  = (size_t)slot * h_conv_elems;
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_state + kv_off, st.k_conv_pre + kv_off, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_state + kv_off, st.v_conv_pre + kv_off, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_state + h_off, st.attn_conv_pre + h_off, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_state + h_off, st.mlp_conv_pre + h_off, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }

    // Update [recalled] logit bias: 0.0f on written tokens, -1e4f on unused tail when mask_tail=true.
    if (d_kv_logit_bias_) {
        float* slot_bias = d_kv_logit_bias_ + static_cast<size_t>(slot) * static_cast<size_t>(slot_kv_cap_);
        const int r_start = ff_cfg_.recalled_start();
        if (eff_count > 0) {
            HF_CUDA_CHECK(cudaMemsetAsync(
                slot_bias + r_start + off, 0,
                static_cast<size_t>(eff_count) * sizeof(float), stream_));
        }
        const int tail_off = off + eff_count;
        const int tail_len = ff_cfg_.recalled_cap - tail_off;
        if (mask_tail && tail_len > 0) {
            launch_fill_f32(slot_bias + r_start + tail_off, -1e4f, tail_len, stream_);
        }
    }
}

void Inkling2Engine::save_prefix_snapshot(int slot) {
    if (slot < 0 || slot >= NUM_PREFIX_SNAPS || !prefix_snaps_[slot].buf) return;
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    uint8_t* dst = prefix_snaps_[slot].buf;
    for (const auto& st : logical_states_) {
        if (!st.is_global) {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.k_cache, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += ring_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.v_cache, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += ring_bytes;
        } else if (st.use_kvarn_kv) {
            const size_t tail_bytes = (size_t)(2 * kvarn::KVARN_GROUP) * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.k_kvarn_tail, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += tail_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.v_kvarn_tail, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += tail_bytes;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += h_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += h_conv_bytes;
    }
    prefix_snaps_[slot].pos = cur_pos_;
    prefix_snaps_[slot].logical_pos = slot_cursors_[0].logical_pos;
    prefix_snaps_[slot].swa_pos = slot_cursors_[0].swa_pos;
    prefix_snaps_[slot].photon_compressed_end = slot_cursors_[0].photon_compressed_end;
    prefix_snaps_[slot].compaction_count = slot_compaction_count_[0];
}

bool Inkling2Engine::restore_prefix_snapshot(int slot) {
    if (slot < 0 || slot >= NUM_PREFIX_SNAPS || !prefix_snaps_[slot].buf || prefix_snaps_[slot].pos < 0) return false;
    if (use_fixed_frame_ && prefix_snaps_[slot].compaction_count != slot_compaction_count_[0]) {
        return false; // Global [gist] was mutated by a later compaction; caller must use HostPrefixCache.
    }
    const int old_cur_pos = cur_pos_;
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    const uint8_t* src = prefix_snaps_[slot].buf;
    for (auto& st : logical_states_) {
        if (!st.is_global) {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_cache, src, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += ring_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_cache, src, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += ring_bytes;
        } else if (st.use_kvarn_kv) {
            const size_t tail_bytes = (size_t)(2 * kvarn::KVARN_GROUP) * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_kvarn_tail, src, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += tail_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_kvarn_tail, src, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += tail_bytes;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_state, src, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_state, src, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_state, src, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += h_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_state, src, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += h_conv_bytes;
    }
    cur_pos_ = prefix_snaps_[slot].pos;
    slot_pos_[0] = cur_pos_;
    if (use_fixed_frame_) {
        slot_cursors_[0].on_session_restore(
            cur_pos_,
            prefix_snaps_[slot].logical_pos,
            prefix_snaps_[slot].swa_pos,
            prefix_snaps_[slot].photon_compressed_end);
        if (cur_pos_ < old_cur_pos && old_cur_pos <= slot_kv_cap_) {
            HF_CUDA_CHECK(cudaMemsetAsync(
                d_kv_logit_bias_ + cur_pos_, 0,
                (size_t)(old_cur_pos - cur_pos_) * sizeof(float), stream_));
        }
    } else {
        slot_cursors_[0].on_host_restore(cur_pos_, static_cast<int64_t>(cur_pos_));
        if (cur_pos_ < opts_.max_seq_len) {
            HF_CUDA_CHECK(cudaMemsetAsync(
                d_kv_logit_bias_ + cur_pos_, 0,
                (size_t)(opts_.max_seq_len - cur_pos_) * sizeof(float), stream_));
        }
    }
    return true;
}

namespace {
struct Ink2SlotSnapHeader {
    char magic[8];
    uint32_t version;
    int32_t kv_len;
    uint32_t num_logical;
    uint32_t kv_mode;
    uint32_t has_photon_bias;
    uint32_t swa_live_max;
};
struct Ink2SlotSnapFFMeta {
    int64_t logical_pos;
    int64_t swa_pos;
    int32_t photon_compressed_end;
    int32_t frame_cap;
    int32_t gist_cap;
    int32_t reserved;
};
} // namespace

bool Inkling2Engine::capture_slot_snapshot(
    int slot,
    const std::vector<int32_t>& raw_tokens,
    bool has_photon_bias,
    SlotHostSnapshot& out)
{
    if (slot < 0 || slot >= max_batch_slots_) return false;
    const int kv_len = (slot == 0) ? cur_pos_ : slot_pos_[slot];
    if (kv_len <= 0) return false;
    if (has_photon_bias && slot != 0 && !use_fixed_frame_) return false;

    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const uint32_t kv_mode = use_fixed_frame_ ? 4u
                           : (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2u
                           : (opts_.kvarn_mode == kvarn::KVarNMode::K4V4) ? 3u
                           : (opts_.int8_global_kv ? 1u : 0u);
    if (kv_mode == 0u && slot != 0) return false;

    const size_t kv_conv_elems = (size_t)H_kv * D * 3;
    const size_t h_conv_elems  = (size_t)H * 3;
    const size_t kv_conv_bytes = kv_conv_elems * sizeof(float);
    const size_t h_conv_bytes  = h_conv_elems * sizeof(float);
    const size_t swa_tok_bytes = (size_t)H_kv * D * sizeof(__nv_bfloat16);
    const int swa_live_max = cfg.sliding_window_size + 1;
    const int64_t swa_cursor = use_fixed_frame_ ? slot_cursors_[slot].swa_pos : static_cast<int64_t>(kv_len);
    const size_t ff_wells_per_slot = use_fixed_frame_
        ? (static_cast<size_t>(n_global_layers_) * static_cast<size_t>(H_kv) * static_cast<size_t>(ff_cfg_.gist_cap))
        : 0ULL;

    Ink2SlotSnapHeader hdr{};
    std::memcpy(hdr.magic, "INK2SLOT", 8);
    hdr.version = use_fixed_frame_ ? 2u : 1u;
    hdr.kv_len = kv_len;
    hdr.num_logical = uint32_t(logical_states_.size());
    hdr.kv_mode = kv_mode;
    hdr.has_photon_bias = (has_photon_bias || use_fixed_frame_) ? 1u : 0u;
    hdr.swa_live_max = uint32_t(swa_live_max);

    const size_t bias_bytes = use_fixed_frame_
        ? (static_cast<size_t>(slot_kv_cap_) * sizeof(float))
        : (has_photon_bias ? (size_t(kv_len) * sizeof(float)) : 0ULL);
    size_t total_bytes = sizeof(hdr) +
        (use_fixed_frame_ ? (sizeof(Ink2SlotSnapFFMeta) + ff_wells_per_slot * sizeof(float)) : 0ULL) +
        bias_bytes;
    for (const auto& st : logical_states_) {
        if (!st.is_global) {
            const int swa_live = static_cast<int>(std::min<int64_t>(swa_cursor, std::min(st.cache_slots, swa_live_max)));
            total_bytes += 2ULL * size_t(swa_live) * swa_tok_bytes;
        } else if (st.use_kvarn_kv) {
            const int num_tiles = kv_len >> 7;
            const size_t tile_bytes = (size_t)num_tiles * H_kv * st.kvarn_tile_bytes;
            const size_t buf128_bytes = (size_t)kvarn::KVARN_GROUP * H_kv * D * sizeof(__nv_bfloat16);
            total_bytes += tile_bytes + 6ULL * buf128_bytes;
        } else if (st.use_int8_kv) {
            const size_t kv_elems = (size_t)kv_len * H_kv * D;
            const size_t sc_bytes = (size_t)kv_len * H_kv * 4 * sizeof(__nv_bfloat16);
            total_bytes += 2ULL * kv_elems + 2ULL * sc_bytes;
        } else {
            total_bytes += 2ULL * (size_t)kv_len * H_kv * D * sizeof(__nv_bfloat16);
        }
        total_bytes += 2ULL * kv_conv_bytes + 2ULL * h_conv_bytes;
    }

    out.data.resize(total_bytes);
    out.raw_tokens = raw_tokens;
    out.kv_len = kv_len;
    out.logical_len = use_fixed_frame_ ? slot_cursors_[slot].logical_pos : static_cast<int64_t>(kv_len);
    out.swa_len = swa_cursor;
    out.has_photon_bias = has_photon_bias;
    out.is_fixed_frame = use_fixed_frame_;

    size_t off = 0;
    std::memcpy(out.data.data(), &hdr, sizeof(hdr));
    off += sizeof(hdr);

    auto copy_d2h = [&](const void* d_ptr, size_t n) {
        if (n == 0) return;
        HF_CUDA_CHECK(cudaMemcpyAsync(out.data.data() + off, d_ptr, n, cudaMemcpyDeviceToHost, stream_));
        off += n;
    };

    if (use_fixed_frame_) {
        Ink2SlotSnapFFMeta ff_meta{};
        ff_meta.logical_pos = slot_cursors_[slot].logical_pos;
        ff_meta.swa_pos = slot_cursors_[slot].swa_pos;
        ff_meta.photon_compressed_end = slot_cursors_[slot].photon_compressed_end;
        ff_meta.frame_cap = ff_cfg_.frame_cap();
        ff_meta.gist_cap = ff_cfg_.gist_cap;
        std::memcpy(out.data.data() + off, &ff_meta, sizeof(ff_meta));
        off += sizeof(ff_meta);
        copy_d2h(d_ff_gist_mass_ + static_cast<size_t>(slot) * ff_wells_per_slot,
                 ff_wells_per_slot * sizeof(float));
        copy_d2h(d_kv_logit_bias_ + static_cast<size_t>(slot) * static_cast<size_t>(slot_kv_cap_), bias_bytes);
    } else if (has_photon_bias) {
        copy_d2h(d_kv_logit_bias_, bias_bytes);
    }

    const size_t glob_tok_off = (size_t)slot * slot_kv_cap_;
    for (const auto& st : logical_states_) {
        if (!st.is_global) {
            const int swa_live = static_cast<int>(std::min<int64_t>(swa_cursor, std::min(st.cache_slots, swa_live_max)));
            const int64_t start_tok = swa_cursor - swa_live;
            const int r0 = static_cast<int>(start_tok % st.cache_slots);
            const int n1 = std::min(swa_live, st.cache_slots - r0);
            const int n2 = swa_live - n1;
            const size_t swa_slot_off = (size_t)slot * st.cache_slots * H_kv * D;
            const __nv_bfloat16* k_base = st.k_cache + swa_slot_off;
            const __nv_bfloat16* v_base = st.v_cache + swa_slot_off;
            copy_d2h(k_base + (size_t)r0 * H_kv * D, (size_t)n1 * swa_tok_bytes);
            if (n2 > 0) copy_d2h(k_base, (size_t)n2 * swa_tok_bytes);
            copy_d2h(v_base + (size_t)r0 * H_kv * D, (size_t)n1 * swa_tok_bytes);
            if (n2 > 0) copy_d2h(v_base, (size_t)n2 * swa_tok_bytes);
        } else if (st.use_kvarn_kv) {
            const size_t slot_tiles = (max_batch_slots_ > 1) ? size_t(slot_kv_cap_ >> 7) : size_t(st.kvarn_num_tiles);
            const int num_tiles = kv_len >> 7;
            const size_t tile_bytes = (size_t)num_tiles * H_kv * st.kvarn_tile_bytes;
            const size_t buf128_elems = (size_t)kvarn::KVARN_GROUP * H_kv * D;
            const size_t buf128_bytes = buf128_elems * sizeof(__nv_bfloat16);
            const size_t buf256_bytes = 2ULL * buf128_bytes;
            copy_d2h(st.kvarn_tiles  + (size_t)slot * slot_tiles * H_kv * st.kvarn_tile_bytes, tile_bytes);
            copy_d2h(st.k_kvarn_sink + (size_t)slot * buf128_elems, buf128_bytes);
            copy_d2h(st.v_kvarn_sink + (size_t)slot * buf128_elems, buf128_bytes);
            copy_d2h(st.k_kvarn_tail + (size_t)slot * (2ULL * buf128_elems), buf256_bytes);
            copy_d2h(st.v_kvarn_tail + (size_t)slot * (2ULL * buf128_elems), buf256_bytes);
        } else if (st.use_int8_kv) {
            const size_t kv_elems = (size_t)kv_len * H_kv * D;
            const size_t sc_bytes = (size_t)kv_len * H_kv * 4 * sizeof(__nv_bfloat16);
            copy_d2h(st.k_cache_i8 + glob_tok_off * H_kv * D, kv_elems);
            copy_d2h(st.v_cache_i8 + glob_tok_off * H_kv * D, kv_elems);
            copy_d2h(st.k_scale    + glob_tok_off * H_kv * 4, sc_bytes);
            copy_d2h(st.v_scale    + glob_tok_off * H_kv * 4, sc_bytes);
        } else {
            const size_t bytes = (size_t)kv_len * H_kv * D * sizeof(__nv_bfloat16);
            const size_t base_off = use_fixed_frame_ ? (glob_tok_off * H_kv * D) : 0ULL;
            copy_d2h(st.k_cache + base_off, bytes);
            copy_d2h(st.v_cache + base_off, bytes);
        }
        copy_d2h(st.k_conv_state    + (size_t)slot * kv_conv_elems, kv_conv_bytes);
        copy_d2h(st.v_conv_state    + (size_t)slot * kv_conv_elems, kv_conv_bytes);
        copy_d2h(st.attn_conv_state + (size_t)slot * h_conv_elems,  h_conv_bytes);
        copy_d2h(st.mlp_conv_state  + (size_t)slot * h_conv_elems,  h_conv_bytes);
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return (off == total_bytes);
}

bool Inkling2Engine::restore_slot_snapshot(int slot, const SlotHostSnapshot& snap) {
    if (slot < 0 || slot >= max_batch_slots_) return false;
    if (snap.data.size() < sizeof(Ink2SlotSnapHeader)) return false;

    Ink2SlotSnapHeader hdr{};
    std::memcpy(&hdr, snap.data.data(), sizeof(hdr));
    const uint32_t expected_ver = use_fixed_frame_ ? 2u : 1u;
    if (std::memcmp(hdr.magic, "INK2SLOT", 8) != 0 || hdr.version != expected_ver) return false;
    const int cap = (use_fixed_frame_ || slot != 0) ? slot_kv_cap_ : opts_.max_seq_len;
    if (hdr.kv_len <= 0 || hdr.kv_len > cap) return false;
    if (hdr.num_logical != logical_states_.size()) return false;
    const uint32_t expected_kv_mode = use_fixed_frame_ ? 4u
                                    : (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2u
                                    : (opts_.kvarn_mode == kvarn::KVarNMode::K4V4) ? 3u
                                    : (opts_.int8_global_kv ? 1u : 0u);
    if (hdr.kv_mode != expected_kv_mode) return false;
    if (hdr.kv_mode == 0u && slot != 0) return false;
    const bool has_photon = (hdr.has_photon_bias != 0u);
    if (!use_fixed_frame_ && has_photon && slot != 0) return false;

    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const int kv_len = hdr.kv_len;
    const int swa_live_max = int(hdr.swa_live_max);
    const size_t kv_conv_elems = (size_t)H_kv * D * 3;
    const size_t h_conv_elems  = (size_t)H * 3;
    const size_t kv_conv_bytes = kv_conv_elems * sizeof(float);
    const size_t h_conv_bytes  = h_conv_elems * sizeof(float);
    const size_t swa_tok_bytes = (size_t)H_kv * D * sizeof(__nv_bfloat16);

    size_t off = sizeof(hdr);
    auto copy_h2d = [&](void* d_ptr, size_t n) -> bool {
        if (n == 0) return true;
        if (off + n > snap.data.size()) return false;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, snap.data.data() + off, n, cudaMemcpyHostToDevice, stream_));
        off += n;
        return true;
    };

    Ink2SlotSnapFFMeta ff_meta{};
    int64_t swa_cursor = static_cast<int64_t>(kv_len);
    if (use_fixed_frame_) {
        if (off + sizeof(ff_meta) > snap.data.size()) return false;
        std::memcpy(&ff_meta, snap.data.data() + off, sizeof(ff_meta));
        off += sizeof(ff_meta);
        if (ff_meta.frame_cap != ff_cfg_.frame_cap() || ff_meta.gist_cap != ff_cfg_.gist_cap) return false;
        swa_cursor = ff_meta.swa_pos;
        const size_t ff_wells_per_slot = static_cast<size_t>(n_global_layers_) *
                                         static_cast<size_t>(H_kv) *
                                         static_cast<size_t>(ff_cfg_.gist_cap);
        if (!copy_h2d(d_ff_gist_mass_ + static_cast<size_t>(slot) * ff_wells_per_slot,
                      ff_wells_per_slot * sizeof(float))) return false;
        if (!copy_h2d(d_kv_logit_bias_ + static_cast<size_t>(slot) * static_cast<size_t>(slot_kv_cap_),
                      static_cast<size_t>(slot_kv_cap_) * sizeof(float))) return false;
    } else if (slot == 0) {
        if (has_photon) {
            if (!copy_h2d(d_kv_logit_bias_, size_t(kv_len) * sizeof(float))) return false;
            if (kv_len < opts_.max_seq_len) {
                HF_CUDA_CHECK(cudaMemsetAsync(
                    d_kv_logit_bias_ + kv_len, 0,
                    size_t(opts_.max_seq_len - kv_len) * sizeof(float), stream_));
            }
        } else {
            HF_CUDA_CHECK(cudaMemsetAsync(
                d_kv_logit_bias_, 0, size_t(opts_.max_seq_len) * sizeof(float), stream_));
        }
    }

    const size_t glob_tok_off = (size_t)slot * slot_kv_cap_;
    for (auto& st : logical_states_) {
        if (!st.is_global) {
            const int swa_live = static_cast<int>(std::min<int64_t>(swa_cursor, std::min(st.cache_slots, swa_live_max)));
            const int64_t start_tok = swa_cursor - swa_live;
            const int r0 = static_cast<int>(start_tok % st.cache_slots);
            const int n1 = std::min(swa_live, st.cache_slots - r0);
            const int n2 = swa_live - n1;
            const size_t swa_slot_off = (size_t)slot * st.cache_slots * H_kv * D;
            __nv_bfloat16* k_base = st.k_cache + swa_slot_off;
            __nv_bfloat16* v_base = st.v_cache + swa_slot_off;
            if (!copy_h2d(k_base + (size_t)r0 * H_kv * D, (size_t)n1 * swa_tok_bytes)) return false;
            if (n2 > 0 && !copy_h2d(k_base, (size_t)n2 * swa_tok_bytes)) return false;
            if (!copy_h2d(v_base + (size_t)r0 * H_kv * D, (size_t)n1 * swa_tok_bytes)) return false;
            if (n2 > 0 && !copy_h2d(v_base, (size_t)n2 * swa_tok_bytes)) return false;
        } else if (st.use_kvarn_kv) {
            const size_t slot_tiles = (max_batch_slots_ > 1) ? size_t(slot_kv_cap_ >> 7) : size_t(st.kvarn_num_tiles);
            const int num_tiles = kv_len >> 7;
            const size_t tile_bytes = (size_t)num_tiles * H_kv * st.kvarn_tile_bytes;
            const size_t buf128_elems = (size_t)kvarn::KVARN_GROUP * H_kv * D;
            const size_t buf128_bytes = buf128_elems * sizeof(__nv_bfloat16);
            const size_t buf256_bytes = 2ULL * buf128_bytes;
            if (!copy_h2d(st.kvarn_tiles  + (size_t)slot * slot_tiles * H_kv * st.kvarn_tile_bytes, tile_bytes)) return false;
            if (!copy_h2d(st.k_kvarn_sink + (size_t)slot * buf128_elems, buf128_bytes)) return false;
            if (!copy_h2d(st.v_kvarn_sink + (size_t)slot * buf128_elems, buf128_bytes)) return false;
            if (!copy_h2d(st.k_kvarn_tail + (size_t)slot * (2ULL * buf128_elems), buf256_bytes)) return false;
            if (!copy_h2d(st.v_kvarn_tail + (size_t)slot * (2ULL * buf128_elems), buf256_bytes)) return false;
        } else if (st.use_int8_kv) {
            const size_t kv_elems = (size_t)kv_len * H_kv * D;
            const size_t sc_bytes = (size_t)kv_len * H_kv * 4 * sizeof(__nv_bfloat16);
            int8_t* k_i8 = st.k_cache_i8 + glob_tok_off * H_kv * D;
            int8_t* v_i8 = st.v_cache_i8 + glob_tok_off * H_kv * D;
            __nv_bfloat16* k_sc = st.k_scale + glob_tok_off * H_kv * 4;
            __nv_bfloat16* v_sc = st.v_scale + glob_tok_off * H_kv * 4;
            if (!copy_h2d(k_i8, kv_elems) || !copy_h2d(v_i8, kv_elems) ||
                !copy_h2d(k_sc, sc_bytes) || !copy_h2d(v_sc, sc_bytes)) return false;
            if (st.k_blk_min && st.k_blk_max && kv_len > 0) {
                const size_t blk_off = (glob_tok_off / 64) * H_kv * D;
                launch_kv_update_k_minmax_int8(
                    k_i8, k_sc, st.k_blk_min + blk_off, st.k_blk_max + blk_off,
                    kv_len, 0, H_kv, (slot == 0) ? st.cache_slots : slot_kv_cap_, stream_);
            }
        } else {
            const size_t bytes = (size_t)kv_len * H_kv * D * sizeof(__nv_bfloat16);
            const size_t base_off = use_fixed_frame_ ? (glob_tok_off * H_kv * D) : 0ULL;
            if (!copy_h2d(st.k_cache + base_off, bytes) || !copy_h2d(st.v_cache + base_off, bytes)) return false;
        }
        if (!copy_h2d(st.k_conv_state    + (size_t)slot * kv_conv_elems, kv_conv_bytes) ||
            !copy_h2d(st.v_conv_state    + (size_t)slot * kv_conv_elems, kv_conv_bytes) ||
            !copy_h2d(st.attn_conv_state + (size_t)slot * h_conv_elems,  h_conv_bytes) ||
            !copy_h2d(st.mlp_conv_state  + (size_t)slot * h_conv_elems,  h_conv_bytes)) return false;
    }

    if (off != snap.data.size()) return false;
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    slot_pos_[slot] = kv_len;
    if (slot == 0) cur_pos_ = kv_len;
    if (use_fixed_frame_) {
        slot_cursors_[slot].on_session_restore(kv_len, ff_meta.logical_pos, ff_meta.swa_pos, ff_meta.photon_compressed_end);
    } else {
        slot_cursors_[slot].on_host_restore(kv_len, static_cast<int64_t>(snap.raw_tokens.size()));
    }
    return true;
}

namespace {
struct Ink2SessionHeader {
    char magic[8];
    uint32_t version;
    int32_t cur_pos;
    uint32_t num_logical;
    uint32_t int8_global_kv;
    uint64_t cached_len;
    int32_t snap_pos[Inkling2Engine::NUM_PREFIX_SNAPS];
    uint64_t snap_tok_len[Inkling2Engine::NUM_PREFIX_SNAPS];
    uint64_t snap_bytes[Inkling2Engine::NUM_PREFIX_SNAPS];
};
struct Ink2SessionFFMeta {
    int64_t logical_pos;
    int64_t swa_pos;
    int32_t photon_compressed_end;
    int32_t anchor_cap;
    int32_t gist_cap;
    int32_t recalled_cap;
    int32_t bridge_cap;
    int32_t window_cap;
    uint64_t compaction_count;
    int64_t snap_logical_pos[Inkling2Engine::NUM_PREFIX_SNAPS];
    int64_t snap_swa_pos[Inkling2Engine::NUM_PREFIX_SNAPS];
    uint64_t snap_compaction_count[Inkling2Engine::NUM_PREFIX_SNAPS];
};
} // namespace

bool Inkling2Engine::capture_session_blob(
    const std::vector<int32_t>& cached_tokens,
    const std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS],
    SessionBlob& out)
{
    if (cur_pos_ <= 0) return false;
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    Ink2SessionHeader hdr{};
    std::memcpy(hdr.magic, "INK2SESS", 8);
    hdr.version = use_fixed_frame_ ? 3u : 2u;
    hdr.cur_pos = cur_pos_;
    hdr.num_logical = uint32_t(logical_states_.size());
    hdr.int8_global_kv = use_fixed_frame_ ? 4u
                       : (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2u
                       : (opts_.kvarn_mode == kvarn::KVarNMode::K4V4) ? 3u
                       : (opts_.int8_global_kv ? 1u : 0u);
    hdr.cached_len = cached_tokens.size();
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        hdr.snap_pos[s] = prefix_snaps_[s].pos;
        hdr.snap_tok_len[s] = snap_tokens[s].size();
        hdr.snap_bytes[s] = (prefix_snaps_[s].pos >= 0 && prefix_snaps_[s].buf) ? prefix_snaps_[s].bytes : 0;
    }

    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    const size_t ff_wells_per_slot = use_fixed_frame_
        ? (static_cast<size_t>(n_global_layers_) * static_cast<size_t>(cfg.num_key_value_heads) * static_cast<size_t>(ff_cfg_.gist_cap))
        : 0ULL;
    const size_t bias_bytes = use_fixed_frame_
        ? (static_cast<size_t>(slot_kv_cap_) * sizeof(float))
        : (size_t(cur_pos_) * sizeof(float));

    size_t total_bytes = sizeof(hdr) +
        (use_fixed_frame_ ? (sizeof(Ink2SessionFFMeta) + ff_wells_per_slot * sizeof(float)) : 0ULL) +
        cached_tokens.size() * sizeof(int32_t) + bias_bytes;
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        total_bytes += snap_tokens[s].size() * sizeof(int32_t) + size_t(hdr.snap_bytes[s]);
    }
    for (const auto& st : logical_states_) {
        if (st.is_global) {
            const size_t kv_elems = (size_t)cur_pos_ * cfg.num_key_value_heads * cfg.head_dim;
            if (st.use_kvarn_kv) {
                const int num_tiles = cur_pos_ >> 7;
                const size_t tile_bytes = (size_t)num_tiles * cfg.num_key_value_heads * st.kvarn_tile_bytes;
                const size_t buf128_bytes = (size_t)kvarn::KVARN_GROUP * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                total_bytes += tile_bytes + 6 * buf128_bytes;
            } else if (st.use_int8_kv) {
                const size_t sc_bytes = (size_t)cur_pos_ * cfg.num_key_value_heads * 4 * sizeof(__nv_bfloat16);
                total_bytes += 2 * kv_elems + 2 * sc_bytes;
            } else {
                total_bytes += 2 * kv_elems * sizeof(__nv_bfloat16);
            }
        } else {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            total_bytes += 2 * ring_bytes;
        }
        total_bytes += 2 * kv_conv_bytes + 2 * h_conv_bytes;
    }

    out.bytes.resize(total_bytes);
    out.cached_tokens = cached_tokens;
    out.cur_pos = cur_pos_;
    size_t off = 0;
    auto append_host = [&](const void* src, size_t n) {
        if (n == 0) return;
        std::memcpy(out.bytes.data() + off, src, n);
        off += n;
    };
    auto append_dev = [&](const void* d_ptr, size_t n) {
        if (n == 0) return;
        HF_CUDA_CHECK(cudaMemcpy(out.bytes.data() + off, d_ptr, n, cudaMemcpyDeviceToHost));
        off += n;
    };

    append_host(&hdr, sizeof(hdr));
    if (use_fixed_frame_) {
        Ink2SessionFFMeta ff_meta{};
        ff_meta.logical_pos = slot_cursors_[0].logical_pos;
        ff_meta.swa_pos = slot_cursors_[0].swa_pos;
        ff_meta.photon_compressed_end = slot_cursors_[0].photon_compressed_end;
        ff_meta.anchor_cap = ff_cfg_.anchor_cap;
        ff_meta.gist_cap = ff_cfg_.gist_cap;
        ff_meta.recalled_cap = ff_cfg_.recalled_cap;
        ff_meta.bridge_cap = ff_cfg_.bridge_cap;
        ff_meta.window_cap = ff_cfg_.window_cap;
        ff_meta.compaction_count = slot_compaction_count_[0];
        for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
            ff_meta.snap_logical_pos[s] = prefix_snaps_[s].logical_pos;
            ff_meta.snap_swa_pos[s] = prefix_snaps_[s].swa_pos;
            ff_meta.snap_compaction_count[s] = prefix_snaps_[s].compaction_count;
        }
        append_host(&ff_meta, sizeof(ff_meta));
    }
    if (!cached_tokens.empty()) {
        append_host(cached_tokens.data(), cached_tokens.size() * sizeof(int32_t));
    }
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        if (!snap_tokens[s].empty()) {
            append_host(snap_tokens[s].data(), snap_tokens[s].size() * sizeof(int32_t));
        }
    }
    if (use_fixed_frame_) {
        append_dev(d_ff_gist_mass_, ff_wells_per_slot * sizeof(float));
    }
    append_dev(d_kv_logit_bias_, bias_bytes);

    for (const auto& st : logical_states_) {
        if (st.is_global) {
            const size_t kv_elems = (size_t)cur_pos_ * cfg.num_key_value_heads * cfg.head_dim;
            if (st.use_kvarn_kv) {
                const int num_tiles = cur_pos_ >> 7;
                const size_t tile_bytes = (size_t)num_tiles * cfg.num_key_value_heads * st.kvarn_tile_bytes;
                const size_t buf128_bytes = (size_t)kvarn::KVARN_GROUP * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                const size_t buf256_bytes = 2 * buf128_bytes;
                append_dev(st.kvarn_tiles, tile_bytes);
                append_dev(st.k_kvarn_sink, buf128_bytes);
                append_dev(st.v_kvarn_sink, buf128_bytes);
                append_dev(st.k_kvarn_tail, buf256_bytes);
                append_dev(st.v_kvarn_tail, buf256_bytes);
            } else if (st.use_int8_kv) {
                const size_t sc_bytes = (size_t)cur_pos_ * cfg.num_key_value_heads * 4 * sizeof(__nv_bfloat16);
                append_dev(st.k_cache_i8, kv_elems);
                append_dev(st.v_cache_i8, kv_elems);
                append_dev(st.k_scale, sc_bytes);
                append_dev(st.v_scale, sc_bytes);
            } else {
                const size_t bytes = kv_elems * sizeof(__nv_bfloat16);
                append_dev(st.k_cache, bytes);
                append_dev(st.v_cache, bytes);
            }
        } else {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            append_dev(st.k_cache, ring_bytes);
            append_dev(st.v_cache, ring_bytes);
        }
        append_dev(st.k_conv_state, kv_conv_bytes);
        append_dev(st.v_conv_state, kv_conv_bytes);
        append_dev(st.attn_conv_state, h_conv_bytes);
        append_dev(st.mlp_conv_state, h_conv_bytes);
    }

    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        if (hdr.snap_bytes[s] > 0) {
            append_dev(prefix_snaps_[s].buf, size_t(hdr.snap_bytes[s]));
        }
    }
    return (off == total_bytes);
}

bool Inkling2Engine::write_session_blob_file(const std::string& path, const SessionBlob& blob) {
    if (path.empty() || blob.bytes.empty()) return false;
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;
    f.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
    f.flush();
    f.close();
    if (!f) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    const double mib = double(blob.bytes.size()) / (1024.0 * 1024.0);
    std::printf("[Inkling2Session] Saved %d tokens (%.1f MiB) to %s\n", blob.cur_pos, mib, path.c_str());
    return true;
}

bool Inkling2Engine::save_session(
    const std::string& path,
    const std::vector<int32_t>& cached_tokens,
    const std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS])
{
    if (path.empty() || cur_pos_ <= 0) return false;
    SessionBlob blob;
    if (!capture_session_blob(cached_tokens, snap_tokens, blob)) return false;
    return write_session_blob_file(path, blob);
}

bool Inkling2Engine::load_session(
    const std::string& path,
    std::vector<int32_t>& cached_tokens,
    std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS])
{
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    Ink2SessionHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const uint32_t expected_ver = use_fixed_frame_ ? 3u : 2u;
    if (!f || std::memcmp(hdr.magic, "INK2SESS", 8) != 0 || hdr.version != expected_ver) return false;
    const int pos_cap = use_fixed_frame_ ? slot_kv_cap_ : opts_.max_seq_len;
    if (hdr.cur_pos <= 0 || hdr.cur_pos > pos_cap) return false;
    if (hdr.num_logical != logical_states_.size()) return false;
    const uint32_t expected_kv_mode = use_fixed_frame_ ? 4u
                                    : (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2u
                                    : (opts_.kvarn_mode == kvarn::KVarNMode::K4V4) ? 3u
                                    : (opts_.int8_global_kv ? 1u : 0u);
    if (hdr.int8_global_kv != expected_kv_mode) return false;

    Ink2SessionFFMeta ff_meta{};
    if (use_fixed_frame_) {
        f.read(reinterpret_cast<char*>(&ff_meta), sizeof(ff_meta));
        if (!f) return false;
        if (ff_meta.anchor_cap != ff_cfg_.anchor_cap ||
            ff_meta.gist_cap != ff_cfg_.gist_cap ||
            ff_meta.recalled_cap != ff_cfg_.recalled_cap ||
            ff_meta.bridge_cap != ff_cfg_.bridge_cap ||
            ff_meta.window_cap != ff_cfg_.window_cap) {
            std::printf("[Inkling2Session] Skipping session resume %s: fixed-frame tier mismatch\n", path.c_str());
            return false;
        }
    }

    std::vector<int32_t> tmp_cached(hdr.cached_len);
    if (hdr.cached_len > 0) {
        f.read(reinterpret_cast<char*>(tmp_cached.data()), std::streamsize(hdr.cached_len * sizeof(int32_t)));
    }
    std::vector<int32_t> tmp_snaps[NUM_PREFIX_SNAPS];
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        tmp_snaps[s].resize(hdr.snap_tok_len[s]);
        if (hdr.snap_tok_len[s] > 0) {
            f.read(reinterpret_cast<char*>(tmp_snaps[s].data()), std::streamsize(hdr.snap_tok_len[s] * sizeof(int32_t)));
        }
    }
    if (!f) return false;

    std::vector<uint8_t> hbuf;
    auto read_dev = [&](void* d_ptr, size_t bytes) -> bool {
        if (bytes == 0) return true;
        hbuf.resize(bytes);
        f.read(reinterpret_cast<char*>(hbuf.data()), std::streamsize(bytes));
        if (!f) return false;
        HF_CUDA_CHECK(cudaMemcpy(d_ptr, hbuf.data(), bytes, cudaMemcpyHostToDevice));
        return true;
    };

    const auto& cfg = weights_.cfg;
    if (use_fixed_frame_) {
        const size_t ff_wells_per_slot = static_cast<size_t>(n_global_layers_) *
                                         static_cast<size_t>(cfg.num_key_value_heads) *
                                         static_cast<size_t>(ff_cfg_.gist_cap);
        if (!read_dev(d_ff_gist_mass_, ff_wells_per_slot * sizeof(float))) return false;
        if (!read_dev(d_kv_logit_bias_, static_cast<size_t>(slot_kv_cap_) * sizeof(float))) return false;
    } else {
        HF_CUDA_CHECK(cudaMemset(d_kv_logit_bias_, 0, (size_t)opts_.max_seq_len * sizeof(float)));
        if (!read_dev(d_kv_logit_bias_, size_t(hdr.cur_pos) * sizeof(float))) return false;
    }

    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);

    for (auto& st : logical_states_) {
        if (st.is_global) {
            const size_t kv_elems = (size_t)hdr.cur_pos * cfg.num_key_value_heads * cfg.head_dim;
            if (st.use_kvarn_kv) {
                const int num_tiles = hdr.cur_pos >> 7;
                const size_t tile_bytes = (size_t)num_tiles * cfg.num_key_value_heads * st.kvarn_tile_bytes;
                const size_t buf128_bytes = (size_t)kvarn::KVARN_GROUP * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                const size_t buf256_bytes = 2 * buf128_bytes;
                if (!read_dev(st.kvarn_tiles, tile_bytes) ||
                    !read_dev(st.k_kvarn_sink, buf128_bytes) || !read_dev(st.v_kvarn_sink, buf128_bytes) ||
                    !read_dev(st.k_kvarn_tail, buf256_bytes) || !read_dev(st.v_kvarn_tail, buf256_bytes)) return false;
            } else if (st.use_int8_kv) {
                const size_t sc_bytes = (size_t)hdr.cur_pos * cfg.num_key_value_heads * 4 * sizeof(__nv_bfloat16);
                if (!read_dev(st.k_cache_i8, kv_elems) || !read_dev(st.v_cache_i8, kv_elems) ||
                    !read_dev(st.k_scale, sc_bytes)    || !read_dev(st.v_scale, sc_bytes)) return false;
                if (st.k_blk_min && st.k_blk_max && hdr.cur_pos > 0) {
                    launch_kv_update_k_minmax_int8(
                        st.k_cache_i8, st.k_scale, st.k_blk_min, st.k_blk_max,
                        int(hdr.cur_pos), 0, cfg.num_key_value_heads, st.cache_slots, stream_);
                }
            } else {
                const size_t bytes = kv_elems * sizeof(__nv_bfloat16);
                if (!read_dev(st.k_cache, bytes) || !read_dev(st.v_cache, bytes)) return false;
            }
        } else {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            if (!read_dev(st.k_cache, ring_bytes) || !read_dev(st.v_cache, ring_bytes)) return false;
        }
        if (!read_dev(st.k_conv_state, kv_conv_bytes) || !read_dev(st.v_conv_state, kv_conv_bytes) ||
            !read_dev(st.attn_conv_state, h_conv_bytes) || !read_dev(st.mlp_conv_state, h_conv_bytes)) return false;
    }

    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        if (hdr.snap_bytes[s] > 0 && hdr.snap_bytes[s] == prefix_snaps_[s].bytes && prefix_snaps_[s].buf) {
            if (!read_dev(prefix_snaps_[s].buf, hdr.snap_bytes[s])) return false;
            prefix_snaps_[s].pos = hdr.snap_pos[s];
            if (use_fixed_frame_) {
                prefix_snaps_[s].logical_pos = ff_meta.snap_logical_pos[s];
                prefix_snaps_[s].swa_pos = ff_meta.snap_swa_pos[s];
                prefix_snaps_[s].compaction_count = ff_meta.snap_compaction_count[s];
            }
        } else {
            prefix_snaps_[s].pos = -1;
            tmp_snaps[s].clear();
        }
    }

    cur_pos_ = hdr.cur_pos;
    slot_pos_[0] = cur_pos_;
    if (use_fixed_frame_) {
        slot_cursors_[0].on_session_restore(
            hdr.cur_pos, ff_meta.logical_pos, ff_meta.swa_pos, ff_meta.photon_compressed_end);
        slot_compaction_count_[0] = ff_meta.compaction_count;
    } else {
        slot_cursors_[0].on_host_restore(hdr.cur_pos, static_cast<int64_t>(tmp_cached.size()));
    }
    cached_tokens = std::move(tmp_cached);
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) snap_tokens[s] = std::move(tmp_snaps[s]);
    std::printf("[Inkling2Session] Resumed %d kv_pos (%lld logical, snap0=%zu, snap1=%zu) from %s\n",
                cur_pos_, static_cast<long long>(slot_cursors_[0].logical_pos),
                snap_tokens[0].size(), snap_tokens[1].size(), path.c_str());
    return true;
}

// Row-major C[M, N] = A[M, K] @ B[N, K]^T  <=>  Col-major C^T[N, M] = B^T[K, N]^T @ A^T[K, M]
void Inkling2Engine::gemm_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 7) == 0) {
        launch_gemv_bf16_to_bf16(A, B, C, N, K, stream_);
        return;
    }
    if (M >= 2 && M <= MAX_VERIFY_K && (K & 7) == 0) {
        launch_gemm_small_m_bf16_to_bf16(A, B, C, M, N, K, stream_);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::gemm_bf16_or_quant(
    const __nv_bfloat16* A, const __nv_bfloat16* B_bf16, const Int8Matrix& B_i8, const Q4Matrix& B_q4,
    __nv_bfloat16* C, int M, int N, int K, const Exl3Linear* B_exl3)
{
    if (B_exl3 != nullptr && B_exl3->trellis != nullptr) {
        launch_bf16_to_f16(A, d_exl3_x_f16_, M * K, stream_);
        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, *B_exl3, nullptr, d_exl3_y_f16_, M, stream_);
        launch_f16_to_bf16(d_exl3_y_f16_, C, M * N, stream_);
        return;
    }
    if (M >= 1 && M <= MAX_VERIFY_K && B_q4.w != nullptr && (K & 31) == 0) {
        launch_gemv_q4_to_bf16(A, B_q4.w, B_q4.scale, C, M, N, K, stream_);
        return;
    }
    if (M >= 1 && M <= MAX_VERIFY_K && B_i8.w != nullptr && (K & 15) == 0) {
        launch_gemv_int8_to_bf16(A, B_i8.w, B_i8.scale, C, M, N, K, stream_);
        return;
    }
    gemm_bf16(A, B_bf16, C, M, N, K);
}

void Inkling2Engine::project_unembed_f32(const __nv_bfloat16* x_bf16, float* logits_f32, int M) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    if (weights_.unembed_exl3.trellis != nullptr) {
        launch_bf16_to_f16(x_bf16, d_exl3_x_f16_, M * H, stream_);
        if (M > 1 && weights_.unembed_exl3.out_features > cfg.unpadded_vocab_size) {
            // Stage padded EXL3 rows in the disjoint upper 32 MiB half of d_exl3_scratch_
            // (launch_exl3_linear uses at most the lower 32 MiB) to avoid UB/races from
            // overlapping D2D cudaMemcpyAsync / hipMemcpyAsync when compacting rows.
            auto* padded = reinterpret_cast<float*>(static_cast<uint8_t*>(d_exl3_scratch_) + (32ULL << 20));
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, weights_.unembed_exl3, padded, nullptr, M, stream_);
            for (int m = 0; m < M; ++m) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    logits_f32 + static_cast<size_t>(m) * cfg.unpadded_vocab_size,
                    padded + static_cast<size_t>(m) * weights_.unembed_exl3.out_features,
                    static_cast<size_t>(cfg.unpadded_vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_));
            }
        } else {
            launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, weights_.unembed_exl3, logits_f32, nullptr, M, stream_);
        }
    } else if (weights_.unembed_q4.w != nullptr) {
        launch_gemv_q4_to_f32(x_bf16, weights_.unembed_q4.w, weights_.unembed_q4.scale, logits_f32, M, cfg.unpadded_vocab_size, H, stream_);
    } else if (weights_.unembed_i8.w != nullptr) {
        launch_gemv_int8_to_f32(x_bf16, weights_.unembed_i8.w, weights_.unembed_i8.scale, logits_f32, M, cfg.unpadded_vocab_size, H, stream_);
    } else {
        gemm_bf16_to_f32(x_bf16, weights_.unembed, logits_f32, M, cfg.unpadded_vocab_size, H);
    }
}

// Row-major C[M, N] = A[M, K] @ B[K, N]  <=>  Col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
void Inkling2Engine::gemm_bf16_nt(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::gemm_bf16_to_f32(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 7) == 0) {
        launch_gemv_bf16_to_f32(A, B, C, N, K, stream_);
        return;
    }
    if (M >= 2 && M <= MAX_VERIFY_K && (K & 7) == 0) {
        launch_gemm_small_m_bf16_to_f32(A, B, C, M, N, K, stream_);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::gemm_f32(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 3) == 0) {
        launch_gemv_f32_to_f32(A, B, C, N, K, stream_);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_32F, K,
        A, CUDA_R_32F, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::apply_message_gate_norm(
    const MessageGateWeights& gw,
    const float* d_h,
    const __nv_bfloat16* d_m,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* d_out_bf16,
    int num_tokens,
    bool reuse_h_norm)
{
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const int R = cfg.gate_rank;
    launch_message_gate_prep_m_bf16(reuse_h_norm ? nullptr : d_h, d_m, d_mg_concat_, num_tokens, H, cfg.rms_norm_eps, stream_);
    if (num_tokens == 1 && (R & 3) == 0) {
        gemm_bf16_to_f32(d_mg_concat_, gw.down_weight, d_mg_z_, num_tokens, R, 2 * H);
        launch_message_gate_fused_m1_m_bf16(d_mg_z_, gw.forget_weight, gw.gain_weight, d_h, d_m, d_mlp_in_, H, R, stream_);
        launch_rmsnorm_f32_to_bf16(d_mlp_in_, norm_w, d_out_bf16, 1, H, cfg.rms_norm_eps, stream_);
        return;
    }
    if (num_tokens <= 32 && (R & 3) == 0 && R <= 64) {
        gemm_bf16_to_f32(d_mg_concat_, gw.down_weight, d_mg_z_, num_tokens, R, 2 * H);
        launch_message_gate_fused_batch_bf16_norm(
            d_mg_z_, gw.forget_weight, gw.gain_weight, d_h, d_m, norm_w,
            d_mg_sq_, d_out_bf16, num_tokens, H, R, cfg.rms_norm_eps, stream_);
        return;
    }
    // Prefill (T > 32): run all 3 MessageGate GEMMs on BF16->BF16 TensorCore/WMMA (avoids rocBLAS BF16->F32 fallback + 2x less DRAM!)
    auto* d_mg_z_bf16 = reinterpret_cast<__nv_bfloat16*>(d_mg_z_);
    gemm_bf16(d_mg_concat_, gw.down_weight, d_mg_z_bf16, num_tokens, R, 2 * H);
    if ((H & 3) == 0 && H <= 4096) {
        auto* d_mg_f_bf16 = reinterpret_cast<__nv_bfloat16*>(d_mg_forget_);
        auto* d_mg_g_bf16 = reinterpret_cast<__nv_bfloat16*>(d_mg_gain_);
        gemm_bf16(d_mg_z_bf16, gw.forget_weight, d_mg_f_bf16, num_tokens, H, R);
        gemm_bf16(d_mg_z_bf16, gw.gain_weight, d_mg_g_bf16, num_tokens, H, R);
        launch_message_gate_apply_rmsnorm_bf16(
            d_h, d_m, d_mg_f_bf16, d_mg_g_bf16, norm_w, d_out_bf16, num_tokens, H, cfg.rms_norm_eps, stream_);
        return;
    }
    gemm_bf16_to_f32(d_mg_z_bf16, gw.forget_weight, d_mg_forget_, num_tokens, H, R);
    gemm_bf16_to_f32(d_mg_z_bf16, gw.gain_weight, d_mg_gain_, num_tokens, H, R);
    launch_bf16_to_f32(d_m, d_router_x_, num_tokens * H, stream_);
    launch_message_gate_apply(d_h, d_router_x_, d_mg_forget_, d_mg_gain_, d_mlp_in_, num_tokens, H, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, norm_w, d_out_bf16, num_tokens, H, cfg.rms_norm_eps, stream_);
}

void Inkling2Engine::run_layer(
    int logical_idx,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    float* d_hidden,
    __nv_bfloat16* d_block_states,
    int& num_blocks,
    const __nv_bfloat16* d_messages,
    bool record_conv_hist,
    bool batch_decode,
    int batch_verify_groups,
    int swa_start_pos,
    const int32_t* d_swa_pos,
    const int32_t* d_batch_swa_pos)
{
    const auto& cfg = weights_.cfg;
    const auto& st = logical_states_[logical_idx];
    const auto& lw = weights_.layers[st.physical_idx];
    const int H = cfg.hidden_size;
    const int H_q = cfg.num_attention_heads;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const size_t th = (size_t)num_tokens * H;
    const bool is_block_boundary = (lw.layer_idx % cfg.n_layers_per_attn_res_block) == 0;

    const char* lprof_env = std::getenv("NEFON_INK2_LAYER_PROF");
    const bool lprof = (lprof_env != nullptr) && (d_pos == nullptr) &&
        ((num_tokens >= 256 && logical_idx == 20) ||
         (lprof_env[0] == 'a' && (logical_idx == 1 || logical_idx == 5 || logical_idx == 20 || logical_idx == 23)));
    cudaEvent_t ev[11]{};
    auto mark = [&](int idx) {
        if (lprof) {
            HF_CUDA_CHECK(cudaEventCreate(&ev[idx]));
            HF_CUDA_CHECK(cudaEventRecord(ev[idx], stream_));
        }
    };
    mark(0);

    // 1. Block Attention Residual for attention input
    // Note: d_hidden is unmodified until the final post-MLP residual add, so it serves directly as block_res.
    __nv_bfloat16* q_in = d_norm_q_;
    __nv_bfloat16* k_in = d_norm_k_;
    __nv_bfloat16* v_in = d_norm_v_;
    const bool can_fused_bar_norm = ((H & 3) == 0 && H <= 3072);
    const bool can_batched_mg_m1  = (num_tokens == 1 &&
                                     (H & 3) == 0 && (cfg.gate_rank & 7) == 0 && cfg.gate_rank <= 64);
    const bool can_batched_mg_sm  = (num_tokens >= 2 && num_tokens <= MAX_VERIFY_K &&
                                     (H & 3) == 0 && (cfg.gate_rank & 7) == 0 && cfg.gate_rank <= 64);

    if (!lw.is_global) {
        if (d_messages == nullptr) {
            if (lw.attn_res_query != nullptr && can_fused_bar_norm) {
                launch_block_attn_res_rmsnorm_bf16(
                    d_block_states, d_hidden, lw.attn_res_query,
                    lw.attn_norm, nullptr, nullptr, d_norm_q_, nullptr, nullptr,
                    num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
            } else {
                const float* attn_h = d_hidden;
                if (lw.attn_res_query != nullptr) {
                    launch_block_attn_res_bf16_to_f32(
                        d_block_states, d_hidden, lw.attn_res_query, d_attn_in_,
                        num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
                    attn_h = d_attn_in_;
                }
                launch_rmsnorm_f32_to_bf16(attn_h, lw.attn_norm, d_norm_q_, num_tokens, H, cfg.rms_norm_eps, stream_);
            }
            k_in = d_norm_q_;
            v_in = d_norm_q_;
        } else {
            if (can_batched_mg_m1) {
                launch_bar_message_gate_qkv_m1_norm(
                    d_block_states, d_hidden, lw.attn_res_query, num_blocks, 1, d_attn_in_,
                    d_messages + 0 * th, d_messages + 1 * th, d_messages + 2 * th,
                    lw.ctrl_q.down_weight, lw.ctrl_k.down_weight, lw.ctrl_v.down_weight,
                    lw.ctrl_q.forget_weight, lw.ctrl_k.forget_weight, lw.ctrl_v.forget_weight,
                    lw.ctrl_q.gain_weight, lw.ctrl_k.gain_weight, lw.ctrl_v.gain_weight,
                    lw.ctrl_q.down_i8.w, lw.ctrl_q.down_i8.scale,
                    lw.ctrl_k.down_i8.w, lw.ctrl_k.down_i8.scale,
                    lw.ctrl_v.down_i8.w, lw.ctrl_v.down_i8.scale,
                    lw.ctrl_q.forget_i8.w, lw.ctrl_q.forget_i8.scale,
                    lw.ctrl_k.forget_i8.w, lw.ctrl_k.forget_i8.scale,
                    lw.ctrl_v.forget_i8.w, lw.ctrl_v.forget_i8.scale,
                    lw.ctrl_q.gain_i8.w, lw.ctrl_q.gain_i8.scale,
                    lw.ctrl_k.gain_i8.w, lw.ctrl_k.gain_i8.scale,
                    lw.ctrl_v.gain_i8.w, lw.ctrl_v.gain_i8.scale,
                    lw.attn_norm, lw.attn_norm, lw.attn_norm,
                    d_mg_concat_, d_mg_z_, d_mg_sq_,
                    d_norm_q_, d_norm_k_, d_norm_v_,
                    H, cfg.gate_rank, cfg.rms_norm_eps, stream_);
            } else if (can_batched_mg_sm) {
                launch_bar_message_gate_qkv_small_m_norm(
                    d_block_states, d_hidden, lw.attn_res_query, num_blocks, 1, num_tokens, d_attn_in_,
                    d_messages + 0 * th, d_messages + 1 * th, d_messages + 2 * th,
                    lw.ctrl_q.down_weight, lw.ctrl_k.down_weight, lw.ctrl_v.down_weight,
                    lw.ctrl_q.forget_weight, lw.ctrl_k.forget_weight, lw.ctrl_v.forget_weight,
                    lw.ctrl_q.gain_weight, lw.ctrl_k.gain_weight, lw.ctrl_v.gain_weight,
                    lw.ctrl_q.down_i8.w, lw.ctrl_q.down_i8.scale,
                    lw.ctrl_k.down_i8.w, lw.ctrl_k.down_i8.scale,
                    lw.ctrl_v.down_i8.w, lw.ctrl_v.down_i8.scale,
                    lw.ctrl_q.forget_i8.w, lw.ctrl_q.forget_i8.scale,
                    lw.ctrl_k.forget_i8.w, lw.ctrl_k.forget_i8.scale,
                    lw.ctrl_v.forget_i8.w, lw.ctrl_v.forget_i8.scale,
                    lw.ctrl_q.gain_i8.w, lw.ctrl_q.gain_i8.scale,
                    lw.ctrl_k.gain_i8.w, lw.ctrl_k.gain_i8.scale,
                    lw.ctrl_v.gain_i8.w, lw.ctrl_v.gain_i8.scale,
                    lw.attn_norm, lw.attn_norm, lw.attn_norm,
                    d_mg_concat_, d_mg_z_,
                    d_norm_q_, d_norm_k_, d_norm_v_,
                    H, cfg.gate_rank, cfg.rms_norm_eps, stream_);
            } else {
                const float* attn_h = d_hidden;
                if (lw.attn_res_query != nullptr) {
                    launch_block_attn_res_bf16_to_f32(
                        d_block_states, d_hidden, lw.attn_res_query, d_attn_in_,
                        num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
                    attn_h = d_attn_in_;
                }
                apply_message_gate_norm(lw.ctrl_q, attn_h, d_messages + 0 * th, lw.attn_norm, d_norm_q_, num_tokens, false);
                apply_message_gate_norm(lw.ctrl_k, attn_h, d_messages + 1 * th, lw.attn_norm, d_norm_k_, num_tokens, true);
                apply_message_gate_norm(lw.ctrl_v, attn_h, d_messages + 2 * th, lw.attn_norm, d_norm_v_, num_tokens, true);
            }
        }
    } else {
        // Global attention layer: 3 separate attention_input queries (q, k, v)
        if (d_messages == nullptr && can_fused_bar_norm) {
            launch_block_attn_res_rmsnorm_bf16(
                d_block_states, d_hidden, lw.attn_res_query,
                lw.q_input_norm, lw.k_input_norm, lw.v_input_norm,
                d_norm_q_, d_norm_k_, d_norm_v_,
                num_blocks, num_tokens, H, 3, cfg.rms_norm_eps, stream_);
        } else if (d_messages != nullptr && can_batched_mg_m1) {
            launch_bar_message_gate_qkv_m1_norm(
                d_block_states, d_hidden, lw.attn_res_query, num_blocks, 3, d_attn_in_,
                d_messages + 0 * th, d_messages + 1 * th, d_messages + 2 * th,
                lw.ctrl_q.down_weight, lw.ctrl_k.down_weight, lw.ctrl_v.down_weight,
                lw.ctrl_q.forget_weight, lw.ctrl_k.forget_weight, lw.ctrl_v.forget_weight,
                lw.ctrl_q.gain_weight, lw.ctrl_k.gain_weight, lw.ctrl_v.gain_weight,
                lw.ctrl_q.down_i8.w, lw.ctrl_q.down_i8.scale,
                lw.ctrl_k.down_i8.w, lw.ctrl_k.down_i8.scale,
                lw.ctrl_v.down_i8.w, lw.ctrl_v.down_i8.scale,
                lw.ctrl_q.forget_i8.w, lw.ctrl_q.forget_i8.scale,
                lw.ctrl_k.forget_i8.w, lw.ctrl_k.forget_i8.scale,
                lw.ctrl_v.forget_i8.w, lw.ctrl_v.forget_i8.scale,
                lw.ctrl_q.gain_i8.w, lw.ctrl_q.gain_i8.scale,
                lw.ctrl_k.gain_i8.w, lw.ctrl_k.gain_i8.scale,
                lw.ctrl_v.gain_i8.w, lw.ctrl_v.gain_i8.scale,
                lw.q_input_norm, lw.k_input_norm, lw.v_input_norm,
                d_mg_concat_, d_mg_z_, d_mg_sq_,
                d_norm_q_, d_norm_k_, d_norm_v_,
                H, cfg.gate_rank, cfg.rms_norm_eps, stream_);
        } else if (d_messages != nullptr && can_batched_mg_sm) {
            launch_bar_message_gate_qkv_small_m_norm(
                d_block_states, d_hidden, lw.attn_res_query, num_blocks, 3, num_tokens, d_attn_in_,
                d_messages + 0 * th, d_messages + 1 * th, d_messages + 2 * th,
                lw.ctrl_q.down_weight, lw.ctrl_k.down_weight, lw.ctrl_v.down_weight,
                lw.ctrl_q.forget_weight, lw.ctrl_k.forget_weight, lw.ctrl_v.forget_weight,
                lw.ctrl_q.gain_weight, lw.ctrl_k.gain_weight, lw.ctrl_v.gain_weight,
                lw.ctrl_q.down_i8.w, lw.ctrl_q.down_i8.scale,
                lw.ctrl_k.down_i8.w, lw.ctrl_k.down_i8.scale,
                lw.ctrl_v.down_i8.w, lw.ctrl_v.down_i8.scale,
                lw.ctrl_q.forget_i8.w, lw.ctrl_q.forget_i8.scale,
                lw.ctrl_k.forget_i8.w, lw.ctrl_k.forget_i8.scale,
                lw.ctrl_v.forget_i8.w, lw.ctrl_v.forget_i8.scale,
                lw.ctrl_q.gain_i8.w, lw.ctrl_q.gain_i8.scale,
                lw.ctrl_k.gain_i8.w, lw.ctrl_k.gain_i8.scale,
                lw.ctrl_v.gain_i8.w, lw.ctrl_v.gain_i8.scale,
                lw.q_input_norm, lw.k_input_norm, lw.v_input_norm,
                d_mg_concat_, d_mg_z_,
                d_norm_q_, d_norm_k_, d_norm_v_,
                H, cfg.gate_rank, cfg.rms_norm_eps, stream_);
        } else {
            launch_block_attn_res_bf16_to_f32(
                d_block_states, d_hidden, lw.attn_res_query, d_attn_in_,
                num_blocks, num_tokens, H, 3, cfg.rms_norm_eps, stream_);
            float* q_h = d_attn_in_ + 0 * th;
            float* k_h = d_attn_in_ + 1 * th;
            float* v_h = d_attn_in_ + 2 * th;
            if (d_messages != nullptr) {
                apply_message_gate_norm(lw.ctrl_q, q_h, d_messages + 0 * th, lw.q_input_norm, d_norm_q_, num_tokens);
                apply_message_gate_norm(lw.ctrl_k, k_h, d_messages + 1 * th, lw.k_input_norm, d_norm_k_, num_tokens);
                apply_message_gate_norm(lw.ctrl_v, v_h, d_messages + 2 * th, lw.v_input_norm, d_norm_v_, num_tokens);
            } else {
                launch_rmsnorm_f32_to_bf16(q_h, lw.q_input_norm, d_norm_q_, num_tokens, H, cfg.rms_norm_eps, stream_);
                launch_rmsnorm_f32_to_bf16(k_h, lw.k_input_norm, d_norm_k_, num_tokens, H, cfg.rms_norm_eps, stream_);
                launch_rmsnorm_f32_to_bf16(v_h, lw.v_input_norm, d_norm_v_, num_tokens, H, cfg.rms_norm_eps, stream_);
            }
        }
    }

    mark(1); // after pre_norm + msg_gate
    const int eff_start_pos = (lw.is_global || swa_start_pos < 0) ? start_pos : swa_start_pos;
    const int32_t* eff_d_pos = (lw.is_global || d_swa_pos == nullptr) ? d_pos : d_swa_pos;
    const int32_t* bb_spec = record_conv_hist ? d_branch_b_spec_ : nullptr;
    const int32_t* bpos    = batch_decode ? ((lw.is_global || d_batch_swa_pos == nullptr) ? d_batch_pos_ : d_batch_swa_pos) : nullptr;
    const int32_t* bslots  = batch_decode ? d_batch_slot_ids_ : nullptr;
    // 2. Q / K / V projections + Short Convolutions + L2Clip / RMSNorm
    const bool can_fused_qkv_q4 = (num_tokens <= MAX_VERIFY_K && (H & 31) == 0 &&
                                   lw.wq_exl3.trellis == nullptr && lw.wk_exl3.trellis == nullptr && lw.wv_exl3.trellis == nullptr &&
                                   lw.wq_q4.w != nullptr && lw.wk_q4.w != nullptr && lw.wv_q4.w != nullptr);
    if (can_fused_qkv_q4) {
        launch_gemm_q4_qkv_bf16(
            q_in, k_in, v_in,
            lw.wq_q4.w, lw.wq_q4.scale,
            lw.wk_q4.w, lw.wk_q4.scale,
            lw.wv_q4.w, lw.wv_q4.scale,
            d_q_, d_k_, d_v_,
            num_tokens, H_q * D, H_kv * D, H, stream_);
        launch_l2_clip_bf16(
            d_q_, lw.q_l2_scale, d_q_,
            num_tokens, H_q, D, cfg.qk_l2_clip_threshold,
            lw.is_global, eff_start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, eff_d_pos, bb_spec, bpos);
    } else {
        gemm_bf16_or_quant(q_in, lw.wq, lw.wq_i8, lw.wq_q4, d_q_, num_tokens, H_q * D, H, &lw.wq_exl3);
        launch_l2_clip_bf16(
            d_q_, lw.q_l2_scale, d_q_,
            num_tokens, H_q, D, cfg.qk_l2_clip_threshold,
            lw.is_global, eff_start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, eff_d_pos, bb_spec, bpos);

        gemm_bf16_or_quant(k_in, lw.wk, lw.wk_i8, lw.wk_q4, d_k_, num_tokens, H_kv * D, H, &lw.wk_exl3);
        gemm_bf16_or_quant(v_in, lw.wv, lw.wv_i8, lw.wv_q4, d_v_, num_tokens, H_kv * D, H, &lw.wv_exl3);
    }
    mark(2); // after Q/K/V proj

    if (batch_decode && batch_verify_groups > 0 && !lw.is_global && !st.use_kvarn_kv && !st.use_int8_kv && D == 128) {
        launch_sconv_kv_write_batch_verify_bf16(
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, st.k_conv_pre, st.v_conv_pre,
            st.k_conv_hist, st.v_conv_hist, st.k_cache, st.v_cache,
            batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_, bpos,
            H_kv, st.cache_slots, cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
    } else if (batch_decode && batch_verify_groups > 0 && lw.is_global && st.use_kvarn_kv && D == 128) {
        launch_sconv_dynamic_kv_batch_verify_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, st.k_conv_pre, st.v_conv_pre,
            st.k_conv_hist, st.v_conv_hist, d_dyn_w_,
            d_k_conv_, d_v_conv_,
            num_tokens, batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_,
            H, H_kv, cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
        launch_kv_cache_write_kvarn(
            d_k_conv_, d_v_conv_, st.k_kvarn_sink, st.v_kvarn_sink, st.k_kvarn_tail, st.v_kvarn_tail,
            st.kvarn_tiles, d_kvarn_rot_scratch_, kvarn_max_batch_tiles_,
            num_tokens, 0, H_kv, st.cache_slots, opts_.kvarn_mode, stream_,
            nullptr, -1, bslots, bpos, slot_kv_cap_);
    } else if (batch_decode && batch_verify_groups > 0 && lw.is_global && !st.use_kvarn_kv && st.use_int8_kv && D == 128) {
        launch_sconv_dynamic_kv_write_int8_batch_verify_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, st.k_conv_pre, st.v_conv_pre,
            st.k_conv_hist, st.v_conv_hist, d_dyn_w_,
            st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale,
            st.k_blk_min, st.k_blk_max,
            num_tokens, batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_, bpos,
            slot_kv_cap_, H, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
    } else if (batch_decode && batch_verify_groups > 0 && lw.is_global && !st.use_kvarn_kv && !st.use_int8_kv && D == 128) {
        launch_sconv_dynamic_kv_batch_verify_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, st.k_conv_pre, st.v_conv_pre,
            st.k_conv_hist, st.v_conv_hist, d_dyn_w_,
            d_k_conv_, d_v_conv_,
            num_tokens, batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_,
            H, H_kv, cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
        launch_kv_cache_write_bf16_batch(
            d_k_conv_, d_v_conv_, st.k_cache, st.v_cache,
            num_tokens, bslots, bpos, slot_kv_cap_, H_kv, D, stream_);
    } else if (batch_decode && !lw.is_global && !st.use_kvarn_kv && !st.use_int8_kv && D == 128) {
        launch_sconv_kv_write_batch_bf16(
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, st.k_cache, st.v_cache,
            num_tokens, bslots, bpos, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
    } else if (batch_decode && lw.is_global && st.use_kvarn_kv && D == 128) {
        launch_sconv_dynamic_kv_batch_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, d_dyn_w_,
            d_k_conv_, d_v_conv_,
            num_tokens, bslots, H, H_kv,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
        launch_kv_cache_write_kvarn(
            d_k_conv_, d_v_conv_, st.k_kvarn_sink, st.v_kvarn_sink, st.k_kvarn_tail, st.v_kvarn_tail,
            st.kvarn_tiles, d_kvarn_rot_scratch_, kvarn_max_batch_tiles_,
            num_tokens, 0, H_kv, st.cache_slots, opts_.kvarn_mode, stream_,
            nullptr, -1, bslots, bpos, slot_kv_cap_);
    } else if (batch_decode && lw.is_global && !st.use_kvarn_kv && st.use_int8_kv && D == 128) {
        launch_sconv_dynamic_kv_write_int8_batch_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, d_dyn_w_,
            st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale,
            st.k_blk_min, st.k_blk_max,
            num_tokens, bslots, bpos, slot_kv_cap_, H, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
    } else if (batch_decode && lw.is_global && !st.use_kvarn_kv && !st.use_int8_kv && D == 128) {
        launch_sconv_dynamic_kv_batch_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, d_dyn_w_,
            d_k_conv_, d_v_conv_,
            num_tokens, bslots, H, H_kv,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
        launch_kv_cache_write_bf16_batch(
            d_k_conv_, d_v_conv_, st.k_cache, st.v_cache,
            num_tokens, bslots, bpos, slot_kv_cap_, H_kv, D, stream_);
    } else if (!lw.is_global && num_tokens == 1 && !record_conv_hist && !st.use_kvarn_kv && !st.use_int8_kv && D == 128) {
        launch_sconv_kv_write_m1_bf16(
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, st.k_cache, st.v_cache,
            eff_start_pos, eff_d_pos, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
    } else if (!lw.is_global && num_tokens >= 2 && num_tokens <= 16 && !st.use_kvarn_kv && !st.use_int8_kv && D == 128) {
        launch_sconv_kv_write_small_m_bf16(
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state,
            record_conv_hist ? st.k_conv_hist : nullptr,
            record_conv_hist ? st.v_conv_hist : nullptr,
            st.k_cache, st.v_cache,
            num_tokens, eff_start_pos, eff_d_pos, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_, bb_spec);
    } else if (lw.is_global && num_tokens == 1 && !record_conv_hist && !st.use_kvarn_kv && st.use_int8_kv && D == 128 && opts_.max_chunk_tokens >= 2) {
        launch_sconv_dynamic_kv_write_int8_m1_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state, d_dyn_w_,
            st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale,
            st.k_blk_min, st.k_blk_max,
            eff_start_pos, eff_d_pos, H, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_);
    } else if (lw.is_global && num_tokens >= 2 && num_tokens <= 16 && !st.use_kvarn_kv && st.use_int8_kv && D == 128 && opts_.max_chunk_tokens >= 2 * num_tokens) {
        launch_sconv_dynamic_kv_write_int8_small_m_bf16(
            k_in, v_in, lw.k_sconv_proj, lw.v_sconv_proj,
            d_k_, d_v_, lw.k_sconv_static, lw.v_sconv_static,
            st.k_conv_state, st.v_conv_state,
            record_conv_hist ? st.k_conv_hist : nullptr,
            record_conv_hist ? st.v_conv_hist : nullptr,
            d_dyn_w_,
            st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale,
            st.k_blk_min, st.k_blk_max,
            num_tokens, eff_start_pos, eff_d_pos, H, H_kv, st.cache_slots,
            cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream_, bb_spec);
    } else {
        if (!lw.is_global) {
            launch_sconv_static_bf16(d_k_, lw.k_sconv_static, st.k_conv_state, d_k_conv_, num_tokens, H_kv * D, stream_,
                                     record_conv_hist ? st.k_conv_hist : nullptr, bb_spec);
            launch_sconv_static_bf16(d_v_, lw.v_sconv_static, st.v_conv_state, d_v_conv_, num_tokens, H_kv * D, stream_,
                                     record_conv_hist ? st.v_conv_hist : nullptr, bb_spec);
        } else {
            gemm_bf16(k_in, lw.k_sconv_proj, d_dyn_w_, num_tokens, H_kv * 4, H);
            launch_sconv_dynamic_bf16(d_k_, lw.k_sconv_static, d_dyn_w_, st.k_conv_state, d_k_conv_, num_tokens, H_kv, D, stream_,
                                      record_conv_hist ? st.k_conv_hist : nullptr, bb_spec);
            gemm_bf16(v_in, lw.v_sconv_proj, d_dyn_w_, num_tokens, H_kv * 4, H);
            launch_sconv_dynamic_bf16(d_v_, lw.v_sconv_static, d_dyn_w_, st.v_conv_state, d_v_conv_, num_tokens, H_kv, D, stream_,
                                      record_conv_hist ? st.v_conv_hist : nullptr, bb_spec);
        }

        launch_l2_clip_bf16(
            d_k_conv_, nullptr, d_k_conv_,
            num_tokens, H_kv, D, cfg.qk_l2_clip_threshold,
            false, eff_start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, eff_d_pos);
        launch_unweighted_rmsnorm_bf16(d_v_conv_, d_v_conv_, num_tokens * H_kv, D, cfg.rms_norm_eps, stream_);

        // 3. KV Cache write
        if (st.use_kvarn_kv) {
            launch_kv_cache_write_kvarn(
                d_k_conv_, d_v_conv_, st.k_kvarn_sink, st.v_kvarn_sink, st.k_kvarn_tail, st.v_kvarn_tail,
                st.kvarn_tiles, d_kvarn_rot_scratch_, kvarn_max_batch_tiles_,
                num_tokens, eff_start_pos, H_kv, st.cache_slots, opts_.kvarn_mode, stream_, eff_d_pos);
        } else if (st.use_int8_kv) {
            launch_kv_cache_write_int8(
                d_k_conv_, d_v_conv_, st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale,
                num_tokens, eff_start_pos, H_kv, D, st.cache_slots, !lw.is_global, stream_, eff_d_pos);
            if (st.k_blk_min && st.k_blk_max) {
                launch_kv_update_k_minmax_int8(
                    st.k_cache_i8, st.k_scale, st.k_blk_min, st.k_blk_max,
                    num_tokens, eff_start_pos, H_kv, st.cache_slots, stream_, eff_d_pos);
            }
        } else {
            launch_kv_cache_write_bf16(
                d_k_conv_, d_v_conv_, st.k_cache, st.v_cache,
                num_tokens, eff_start_pos, H_kv, D, st.cache_slots, !lw.is_global, stream_, eff_d_pos);
        }
    }

    mark(3); // after sconv + KV write
    // 4. Relative Position Bias + Attention Sinks (single fused launch on M=1, dual GEMM on M=2..8)
    if (!batch_decode && num_tokens == 1 && cfg.d_rel == 16 && (H & 7) == 0 && H_q <= 64) {
        launch_rel_sinks_l2clip_logits_m1_bf16(
            q_in, lw.wr_du, lw.sink_proj, lw.rel_l2_scale, lw.rel_proj,
            d_rel_st_, d_sinks_, d_rel_log_, d_sync_cnt_,
            H, H_q, cfg.rel_extent, cfg.d_rel, cfg.rel_l2_clip_threshold,
            lw.is_global, eff_start_pos, eff_d_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_);
    } else if (num_tokens <= MAX_VERIFY_K && (H % 8) == 0) {
        launch_gemm_dual_bf16_small_m(
            q_in, lw.wr_du, lw.sink_proj, d_rel_st_, d_sinks_,
            num_tokens, H_q * cfg.d_rel, H_q, H, stream_);
        if (!batch_decode && num_tokens == 1 && cfg.d_rel <= 32) {
            launch_rel_l2clip_logits_m1_bf16(
                d_rel_st_, lw.rel_l2_scale, lw.rel_proj, d_rel_log_,
                H_q, cfg.rel_extent, cfg.d_rel, cfg.rel_l2_clip_threshold,
                lw.is_global, eff_start_pos, eff_d_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_);
        } else if ((batch_decode || num_tokens >= 2) && num_tokens <= 16 && cfg.d_rel == 16) {
            launch_rel_l2clip_logits_small_m_bf16(
                d_rel_st_, lw.rel_l2_scale, lw.rel_proj, d_rel_log_,
                num_tokens, H_q, cfg.rel_extent, cfg.d_rel, cfg.rel_l2_clip_threshold,
                lw.is_global, eff_start_pos, eff_d_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, bb_spec, bpos);
        } else {
            launch_l2_clip_bf16(
                d_rel_st_, lw.rel_l2_scale, d_rel_st_,
                num_tokens, H_q, cfg.d_rel, cfg.rel_l2_clip_threshold,
                lw.is_global, eff_start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, eff_d_pos, bb_spec, bpos);
            if (num_tokens == 1) {
                launch_rel_logits_bf16(d_rel_st_, lw.rel_proj, d_rel_log_, H_q, cfg.rel_extent, cfg.d_rel, stream_);
            } else {
                gemm_bf16_nt(d_rel_st_, lw.rel_proj, d_rel_log_, num_tokens * H_q, cfg.rel_extent, cfg.d_rel);
            }
        }
    } else {
        gemm_bf16(q_in, lw.wr_du, d_rel_st_, num_tokens, H_q * cfg.d_rel, H);
        gemm_bf16(q_in, lw.sink_proj, d_sinks_, num_tokens, H_q, H);
        launch_l2_clip_bf16(
            d_rel_st_, lw.rel_l2_scale, d_rel_st_,
            num_tokens, H_q, cfg.d_rel, cfg.rel_l2_clip_threshold,
            lw.is_global, eff_start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, eff_d_pos);
        gemm_bf16_nt(d_rel_st_, lw.rel_proj, d_rel_log_, num_tokens * H_q, cfg.rel_extent, cfg.d_rel);
    }

    mark(4); // after rel_logits + sinks
    // 5. Causal Attention (SWA or Full) + Gated Output Projection + Post-Attention ShortConv
    const float* slot_bias_ptr = (lw.is_global && d_kv_logit_bias_ && (!batch_decode || use_fixed_frame_))
        ? (batch_decode
            ? d_kv_logit_bias_
            : (d_kv_logit_bias_ + ((use_fixed_frame_ || max_batch_slots_ > 1) ? ((size_t)active_prefill_slot_ * (size_t)slot_kv_cap_) : 0ULL)))
        : nullptr;
    float* eff_attn_split = (num_tokens <= std::max(MAX_VERIFY_K, 16)) ? d_attn_split_ : nullptr;
    if (st.use_kvarn_kv) {
        launch_inkling2_attention_kvarn(
            d_q_, st.k_kvarn_sink, st.v_kvarn_sink, st.k_kvarn_tail, st.v_kvarn_tail, st.kvarn_tiles,
            d_rel_log_, d_sinks_, d_attn_out_,
            num_tokens, eff_start_pos, H_q, H_kv, cfg.rel_extent, st.cache_slots,
            opts_.kvarn_mode, stream_, eff_d_pos, eff_attn_split,
            slot_bias_ptr, attn_max_splits_,
            (lw.is_global && !batch_decode && sparse_global_kv_) ? d_sparse_blocks_ : nullptr,
            bslots, bpos, slot_kv_cap_);
    } else if (st.use_int8_kv) {
        launch_inkling2_attention_int8kv(
            d_q_, st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale, d_rel_log_, d_sinks_, d_attn_out_,
            num_tokens, eff_start_pos, H_q, H_kv, D, cfg.rel_extent, st.cache_slots,
            lw.is_global ? 0 : cfg.sliding_window_size, stream_, eff_d_pos, eff_attn_split,
            slot_bias_ptr,
            lw.is_global ? st.k_blk_min : nullptr,
            lw.is_global ? st.k_blk_max : nullptr,
            lw.is_global ? d_sparse_blocks_ : nullptr, attn_max_splits_, bb_spec,
            bslots, bpos, slot_kv_cap_);
    } else {
        launch_inkling2_attention_bf16(
            d_q_, st.k_cache, st.v_cache, d_rel_log_, d_sinks_, d_attn_out_,
            num_tokens, eff_start_pos, H_q, H_kv, D, cfg.rel_extent, st.cache_slots,
            lw.is_global ? 0 : cfg.sliding_window_size, stream_, eff_d_pos, eff_attn_split,
            slot_bias_ptr, attn_max_splits_, bb_spec,
            bslots, bpos, slot_kv_cap_);
    }
    mark(5); // after attention

    if (num_tokens <= MAX_VERIFY_K && lw.gate_attn_q4.w != nullptr && (H % 32) == 0) {
        launch_gemm_q4_sigmoid_mul_bf16(
            q_in, lw.gate_attn_q4.w, lw.gate_attn_q4.scale, d_attn_out_,
            num_tokens, H_q * D, H, stream_);
    } else {
        gemm_bf16_or_quant(q_in, lw.gate_attn, lw.gate_attn_i8, lw.gate_attn_q4, d_gate_out_, num_tokens, H_q * D, H, &lw.gate_attn_exl3);
        launch_gated_sigmoid_mul_bf16(d_attn_out_, d_gate_out_, d_attn_out_, num_tokens * H_q * D, stream_);
    }
    if (!batch_decode && !is_block_boundary && num_tokens == 1 && !record_conv_hist &&
        lw.wo_exl3.trellis == nullptr && lw.wo_q4.w != nullptr && ((H_q * D) & 31) == 0) {
        launch_gemv_q4_sconv_add_m1_f32(
            d_attn_out_, lw.wo_q4.w, lw.wo_q4.scale,
            lw.attn_sconv_weight, st.attn_conv_state, d_hidden, d_residual_,
            H, H_q * D, stream_);
    } else {
        gemm_bf16_or_quant(d_attn_out_, lw.wo, lw.wo_i8, lw.wo_q4, d_proj_bf16_, num_tokens, H, H_q * D, &lw.wo_exl3);

        // 6. Post-attention ShortConv + Block boundary / attention residual (block_states stored in BF16)
        if (is_block_boundary) {
            if (batch_decode && batch_verify_groups > 0) {
                launch_sconv_static_batch_verify_bf16(
                    d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, st.attn_conv_pre,
                    st.attn_conv_hist, d_sconv_bf16_,
                    batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_, H, stream_);
            } else if (batch_decode) {
                launch_sconv_static_batch_bf16(d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, d_sconv_bf16_,
                                               num_tokens, bslots, H, stream_);
            } else {
                launch_sconv_static_bf16(d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, d_sconv_bf16_, num_tokens, H, stream_,
                                         record_conv_hist ? st.attn_conv_hist : nullptr, bb_spec);
            }
            launch_f32_to_bf16(d_hidden, d_block_states + (size_t)num_blocks * th, int(th), stream_);
            num_blocks++;
            launch_bf16_to_f32(d_sconv_bf16_, d_residual_, int(th), stream_);
        } else if (batch_decode && batch_verify_groups > 0) {
            launch_sconv_static_add_batch_verify_f32(
                d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, st.attn_conv_pre,
                st.attn_conv_hist, d_hidden, d_residual_,
                batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_, H, stream_);
        } else if (batch_decode) {
            launch_sconv_static_add_batch_f32(
                d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, d_hidden, d_residual_,
                num_tokens, bslots, H, stream_);
        } else {
            launch_sconv_static_add_f32(
                d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, d_hidden, d_residual_,
                num_tokens, H, stream_, record_conv_hist ? st.attn_conv_hist : nullptr, bb_spec);
        }
    }
    mark(6); // after gate+wo+sconv+res

    // 7. Block Attention Residual for MLP input + optional MLP message gate
    if (d_messages == nullptr && can_fused_bar_norm) {
        launch_block_attn_res_rmsnorm_bf16(
            d_block_states, d_residual_, lw.mlp_res_query,
            lw.mlp_norm, nullptr, nullptr, d_proj_bf16_, nullptr, nullptr,
            num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
    } else if (d_messages != nullptr && can_batched_mg_m1) {
        launch_bar_message_gate_single_m1_norm(
            d_block_states, d_residual_, lw.mlp_res_query, num_blocks, d_mlp_in_,
            d_messages + 3 * th,
            lw.ctrl_mlp.down_weight, lw.ctrl_mlp.forget_weight, lw.ctrl_mlp.gain_weight,
            lw.ctrl_mlp.down_i8.w, lw.ctrl_mlp.down_i8.scale,
            lw.ctrl_mlp.forget_i8.w, lw.ctrl_mlp.forget_i8.scale,
            lw.ctrl_mlp.gain_i8.w, lw.ctrl_mlp.gain_i8.scale,
            lw.mlp_norm, d_mg_concat_, d_mg_z_, d_mg_sq_, d_proj_bf16_,
            H, cfg.gate_rank, cfg.rms_norm_eps, stream_);
    } else if (d_messages != nullptr && can_batched_mg_sm) {
        launch_bar_message_gate_single_small_m_norm(
            d_block_states, d_residual_, lw.mlp_res_query, num_blocks, num_tokens, d_mlp_in_,
            d_messages + 3 * th,
            lw.ctrl_mlp.down_weight, lw.ctrl_mlp.forget_weight, lw.ctrl_mlp.gain_weight,
            lw.ctrl_mlp.down_i8.w, lw.ctrl_mlp.down_i8.scale,
            lw.ctrl_mlp.forget_i8.w, lw.ctrl_mlp.forget_i8.scale,
            lw.ctrl_mlp.gain_i8.w, lw.ctrl_mlp.gain_i8.scale,
            lw.mlp_norm, d_mg_concat_, d_mg_z_, d_proj_bf16_,
            H, cfg.gate_rank, cfg.rms_norm_eps, stream_);
    } else {
        launch_block_attn_res_bf16_to_f32(
            d_block_states, d_residual_, lw.mlp_res_query, d_mlp_in_,
            num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
        if (d_messages != nullptr) {
            apply_message_gate_norm(lw.ctrl_mlp, d_mlp_in_, d_messages + 3 * th, lw.mlp_norm, d_proj_bf16_, num_tokens);
        } else {
            launch_rmsnorm_f32_to_bf16(d_mlp_in_, lw.mlp_norm, d_proj_bf16_, num_tokens, H, cfg.rms_norm_eps, stream_);
        }
    }
    mark(7); // after mlp_res+mlp_mg+mlp_norm

    // 8. Sparse MoE Router (BF16 WMMA on prefill, fused BF16 GEMV+TopK on M=1, FP32 on M=2..8)
    // Optional opt-in decode/verify top-k pruning (NEFON_INK2_MOE_MAX_K, default off = lossless).
    static const int ink2_moe_max_k = []() {
        if (const char* s = std::getenv("NEFON_INK2_MOE_MAX_K")) {
            return std::max(2, std::min(16, std::atoi(s)));
        }
        return 16;
    }();
    const int eff_top_k = (num_tokens <= 16)
        ? std::min(cfg.num_experts_per_tok, ink2_moe_max_k)
        : cfg.num_experts_per_tok;

    if (num_tokens == 1 && lw.router_weight_bf16 != nullptr && (H & 7) == 0 &&
        cfg.n_routed_experts <= 128 && eff_top_k <= 16) {
        launch_router_gemv_topk_m1_bf16(
            d_proj_bf16_, lw.router_weight_bf16, lw.router_bias,
            d_router_logits_, d_sync_cnt_, d_topk_idx_, d_topk_w_,
            cfg.n_routed_experts, H, eff_top_k, cfg.route_scale, stream_);
    } else if (num_tokens >= 16 && lw.router_weight_bf16 != nullptr) {
#if defined(__HIP_PLATFORM_AMD__)
        // Emit BF16 output with FP32 accumulation to avoid RDNA3 rocBLAS BF16->F32 fallback across all 48 layers.
        __nv_bfloat16* d_router_bf16 = reinterpret_cast<__nv_bfloat16*>(d_router_logits_);
        gemm_bf16(d_proj_bf16_, lw.router_weight_bf16, d_router_bf16, num_tokens, cfg.n_routed_experts, H);
        launch_router_topk_bf16(
            d_router_bf16, lw.router_bias, d_topk_idx_, d_topk_w_,
            num_tokens, cfg.n_routed_experts, eff_top_k, cfg.route_scale, stream_);
#else
        gemm_bf16_to_f32(d_proj_bf16_, lw.router_weight_bf16, d_router_logits_, num_tokens, cfg.n_routed_experts, H);
        launch_router_topk_f32(
            d_router_logits_, lw.router_bias, d_topk_idx_, d_topk_w_,
            num_tokens, cfg.n_routed_experts, eff_top_k, cfg.route_scale, stream_);
#endif
    } else if (num_tokens <= MAX_VERIFY_K && (H % 8) == 0) {
        if (lw.router_weight_bf16 != nullptr) {
            launch_gemm_small_m_bf16_to_f32(
                d_proj_bf16_, lw.router_weight_bf16, d_router_logits_, num_tokens, cfg.n_routed_experts, H, stream_);
        } else {
            launch_gemm_bf16_wf32_to_f32_small_m(
                d_proj_bf16_, lw.router_weight, d_router_logits_, num_tokens, cfg.n_routed_experts, H, stream_);
        }
        launch_router_topk_f32(
            d_router_logits_, lw.router_bias, d_topk_idx_, d_topk_w_,
            num_tokens, cfg.n_routed_experts, eff_top_k, cfg.route_scale, stream_);
    } else {
        launch_bf16_to_f32(d_proj_bf16_, d_router_x_, int(th), stream_);
        gemm_f32(d_router_x_, lw.router_weight, d_router_logits_, num_tokens, cfg.n_routed_experts, H);
        launch_router_topk_f32(
            d_router_logits_, lw.router_bias, d_topk_idx_, d_topk_w_,
            num_tokens, cfg.n_routed_experts, eff_top_k, cfg.route_scale, stream_);
    }
    mark(8); // after router+topk

    bool fused_mlp_sconv = false;
    if (lw.expert_format == ExpertFormat::NVFP4) {
        launch_moe_nvfp4_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.nvfp4_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, eff_top_k,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else if (lw.expert_format == ExpertFormat::MXFP8) {
        launch_moe_mxfp8_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.mxfp8_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, eff_top_k,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_);
    } else if (lw.expert_format == ExpertFormat::INT8) {
        launch_moe_int8_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.int8_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, eff_top_k,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else if (lw.expert_format == ExpertFormat::Q4) {
        launch_moe_q4_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.q4_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, eff_top_k,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else if (lw.expert_format == ExpertFormat::EXL3) {
        fused_mlp_sconv = (!batch_decode && num_tokens == 1 && !record_conv_hist &&
                           moe_scratch_.out_f32 != nullptr && moe_scratch_.out_f32_bytes >= (1ULL << 20));
        launch_moe_exl3_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.exl3_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, eff_top_k,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts,
            fused_mlp_sconv ? lw.mlp_sconv_weight : nullptr,
            fused_mlp_sconv ? st.mlp_conv_state : nullptr,
            fused_mlp_sconv ? d_residual_ : nullptr,
            fused_mlp_sconv ? d_hidden : nullptr);
    } else {
        launch_moe_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.bf16_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, eff_top_k,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    }

    mark(9); // after moe
    if (!fused_mlp_sconv) {
        if (batch_decode && batch_verify_groups > 0) {
            launch_sconv_static_add_batch_verify_f32(
                d_sconv_bf16_, lw.mlp_sconv_weight, st.mlp_conv_state, st.mlp_conv_pre,
                st.mlp_conv_hist, d_residual_, d_hidden,
                batch_verify_groups, d_group_slots_, d_group_offs_, d_group_lens_, H, stream_);
        } else if (batch_decode) {
            launch_sconv_static_add_batch_f32(
                d_sconv_bf16_, lw.mlp_sconv_weight, st.mlp_conv_state, d_residual_, d_hidden,
                num_tokens, bslots, H, stream_);
        } else {
            launch_sconv_static_add_f32(
                d_sconv_bf16_, lw.mlp_sconv_weight, st.mlp_conv_state, d_residual_, d_hidden,
                num_tokens, H, stream_, record_conv_hist ? st.mlp_conv_hist : nullptr, bb_spec);
        }
    }
    mark(10); // after post_sconv
    if (lprof) {
        HF_CUDA_CHECK(cudaEventSynchronize(ev[10]));
        float dt[10]{}, tot = 0.0f;
        for (int i = 0; i < 10; ++i) {
            HF_CUDA_CHECK(cudaEventElapsedTime(&dt[i], ev[i], ev[i + 1]));
        }
        HF_CUDA_CHECK(cudaEventElapsedTime(&tot, ev[0], ev[10]));
        for (int i = 0; i < 11; ++i) (void)cudaEventDestroy(ev[i]);
        std::printf("[INK2 L%02d%s T=%d pos=%d] pre_mg=%.3f qkv=%.3f scv_kv=%.3f rel=%.3f attn=%.3f g_wo=%.3f mlp_mg=%.3f rtr=%.3f moe=%.3f post=%.3f TOT=%.3f ms\n",
                    logical_idx, lw.is_global ? "G" : "S", num_tokens, start_pos,
                    dt[0], dt[1], dt[2], dt[3], dt[4], dt[5], dt[6], dt[7], dt[8], dt[9], tot);
    }
}

void Inkling2Engine::run_decode_step_body() {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)H;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;

    // 1. Embed + embed_norm -> d_hidden_
    dim3 emb_grid((H + 255) / 256, 1);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, 1, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, 1, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);

    int num_blocks = 0;
    int logical_idx = 0;
    auto maybe_tap = [&](int v) {
        if (!capture_taps_) return;
        float* dst = nullptr;
        if (v == 5)       dst = d_taps_[0];
        else if (v == 23) dst = d_taps_[1];
        else if (v == 41) dst = d_taps_[2];
        if (dst) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
    };

    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, false, false, 0, -1, d_swa_pos_);
    }

    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, false, false, 0, -1, d_swa_pos_);
    }

    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, 1, H, 4, cfg.rms_norm_eps, stream_);
            maybe_tap(logical_idx);
            run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, d_messages_, false, false, 0, -1, d_swa_pos_);
        }
    }

    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, false, false, 0, -1, d_swa_pos_);
    }

    launch_block_attn_res_bf16_to_f32(
        d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
        num_blocks, 1, H, 1, cfg.rms_norm_eps, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, 1, H, cfg.rms_norm_eps, stream_);
    if (capture_taps_) {
        launch_bf16_to_f32(d_proj_bf16_, d_taps_[3], int(th), stream_);
    }
    project_unembed_f32(d_proj_bf16_, d_logits_, 1);
    launch_softcap_f32(d_logits_, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
}

void Inkling2Engine::run_verify_step_body(int K) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)K * H;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)H * 3 * sizeof(float);

    // 0. Snapshot all 48 logical layers' conv states inside the graph (192 memcpys -> 1 launch!)
    if (d_sconv_commit_entries_ != nullptr && sconv_commit_count_ > 0) {
        launch_sconv_snapshot_state_batched(
            d_sconv_commit_entries_, sconv_commit_count_,
            std::max(H, cfg.num_key_value_heads * cfg.head_dim), stream_);
    } else {
        for (auto& st : logical_states_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_pre, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_pre, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_pre, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_pre, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        }
    }

    // 1. Embed + embed_norm -> d_hidden_ (FP32)
    dim3 emb_grid((H + 255) / 256, K);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, K, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, K, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);

    int num_blocks = 0;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;
    int logical_idx = 0;
    auto maybe_tap = [&](int v) {
        if (!capture_taps_) return;
        float* dst = nullptr;
        if (v == 5)       dst = d_taps_[0];
        else if (v == 23) dst = d_taps_[1];
        else if (v == 41) dst = d_taps_[2];
        if (dst) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
    };

    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, true, false, 0, -1, d_swa_pos_);
    }

    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, true, false, 0, -1, d_swa_pos_);
    }

    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, K, H, 4, cfg.rms_norm_eps, stream_);
            maybe_tap(logical_idx);
            run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, d_messages_, true, false, 0, -1, d_swa_pos_);
        }
    }

    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, true, false, 0, -1, d_swa_pos_);
    }

    launch_block_attn_res_bf16_to_f32(
        d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
        num_blocks, K, H, 1, cfg.rms_norm_eps, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, K, H, cfg.rms_norm_eps, stream_);
    if (capture_taps_) {
        launch_bf16_to_f32(d_proj_bf16_, d_taps_[3], int(th), stream_);
    }
    project_unembed_f32(d_proj_bf16_, d_logits_, K);
    launch_softcap_f32(d_logits_, K * cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
}

void Inkling2Engine::run_batch_decode_step_body(int B) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)B * H;

    // 1. Embed + embed_norm -> d_hidden_ (FP32)
    dim3 emb_grid((H + 255) / 256, B);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, B, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, B, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);

    int num_blocks = 0;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;
    int logical_idx = 0;

    auto maybe_tap = [&](int v) {
        if (!capture_taps_) return;
        float* dst = nullptr;
        if (v == 5)       dst = d_taps_[0];
        else if (v == 23) dst = d_taps_[1];
        else if (v == 41) dst = d_taps_[2];
        if (dst) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
    };

    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, B, 0, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false, true, 0, -1, nullptr, d_batch_swa_pos_);
    }

    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, B, 0, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false, true, 0, -1, nullptr, d_batch_swa_pos_);
    }

    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            maybe_tap(logical_idx);
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, B, H, 4, cfg.rms_norm_eps, stream_);
            run_layer(logical_idx, B, 0, nullptr, d_hidden_, d_block_states_, num_blocks, d_messages_, false, true, 0, -1, nullptr, d_batch_swa_pos_);
        }
    }

    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, B, 0, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false, true, 0, -1, nullptr, d_batch_swa_pos_);
    }

    launch_block_attn_res_bf16_to_f32(
        d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
        num_blocks, B, H, 1, cfg.rms_norm_eps, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, B, H, cfg.rms_norm_eps, stream_);
    if (capture_taps_) {
        launch_bf16_to_f32(d_proj_bf16_, d_taps_[3], int(th), stream_);
    }
    project_unembed_f32(d_proj_bf16_, d_logits_, B);
    launch_softcap_f32(d_logits_, B * cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
}

void Inkling2Engine::run_batch_verify_step_body(int num_groups, int total_M) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)total_M * H;

    dim3 emb_grid((H + 255) / 256, total_M);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, total_M, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, total_M, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);

    int num_blocks = 0;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;
    int logical_idx = 0;

    auto maybe_tap = [&](int v) {
        if (!capture_taps_) return;
        float* dst = nullptr;
        if (v == 5)       dst = d_taps_[0];
        else if (v == 23) dst = d_taps_[1];
        else if (v == 41) dst = d_taps_[2];
        if (dst) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
    };

    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, total_M, 0, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr,
                  true, true, num_groups, -1, nullptr, d_batch_swa_pos_);
    }

    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, total_M, 0, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr,
                  true, true, num_groups, -1, nullptr, d_batch_swa_pos_);
    }

    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            maybe_tap(logical_idx);
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, total_M, H, 4, cfg.rms_norm_eps, stream_);
            run_layer(logical_idx, total_M, 0, nullptr, d_hidden_, d_block_states_, num_blocks, d_messages_,
                      true, true, num_groups, -1, nullptr, d_batch_swa_pos_);
        }
    }

    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, total_M, 0, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr,
                  true, true, num_groups, -1, nullptr, d_batch_swa_pos_);
    }

    launch_block_attn_res_bf16_to_f32(
        d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
        num_blocks, total_M, H, 1, cfg.rms_norm_eps, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, total_M, H, cfg.rms_norm_eps, stream_);
    if (capture_taps_) {
        launch_bf16_to_f32(d_proj_bf16_, d_taps_[3], int(th), stream_);
    }
    project_unembed_f32(d_proj_bf16_, d_logits_, total_M);
    launch_softcap_f32(d_logits_, total_M * cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
}

void Inkling2Engine::forward_chunk(
    const int32_t* h_tokens,
    int num_tokens,
    bool compute_last_logits,
    bool verify_all_logits,
    bool rehydrate_mode,
    int rehydrate_global_start,
    int rehydrate_swa_start)
{
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)num_tokens * H;
    const int slot = active_prefill_slot_;

    if (!rehydrate_mode) {
        if (use_fixed_frame_) {
            if (slot_cursors_[slot].logical_pos + num_tokens > opts_.max_seq_len) {
                throw std::runtime_error("Inkling2Engine: logical sequence length exceeds max_seq_len");
            }
            if (cur_pos_ + num_tokens > ff_cfg_.frame_cap()) {
                compact_fixed_frame_slot(slot, num_tokens);
                cur_pos_ = slot_cursors_[slot].phys_pos;
            }
        } else if (cur_pos_ + num_tokens > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine: sequence length exceeds max_seq_len");
        }
    }

    const int start_pos = rehydrate_mode ? rehydrate_global_start : cur_pos_;
    const int swa_start_pos = rehydrate_mode
        ? rehydrate_swa_start
        : (use_fixed_frame_ ? static_cast<int>(slot_cursors_[slot].swa_pos) : cur_pos_);

    // Optional lightweight stage timing when NEFON_INK2_PROF=1
    const bool prof = (std::getenv("NEFON_INK2_PROF") != nullptr);
    const bool use_graph = (!rehydrate_mode && active_prefill_slot_ == 0 && num_tokens == 1 &&
                            compute_last_logits && !verify_all_logits &&
                            !prof && std::getenv("NEFON_NO_GRAPH") == nullptr);

    if (use_graph) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_pos_, &swa_start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (!decode_graph_exec_) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_decode_step_body();
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &decode_graph_));
            HF_CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream_));
        if (capture_taps_ && tap_cb_) {
            tap_cb_(d_taps_, swa_start_pos, 1);
        }
        slot_cursors_[0].on_append(1);
        cur_pos_ = slot_cursors_[0].phys_pos;
        slot_pos_[0] = cur_pos_;
        return;
    }
    auto now_ms = [&]() -> double {
        if (!prof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_embed = 0, t_prelude = 0, t_loop0 = 0, t_loop12 = 0, t_epilogue = 0, t_unembed = 0;
    double ts0 = now_ms();

    // 1. Embed + embed_norm -> d_hidden_ (FP32)
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_token_ids_, h_tokens, (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    dim3 emb_grid((H + 255) / 256, num_tokens);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, num_tokens, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, num_tokens, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);
    double ts1 = now_ms(); t_embed = ts1 - ts0;

    int num_blocks = 0;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;

    auto maybe_tap = [&](int v) {
        if (!capture_taps_) return;
        float* dst = nullptr;
        if (v == 5)       dst = d_taps_[0];
        else if (v == 23) dst = d_taps_[1];
        else if (v == 41) dst = d_taps_[2];
        if (dst) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
    };

    // 2. Prelude: physical layers 0..5 (logical 0..5)
    int logical_idx = 0;
    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, verify_all_logits, false, 0, swa_start_pos);
    }
    double ts2 = now_ms(); t_prelude = ts2 - ts1;

    // Save pre-loop states
    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    // 3. First pass over loop core: physical layers 6..17 (logical 6..17)
    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, verify_all_logits, false, 0, swa_start_pos);
    }
    double ts3 = now_ms(); t_loop0 = ts3 - ts2;

    // 4. Subsequent passes (passes 1..loop_num_passes-1) with cross-pass messages
    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

        // Reset hidden_states and block_states to pre-loop state
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, num_tokens, H, 4, cfg.rms_norm_eps, stream_);
            maybe_tap(logical_idx);
            run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, d_messages_, verify_all_logits, false, 0, swa_start_pos);
        }
    }
    double ts4 = now_ms(); t_loop12 = ts4 - ts3;

    // 5. Epilogue: physical layers 18..23 (logical 42..47)
    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, verify_all_logits, false, 0, swa_start_pos);
    }
    double ts5 = now_ms(); t_epilogue = ts5 - ts4;

    // 6. Final Block Attention Residual -> Final RMSNorm -> Unembed -> Logit Softcap
    if (verify_all_logits || capture_taps_) {
        launch_block_attn_res_bf16_to_f32(
            d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
            num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
        launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, num_tokens, H, cfg.rms_norm_eps, stream_);
        if (capture_taps_) {
            launch_bf16_to_f32(d_proj_bf16_, d_taps_[3], int(th), stream_);
            if (!verify_all_logits && !rehydrate_mode) {
                if (active_prefill_slot_ == 0) {
                    if (tap_cb_) tap_cb_(d_taps_, swa_start_pos, num_tokens);
                } else {
                    if (slot_tap_cb_) slot_tap_cb_(active_prefill_slot_, d_taps_, swa_start_pos, num_tokens);
                }
            }
        }
        if (verify_all_logits) {
            project_unembed_f32(d_proj_bf16_, d_logits_, num_tokens);
            launch_softcap_f32(d_logits_, num_tokens * cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
        } else if (compute_last_logits) {
            const __nv_bfloat16* last_bf16 = d_proj_bf16_ + (size_t)(num_tokens - 1) * H;
            project_unembed_f32(last_bf16, d_logits_, 1);
            launch_softcap_f32(d_logits_, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
        }
    } else if (compute_last_logits) {
        launch_block_attn_res_bf16_to_f32(
            d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
            num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
        const float* last_h = d_mlp_in_ + (size_t)(num_tokens - 1) * H;
        launch_rmsnorm_f32_to_bf16(last_h, weights_.final_norm, d_proj_bf16_, 1, H, cfg.rms_norm_eps, stream_);
        project_unembed_f32(d_proj_bf16_, d_logits_, 1);
        launch_softcap_f32(d_logits_, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
    }
    double ts6 = now_ms(); t_unembed = ts6 - ts5;
    if (prof) {
        std::printf("[INK2 PROF T=%d pos=%d] embed=%.1fms prelude(6)=%.1fms loop0(12)=%.1fms loop1+2(24)=%.1fms epilogue(6)=%.1fms unembed=%.1fms TOTAL=%.1fms\n",
                    num_tokens, start_pos, t_embed, t_prelude, t_loop0, t_loop12, t_epilogue, t_unembed, ts6 - ts0);
    }

    if (!rehydrate_mode) {
        slot_cursors_[slot].on_append(num_tokens);
        cur_pos_ = slot_cursors_[slot].phys_pos;
        slot_pos_[slot] = cur_pos_;
    }
}

void Inkling2Engine::prefill_slot(int slot, const int32_t* h_tokens, int num_tokens, float* h_logits_out) {
    if (num_tokens <= 0) return;
    if (slot == 0) {
        forward(h_tokens, num_tokens, h_logits_out);
        slot_pos_[0] = cur_pos_;
        return;
    }
    if (slot < 0 || slot >= max_batch_slots_) {
        throw std::runtime_error("Inkling2Engine::prefill_slot: invalid slot " + std::to_string(slot));
    }
    if (use_fixed_frame_) {
        if (slot_cursors_[slot].logical_pos + num_tokens > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine::prefill_slot: logical sequence length exceeded max_seq_len");
        }
    } else if (slot_pos_[slot] + num_tokens > slot_kv_cap_) {
        throw std::runtime_error("Inkling2Engine::prefill_slot: slot KV capacity exceeded (" +
                                 std::to_string(slot_pos_[slot] + num_tokens) + " > " + std::to_string(slot_kv_cap_) + ")");
    }
    const auto& cfg = weights_.cfg;
    const int H_kv = cfg.num_key_value_heads;
    const int D    = cfg.head_dim;
    const int H    = cfg.hidden_size;
    const size_t kv_conv_off = (size_t)slot * H_kv * D * 3;
    const size_t h_conv_off  = (size_t)slot * H * 3;
    const size_t glob_tok_off = (size_t)slot * slot_kv_cap_;
    const size_t glob_blk_off = glob_tok_off / 64;

    const std::vector<LogicalLayerState> saved_states = logical_states_;
    const int saved_cur_pos = cur_pos_;
    const bool saved_taps = capture_taps_;

    struct RestoreGuard {
        Inkling2Engine& e;
        const std::vector<LogicalLayerState>& st;
        int pos;
        bool taps;
        ~RestoreGuard() {
            e.logical_states_ = st;
            e.cur_pos_ = pos;
            e.capture_taps_ = taps;
            e.active_prefill_slot_ = 0;
        }
    } guard{*this, saved_states, saved_cur_pos, saved_taps};

    for (auto& st : logical_states_) {
        if (!st.is_global) {
            const size_t swa_off = (size_t)slot * st.cache_slots * H_kv * D;
            st.k_cache += swa_off;
            st.v_cache += swa_off;
        } else if (st.use_kvarn_kv) {
            const size_t slot_tiles = size_t(slot_kv_cap_) >> 7;
            st.kvarn_tiles  += size_t(slot) * slot_tiles * size_t(H_kv) * size_t(st.kvarn_tile_bytes);
            st.k_kvarn_sink += size_t(slot) * size_t(kvarn::KVARN_GROUP) * size_t(H_kv) * size_t(D);
            st.v_kvarn_sink += size_t(slot) * size_t(kvarn::KVARN_GROUP) * size_t(H_kv) * size_t(D);
            st.k_kvarn_tail += size_t(slot) * size_t(2 * kvarn::KVARN_GROUP) * size_t(H_kv) * size_t(D);
            st.v_kvarn_tail += size_t(slot) * size_t(2 * kvarn::KVARN_GROUP) * size_t(H_kv) * size_t(D);
            st.cache_slots   = slot_kv_cap_;
        } else if (st.use_int8_kv) {
            st.k_cache_i8 += glob_tok_off * H_kv * D;
            st.v_cache_i8 += glob_tok_off * H_kv * D;
            st.k_scale    += glob_tok_off * H_kv * 4;
            st.v_scale    += glob_tok_off * H_kv * 4;
            if (st.k_blk_min) st.k_blk_min += glob_blk_off * H_kv * D;
            if (st.k_blk_max) st.k_blk_max += glob_blk_off * H_kv * D;
            st.cache_slots = slot_kv_cap_;
        } else if (use_fixed_frame_) {
            st.k_cache    += glob_tok_off * H_kv * D;
            st.v_cache    += glob_tok_off * H_kv * D;
            st.cache_slots = slot_kv_cap_;
        }
        st.k_conv_state    += kv_conv_off;
        st.v_conv_state    += kv_conv_off;
        st.attn_conv_state += h_conv_off;
        st.mlp_conv_state  += h_conv_off;
    }

    active_prefill_slot_ = slot;
    const bool want_slot_taps = saved_taps && (slot_tap_cb_ != nullptr);
    constexpr int kTapWindow = 512;
    cur_pos_ = slot_pos_[slot];

    const int max_ch = use_fixed_frame_
        ? std::min(opts_.max_chunk_tokens, std::max(64, ff_cfg_.verbatim_tail_cap() - 64))
        : opts_.max_chunk_tokens;
    int offset = 0;
    while (offset < num_tokens) {
        const int chunk = std::min(max_ch, num_tokens - offset);
        const bool is_last = (offset + chunk == num_tokens);
        capture_taps_ = want_slot_taps && (offset + chunk > num_tokens - kTapWindow);
        forward_chunk(h_tokens + offset, chunk, is_last && (h_logits_out != nullptr));
        offset += chunk;
    }
    slot_pos_[slot] = cur_pos_;
    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_logits_out, d_logits_, (size_t)cfg.unpadded_vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    // Always sync after each chunk so batch schedulers never pile multiple seconds of
    // async prefill chunks onto the stream while decoding_count == 0.
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::forward(const int32_t* h_tokens, int num_tokens, float* h_logits_out) {
    if (num_tokens <= 0) return;
    constexpr int kTapWindow = 512; // DFlash-2 SWA window; earlier prefill tokens are overwritten before decode
    const bool saved_capture = capture_taps_;
    const int max_ch = use_fixed_frame_
        ? std::min(opts_.max_chunk_tokens, std::max(64, ff_cfg_.verbatim_tail_cap() - 64))
        : opts_.max_chunk_tokens;
    int offset = 0;
    while (offset < num_tokens) {
        const int chunk = std::min(max_ch, num_tokens - offset);
        const bool is_last = (offset + chunk == num_tokens);
        if (saved_capture) {
            capture_taps_ = (offset + chunk > num_tokens - kTapWindow);
        }
        forward_chunk(h_tokens + offset, chunk, is_last && (h_logits_out != nullptr));
        offset += chunk;
    }
    capture_taps_ = saved_capture;
    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_logits_out, d_logits_, (size_t)weights_.cfg.unpadded_vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::forward_photon_middle(const int32_t* h_tokens, int num_tokens) {
    if (num_tokens <= 0) return;
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;
    constexpr int C = 4;

    const int max_ch = use_fixed_frame_
        ? std::min(opts_.max_chunk_tokens, std::max(64, (ff_cfg_.verbatim_tail_cap() - 64) * C))
        : opts_.max_chunk_tokens;
    int offset = 0;
    while (offset < num_tokens) {
        int chunk = std::min(max_ch, num_tokens - offset);
        chunk &= ~(C - 1);
        if (chunk <= 0) {
            // Tail < 4 tokens: run exact
            forward_chunk(h_tokens + offset, num_tokens - offset, false, false);
            break;
        }
        const int M_c = chunk / C;
        if (use_fixed_frame_) {
            if (cur_pos_ + M_c > ff_cfg_.frame_cap()) {
                compact_fixed_frame_slot(0, M_c);
            }
        } else if (cur_pos_ + M_c > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine::forward_photon_middle: sequence length exceeds max_seq_len");
        }
        const int start_pos = cur_pos_;
        const int swa_start = use_fixed_frame_ ? static_cast<int>(slot_cursors_[0].swa_pos) : start_pos;
        const size_t th_full = (size_t)chunk * H;
        const size_t th_c    = (size_t)M_c * H;

        // 1. Exact 1x embed + preamble (L0..L5, all SWA-512)
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_token_ids_, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        dim3 emb_grid((H + 255) / 256, chunk);
        embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
            d_token_ids_, weights_.embed_weight, d_proj_bf16_, chunk, H, cfg.vocab_size);
        launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, chunk, H, cfg.rms_norm_eps, stream_);
        launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th_full), stream_);

        int num_blocks = 0;
        int logical_idx = 0;
        for (int l = 0; l < loop_start; ++l, ++logical_idx) {
            run_layer(logical_idx, chunk, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false, false, 0, swa_start);
        }

        // 2. Training-free C=4 RMS-preserving pool of hidden + pre-loop block states
        launch_photon_rms_pool4_f32(d_hidden_, d_pre_loop_hidden_, M_c, H, cfg.rms_norm_eps, stream_);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_hidden_, d_pre_loop_hidden_, th_c * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        const int num_pre_loop_blocks = num_blocks;
        for (int b = 0; b < num_pre_loop_blocks; ++b) {
            launch_photon_rms_pool4_bf16(
                d_block_states_ + (size_t)b * th_full,
                d_pre_loop_blocks_ + (size_t)b * th_c,
                M_c, H, cfg.rms_norm_eps, stream_);
        }
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th_c * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }

        // Mark these M_c global KV slots with bounded log-mass bias: min(alpha * ln(4), max_bias)
        const float bounded_log_c = hf::inkling2_log_mass_bias(4.0f);
        launch_fill_f32(d_kv_logit_bias_ + start_pos, bounded_log_c, M_c, stream_);

        // 3. Coarse deep layers (Loop Passes 0..2 + Epilogue, 42 layers on M_c tokens)
        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            run_layer(logical_idx, M_c, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false, false, 0, swa_start);
        }
        for (int pass = 1; pass < cfg.num_passes; ++pass) {
            const int skip = num_pre_loop_blocks + 1;
            const int num_prev_blocks = std::max(0, num_blocks - skip);
            if (num_prev_blocks > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th_c,
                    (size_t)num_prev_blocks * th_c * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_hidden_, d_hidden_, th_c * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_hidden_, d_pre_loop_hidden_, th_c * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            if (num_pre_loop_blocks > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th_c * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            num_blocks = num_pre_loop_blocks;

            for (int i = 0; i < n_loop; ++i, ++logical_idx) {
                const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
                launch_block_attn_res_bf16_to_bf16(
                    d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                    num_prev_blocks, M_c, H, 4, cfg.rms_norm_eps, stream_);
                run_layer(logical_idx, M_c, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, d_messages_, false, false, 0, swa_start);
            }
        }
        for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
            run_layer(logical_idx, M_c, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false, false, 0, swa_start);
        }

        const int new_raw_end = static_cast<int>(slot_cursors_[0].logical_pos) + chunk;
        slot_cursors_[0].on_photon_append(M_c, C, new_raw_end);
        cur_pos_ = slot_cursors_[0].phys_pos;
        slot_pos_[0] = cur_pos_;
        offset += chunk;
    }
}

__global__ void __launch_bounds__(256) argmax_rows_f32_kernel(
    const float* __restrict__ logits,
    int V,
    int32_t* __restrict__ out_ids)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* x = logits + (size_t)row * V;

    float best_v = -1e30f;
    int32_t best_i = 0;
    const int V4 = V >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < V4; i += 256) {
        const float4 v = x4[i];
        const int base = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base + 0; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (V4 << 2) + tid; i < V; i += 256) {
        const float v = x[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if (lane == 0) { sm_v[warp] = best_v; sm_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm_v[lane] : -1e30f;
        int32_t idx = (lane < 8) ? sm_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_ids[row] = idx;
    }
}

int32_t Inkling2Engine::forward_greedy(const int32_t* h_tokens, int num_tokens) {
    if (num_tokens <= 0) return 0;
    const int V = weights_.cfg.unpadded_vocab_size;
    if (num_tokens == 1) {
        forward_chunk(h_tokens, 1, true, false);
        argmax_rows_f32_kernel<<<1, 256, 0, stream_>>>(d_logits_, V, d_argmax_out_);
        int32_t best = 0;
        HF_CUDA_CHECK(cudaMemcpyAsync(&best, d_argmax_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return best;
    }
    forward(h_tokens, num_tokens, nullptr);
    // For multi-token prefill, forward(nullptr) didn't compute logits; run standard path if needed
    std::vector<float> logits(V);
    reset_cache();
    forward(h_tokens, num_tokens, logits.data());
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < V; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

void Inkling2Engine::forward_verify_argmax(const int32_t* h_tokens, int K, int32_t* h_argmax_out, int branch_b_spec) {
    if (K <= 0 || K > MAX_VERIFY_K) {
        throw std::runtime_error("Inkling2Engine::forward_verify_argmax: K must be in [1, MAX_VERIFY_K]");
    }
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);

    if (use_fixed_frame_ && cur_pos_ + K > ff_cfg_.frame_cap()) {
        compact_fixed_frame_slot(0, K);
    }
    verify_saved_pos_ = cur_pos_;
    verify_saved_swa_pos_ = slot_cursors_[0].swa_pos;
    verify_saved_logical_pos_ = slot_cursors_[0].logical_pos;
    verify_k_ = K;
    verify_branch_b_spec_ = branch_b_spec;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_branch_b_spec_, &branch_b_spec, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    const bool use_graph = (K >= 2 && K <= MAX_VERIFY_K &&
                            std::getenv("NEFON_INK2_PROF") == nullptr &&
                            std::getenv("NEFON_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (!use_fixed_frame_ && cur_pos_ + K > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine: sequence length exceeds max_seq_len");
        }
        const int32_t swa_p = static_cast<int32_t>(verify_saved_swa_pos_);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_pos_, &swa_p, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (!verify_graph_execs_[K]) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_verify_step_body(K);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &verify_graphs_[K]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&verify_graph_execs_[K], verify_graphs_[K], nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(verify_graph_execs_[K], stream_));
        slot_cursors_[0].on_append(K);
        cur_pos_ = slot_cursors_[0].phys_pos;
        slot_pos_[0] = cur_pos_;
    } else {
        if (d_sconv_commit_entries_ != nullptr && sconv_commit_count_ > 0) {
            launch_sconv_snapshot_state_batched(
                d_sconv_commit_entries_, sconv_commit_count_,
                std::max(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim), stream_);
        } else {
            for (auto& st : logical_states_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_pre, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_pre, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_pre, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_pre, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            }
        }
        forward_chunk(h_tokens, K, true, true);
    }

    argmax_rows_f32_kernel<<<K, 256, 0, stream_>>>(d_logits_, cfg.unpadded_vocab_size, d_argmax_out_);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_out_, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::forward_verify(const int32_t* h_tokens, int K, float* h_logits_out, int branch_b_spec) {
    if (K <= 0 || K > MAX_VERIFY_K) {
        throw std::runtime_error("Inkling2Engine::forward_verify: K must be in [1, MAX_VERIFY_K]");
    }
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);

    if (use_fixed_frame_ && cur_pos_ + K > ff_cfg_.frame_cap()) {
        compact_fixed_frame_slot(0, K);
    }
    verify_saved_pos_ = cur_pos_;
    verify_saved_swa_pos_ = slot_cursors_[0].swa_pos;
    verify_saved_logical_pos_ = slot_cursors_[0].logical_pos;
    verify_k_ = K;
    verify_branch_b_spec_ = branch_b_spec;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_branch_b_spec_, &branch_b_spec, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    const bool use_graph = (K >= 2 && K <= MAX_VERIFY_K &&
                            std::getenv("NEFON_INK2_PROF") == nullptr &&
                            std::getenv("NEFON_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (!use_fixed_frame_ && cur_pos_ + K > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine: sequence length exceeds max_seq_len");
        }
        const int32_t swa_p = static_cast<int32_t>(verify_saved_swa_pos_);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_swa_pos_, &swa_p, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (!verify_graph_execs_[K]) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_verify_step_body(K);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &verify_graphs_[K]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&verify_graph_execs_[K], verify_graphs_[K], nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(verify_graph_execs_[K], stream_));
        slot_cursors_[0].on_append(K);
        cur_pos_ = slot_cursors_[0].phys_pos;
        slot_pos_[0] = cur_pos_;
    } else {
        if (d_sconv_commit_entries_ != nullptr && sconv_commit_count_ > 0) {
            launch_sconv_snapshot_state_batched(
                d_sconv_commit_entries_, sconv_commit_count_,
                std::max(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim), stream_);
        } else {
            for (auto& st : logical_states_) {
                HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_pre, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_pre, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_pre, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
                HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_pre, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            }
        }

        forward_chunk(h_tokens, K, true, true);
    }

    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_logits_out, d_logits_, (size_t)K * cfg.unpadded_vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::forward_batch_decode(
    const int32_t* slot_ids,
    const int32_t* h_tokens,
    int B,
    float* h_logits_out,
    int32_t* h_argmax_out)
{
    if (B < 1 || B > max_batch_slots_) {
        throw std::runtime_error("Inkling2Engine::forward_batch_decode: invalid B=" + std::to_string(B));
    }
    int32_t h_pos[MAX_BATCH_SLOTS];
    int32_t h_swa_pos[MAX_BATCH_SLOTS];
    for (int m = 0; m < B; ++m) {
        const int s = slot_ids[m];
        if (s < 0 || s >= max_batch_slots_) {
            throw std::runtime_error("Inkling2Engine::forward_batch_decode: invalid slot " + std::to_string(s));
        }
        if (use_fixed_frame_ && slot_cursors_[s].phys_pos + 1 > ff_cfg_.frame_cap()) {
            compact_fixed_frame_slot(s, 1);
        }
        const int p = (s == 0) ? cur_pos_ : slot_pos_[s];
        if (!use_fixed_frame_ && p + 1 > slot_kv_cap_) {
            throw std::runtime_error("Inkling2Engine::forward_batch_decode: slot " + std::to_string(s) +
                                     " exceeded slot_kv_cap=" + std::to_string(slot_kv_cap_));
        }
        h_pos[m] = p;
        h_swa_pos[m] = use_fixed_frame_ ? static_cast<int32_t>(slot_cursors_[s].swa_pos) : p;
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slot_ids_, slot_ids, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, h_pos, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_swa_pos_, h_swa_pos, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    const bool use_graph = (std::getenv("NEFON_INK2_PROF") == nullptr &&
                            std::getenv("NEFON_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (!batch_graph_execs_[B]) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_batch_decode_step_body(B);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &batch_graphs_[B]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&batch_graph_execs_[B], batch_graphs_[B], nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(batch_graph_execs_[B], stream_));
    } else {
        run_batch_decode_step_body(B);
    }

    for (int m = 0; m < B; ++m) {
        const int s = slot_ids[m];
        slot_cursors_[s].on_append(1);
        slot_pos_[s] = slot_cursors_[s].phys_pos;
        if (s == 0) cur_pos_ = slot_cursors_[0].phys_pos;
    }

    const int V = weights_.cfg.unpadded_vocab_size;
    if (h_argmax_out != nullptr) {
        argmax_rows_f32_kernel<<<B, 256, 0, stream_>>>(d_logits_, V, d_argmax_out_);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_out_, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, (size_t)B * V * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::forward_batch_verify(
    const int32_t* group_slots,
    const int32_t* group_lens,
    int num_groups,
    const int32_t* h_tokens,
    int total_M,
    float* h_logits_out,
    int32_t* h_argmax_out)
{
    if (num_groups < 1 || num_groups > max_batch_slots_ || total_M < num_groups || total_M > MAX_VERIFY_K) {
        throw std::runtime_error("Inkling2Engine::forward_batch_verify: invalid num_groups=" +
                                 std::to_string(num_groups) + " total_M=" + std::to_string(total_M));
    }
    int32_t h_slot_ids[MAX_VERIFY_K];
    int32_t h_pos[MAX_VERIFY_K];
    int32_t h_swa_pos[MAX_VERIFY_K];
    int32_t h_group_offs[MAX_BATCH_SLOTS];
    int off = 0;
    for (int g = 0; g < num_groups; ++g) {
        const int s = group_slots[g];
        const int len = group_lens[g];
        if (s < 0 || s >= max_batch_slots_ || len < 1 || off + len > total_M) {
            throw std::runtime_error("Inkling2Engine::forward_batch_verify: invalid group descriptor");
        }
        if (use_fixed_frame_ && slot_cursors_[s].phys_pos + len > ff_cfg_.frame_cap()) {
            compact_fixed_frame_slot(s, len);
        }
        const int base_p = (s == 0) ? cur_pos_ : slot_pos_[s];
        if (!use_fixed_frame_ && base_p + len > slot_kv_cap_) {
            throw std::runtime_error("Inkling2Engine::forward_batch_verify: slot " + std::to_string(s) +
                                     " exceeded slot_kv_cap=" + std::to_string(slot_kv_cap_));
        }
        batch_verify_saved_pos_[g] = base_p;
        batch_verify_saved_swa_pos_[g] = use_fixed_frame_ ? slot_cursors_[s].swa_pos : static_cast<int64_t>(base_p);
        batch_verify_saved_logical_pos_[g] = slot_cursors_[s].logical_pos;
        h_group_offs[g] = off;
        for (int k = 0; k < len; ++k) {
            h_slot_ids[off + k] = s;
            h_pos[off + k]      = base_p + k;
            h_swa_pos[off + k]  = static_cast<int32_t>(batch_verify_saved_swa_pos_[g]) + k;
        }
        off += len;
    }
    if (off != total_M) {
        throw std::runtime_error("Inkling2Engine::forward_batch_verify: sum(group_lens) != total_M");
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, (size_t)total_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_slot_ids_, h_slot_ids, (size_t)total_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, h_pos, (size_t)total_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_batch_swa_pos_, h_swa_pos, (size_t)total_M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_group_slots_, group_slots, (size_t)num_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_group_offs_, h_group_offs, (size_t)num_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_group_lens_, group_lens, (size_t)num_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    const bool use_graph = (std::getenv("NEFON_INK2_PROF") == nullptr &&
                            std::getenv("NEFON_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (!batch_verify_graph_execs_[num_groups][total_M]) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_batch_verify_step_body(num_groups, total_M);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &batch_verify_graphs_[num_groups][total_M]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&batch_verify_graph_execs_[num_groups][total_M],
                                               batch_verify_graphs_[num_groups][total_M], nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(batch_verify_graph_execs_[num_groups][total_M], stream_));
    } else {
        run_batch_verify_step_body(num_groups, total_M);
    }

    const int V = weights_.cfg.unpadded_vocab_size;
    if (h_argmax_out != nullptr) {
        argmax_rows_f32_kernel<<<total_M, 256, 0, stream_>>>(d_logits_, V, d_argmax_out_);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_out, d_argmax_out_, (size_t)total_M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    }
    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(h_logits_out, d_logits_, (size_t)total_M * V * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::commit_batch_verify(
    const int32_t* group_slots,
    const int32_t* group_offs,
    const int32_t* group_accepted,
    int num_groups)
{
    if (num_groups <= 0 || num_groups > max_batch_slots_) return;
    for (int g = 0; g < num_groups; ++g) {
        const int s = group_slots[g];
        const int acc = group_accepted[g];
        const int new_pos = batch_verify_saved_pos_[g] + acc;
        if (s >= 0 && s < max_batch_slots_) {
            slot_cursors_[s].phys_pos = new_pos;
            slot_cursors_[s].swa_pos = batch_verify_saved_swa_pos_[g] + acc;
            slot_cursors_[s].logical_pos = batch_verify_saved_logical_pos_[g] + acc;
            slot_pos_[s] = new_pos;
            if (s == 0) cur_pos_ = new_pos;
        }
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_group_slots_, group_slots, (size_t)num_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_group_offs_, group_offs, (size_t)num_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_group_acc_, group_accepted, (size_t)num_groups * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    const auto& cfg = weights_.cfg;
    const int max_ch = std::max(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim);
    launch_sconv_commit_state_multi_slot(
        d_sconv_commit_entries_, sconv_commit_count_, max_ch,
        d_group_slots_, d_group_offs_, d_group_acc_, num_groups, stream_);
}

void Inkling2Engine::compact_verify_branch_b(int branch_b_idx, int fork_depth) {
    if (branch_b_idx <= fork_depth + 1 || branch_b_idx >= verify_k_) return;
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    launch_inkling2_compact_verify_branch_b(
        d_compact_entries_, static_cast<int>(logical_states_.size()),
        cfg.num_key_value_heads, H,
        verify_saved_pos_, branch_b_idx, fork_depth, stream_);
    if (capture_taps_) {
        const size_t dst_off = static_cast<size_t>(fork_depth + 1) * H;
        const size_t src_off = static_cast<size_t>(branch_b_idx) * H;
        for (int ti = 0; ti < 4; ++ti) {
            if (d_taps_[ti]) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_taps_[ti] + dst_off, d_taps_[ti] + src_off,
                    static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
        }
    }
}

void Inkling2Engine::commit_verify(int num_accepted) {
    if (num_accepted < 0 || num_accepted > verify_k_) {
        throw std::runtime_error("Inkling2Engine::commit_verify: invalid num_accepted");
    }
    cur_pos_ = verify_saved_pos_ + num_accepted;
    slot_pos_[0] = cur_pos_;
    slot_cursors_[0].phys_pos = cur_pos_;
    slot_cursors_[0].swa_pos = verify_saved_swa_pos_ + num_accepted;
    slot_cursors_[0].logical_pos = verify_saved_logical_pos_ + num_accepted;
    if (capture_taps_ && tap_cb_ && num_accepted > 0) {
        tap_cb_(d_taps_, static_cast<int>(verify_saved_swa_pos_), num_accepted);
    }
    if (num_accepted == verify_k_ && verify_branch_b_spec_ == 0) {
        verify_k_ = 0;
        return; // All K tokens accepted -> conv states are already exact!
    }
    const auto& cfg = weights_.cfg;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int H = cfg.hidden_size;
    if (d_sconv_commit_entries_ != nullptr && sconv_commit_count_ > 0) {
        launch_sconv_commit_state_batched(
            d_sconv_commit_entries_, sconv_commit_count_, std::max(H, kv_dim), num_accepted, stream_);
    } else {
        for (auto& st : logical_states_) {
            launch_sconv_commit_state(st.k_conv_pre, st.k_conv_hist, st.k_conv_state, kv_dim, num_accepted, stream_);
            launch_sconv_commit_state(st.v_conv_pre, st.v_conv_hist, st.v_conv_state, kv_dim, num_accepted, stream_);
            launch_sconv_commit_state(st.attn_conv_pre, st.attn_conv_hist, st.attn_conv_state, H, num_accepted, stream_);
            launch_sconv_commit_state(st.mlp_conv_pre, st.mlp_conv_hist, st.mlp_conv_state, H, num_accepted, stream_);
        }
    }
    verify_k_ = 0;
    verify_branch_b_spec_ = 0;
}

} // namespace inkling2
} // namespace hf
