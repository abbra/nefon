#include "dsv41_engine.hpp"
#include "dsv41_loop_guard.hpp"
#include "kernel_contract.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>

namespace hf {
namespace dsv41 {

namespace {

#ifndef HF_CUBLAS_CHECK
#define HF_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t _st = (call);                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error("cuBLAS error code " + std::to_string(int(_st))); \
        }                                                                         \
    } while (0)
#endif

__global__ void k_transpose_slices_f16(
    const half* __restrict__ in,  // [G, T, K]
    half* __restrict__ out,       // [T, G, K]
    int G, int T, int K
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int g = blockIdx.z;
    if (t >= T || g >= G || k >= K) return;
    out[(static_cast<size_t>(t) * G + g) * K + k] = in[(static_cast<size_t>(g) * T + t) * K + k];
}

__global__ void k_hc_collapse(
    const float* __restrict__ h,   // [T, hc, H]
    const float* __restrict__ pre, // [T, hc]
    float* __restrict__ out,       // [T, H]
    int T, int H, int hc
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float* pt = pre + static_cast<size_t>(t) * hc;
    const float* ht = h + static_cast<size_t>(t) * hc * H + d;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += pt[s] * ht[static_cast<size_t>(s) * H];
    out[static_cast<size_t>(t) * H + d] = acc;
}

} // namespace

// ============================================================================
// Dsv41KvState
// ============================================================================

constexpr int Dsv41KvState::kKvSrcLayers[Dsv41KvState::kNumKvSrc];

void Dsv41KvState::init(const Dsv41Weights& w, int max_seq) {
    init_for_rank(w, max_seq, -1);
}

void Dsv41KvState::init_for_rank(const Dsv41Weights& w, int max_seq, int rank) {
    release(w);
    const auto& cfg = w.config();
    max_seq_len = max_seq;
    pos = 0;
    dspark_pos = 0;

    const int nl = cfg.num_hidden_layers;
    layer_ring_kv.resize(nl, nullptr);
    layer_gpu_idx.resize(nl, 0);
    bak_layer_rings.resize(nl, nullptr);

    const size_t ring_bytes = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(float);
    for (int li = 0; li < nl; ++li) {
        const int gi = (rank >= 0) ? rank : w.layer_to_gpu_idx(li);
        layer_gpu_idx[li] = gi;
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[gi]));
        HF_CUDA_CHECK(cudaMalloc(&layer_ring_kv[li], ring_bytes));
        HF_CUDA_CHECK(cudaMemset(layer_ring_kv[li], 0, ring_bytes));
        HF_CUDA_CHECK(cudaMalloc(&bak_layer_rings[li],
                                 static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
    }

    for (int s = 0; s < kNumKvSrc; ++s) {
        const int lid = kKvSrcLayers[s];
        auto& cb = comp[s];
        cb.ratio = cfg.ratio_for_layer(lid);
        cb.owner_gpu = (rank >= 0) ? rank : ((lid < nl) ? w.layer_to_gpu_idx(lid) : 0);
        cb.clen = 0;
        cb.mirror_clen = 0;
        cb.causal_offset = 0;
        cb.cap = (max_seq + cb.ratio - 1) / cb.ratio + 8;
        cb.use_fp4 = (std::getenv("NEFON_DSV41_FP32_KV") == nullptr || std::getenv("NEFON_DSV41_FP32_KV")[0] != '1');
        HF_CUDA_CHECK(cudaSetDevice(w.gpus()[cb.owner_gpu]));
        if (cb.use_fp4) {
            HF_CUDA_CHECK(cudaMalloc(&cb.ckv_codes,  static_cast<size_t>(cb.cap) * kDsv41CkvCodeBytes));
            HF_CUDA_CHECK(cudaMalloc(&cb.ckv_scales, static_cast<size_t>(cb.cap) * kDsv41CkvScaleBytes));
            HF_CUDA_CHECK(cudaMalloc(&cb.ik_codes,   static_cast<size_t>(cb.cap) * kDsv41IkCodeBytes));
            HF_CUDA_CHECK(cudaMalloc(&cb.ik_scales,  static_cast<size_t>(cb.cap) * kDsv41IkScaleBytes));
            if (max_seq >= 65536) {
                cb.quest_cap = (cb.cap + CompKvBuf::kQuestBlock - 1) / CompKvBuf::kQuestBlock;
                cb.quest256_cap = (cb.cap + CompKvBuf::kQuestSuper - 1) / CompKvBuf::kQuestSuper;
                HF_CUDA_CHECK(cudaMalloc(&cb.ik_bmin,     static_cast<size_t>(cb.quest_cap) * cfg.index_head_dim * sizeof(half)));
                HF_CUDA_CHECK(cudaMalloc(&cb.ik_bmax,     static_cast<size_t>(cb.quest_cap) * cfg.index_head_dim * sizeof(half)));
                HF_CUDA_CHECK(cudaMalloc(&cb.ik_b256_min, static_cast<size_t>(cb.quest256_cap) * cfg.index_head_dim * sizeof(half)));
                HF_CUDA_CHECK(cudaMalloc(&cb.ik_b256_max, static_cast<size_t>(cb.quest256_cap) * cfg.index_head_dim * sizeof(half)));
            }
        } else {
            HF_CUDA_CHECK(cudaMalloc(&cb.ckv, static_cast<size_t>(cb.cap) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.ik,  static_cast<size_t>(cb.cap) * cfg.index_head_dim * sizeof(float)));
        }
        cb.has_half = false;
        if (cb.ratio > 1) {
            HF_CUDA_CHECK(cudaMalloc(&cb.half_kvc, static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.half_sc,  static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.spec_kvc, static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.spec_sc,  static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&bak_half_kvc[s], static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&bak_half_sc[s],  static_cast<size_t>(cfg.head_dim) * sizeof(float)));
        }
        int next_lid = (s + 1 < kNumKvSrc) ? kKvSrcLayers[s + 1] : nl;
        int mg = -1;
        if (rank < 0) {
            for (int l = lid + 1; l < next_lid && l < nl; ++l) {
                if (w.layer_to_gpu_idx(l) != cb.owner_gpu) {
                    mg = w.layer_to_gpu_idx(l);
                    break;
                }
            }
        }
        cb.mirror_gpu = mg;
        if (mg >= 0) {
            HF_CUDA_CHECK(cudaSetDevice(w.gpus()[mg]));
            if (cb.use_fp4) {
                HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ckv_codes,  static_cast<size_t>(cb.cap) * kDsv41CkvCodeBytes));
                HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ckv_scales, static_cast<size_t>(cb.cap) * kDsv41CkvScaleBytes));
                HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ik_codes,   static_cast<size_t>(cb.cap) * kDsv41IkCodeBytes));
                HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ik_scales,  static_cast<size_t>(cb.cap) * kDsv41IkScaleBytes));
            } else {
                HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ckv, static_cast<size_t>(cb.cap) * cfg.head_dim * sizeof(float)));
                HF_CUDA_CHECK(cudaMalloc(&cb.mirror_ik,  static_cast<size_t>(cb.cap) * cfg.index_head_dim * sizeof(float)));
            }
        }
    }

    dspark_gpu = (rank >= 0) ? rank : (w.num_gpus() - 1);
    HF_CUDA_CHECK(cudaSetDevice(w.gpus()[dspark_gpu]));
    for (int b = 0; b < 3; ++b) {
        HF_CUDA_CHECK(cudaMalloc(&dspark_ring_kv[b], ring_bytes));
        HF_CUDA_CHECK(cudaMemset(dspark_ring_kv[b], 0, ring_bytes));
    }
}

void Dsv41KvState::init_for_rank_paged(const Dsv41Weights& w, int max_seq, int rank, const Dsv41PagedKvPool& pool) {
    release(w);
    const auto& cfg = w.config();
    max_seq_len = max_seq;
    pos = 0;
    dspark_pos = 0;

    const int nl = cfg.num_hidden_layers;
    layer_ring_kv.resize(nl, nullptr);
    layer_gpu_idx.resize(nl, rank);
    bak_layer_rings.resize(nl, nullptr);

    const size_t ring_bytes = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(float);
    HF_CUDA_CHECK(cudaSetDevice(w.gpus()[rank]));
    for (int li = 0; li < nl; ++li) {
        HF_CUDA_CHECK(cudaMalloc(&layer_ring_kv[li], ring_bytes));
        HF_CUDA_CHECK(cudaMemset(layer_ring_kv[li], 0, ring_bytes));
        HF_CUDA_CHECK(cudaMalloc(&bak_layer_rings[li],
                                 static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
    }

    for (int s = 0; s < kNumKvSrc; ++s) {
        const int lid = kKvSrcLayers[s];
        auto& cb = comp[s];
        cb.ratio = cfg.ratio_for_layer(lid);
        cb.owner_gpu = rank;
        cb.clen = 0;
        cb.mirror_clen = 0;
        cb.causal_offset = 0;
        cb.cap = (max_seq + cb.ratio - 1) / cb.ratio + 8;
        cb.use_fp4 = true;
        cb.paged = true;
        cb.page_table_cap = (cb.cap + Dsv41PagedKvPool::kPageSize - 1) / Dsv41PagedKvPool::kPageSize + 2;
        HF_CUDA_CHECK(cudaMalloc(&cb.d_page_table, static_cast<size_t>(cb.page_table_cap) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMemset(cb.d_page_table, 0, static_cast<size_t>(cb.page_table_cap) * sizeof(int32_t)));

        // Non-owning aliases into the shared per-rank GPU FP4 KV page pool
        cb.ckv_codes   = pool.ckv_codes;
        cb.ckv_scales  = pool.ckv_scales;
        cb.ik_codes    = pool.ik_codes;
        cb.ik_scales   = pool.ik_scales;
        cb.quest_cap   = pool.num_pages * Dsv41PagedKvPool::kQuestBlocksPerPage;
        cb.quest256_cap = pool.num_pages;
        cb.ik_bmin     = pool.ik_bmin;
        cb.ik_bmax     = pool.ik_bmax;
        cb.ik_b256_min = pool.ik_b256_min;
        cb.ik_b256_max = pool.ik_b256_max;

        cb.has_half = false;
        if (cb.ratio > 1) {
            HF_CUDA_CHECK(cudaMalloc(&cb.half_kvc, static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.half_sc,  static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.spec_kvc, static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&cb.spec_sc,  static_cast<size_t>(kMaxSpecBackup) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&bak_half_kvc[s], static_cast<size_t>(cfg.head_dim) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&bak_half_sc[s],  static_cast<size_t>(cfg.head_dim) * sizeof(float)));
        }
        cb.mirror_gpu = -1;
    }

    dspark_gpu = rank;
    for (int b = 0; b < 3; ++b) {
        HF_CUDA_CHECK(cudaMalloc(&dspark_ring_kv[b], ring_bytes));
        HF_CUDA_CHECK(cudaMemset(dspark_ring_kv[b], 0, ring_bytes));
    }
}

void Dsv41KvState::reset(const std::vector<cudaStream_t>& /*streams*/) {
    pos = 0;
    dspark_pos = 0;
    for (int s = 0; s < kNumKvSrc; ++s) {
        comp[s].clen = 0;
        comp[s].mirror_clen = 0;
        comp[s].causal_offset = 0;
        comp[s].has_half = false;
    }
    bak_ring_slots.clear();
}

void Dsv41KvState::release(const Dsv41Weights& w) {
    const int ng = w.num_gpus();
    for (size_t i = 0; i < layer_ring_kv.size(); ++i) {
        if (layer_ring_kv[i] || bak_layer_rings[i]) {
            if (i < layer_gpu_idx.size() && layer_gpu_idx[i] < ng) {
                cudaSetDevice(w.gpus()[layer_gpu_idx[i]]);
            }
            if (layer_ring_kv[i])  cudaFree(layer_ring_kv[i]);
            if (bak_layer_rings[i]) cudaFree(bak_layer_rings[i]);
        }
    }
    layer_ring_kv.clear();
    bak_layer_rings.clear();
    layer_gpu_idx.clear();

    for (int s = 0; s < kNumKvSrc; ++s) {
        auto& cb = comp[s];
        if (cb.owner_gpu < ng) {
            cudaSetDevice(w.gpus()[cb.owner_gpu]);
            if (cb.d_page_table) cudaFree(cb.d_page_table);
            if (!cb.paged) {
                if (cb.ckv) cudaFree(cb.ckv);
                if (cb.ik)  cudaFree(cb.ik);
                if (cb.ckv_codes)  cudaFree(cb.ckv_codes);
                if (cb.ckv_scales) cudaFree(cb.ckv_scales);
                if (cb.ik_codes)    cudaFree(cb.ik_codes);
                if (cb.ik_scales)   cudaFree(cb.ik_scales);
                if (cb.ik_bmin)     cudaFree(cb.ik_bmin);
                if (cb.ik_bmax)     cudaFree(cb.ik_bmax);
                if (cb.ik_b256_min) cudaFree(cb.ik_b256_min);
                if (cb.ik_b256_max) cudaFree(cb.ik_b256_max);
            }
            if (cb.half_kvc) cudaFree(cb.half_kvc);
            if (cb.half_sc)  cudaFree(cb.half_sc);
            if (cb.spec_kvc) cudaFree(cb.spec_kvc);
            if (cb.spec_sc)  cudaFree(cb.spec_sc);
            if (bak_half_kvc[s]) cudaFree(bak_half_kvc[s]);
            if (bak_half_sc[s])  cudaFree(bak_half_sc[s]);
        }
        if (cb.mirror_gpu >= 0 && cb.mirror_gpu < ng) {
            cudaSetDevice(w.gpus()[cb.mirror_gpu]);
            if (cb.mirror_ckv) cudaFree(cb.mirror_ckv);
            if (cb.mirror_ik)  cudaFree(cb.mirror_ik);
            if (cb.mirror_ckv_codes)  cudaFree(cb.mirror_ckv_codes);
            if (cb.mirror_ckv_scales) cudaFree(cb.mirror_ckv_scales);
            if (cb.mirror_ik_codes)   cudaFree(cb.mirror_ik_codes);
            if (cb.mirror_ik_scales)  cudaFree(cb.mirror_ik_scales);
        }
        cb = {};
        bak_half_kvc[s] = nullptr;
        bak_half_sc[s] = nullptr;
    }

    if (dspark_gpu < ng) {
        cudaSetDevice(w.gpus()[dspark_gpu]);
        for (int b = 0; b < 3; ++b) {
            if (dspark_ring_kv[b]) { cudaFree(dspark_ring_kv[b]); dspark_ring_kv[b] = nullptr; }
        }
    }
    bak_ring_slots.clear();
    max_seq_len = 0;
    pos = 0;
    dspark_pos = 0;
}

void Dsv41KvState::save_spec_checkpoint(
    int n_tokens, const std::vector<cudaStream_t>& streams, const std::vector<int>& gpus
) {
    if (n_tokens <= 0 || n_tokens > kMaxSpecBackup) {
        throw std::runtime_error("Dsv41KvState::save_spec_checkpoint: invalid n_tokens");
    }
    bak_pos = pos;
    bak_ring_slots.resize(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        bak_ring_slots[i] = (pos + i) & 127;
    }
    for (int s = 0; s < kNumKvSrc; ++s) {
        bak_clen[s] = comp[s].clen;
        bak_has_half[s] = comp[s].has_half;
        if (comp[s].ratio > 1 && comp[s].has_half) {
            const int gi = comp[s].owner_gpu;
            HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
            HF_CUDA_CHECK(cudaMemcpyAsync(bak_half_kvc[s], comp[s].half_kvc, 512 * sizeof(float),
                                          cudaMemcpyDeviceToDevice, streams[gi]));
            HF_CUDA_CHECK(cudaMemcpyAsync(bak_half_sc[s], comp[s].half_sc, 512 * sizeof(float),
                                          cudaMemcpyDeviceToDevice, streams[gi]));
        }
    }
    for (size_t li = 0; li < layer_ring_kv.size(); ++li) {
        const int gi = layer_gpu_idx[li];
        HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
        for (int i = 0; i < n_tokens; ++i) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                bak_layer_rings[li] + static_cast<size_t>(i) * 512,
                layer_ring_kv[li] + static_cast<size_t>(bak_ring_slots[i]) * 512,
                512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
        }
    }
}

void Dsv41KvState::rollback_spec_checkpoint(
    int keep_pos, const std::vector<cudaStream_t>& streams, const std::vector<int>& gpus
) {
    const int n_tot = static_cast<int>(bak_ring_slots.size());
    const int n_keep = keep_pos - bak_pos;
    if (n_keep < 0 || n_keep > n_tot) {
        throw std::runtime_error("Dsv41KvState::rollback_spec_checkpoint: invalid keep_pos");
    }
    if (n_keep == n_tot) return;

    for (size_t li = 0; li < layer_ring_kv.size(); ++li) {
        const int gi = layer_gpu_idx[li];
        HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
        for (int i = n_keep; i < n_tot; ++i) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                layer_ring_kv[li] + static_cast<size_t>(bak_ring_slots[i]) * 512,
                bak_layer_rings[li] + static_cast<size_t>(i) * 512,
                512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
        }
    }

    for (int s = 0; s < kNumKvSrc; ++s) {
        auto& cb = comp[s];
        cb.clen = std::max(0, (keep_pos - cb.causal_offset)) / cb.ratio;
        cb.mirror_clen = std::min(cb.mirror_clen, cb.clen);
        if (cb.ratio == 2) {
            cb.has_half = ((keep_pos & 1) != 0);
            if (cb.has_half) {
                const int gi = cb.owner_gpu;
                HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
                if (keep_pos == bak_pos) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, bak_half_kvc[s], 512 * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, streams[gi]));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc, bak_half_sc[s], 512 * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, streams[gi]));
                } else {
                    const int idx_even = (keep_pos - 1) - bak_pos;
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, cb.spec_kvc + static_cast<size_t>(idx_even) * 512,
                                                  512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc, cb.spec_sc + static_cast<size_t>(idx_even) * 512,
                                                  512 * sizeof(float), cudaMemcpyDeviceToDevice, streams[gi]));
                }
            }
        }
    }
    pos = keep_pos;
}

// ============================================================================
// Dsv41Engine
// ============================================================================

Dsv41Engine::~Dsv41Engine() {
    release();
}

void Dsv41Engine::release() {
    if (!initialized_) return;
    if (weights_.is_tp()) release_tp4();
    const auto& gpus = weights_.gpus();
    const int ng = weights_.num_gpus();
    if (ng > 0) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[0]));
        if (d_tok_gpu0_) { cudaFree(d_tok_gpu0_); d_tok_gpu0_ = nullptr; }

        HF_CUDA_CHECK(cudaSetDevice(gpus[ng - 1]));
        if (d_embed_noise_last_) { cudaFree(d_embed_noise_last_); d_embed_noise_last_ = nullptr; }
        if (d_embed_row_last_)   { cudaFree(d_embed_row_last_);   d_embed_row_last_ = nullptr; }
        if (d_taps_last_)        { cudaFree(d_taps_last_);        d_taps_last_ = nullptr; }
        if (d_dspark_main_x_)    { cudaFree(d_dspark_main_x_);    d_dspark_main_x_ = nullptr; }
        if (d_dspark_kv_tmp_)    { cudaFree(d_dspark_kv_tmp_);    d_dspark_kv_tmp_ = nullptr; }
        if (d_dspark_h_)         { cudaFree(d_dspark_h_);         d_dspark_h_ = nullptr; }
        if (d_dspark_pre_)       { cudaFree(d_dspark_pre_);       d_dspark_pre_ = nullptr; }
        if (d_dspark_allkv_)     { cudaFree(d_dspark_allkv_);     d_dspark_allkv_ = nullptr; }
        if (d_dspark_logits_)    { cudaFree(d_dspark_logits_);    d_dspark_logits_ = nullptr; }
        if (d_dspark_m_logits_)  { cudaFree(d_dspark_m_logits_);  d_dspark_m_logits_ = nullptr; }
        if (d_dspark_m1_f16_)    { cudaFree(d_dspark_m1_f16_);    d_dspark_m1_f16_ = nullptr; }
        if (d_dspark_conf_)      { cudaFree(d_dspark_conf_);      d_dspark_conf_ = nullptr; }
        if (d_dspark_tok_)       { cudaFree(d_dspark_tok_);       d_dspark_tok_ = nullptr; }
        if (h_dspark_tok_pin_)   { cudaFreeHost(h_dspark_tok_pin_);   h_dspark_tok_pin_ = nullptr; }
        if (h_dspark_conf_pin_)  { cudaFreeHost(h_dspark_conf_pin_);  h_dspark_conf_pin_ = nullptr; }
        if (d_head_logits_last_) { cudaFree(d_head_logits_last_); d_head_logits_last_ = nullptr; }
    }

    for (size_t gi = 0; gi < gb_.size(); ++gi) {
        auto& b = gb_[gi];
        HF_CUDA_CHECK(cudaSetDevice(b.device_id));
        if (b.h)            cudaFree(b.h);
        if (b.pre)          cudaFree(b.pre);
        if (b.a_pre)        cudaFree(b.a_pre);
        if (b.a_post)       cudaFree(b.a_post);
        if (b.a_comb)       cudaFree(b.a_comb);
        if (b.f_pre)        cudaFree(b.f_pre);
        if (b.f_post)       cudaFree(b.f_post);
        if (b.f_comb)       cudaFree(b.f_comb);
        if (b.x_f32)        cudaFree(b.x_f32);
        if (b.x_f16)        cudaFree(b.x_f16);
        if (b.y_f32)        cudaFree(b.y_f32);
        if (b.qr)           cudaFree(b.qr);
        if (b.qr_f16)       cudaFree(b.qr_f16);
        if (b.kv)           cudaFree(b.kv);
        if (b.wo_cat)       cudaFree(b.wo_cat);
        if (b.wo_parts)     cudaFree(b.wo_parts);
        if (b.q)            cudaFree(b.q);
        if (b.o_attn)       cudaFree(b.o_attn);
        if (b.o_f16)        cudaFree(b.o_f16);
        if (b.kv_win_stage) cudaFree(b.kv_win_stage);
        if (b.idx_work)     cudaFree(b.idx_work);
        if (b.cand_mask)    cudaFree(b.cand_mask);
        if (b.topk_idx)     cudaFree(b.topk_idx);
        if (b.d_pos_ids)    cudaFree(b.d_pos_ids);
        if (b.moe_idx)      cudaFree(b.moe_idx);
        if (b.moe_w)        cudaFree(b.moe_w);
        if (b.moe_sc)       cudaFree(b.moe_sc);
        if (b.rope_win)     cudaFree(b.rope_win);
        if (b.rope_comp)    cudaFree(b.rope_comp);
        if (b.eg_codes)     cudaFree(b.eg_codes);
        if (b.eg_scales)    cudaFree(b.eg_scales);
        if (b.eg_e16)       cudaFree(b.eg_e16);
        if (b.eg_kv)        cudaFree(b.eg_kv);
        if (b.comp_scr)     cudaFree(b.comp_scr);
        if (b.comp_scr16)   cudaFree(b.comp_scr16);
        if (b.ckv_tmp)      cudaFree(b.ckv_tmp);
        if (b.ik_tmp)       cudaFree(b.ik_tmp);
    }
    gb_.clear();

    if (h_bounce_) { cudaFreeHost(h_bounce_); h_bounce_ = nullptr; h_bounce_bytes_ = 0; }
    if (h_l1_f16_) { std::free(h_l1_f16_); h_l1_f16_ = nullptr; }
    if (h_l1_pre_) { std::free(h_l1_pre_); h_l1_pre_ = nullptr; }
    h_l1_cap_ = 0;
    token_history_.clear();
    kv_.release(weights_);
    for (auto& w : ws_) w.release();
    ws_.clear();
    weights_.release();
    initialized_ = false;
}

void Dsv41Engine::init(const std::string& model_dir, const Dsv41EngineOptions& opts) {
    release();
    opts_ = opts;
    {
        std::string canon = model_dir;
        try { canon = std::filesystem::weakly_canonical(model_dir).string(); } catch (...) {}
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : canon) { h ^= c; h *= 1099511628211ULL; }
        model_hash_ = h;
    }

    Dsv41LoadOptions lopt;
    lopt.gpus = opts.gpus;
    lopt.vram_reserve_bytes = opts.vram_reserve_bytes;
    lopt.pin_cold_experts = true;
    if (const char* er = std::getenv("NEFON_DSV41_NO_ROUTED"); er && er[0] == '1') lopt.load_routed_experts = false; else lopt.load_routed_experts = true;
    lopt.load_mtp = opts.enable_dspark;
    lopt.load_engram = true;
    const char* tp_env = std::getenv("NEFON_DSV41_TP");
    const bool want_tp = opts.enable_tp && (opts.gpus.size() == 4) && !(tp_env && tp_env[0] == '0');
    lopt.enable_tp = want_tp;
    if (want_tp) {
        size_t min_res = (opts.max_seq_len <= 131072) ? (2304ULL << 20) : (3072ULL << 20);
        if (opts.prefill_chunk > 4096) {
            // Extra activation scratch (~165 MiB/1K tok above 4K; recycled into ephemeral decode LRU).
            const size_t extra_k = (static_cast<size_t>(opts.prefill_chunk - 4096) + 1023ULL) / 1024ULL;
            if (opts.max_seq_len <= 131072) {
                min_res += extra_k * (160ULL << 20);
            } else {
                // 262K+ already reserves 3072 MiB; first 4K (4K->8K) fits mostly inside headroom, beyond 8K reserve 165 MiB/1K.
                const size_t first4 = std::min<size_t>(extra_k, 4ULL);
                const size_t rest = extra_k - first4;
                min_res += first4 * (96ULL << 20) + rest * (168ULL << 20);
            }
        }
        const bool fp32_kv = (std::getenv("NEFON_DSV41_FP32_KV") && std::getenv("NEFON_DSV41_FP32_KV")[0] == '1');
        const bool want_paged = !fp32_kv && !(std::getenv("NEFON_DSV41_PAGED_KV") && std::getenv("NEFON_DSV41_PAGED_KV")[0] == '0');
        const int req_slots = std::clamp(opts.max_batch_slots, 1, want_paged ? kMaxBatchSlots : 4);
        if (want_paged) {
            int pool_pages = (opts.max_seq_len >= 131072) ? 4096 : 2048;
            if (const char* ep = std::getenv("NEFON_DSV41_KV_POOL_PAGES"); ep && ep[0] >= '1' && ep[0] <= '9') {
                pool_pages = std::clamp(std::atoi(ep), 256, 16384);
            }
            const size_t pool_mib = (static_cast<size_t>(pool_pages) * Dsv41PagedKvPool::kBytesPerPage + ((1ULL << 20) - 1)) >> 20;
            // Shared paged KV replaces per-slot static 262K buffers; each slot only needs ~14 MiB of sliding-window rings!
            const size_t base_non_kv_mib = (opts.max_seq_len <= 131072) ? 2176ULL : 2688ULL;
            size_t extra_chunk_mib = 0;
            if (opts.prefill_chunk > 4096) {
                const size_t extra_k = (static_cast<size_t>(opts.prefill_chunk - 4096) + 1023ULL) / 1024ULL;
                const size_t first4 = std::min<size_t>(extra_k, 4ULL);
                extra_chunk_mib = first4 * 96ULL + (extra_k - first4) * 168ULL;
            }
            min_res = (base_non_kv_mib + extra_chunk_mib + pool_mib + static_cast<size_t>(req_slots) * 14ULL) << 20;
        } else if (req_slots > 1) {
            const size_t per_slot_mib = (opts.max_seq_len <= 65536) ? 80ULL
                                      : ((opts.max_seq_len <= 131072) ? 140ULL : 260ULL);
            min_res += static_cast<size_t>(req_slots - 1) * (per_slot_mib << 20);
        }
        if (opts.max_seq_len <= 131072 && opts.prefill_chunk <= 4096 && req_slots == 1 && lopt.vram_reserve_bytes > min_res) {
            lopt.vram_reserve_bytes = min_res;
        } else if (lopt.vram_reserve_bytes < min_res) {
            lopt.vram_reserve_bytes = min_res;
        }
        if (const char* rv = std::getenv("NEFON_DSV41_VRAM_RESERVE_MIB"); rv && rv[0] >= '1' && rv[0] <= '9') {
            lopt.vram_reserve_bytes = static_cast<size_t>(std::strtoull(rv, nullptr, 10)) << 20;
        }
    }
    lopt.verbose = opts.verbose;

    weights_.load(model_dir, lopt);
    const auto& cfg = weights_.config();
    tokenizer_.load(model_dir, cfg);

    if (weights_.is_tp()) {
        init_tp4();
        token_history_.reserve(opts.max_seq_len);
        last_topk_cnt_per_gpu_.assign(4, 0);
        last_have_cand_ = false;
        initialized_ = true;
        return;
    }

    const auto& gpus = weights_.gpus();
    const int ng = weights_.num_gpus();
    const int T_act = std::max(64, opts.prefill_chunk);
    const int T_attn = std::min(T_act, std::max(64, opts.attn_tile_t));
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int max_seq = opts.max_seq_len;

    for (int i = 0; i < ng; ++i) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[i]));
        for (int j = 0; j < ng; ++j) {
            if (i == j) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, gpus[i], gpus[j]);
            if (can) {
                cudaError_t pe = cudaDeviceEnablePeerAccess(gpus[j], 0);
                if (pe != cudaSuccess) cudaGetLastError();
            }
        }
    }

    ws_.resize(ng);
    for (int gi = 0; gi < ng; ++gi) {
        ws_[gi].init_engine(gpus[gi], T_act, opts.moe_slice_t);
    }

    kv_.init(weights_, max_seq);

    gb_.resize(ng);
    const int max_cand_blocks = (max_seq + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
    const int cand_stride = (((max_cand_blocks + 31) >> 5) * 4 + 31) & ~31;
    const size_t idx_q_elems = static_cast<size_t>(T_attn) * cfg.index_n_heads * cfg.index_head_dim;
    const size_t idx_w_elems = static_cast<size_t>(T_attn) * cfg.index_n_heads;
    const size_t idx_qr_elems = (static_cast<size_t>(T_attn) * cfg.q_lora_rank + 7) / 2
                              + static_cast<size_t>(T_attn) * cfg.index_n_heads * (kDsv41IkCodeBytes + kDsv41IkScaleBytes) / 4 + 32;
    const size_t idx_scores_elems = static_cast<size_t>(16) * (static_cast<size_t>(max_seq) + max_seq / cfg.candidate_block_size + 512);
    const size_t idx_work_elems = idx_q_elems + idx_w_elems + idx_qr_elems + idx_scores_elems;

    for (int gi = 0; gi < ng; ++gi) {
        auto& b = gb_[gi];
        b.device_id = gpus[gi];
        HF_CUDA_CHECK(cudaSetDevice(b.device_id));
        auto s = ws_[gi].compute_stream;

        HF_CUDA_CHECK(cudaMalloc(&b.h,       static_cast<size_t>(T_act) * hc * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.pre,     static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_pre,   static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_post,  static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.a_comb,  static_cast<size_t>(T_act) * hc * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_pre,   static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_post,  static_cast<size_t>(T_act) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.f_comb,  static_cast<size_t>(T_act) * hc * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.x_f32,   static_cast<size_t>(T_act) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.x_f16,   static_cast<size_t>(T_act) * H * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.y_f32,   static_cast<size_t>(T_act) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.qr,      static_cast<size_t>(T_act) * cfg.q_lora_rank * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.qr_f16,  static_cast<size_t>(T_act) * cfg.q_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.kv,      static_cast<size_t>(T_act) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_cat,  static_cast<size_t>(T_attn) * cfg.o_groups * cfg.o_lora_rank * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_parts, static_cast<size_t>(cfg.o_groups) * T_attn * cfg.o_lora_rank * sizeof(half)));

        HF_CUDA_CHECK(cudaMalloc(&b.q,       static_cast<size_t>(T_attn) * cfg.num_attention_heads * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_attn,  static_cast<size_t>(T_attn) * cfg.num_attention_heads * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_f16,   static_cast<size_t>(T_attn) * cfg.o_groups * 4096 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.kv_win_stage, static_cast<size_t>(cfg.sliding_window + T_attn) * cfg.head_dim * sizeof(float)));

        b.idx_work_elems = idx_work_elems;
        HF_CUDA_CHECK(cudaMalloc(&b.idx_work, idx_work_elems * sizeof(float)));
        b.cand_stride = cand_stride;
        bool needs_cand = false;
        for (int li = cfg.candidate_source_layer_id; li < cfg.num_hidden_layers; ++li) {
            if (weights_.layer_to_gpu_idx(li) == gi) { needs_cand = true; break; }
        }
        if (needs_cand) {
            HF_CUDA_CHECK(cudaMalloc(&b.cand_mask, static_cast<size_t>(T_act) * cand_stride));
        }
        HF_CUDA_CHECK(cudaMalloc(&b.topk_idx, static_cast<size_t>(T_act) * cfg.index_topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_pos_ids, static_cast<size_t>(max_seq) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_idx,   static_cast<size_t>(T_act) * cfg.num_experts_per_tok * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_w,    static_cast<size_t>(T_act) * cfg.num_experts_per_tok * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_sc,   static_cast<size_t>(T_act) * cfg.n_routed_experts * sizeof(half)));

        HF_CUDA_CHECK(cudaMalloc(&b.rope_win,  static_cast<size_t>(cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        HF_CUDA_CHECK(cudaMalloc(&b.rope_comp, static_cast<size_t>(cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        launch_dsv41_init_rope_table(b.rope_win,  max_seq, cfg.qk_rope_head_dim, 0, cfg.rope_theta,
                                     cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);
        launch_dsv41_init_rope_table(b.rope_comp, max_seq, cfg.qk_rope_head_dim, cfg.original_max_position_embeddings,
                                     cfg.compress_rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);

        bool has_eg = false;
        for (int lid : cfg.engram_layer_ids) {
            if (lid < cfg.num_hidden_layers && weights_.layer_to_gpu_idx(lid) == gi) has_eg = true;
        }
        if (has_eg) {
            HF_CUDA_CHECK(cudaMalloc(&b.eg_codes,  static_cast<size_t>(T_attn) * 24 * 256));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_scales, static_cast<size_t>(T_attn) * 24 * 8));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_e16,    static_cast<size_t>(T_attn) * 6144 * sizeof(half)));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_kv,     static_cast<size_t>(T_attn) * 25600 * sizeof(float)));
        }

        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr,   static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr16, static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.ckv_tmp,    static_cast<size_t>(T_act) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.ik_tmp,     static_cast<size_t>(T_act) * cfg.index_head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    HF_CUDA_CHECK(cudaSetDevice(gpus[0]));
    HF_CUDA_CHECK(cudaMalloc(&d_tok_gpu0_, static_cast<size_t>(T_act) * sizeof(int32_t)));

    const int last_gi = ng - 1;
    HF_CUDA_CHECK(cudaSetDevice(gpus[last_gi]));
    head_logits_cap_ = 8;
    tap_cap_ = std::min(128, T_act);
    HF_CUDA_CHECK(cudaMalloc(&d_head_logits_last_, static_cast<size_t>(head_logits_cap_) * cfg.vocab_size * sizeof(float)));
    if (opts.enable_dspark && weights_.num_mtp_layers() == 3) {
        HF_CUDA_CHECK(cudaMalloc(&d_embed_noise_last_, static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&d_embed_row_last_,   static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_embed_noise_last_,
            weights_.embed_weight() + static_cast<size_t>(cfg.dspark_noise_token_id) * H,
            static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDefault, ws_[last_gi].compute_stream));
        HF_CUDA_CHECK(cudaMalloc(&d_taps_last_,     static_cast<size_t>(tap_cap_) * 3 * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_main_x_, static_cast<size_t>(tap_cap_) * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_kv_tmp_, static_cast<size_t>(tap_cap_) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_h_,      static_cast<size_t>(cfg.dspark_block_size) * hc * H * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_pre_,    static_cast<size_t>(cfg.dspark_block_size) * hc * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_allkv_,  static_cast<size_t>(cfg.sliding_window + cfg.dspark_block_size) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_logits_, static_cast<size_t>(cfg.dspark_block_size) * cfg.vocab_size * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_m_logits_, static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_m1_f16_, static_cast<size_t>(cfg.dspark_markov_rank) * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_conf_,   sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_dspark_tok_,    sizeof(int32_t)));
        HF_CUDA_CHECK(cudaHostAlloc(&h_dspark_tok_pin_,  sizeof(int32_t), cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaHostAlloc(&h_dspark_conf_pin_, sizeof(float),   cudaHostAllocDefault));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[last_gi].compute_stream));
    }

    h_bounce_bytes_ = static_cast<size_t>(T_act) * hc * H * sizeof(float) + (64ULL << 20);
    HF_CUDA_CHECK(cudaHostAlloc(&h_bounce_, h_bounce_bytes_, cudaHostAllocDefault));

    const size_t exp_slot_bytes = weights_.layer(0).expert_layout.total_bytes;
    int total_lru_slots = 0;
    for (int gi = 0; gi < ng; ++gi) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));
        size_t free_b = 0, tot_b = 0;
        HF_CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
        const size_t lru_budget = (free_b > opts.lru_safety_margin_bytes) ? (free_b - opts.lru_safety_margin_bytes) : 0;
        ws_[gi].init_lru(lru_budget, exp_slot_bytes);
        total_lru_slots += ws_[gi].lru.capacity;
        if (opts.verbose) {
            std::printf("[Dsv41Engine] GPU %d: free_after_init=%.1f MiB -> Dynamic LRU=%d slots (%.1f MiB)\n",
                        gpus[gi], free_b / (1024.0 * 1024.0), ws_[gi].lru.capacity,
                        (ws_[gi].lru.capacity * exp_slot_bytes) / (1024.0 * 1024.0));
        }
    }
    if (opts.verbose) {
        std::fflush(stdout);
        std::printf("[Dsv41Engine] Initialized across %d GPU(s): static_experts=%zu, host_cold=%zu, dynamic_lru=%d slots\n",
                    ng, weights_.vram_expert_count(), weights_.host_expert_count(), total_lru_slots);
    }

    token_history_.reserve(max_seq);
    last_topk_cnt_per_gpu_.assign(ng, 0);
    last_have_cand_ = false;
    initialized_ = true;
}

__global__ void k_dsv41_untangle_o_f16(
    const half* __restrict__ src, // [T, G, D]
    half* __restrict__ dst,       // [G, T, D]
    int T, int G, int D
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int g = blockIdx.z;
    if (t >= T || g >= G || d >= D) return;
    dst[(static_cast<size_t>(g) * T + t) * D + d] = src[(static_cast<size_t>(t) * G + g) * D + d];
}

size_t Dsv41Engine::promote_hot_experts(int max_swaps_per_layer) {
    if (!initialized_) return 0;
    for (size_t gi = 0; gi < ws_.size(); ++gi) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[gi]));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[gi].compute_stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[gi].copy_stream));
        if (ws_[gi].prefetch_stream) HF_CUDA_CHECK(cudaStreamSynchronize(ws_[gi].prefetch_stream));
    }
    if (weights_.is_tp()) pull_dev_moe_hits_tp4();
    const size_t n_sw = weights_.promote_hot_experts(max_swaps_per_layer, [&](int gi, int li, int e_hot, int e_cold) {
        ws_[gi].lru.invalidate(li, e_hot);
        ws_[gi].lru.invalidate(li, e_cold);
    });
    if (weights_.is_tp() && n_sw > 0) sync_dev_moe_tables_tp4();
    return n_sw;
}

void Dsv41Engine::reset() {
    if (!initialized_) return;
    std::vector<cudaStream_t> streams(ws_.size());
    for (size_t i = 0; i < ws_.size(); ++i) streams[i] = ws_[i].compute_stream;
    kv_.reset(streams);
    if (weights_.is_tp()) {
        flush_engram_prefetch();
        for (int r = 0; r < 4; ++r) tp_kv_[r].reset(streams);
        if (paged_kv_enabled_) clear_slot_pages_tp4(active_slot_);
    }
    token_history_.clear();
    active_mid_ckpts_.clear();
    live_last_logits_.clear();
    live_last_logits_pos_ = -1;
    live_first_img_pos_ = -1;
    live_img_spans_.clear();
    std::fill(last_topk_cnt_per_gpu_.begin(), last_topk_cnt_per_gpu_.end(), 0);
    last_have_cand_ = false;
}

void Dsv41Engine::handoff_gpu(
    int src_gi, int dst_gi, int T,
    const std::vector<int>& src_clen, int cur_topk_cnt, bool copy_cand
) {
    const auto& cfg = weights_.config();
    const auto& gpus = weights_.gpus();
    auto& sb = gb_[src_gi];
    auto& db = gb_[dst_gi];
    auto s_src = ws_[src_gi].compute_stream;
    auto s_dst = ws_[dst_gi].compute_stream;

    HF_CUDA_CHECK(cudaSetDevice(gpus[src_gi]));
    HF_CUDA_CHECK(cudaStreamSynchronize(s_src));
    HF_CUDA_CHECK(cudaSetDevice(gpus[dst_gi]));

    const size_t h_bytes = static_cast<size_t>(T) * cfg.hc_mult * cfg.hidden_size * sizeof(float);
    const size_t p_bytes = static_cast<size_t>(T) * cfg.hc_mult * sizeof(float);

    int can_p2p = 0;
    cudaDeviceCanAccessPeer(&can_p2p, gpus[dst_gi], gpus[src_gi]);
    if (can_p2p) {
        HF_CUDA_CHECK(cudaMemcpyPeerAsync(db.h,   gpus[dst_gi], sb.h,   gpus[src_gi], h_bytes, s_dst));
        HF_CUDA_CHECK(cudaMemcpyPeerAsync(db.pre, gpus[dst_gi], sb.pre, gpus[src_gi], p_bytes, s_dst));
    } else {
        uint8_t* hb = static_cast<uint8_t*>(h_bounce_);
        HF_CUDA_CHECK(cudaMemcpyAsync(hb,           sb.h,   h_bytes, cudaMemcpyDeviceToHost, s_dst));
        HF_CUDA_CHECK(cudaMemcpyAsync(hb + h_bytes, sb.pre, p_bytes, cudaMemcpyDeviceToHost, s_dst));
        HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
        HF_CUDA_CHECK(cudaMemcpyAsync(db.h,   hb,           h_bytes, cudaMemcpyHostToDevice, s_dst));
        HF_CUDA_CHECK(cudaMemcpyAsync(db.pre, hb + h_bytes, p_bytes, cudaMemcpyHostToDevice, s_dst));
    }

    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        auto& cb = kv_.comp[ks];
        if (cb.mirror_gpu == dst_gi && cb.clen > cb.mirror_clen) {
            const int d_rows = cb.clen - cb.mirror_clen;
            if (cb.use_fp4) {
                const size_t m0 = static_cast<size_t>(cb.mirror_clen);
                const size_t cc_b = static_cast<size_t>(d_rows) * kDsv41CkvCodeBytes;
                const size_t cs_b = static_cast<size_t>(d_rows) * kDsv41CkvScaleBytes;
                const size_t ic_b = static_cast<size_t>(d_rows) * kDsv41IkCodeBytes;
                const size_t is_b = static_cast<size_t>(d_rows) * kDsv41IkScaleBytes;
                if (can_p2p) {
                    HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ckv_codes  + m0 * kDsv41CkvCodeBytes,  gpus[dst_gi], cb.ckv_codes  + m0 * kDsv41CkvCodeBytes,  gpus[src_gi], cc_b, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ckv_scales + m0 * kDsv41CkvScaleBytes, gpus[dst_gi], cb.ckv_scales + m0 * kDsv41CkvScaleBytes, gpus[src_gi], cs_b, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ik_codes   + m0 * kDsv41IkCodeBytes,   gpus[dst_gi], cb.ik_codes   + m0 * kDsv41IkCodeBytes,   gpus[src_gi], ic_b, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ik_scales  + m0 * kDsv41IkScaleBytes,  gpus[dst_gi], cb.ik_scales  + m0 * kDsv41IkScaleBytes,  gpus[src_gi], is_b, s_dst));
                } else {
                    uint8_t* hb = static_cast<uint8_t*>(h_bounce_);
                    HF_CUDA_CHECK(cudaMemcpyAsync(hb,                       cb.ckv_codes  + m0 * kDsv41CkvCodeBytes,  cc_b, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(hb + cc_b,                cb.ckv_scales + m0 * kDsv41CkvScaleBytes, cs_b, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(hb + cc_b + cs_b,         cb.ik_codes   + m0 * kDsv41IkCodeBytes,   ic_b, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(hb + cc_b + cs_b + ic_b,  cb.ik_scales  + m0 * kDsv41IkScaleBytes,  is_b, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ckv_codes  + m0 * kDsv41CkvCodeBytes,  hb,                      cc_b, cudaMemcpyHostToDevice, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ckv_scales + m0 * kDsv41CkvScaleBytes, hb + cc_b,               cs_b, cudaMemcpyHostToDevice, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ik_codes   + m0 * kDsv41IkCodeBytes,   hb + cc_b + cs_b,        ic_b, cudaMemcpyHostToDevice, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ik_scales  + m0 * kDsv41IkScaleBytes,  hb + cc_b + cs_b + ic_b, is_b, cudaMemcpyHostToDevice, s_dst));
                }
            } else {
                const size_t off_ckv = static_cast<size_t>(cb.mirror_clen) * cfg.head_dim;
                const size_t off_ik  = static_cast<size_t>(cb.mirror_clen) * cfg.index_head_dim;
                const size_t c_bytes = static_cast<size_t>(d_rows) * cfg.head_dim * sizeof(float);
                const size_t i_bytes = static_cast<size_t>(d_rows) * cfg.index_head_dim * sizeof(float);
                if (can_p2p) {
                    HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ckv + off_ckv, gpus[dst_gi], cb.ckv + off_ckv, gpus[src_gi], c_bytes, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyPeerAsync(cb.mirror_ik  + off_ik,  gpus[dst_gi], cb.ik  + off_ik,  gpus[src_gi], i_bytes, s_dst));
                } else {
                    uint8_t* hb = static_cast<uint8_t*>(h_bounce_);
                    HF_CUDA_CHECK(cudaMemcpyAsync(hb,           cb.ckv + off_ckv, c_bytes, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(hb + c_bytes, cb.ik  + off_ik,  i_bytes, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ckv + off_ckv, hb,           c_bytes, cudaMemcpyHostToDevice, s_dst));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.mirror_ik  + off_ik,  hb + c_bytes, i_bytes, cudaMemcpyHostToDevice, s_dst));
                }
            }
            cb.mirror_clen = cb.clen;
        }
    }

    if (cur_topk_cnt > 0) {
        const size_t tk_bytes = static_cast<size_t>(T) * cur_topk_cnt * sizeof(int32_t);
        if (can_p2p) {
            HF_CUDA_CHECK(cudaMemcpyPeerAsync(db.topk_idx, gpus[dst_gi], sb.topk_idx, gpus[src_gi], tk_bytes, s_dst));
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_bounce_, sb.topk_idx, tk_bytes, cudaMemcpyDeviceToHost, s_dst));
            HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
            HF_CUDA_CHECK(cudaMemcpyAsync(db.topk_idx, h_bounce_, tk_bytes, cudaMemcpyHostToDevice, s_dst));
        }
    }
    if (copy_cand && sb.cand_mask && db.cand_mask) {
        const int n_cb = (src_clen.back() + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
        const int cand_w = (n_cb > 0) ? (((n_cb + 31) >> 5) * 4) : 0;
        if (cand_w > 0) {
            const size_t src_pitch = static_cast<size_t>(sb.cand_stride);
            const size_t dst_pitch = static_cast<size_t>(db.cand_stride);
            if (can_p2p) {
                HF_CUDA_CHECK(cudaMemcpy2DAsync(db.cand_mask, dst_pitch, sb.cand_mask, src_pitch,
                                                static_cast<size_t>(cand_w), T, cudaMemcpyDefault, s_dst));
            } else {
                const size_t tot = static_cast<size_t>(T) * cand_w;
                if (tot <= h_bounce_bytes_) {
                    HF_CUDA_CHECK(cudaMemcpy2DAsync(h_bounce_, static_cast<size_t>(cand_w), sb.cand_mask, src_pitch,
                                                    static_cast<size_t>(cand_w), T, cudaMemcpyDeviceToHost, s_dst));
                    HF_CUDA_CHECK(cudaStreamSynchronize(s_dst));
                    HF_CUDA_CHECK(cudaMemcpy2DAsync(db.cand_mask, dst_pitch, h_bounce_, static_cast<size_t>(cand_w),
                                                    static_cast<size_t>(cand_w), T, cudaMemcpyHostToDevice, s_dst));
                }
            }
        }
    }
}

void Dsv41Engine::run_layer_range(
    int l_begin, int l_end_excl, const int32_t* /*h_tokens*/, int T, int pos0,
    bool capture_dspark_taps, std::vector<int>& out_src_clen,
    const int32_t* h_pos_ids, float* h_l20_probe_scores, int l20_probe_rows, int ring_win_base,
    bool write_ring_orig_pos, bool resume_from_l20
) {
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T_attn = std::min(T, opts_.attn_tile_t);
    const int ng = weights_.num_gpus();

    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    const bool need_eg0 = (l_begin <= 1 && 1 < l_end_excl);
    const bool need_eg1 = (l_begin <= 14 && 14 < l_end_excl);
    if ((need_eg0 || need_eg1) && !token_history_.empty()) {
        eg_row_ids_host_.resize(static_cast<size_t>(T) * 2 * 24);
        if (h_pos_ids != nullptr) {
            for (int t = 0; t < T; ++t) {
                tokenizer_.compute_engram_rows(
                    token_history_.data(), static_cast<int>(token_history_.size()),
                    h_pos_ids[t], 1, eg_row_ids_host_.data() + static_cast<size_t>(t) * 2 * 24);
            }
        } else if (static_cast<int>(token_history_.size()) >= pos0 + T) {
            tokenizer_.compute_engram_rows(token_history_.data(), pos0 + T, pos0, T, eg_row_ids_host_.data());
        }
        for (int ei = 0; ei < 2; ++ei) {
            if ((ei == 0 && !need_eg0) || (ei == 1 && !need_eg1)) continue;
            eg_flat_ids_[ei].resize(static_cast<size_t>(T) * 24);
            for (int t = 0; t < T; ++t) {
                std::memcpy(&eg_flat_ids_[ei][static_cast<size_t>(t) * 24],
                            &eg_row_ids_host_[(static_cast<size_t>(t) * 2 + ei) * 24],
                            24 * sizeof(int64_t));
            }
            eg_codes_host_[ei].resize(static_cast<size_t>(T) * 24 * 256);
            eg_scales_host_[ei].resize(static_cast<size_t>(T) * 24 * 8);
            eg_batch[ei] = weights_.engram_reader().submit_rows(
                ei, eg_flat_ids_[ei].data(), T * 24,
                eg_codes_host_[ei].data(), eg_scales_host_[ei].data());
        }
    }

    int active_kv_src = -1;
    int cur_topk_cnt = resume_from_l20 ? std::min(cfg.index_topk, kv_.comp[3].clen) : 0;
    bool have_cand = resume_from_l20;
    out_src_clen.assign(Dsv41KvState::kNumKvSrc, 0);
    for (int s = 0; s < Dsv41KvState::kNumKvSrc; ++s) out_src_clen[s] = kv_.comp[s].clen;

    const bool do_prof = (std::getenv("NEFON_DSV41_TIMING") != nullptr && T <= 8);
    const bool do_pf_prof = ((std::getenv("NEFON_DSV41_PREFILL_PROF") != nullptr && T >= 512) || (std::getenv("NEFON_DSV41_DECODE_SUB") != nullptr && T <= 8));
    double pf_eg = 0, pf_comp = 0, pf_qkv = 0, pf_idx = 0, pf_sa = 0, pf_wo = 0, pf_moe = 0;
    double t_eg_ms = 0, t_attn_ms = 0, t_moe_ms = 0, t_hoff_ms = 0;
    int prev_gi = (l_begin > 0) ? weights_.layer_to_gpu_idx(l_begin - 1) : 0;

    for (int li = l_begin; li < l_end_excl; ++li) {
        const auto& lw = weights_.layer(li);
        const int gi = lw.gpu_idx;
        const int dev = lw.device_id;
        auto& b = gb_[gi];
        auto s = ws_[gi].compute_stream;

        if (li == l_begin && h_pos_ids != nullptr) {
            HF_CUDA_CHECK(cudaSetDevice(dev));
            HF_CUDA_CHECK(cudaMemcpyAsync(b.d_pos_ids + pos0, h_pos_ids, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        }
        if (li > l_begin && gi != prev_gi) {
            auto th0 = std::chrono::steady_clock::now();
            handoff_gpu(prev_gi, gi, T, out_src_clen, cur_topk_cnt, have_cand);
            if (h_pos_ids != nullptr) {
                // Copy full [0 .. pos0 + T - 1] to mirror GPU so window checks [pos0 - 128 .. pos0 + T - 1] stay valid
                HF_CUDA_CHECK(cudaMemcpyAsync(b.d_pos_ids + pos0, h_pos_ids, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                if (pos0 > 0) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(b.d_pos_ids, gb_[prev_gi].d_pos_ids, static_cast<size_t>(pos0) * sizeof(int32_t), cudaMemcpyDefault, s));
                }
            }
            if (do_prof) t_hoff_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
        }
        prev_gi = gi;
        HF_CUDA_CHECK(cudaSetDevice(dev));

        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            if (Dsv41KvState::kKvSrcLayers[ks] <= li) active_kv_src = ks;
        }
        if (capture_dspark_taps && opts_.enable_dspark && weights_.num_mtp_layers() == 3 &&
            (li == 37 || li == 38 || li == 39) && gi == ng - 1 && tap_cap_ > 0) {
            const int j = li - 37;
            const int n_tap = std::min(T, tap_cap_);
            const int tap_start = T - n_tap;
            launch_dsv41_hc_mean(b.h + static_cast<size_t>(tap_start) * hc * H,
                                 d_taps_last_ + static_cast<size_t>(j) * H, 3 * H, n_tap, H, hc, s);
        }

        auto teg0 = std::chrono::steady_clock::now();
        if (lw.engram.present && eg_batch[lw.engram.engram_idx]) {
            const int ei = lw.engram.engram_idx;
            weights_.engram_reader().wait_batch(eg_batch[ei]);
            for (int t0 = 0; t0 < T; t0 += T_attn) {
                const int tb = std::min(T_attn, T - t0);
                const size_t c_off = static_cast<size_t>(t0) * 24 * 256;
                const size_t s_off = static_cast<size_t>(t0) * 24 * 8;
                HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_codes,  eg_codes_host_[ei].data()  + c_off,
                                              static_cast<size_t>(tb) * 24 * 256, cudaMemcpyHostToDevice, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_scales, eg_scales_host_[ei].data() + s_off,
                                              static_cast<size_t>(tb) * 24 * 8,   cudaMemcpyHostToDevice, s));
                launch_dsv41_engram_apply(ws_[gi].cublas, lw.engram, b.eg_codes, b.eg_scales,
                                          b.eg_e16, b.eg_kv, b.h + static_cast<size_t>(t0) * hc * H,
                                          cfg.rms_norm_eps, tb, H, hc, s);
            }
        }

        if (do_prof || do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - teg0).count(); if (do_prof) t_eg_ms += dt; if (do_pf_prof) pf_eg += dt; }
        auto tat0 = std::chrono::steady_clock::now();
        launch_dsv41_hc_mix_split(b.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.a_pre, b.a_post, b.a_comb, s,
                                  reinterpret_cast<float*>(ws_[gi].exl3_scratch));
        launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, lw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

        const int ratio = cfg.ratio_for_layer(li);
        const float* fc = reinterpret_cast<const float*>(ratio ? b.rope_comp : b.rope_win);

        float* d_ckv_cur = nullptr;
        float* d_ik_cur  = nullptr;
        const uint8_t* d_ckv_c_cur = nullptr;
        const uint8_t* d_ckv_s_cur = nullptr;
        const uint8_t* d_ik_c_cur  = nullptr;
        const uint8_t* d_ik_s_cur  = nullptr;
        int cur_clen = 0;
        if (ratio > 0 && active_kv_src >= 0) {
            auto& cb = kv_.comp[active_kv_src];
            d_ckv_cur   = (cb.owner_gpu == gi) ? cb.ckv        : cb.mirror_ckv;
            d_ik_cur    = (cb.owner_gpu == gi) ? cb.ik         : cb.mirror_ik;
            d_ckv_c_cur = (cb.owner_gpu == gi) ? cb.ckv_codes  : cb.mirror_ckv_codes;
            d_ckv_s_cur = (cb.owner_gpu == gi) ? cb.ckv_scales : cb.mirror_ckv_scales;
            d_ik_c_cur  = (cb.owner_gpu == gi) ? cb.ik_codes   : cb.mirror_ik_codes;
            d_ik_s_cur  = (cb.owner_gpu == gi) ? cb.ik_scales  : cb.mirror_ik_scales;
            if (lw.compressor.present) {
                const int old_clen = cb.clen;
                int new_clen = 0;
                float* d_ckv_append = cb.use_fp4 ? b.ckv_tmp : (cb.ckv + static_cast<size_t>(old_clen) * cfg.head_dim);
                float* d_ik_append  = cb.use_fp4 ? b.ik_tmp  : (cb.ik  + static_cast<size_t>(old_clen) * cfg.index_head_dim);
                uint8_t* d_ik_c_app  = cb.use_fp4 ? (cb.ik_codes   + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes)   : nullptr;
                uint8_t* d_ik_s_app  = cb.use_fp4 ? (cb.ik_scales  + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes)  : nullptr;
                uint8_t* d_ckv_c_app = cb.use_fp4 ? (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes)  : nullptr;
                uint8_t* d_ckv_s_app = cb.use_fp4 ? (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes) : nullptr;
                if (ratio == 1) {
                    new_clen = T;
                    launch_dsv41_compress(ws_[gi].cublas, lw.compressor, b.x_f16, d_ckv_append,
                                          b.comp_scr16, b.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                } else {
                    launch_dsv41_compress_step_ratio2(
                        ws_[gi].cublas, lw.compressor, b.x_f16,
                        cb.half_kvc, cb.half_sc, cb.has_half,
                        pos0, T, H, cfg.head_dim, cfg.rms_norm_eps,
                        d_ckv_append, b.comp_scr, new_clen, s);
                    if (T <= Dsv41KvState::kMaxSpecBackup && cb.spec_kvc && cb.spec_sc) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_kvc, b.comp_scr,
                                                      static_cast<size_t>(T) * cfg.head_dim * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_sc, b.comp_scr + static_cast<size_t>(T) * cfg.head_dim,
                                                      static_cast<size_t>(T) * cfg.head_dim * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, s));
                    }
                }
                if (new_clen > 0) {
                    const int rope_pos0 = old_clen * ratio + cb.causal_offset;
                    const int32_t* d_comp_pos = (h_pos_ids != nullptr) ? (b.d_pos_ids + pos0) : nullptr;
                    if (lw.indexer.present && lw.indexer.owns_kv) {
                        const float alpha = 1.0f, beta = 0.0f;
                        HF_CUBLAS_CHECK(cublasSetStream(ws_[gi].cublas, s));
                        launch_dsv41_f32_to_f16(d_ckv_append, b.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                        HF_CUBLAS_CHECK(cublasGemmEx(
                            ws_[gi].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                            lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                            b.comp_scr16, CUDA_R_16F, cfg.head_dim,
                            &beta, d_ik_append, CUDA_R_32F, cfg.index_head_dim,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        launch_dsv41_finish_pos(d_ik_append, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                fc, d_comp_pos, rope_pos0, 1, ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                d_ik_c_app, d_ik_s_app);
                    }
                    launch_dsv41_finish_pos(d_ckv_append, nullptr, 0.0f, new_clen, cfg.head_dim,
                                            cfg.qk_rope_head_dim, fc, d_comp_pos, rope_pos0, 1, ratio, false,
                                            Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                            d_ckv_c_app, d_ckv_s_app);
                    cb.clen += new_clen;
                }
            }
            cur_clen = cb.clen;
            out_src_clen[active_kv_src] = cur_clen;
        }

        if (do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); pf_comp += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tat0).count(); }
        auto pq_t = std::chrono::steady_clock::now();
        const int32_t* d_all_pos = (h_pos_ids != nullptr) ? (b.d_pos_ids + pos0) : nullptr;
        const int32_t* d_full_pos = (h_pos_ids != nullptr) ? b.d_pos_ids : nullptr;
        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, lw.wq_a, b.qr, nullptr, T, s);
        launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, b.qr_f16, s);
        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, lw.wkv, b.kv, nullptr, T, s);
        launch_dsv41_finish_pos(b.kv, lw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim,
                                cfg.qk_rope_head_dim, fc, d_all_pos, pos0, 1, 1, false,
                                Dsv41QuantMode::FP8_E4M3, nullptr, s);

        if (lw.indexer.present && ratio > 0) {
            cur_topk_cnt = std::min(cfg.index_topk, cur_clen);
        }
        const int causal_off = (active_kv_src >= 0 && ratio > 0) ? kv_.comp[active_kv_src].causal_offset : 0;

        if (do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); pf_qkv += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pq_t).count(); }
        for (int t0 = 0; t0 < T; t0 += T_attn) {
            const int tb = std::min(T_attn, T - t0);
            const int sub_pos0 = pos0 + t0;
            const int32_t* d_sub_pos = d_all_pos ? (d_all_pos + t0) : nullptr;
            const half* qr16_sub = b.qr_f16 + static_cast<size_t>(t0) * cfg.q_lora_rank;
            const half* x16_sub  = b.x_f16  + static_cast<size_t>(t0) * H;
            const float* qr_sub  = b.qr     + static_cast<size_t>(t0) * cfg.q_lora_rank;

            auto pqb_t = std::chrono::steady_clock::now();
            launch_exl3_linear(qr16_sub, ws_[gi].exl3_scratch, lw.wq_b, b.q, nullptr, tb, s);
            launch_dsv41_finish_pos(b.q, nullptr, 0.0f, tb * cfg.num_attention_heads, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, d_sub_pos, sub_pos0, cfg.num_attention_heads, 1, false,
                                    Dsv41QuantMode::NONE, nullptr, s);

            if (do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); pf_qkv += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pqb_t).count(); }
            auto pidx_t = std::chrono::steady_clock::now();
            int32_t* topk_sub = b.topk_idx + static_cast<size_t>(t0) * cfg.index_topk;
            if (lw.indexer.present && ratio > 0) {
                const bool comp_cand = (li == cfg.candidate_source_layer_id);
                const bool use_cand  = (li > cfg.candidate_source_layer_id);
                float* d_probe_gpu = nullptr;
                const bool want_probe = ((comp_cand || li == l_end_excl - 1) && h_l20_probe_scores != nullptr && l20_probe_rows > 0 && t0 + tb > T - l20_probe_rows);
                if (want_probe) {
                    // Use comp_scr temporarily if fits, or allocate/use gb_[gi].h? Wait: cand_mask not needed on Stage 2 probe rows!
                    // Actually copy only the last l20_probe_rows * cur_clen floats via d_probe_gpu = reinterpret_cast<float*>(ws_[gi].exl3_scratch) AFTER exl3 finishes!
                    d_probe_gpu = reinterpret_cast<float*>(ws_[gi].exl3_scratch);
                }
                launch_dsv41_indexer_topk_pos(
                    ws_[gi].cublas, lw.indexer, ws_[gi].exl3_scratch,
                    x16_sub, qr_sub, d_ik_cur, b.rope_comp,
                    d_all_pos, t0, sub_pos0, sub_pos0 - causal_off, ratio, tb, cur_clen, 0, cur_topk_cnt, comp_cand, use_cand,
                    cfg.candidate_topk_blocks, cfg.candidate_block_size,
                    b.cand_mask ? (b.cand_mask + static_cast<size_t>(t0) * b.cand_stride) : nullptr,
                    b.cand_stride, topk_sub, b.idx_work, b.idx_work_elems, d_probe_gpu, s,
                    d_ik_c_cur, d_ik_s_cur);
                if (want_probe) {
                    const int p_global_start = T - l20_probe_rows;
                    const int slice_start = std::max(0, p_global_start - t0);
                    const int n_cp = tb - slice_start;
                    const int out_row = (t0 + slice_start) - p_global_start;
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        h_l20_probe_scores + static_cast<size_t>(out_row) * cur_clen,
                        d_probe_gpu + static_cast<size_t>(slice_start) * cur_clen,
                        static_cast<size_t>(n_cp) * cur_clen * sizeof(float),
                        cudaMemcpyDeviceToHost, s));
                    HF_CUDA_CHECK(cudaStreamSynchronize(s));
                }
                if (comp_cand) have_cand = true;
            }

            if (do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); pf_idx += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pidx_t).count(); }
            auto psa_t = std::chrono::steady_clock::now();
            // Enable Split-K FlashDecoding for T <= 16 (using exl3_scratch, 0 extra VRAM)
            float* split_scr = (tb <= 16 && (h_pos_ids == nullptr)) ? reinterpret_cast<float*>(ws_[gi].exl3_scratch) : nullptr;
            const int eff_win_base = (ring_win_base > 0 && li <= 20) ? std::max(0, ring_win_base - cfg.sliding_window) : ring_win_base;
            launch_dsv41_sparse_attn_fast(
                b.q, kv_.layer_ring_kv[li], (ratio > 0 ? d_ckv_cur : nullptr), lw.attn_sink,
                (ratio > 0 && cur_topk_cnt > 0 ? topk_sub : nullptr),
                (ratio > 0 ? cur_topk_cnt : 0),
                tb, cfg.num_attention_heads, cfg.head_dim,
                sub_pos0, eff_win_base, cfg.sliding_window,
                1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                b.o_attn, /*ring_mode=*/true, /*bidir_end=*/-1,
                split_scr, d_full_pos, pos0 + t0, s, b.kv, pos0,
                (ratio > 0 ? d_ckv_c_cur : nullptr), (ratio > 0 ? d_ckv_s_cur : nullptr));

            if (do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); pf_sa += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - psa_t).count(); }
            auto pwo_t = std::chrono::steady_clock::now();
            // Fused inverse RoPE + FP8_E4M3 quantization in ONE pass (4096 = 8 * 512, 32-aligned!)
            launch_dsv41_finish_pos(b.o_attn, nullptr, 0.0f, tb * cfg.num_attention_heads, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, d_sub_pos, sub_pos0, cfg.num_attention_heads, 1, true,
                                    Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

            if (tb == 1) {
                Exl3GroupOp wop;
                wop.count = cfg.o_groups;
                wop.K = 4096;
                wop.N = cfg.o_lora_rank;
                wop.bits = lw.wo_a[0].bits;
                for (int g = 0; g < cfg.o_groups; ++g) {
                    wop.trellis[g] = lw.wo_a[g].trellis;
                    wop.suh[g]     = lw.wo_a[g].suh;
                    wop.svh[g]     = lw.wo_a[g].svh;
                    wop.x[g]       = b.o_f16 + static_cast<size_t>(g) * 4096;
                    wop.y_f16[g]   = b.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank;
                }
                launch_exl3_group_linear(wop, ws_[gi].exl3_scratch, 1, s);
                launch_exl3_linear(b.wo_parts, ws_[gi].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, 1, s);
            } else if (tb <= 8) {
                k_dsv41_untangle_o_f16<<<dim3((4096 + 255) / 256, tb, cfg.o_groups), 256, 0, s>>>(
                    b.o_f16, b.wo_cat, tb, cfg.o_groups, 4096);
                Exl3GroupOp wop;
                wop.count = cfg.o_groups;
                wop.K = 4096;
                wop.N = cfg.o_lora_rank;
                wop.bits = lw.wo_a[0].bits;
                for (int g = 0; g < cfg.o_groups; ++g) {
                    wop.trellis[g] = lw.wo_a[g].trellis;
                    wop.suh[g]     = lw.wo_a[g].suh;
                    wop.svh[g]     = lw.wo_a[g].svh;
                    wop.x[g]       = b.wo_cat + static_cast<size_t>(g) * tb * 4096;
                    wop.y_f16[g]   = b.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank;
                }
                launch_exl3_group_linear(wop, ws_[gi].exl3_scratch, tb, s);
                k_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, cfg.o_groups), 256, 0, s>>>(
                    b.wo_parts, b.wo_cat, cfg.o_groups, tb, cfg.o_lora_rank);
                launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, tb, s);
            } else {
                for (int g = 0; g < cfg.o_groups; ++g) {
                    HF_CUDA_CHECK(cudaMemcpy2DAsync(
                        b.wo_cat, 4096 * sizeof(half),
                        b.o_f16 + static_cast<size_t>(g) * 4096, cfg.o_groups * 4096 * sizeof(half),
                        4096 * sizeof(half), tb, cudaMemcpyDeviceToDevice, s));
                    launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, lw.wo_a[g], nullptr,
                                       b.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank, tb, s);
                }
                k_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, cfg.o_groups), 256, 0, s>>>(
                    b.wo_parts, b.wo_cat, cfg.o_groups, tb, cfg.o_lora_rank);
                launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, tb, s);
            }
            if (do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); pf_wo += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pwo_t).count(); }
        }
        {
            const int n_ring_w = std::min(T, cfg.sliding_window);
            const int w_off = T - n_ring_w;
            launch_dsv41_write_ring(
                b.kv + static_cast<size_t>(w_off) * cfg.head_dim,
                kv_.layer_ring_kv[li], pos0 + w_off, n_ring_w, cfg.head_dim, cfg.sliding_window, s,
                (write_ring_orig_pos && d_all_pos != nullptr) ? (d_all_pos + w_off) : nullptr);
        }
        launch_dsv41_hc_post(b.y_f32, b.h, b.a_post, b.a_comb, T, H, hc, b.h, s);
        if (do_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_attn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tat0).count(); }
        auto tmo0 = std::chrono::steady_clock::now();

        launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                  reinterpret_cast<float*>(ws_[gi].exl3_scratch));
        launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);

        launch_dsv41_moe_route(ws_[gi].cublas, b.x_f16, lw.gate_weight, lw.gate_bias, cfg.routed_scaling_factor,
                               T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
        launch_dsv41_moe_forward(ws_[gi], lw, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                 cfg.moe_intermediate_size, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
        launch_dsv41_hc_post(b.y_f32, b.h, b.f_post, b.f_comb, T, H, hc, b.h, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(b.pre, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
        if (do_prof || do_pf_prof) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tmo0).count(); if (do_prof) t_moe_ms += dt; if (do_pf_prof) pf_moe += dt; }
    }
    if (do_prof) {
        std::printf("  [T=%d break] eg=%.2f ms | attn=%.2f ms | moe=%.2f ms | handoff=%.2f ms\n", T, t_eg_ms, t_attn_ms, t_moe_ms, t_hoff_ms);
    }
    if (do_pf_prof) {
        std::printf("  [PFPROF L%d..%d T=%d] eg=%.1f comp=%.1f qkv=%.1f idx=%.1f sa=%.1f wo=%.1f moe=%.1f\n",
                    l_begin, l_end_excl, T, pf_eg, pf_comp, pf_qkv, pf_idx, pf_sa, pf_wo, pf_moe);
        std::fflush(stdout);
    }
}

void Dsv41Engine::compute_head_logits(int T_rows, bool need_all_logits, std::vector<float>& host_logits) {
    const auto& cfg = weights_.config();
    const int ng = weights_.num_gpus();
    const int gi = ng - 1;
    const auto& gpus = weights_.gpus();
    auto& b = gb_[gi];
    auto s = ws_[gi].compute_stream;
    HF_CUDA_CHECK(cudaSetDevice(gpus[gi]));

    const int n_out = need_all_logits ? T_rows : 1;
    if (n_out > head_logits_cap_) {
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        if (d_head_logits_last_) cudaFree(d_head_logits_last_);
        head_logits_cap_ = n_out;
        HF_CUDA_CHECK(cudaMalloc(&d_head_logits_last_, static_cast<size_t>(head_logits_cap_) * cfg.vocab_size * sizeof(float)));
    }
    const int t_start = need_all_logits ? 0 : (T_rows - 1);
    const size_t h_off = static_cast<size_t>(t_start) * cfg.hc_mult * cfg.hidden_size;
    const size_t p_off = static_cast<size_t>(t_start) * cfg.hc_mult;
    launch_dsv41_hc_pre_rmsnorm(b.h + h_off, b.pre + p_off, weights_.final_norm(), cfg.rms_norm_eps,
                                n_out, cfg.hidden_size, cfg.hc_mult, nullptr, b.x_f16, s);
    launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, weights_.lm_head(), d_head_logits_last_, nullptr, n_out, s);

    host_logits.resize(static_cast<size_t>(n_out) * cfg.vocab_size);
    HF_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), d_head_logits_last_,
                                  host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
}

void Dsv41Engine::forward_trunk(
    const int32_t* tokens, int T, bool need_all_logits,
    std::vector<float>* host_logits, int max_layer_excl, bool capture_dspark_taps
) {
    if (!initialized_) throw std::runtime_error("Dsv41Engine: not initialized");
    if (T <= 0) return;
    if (weights_.is_tp()) {
        forward_trunk_tp4(tokens, T, need_all_logits, host_logits, max_layer_excl, capture_dspark_taps);
        return;
    }
    if (kv_.pos + T > opts_.max_seq_len) {
        throw std::runtime_error("Dsv41Engine::forward_trunk: sequence exceeds max_seq_len");
    }
    if (T > opts_.prefill_chunk) {
        throw std::runtime_error("Dsv41Engine::forward_trunk: T exceeds prefill_chunk");
    }
    const auto& cfg = weights_.config();
    const int nl_end = (max_layer_excl > 0 && max_layer_excl <= cfg.num_hidden_layers)
                         ? max_layer_excl : cfg.num_hidden_layers;

    if (static_cast<int>(token_history_.size()) < kv_.pos) {
        token_history_.resize(kv_.pos, tokenizer_.pad_token_id());
    }
    token_history_.resize(kv_.pos + T);
    for (int i = 0; i < T; ++i) token_history_[kv_.pos + i] = tokens[i];

    {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
        auto s0 = ws_[0].compute_stream;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_gpu0_, tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, s0));
        launch_dsv41_embed_expand(weights_.embed_weight(), d_tok_gpu0_, gb_[0].h, gb_[0].pre,
                                  T, cfg.hidden_size, cfg.hc_mult, s0);
    }

    std::vector<int> src_clen;
    run_layer_range(0, nl_end, tokens, T, kv_.pos, capture_dspark_taps, src_clen);
    kv_.pos += T;

    if (host_logits != nullptr && nl_end == cfg.num_hidden_layers) {
        compute_head_logits(T, need_all_logits, *host_logits);
    }
}

void Dsv41Engine::dspark_seed(int p0, int n_rows, int tap_row_offset) {
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3 || n_rows <= 0) return;
    if (weights_.is_tp()) { dspark_seed_tp4(p0, n_rows, tap_row_offset); return; }
    const auto& cfg = weights_.config();
    const int ng = weights_.num_gpus();
    const int gi = ng - 1;
    auto& b = gb_[gi];
    auto s = ws_[gi].compute_stream;
    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[gi]));

    const auto& m0 = weights_.mtp_layer(0);
    const int H = cfg.hidden_size;
    const float* taps_ptr = d_taps_last_ + static_cast<size_t>(tap_row_offset) * 3 * H;
    launch_dsv41_f32_to_f16(taps_ptr, b.x_f16, static_cast<size_t>(n_rows) * 3 * H, s);
    launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, m0.main_proj, d_dspark_main_x_, nullptr, n_rows, s);
    launch_dsv41_finish(d_dspark_main_x_, m0.main_norm, cfg.rms_norm_eps, n_rows, H, 0, nullptr, 0, 1, 1, false,
                        Dsv41QuantMode::NONE, b.x_f16, s);

    const float* fc = reinterpret_cast<const float*>(b.rope_win);
    for (int mb = 0; mb < 3; ++mb) {
        const auto& mw = weights_.mtp_layer(mb);
        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, mw.wkv, d_dspark_kv_tmp_, nullptr, n_rows, s);
        launch_dsv41_finish(d_dspark_kv_tmp_, mw.kv_norm, cfg.rms_norm_eps, n_rows, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, nullptr, s);
        launch_dsv41_write_ring(d_dspark_kv_tmp_, kv_.dspark_ring_kv[mb], p0, n_rows, cfg.head_dim, cfg.sliding_window, s);
    }
    kv_.dspark_pos = p0 + n_rows;
}

void Dsv41Engine::dspark_draft(
    int32_t prev_tok, int p0,
    std::vector<int32_t>& out_tokens, std::vector<float>& out_confs
) {
    out_tokens.clear();
    out_confs.clear();
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3) return;
    if (weights_.is_tp()) { dspark_draft_tp4(prev_tok, p0, out_tokens, out_confs); return; }

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T = cfg.dspark_block_size;
    const int ng = weights_.num_gpus();
    const int gi = ng - 1;
    auto& b = gb_[gi];
    auto s = ws_[gi].compute_stream;
    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[gi]));

    HF_CUDA_CHECK(cudaMemcpyAsync(h_bounce_, weights_.embed_weight() + static_cast<size_t>(prev_tok) * H,
                                  static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyDefault, s));
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_embed_row_last_, h_bounce_,
                                  static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));

    int32_t* d_zero_tok = d_dspark_tok_;
    HF_CUDA_CHECK(cudaMemsetAsync(d_zero_tok, 0, sizeof(int32_t), s));
    launch_dsv41_embed_expand(d_embed_row_last_, d_zero_tok, d_dspark_h_, d_dspark_pre_, 1, H, hc, s);
    for (int t = 1; t < T; ++t) {
        launch_dsv41_embed_expand(
            d_embed_noise_last_, d_zero_tok,
            d_dspark_h_ + static_cast<size_t>(t) * hc * H,
            d_dspark_pre_ + static_cast<size_t>(t) * hc, 1, H, hc, s);
    }

    const float* fc = reinterpret_cast<const float*>(b.rope_win);
    const int ring_start = std::max(0, p0 - cfg.sliding_window);
    const int ring_end = std::min(p0, kv_.dspark_pos);
    const int n_ring = std::max(0, ring_end - ring_start);

    for (int mb = 0; mb < 3; ++mb) {
        const auto& mw = weights_.mtp_layer(mb);
        launch_dsv41_hc_mix_split(d_dspark_h_, mw.hc_attn_fn, mw.hc_attn_scale, mw.hc_attn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.a_pre, b.a_post, b.a_comb, s,
                                  reinterpret_cast<float*>(ws_[gi].exl3_scratch));
        launch_dsv41_hc_pre_rmsnorm(d_dspark_h_, d_dspark_pre_, mw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, mw.wq_a, b.qr, nullptr, T, s);
        launch_dsv41_finish(b.qr, mw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, b.qr_f16, s);
        launch_exl3_linear(b.qr_f16, ws_[gi].exl3_scratch, mw.wq_b, b.q, nullptr, T, s);
        launch_dsv41_finish(b.q, nullptr, 0.0f, T * cfg.num_attention_heads, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, cfg.num_attention_heads, 1, false,
                            Dsv41QuantMode::NONE, nullptr, s);

        launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, mw.wkv, b.kv, nullptr, T, s);
        launch_dsv41_finish(b.kv, mw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, nullptr, s);

        if (n_ring > 0) {
            launch_dsv41_gather_ring(kv_.dspark_ring_kv[mb], d_dspark_allkv_, ring_start, n_ring, cfg.head_dim, cfg.sliding_window, s);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_dspark_allkv_ + static_cast<size_t>(n_ring) * cfg.head_dim, b.kv,
            static_cast<size_t>(T) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));

        launch_dsv41_sparse_attn_ex(
            b.q, d_dspark_allkv_, nullptr, mw.attn_sink, nullptr, 0,
            T, cfg.num_attention_heads, cfg.head_dim,
            0, 0, n_ring + T,
            1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
            b.o_attn, /*ring_mode=*/false, /*bidir_end=*/n_ring + T, s);

        launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * cfg.num_attention_heads, cfg.head_dim,
                            cfg.qk_rope_head_dim, fc, p0, cfg.num_attention_heads, 1, true,
                            Dsv41QuantMode::NONE, nullptr, s);
        launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * cfg.o_groups, 4096,
                            0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

        if (T <= 8) {
            k_dsv41_untangle_o_f16<<<dim3((4096 + 255) / 256, T, cfg.o_groups), 256, 0, s>>>(
                b.o_f16, b.wo_cat, T, cfg.o_groups, 4096);
            Exl3GroupOp mwop;
            mwop.count = cfg.o_groups;
            mwop.K = 4096;
            mwop.N = cfg.o_lora_rank;
            mwop.bits = mw.wo_a[0].bits;
            for (int g = 0; g < cfg.o_groups; ++g) {
                mwop.trellis[g] = mw.wo_a[g].trellis;
                mwop.suh[g]     = mw.wo_a[g].suh;
                mwop.svh[g]     = mw.wo_a[g].svh;
                mwop.x[g]       = b.wo_cat + static_cast<size_t>(g) * T * 4096;
                mwop.y_f16[g]   = b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank;
            }
            launch_exl3_group_linear(mwop, ws_[gi].exl3_scratch, T, s);
        } else {
            for (int g = 0; g < cfg.o_groups; ++g) {
                HF_CUDA_CHECK(cudaMemcpy2DAsync(
                    b.wo_cat, 4096 * sizeof(half),
                    b.o_f16 + static_cast<size_t>(g) * 4096, cfg.o_groups * 4096 * sizeof(half),
                    4096 * sizeof(half), T, cudaMemcpyDeviceToDevice, s));
                launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, mw.wo_a[g], nullptr,
                                   b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank, T, s);
            }
        }
        k_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, T, cfg.o_groups), 256, 0, s>>>(
            b.wo_parts, b.wo_cat, cfg.o_groups, T, cfg.o_lora_rank);
        launch_exl3_linear(b.wo_cat, ws_[gi].exl3_scratch, mw.wo_b, b.y_f32, nullptr, T, s);
        launch_dsv41_hc_post(b.y_f32, d_dspark_h_, b.a_post, b.a_comb, T, H, hc, d_dspark_h_, s);

        launch_dsv41_hc_mix_split(d_dspark_h_, mw.hc_ffn_fn, mw.hc_ffn_scale, mw.hc_ffn_base,
                                  cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                  T, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                  reinterpret_cast<float*>(ws_[gi].exl3_scratch));
        launch_dsv41_hc_pre_rmsnorm(d_dspark_h_, b.a_pre, mw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
        launch_dsv41_moe_route(ws_[gi].cublas, b.x_f16, mw.gate_weight, mw.gate_bias, cfg.routed_scaling_factor,
                               T, H, cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
        launch_dsv41_moe_forward(ws_[gi], mw, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                 cfg.moe_intermediate_size, cfg.dspark_num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
        launch_dsv41_hc_post(b.y_f32, d_dspark_h_, b.f_post, b.f_comb, T, H, hc, d_dspark_h_, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_dspark_pre_, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }

    const auto& m2 = weights_.mtp_layer(2);
    k_hc_collapse<<<dim3((H + 255) / 256, T), 256, 0, s>>>(d_dspark_h_, d_dspark_pre_, b.y_f32, T, H, hc);
    launch_dsv41_hc_pre_rmsnorm(d_dspark_h_, d_dspark_pre_, m2.mtp_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
    launch_exl3_linear(b.x_f16, ws_[gi].exl3_scratch, weights_.lm_head(), d_dspark_logits_, nullptr, T, s);

    int32_t cur_prev = prev_tok;
    for (int i = 0; i < T; ++i) {
        launch_dsv41_dspark_markov_conf(
            ws_[gi].cublas, m2.markov_w1, m2.markov_w2, m2.confidence_proj,
            b.y_f32 + static_cast<size_t>(i) * H,
            d_dspark_logits_ + static_cast<size_t>(i) * cfg.vocab_size,
            d_dspark_m_logits_, d_dspark_m1_f16_, d_dspark_conf_, d_dspark_tok_,
            cur_prev, cfg.vocab_size, H, cfg.dspark_markov_rank, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_tok_pin_,  d_dspark_tok_,  sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_conf_pin_, d_dspark_conf_, sizeof(float),   cudaMemcpyDeviceToHost, s));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        const float cf = *h_dspark_conf_pin_;
        const int32_t tk = *h_dspark_tok_pin_;
        if (cf < opts_.dspark_conf_threshold && i > 0) break;
        out_tokens.push_back(tk);
        out_confs.push_back(cf);
        cur_prev = tk;
        if (tk == tokenizer_.eos_token_id()) break;
    }
}

bool Dsv41Engine::prefill_photon_dsa(
    const int32_t* tokens, int N, std::vector<float>& last_logits
) {
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int chunk = opts_.prefill_chunk;
    const int n_tail = std::min(N / 2, std::max(128, opts_.photon_tail_tokens));
    const int front_end = (N - n_tail) & ~1; // even split boundary for ratio=2 compressors
    const int tail_len = N - front_end;
    if (front_end < 512 || tail_len > chunk) return false;

    reset();
    token_history_.assign(tokens, tokens + N);

    // Persistent uninitialized host storage for L1 outputs of ALL N tokens: avoids zero-init page faults
    const size_t h1_stride = static_cast<size_t>(hc) * H;
    if (static_cast<size_t>(N) > h_l1_cap_) {
        std::free(h_l1_f16_); h_l1_f16_ = nullptr;
        std::free(h_l1_pre_); h_l1_pre_ = nullptr;
        const size_t f16_bytes = static_cast<size_t>(N) * h1_stride * sizeof(half);
        const size_t pre_bytes = static_cast<size_t>(N) * hc * sizeof(float);
        h_l1_f16_ = static_cast<half*>(std::malloc(f16_bytes));
        h_l1_pre_ = static_cast<float*>(std::malloc(pre_bytes));
        if (!h_l1_f16_ || !h_l1_pre_) throw std::bad_alloc();
        // Fault pages in once at growth time rather than stalling D2H cudaMemcpyAsync in Stage 1
        volatile char* p16 = reinterpret_cast<volatile char*>(h_l1_f16_);
        for (size_t off = 0; off < f16_bytes; off += 4096) p16[off] = 0;
        volatile char* ppr = reinterpret_cast<volatile char*>(h_l1_pre_);
        for (size_t off = 0; off < pre_bytes; off += 4096) ppr[off] = 0;
        h_l1_cap_ = static_cast<size_t>(N);
    }

    auto save_l1_chunk = [&](int p_base, int tb) {
        auto s0 = ws_[0].compute_stream;
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
        const int slice_t = std::max(1, std::min(tb, 256));
        for (int t0 = 0; t0 < tb; t0 += slice_t) {
            const int cur_t = std::min(slice_t, tb - t0);
            const size_t elems = static_cast<size_t>(cur_t) * h1_stride;
            half* d_tmp16 = reinterpret_cast<half*>(gb_[0].q);
            launch_dsv41_f32_to_f16(gb_[0].h + static_cast<size_t>(t0) * h1_stride, d_tmp16, elems, s0);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_l1_f16_ + static_cast<size_t>(p_base + t0) * h1_stride,
                d_tmp16, elems * sizeof(half), cudaMemcpyDeviceToHost, s0));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_l1_pre_ + static_cast<size_t>(p_base) * hc,
            gb_[0].pre, static_cast<size_t>(tb) * hc * sizeof(float), cudaMemcpyDeviceToHost, s0));
        HF_CUDA_CHECK(cudaStreamSynchronize(s0));
    };

    auto load_l1_rows = [&](const int32_t* idx_list, int count, int dst_gi = 0) {
        auto s0 = ws_[dst_gi].compute_stream;
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[dst_gi]));
        const int slice_t = std::max(1, std::min(count, 256));
        std::vector<half>  st16(static_cast<size_t>(slice_t) * h1_stride);
        std::vector<float> stp(static_cast<size_t>(slice_t) * hc);
        for (int t0 = 0; t0 < count; t0 += slice_t) {
            const int cur_t = std::min(slice_t, count - t0);
            for (int i = 0; i < cur_t; ++i) {
                const int src_p = idx_list[t0 + i];
                std::memcpy(st16.data() + static_cast<size_t>(i) * h1_stride,
                            h_l1_f16_ + static_cast<size_t>(src_p) * h1_stride,
                            h1_stride * sizeof(half));
                std::memcpy(stp.data() + static_cast<size_t>(i) * hc,
                            h_l1_pre_ + static_cast<size_t>(src_p) * hc,
                            hc * sizeof(float));
            }
            half* d_tmp16 = reinterpret_cast<half*>(gb_[dst_gi].q);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_tmp16, st16.data(), static_cast<size_t>(cur_t) * h1_stride * sizeof(half), cudaMemcpyHostToDevice, s0));
            launch_dsv41_f16_to_f32(d_tmp16, gb_[dst_gi].h + static_cast<size_t>(t0) * h1_stride, static_cast<size_t>(cur_t) * h1_stride, s0);
            HF_CUDA_CHECK(cudaMemcpyAsync(gb_[dst_gi].pre + static_cast<size_t>(t0) * hc, stp.data(),
                                          static_cast<size_t>(cur_t) * hc * sizeof(float), cudaMemcpyHostToDevice, s0));
        }
    };

    std::vector<int> src_clen;
    const auto ts0 = std::chrono::steady_clock::now();
    // ---- Stage 1: Exact L0..L1 (100% VRAM on GPU 0!) across ALL N tokens ----
    for (int p = 0; p < N; p += chunk) {
        const int tb = std::min(chunk, N - p);
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
        auto s0 = ws_[0].compute_stream;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_gpu0_, tokens + p, static_cast<size_t>(tb) * sizeof(int32_t), cudaMemcpyHostToDevice, s0));
        launch_dsv41_embed_expand(weights_.embed_weight(), d_tok_gpu0_, gb_[0].h, gb_[0].pre, tb, H, hc, s0);
        run_layer_range(0, 2, tokens + p, tb, p, false, src_clen);
        save_l1_chunk(p, tb);
    }

    const auto ts1 = std::chrono::steady_clock::now();
    // ---- Stage 2: Coarse 1/C pass through L2..L8 (GPUs 0..1, mostly static VRAM! Override via env) + 64-tok Query Anchor ----
    int stage2_end = 9; // L8 native DSA indexer + kv_.comp[1]
    if (std::getenv("NEFON_DSV41_PHOTON_STAGE2_L14")) stage2_end = 15;
    if (std::getenv("NEFON_DSV41_PHOTON_STAGE2_L20")) stage2_end = 21;
    const int stage2_kv_src = (stage2_end <= 9) ? 1 : ((stage2_end <= 15) ? 2 : 3);
    const int stage2_ratio = cfg.ratio_for_layer(Dsv41KvState::kKvSrcLayers[stage2_kv_src]);
    const int max_coarse_front = std::max(512, std::min(chunk - 64, 2048));
    const int C = std::max(std::max(32, opts_.photon_compress), (front_end + max_coarse_front - 1) / max_coarse_front);
    std::vector<int32_t> coarse_pos;
    coarse_pos.reserve(front_end / C + 128);
    for (int p = 0; p < front_end; p += C) coarse_pos.push_back(p);
    if (coarse_pos.size() & 1) coarse_pos.pop_back(); // keep even pairs for ratio=2
    const int n_coarse_front = static_cast<int>(coarse_pos.size());
    const int n_probe = std::min(64, tail_len);
    for (int i = 0; i < n_probe; ++i) coarse_pos.push_back(N - n_probe + i);

    std::vector<float> probe_scores;
    const int n_c_tot = static_cast<int>(coarse_pos.size());
    for (int c0 = 0; c0 < n_c_tot; c0 += chunk) {
        const int cb = std::min(chunk, n_c_tot - c0);
        const bool is_last_c = (c0 + cb == n_c_tot);
        load_l1_rows(coarse_pos.data() + c0, cb);
        if (is_last_c) {
            const int cur_probe_clen = kv_.comp[stage2_kv_src].clen + cb;
            probe_scores.assign(static_cast<size_t>(n_probe) * cur_probe_clen, 0.0f);
        }
        run_layer_range(2, stage2_end, nullptr, cb, c0, false, src_clen,
                        coarse_pos.data() + c0,
                        is_last_c ? probe_scores.data() : nullptr,
                        is_last_c ? n_probe : 0);
    }

    const auto ts2 = std::chrono::steady_clock::now();
    // ---- Stage 3: Tri-Signal 64-token Span Selector (Structural + Lexical IDF Needle + Native L20 Indexer) ----
    constexpr int kSpanSize = 64;
    const int num_spans = (front_end + kSpanSize - 1) / kSpanSize;
    std::vector<double> span_idx_score(num_spans, 0.0);
        const int probe_clen_tot = (n_coarse_front + n_probe) / std::max(1, stage2_ratio);
    const int probe_front_clen = n_coarse_front / std::max(1, stage2_ratio);
    if (!probe_scores.empty() && static_cast<int>(probe_scores.size()) >= n_probe * probe_clen_tot) {
        for (int ci = 0; ci < probe_front_clen; ++ci) {
            float mx = -1e30f;
            for (int r = 0; r < n_probe; ++r) {
                float v = probe_scores[static_cast<size_t>(r) * probe_clen_tot + ci];
                if (v > mx) mx = v;
            }
            const int tok_i = ci * stage2_ratio;
            const int sp = (tok_i < n_coarse_front) ? (coarse_pos[tok_i] / kSpanSize) : -1;
            if (sp >= 0 && sp < num_spans && mx > -1e20f) {
                span_idx_score[sp] = std::max(span_idx_score[sp], static_cast<double>(mx));
            }
        }
    }

    // Lexical unigram + bigram IDF probe against final query tokens (focused on last 80 tokens, IDF-weighted on BOTH!)
    std::vector<double> span_lex_score(num_spans, 0.0);
    {
        const int q0 = std::max(0, N - 80);
        std::vector<int32_t> q_uni;
        std::vector<uint64_t> q_bi;
        for (int i = q0; i < N; ++i) {
            if (tokens[i] > 10 && tokens[i] < 128000) q_uni.push_back(tokens[i]);
            if (i > q0 && tokens[i] > 10 && tokens[i - 1] > 10 && tokens[i] < 128000 && tokens[i - 1] < 128000) {
                q_bi.push_back((static_cast<uint64_t>(static_cast<uint32_t>(tokens[i - 1])) << 32) | static_cast<uint32_t>(tokens[i]));
            }
        }
        std::sort(q_uni.begin(), q_uni.end());
        q_uni.erase(std::unique(q_uni.begin(), q_uni.end()), q_uni.end());
        std::sort(q_bi.begin(), q_bi.end());
        q_bi.erase(std::unique(q_bi.begin(), q_bi.end()), q_bi.end());

        std::vector<int> df_u(q_uni.size(), 0);
        std::vector<int> df_b(q_bi.size(), 0);
        std::vector<std::vector<int>> span_u(num_spans), span_b(num_spans);
        for (int s = 0; s < num_spans; ++s) {
            const int a = s * kSpanSize, b = std::min(front_end, a + kSpanSize);
            auto& su = span_u[s];
            auto& sb = span_b[s];
            for (int i = a; i < b; ++i) {
                auto it = std::lower_bound(q_uni.begin(), q_uni.end(), tokens[i]);
                if (it != q_uni.end() && *it == tokens[i]) su.push_back(static_cast<int>(it - q_uni.begin()));
                if (i > a) {
                    uint64_t bg = (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i - 1])) << 32) | static_cast<uint32_t>(tokens[i]);
                    auto bit = std::lower_bound(q_bi.begin(), q_bi.end(), bg);
                    if (bit != q_bi.end() && *bit == bg) sb.push_back(static_cast<int>(bit - q_bi.begin()));
                }
            }
            std::sort(su.begin(), su.end()); su.erase(std::unique(su.begin(), su.end()), su.end());
            std::sort(sb.begin(), sb.end()); sb.erase(std::unique(sb.begin(), sb.end()), sb.end());
            for (int uid : su) ++df_u[uid];
            for (int bid : sb) ++df_b[bid];
        }
        for (int s = 0; s < num_spans; ++s) {
            double sc = 0.0;
            for (int uid : span_u[s]) {
                if (df_u[uid] <= std::max(1, (num_spans * 3) / 4)) {
                    sc += std::log(1.0 + static_cast<double>(num_spans) / (1.0 + df_u[uid]));
                }
            }
            for (int bid : span_b[s]) {
                if (df_b[bid] <= std::max(1, (num_spans * 3) / 4)) {
                    sc += 4.0 * std::log(1.0 + static_cast<double>(num_spans) / (1.0 + df_b[bid]));
                }
            }
            span_lex_score[s] = sc;
        }
    }

    // Normalize signals & select spans (~12-15% up to 8192 tokens, minimum 2048 tokens)
    double max_idx = 1e-9, max_lex = 1e-9;
    for (int s = 0; s < num_spans; ++s) {
        max_idx = std::max(max_idx, span_idx_score[s]);
        max_lex = std::max(max_lex, span_lex_score[s]);
    }
    std::vector<uint8_t> span_keep(num_spans, 0);
    for (int s = 0; s < std::min(2, num_spans); ++s) span_keep[s] = 1; // Attention sinks
    for (int s = std::max(0, num_spans - 3); s < num_spans; ++s) span_keep[s] = 1; // Guarantee full 128-tok window before front_end

    int budget_tokens = std::clamp(front_end / 10, 1536, std::min(front_end, 2816));
    if (const char* ef = std::getenv("NEFON_DSV41_PHOTON_FRAC")) {
        double frac = std::atof(ef);
        if (frac > 0.0) budget_tokens = std::clamp(static_cast<int>(front_end * frac), 512, front_end);
    }
    int budget_spans = std::max(4, budget_tokens / kSpanSize);
    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(num_spans);
    for (int s = 0; s < num_spans; ++s) {
        if (span_keep[s]) { --budget_spans; continue; }
        double combined = 0.65 * (span_idx_score[s] / max_idx) + 0.35 * (span_lex_score[s] / max_lex);
        ranked.emplace_back(combined, s);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int i = 0; i < std::min(budget_spans, static_cast<int>(ranked.size())); ++i) {
        span_keep[ranked[i].second] = 1;
    }
    if (std::getenv("NEFON_DSV41_PHOTON_ALL") != nullptr) std::fill(span_keep.begin(), span_keep.end(), 1);
    if (const char* nd = std::getenv("NEFON_DSV41_CHECK_SPAN")) {
        int sp = std::atoi(nd);
        if (sp >= 0 && sp < num_spans) {
            std::printf("  [Stage3] check span=%d/%d keep=%d idx_sc=%.4f lex_sc=%.4f (max_idx=%.4f max_lex=%.4f)\n",
                        sp, num_spans, (int)span_keep[sp], span_idx_score[sp], span_lex_score[sp], max_idx, max_lex);
        }
    }

    std::vector<int32_t> sel_pos;
    sel_pos.reserve(budget_tokens + 128);
    for (int s = 0; s < num_spans; ++s) {
        if (!span_keep[s]) continue;
        const int a = s * kSpanSize, b = std::min(front_end, a + kSpanSize);
        for (int p = a; p < b; ++p) sel_pos.push_back(p);
    }
    if (sel_pos.size() & 1) sel_pos.pop_back();

    // ---- Reset L2..L20 KV state for clean Stage 3b refresh ----
    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        kv_.comp[ks].clen = 0;
        kv_.comp[ks].mirror_clen = 0;
        kv_.comp[ks].causal_offset = 0;
        kv_.comp[ks].has_half = false;
    }
    for (int li = 2; li < cfg.num_hidden_layers; ++li) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[kv_.layer_gpu_idx[li]]));
        HF_CUDA_CHECK(cudaMemsetAsync(kv_.layer_ring_kv[li], 0,
                                      static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(float),
                                      ws_[kv_.layer_gpu_idx[li]].compute_stream));
    }

    const auto ts3 = std::chrono::steady_clock::now();
    // ---- Stage 3b+4a: Fused Exact L2..L20 on [Selected Spans, Tail] (runs L2..L20 ONCE instead of twice!) ----
    const int n_sel = static_cast<int>(sel_pos.size());
    std::vector<int32_t> comb_pos = sel_pos;
    comb_pos.reserve(n_sel + tail_len);
    for (int i = 0; i < tail_len; ++i) comb_pos.push_back(front_end + i);
    const int n_comb = static_cast<int>(comb_pos.size());
    int last_sb = 0;
    for (int s0 = 0; s0 < n_comb; ) {
        const int rem = n_comb - s0;
        const int min_final = std::min(chunk, std::max(tail_len * 2, tail_len + cfg.sliding_window));
        const int sb = (rem <= chunk) ? rem : ((rem - chunk < min_final) ? std::max(1, rem - min_final) : chunk);
        const bool is_last_s3b = (s0 + sb == n_comb);
        load_l1_rows(comb_pos.data() + s0, sb);
        run_layer_range(2, 21, nullptr, sb, s0, false, src_clen, comb_pos.data() + s0, nullptr, 0, 0, is_last_s3b);
        last_sb = sb;
        s0 += sb;
    }
    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        auto& cb = kv_.comp[ks];
        cb.causal_offset = N - (cb.clen * cb.ratio + (cb.has_half ? 1 : 0));
    }

    const auto ts3b = std::chrono::steady_clock::now();
    // ---- Stage 4b: Compact tail rows on L20 GPU and run L21..L39 Tail + Head + DSpark Seed ----
    const int gi_20 = weights_.layer_to_gpu_idx(20);
    const int tail_off = last_sb - tail_len;
    if (tail_off > 0) {
        auto& b20 = gb_[gi_20];
        auto s20 = ws_[gi_20].compute_stream;
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[gi_20]));
        HF_CUDA_CHECK(cudaMemcpyAsync(b20.h, b20.h + static_cast<size_t>(tail_off) * hc * H,
                                      static_cast<size_t>(tail_len) * hc * H * sizeof(float), cudaMemcpyDeviceToDevice, s20));
        HF_CUDA_CHECK(cudaMemcpyAsync(b20.pre, b20.pre + static_cast<size_t>(tail_off) * hc,
                                      static_cast<size_t>(tail_len) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s20));
        HF_CUDA_CHECK(cudaMemcpyAsync(b20.topk_idx, b20.topk_idx + static_cast<size_t>(tail_off) * cfg.index_topk,
                                      static_cast<size_t>(tail_len) * cfg.index_topk * sizeof(int32_t), cudaMemcpyDeviceToDevice, s20));
        if (b20.cand_mask) {
            HF_CUDA_CHECK(cudaMemcpyAsync(b20.cand_mask, b20.cand_mask + static_cast<size_t>(tail_off) * b20.cand_stride,
                                          static_cast<size_t>(tail_len) * b20.cand_stride, cudaMemcpyDeviceToDevice, s20));
        }
    }
    run_layer_range(21, cfg.num_hidden_layers, tokens + front_end, tail_len, front_end, true, src_clen, nullptr, nullptr, 0, front_end, false, true);
    kv_.pos = N;
    compute_head_logits(tail_len, false, last_logits);

    if (opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
        const int n_seed = std::min(tail_len, tap_cap_);
        dspark_seed(N - n_seed, n_seed, 0);
    }
    const auto ts4 = std::chrono::steady_clock::now();
    if (opts_.verbose) {
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::printf("  [PHOTON Stages N=%d, C=%d, coarse=%d, sel=%d, tail=%d] S1=%.1fms S2=%.1fms S3=%.1fms S3b=%.1fms S4=%.1fms (tot=%.1fms -> %.0f tok/s)\n",
                    N, C, n_c_tot, n_sel, tail_len, ms(ts0,ts1), ms(ts1,ts2), ms(ts2,ts3), ms(ts3,ts3b), ms(ts3b,ts4),
                    ms(ts0,ts4), N * 1000.0 / ms(ts0,ts4));
        std::fflush(stdout);
    }
    return true;
}

bool Dsv41Engine::prefill_prompt(
    const int32_t* tokens, int N, std::vector<float>& last_logits, bool allow_photon
) {
    if (N <= 0) throw std::runtime_error("Dsv41Engine::prefill_prompt: empty prompt");
    const bool want_pf_hist = weights_.is_tp() && N >= 16 && !ws_.empty() && ws_[0].dev_moe_ready && ws_[0].d_pf_hist;
    pf_hist_valid_ = false;
    if (want_pf_hist) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
        HF_CUDA_CHECK(cudaMemsetAsync(ws_[0].d_pf_hist, 0,
            static_cast<size_t>(Dsv41GpuExpertLru::kMaxLayers) * Dsv41GpuExpertLru::kMaxExperts * sizeof(uint32_t),
            ws_[0].compute_stream));
    }
    if (weights_.is_tp() && N > 2560 &&
        !(std::getenv("NEFON_DSV41_NO_CAUSAL_CONE") && std::getenv("NEFON_DSV41_NO_CAUSAL_CONE")[0] == '1')) {
        prefill_causal_cone_tp4(tokens, N, last_logits);
        pf_hist_valid_ = want_pf_hist;
        return false; // 100% bit-exact KV populated (not lossy PHOTON)
    }
    if (!weights_.is_tp() && allow_photon && opts_.enable_photon && N >= opts_.photon_min_tokens) {
        if (prefill_photon_dsa(tokens, N, last_logits)) return true;
    }
    const int chunk = opts_.prefill_chunk;
    for (int p = 0; p < N; p += chunk) {
        const int tb = std::min(chunk, N - p);
        const bool is_last = (p + tb == N);
        const int pos0 = kv_.pos;
        record_pf_hist_ = want_pf_hist && is_last && (tb >= 16);
        try {
            forward_trunk(tokens + p, tb, false, is_last ? &last_logits : nullptr, -1, is_last);
        } catch (...) { record_pf_hist_ = false; throw; }
        record_pf_hist_ = false;
        if (want_pf_hist && is_last && (tb >= 16)) pf_hist_valid_ = true;
        if (is_last && opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
            const int n_seed = std::min(tb, tap_cap_);
            const int seed_pos0 = pos0 + (tb - n_seed);
            dspark_seed(seed_pos0, n_seed, 0);
        }
    }
    return false;
}

int32_t Dsv41Engine::sample_logits(
    const float* logits, int vocab_size,
    float temperature, float top_p, int top_k, uint64_t& rng_state,
    float min_p
) {
    if (temperature <= 1e-6f) {
        int best = 0;
        float mx = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > mx) { mx = logits[i]; best = i; }
        }
        return best;
    }
    const int k = std::clamp(top_k > 0 ? top_k : 40, 1, vocab_size);
    std::vector<std::pair<float, int>> cands;
    cands.reserve(vocab_size);
    for (int i = 0; i < vocab_size; ++i) cands.emplace_back(logits[i], i);
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cands.resize(k);
    const float inv_t = 1.0f / temperature;
    const float mx = cands[0].first;
    std::vector<double> probs(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp(static_cast<double>(cands[i].first - mx) * inv_t);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;
    const double p_cut = (min_p > 0.0f) ? (probs[0] * static_cast<double>(min_p)) : 0.0;
    double cum = 0.0;
    int keep = k;
    for (int i = 0; i < k; ++i) {
        if (i > 0 && p_cut > 0.0 && probs[i] < p_cut) { keep = i; break; }
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>((rng_state >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
    double r = u * cum;
    for (int i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) return cands[i].second;
    }
    return cands[0].second;
}

Dsv41GenResult Dsv41Engine::generate(
    const std::vector<int32_t>& prompt_tokens, const Dsv41GenParams& params
) {
    Dsv41GenResult res;
    if (prompt_tokens.empty()) { reset(); return res; }

    const auto& cfg = weights_.config();
    const int vocab = cfg.vocab_size;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    if (params.temperature > 1e-6f) {
        const uint64_t ns = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        rng ^= ns * 0xBF58476D1CE4E5B9ULL + static_cast<uint64_t>(prompt_tokens.size());
    }
    const int N_prompt = static_cast<int>(prompt_tokens.size());
    const bool no_imgs = embed_override_map_.empty();
    int min_ov_pos = N_prompt;
    if (!no_imgs) {
        for (const auto& kvp : embed_override_map_) {
            if (kvp.first < min_ov_pos) min_ov_pos = kvp.first;
        }
    }
    const bool use_pcache = weights_.is_tp() &&
        !(std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') &&
        prefix_cache_limit_bytes() > 0 && N_prompt >= 64;
    const bool allow_mm_pcache =
        !(std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE")[0] == '1');
    const bool cache_imgs_ok = no_imgs || allow_mm_pcache;

    const auto t_pre0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    int p_hit = 0;
    if (use_pcache && (cache_imgs_ok || min_ov_pos >= 64)) {
        p_hit = try_restore_prefix_tp4(prompt_tokens.data(), N_prompt, &logits, cache_imgs_ok ? -1 : min_ov_pos);
    }
    res.cached_prompt_tokens = p_hit;
    int cur_done = p_hit;
    if (p_hit == 0) {
        reset();
    }
    // Pin an exact 40-layer snapshot at the [system + tools] harness boundary so every new chat
    // with the same harness starts warm (~2 ms restore), even when the user message is short or multimodal.
    const int hp = params.harness_prefix_tokens;
    const bool do_harness_split = use_pcache && hp >= 256 && hp < N_prompt && hp <= min_ov_pos && cur_done < hp;
    if (do_harness_split) {
        prefill_prompt(prompt_tokens.data() + cur_done, hp - cur_done, logits, opts_.enable_photon);
        const bool newly_pinned = save_prefix_snapshot_tp4(/*include_mid_ckpts=*/true, /*exact_logits=*/nullptr, /*pinned=*/true);
        if (newly_pinned && !opts_.session_file.empty()) {
            (void)save_prefix_ring_disk(opts_.session_file + ".harness", /*pinned_only=*/true, /*max_bytes=*/1024ULL << 20);
        }
        cur_done = hp;
    }
    if (cur_done < N_prompt) {
        res.used_photon = prefill_prompt(prompt_tokens.data() + cur_done, N_prompt - cur_done, logits, opts_.enable_photon);
    }
    live_img_spans_.clear();
    for (const auto& sp : pending_img_spans_) {
        if (sp.start + sp.len <= kv_.pos) live_img_spans_.push_back(sp);
    }
    live_first_img_pos_ = live_img_spans_.empty() ? -1 : live_img_spans_.front().start;
    if (weights_.is_tp() && cache_imgs_ok && !logits.empty()) {
        live_last_logits_ = logits;
        live_last_logits_pos_ = N_prompt;
    } else {
        live_last_logits_.clear();
        live_last_logits_pos_ = -1;
    }
    if (use_pcache && cache_imgs_ok && N_prompt >= 64 && p_hit < N_prompt) {
        save_prefix_snapshot_tp4(/*include_mid_ckpts=*/true, &logits, /*pinned=*/false);
    }
    if (std::getenv("NEFON_DSV41_NO_PROMOTE") == nullptr) {
        if (prompt_tokens.size() <= 2048) {
            promote_hot_experts(weights_.has_hot_profile() ? 4 : 48);
        } else if (!weights_.has_hot_profile() && std::getenv("NEFON_DSV41_PREFILL_HITS") != nullptr) {
            promote_hot_experts(8);
        }
    }
    if (weights_.is_tp() && pf_hist_valid_) {
        warm_cache_from_prefill_tp4(/*fresh_prompt=*/(p_hit == 0));
    }
    const auto t_pre1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    res.prompt_tokens = static_cast<int>(prompt_tokens.size());

    auto is_stop = [&](int32_t tok) {
        if (tok == tokenizer_.eos_token_id()) return true;
        for (int32_t st : params.stop_token_ids) if (tok == st) return true;
        return false;
    };

    DsmlDraftTracker dsml_tracker;
    const DsmlTrieDrafter* dsml_trie = (params.dsml_drafter && params.dsml_drafter->enabled())
        ? params.dsml_drafter.get() : nullptr;
    const int32_t think_end_tok = tokenizer_.think_end_id();
    const bool use_think_budget = (params.think_budget_tokens > 0 && params.started_in_thinking && think_end_tok >= 0);
    bool think_closed = !params.started_in_thinking;
    int think_tok_count = 0;
    Dsv41LoopGuard loop_guard;
    const bool use_loop_guard = params.enable_loop_guard && Dsv41LoopGuard::default_enabled();
    loop_guard.init(use_loop_guard, params.started_in_thinking, think_end_tok);
    bool loop_force_stop = false;
    auto check_think_governor = [&](int32_t& tok) -> bool {
        if (use_loop_guard) {
            const auto act = loop_guard.observe(tok, tokenizer_.decode_token(tok));
            if (act == Dsv41LoopGuard::Action::ForceCloseThink && think_end_tok >= 0 && !think_closed) {
                tok = think_end_tok;
                think_closed = true;
                res.loop_guard_triggered = true;
                return true;
            }
            if (act == Dsv41LoopGuard::Action::ForceStop) {
                loop_force_stop = true;
                res.loop_guard_triggered = true;
                return false;
            }
        }
        if (!use_think_budget || think_closed) return false;
        if (tok == think_end_tok) { think_closed = true; loop_guard.mark_think_closed(); return false; }
        ++think_tok_count;
        if (think_tok_count >= params.think_budget_tokens) {
            const std::string p = tokenizer_.decode_token(tok);
            const bool boundary = (p.find('\n') != std::string::npos || p.find('.') != std::string::npos ||
                                   think_tok_count >= params.think_budget_tokens + 32);
            if (boundary) {
                tok = think_end_tok;
                think_closed = true;
                loop_guard.mark_think_closed();
                return true;
            }
        }
        return false;
    };
    auto observe_dsml_tok = [&](int32_t tk) {
        if (dsml_trie) {
            dsml_trie->observe_piece(dsml_tracker, tokenizer_.decode_token(tk));
        } else {
            const std::string pc = tokenizer_.decode_token(tk);
            if (!pc.empty()) {
                dsml_tracker.tail_text.append(pc);
                if (dsml_tracker.tail_text.size() > 256) dsml_tracker.tail_text.erase(0, dsml_tracker.tail_text.size() - 128);
                if (dsml_tracker.tail_text.find("</｜DSML｜ parameter>") != std::string::npos ||
                    dsml_tracker.tail_text.find("</｜DSML｜ calls>") != std::string::npos) {
                    dsml_tracker.in_param_value = false;
                    dsml_tracker.tail_text.clear();
                } else {
                    const size_t p = dsml_tracker.tail_text.rfind("<｜DSML｜ parameter");
                    if (p != std::string::npos && dsml_tracker.tail_text.find('>', p) != std::string::npos) {
                        dsml_tracker.in_param_value = true;
                        dsml_tracker.tail_text.clear();
                    }
                }
            }
        }
    };
    auto handle_stop_cb = [&](int32_t tk) -> bool {
        if (!params.on_token) return true;
        if (!params.on_token(tk)) {
            if (params.clean_stop && params.clean_stop->load(std::memory_order_acquire)) {
                res.finish_reason = "stop";
            } else {
                res.aborted = true;
                res.finish_reason = "abort";
            }
            return false;
        }
        return true;
    };

    int32_t cur_tok = sample_logits(logits.data(), vocab, params.temperature, params.top_p, params.top_k, rng);
    check_think_governor(cur_tok);
    observe_dsml_tok(cur_tok);
    res.gen_ids.push_back(cur_tok);
    if (!handle_stop_cb(cur_tok)) return res;
    if (is_stop(cur_tok)) { res.finish_reason = "stop"; return res; }

    if (weights_.is_tp() && params.use_dspark && opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
        prefetch_engram_reset(kv_.pos);
        prefetch_engram_append(cur_tok);
    }
    const auto t_dec0 = std::chrono::steady_clock::now();
    std::vector<cudaStream_t> streams(ws_.size());
    for (size_t i = 0; i < ws_.size(); ++i) streams[i] = ws_[i].compute_stream;

    const bool use_spec = params.use_dspark && opts_.enable_dspark && weights_.num_mtp_layers() == 3;
    std::vector<int32_t> drafts;
    std::vector<float> confs;
    std::vector<int32_t> verify_in;

    WorkspaceSymbolMatcher suffix;
    {
        const char* se = std::getenv("NEFON_DSV41_SUFFIX_DRAFT");
        const bool want_sfx = use_spec && weights_.is_tp() && !(se && se[0] == '0');
        suffix.init(prompt_tokens, want_sfx);
    }

    uint64_t prev_vh = 0, prev_lh = 0, prev_cm = 0;
    get_moe_stats(prev_vh, prev_lh, prev_cm);
    uint64_t ac_prev_vh = prev_vh, ac_prev_lh = prev_lh, ac_prev_cm = prev_cm;
    const float saved_conf_th = opts_.dspark_conf_threshold;
    if (const char* ct = std::getenv("NEFON_DSV41_CONF_TH"); ct && ct[0] != '\0') {
        opts_.dspark_conf_threshold = std::clamp(static_cast<float>(std::atof(ct)), 0.05f, 0.99f);
    }
    struct ConfThGuard { float& dst; float val; ~ConfThGuard() { dst = val; } } conf_guard{opts_.dspark_conf_threshold, saved_conf_th};
    const char* gc_env = std::getenv("NEFON_DSV41_GHOST_COLD");
    // 0 = off, 1 = always on, 2 (default auto) = enable only when EMA ungated cold-miss rate >= ghost_min_cold.
    int ghost_mode = weights_.is_tp() ? 2 : 0;
    if (gc_env && gc_env[0] == '0') ghost_mode = 0;
    else if (gc_env && gc_env[0] == '1') ghost_mode = weights_.is_tp() ? 1 : 0;
    double ghost_surv_th = 0.25;
    if (const char* gs = std::getenv("NEFON_DSV41_GHOST_SURV"); gs && gs[0] != '\0') {
        ghost_surv_th = std::clamp(std::atof(gs), 0.01, 0.99);
    }
    double ghost_min_cold = 0.22;
    if (const char* gmc = std::getenv("NEFON_DSV41_GHOST_MIN_COLD"); gmc && gmc[0] != '\0') {
        ghost_min_cold = std::clamp(std::atof(gmc), 0.0, 1.0);
    }
    int ghost_max_exact = 4;
    if (const char* gm = std::getenv("NEFON_DSV41_GHOST_MAX_EXACT"); gm && gm[0] >= '1' && gm[0] <= '8') {
        ghost_max_exact = std::atoi(gm);
    }
    uint64_t gc_prev_vh = prev_vh, gc_prev_lh = prev_lh, gc_prev_cm = prev_cm;
    uint64_t gc_prev_gh = get_ghost_skipped();
    double gc_ema_cold = 0.0;
    while (static_cast<int>(res.gen_ids.size()) < params.max_tokens && kv_.pos < opts_.max_seq_len - 8) {
        if (params.should_yield && params.should_yield->load(std::memory_order_acquire)) {
            res.finish_reason = "yield";
            break;
        }
        const int prom_every = weights_.is_tp() ? 64 : 16;
        const int dst = res.decode_steps;
        const bool early_prom = weights_.is_tp() && (dst == 8 || dst == 20 || dst == 40) && (gc_ema_cold >= 0.14);
        if ((early_prom || (dst > 0 && dst % prom_every == 0)) &&
            std::getenv("NEFON_DSV41_NO_PROMOTE") == nullptr) {
            uint64_t vh = 0, lh = 0, cm = 0;
            get_moe_stats(vh, lh, cm);
            const uint64_t min_cm = weights_.is_tp() ? (early_prom ? 128ULL : 512ULL) : 24ULL;
            if (cm > prev_cm + min_cm) {
                promote_hot_experts(weights_.is_tp() ? (early_prom ? 4 : 2) : 8);
            }
            prev_cm = cm;
        }
        // 100% lossless adaptive VRAM-aware DSpark confidence threshold (opt-in NEFON_DSV41_ADAPT_CONF=1):
        // when cold-miss rate is high, raise threshold to skip speculative tails that thrash DDR4.
        if (use_spec && weights_.is_tp() && res.spec_steps > 0 && (res.spec_steps % 8 == 0)) {
            const char* ac = std::getenv("NEFON_DSV41_ADAPT_CONF");
            if (!(ac && ac[0] == '0')) {
                uint64_t vh = 0, lh = 0, cm = 0;
                get_moe_stats(vh, lh, cm);
                const uint64_t dt = (vh - ac_prev_vh) + (lh - ac_prev_lh) + (cm - ac_prev_cm);
                const uint64_t dc = (cm >= ac_prev_cm) ? (cm - ac_prev_cm) : 0;
                if (dt >= 400) {
                    const double cr = static_cast<double>(dc) / static_cast<double>(dt);
                    if (cr > 0.14) opts_.dspark_conf_threshold = 0.58f;
                    else if (cr > 0.08) opts_.dspark_conf_threshold = 0.48f;
                    else opts_.dspark_conf_threshold = 0.35f;
                }
                ac_prev_vh = vh; ac_prev_lh = lh; ac_prev_cm = cm;
            }
        }
        if (!use_spec) {
            int32_t nxt = 0;
            if (weights_.is_tp() && params.temperature <= 0.0f) {
                forward_trunk(&cur_tok, 1, false, nullptr, -1, false);
                std::vector<int32_t> ag;
                compute_head_argmax_tp4(1, false, ag);
                nxt = ag[0];
            } else {
                forward_trunk(&cur_tok, 1, false, &logits, -1, false);
                nxt = sample_logits(logits.data(), vocab, params.temperature, params.top_p, params.top_k, rng);
            }
            ++res.decode_steps;
            check_think_governor(nxt);
            observe_dsml_tok(nxt);
            res.gen_ids.push_back(nxt);
            if (!handle_stop_cb(nxt)) break;
            if (is_stop(nxt) || loop_force_stop) { res.finish_reason = "stop"; break; }
            cur_tok = nxt;
            continue;
        }

        bool used_suffix = false;
        bool used_dsml_trie = false;
        const int rem_toks = params.max_tokens - static_cast<int>(res.gen_ids.size());
        if (dsml_trie) {
            const int dt_k = dsml_trie->draft(suffix.hist, cur_tok, dsml_tracker, tokenizer_.eos_token_id(),
                                              rem_toks, 7, drafts, confs);
            if (dt_k >= 2 && !drafts.empty()) {
                used_dsml_trie = true;
                if (weights_.is_tp()) {
                    for (int32_t tk : drafts) prefetch_engram_append(tk);
                }
            }
        }
        if (!used_dsml_trie) {
            const int sfx_ml = suffix.draft(cur_tok, tokenizer_.eos_token_id(), rem_toks, drafts, confs,
                                            dsml_tracker.in_param_value);
            if (sfx_ml > 0 && !drafts.empty()) {
                used_suffix = true;
                if (weights_.is_tp()) {
                    for (int32_t tk : drafts) prefetch_engram_append(tk);
                }
            } else {
                dspark_draft(cur_tok, kv_.pos, drafts, confs);
            }
        }
        if (drafts.empty()) {
            const int p0 = kv_.pos;
            forward_trunk(&cur_tok, 1, false, &logits, -1, true);
            dspark_seed(p0, 1, 0);
            ++res.decode_steps;
            int32_t nxt = sample_logits(logits.data(), vocab, params.temperature, params.top_p, params.top_k, rng);
            check_think_governor(nxt);
            observe_dsml_tok(nxt);
            res.gen_ids.push_back(nxt);
            if (!handle_stop_cb(nxt)) break;
            if (is_stop(nxt) || loop_force_stop) { res.finish_reason = "stop"; break; }
            suffix.push(cur_tok);
            suffix.last_hit = 0;
            cur_tok = nxt;
            if (weights_.is_tp()) {
                prefetch_engram_reset(kv_.pos);
                prefetch_engram_append(cur_tok);
            }
            continue;
        }

        const int K = static_cast<int>(drafts.size());
        verify_in.resize(1 + K);
        verify_in[0] = cur_tok;
        for (int i = 0; i < K; ++i) verify_in[1 + i] = drafts[i];

        const int p0 = kv_.pos;
        if (weights_.is_tp()) {
            save_spec_checkpoint_tp4(1 + K);
        } else {
            kv_.save_spec_checkpoint(1 + K, streams, weights_.gpus());
        }
        // Causal Prefix-Certified Ghost-Cold Speculative Gating (100% lossless / KL = 0):
        // Tokens [0..exact_m-1] execute with full exact cold-expert DMA; suffix [exact_m..K] skips
        // suffix-only cold misses and taints dirty_mask. Only tokens strictly < first_dirty are ever accepted.
        int exact_m = 1 + K;
        const bool ghost_active = (ghost_mode == 1) || (ghost_mode == 2 && gc_ema_cold >= ghost_min_cold);
        if (ghost_active && K >= 1 && weights_.host_expert_count() > 0 && static_cast<int>(confs.size()) == K) {
            exact_m = 1; // root t=0 is always certified exact
            double surv = 1.0;
            const int cap_m = std::min(1 + K, ghost_max_exact);
            for (int i = 0; i < K && exact_m < cap_m; ++i) {
                surv *= std::clamp<double>(confs[i], 0.0, 1.0);
                if (surv >= ghost_surv_th) ++exact_m;
                else break;
            }
        }
        struct EpGuard { int& ref; ~EpGuard() { ref = 0; } } ep_guard{verify_exact_prefix_};
        verify_exact_prefix_ = (exact_m < 1 + K) ? exact_m : 0;

        const bool fast_greedy = weights_.is_tp() && (params.temperature <= 0.0f);
        const bool try_gpu_sample = weights_.is_tp() && (params.temperature > 0.0f) && (params.top_k <= 128);
        std::vector<int32_t> argmax_gids;
        if (fast_greedy || try_gpu_sample) {
            forward_trunk(verify_in.data(), 1 + K, /*need_all_logits=*/false, nullptr, -1, /*capture_dspark_taps=*/true);
        } else {
            forward_trunk(verify_in.data(), 1 + K, /*need_all_logits=*/true, &logits, -1, /*capture_dspark_taps=*/true);
        }
        verify_exact_prefix_ = 0;

        int first_dirty = 1 + K;
        if (weights_.is_tp() && !ws_.empty()) {
            uint32_t dm = 0u;
            for (int r = 0; r < static_cast<int>(ws_.size()); ++r) dm |= ws_[r].step_dirty_mask;
            if (dm != 0u) first_dirty = std::max(1, std::min(1 + K, __builtin_ctz(dm)));
            if (ghost_mode == 2) {
                uint64_t vh = 0, lh = 0, cm = 0;
                get_moe_stats(vh, lh, cm);
                const uint64_t gh = get_ghost_skipped();
                const uint64_t dc = (cm >= gc_prev_cm) ? (cm - gc_prev_cm) : 0;
                const uint64_t dgh = (gh >= gc_prev_gh) ? (gh - gc_prev_gh) : 0;
                const uint64_t dt = (vh >= gc_prev_vh ? vh - gc_prev_vh : 0)
                                  + (lh >= gc_prev_lh ? lh - gc_prev_lh : 0) + dc + dgh;
                if (dt > 0) {
                    const double cr = static_cast<double>(dc + dgh) / static_cast<double>(dt);
                    gc_ema_cold = 0.5 * gc_ema_cold + 0.5 * cr;
                }
                gc_prev_vh = vh; gc_prev_lh = lh; gc_prev_cm = cm; gc_prev_gh = gh;
            }
        }
        bool have_gpu_toks = false;
        const int max_chk = std::min(K, first_dirty);
        if (fast_greedy) {
            compute_head_argmax_tp4(first_dirty, true, argmax_gids);
            have_gpu_toks = true;
        } else if (try_gpu_sample) {
            have_gpu_toks = compute_head_sample_tp4(first_dirty, max_chk, params.temperature, params.top_p,
                                                    params.top_k, rng, drafts.data(), K, argmax_gids);
            if (!have_gpu_toks) {
                compute_head_logits_tp4(first_dirty, true, logits);
            }
        }
        ++res.spec_steps;
        res.spec_drafted += K;
        if (used_suffix) ++res.suffix_steps;
        if (used_dsml_trie) ++res.dsml_trie_steps;

        int accepted = 0;
        int32_t next_tok = -1;
        for (int i = 0; i < max_chk; ++i) {
            const int32_t tgt = have_gpu_toks
                ? argmax_gids[i]
                : sample_logits(logits.data() + static_cast<size_t>(i) * vocab, vocab,
                                params.temperature, params.top_p, params.top_k, rng);
            if (tgt == drafts[i]) {
                ++accepted;
            } else {
                next_tok = tgt;
                break;
            }
        }
        if (next_tok < 0) {
            if (first_dirty <= K) {
                // Every token in [0..first_dirty-1] was certified exact and verified drafts[0..first_dirty-1].
                // Never read dirty logits[first_dirty] or keep dirty KV[p0+first_dirty]; promote drafts[first_dirty-1]
                // to next_tok so it becomes the exact root of the next step and KV rolls back to p0 + first_dirty.
                next_tok = drafts[first_dirty - 1];
                accepted = first_dirty - 1;
            } else {
                next_tok = have_gpu_toks
                    ? argmax_gids[K]
                    : sample_logits(logits.data() + static_cast<size_t>(K) * vocab, vocab,
                                    params.temperature, params.top_p, params.top_k, rng);
            }
        }
        if (accepted < K) {
            if (weights_.is_tp()) {
                rollback_spec_checkpoint_tp4(p0 + 1 + accepted);
            } else {
                kv_.rollback_spec_checkpoint(p0 + 1 + accepted, streams, weights_.gpus());
            }
            token_history_.resize(p0 + 1 + accepted);
        }

        if (weights_.is_tp() && !is_stop(next_tok)) {
            prefetch_engram_reset(kv_.pos);
            prefetch_engram_append(next_tok);
        }
        dspark_seed(p0, 1 + accepted, 0);
        res.spec_accepted += accepted;
        if (used_dsml_trie) {
            res.dsml_trie_accepted += accepted;
        } else if (used_suffix) {
            res.suffix_accepted += accepted;
            suffix.last_hit = accepted;
            if (accepted == 0) suffix.cooldown = 2;
        } else {
            suffix.last_hit = 0;
        }
        suffix.push(cur_tok);
        ++res.decode_steps;

        bool stopped = false;
        bool forced_think_close = false;
        for (int i = 0; i < accepted && static_cast<int>(res.gen_ids.size()) < params.max_tokens; ++i) {
            int32_t tk = drafts[i];
            if (check_think_governor(tk)) {
                forced_think_close = true;
                next_tok = tk;
                if (weights_.is_tp()) rollback_spec_checkpoint_tp4(p0 + 1 + i);
                else kv_.rollback_spec_checkpoint(p0 + 1 + i, streams, weights_.gpus());
                token_history_.resize(p0 + 1 + i);
                break;
            }
            suffix.push(tk);
            observe_dsml_tok(tk);
            res.gen_ids.push_back(tk);
            if (!handle_stop_cb(tk)) { stopped = true; break; }
            if (is_stop(tk) || loop_force_stop) { res.finish_reason = "stop"; stopped = true; break; }
        }
        if (stopped) break;
        if (!forced_think_close && static_cast<int>(res.gen_ids.size()) < params.max_tokens) {
            check_think_governor(next_tok);
        }
        if (static_cast<int>(res.gen_ids.size()) < params.max_tokens) {
            observe_dsml_tok(next_tok);
            res.gen_ids.push_back(next_tok);
            if (!handle_stop_cb(next_tok)) break;
            if (is_stop(next_tok) || loop_force_stop) { res.finish_reason = "stop"; break; }
        }
        cur_tok = next_tok;
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    if (use_pcache && cache_imgs_ok && !res.aborted && res.finish_reason != "yield" && kv_.pos >= 64 && kv_.pos > N_prompt) {
        save_prefix_snapshot_tp4(/*include_mid_ckpts=*/false, nullptr, /*pinned=*/false);
    }
    return res;
}

void Dsv41Engine::prefill_for_batch_slot(
    int slot, const std::vector<int32_t>& prompt_tokens, int harness_prefix_tokens,
    std::vector<float>& out_logits, int& out_cached, bool& out_photon
) {
    set_active_slot(slot);
    out_cached = 0;
    out_photon = false;
    if (prompt_tokens.empty()) { reset(); return; }
    const int N_prompt = static_cast<int>(prompt_tokens.size());
    const bool no_imgs = embed_override_map_.empty();
    int min_ov_pos = N_prompt;
    if (!no_imgs) {
        for (const auto& kvp : embed_override_map_) {
            if (kvp.first < min_ov_pos) min_ov_pos = kvp.first;
        }
    }
    const bool use_pcache = weights_.is_tp() &&
        !(std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') &&
        prefix_cache_limit_bytes() > 0 && N_prompt >= 64;
    const bool allow_mm_pcache =
        !(std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE")[0] == '1');
    const bool cache_imgs_ok = no_imgs || allow_mm_pcache;
    int p_hit = 0;
    if (use_pcache && (cache_imgs_ok || min_ov_pos >= 64)) {
        p_hit = try_restore_prefix_tp4(prompt_tokens.data(), N_prompt, &out_logits, cache_imgs_ok ? -1 : min_ov_pos);
    }
    out_cached = p_hit;
    int cur_done = p_hit;
    if (p_hit == 0) reset();
    live_slot_kv_salt_[slot] = slot_mode_salt_[slot];
    if (use_pcache && harness_prefix_tokens >= 256 && harness_prefix_tokens < N_prompt &&
        harness_prefix_tokens <= min_ov_pos && cur_done < harness_prefix_tokens) {
        prefill_prompt(prompt_tokens.data() + cur_done, harness_prefix_tokens - cur_done, out_logits, opts_.enable_photon);
        const bool newly_pinned = save_prefix_snapshot_tp4(true, nullptr, true);
        if (newly_pinned && !opts_.session_file.empty()) {
            (void)save_prefix_ring_disk(opts_.session_file + ".harness", true, 1024ULL << 20);
        }
        cur_done = harness_prefix_tokens;
    }
    if (cur_done < N_prompt) {
        out_photon = prefill_prompt(prompt_tokens.data() + cur_done, N_prompt - cur_done, out_logits, opts_.enable_photon);
    }
    live_img_spans_.clear();
    for (const auto& sp : pending_img_spans_) {
        if (sp.start + sp.len <= kv_.pos) live_img_spans_.push_back(sp);
    }
    live_first_img_pos_ = live_img_spans_.empty() ? -1 : live_img_spans_.front().start;
    if (weights_.is_tp() && cache_imgs_ok && !out_logits.empty()) {
        live_last_logits_ = out_logits;
        live_last_logits_pos_ = N_prompt;
    } else {
        live_last_logits_.clear();
        live_last_logits_pos_ = -1;
    }
    if (use_pcache && cache_imgs_ok && N_prompt >= 64 && p_hit < N_prompt) {
        save_prefix_snapshot_tp4(true, &out_logits, false);
    }
    if (weights_.is_tp() && pf_hist_valid_) {
        warm_cache_from_prefill_tp4(p_hit == 0);
    }
}

void Dsv41Engine::save_slot_prefix_cache(int slot) {
    if (!weights_.is_tp()) return;
    set_active_slot(slot);
    const bool use_pcache =
        !(std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') &&
        prefix_cache_limit_bytes() > 0;
    if (use_pcache && live_first_img_pos_ < 0 && kv_.pos >= 64) {
        save_prefix_snapshot_tp4(false, nullptr, false);
    }
}

} // namespace dsv41
} // namespace hf
