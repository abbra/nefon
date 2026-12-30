#include "dsv41_engine.hpp"
#include "arena_allocator.cuh"
#ifndef HF_CUBLAS_CHECK
#define HF_CUBLAS_CHECK(call) do { cublasStatus_t _st = (call); if (_st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(static_cast<int>(_st))); } while (0)
#endif
#include "kernel_contract.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace hf {
int64_t sample_masked_token(const float* logits, int vocab_size, const uint32_t* mask,
                            float temperature, float top_p, int top_k, uint64_t& rng_state);
} // namespace hf

namespace hf {
namespace dsv41 {

namespace {

__global__ void k_tp4_untangle_o_f16(const half* __restrict__ src, half* __restrict__ dst, int T, int G, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int g = blockIdx.z;
    if (t >= T || g >= G || d >= D) return;
    dst[(static_cast<size_t>(g) * T + t) * D + d] = src[(static_cast<size_t>(t) * G + g) * D + d];
}

__global__ void k_tp4_transpose_slices_f16(const half* __restrict__ src, half* __restrict__ dst, int G, int T, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int g = blockIdx.z;
    if (g >= G || t >= T || d >= D) return;
    dst[(static_cast<size_t>(t) * G + g) * D + d] = src[(static_cast<size_t>(g) * T + t) * D + d];
}

__global__ void k_tp4_hc_collapse(const float* __restrict__ h, const float* __restrict__ pre, float* __restrict__ out, int T, int H, int hc) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float* pt = pre + static_cast<size_t>(t) * hc;
    const float* ht = h + static_cast<size_t>(t) * hc * H + d;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += pt[s] * ht[static_cast<size_t>(s) * H];
    out[static_cast<size_t>(t) * H + d] = acc;
}

__global__ void k_tp4_gather_bf16_row_to_f16(
    const __nv_bfloat16* __restrict__ w1, const int32_t* __restrict__ d_tok, int32_t imm_tok,
    half* __restrict__ out, int rank
) {
    const int32_t tok = d_tok ? *d_tok : imm_tok;
    const int i = threadIdx.x;
    if (i < rank) out[i] = __float2half(__bfloat162float(w1[static_cast<size_t>(tok) * rank + i]));
}

__global__ void k_tp4_dspark_conf_dot(
    const float* __restrict__ xh, const __nv_bfloat16* __restrict__ w1,
    const half* __restrict__ proj, const int32_t* __restrict__ d_tok, int32_t imm_tok,
    int H, int rank, float* __restrict__ out_conf
) {
    const int32_t tok = d_tok ? *d_tok : imm_tok;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) acc += xh[i] * __half2float(proj[i]);
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        acc += __bfloat162float(w1[static_cast<size_t>(tok) * rank + i]) * __half2float(proj[H + i]);
    }
    __shared__ float sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] += sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_conf = 1.0f / (1.0f + expf(-sm[0]));
}

__global__ void k_tp4_add_f32(const float* __restrict__ a, float* b_inout, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b_inout[i] += a[i];
}

__global__ void k_tp4_mask_token_f32(float* logits, const int32_t* d_gid, int vocab_offset, int local_vocab, float fill_val) {
    const int32_t gid = *d_gid;
    const int local_id = gid - vocab_offset;
    if (local_id >= 0 && local_id < local_vocab) logits[local_id] = fill_val;
}

__global__ void k_tp4_fill_iota(int32_t* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

__global__ void k_tp4_pad_rows_f32(float* __restrict__ buf, int M_tot, int M_pad, int row_elems) {
    const int m = M_tot + blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || i >= row_elems) return;
    buf[static_cast<size_t>(m) * row_elems + i] = buf[i];
}

__global__ void k_tp4_pad_rows_f16(half* __restrict__ buf, int M_tot, int M_pad, int row_elems) {
    const int m = M_tot + blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_pad || i >= row_elems) return;
    buf[static_cast<size_t>(m) * row_elems + i] = buf[i];
}

__global__ void k_tp4_gather_bf16_rows_to_f16(
    const __nv_bfloat16* __restrict__ w1, const int32_t* __restrict__ d_toks,
    half* __restrict__ out, int B, int rank
) {
    const int b = blockIdx.x;
    const int i = threadIdx.x;
    if (b >= B || i >= rank) return;
    const int32_t tok = d_toks[b];
    out[static_cast<size_t>(b) * rank + i] = __float2half(__bfloat162float(w1[static_cast<size_t>(tok) * rank + i]));
}

__global__ void k_tp4_dspark_conf_dot_batch(
    const float* __restrict__ xh_all, const __nv_bfloat16* __restrict__ w1,
    const half* __restrict__ proj, const int32_t* __restrict__ d_toks,
    int B, int T_ds, int step_i, int H, int rank, float* __restrict__ out_conf
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int32_t tok = d_toks[b];
    const float* xh = xh_all + static_cast<size_t>(b * T_ds + step_i) * H;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) acc += xh[i] * __half2float(proj[i]);
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        acc += __bfloat162float(w1[static_cast<size_t>(tok) * rank + i]) * __half2float(proj[H + i]);
    }
    __shared__ float sm[256];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) sm[threadIdx.x] += sm[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) out_conf[b] = 1.0f / (1.0f + expf(-sm[0]));
}

__global__ void k_tp4_add_strided_f32(
    const float* __restrict__ ds_logits, float* __restrict__ m_logits,
    int B, int T_ds, int step_i, int lv
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= lv) return;
    m_logits[static_cast<size_t>(b) * lv + d] += ds_logits[static_cast<size_t>(b * T_ds + step_i) * lv + d];
}

static inline int tp4_graph_bucket(int M, int& M_pad) {
    static constexpr int kBuckets[12] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32};
    if (M <= 0 || M > 32) { M_pad = M; return -1; }
    for (int bi = 0; bi < 12; ++bi) {
        if (M <= kBuckets[bi]) { M_pad = kBuckets[bi]; return bi; }
    }
    M_pad = M;
    return -1;
}

__global__ void k_tp4_ring_backup(
    float* const* __restrict__ rings,
    float* const* __restrict__ baks,
    int pos, int n_tokens
) {
    const int i = blockIdx.x;
    const int li = blockIdx.y;
    const int d4 = threadIdx.x;
    if (i >= n_tokens) return;
    const int slot = (pos + i) & 127;
    reinterpret_cast<float4*>(baks[li] + static_cast<size_t>(i) * 512)[d4] =
        reinterpret_cast<const float4*>(rings[li] + static_cast<size_t>(slot) * 512)[d4];
}

__global__ void k_tp4_ring_restore(
    float* const* __restrict__ rings,
    float* const* __restrict__ baks,
    int bak_pos, int n_keep, int n_tot
) {
    const int i = n_keep + blockIdx.x;
    const int li = blockIdx.y;
    const int d4 = threadIdx.x;
    if (i >= n_tot) return;
    const int slot = (bak_pos + i) & 127;
    reinterpret_cast<float4*>(rings[li] + static_cast<size_t>(slot) * 512)[d4] =
        reinterpret_cast<const float4*>(baks[li] + static_cast<size_t>(i) * 512)[d4];
}

} // namespace

void Dsv41Engine::start_tp4_pool() {
    stop_tp4_pool();
    tp_stop_ = false;
    tp_epoch_.store(0, std::memory_order_relaxed);
    int pin_cores[4] = {-1, -1, -1, -1};
#if defined(__linux__)
    {
        const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        const char* env_c = std::getenv("NEFON_DSV41_TP4_CORES");
        if (env_c && (std::strcmp(env_c, "off") == 0 || std::strcmp(env_c, "0") == 0)) {
            // explicitly disabled
        } else if (env_c && env_c[0] != '\0') {
            int parsed[4] = {-1, -1, -1, -1};
            if (std::sscanf(env_c, "%d,%d,%d,%d", &parsed[0], &parsed[1], &parsed[2], &parsed[3]) == 4) {
                for (int r = 0; r < 4; ++r) {
                    if (parsed[r] >= 0 && parsed[r] < ncpu) pin_cores[r] = parsed[r];
                }
            }
        } else if (ncpu >= 16) {
            // Spread 1 TP4 rank thread per CCX physical core (Threadripper 3955WX: 4 CCXs x 4C -> 0,4,8,12)
            pin_cores[0] = 0; pin_cores[1] = 4; pin_cores[2] = 8; pin_cores[3] = 12;
        } else if (ncpu >= 4) {
            const int stride = static_cast<int>(ncpu / 4);
            for (int r = 0; r < 4; ++r) pin_cores[r] = r * stride;
        }
    }
#endif
    for (int r = 0; r < 4; ++r) {
        const int dev = weights_.gpus()[r];
        const int core_id = pin_cores[r];
        tp_threads_[r] = std::thread([this, r, dev, core_id]() {
#if defined(__linux__)
            if (core_id >= 0) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET(core_id, &cs);
                (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
#endif
            HF_CUDA_CHECK(cudaSetDevice(dev));
            uint64_t seen = 0;
            while (true) {
                // Brief spin (~150 us) for sub-microsecond decode dispatch, then sleep on cv
                uint64_t cur = tp_epoch_.load(std::memory_order_acquire);
                for (int sp = 0; sp < 16000 && cur == seen && !tp_stop_; ++sp) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    cur = tp_epoch_.load(std::memory_order_acquire);
                }
                if (cur == seen && !tp_stop_) {
                    std::unique_lock<std::mutex> lk(tp_mu_);
                    tp_sleepers_.fetch_add(1, std::memory_order_seq_cst);
                    tp_cv_.wait(lk, [&] { return tp_stop_ || tp_epoch_.load(std::memory_order_acquire) != seen; });
                    tp_sleepers_.fetch_sub(1, std::memory_order_relaxed);
                    cur = tp_epoch_.load(std::memory_order_acquire);
                }
                if (tp_stop_) break;
                seen = cur;
                try {
                    (*tp_fn_)(r);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[TP4 FATAL] rank %d threw exception: %s\n", r, ex.what());
                    std::fflush(stderr);
                    std::abort();
                } catch (...) {
                    std::fprintf(stderr, "[TP4 FATAL] rank %d threw unknown exception\n", r);
                    std::fflush(stderr);
                    std::abort();
                }
                if (tp_rem_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                    if (tp_main_sleeping_.load(std::memory_order_seq_cst)) {
                        std::lock_guard<std::mutex> lk(tp_mu_);
                        tp_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void Dsv41Engine::stop_tp4_pool() {
    {
        std::lock_guard<std::mutex> lk(tp_mu_);
        tp_stop_ = true;
    }
    tp_cv_.notify_all();
    for (int r = 0; r < 4; ++r) {
        if (tp_threads_[r].joinable()) tp_threads_[r].join();
    }
}

void Dsv41Engine::run_tp4_parallel(const std::function<void(int rank)>& fn) {
    tp_err_ = nullptr;
    tp_fn_ = &fn;
    tp_rem_.store(4, std::memory_order_relaxed);
    tp_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (tp_sleepers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(tp_mu_);
        tp_cv_.notify_all();
    }
    // Brief spin wait on completion for ultra-low decode overhead
    for (int sp = 0; sp < 16000 && tp_rem_.load(std::memory_order_acquire) > 0; ++sp) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    if (tp_rem_.load(std::memory_order_acquire) > 0) {
        std::unique_lock<std::mutex> lk(tp_mu_);
        tp_main_sleeping_.store(true, std::memory_order_seq_cst);
        tp_done_cv_.wait(lk, [&] { return tp_rem_.load(std::memory_order_acquire) == 0; });
        tp_main_sleeping_.store(false, std::memory_order_relaxed);
    }
    tp_fn_ = nullptr;
    if (tp_err_) std::rethrow_exception(tp_err_);
}

void Dsv41Engine::init_tp4() {
    const auto& cfg = weights_.config();
    const auto& gpus = weights_.gpus();
    constexpr int ng = 4;
    const int T_act = std::max(64, opts_.prefill_chunk);
    const int T_attn = std::min(T_act, std::max(64, opts_.attn_tile_t));
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int hpg = cfg.num_attention_heads / cfg.o_groups; // 8 heads per o_group
    const int max_seq = opts_.max_seq_len;

    int gpu_arr[4] = {gpus[0], gpus[1], gpus[2], gpus[3]};
    tp4_comm_.init(gpu_arr, T_act);

    // Power-aware TP4 prefill token split weights (for sharded wq_a/wkv/indexer).
    // Symmetric GPUs keep [25,25,25,25]; severely power-capped GPUs (<65% of max power limit) get weight 0.
    tp4_prefill_w_[0] = tp4_prefill_w_[1] = tp4_prefill_w_[2] = tp4_prefill_w_[3] = 25;
    unsigned int pl_mw[4] = {0, 0, 0, 0};
    bool custom_pw = false;
    if (const char* epw = std::getenv("NEFON_DSV41_TP4_PREFILL_WEIGHTS"); epw && epw[0]) {
        int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (std::sscanf(epw, "%d,%d,%d,%d", &w0, &w1, &w2, &w3) == 4 &&
            w0 >= 0 && w1 >= 0 && w2 >= 0 && w3 >= 0 && (w0 + w1 + w2 + w3) > 0) {
            tp4_prefill_w_[0] = w0; tp4_prefill_w_[1] = w1;
            tp4_prefill_w_[2] = w2; tp4_prefill_w_[3] = w3;
            custom_pw = true;
        }
    }
#if defined(__linux__)
    if (!custom_pw) {
        if (void* nvml = dlopen("libnvidia-ml.so.1", RTLD_LAZY)) {
            using fn_init_t = int (*)();
            using fn_shut_t = int (*)();
            using fn_by_pci_t = int (*)(const char*, void**);
            using fn_pl_t = int (*)(void*, unsigned int*);
            auto f_init = reinterpret_cast<fn_init_t>(dlsym(nvml, "nvmlInit_v2"));
            auto f_shut = reinterpret_cast<fn_shut_t>(dlsym(nvml, "nvmlShutdown"));
            auto f_pci  = reinterpret_cast<fn_by_pci_t>(dlsym(nvml, "nvmlDeviceGetHandleByPciBusId_v2"));
            auto f_pl   = reinterpret_cast<fn_pl_t>(dlsym(nvml, "nvmlDeviceGetEnforcedPowerLimit"));
            if (!f_pl) f_pl = reinterpret_cast<fn_pl_t>(dlsym(nvml, "nvmlDeviceGetPowerManagementLimit"));
            if (f_init && f_shut && f_pci && f_pl && f_init() == 0) {
                unsigned int max_pl = 0;
                for (int r = 0; r < ng; ++r) {
                    char bus[32] = {};
                    void* dev = nullptr;
                    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), gpus[r]) == cudaSuccess &&
                        f_pci(bus, &dev) == 0 && f_pl(dev, &pl_mw[r]) == 0) {
                        max_pl = std::max(max_pl, pl_mw[r]);
                    }
                }
                f_shut();
                if (max_pl > 0) {
                    bool full_p[4] = {};
                    int n_full = 0;
                    for (int r = 0; r < ng; ++r) {
                        full_p[r] = (pl_mw[r] == 0) || (static_cast<uint64_t>(pl_mw[r]) * 100ULL >= static_cast<uint64_t>(max_pl) * 65ULL);
                        if (full_p[r]) ++n_full;
                    }
                    if (n_full > 0 && n_full < ng) {
                        const int base = 100 / n_full;
                        int rem = 100 - base * n_full;
                        int last_full = -1;
                        for (int r = 0; r < ng; ++r) {
                            tp4_prefill_w_[r] = full_p[r] ? base : 0;
                            if (full_p[r]) last_full = r;
                        }
                        if (last_full >= 0) tp4_prefill_w_[last_full] += rem;
                    }
                }
            }
            dlclose(nvml);
        }
    }
#endif
    if (opts_.verbose) {
        std::printf("[Dsv41Engine TP=4] Prefill token weights: [%d,%d,%d,%d] (power caps: %uW,%uW,%uW,%uW%s)\n",
                    tp4_prefill_w_[0], tp4_prefill_w_[1], tp4_prefill_w_[2], tp4_prefill_w_[3],
                    pl_mw[0] / 1000u, pl_mw[1] / 1000u, pl_mw[2] / 1000u, pl_mw[3] / 1000u,
                    custom_pw ? ", custom" : "");
    }

    ws_.resize(ng);
    gb_.resize(ng);

    const int max_cand_blocks = (max_seq + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
    const int cand_stride = (((max_cand_blocks + 31) >> 5) * 4 + 31) & ~31;
    const size_t idx_q_elems = static_cast<size_t>(T_attn) * cfg.index_n_heads * cfg.index_head_dim;
    const size_t idx_w_elems = static_cast<size_t>(T_attn) * cfg.index_n_heads;
    const size_t idx_qr_elems = (static_cast<size_t>(T_attn) * cfg.q_lora_rank + 7) / 2
                              + static_cast<size_t>(T_attn) * cfg.index_n_heads * (kDsv41IkCodeBytes + kDsv41IkScaleBytes) / 4 + 32;
    const size_t idx_scores_elems = static_cast<size_t>(16) * (static_cast<size_t>(max_seq) + max_seq / cfg.candidate_block_size + 512);
    const size_t idx_work_elems = idx_q_elems + idx_w_elems + idx_qr_elems + idx_scores_elems;

    tap_cap_ = (max_batch_slots_ > 1) ? std::min(512, T_act) : std::min(128, T_act);
    head_logits_cap_ = 32;

    const bool fp32_kv = (std::getenv("NEFON_DSV41_FP32_KV") && std::getenv("NEFON_DSV41_FP32_KV")[0] == '1');
    paged_kv_enabled_ = !fp32_kv && !(std::getenv("NEFON_DSV41_PAGED_KV") && std::getenv("NEFON_DSV41_PAGED_KV")[0] == '0');
    paged_kv_num_pages_ = 0;
    if (paged_kv_enabled_) {
        paged_kv_num_pages_ = (max_seq >= 131072) ? 4096 : 2048;
        if (const char* ep = std::getenv("NEFON_DSV41_KV_POOL_PAGES"); ep && ep[0] >= '1' && ep[0] <= '9') {
            paged_kv_num_pages_ = std::clamp(std::atoi(ep), 256, 16384);
        }
        kv_page_mgr_.init(paged_kv_num_pages_, 16); // up to 16 VRAM-pinned preset roots
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) slot_comp_pages_[ks].clear();
    }

    max_batch_slots_ = std::clamp(opts_.max_batch_slots, 1, paged_kv_enabled_ ? kMaxBatchSlots : 4);
    active_slot_ = 0;
    batch_slots_.clear();
    if (max_batch_slots_ > 1) {
        batch_slots_.resize(max_batch_slots_);
    }

    for (int r = 0; r < ng; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[r]));
        ws_[r].init_engine(gpus[r], T_act, opts_.moe_slice_t);
        if (paged_kv_enabled_) {
            tp_kv_pool_[r].init(gpus[r], paged_kv_num_pages_);
            tp_kv_[r].init_for_rank_paged(weights_, max_seq, r, tp_kv_pool_[r]);
            for (int s_idx = 1; s_idx < max_batch_slots_; ++s_idx) {
                batch_slots_[s_idx].tp_kv[r].init_for_rank_paged(weights_, max_seq, r, tp_kv_pool_[r]);
                batch_slots_[s_idx].token_history.reserve(max_seq);
            }
        } else {
            tp_kv_[r].init_for_rank(weights_, max_seq, r);
            for (int s_idx = 1; s_idx < max_batch_slots_; ++s_idx) {
                batch_slots_[s_idx].tp_kv[r].init_for_rank(weights_, max_seq, r);
                batch_slots_[s_idx].token_history.reserve(max_seq);
            }
        }

        auto& b = gb_[r];
        b.device_id = gpus[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;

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
        HF_CUDA_CHECK(cudaMalloc(&b.wo_cat,  static_cast<size_t>(T_attn) * og_r * 4096 * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.wo_parts, static_cast<size_t>(og_r) * T_attn * cfg.o_lora_rank * sizeof(half)));

        HF_CUDA_CHECK(cudaMalloc(&b.q,       static_cast<size_t>(T_attn) * nh_r * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_attn,  static_cast<size_t>(T_attn) * nh_r * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.o_f16,   static_cast<size_t>(T_attn) * og_r * 4096 * sizeof(half)));

        b.idx_work_elems = idx_work_elems;
        HF_CUDA_CHECK(cudaMalloc(&b.idx_work, idx_work_elems * sizeof(float)));
        b.cand_stride = cand_stride;
        HF_CUDA_CHECK(cudaMalloc(&b.cand_mask, static_cast<size_t>(T_act) * cand_stride));
        HF_CUDA_CHECK(cudaMalloc(&b.topk_idx,  static_cast<size_t>(T_act) * cfg.index_topk * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_pos_ids, static_cast<size_t>(max_seq) * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_idx,   static_cast<size_t>(T_act) * cfg.num_experts_per_tok * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_w,     static_cast<size_t>(T_act) * cfg.num_experts_per_tok * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.moe_sc,    static_cast<size_t>(T_act) * cfg.n_routed_experts * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_is_vis,  static_cast<size_t>(T_act) * sizeof(uint8_t)));
        HF_CUDA_CHECK(cudaMemset(b.d_is_vis, 0, static_cast<size_t>(T_act) * sizeof(uint8_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_row_alphas, static_cast<size_t>(T_act) * sizeof(float)));
        HF_CUDA_CHECK(cudaMemset(b.d_row_alphas, 0, static_cast<size_t>(T_act) * sizeof(float)));

        HF_CUDA_CHECK(cudaMalloc(&b.rope_win,  static_cast<size_t>(cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        HF_CUDA_CHECK(cudaMalloc(&b.rope_comp, static_cast<size_t>(cfg.qk_rope_head_dim / 2) * sizeof(float2)));
        launch_dsv41_init_rope_table(b.rope_win,  max_seq, cfg.qk_rope_head_dim, 0, cfg.rope_theta,
                                     cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);
        launch_dsv41_init_rope_table(b.rope_comp, max_seq, cfg.qk_rope_head_dim, cfg.original_max_position_embeddings,
                                     cfg.compress_rope_theta, cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow, s);

        if (r == 0 || r == 1) {
            HF_CUDA_CHECK(cudaMalloc(&b.eg_codes,  static_cast<size_t>(T_attn) * 24 * 256));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_scales, static_cast<size_t>(T_attn) * 24 * 8));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_e16,    static_cast<size_t>(T_attn) * 6144 * sizeof(half)));
            HF_CUDA_CHECK(cudaMalloc(&b.eg_kv,     static_cast<size_t>(T_attn) * 25600 * sizeof(float)));
        }

        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr,   static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.comp_scr16, static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.ckv_tmp,    static_cast<size_t>(T_act) * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.ik_tmp,     static_cast<size_t>(T_act) * cfg.index_head_dim * sizeof(float)));

        HF_CUDA_CHECK(cudaMalloc(&b.d_embed_in, static_cast<size_t>(T_act) * H * sizeof(__nv_bfloat16)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_iota_tok, static_cast<size_t>(T_act) * sizeof(int32_t)));
        k_tp4_fill_iota<<<(T_act + 255) / 256, 256, 0, s>>>(b.d_iota_tok, T_act);

        const int lv = Dsv41Weights::tp_vocab_size(r);
        HF_CUDA_CHECK(cudaMalloc(&b.d_logits_local, static_cast<size_t>(head_logits_cap_) * lv * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_argmax_gid,   static_cast<size_t>(head_logits_cap_) * sizeof(int32_t)));

        HF_CUDA_CHECK(cudaMalloc(&b.d_ragged_meta, sizeof(Dsv41RaggedMeta)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_ragged_keep, kDsv41RaggedMaxSlots * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_tree_kv_save,   static_cast<size_t>(cfg.num_hidden_layers) * 8 * cfg.head_dim * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_tree_comp_x,    static_cast<size_t>(Dsv41KvState::kNumKvSrc) * 8 * H * sizeof(half)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_tree_comp_mask, static_cast<size_t>(Dsv41KvState::kNumKvSrc) * 8 * sizeof(uint32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_tree_pair_pos,  8 * sizeof(int32_t)));
        HF_CUDA_CHECK(cudaMalloc(&b.d_tree_win_rows,  8 * sizeof(int32_t)));
        if (r == 0) {
            HF_CUDA_CHECK(cudaMalloc(&b.d_y_cpu_f32, static_cast<size_t>(32) * H * sizeof(float)));
        }
        if (opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
            const int dsb = std::max(cfg.dspark_block_size, 32);
            const int ds_seed_cap = std::min(128, tap_cap_);
            HF_CUDA_CHECK(cudaMalloc(&b.d_taps,         static_cast<size_t>(tap_cap_) * 3 * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_main_x,    static_cast<size_t>(ds_seed_cap) * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_kv_tmp,    static_cast<size_t>(ds_seed_cap) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_h,         static_cast<size_t>(dsb) * hc * H * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_pre,       static_cast<size_t>(dsb) * hc * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_allkv,     static_cast<size_t>(cfg.sliding_window + dsb) * cfg.head_dim * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_logits,    static_cast<size_t>(dsb) * lv * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_m_logits,  static_cast<size_t>(8) * lv * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_m1_f16,    static_cast<size_t>(8) * cfg.dspark_markov_rank * sizeof(half)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_conf,      static_cast<size_t>(dsb) * sizeof(float)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_noise,     static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
            HF_CUDA_CHECK(cudaMalloc(&b.d_ds_prev_toks, static_cast<size_t>(8) * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                b.d_ds_noise,
                weights_.host_embed_weight() + static_cast<size_t>(cfg.dspark_noise_token_id) * H,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    HF_CUDA_CHECK(cudaHostAlloc(&h_embed_stage_, static_cast<size_t>(T_act) * H * sizeof(__nv_bfloat16), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_is_vis_stage_, static_cast<size_t>(T_act) * sizeof(uint8_t), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_row_alphas_stage_, static_cast<size_t>(T_act) * sizeof(float), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_,  static_cast<size_t>(head_logits_cap_) * sizeof(int32_t), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_dspark_tok_pin_,  32 * sizeof(int32_t), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_dspark_conf_pin_, 32 * sizeof(float),   cudaHostAllocPortable));
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_ragged_meta_pin_[r], sizeof(Dsv41RaggedMeta), cudaHostAllocPortable));
    }
    HF_CUDA_CHECK(cudaHostAlloc(&h_ragged_keep_pin_, kDsv41RaggedMaxSlots * sizeof(int32_t), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_x_cpu_f16_, static_cast<size_t>(32) * H * sizeof(half), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_y_cpu_f32_, static_cast<size_t>(32) * H * sizeof(float), cudaHostAllocPortable));

    // Detect per-GPU effective PCIe DMA rate (MiB/ms) including actual link speed AND link width (e.g. Gen3 x8 vs x16)
    for (int r = 0; r < ng; ++r) {
        tp4_pcie_mib_per_ms_[r] = 19.0;
#if defined(__linux__)
        char bus_id[32] = {};
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), gpus[r]) == cudaSuccess) {
            for (char* p = bus_id; *p; ++p) {
                if (*p >= 'A' && *p <= 'F') *p = static_cast<char>(*p - 'A' + 'a');
            }
            const std::string pdir = std::string("/sys/bus/pci/devices/") + bus_id;
            std::ifstream sf(pdir + "/current_link_speed");
            std::ifstream mf(pdir + "/max_link_speed");
            std::ifstream wf(pdir + "/current_link_width");
            double gts = 0.0, max_gts = 16.0;
            int width = 16;
            sf >> gts;
            mf >> max_gts;
            if (!(wf >> width) || width <= 0) width = 16;
            // If card is idling in PCIe P8 (2.5 or 5.0 GT/s), fall back to max_link_speed
            if (gts < 6.0 && max_gts >= 8.0) gts = max_gts;
            double bw_x16 = 19.0;
            if (gts <= 5.5) bw_x16 = 5.5;
            else if (gts <= 9.0) bw_x16 = 10.8;   // PCIe Gen3 x16
            else if (gts <= 17.0) bw_x16 = 19.0;  // PCIe Gen4 x16
            else bw_x16 = 36.0;                   // PCIe Gen5 x16
            tp4_pcie_mib_per_ms_[r] = bw_x16 * (std::min(width, 16) / 16.0);
        }
#endif
    }
    {
        const char* cc_env = std::getenv("NEFON_DSV41_CPU_COLD");
        const bool want_cpu_cold = !(cc_env && cc_env[0] == '0') && (weights_.host_expert_count() > 0);
        if (want_cpu_cold) {
            int cpu_th = 0;
            if (const char* te = std::getenv("NEFON_DSV41_CPU_THREADS"); te && te[0] >= '0' && te[0] <= '9') {
                cpu_th = std::atoi(te);
            }
            cpu_exl3_pool_.init(cpu_th, /*avoid_tp4_rank_cores=*/true);
            HF_CUDA_CHECK(cudaSetDevice(gpus[0]));
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_x_ready_, cudaEventDisableTiming));
            HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_x_done_,  cudaEventDisableTiming));
            if (opts_.verbose) {
                std::printf("[Dsv41Engine TP=4] Hybrid CPU+GPU Cold-Expert Pool initialized: %d physical cores (PCIe MiB/ms=[%.1f,%.1f,%.1f,%.1f])\n",
                            cpu_exl3_pool_.num_threads(),
                            tp4_pcie_mib_per_ms_[0], tp4_pcie_mib_per_ms_[1],
                            tp4_pcie_mib_per_ms_[2], tp4_pcie_mib_per_ms_[3]);
            }
        }
    }
    for (int ei = 0; ei < 2; ++ei) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_eg_codes_pin_[ei],  static_cast<size_t>(kMaxEgPrefetch) * 24 * 256, cudaHostAllocPortable));
        HF_CUDA_CHECK(cudaHostAlloc(&h_eg_scales_pin_[ei], static_cast<size_t>(kMaxEgPrefetch) * 24 * 8,   cudaHostAllocPortable));
    }

    // Dynamic LRU per GPU sized by each rank's own largest expert slice (handles asymmetric TP4 shards cleanly)
    size_t rank_slot_b[4] = {};
    int rank_cap[4] = {};
    int min_cap = 1 << 30;
    size_t free_arr[4] = {};
    for (int r = 0; r < ng; ++r) {
        size_t rs = 0;
        for (int li = 0; li < cfg.num_hidden_layers; ++li) {
            rs = std::max(rs, weights_.tp_layer(r, li).expert_layout.total_bytes);
        }
        rank_slot_b[r] = rs;
        HF_CUDA_CHECK(cudaSetDevice(gpus[r]));
        size_t fb = 0, tb = 0;
        HF_CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
        free_arr[r] = fb;
        size_t budget = (fb > opts_.lru_safety_margin_bytes) ? (fb - opts_.lru_safety_margin_bytes) : 0;
        rank_cap[r] = (rs > 0) ? static_cast<int>(budget / rs) : 0;
        min_cap = std::min(min_cap, rank_cap[r]);
    }
    const bool allow_ephem = !(std::getenv("NEFON_DSV41_NO_EPHEM_CACHE") && std::getenv("NEFON_DSV41_NO_EPHEM_CACHE")[0] == '1');
    for (int r = 0; r < ng; ++r) {
        const size_t max_slot_b = rank_slot_b[r];
        const int base_cap = rank_cap[r];
        HF_CUDA_CHECK(cudaSetDevice(gpus[r]));
        ws_[r].init_lru(static_cast<size_t>(base_cap) * max_slot_b, max_slot_b);
        int ephem_added = 0;
        if (allow_ephem && base_cap >= 16) {
            auto& b = gb_[r];
            auto add_tail = [&](void* base_p, size_t total_b, size_t keep_b) {
                if (base_p && total_b > keep_b + max_slot_b) {
                    ephem_added += ws_[r].lru.add_ephemeral_region(gpus[r], static_cast<uint8_t*>(base_p) + keep_b, total_b - keep_b);
                }
            };
            add_tail(b.h,                 static_cast<size_t>(T_act) * hc * H * sizeof(float), 4ULL << 20);
            add_tail(ws_[r].exl3_scratch, ws_[r].exl3_scratch_bytes,                           36ULL << 20);
            add_tail(b.x_f32,             static_cast<size_t>(T_act) * H * sizeof(float),      4ULL << 20);
            add_tail(b.y_f32,             static_cast<size_t>(T_act) * H * sizeof(float),      4ULL << 20);
            add_tail(b.x_f16,             static_cast<size_t>(T_act) * H * sizeof(half),       4ULL << 20);
            add_tail(b.d_embed_in,        static_cast<size_t>(T_act) * H * sizeof(__nv_bfloat16), 4ULL << 20);
            add_tail(b.qr,                static_cast<size_t>(T_act) * cfg.q_lora_rank * sizeof(float), 1ULL << 20);
            add_tail(b.comp_scr,          static_cast<size_t>(T_act + 2) * 2 * cfg.head_dim * sizeof(float), 1ULL << 20);
            add_tail(b.topk_idx,          static_cast<size_t>(T_act) * cfg.index_topk * sizeof(int32_t), 1ULL << 20);
        }
        ws_[r].init_dev_moe();
        tp_graphs_[r] = std::make_unique<Tp4RankGraphs>();
        if (opts_.verbose) {
            std::printf("[Dsv41Engine TP=4] GPU %d: free_after_init=%.1f MiB -> Dynamic LRU=%d base + %d ephemeral = %d slots (%.1f MiB, %.2f MiB/slot)\n",
                        gpus[r], free_arr[r] / (1024.0 * 1024.0), ws_[r].lru.base_capacity, ephem_added, ws_[r].lru.total_capacity,
                        (ws_[r].lru.total_capacity * max_slot_b) / (1024.0 * 1024.0), max_slot_b / (1024.0 * 1024.0));
        }
    }
    if (opts_.verbose) {
        const int tot_cap = (!ws_.empty() && ws_[0].lru.total_capacity > 0) ? ws_[0].lru.total_capacity : min_cap;
        std::printf("[Dsv41Engine TP=4] Initialized across 4 GPUs: static_experts=%zu, host_cold=%zu, dynamic_lru=%d/rank (base=%d)\n",
                    weights_.vram_expert_count(), weights_.host_expert_count(), tot_cap, min_cap);
    }

    for (int r = 0; r < ng; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(gpus[r]));
        const int nl = static_cast<int>(tp_kv_[r].layer_ring_kv.size());
        HF_CUDA_CHECK(cudaMalloc(&d_ring_ptrs_[r], static_cast<size_t>(nl) * sizeof(float*)));
        HF_CUDA_CHECK(cudaMalloc(&d_bak_ptrs_[r],  static_cast<size_t>(nl) * sizeof(float*)));
        HF_CUDA_CHECK(cudaMemcpy(d_ring_ptrs_[r], tp_kv_[r].layer_ring_kv.data(), static_cast<size_t>(nl) * sizeof(float*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_bak_ptrs_[r],  tp_kv_[r].bak_layer_rings.data(), static_cast<size_t>(nl) * sizeof(float*), cudaMemcpyHostToDevice));
        for (int s_idx = 1; s_idx < max_batch_slots_; ++s_idx) {
            auto& bs = batch_slots_[s_idx];
            HF_CUDA_CHECK(cudaMalloc(&bs.d_ring_ptrs[r], static_cast<size_t>(nl) * sizeof(float*)));
            HF_CUDA_CHECK(cudaMalloc(&bs.d_bak_ptrs[r],  static_cast<size_t>(nl) * sizeof(float*)));
            HF_CUDA_CHECK(cudaMemcpy(bs.d_ring_ptrs[r], bs.tp_kv[r].layer_ring_kv.data(), static_cast<size_t>(nl) * sizeof(float*), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(bs.d_bak_ptrs[r],  bs.tp_kv[r].bak_layer_rings.data(), static_cast<size_t>(nl) * sizeof(float*), cudaMemcpyHostToDevice));
        }
    }
    if (opts_.verbose && paged_kv_enabled_) {
        std::printf("[Dsv41Engine TP=4] Paged FP4 KV Pool enabled: %d pages x 256 comp-pos (%.1f MiB/GPU), max_batch_slots=%d, max_pinned_roots=%d\n",
                    paged_kv_num_pages_, tp_kv_pool_[0].total_vram_bytes() / (1024.0 * 1024.0),
                    max_batch_slots_, kv_page_mgr_.max_pinned_roots());
    } else if (opts_.verbose && max_batch_slots_ > 1) {
        std::printf("[Dsv41Engine TP=4] Continuous batching enabled: max_batch_slots=%d (max_seq=%d/slot)\n",
                    max_batch_slots_, max_seq);
    }

    sync_dev_moe_tables_tp4();
    start_tp4_pool();
}

namespace {
inline void mix_row_hash(const uint8_t* ptr, size_t nbytes, uint64_t& h_lo, uint64_t& h_hi) {
    size_t off = 0;
    while (off + 8 <= nbytes) {
        uint64_t w;
        std::memcpy(&w, ptr + off, 8);
        h_lo ^= w;
        h_lo *= 0x100000001B3ULL;
        h_hi ^= (w ^ (w >> 33)) * 0xFF51AFD7ED558CCDULL;
        h_hi *= 0x9E3779B97F4A7C15ULL;
        off += 8;
    }
    for (; off < nbytes; ++off) {
        h_lo ^= ptr[off];
        h_lo *= 0x100000001B3ULL;
        h_hi ^= static_cast<uint64_t>(ptr[off]) + 0x9E3779B97F4A7C15ULL;
        h_hi *= 0xC4CEB9FE1A85EC53ULL;
    }
}

template <typename SpanVec>
int dsv41_img_spans_match_limit(const SpanVec& a, const SpanVec& b, int lim) {
    size_t ia = 0, ib = 0;
    auto has_a = [&]() { return ia < a.size() && a[ia].start < lim; };
    auto has_b = [&]() { return ib < b.size() && b[ib].start < lim; };
    while (has_a() || has_b()) {
        if (has_a() && has_b() && a[ia].start == b[ib].start) {
            const int ea = a[ia].start + a[ia].len;
            const int eb = b[ib].start + b[ib].len;
            if (a[ia] == b[ib] && ea <= lim && eb <= lim) {
                ++ia;
                ++ib;
                continue;
            }
            return a[ia].start;
        }
        if (has_a() && (!has_b() || a[ia].start < b[ib].start)) return a[ia].start;
        return b[ib].start;
    }
    return lim;
}
} // namespace

void Dsv41Engine::set_embed_overrides(std::vector<int> positions, std::vector<__nv_bfloat16> rows_bf16) {
    const int H = weights_.config().hidden_size;
    embed_override_map_.clear();
    pending_img_spans_.clear();
    embed_override_buf_ = std::move(rows_bf16);
    if (embed_override_buf_.size() != positions.size() * static_cast<size_t>(H)) {
        embed_override_buf_.clear();
        throw std::invalid_argument("set_embed_overrides: rows_bf16 size mismatch");
    }
    if (positions.empty()) return;
    embed_override_map_.reserve(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        embed_override_map_[positions[i]] = embed_override_buf_.data() + i * static_cast<size_t>(H);
    }
    std::sort(positions.begin(), positions.end());
    positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(__nv_bfloat16);
    size_t i = 0;
    while (i < positions.size()) {
        const int start = positions[i];
        size_t j = i + 1;
        while (j < positions.size() && positions[j] == positions[j - 1] + 1) ++j;
        const int len = static_cast<int>(j - i);
        uint64_t h_lo = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(start);
        uint64_t h_hi = 0x84222325CBF29CE4ULL ^ (static_cast<uint64_t>(len) << 32);
        for (size_t k = i; k < j; ++k) {
            const auto* ptr = reinterpret_cast<const uint8_t*>(embed_override_map_.at(positions[k]));
            mix_row_hash(ptr, row_bytes, h_lo, h_hi);
        }
        pending_img_spans_.push_back(ImgOverrideSpan{start, len, h_lo, h_hi});
        i = j;
    }
}

void Dsv41Engine::clear_embed_overrides() {
    embed_override_map_.clear();
    embed_override_buf_.clear();
    pending_img_spans_.clear();
}

void Dsv41Engine::clear_prefix_cache() {
    prefix_cache_.clear();
    active_mid_ckpts_.clear();
    live_last_logits_.clear();
    live_last_logits_pos_ = -1;
    live_first_img_pos_ = -1;
    live_img_spans_.clear();
    prefix_cache_bytes_ = 0;
}

size_t Dsv41Engine::prefix_cache_limit_bytes() const {
    if (std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') return 0;
    if (const char* e = std::getenv("NEFON_DSV41_PREFIX_CACHE_MIB"); e && e[0] >= '0' && e[0] <= '9') {
        return static_cast<size_t>(std::strtoull(e, nullptr, 10)) << 20;
    }
    return opts_.prefix_cache_bytes;
}

static size_t dsv41_max_pinned_prefixes() {
    size_t v = 8;
    if (const char* e = std::getenv("NEFON_DSV41_MAX_PINNED_PREFIXES"); e && e[0] >= '0' && e[0] <= '9') {
        v = static_cast<size_t>(std::strtoull(e, nullptr, 10));
    }
    return v;
}

void Dsv41Engine::capture_mid_ckpt_tp4(int pos) {
    capture_mid_ckpt_slot_tp4(active_slot_, pos);
}

void Dsv41Engine::capture_mid_ckpt_slot_tp4(int slot, int pos) {
    if (!weights_.is_tp() || pos <= 0 || (pos & 1) != 0) return;
    if (std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') return;
    if (prefix_cache_limit_bytes() == 0) return;
    const auto& cfg = weights_.config();
    const int n_layers = std::min(21, cfg.num_hidden_layers);
    const size_t ring_elems = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim;
    auto& kv0 = (slot == active_slot_) ? tp_kv_[0] : batch_slots_[slot].tp_kv[0];
    auto& vec = (slot == active_slot_) ? active_mid_ckpts_ : batch_slots_[slot].active_mid_ckpts;
    if (!vec.empty() && vec.back().pos == pos) return;
    PrefixRingCkpt ck;
    ck.pos = pos;
    ck.rings21.resize(static_cast<size_t>(n_layers) * ring_elems);
    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
    auto s = ws_[0].compute_stream;
    for (int li = 0; li < n_layers; ++li) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            ck.rings21.data() + static_cast<size_t>(li) * ring_elems,
            kv0.layer_ring_kv[li], ring_elems * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
    vec.push_back(std::move(ck));
}


namespace {
template <typename SpanVec>
std::vector<PagedImgSpan> to_paged_img_spans(const SpanVec& in) {
    std::vector<PagedImgSpan> out;
    out.reserve(in.size());
    for (const auto& s : in) out.push_back({s.start, s.len, s.hash_lo, s.hash_hi});
    return out;
}
} // namespace

void Dsv41Engine::sync_slot_page_table_tp4(int slot, int ks) {
    if (!paged_kv_enabled_) return;
    const auto& pages = slot_pages_cref(slot, ks);
    if (pages.empty()) return;
    for (int r = 0; r < 4; ++r) {
        auto& kv = (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
        auto& cb = kv.comp[ks];
        if (!cb.d_page_table) continue;
        const int n = std::min(static_cast<int>(pages.size()), cb.page_table_cap);
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
        HF_CUDA_CHECK(cudaMemcpyAsync(cb.d_page_table, pages.data(),
                                      static_cast<size_t>(n) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, ws_[r].compute_stream));
    }
}

void Dsv41Engine::clear_slot_pages_tp4(int slot) {
    if (!paged_kv_enabled_) return;
    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        kv_page_mgr_.release_pages(slot_pages_ref(slot, ks));
    }
}

void Dsv41Engine::prepare_slot_pages_for_write_tp4(int slot, int ks, int old_clen, int new_clen) {
    if (!paged_kv_enabled_ || new_clen <= old_clen) return;
    auto& pages = slot_pages_ref(slot, ks);
    const size_t prev_sz = pages.size();
    std::vector<PagedCowCopy> cows;
    if (!kv_page_mgr_.ensure_writable(pages, old_clen, new_clen, cows)) {
        for (int s = 0; s < max_batch_slots_; ++s) {
            if (s == slot || s == active_slot_) continue;
            bool has_pages = false;
            for (int k = 0; k < Dsv41KvState::kNumKvSrc; ++k) {
                if (!slot_pages_cref(s, k).empty()) has_pages = true;
            }
            if (has_pages) {
                clear_slot_pages_tp4(s);
                batch_slots_[s].pos = 0;
                batch_slots_[s].dspark_pos = 0;
                batch_slots_[s].token_history.clear();
                for (int r = 0; r < 4; ++r) {
                    batch_slots_[s].tp_kv[r].pos = 0;
                    batch_slots_[s].tp_kv[r].dspark_pos = 0;
                    for (int k = 0; k < Dsv41KvState::kNumKvSrc; ++k) {
                        batch_slots_[s].tp_kv[r].comp[k].clen = 0;
                        batch_slots_[s].tp_kv[r].comp[k].has_half = false;
                    }
                }
                cows.clear();
                if (kv_page_mgr_.ensure_writable(pages, old_clen, new_clen, cows)) break;
            }
        }
        if (static_cast<int>(pages.size()) * Dsv41PagedKvPool::kPageSize < new_clen) {
            throw std::runtime_error("Dsv41Engine: Paged FP4 KV pool exhausted (increase NEFON_DSV41_KV_POOL_PAGES)");
        }
    }
    if (!cows.empty()) {
        run_tp4_parallel([&](int r) {
            auto s = ws_[r].compute_stream;
            for (const auto& c : cows) {
                tp_kv_pool_[r].copy_page_partial_d2d(c.dst_page, c.src_page, c.n_entries, s);
            }
        });
    }
    if (!cows.empty() || pages.size() != prev_sz) {
        sync_slot_page_table_tp4(slot, ks);
    }
}

void Dsv41Engine::publish_slot_radix_tp4(int slot, bool pin_root) {
    if (!paged_kv_enabled_) return;
    const auto& hist = (slot == active_slot_) ? token_history_ : batch_slots_[slot].token_history;
    const int pos = (slot == active_slot_) ? kv_.pos : batch_slots_[slot].pos;
    if (pos < Dsv41PagedKvPool::kPageSize || static_cast<int>(hist.size()) < pos) return;
    const auto& spans_in = (slot == active_slot_) ? live_img_spans_ : batch_slots_[slot].live_img_spans;
    auto pspans = to_paged_img_spans(spans_in);
    const auto& kv0 = (slot == active_slot_) ? tp_kv_[0] : batch_slots_[slot].tp_kv[0];
    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        const auto& cb = kv0.comp[ks];
        if (cb.causal_offset != 0 || cb.clen < Dsv41PagedKvPool::kPageSize) continue;
        const uint64_t msalt = slot_mode_salt_[slot];
        bool mut = kv_page_mgr_.publish_full_pages(
            ks, slot_pages_ref(slot, ks), cb.clen, hist.data(), pos, cb.ratio, pspans, pin_root, msalt);
        if (mut) sync_slot_page_table_tp4(slot, ks);
    }
}

bool Dsv41Engine::fork_slot_cow_tp4(int src_slot, int dst_slot) {
    if (!paged_kv_enabled_ || src_slot == dst_slot || src_slot < 0 || dst_slot < 0 ||
        src_slot >= max_batch_slots_ || dst_slot >= max_batch_slots_) return false;
    const auto& cfg = weights_.config();
    const int nl = cfg.num_hidden_layers;
    const size_t ring_bytes = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(float);

    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        kv_page_mgr_.fork_pages(slot_pages_cref(src_slot, ks), slot_pages_ref(dst_slot, ks));
        sync_slot_page_table_tp4(dst_slot, ks);
    }

    run_tp4_parallel([&](int r) {
        auto& skv = (src_slot == active_slot_) ? tp_kv_[r] : batch_slots_[src_slot].tp_kv[r];
        auto& dkv = (dst_slot == active_slot_) ? tp_kv_[r] : batch_slots_[dst_slot].tp_kv[r];
        auto s = ws_[r].compute_stream;
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            dkv.comp[ks].clen = skv.comp[ks].clen;
            dkv.comp[ks].mirror_clen = 0;
            dkv.comp[ks].causal_offset = skv.comp[ks].causal_offset;
            dkv.comp[ks].has_half = skv.comp[ks].has_half;
            if (dkv.comp[ks].ratio > 1 && dkv.comp[ks].has_half && dkv.comp[ks].half_kvc && skv.comp[ks].half_kvc) {
                HF_CUDA_CHECK(cudaMemcpyAsync(dkv.comp[ks].half_kvc, skv.comp[ks].half_kvc, static_cast<size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(dkv.comp[ks].half_sc,  skv.comp[ks].half_sc,  static_cast<size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToDevice, s));
            }
        }
        for (int li = 0; li < nl; ++li) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dkv.layer_ring_kv[li], skv.layer_ring_kv[li], ring_bytes, cudaMemcpyDeviceToDevice, s));
        }
        if (opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
            for (int b = 0; b < 3; ++b) {
                if (dkv.dspark_ring_kv[b] && skv.dspark_ring_kv[b]) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(dkv.dspark_ring_kv[b], skv.dspark_ring_kv[b], ring_bytes, cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        dkv.pos = skv.pos;
        dkv.dspark_pos = skv.dspark_pos;
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    });

    auto& shist = (src_slot == active_slot_) ? token_history_ : batch_slots_[src_slot].token_history;
    auto& dhist = (dst_slot == active_slot_) ? token_history_ : batch_slots_[dst_slot].token_history;
    const int spos = (src_slot == active_slot_) ? kv_.pos : batch_slots_[src_slot].pos;
    const int sdp  = (src_slot == active_slot_) ? kv_.dspark_pos : batch_slots_[src_slot].dspark_pos;
    const auto& sspan = (src_slot == active_slot_) ? live_img_spans_ : batch_slots_[src_slot].live_img_spans;
    const int sfimg = (src_slot == active_slot_) ? live_first_img_pos_ : batch_slots_[src_slot].live_first_img_pos;

    dhist.assign(shist.begin(), shist.begin() + std::min(static_cast<size_t>(spos), shist.size()));
    if (dst_slot == active_slot_) {
        kv_.pos = spos;
        kv_.dspark_pos = sdp;
        live_img_spans_ = sspan;
        live_first_img_pos_ = sfimg;
        live_last_logits_.clear();
        live_last_logits_pos_ = -1;
        active_mid_ckpts_.clear();
    } else {
        batch_slots_[dst_slot].pos = spos;
        batch_slots_[dst_slot].dspark_pos = sdp;
        batch_slots_[dst_slot].live_img_spans = sspan;
        batch_slots_[dst_slot].live_first_img_pos = sfimg;
        batch_slots_[dst_slot].live_last_logits.clear();
        batch_slots_[dst_slot].live_last_logits_pos = -1;
        batch_slots_[dst_slot].active_mid_ckpts.clear();
    }
    return true;
}

bool Dsv41Engine::save_prefix_snapshot_tp4(bool include_mid_ckpts, const std::vector<float>* exact_logits, bool pinned) {
    if (!weights_.is_tp() || kv_.pos <= 0 || !tp_kv_[0].comp[0].use_fp4) return false;
    const size_t limit = prefix_cache_limit_bytes();
    if (limit == 0) return false;
    if (static_cast<int>(token_history_.size()) < kv_.pos) return false;
    std::vector<ImgOverrideSpan> cur_spans;
    for (const auto& sp : live_img_spans_) {
        if (sp.start < kv_.pos) {
            if (sp.start + sp.len > kv_.pos) return false;
            cur_spans.push_back(sp);
        }
    }
    if (pinned && !cur_spans.empty()) return false;
    if (!cur_spans.empty() && std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE") &&
        std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE")[0] == '1') return false;

    const size_t max_pin = dsv41_max_pinned_prefixes();
    auto trim_pinned = [&](size_t keep_idx) {
        while (prefix_cache_pinned() > max_pin) {
            size_t oldest = static_cast<size_t>(-1);
            for (size_t i = 0; i < prefix_cache_.size(); ++i) {
                if (i == keep_idx || !prefix_cache_[i].pinned) continue;
                if (oldest == static_cast<size_t>(-1) || prefix_cache_[i].last_use < prefix_cache_[oldest].last_use) oldest = i;
            }
            if (oldest == static_cast<size_t>(-1)) break;
            prefix_cache_[oldest].pinned = false;
        }
    };

    for (size_t i = 0; i < prefix_cache_.size(); ++i) {
        auto& existing = prefix_cache_[i];
        if (existing.pos == kv_.pos &&
            existing.mode_salt == slot_mode_salt_[active_slot_] &&
            existing.img_spans == cur_spans &&
            std::memcmp(existing.tokens.data(), token_history_.data(), static_cast<size_t>(kv_.pos) * sizeof(int32_t)) == 0) {
            existing.last_use = ++prefix_clock_;
            bool newly_pinned = false;
            if (pinned && max_pin > 0 && !existing.pinned) {
                existing.pinned = true;
                newly_pinned = true;
                trim_pinned(i);
            }
            if (exact_logits && !exact_logits->empty() && existing.last_logits.empty()) {
                existing.last_logits = *exact_logits;
                prefix_cache_bytes_ += existing.last_logits.size() * sizeof(float);
            }
            return newly_pinned;
        }
    }

    const auto& cfg = weights_.config();
    const int nl = cfg.num_hidden_layers;
    const size_t ring_elems = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim;

    HostPrefixSnapshot snap;
    snap.pos = kv_.pos;
    snap.dspark_pos = tp_kv_[0].dspark_pos;
    snap.has_full_rings = true;
    snap.tokens.assign(token_history_.begin(), token_history_.begin() + kv_.pos);
    snap.img_spans = std::move(cur_spans);

    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
    auto s = ws_[0].compute_stream;
    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
        const auto& cb = tp_kv_[0].comp[ks];
        snap.clen[ks] = cb.clen;
        snap.causal_offset[ks] = cb.causal_offset;
        snap.has_half[ks] = cb.has_half;
        if (cb.clen > 0) {
            snap.ckv_codes[ks].resize(static_cast<size_t>(cb.clen) * kDsv41CkvCodeBytes);
            snap.ckv_scales[ks].resize(static_cast<size_t>(cb.clen) * kDsv41CkvScaleBytes);
            snap.ik_codes[ks].resize(static_cast<size_t>(cb.clen) * kDsv41IkCodeBytes);
            snap.ik_scales[ks].resize(static_cast<size_t>(cb.clen) * kDsv41IkScaleBytes);
            if (cb.paged) {
                const auto& pages = slot_pages_cref(active_slot_, ks);
                constexpr int kPS = Dsv41PagedKvPool::kPageSize;
                for (int off = 0, pi = 0; off < cb.clen && pi < static_cast<int>(pages.size()); off += kPS, ++pi) {
                    const int n = std::min(kPS, cb.clen - off);
                    tp_kv_pool_[0].copy_page_to_host(
                        pages[pi], n,
                        snap.ckv_codes[ks].data()  + static_cast<size_t>(off) * kDsv41CkvCodeBytes,
                        snap.ckv_scales[ks].data() + static_cast<size_t>(off) * kDsv41CkvScaleBytes,
                        snap.ik_codes[ks].data()   + static_cast<size_t>(off) * kDsv41IkCodeBytes,
                        snap.ik_scales[ks].data()  + static_cast<size_t>(off) * kDsv41IkScaleBytes,
                        s);
                }
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(snap.ckv_codes[ks].data(),  cb.ckv_codes,  snap.ckv_codes[ks].size(),  cudaMemcpyDeviceToHost, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(snap.ckv_scales[ks].data(), cb.ckv_scales, snap.ckv_scales[ks].size(), cudaMemcpyDeviceToHost, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(snap.ik_codes[ks].data(),   cb.ik_codes,   snap.ik_codes[ks].size(),   cudaMemcpyDeviceToHost, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(snap.ik_scales[ks].data(),  cb.ik_scales,  snap.ik_scales[ks].size(),  cudaMemcpyDeviceToHost, s));
            }
        }
        if (cb.ratio > 1 && cb.has_half && cb.half_kvc && cb.half_sc) {
            snap.half_kvc[ks].resize(cfg.head_dim);
            snap.half_sc[ks].resize(cfg.head_dim);
            HF_CUDA_CHECK(cudaMemcpyAsync(snap.half_kvc[ks].data(), cb.half_kvc, static_cast<size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaMemcpyAsync(snap.half_sc[ks].data(),  cb.half_sc,  static_cast<size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
    }
    snap.full_rings.resize(static_cast<size_t>(nl) * ring_elems);
    for (int li = 0; li < nl; ++li) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            snap.full_rings.data() + static_cast<size_t>(li) * ring_elems,
            tp_kv_[0].layer_ring_kv[li], ring_elems * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    if (opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
        snap.dspark_rings.resize(3 * ring_elems);
        for (int b = 0; b < 3; ++b) {
            if (tp_kv_[0].dspark_ring_kv[b]) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    snap.dspark_rings.data() + static_cast<size_t>(b) * ring_elems,
                    tp_kv_[0].dspark_ring_kv[b], ring_elems * sizeof(float), cudaMemcpyDeviceToHost, s));
            }
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(s));
    if (exact_logits && !exact_logits->empty()) snap.last_logits = *exact_logits;
    if (include_mid_ckpts && !active_mid_ckpts_.empty()) {
        for (const auto& ck : active_mid_ckpts_) {
            if (ck.pos > 0 && ck.pos < snap.pos) snap.mid_ckpts.push_back(ck);
        }
    }
    snap.mode_salt = slot_mode_salt_[active_slot_];
    snap.pinned = pinned && (max_pin > 0);
    snap.last_use = ++prefix_clock_;

    const size_t sb = snap.total_bytes();
    if (sb > limit) return false;
    while (!prefix_cache_.empty() && prefix_cache_bytes_ + sb > limit) {
        size_t victim = static_cast<size_t>(-1);
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            if (prefix_cache_[i].pinned) continue;
            if (victim == static_cast<size_t>(-1) || prefix_cache_[i].last_use < prefix_cache_[victim].last_use) victim = i;
        }
        if (victim == static_cast<size_t>(-1)) {
            victim = 0;
            for (size_t i = 1; i < prefix_cache_.size(); ++i) {
                if (prefix_cache_[i].last_use < prefix_cache_[victim].last_use) victim = i;
            }
        }
        prefix_cache_bytes_ -= prefix_cache_[victim].total_bytes();
        prefix_cache_.erase(prefix_cache_.begin() + static_cast<ptrdiff_t>(victim));
    }
    const bool is_pin = snap.pinned;
    prefix_cache_bytes_ += sb;
    prefix_cache_.push_back(std::move(snap));
    if (is_pin) {
        trim_pinned(prefix_cache_.size() - 1);
        if (opts_.verbose) {
            std::printf("[Dsv41Engine] Pinned harness prefix snapshot pos=%d (%.1f MiB, pinned=%zu/%zu, total=%zu / %.1f MiB)\n",
                        kv_.pos, sb / (1024.0 * 1024.0), prefix_cache_pinned(), max_pin,
                        prefix_cache_.size(), prefix_cache_bytes_ / (1024.0 * 1024.0));
            std::fflush(stdout);
        }
    }
    if (paged_kv_enabled_) {
        publish_slot_radix_tp4(active_slot_, is_pin);
    }
    return is_pin;
}

int Dsv41Engine::try_restore_prefix_tp4(const int32_t* tokens, int N, std::vector<float>* out_exact_logits, int max_hit_pos) {
    if (!weights_.is_tp() || N <= 0 || !tp_kv_[0].comp[0].use_fp4) return 0;
    const int cap_n = (max_hit_pos >= 0) ? std::min(N, max_hit_pos) : N;
    if (cap_n < 64) return 0;

    const bool allow_mm = !(std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE") &&
                            std::getenv("NEFON_DSV41_NO_MM_PREFIX_CACHE")[0] == '1');
    const bool live_clean = live_img_spans_.empty() || live_img_spans_.front().start >= kv_.pos;
    const bool live_imgs_ok = live_clean
        ? (pending_img_spans_.empty() || pending_img_spans_.front().start >= kv_.pos)
        : (allow_mm && dsv41_img_spans_match_limit(live_img_spans_, pending_img_spans_, kv_.pos) == kv_.pos);
    const uint64_t cur_salt = slot_mode_salt_[active_slot_];
    if (live_slot_kv_salt_[active_slot_] == cur_salt && live_imgs_ok && kv_.pos >= 64 && kv_.pos <= cap_n && kv_.pos <= static_cast<int>(token_history_.size()) &&
        std::memcmp(token_history_.data(), tokens, static_cast<size_t>(kv_.pos) * sizeof(int32_t)) == 0) {
        if (kv_.pos < N) {
            flush_engram_prefetch();
            live_last_logits_.clear();
            live_last_logits_pos_ = -1;
            return kv_.pos;
        }
        if (kv_.pos == N && cap_n == N && out_exact_logits && live_last_logits_pos_ == N && !live_last_logits_.empty()) {
            flush_engram_prefetch();
            *out_exact_logits = live_last_logits_;
            return N;
        }
    }

    int best_idx = -1;
    int best_ckpt = -1;
    int best_pos = 0;
    for (size_t i = 0; i < prefix_cache_.size(); ++i) {
        const auto& sn = prefix_cache_[i];
        if (sn.mode_salt != cur_salt) continue;
        const int lim = std::min(sn.pos, cap_n);
        if (lim <= best_pos) continue;
        int lcp = 0;
        while (lcp < lim && sn.tokens[lcp] == tokens[lcp]) ++lcp;
        lcp = dsv41_img_spans_match_limit(sn.img_spans, pending_img_spans_, lcp);
        if (lcp == sn.pos && sn.has_full_rings) {
            if (sn.pos < N && sn.pos > best_pos) {
                best_idx = static_cast<int>(i);
                best_ckpt = -1;
                best_pos = sn.pos;
            } else if (sn.pos == N && out_exact_logits && !sn.last_logits.empty() && sn.pos > best_pos) {
                best_idx = static_cast<int>(i);
                best_ckpt = -1;
                best_pos = sn.pos;
            }
        }
        for (size_t ci = 0; ci < sn.mid_ckpts.size(); ++ci) {
            const int cp = sn.mid_ckpts[ci].pos;
            if (cp > best_pos && cp <= lcp && (N - cp) >= 2561 && (cp & 1) == 0) {
                best_idx = static_cast<int>(i);
                best_ckpt = static_cast<int>(ci);
                best_pos = cp;
            }
        }
    }
    int cow_slot = -1;
    int cow_pos = 0;
    if (paged_kv_enabled_ && max_batch_slots_ > 1) {
        for (int sl = 0; sl < max_batch_slots_; ++sl) {
            if (sl == active_slot_) continue;
            const auto& bs = batch_slots_[sl];
            if (live_slot_kv_salt_[sl] != cur_salt) continue;
            if (bs.pos < 64 || bs.pos > cap_n || bs.pos > static_cast<int>(bs.token_history.size())) continue;
            if (bs.pos < cow_pos) continue;
            if (bs.pos == N && !(out_exact_logits && bs.live_last_logits_pos == N && !bs.live_last_logits.empty())) continue;
            const bool sclean = bs.live_img_spans.empty() || bs.live_img_spans.front().start >= bs.pos;
            const bool simgs_ok = sclean
                ? (pending_img_spans_.empty() || pending_img_spans_.front().start >= bs.pos)
                : (allow_mm && dsv41_img_spans_match_limit(bs.live_img_spans, pending_img_spans_, bs.pos) == bs.pos);
            if (!simgs_ok) continue;
            if (std::memcmp(bs.token_history.data(), tokens, static_cast<size_t>(bs.pos) * sizeof(int32_t)) == 0) {
                cow_slot = sl;
                cow_pos = bs.pos;
            }
        }
    }
    if (cow_slot >= 0 && cow_pos >= best_pos && cow_pos > 0) {
        flush_engram_prefetch();
        if (fork_slot_cow_tp4(cow_slot, active_slot_)) {
            if (cow_pos == N && out_exact_logits && batch_slots_[cow_slot].live_last_logits_pos == N &&
                !batch_slots_[cow_slot].live_last_logits.empty()) {
                *out_exact_logits = batch_slots_[cow_slot].live_last_logits;
                live_last_logits_ = batch_slots_[cow_slot].live_last_logits;
                live_last_logits_pos_ = N;
            }
            return cow_pos;
        }
    }

    if (best_idx < 0 || best_pos <= 0) return 0;

    auto& sn = prefix_cache_[best_idx];
    sn.last_use = ++prefix_clock_;
    const auto& cfg = weights_.config();
    const int nl = cfg.num_hidden_layers;
    const size_t ring_elems = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim;
    const bool is_full = (best_ckpt < 0);

    flush_engram_prefetch();

    struct PageUpload { int logical_idx; int phys_page; int n_entries; };
    std::vector<PageUpload> uploads[Dsv41KvState::kNumKvSrc];
    if (paged_kv_enabled_) {
        clear_slot_pages_tp4(active_slot_);
        auto sn_spans = to_paged_img_spans(sn.img_spans);
        constexpr int kPS = Dsv41PagedKvPool::kPageSize;
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            const auto& cb0 = tp_kv_[0].comp[ks];
            const int target_clen = is_full ? sn.clen[ks] : (best_pos / cb0.ratio);
            const int target_coff = is_full ? sn.causal_offset[ks] : 0;
            auto& pages = slot_pages_ref(active_slot_, ks);
            const int n_pages = (target_clen + kPS - 1) / kPS;
            const int full_pages = target_clen / kPS;
            pages.reserve(static_cast<size_t>(n_pages));
            int32_t parent = -1;
            bool chain_ok = (target_coff == 0);
            for (int pi = 0; pi < n_pages; ++pi) {
                const int n_ent = std::min(kPS, target_clen - pi * kPS);
                int32_t hit = -1;
                if (chain_ok && pi < full_pages) {
                    const int tok_start = pi * kPS * cb0.ratio;
                    const int tok_end   = tok_start + kPS * cb0.ratio;
                    if (tok_end <= static_cast<int>(sn.tokens.size())) {
                        uint64_t lo = 0, hi = 0;
                        Dsv41RadixPageManager::compute_block_hash(ks, parent, sn.tokens.data(), tok_start, tok_end, sn_spans, lo, hi, cur_salt);
                        hit = kv_page_mgr_.lookup_radix_page(ks, parent, lo, hi);
                    }
                }
                if (hit >= 0) {
                    kv_page_mgr_.retain_page(hit);
                    pages.push_back(hit);
                    parent = hit;
                } else {
                    chain_ok = false;
                    int32_t p = kv_page_mgr_.alloc_page();
                    if (p < 0) {
                        clear_slot_pages_tp4(active_slot_);
                        return 0;
                    }
                    pages.push_back(p);
                    uploads[ks].push_back({pi, p, n_ent});
                }
            }
            sync_slot_page_table_tp4(active_slot_, ks);
        }
    }

    run_tp4_parallel([&](int r) {
        auto& kv = tp_kv_[r];
        auto s = ws_[r].compute_stream;
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            auto& cb = kv.comp[ks];
            const int target_clen = is_full ? sn.clen[ks] : (best_pos / cb.ratio);
            cb.clen = target_clen;
            cb.mirror_clen = 0;
            cb.causal_offset = is_full ? sn.causal_offset[ks] : 0;
            cb.has_half = is_full ? sn.has_half[ks] : false;
            if (target_clen > 0) {
                if (cb.paged) {
                    constexpr int kPS = Dsv41PagedKvPool::kPageSize;
                    for (const auto& up : uploads[ks]) {
                        const int off = up.logical_idx * kPS;
                        tp_kv_pool_[r].copy_page_from_host(
                            up.phys_page, up.n_entries,
                            sn.ckv_codes[ks].data()  + static_cast<size_t>(off) * kDsv41CkvCodeBytes,
                            sn.ckv_scales[ks].data() + static_cast<size_t>(off) * kDsv41CkvScaleBytes,
                            sn.ik_codes[ks].data()   + static_cast<size_t>(off) * kDsv41IkCodeBytes,
                            sn.ik_scales[ks].data()  + static_cast<size_t>(off) * kDsv41IkScaleBytes,
                            s);
                        if (cb.ik_bmin && cb.ik_bmax) {
                            launch_dsv41_update_quest_minmax(
                                cb.ik_codes, cb.ik_scales, off, off + up.n_entries,
                                cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s, cb.d_page_table);
                        }
                    }
                } else {
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.ckv_codes,  sn.ckv_codes[ks].data(),  static_cast<size_t>(target_clen) * kDsv41CkvCodeBytes,  cudaMemcpyHostToDevice, s));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.ckv_scales, sn.ckv_scales[ks].data(), static_cast<size_t>(target_clen) * kDsv41CkvScaleBytes, cudaMemcpyHostToDevice, s));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.ik_codes,   sn.ik_codes[ks].data(),   static_cast<size_t>(target_clen) * kDsv41IkCodeBytes,   cudaMemcpyHostToDevice, s));
                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.ik_scales,  sn.ik_scales[ks].data(),  static_cast<size_t>(target_clen) * kDsv41IkScaleBytes,  cudaMemcpyHostToDevice, s));
                    if (cb.ik_bmin && cb.ik_bmax) {
                        launch_dsv41_update_quest_minmax(cb.ik_codes, cb.ik_scales, 0, target_clen,
                                                         cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s);
                    }
                }
            }
            if (is_full && cb.ratio > 1 && cb.has_half && cb.half_kvc && cb.half_sc) {
                HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, sn.half_kvc[ks].data(), static_cast<size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyHostToDevice, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc,  sn.half_sc[ks].data(),  static_cast<size_t>(cfg.head_dim) * sizeof(float), cudaMemcpyHostToDevice, s));
            }
        }
        if (is_full) {
            for (int li = 0; li < nl; ++li) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    kv.layer_ring_kv[li], sn.full_rings.data() + static_cast<size_t>(li) * ring_elems,
                    ring_elems * sizeof(float), cudaMemcpyHostToDevice, s));
            }
            if (opts_.enable_dspark && weights_.num_mtp_layers() == 3 && !sn.dspark_rings.empty()) {
                for (int b = 0; b < 3; ++b) {
                    if (kv.dspark_ring_kv[b]) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(
                            kv.dspark_ring_kv[b], sn.dspark_rings.data() + static_cast<size_t>(b) * ring_elems,
                            ring_elems * sizeof(float), cudaMemcpyHostToDevice, s));
                    }
                }
            }
            kv.dspark_pos = sn.dspark_pos;
        } else {
            const auto& ck = sn.mid_ckpts[best_ckpt];
            const int n21 = std::min(21, nl);
            for (int li = 0; li < n21; ++li) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    kv.layer_ring_kv[li], ck.rings21.data() + static_cast<size_t>(li) * ring_elems,
                    ring_elems * sizeof(float), cudaMemcpyHostToDevice, s));
            }
            for (int li = n21; li < nl; ++li) {
                HF_CUDA_CHECK(cudaMemsetAsync(kv.layer_ring_kv[li], 0, ring_elems * sizeof(float), s));
            }
            kv.dspark_pos = 0;
        }
        kv.pos = best_pos;
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    });

    kv_.pos = best_pos;
    kv_.dspark_pos = is_full ? sn.dspark_pos : 0;
    token_history_.assign(tokens, tokens + best_pos);
    active_mid_ckpts_.clear();
    for (const auto& ck : sn.mid_ckpts) {
        if (ck.pos <= best_pos) active_mid_ckpts_.push_back(ck);
    }
    std::fill(last_topk_cnt_per_gpu_.begin(), last_topk_cnt_per_gpu_.end(), 0);
    last_have_cand_ = false;
    live_last_logits_.clear();
    live_last_logits_pos_ = -1;
    live_img_spans_.clear();
    for (const auto& sp : sn.img_spans) {
        if (sp.start + sp.len <= best_pos) live_img_spans_.push_back(sp);
    }
    live_first_img_pos_ = live_img_spans_.empty() ? -1 : live_img_spans_.front().start;
    if (is_full && best_pos == N && out_exact_logits && !sn.last_logits.empty()) {
        *out_exact_logits = sn.last_logits;
    }
    if (paged_kv_enabled_) {
        publish_slot_radix_tp4(active_slot_, sn.pinned);
    }
    return best_pos;
}

namespace {
constexpr uint64_t kDsv41DiskMagic = 0x4E46445634315031ULL;    // "NFDV41P1"
constexpr uint64_t kDsv41DiskEndMagic = 0x315031345644464EULL;
constexpr uint32_t kDsv41DiskVersion = 2u;
struct Dsv41DiskPrefixHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t vocab_size;
    uint32_t num_entries;
    uint64_t model_hash;
    uint64_t sidecar_hash;
};

uint32_t crc32_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const auto tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) c = tbl[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

struct DiskFileLock {
    int fd = -1;
    DiskFileLock(const std::string& base_path, bool exclusive) {
#if defined(__linux__)
        const std::string lock_path = base_path + ".lock";
        fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd >= 0) {
            (void)::flock(fd, exclusive ? LOCK_EX : LOCK_SH);
        }
#else
        (void)base_path; (void)exclusive;
#endif
    }
    ~DiskFileLock() {
#if defined(__linux__)
        if (fd >= 0) {
            (void)::flock(fd, LOCK_UN);
            ::close(fd);
        }
#endif
    }
    DiskFileLock(const DiskFileLock&) = delete;
    DiskFileLock& operator=(const DiskFileLock&) = delete;
};
} // namespace

uint64_t Dsv41Engine::sidecar_fingerprint() const {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    auto mix_file = [&](const char* tag, const std::string& p) {
        mix_bytes(tag, std::strlen(tag));
        mix_bytes(p.data(), p.size());
        if (!p.empty()) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(p, ec);
            if (!ec) { uint64_t v = static_cast<uint64_t>(sz); mix_bytes(&v, sizeof(v)); }
            const auto mt = std::filesystem::last_write_time(p, ec);
            if (!ec) {
                int64_t ns = static_cast<int64_t>(mt.time_since_epoch().count());
                mix_bytes(&ns, sizeof(ns));
            }
        }
    };
    mix_file("core:", core_sidecar_.loaded ? core_sidecar_.path : std::string());
    std::string vis_p = vision_overlay_path_;
    if (vis_p.empty()) {
        if (const char* ev = std::getenv("NEFON_DSV41_VISION_OVERLAY"); ev && ev[0] != '\0') vis_p = ev;
    }
    mix_file("vis:", vis_p);
    return h;
}

bool Dsv41Engine::save_prefix_ring_disk(const std::string& path, bool pinned_only, size_t max_bytes) const {
    if (!initialized_ || !weights_.is_tp() || path.empty() || prefix_cache_.empty()) return false;
    if (max_bytes == 0) {
        size_t mib = 4096;
        if (const char* e = std::getenv("NEFON_DSV41_SESSION_DISK_MIB"); e && e[0] >= '0' && e[0] <= '9') {
            mib = static_cast<size_t>(std::strtoull(e, nullptr, 10));
        }
        max_bytes = mib << 20;
    }
    if (max_bytes == 0) return false;
    try {
        const uint64_t default_salt = compute_mode_salt(sidecar_epoch_, 0.0f);
        std::vector<size_t> order;
        order.reserve(prefix_cache_.size());
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            if (pinned_only && !prefix_cache_[i].pinned) continue;
            if (!prefix_cache_[i].img_spans.empty()) continue;
            if (prefix_cache_[i].mode_salt != default_salt) continue;
            order.push_back(i);
        }
        if (order.empty()) return false;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (prefix_cache_[a].pinned != prefix_cache_[b].pinned) return prefix_cache_[a].pinned > prefix_cache_[b].pinned;
            return prefix_cache_[a].last_use > prefix_cache_[b].last_use;
        });
        std::vector<size_t> keep;
        size_t total_b = sizeof(Dsv41DiskPrefixHeader) + sizeof(uint64_t) * 2;
        size_t n_pin = 0;
        for (size_t idx : order) {
            const size_t sb = prefix_cache_[idx].total_bytes() + 256;
            if (!keep.empty() && total_b + sb > max_bytes) continue;
            keep.push_back(idx);
            total_b += sb;
            if (prefix_cache_[idx].pinned) ++n_pin;
        }
        if (keep.empty()) return false;

        std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        DiskFileLock flk(path, true);
        const std::string tmp = path + ".tmp";
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        uint32_t crc = 0u;
        auto wr = [&](const void* ptr, size_t n) {
            if (n > 0) {
                os.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(n));
                crc = crc32_update(crc, ptr, n);
            }
        };
        const auto& cfg = weights_.config();
        const uint64_t sc_hash = sidecar_fingerprint();
        Dsv41DiskPrefixHeader hdr{
            kDsv41DiskMagic, kDsv41DiskVersion,
            static_cast<uint32_t>(cfg.num_hidden_layers),
            static_cast<uint32_t>(cfg.hidden_size),
            static_cast<uint32_t>(cfg.head_dim),
            static_cast<uint32_t>(cfg.sliding_window),
            static_cast<uint32_t>(cfg.vocab_size),
            static_cast<uint32_t>(keep.size()),
            model_hash_,
            sc_hash
        };
        wr(&hdr, sizeof(hdr));
        for (size_t idx : keep) {
            const auto& sn = prefix_cache_[idx];
            const uint32_t pos = static_cast<uint32_t>(sn.pos);
            const uint32_t dsp = static_cast<uint32_t>(sn.dspark_pos);
            uint32_t flags = 0;
            if (sn.has_full_rings) flags |= 1u;
            if (sn.pinned) flags |= 2u;
            if (!sn.dspark_rings.empty()) flags |= 4u;
            if (!sn.last_logits.empty()) flags |= 8u;
            const uint32_t n_mid = static_cast<uint32_t>(sn.mid_ckpts.size());
            wr(&pos, sizeof(pos));
            wr(&dsp, sizeof(dsp));
            wr(&flags, sizeof(flags));
            wr(&n_mid, sizeof(n_mid));
            wr(&sn.last_use, sizeof(sn.last_use));
            wr(sn.tokens.data(), static_cast<size_t>(pos) * sizeof(int32_t));
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                const uint32_t cl = static_cast<uint32_t>(sn.clen[ks]);
                const uint32_t co = static_cast<uint32_t>(sn.causal_offset[ks]);
                const uint32_t hh = sn.has_half[ks] ? 1u : 0u;
                wr(&cl, sizeof(cl));
                wr(&co, sizeof(co));
                wr(&hh, sizeof(hh));
                if (cl > 0) {
                    wr(sn.ckv_codes[ks].data(), sn.ckv_codes[ks].size());
                    wr(sn.ckv_scales[ks].data(), sn.ckv_scales[ks].size());
                    wr(sn.ik_codes[ks].data(), sn.ik_codes[ks].size());
                    wr(sn.ik_scales[ks].data(), sn.ik_scales[ks].size());
                }
                if (hh) {
                    const uint32_t has_hbuf = (!sn.half_kvc[ks].empty() && !sn.half_sc[ks].empty()) ? 1u : 0u;
                    wr(&has_hbuf, sizeof(has_hbuf));
                    if (has_hbuf) {
                        wr(sn.half_kvc[ks].data(), sn.half_kvc[ks].size() * sizeof(float));
                        wr(sn.half_sc[ks].data(), sn.half_sc[ks].size() * sizeof(float));
                    }
                }
            }
            if (flags & 1u) wr(sn.full_rings.data(), sn.full_rings.size() * sizeof(float));
            if (flags & 4u) wr(sn.dspark_rings.data(), sn.dspark_rings.size() * sizeof(float));
            if (flags & 8u) {
                const uint32_t nlgt = static_cast<uint32_t>(sn.last_logits.size());
                wr(&nlgt, sizeof(nlgt));
                wr(sn.last_logits.data(), sn.last_logits.size() * sizeof(float));
            }
            for (const auto& ck : sn.mid_ckpts) {
                const uint32_t cp = static_cast<uint32_t>(ck.pos);
                wr(&cp, sizeof(cp));
                wr(ck.rings21.data(), ck.rings21.size() * sizeof(float));
            }
        }
        const uint32_t trailer_crc = crc;
        const uint32_t trailer_pad = 0u;
        const uint64_t endm = kDsv41DiskEndMagic;
        os.write(reinterpret_cast<const char*>(&trailer_crc), sizeof(trailer_crc));
        os.write(reinterpret_cast<const char*>(&trailer_pad), sizeof(trailer_pad));
        os.write(reinterpret_cast<const char*>(&endm), sizeof(endm));
        os.flush();
        if (!os.good()) {
            os.close();
            std::filesystem::remove(tmp);
            return false;
        }
        os.close();
        std::filesystem::rename(tmp, path);
        if (opts_.verbose) {
            std::printf("[Dsv41Engine] Saved prefix cache v2 to %s (%zu entries, %zu pinned, %.1f MiB, crc32=%08x)\n",
                        path.c_str(), keep.size(), n_pin, total_b / (1024.0 * 1024.0), trailer_crc);
            std::fflush(stdout);
        }
        return true;
    } catch (...) {
        return false;
    }
}

size_t Dsv41Engine::load_prefix_ring_disk(const std::string& path) {
    if (!initialized_ || !weights_.is_tp() || path.empty()) return 0;
    const size_t limit = prefix_cache_limit_bytes();
    if (limit == 0) return 0;
    try {
        DiskFileLock flk(path, false);
        std::ifstream is(path, std::ios::binary);
        if (!is) return 0;
        uint32_t crc = 0u;
        auto rd = [&](void* ptr, size_t n) -> bool {
            if (n == 0) return true;
            if (!is.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(n))) return false;
            crc = crc32_update(crc, ptr, n);
            return true;
        };
        Dsv41DiskPrefixHeader hdr{};
        if (!rd(&hdr, sizeof(hdr))) return 0;
        const auto& cfg = weights_.config();
        const uint64_t expected_sc_hash = sidecar_fingerprint();
        if (hdr.magic != kDsv41DiskMagic || hdr.version != kDsv41DiskVersion ||
            hdr.num_layers != static_cast<uint32_t>(cfg.num_hidden_layers) ||
            hdr.hidden_size != static_cast<uint32_t>(cfg.hidden_size) ||
            hdr.head_dim != static_cast<uint32_t>(cfg.head_dim) ||
            hdr.sliding_window != static_cast<uint32_t>(cfg.sliding_window) ||
            hdr.vocab_size != static_cast<uint32_t>(cfg.vocab_size) ||
            hdr.model_hash != model_hash_ || hdr.sidecar_hash != expected_sc_hash ||
            hdr.num_entries > 4096u) {
            if (opts_.verbose) {
                std::printf("[Dsv41Engine] Ignoring stale/incompatible prefix cache %s (ver=%u, sc_match=%d)\n",
                            path.c_str(), hdr.version, (hdr.sidecar_hash == expected_sc_hash) ? 1 : 0);
            }
            return 0;
        }
        const uint64_t default_salt = compute_mode_salt(sidecar_epoch_, 0.0f);
        const size_t ring_elems = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim;
        const size_t n21 = static_cast<size_t>(std::min(21, cfg.num_hidden_layers));
        std::vector<HostPrefixSnapshot> parsed;
        parsed.reserve(hdr.num_entries);
        for (uint32_t ei = 0; ei < hdr.num_entries; ++ei) {
            uint32_t pos = 0, dsp = 0, flags = 0, n_mid = 0;
            uint64_t lu = 0;
            if (!rd(&pos, sizeof(pos)) || !rd(&dsp, sizeof(dsp)) || !rd(&flags, sizeof(flags)) ||
                !rd(&n_mid, sizeof(n_mid)) || !rd(&lu, sizeof(lu))) return 0;
            if (pos == 0 || pos > static_cast<uint32_t>(opts_.max_seq_len) || n_mid > 2048u) return 0;
            HostPrefixSnapshot sn;
            sn.pos = static_cast<int>(pos);
            sn.mode_salt = default_salt;
            sn.dspark_pos = static_cast<int>(dsp);
            sn.has_full_rings = (flags & 1u) != 0u;
            sn.pinned = (flags & 2u) != 0u;
            sn.last_use = lu;
            sn.tokens.resize(pos);
            if (!rd(sn.tokens.data(), static_cast<size_t>(pos) * sizeof(int32_t))) return 0;
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                uint32_t cl = 0, co = 0, hh = 0;
                if (!rd(&cl, sizeof(cl)) || !rd(&co, sizeof(co)) || !rd(&hh, sizeof(hh))) return 0;
                if (cl > pos) return 0;
                sn.clen[ks] = static_cast<int>(cl);
                sn.causal_offset[ks] = static_cast<int>(co);
                sn.has_half[ks] = (hh != 0u);
                if (cl > 0) {
                    sn.ckv_codes[ks].resize(static_cast<size_t>(cl) * kDsv41CkvCodeBytes);
                    sn.ckv_scales[ks].resize(static_cast<size_t>(cl) * kDsv41CkvScaleBytes);
                    sn.ik_codes[ks].resize(static_cast<size_t>(cl) * kDsv41IkCodeBytes);
                    sn.ik_scales[ks].resize(static_cast<size_t>(cl) * kDsv41IkScaleBytes);
                    if (!rd(sn.ckv_codes[ks].data(), sn.ckv_codes[ks].size()) ||
                        !rd(sn.ckv_scales[ks].data(), sn.ckv_scales[ks].size()) ||
                        !rd(sn.ik_codes[ks].data(), sn.ik_codes[ks].size()) ||
                        !rd(sn.ik_scales[ks].data(), sn.ik_scales[ks].size())) return 0;
                }
                if (hh) {
                    uint32_t has_hbuf = 0;
                    if (!rd(&has_hbuf, sizeof(has_hbuf))) return 0;
                    if (has_hbuf) {
                        sn.half_kvc[ks].resize(cfg.head_dim);
                        sn.half_sc[ks].resize(cfg.head_dim);
                        if (!rd(sn.half_kvc[ks].data(), sn.half_kvc[ks].size() * sizeof(float)) ||
                            !rd(sn.half_sc[ks].data(), sn.half_sc[ks].size() * sizeof(float))) return 0;
                    }
                }
            }
            if (flags & 1u) {
                sn.full_rings.resize(static_cast<size_t>(cfg.num_hidden_layers) * ring_elems);
                if (!rd(sn.full_rings.data(), sn.full_rings.size() * sizeof(float))) return 0;
            }
            if (flags & 4u) {
                sn.dspark_rings.resize(3 * ring_elems);
                if (!rd(sn.dspark_rings.data(), sn.dspark_rings.size() * sizeof(float))) return 0;
            }
            if (flags & 8u) {
                uint32_t nlgt = 0;
                if (!rd(&nlgt, sizeof(nlgt)) || nlgt != static_cast<uint32_t>(cfg.vocab_size)) return 0;
                sn.last_logits.resize(nlgt);
                if (!rd(sn.last_logits.data(), sn.last_logits.size() * sizeof(float))) return 0;
            }
            sn.mid_ckpts.resize(n_mid);
            for (uint32_t ci = 0; ci < n_mid; ++ci) {
                uint32_t cp = 0;
                if (!rd(&cp, sizeof(cp)) || cp == 0 || cp >= pos) return 0;
                sn.mid_ckpts[ci].pos = static_cast<int>(cp);
                sn.mid_ckpts[ci].rings21.resize(n21 * ring_elems);
                if (!rd(sn.mid_ckpts[ci].rings21.data(), sn.mid_ckpts[ci].rings21.size() * sizeof(float))) return 0;
            }
            parsed.push_back(std::move(sn));
        }
        const uint32_t computed_crc = crc;
        uint32_t stored_crc = 0u, stored_pad = 0u;
        uint64_t endm = 0;
        if (!is.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc)) ||
            !is.read(reinterpret_cast<char*>(&stored_pad), sizeof(stored_pad)) ||
            !is.read(reinterpret_cast<char*>(&endm), sizeof(endm)) ||
            endm != kDsv41DiskEndMagic || stored_crc != computed_crc) {
            if (opts_.verbose) {
                std::printf("[Dsv41Engine] Corrupt prefix cache %s (crc got=%08x exp=%08x); ignoring\n",
                            path.c_str(), computed_crc, stored_crc);
            }
            return 0;
        }

        size_t loaded = 0, loaded_pin = 0, added_b = 0;
        for (auto& sn : parsed) {
            bool dup = false;
            for (auto& ex : prefix_cache_) {
                if (ex.pos == sn.pos && std::memcmp(ex.tokens.data(), sn.tokens.data(), static_cast<size_t>(sn.pos) * sizeof(int32_t)) == 0) {
                    if (sn.pinned) ex.pinned = true;
                    if (ex.last_logits.empty() && !sn.last_logits.empty()) {
                        prefix_cache_bytes_ += sn.last_logits.size() * sizeof(float);
                        ex.last_logits = std::move(sn.last_logits);
                    }
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const size_t sb = sn.total_bytes();
            if (prefix_cache_bytes_ + sb > limit) continue;
            if (sn.last_use > prefix_clock_) prefix_clock_ = sn.last_use;
            if (sn.pinned) ++loaded_pin;
            prefix_cache_bytes_ += sb;
            added_b += sb;
            prefix_cache_.push_back(std::move(sn));
            ++loaded;
        }
        if (opts_.verbose && loaded > 0) {
            std::printf("[Dsv41Engine] Loaded prefix cache from %s (%zu entries, %zu pinned, %.1f MiB)\n",
                        path.c_str(), loaded, loaded_pin, added_b / (1024.0 * 1024.0));
            std::fflush(stdout);
        }
        return loaded;
    } catch (...) {
        return 0;
    }
}

void Dsv41Engine::release_tp4() {
    clear_prefix_cache();
    clear_embed_overrides();
    flush_engram_prefetch();
    invalidate_tp4_graphs();
    for (int r = 0; r < 4; ++r) tp_graphs_[r].reset();
    stop_tp4_pool();
    cpu_exl3_pool_.shutdown();
    const auto& gpus = weights_.gpus();
    for (int r = 0; r < static_cast<int>(gb_.size()); ++r) {
        HF_CUDA_CHECK(cudaSetDevice(gb_[r].device_id));
        auto& b = gb_[r];
        if (b.d_embed_in)     { cudaFree(b.d_embed_in); b.d_embed_in = nullptr; }
        if (b.d_is_vis)       { cudaFree(b.d_is_vis);   b.d_is_vis = nullptr; }
        if (b.d_row_alphas)   { cudaFree(b.d_row_alphas); b.d_row_alphas = nullptr; }
        if (b.d_iota_tok)     { cudaFree(b.d_iota_tok); b.d_iota_tok = nullptr; }
        if (b.d_logits_local) { cudaFree(b.d_logits_local); b.d_logits_local = nullptr; }
        if (b.d_argmax_gid)   { cudaFree(b.d_argmax_gid); b.d_argmax_gid = nullptr; }
        if (b.d_taps)         { cudaFree(b.d_taps); b.d_taps = nullptr; }
        if (b.d_ds_main_x)    { cudaFree(b.d_ds_main_x); b.d_ds_main_x = nullptr; }
        if (b.d_ds_kv_tmp)    { cudaFree(b.d_ds_kv_tmp); b.d_ds_kv_tmp = nullptr; }
        if (b.d_ds_h)         { cudaFree(b.d_ds_h); b.d_ds_h = nullptr; }
        if (b.d_ds_pre)       { cudaFree(b.d_ds_pre); b.d_ds_pre = nullptr; }
        if (b.d_ds_allkv)     { cudaFree(b.d_ds_allkv); b.d_ds_allkv = nullptr; }
        if (b.d_ds_logits)    { cudaFree(b.d_ds_logits); b.d_ds_logits = nullptr; }
        if (b.d_ds_m_logits)  { cudaFree(b.d_ds_m_logits); b.d_ds_m_logits = nullptr; }
        if (b.d_ds_m1_f16)    { cudaFree(b.d_ds_m1_f16); b.d_ds_m1_f16 = nullptr; }
        if (b.d_ds_conf)      { cudaFree(b.d_ds_conf); b.d_ds_conf = nullptr; }
        if (b.d_ds_noise)     { cudaFree(b.d_ds_noise); b.d_ds_noise = nullptr; }
        if (b.d_ds_prev_toks) { cudaFree(b.d_ds_prev_toks); b.d_ds_prev_toks = nullptr; }
        if (b.d_ragged_meta)    { cudaFree(b.d_ragged_meta); b.d_ragged_meta = nullptr; }
        if (b.d_ragged_keep)    { cudaFree(b.d_ragged_keep); b.d_ragged_keep = nullptr; }
        if (b.d_tree_kv_save)   { cudaFree(b.d_tree_kv_save); b.d_tree_kv_save = nullptr; }
        if (b.d_tree_comp_x)    { cudaFree(b.d_tree_comp_x); b.d_tree_comp_x = nullptr; }
        if (b.d_tree_comp_mask) { cudaFree(b.d_tree_comp_mask); b.d_tree_comp_mask = nullptr; }
        if (b.d_tree_pair_pos)  { cudaFree(b.d_tree_pair_pos); b.d_tree_pair_pos = nullptr; }
        if (b.d_tree_win_rows)  { cudaFree(b.d_tree_win_rows); b.d_tree_win_rows = nullptr; }
        if (b.d_y_cpu_f32)      { cudaFree(b.d_y_cpu_f32); b.d_y_cpu_f32 = nullptr; }
        if (d_ring_ptrs_[r]) { cudaFree(d_ring_ptrs_[r]); d_ring_ptrs_[r] = nullptr; }
        if (d_bak_ptrs_[r])  { cudaFree(d_bak_ptrs_[r]);  d_bak_ptrs_[r] = nullptr; }
        if (r < static_cast<int>(gpus.size())) tp_kv_[r].release(weights_);
        for (size_t s_idx = 0; s_idx < batch_slots_.size(); ++s_idx) {
            if (static_cast<int>(s_idx) == active_slot_) continue;
            auto& bs = batch_slots_[s_idx];
            if (bs.d_ring_ptrs[r]) { cudaFree(bs.d_ring_ptrs[r]); bs.d_ring_ptrs[r] = nullptr; }
            if (bs.d_bak_ptrs[r])  { cudaFree(bs.d_bak_ptrs[r]);  bs.d_bak_ptrs[r] = nullptr; }
            if (r < static_cast<int>(gpus.size())) bs.tp_kv[r].release(weights_);
        }
    }
    for (int r = 0; r < 4; ++r) tp_kv_pool_[r].release();
    kv_page_mgr_.reset();
    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) slot_comp_pages_[ks].clear();
    paged_kv_enabled_ = false;
    paged_kv_num_pages_ = 0;
    batch_slots_.clear();
    max_batch_slots_ = 1;
    active_slot_ = 0;
    if (h_embed_stage_) { cudaFreeHost(h_embed_stage_); h_embed_stage_ = nullptr; }
    if (h_is_vis_stage_) { cudaFreeHost(h_is_vis_stage_); h_is_vis_stage_ = nullptr; }
    if (h_row_alphas_stage_) { cudaFreeHost(h_row_alphas_stage_); h_row_alphas_stage_ = nullptr; }
    core_sidecar_.release();
    unbound_sidecar_.release();
    if (h_argmax_pin_)  { cudaFreeHost(h_argmax_pin_);  h_argmax_pin_ = nullptr; }
    for (int r = 0; r < 4; ++r) {
        if (h_ragged_meta_pin_[r]) { cudaFreeHost(h_ragged_meta_pin_[r]); h_ragged_meta_pin_[r] = nullptr; }
    }
    if (h_ragged_keep_pin_) { cudaFreeHost(h_ragged_keep_pin_); h_ragged_keep_pin_ = nullptr; }
    if (h_x_cpu_f16_)       { cudaFreeHost(h_x_cpu_f16_); h_x_cpu_f16_ = nullptr; }
    if (h_y_cpu_f32_)       { cudaFreeHost(h_y_cpu_f32_); h_y_cpu_f32_ = nullptr; }
    if (h_x_pf_f16_)        { cudaFreeHost(h_x_pf_f16_);  h_x_pf_f16_  = nullptr; }
    if (h_y_pf_f32_)        { cudaFreeHost(h_y_pf_f32_);  h_y_pf_f32_  = nullptr; }
    h_pf_cpu_cap_t_ = 0;
    if (ev_pf_x_ready_)     { cudaEventDestroy(ev_pf_x_ready_); ev_pf_x_ready_ = nullptr; }
    if (ev_pf_x_done_)      { cudaEventDestroy(ev_pf_x_done_);  ev_pf_x_done_  = nullptr; }
    for (int ei = 0; ei < 2; ++ei) {
        if (h_eg_codes_pin_[ei])  { cudaFreeHost(h_eg_codes_pin_[ei]);  h_eg_codes_pin_[ei] = nullptr; }
        if (h_eg_scales_pin_[ei]) { cudaFreeHost(h_eg_scales_pin_[ei]); h_eg_scales_pin_[ei] = nullptr; }
    }
    tp4_comm_.release();
}

template <typename Fn>
static inline void tp4_run_graph_slot(
    cudaGraphExec_t& exec, uint8_t& state, bool allow_graph, cudaStream_t s, Fn&& fn
) {
    if (!allow_graph || state == 3) {
        fn();
        return;
    }
    if (state == 2 && exec != nullptr) {
        HF_CUDA_CHECK(cudaGraphLaunch(exec, s));
        return;
    }
    if (state == 0) {
        // First call: warm up eagerly so cuBLAS heuristics & cudaFuncSetAttribute run outside capture
        fn();
        state = 1;
        return;
    }
    // Second call: verify VRAM headroom before capturing a CUDA Graph
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < (96ULL << 20)) {
        cudaGetLastError();
        state = 3;
        fn();
        return;
    }
    cudaError_t ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        cudaGetLastError();
        state = 3;
        fn();
        return;
    }
    fn();
    cudaGraph_t g = nullptr;
    ce = cudaStreamEndCapture(s, &g);
    if (ce != cudaSuccess || g == nullptr) {
        static int _printed = 0; if (++_printed <= 5) std::fprintf(stderr, "[CG WARN] endCapture failed: %s\n", cudaGetErrorString(ce));
        cudaGetLastError();
        if (g) cudaGraphDestroy(g);
        state = 3;
        fn();
        return;
    }
    ce = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    cudaGraphDestroy(g);
    if (ce != cudaSuccess || exec == nullptr) {
        static int _printed2 = 0; if (++_printed2 <= 5) std::fprintf(stderr, "[CG WARN] instantiate failed: %s\n", cudaGetErrorString(ce));
        cudaGetLastError();
        exec = nullptr;
        state = 3;
        fn();
        return;
    }
    state = 2;
    HF_CUDA_CHECK(cudaGraphLaunch(exec, s));
}

void Dsv41Engine::save_hot_profile(const std::string& path) {
    if (!initialized_ || !weights_.is_tp()) return;
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].compute_stream));
    }
    pull_dev_moe_hits_tp4();
    std::ofstream out(path);
    if (!out.good()) {
        std::fprintf(stderr, "[Dsv41Engine] Failed to write hot profile to %s\n", path.c_str());
        return;
    }
    const int nl = weights_.config().num_hidden_layers;
    const int E = weights_.config().n_routed_experts;
    for (int li = 0; li < nl; ++li) {
        const auto& lw0 = weights_.tp_layer(0, li);
        for (int e = 0; e < E; ++e) {
            uint32_t v = (e < static_cast<int>(lw0.expert_hits.size())) ? lw0.expert_hits[e] : 0;
            if (e) out << ' ';
            out << v;
        }
        out << '\n';
    }
    std::printf("[Dsv41Engine] Saved hot-expert profile (%dx%d) to %s\n", nl, E, path.c_str());
}

void Dsv41Engine::print_tp4_graph_stats() const {
    if (!tp_graphs_[0]) return;
    int c_ap[4]={}, c_ao[4]={}, c_mp[4]={}, c_mb[4]={}, c_ds[4]={};
    const auto& rg = *tp_graphs_[0];
    for (int l = 0; l < kGraphMaxL; ++l) {
        for (int t = 0; t < kGraphBuckets; ++t) {
            ++c_ap[rg.attn_pre[l][t][0].state]; ++c_ap[rg.attn_pre[l][t][1].state];
            ++c_ao[rg.attn_post[l][t].state];
            ++c_mp[rg.moe_pre[l][t].state];
            ++c_mb[rg.moe_buckets[l][t][0].state]; ++c_mb[rg.moe_buckets[l][t][1].state];
        }
    }
    for (int m = 0; m < 4; ++m) { ++c_ds[rg.ds_pre[m].state]; ++c_ds[rg.ds_post[m].state]; }
    ++c_ds[rg.ds_head.state];
    size_t fb = 0, tb = 0;
    if (!weights_.gpus().empty()) { cudaSetDevice(weights_.gpus()[0]); cudaMemGetInfo(&fb, &tb); }
    std::printf("[CUDA Graph rank0] ready/disabled: attn_pre=%d/%d attn_post=%d/%d moe_pre=%d/%d moe_buckets=%d/%d ds=%d/%d (free=%.1f MiB)\n",
                c_ap[2], c_ap[3], c_ao[2], c_ao[3], c_mp[2], c_mp[3], c_mb[2], c_mb[3], c_ds[2], c_ds[3], fb / (1024.0 * 1024.0));
}

void Dsv41Engine::invalidate_tp4_graphs() {
    for (int r = 0; r < 4; ++r) {
        if (!tp_graphs_[r]) continue;
        if (r < static_cast<int>(weights_.gpus().size())) {
            cudaSetDevice(weights_.gpus()[r]);
            if (r < static_cast<int>(ws_.size()) && ws_[r].compute_stream) {
                cudaStreamSynchronize(ws_[r].compute_stream);
            }
        }
        auto destroy_slot = [](Tp4GraphSlot& sl) {
            if (sl.exec) { cudaGraphExecDestroy(sl.exec); sl.exec = nullptr; }
            sl.state = 0;
        };
        auto& rg = *tp_graphs_[r];
        for (int l = 0; l < kGraphMaxL; ++l) {
            for (int t = 0; t < kGraphBuckets; ++t) {
                destroy_slot(rg.attn_pre[l][t][0]);
                destroy_slot(rg.attn_pre[l][t][1]);
                destroy_slot(rg.attn_post[l][t]);
                destroy_slot(rg.moe_pre[l][t]);
                destroy_slot(rg.moe_buckets[l][t][0]);
                destroy_slot(rg.moe_buckets[l][t][1]);
            }
        }
        for (int m = 0; m < 4; ++m) { destroy_slot(rg.ds_pre[m]); destroy_slot(rg.ds_post[m]); }
        destroy_slot(rg.ds_head);
    }
}

void Dsv41Engine::sync_dev_moe_tables_tp4() {
    if (!weights_.is_tp()) return;
    const auto& cfg = weights_.config();
    const int nl = cfg.num_hidden_layers;
    const int n_mtp = weights_.num_mtp_layers();
    constexpr int kML = Dsv41GpuExpertLru::kMaxLayers;
    constexpr int kME = Dsv41GpuExpertLru::kMaxExperts;
    std::vector<const uint8_t*> h_ptrs(kML * kME, nullptr);
    std::vector<uint8_t> h_stat(kML * kME, 0);
    std::vector<uint8_t> h_global_stat(kML * kME, 0);
    std::vector<const uint8_t*> h_mtp(4 * kME, nullptr);
    for (int li = 0; li < nl; ++li) {
        const int E = weights_.tp_layer(0, li).num_experts;
        for (int e = 0; e < E && e < kME; ++e) {
            bool all4 = true;
            for (int r = 0; r < 4; ++r) {
                if (weights_.tp_layer(r, li).expert_vram_ptrs[e] == nullptr) { all4 = false; break; }
            }
            if (all4) h_global_stat[li * kME + e] = 2u;
        }
    }
    for (int r = 0; r < 4; ++r) {
        if (!ws_[r].dev_moe_ready) continue;
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
        std::fill(h_ptrs.begin(), h_ptrs.end(), nullptr);
        std::fill(h_stat.begin(), h_stat.end(), 0);
        for (int li = 0; li < nl; ++li) {
            const auto& lw = weights_.tp_layer(r, li);
            for (int e = 0; e < lw.num_experts; ++e) {
                const uint8_t gbit = h_global_stat[li * kME + e];
                if (lw.expert_vram_ptrs[e] != nullptr) {
                    h_ptrs[li * kME + e] = lw.expert_vram_ptrs[e];
                    h_stat[li * kME + e] = static_cast<uint8_t>(1u | gbit);
                } else {
                    const int sl = ws_[r].lru.peek_slot(li, e);
                    if (sl >= 0) {
                        h_ptrs[li * kME + e] = ws_[r].lru.slot_ptr(sl);
                        h_stat[li * kME + e] = gbit;
                    } else {
                        h_stat[li * kME + e] = gbit;
                    }
                }
            }
        }
        std::fill(h_mtp.begin(), h_mtp.end(), nullptr);
        for (int mi = 0; mi < n_mtp && mi < 4; ++mi) {
            const auto& mw = weights_.tp_mtp_layer(r, mi);
            for (int e = 0; e < mw.num_experts && e < kME; ++e) {
                h_mtp[mi * kME + e] = mw.expert_vram_ptrs[e];
            }
        }
        HF_CUDA_CHECK(cudaMemcpy(ws_[r].d_expert_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(ws_[r].d_expert_is_static, h_stat.data(), h_stat.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(ws_[r].d_mtp_expert_ptrs, h_mtp.data(), h_mtp.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        ws_[r].ptr_patches.count = 0;
    }
}

void Dsv41Engine::set_moe_tail_skip(float frac, int min_keep) {
    const float f = std::clamp(frac, 0.0f, 0.40f);
    const int mk = std::clamp(min_keep, 1, 8);
    for (size_t r = 0; r < ws_.size(); ++r) {
        if (!ws_[r].dev_moe_ready || !ws_[r].d_tail_skip || !ws_[r].h_tail_skip) continue;
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
        ws_[r].h_tail_skip->frac = f;
        ws_[r].h_tail_skip->min_keep = mk;
        HF_CUDA_CHECK(cudaMemcpy(ws_[r].d_tail_skip, ws_[r].h_tail_skip,
                                 sizeof(Dsv41DeviceWorkspace::TailSkipCfg), cudaMemcpyHostToDevice));
    }
}

void Dsv41Engine::pull_dev_moe_hits_tp4() {
    if (!weights_.is_tp() || ws_.empty() || !ws_[0].dev_moe_ready) return;
    constexpr int kML = Dsv41GpuExpertLru::kMaxLayers;
    constexpr int kME = Dsv41GpuExpertLru::kMaxExperts;
    std::vector<uint32_t> h_hits(kML * kME, 0);
    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
    HF_CUDA_CHECK(cudaMemcpy(h_hits.data(), ws_[0].d_expert_hits, h_hits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemset(ws_[0].d_expert_hits, 0, h_hits.size() * sizeof(uint32_t)));
    const int nl = weights_.config().num_hidden_layers;
    for (int li = 0; li < nl; ++li) {
        auto& lw0 = weights_.tp_layer(0, li);
        for (int e = 0; e < lw0.num_experts && e < static_cast<int>(lw0.expert_hits.size()); ++e) {
            lw0.expert_hits[e] += h_hits[li * kME + e];
        }
    }
}

void Dsv41Engine::flush_engram_prefetch() {
    for (int ei = 0; ei < 2; ++ei) {
        for (int i = 0; i < kMaxEgPrefetch; ++i) {
            if (eg_pf_batches_[ei][i]) {
                weights_.engram_reader().wait_batch(eg_pf_batches_[ei][i]);
                eg_pf_batches_[ei][i].reset();
            }
        }
    }
    eg_pf_pos_ = -1;
    eg_pf_toks_.clear();
}

void Dsv41Engine::prefetch_engram_reset(int pos0) {
    const char* env = std::getenv("NEFON_DSV41_EARLY_ENGRAM");
    if (env && env[0] == '0') return;
    if (!h_eg_codes_pin_[0] || !h_eg_codes_pin_[1]) return;
    flush_engram_prefetch();
    eg_pf_pos_ = pos0;
}

void Dsv41Engine::prefetch_engram_append(int32_t tok) {
    if (eg_pf_pos_ < 0 || static_cast<int>(eg_pf_toks_.size()) >= kMaxEgPrefetch) return;
    const int idx = static_cast<int>(eg_pf_toks_.size());
    eg_pf_toks_.push_back(tok);
    const int abs_pos = eg_pf_pos_ + idx;
    const int back = std::min(abs_pos, 7);
    int32_t win[8];
    for (int k = 0; k < back; ++k) {
        const int p = abs_pos - back + k;
        if (p < eg_pf_pos_) {
            win[k] = (p < static_cast<int>(token_history_.size())) ? token_history_[p] : 0;
        } else {
            win[k] = eg_pf_toks_[p - eg_pf_pos_];
        }
    }
    win[back] = tok;
    int64_t rows[2 * 24];
    tokenizer_.compute_engram_rows(win, back + 1, back, 1, rows);
    for (int ei = 0; ei < 2; ++ei) {
        eg_pf_batches_[ei][idx] = weights_.engram_reader().submit_rows(
            ei, rows + ei * 24, 24,
            h_eg_codes_pin_[ei]  + static_cast<size_t>(idx) * 24 * 256,
            h_eg_scales_pin_[ei] + static_cast<size_t>(idx) * 24 * 8);
    }
}

void Dsv41Engine::save_spec_checkpoint_tp4(int n_tokens) {
    if (n_tokens <= 0 || n_tokens > Dsv41KvState::kMaxSpecBackup) {
        throw std::runtime_error("Dsv41Engine::save_spec_checkpoint_tp4: invalid n_tokens");
    }
    const int nl = static_cast<int>(tp_kv_[0].layer_ring_kv.size());
    run_tp4_parallel([&](int r) {
        auto& kv = tp_kv_[r];
        auto s = ws_[r].compute_stream;
        kv.bak_pos = kv.pos;
        kv.bak_ring_slots.resize(n_tokens);
        for (int i = 0; i < n_tokens; ++i) kv.bak_ring_slots[i] = (kv.pos + i) & 127;
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            kv.bak_clen[ks] = kv.comp[ks].clen;
            kv.bak_has_half[ks] = kv.comp[ks].has_half;
            if (kv.comp[ks].ratio > 1 && kv.comp[ks].has_half) {
                HF_CUDA_CHECK(cudaMemcpyAsync(kv.bak_half_kvc[ks], kv.comp[ks].half_kvc, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                HF_CUDA_CHECK(cudaMemcpyAsync(kv.bak_half_sc[ks],  kv.comp[ks].half_sc,  512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
            }
        }
        k_tp4_ring_backup<<<dim3(n_tokens, nl), 128, 0, s>>>(d_ring_ptrs_[r], d_bak_ptrs_[r], kv.pos, n_tokens);
    });
}

void Dsv41Engine::rollback_spec_checkpoint_tp4(int keep_pos) {
    const int n_tot = static_cast<int>(tp_kv_[0].bak_ring_slots.size());
    const int n_keep = keep_pos - tp_kv_[0].bak_pos;
    if (n_keep < 0 || n_keep > n_tot) {
        throw std::runtime_error("Dsv41Engine::rollback_spec_checkpoint_tp4: invalid keep_pos");
    }
    if (n_keep == n_tot) {
        kv_.pos = keep_pos;
        return;
    }
    const int nl = static_cast<int>(tp_kv_[0].layer_ring_kv.size());
    run_tp4_parallel([&](int r) {
        auto& kv = tp_kv_[r];
        auto s = ws_[r].compute_stream;
        k_tp4_ring_restore<<<dim3(n_tot - n_keep, nl), 128, 0, s>>>(d_ring_ptrs_[r], d_bak_ptrs_[r], kv.bak_pos, n_keep, n_tot);
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            auto& cb = kv.comp[ks];
            cb.clen = std::max(0, (keep_pos - cb.causal_offset)) / cb.ratio;
            cb.mirror_clen = std::min(cb.mirror_clen, cb.clen);
            if (cb.ratio == 2) {
                cb.has_half = ((keep_pos & 1) != 0);
                if (cb.has_half) {
                    if (keep_pos == kv.bak_pos) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, kv.bak_half_kvc[ks], 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc,  kv.bak_half_sc[ks],  512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                    } else {
                        const int idx_even = (keep_pos - 1) - kv.bak_pos;
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, cb.spec_kvc + static_cast<size_t>(idx_even) * 512, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc,  cb.spec_sc  + static_cast<size_t>(idx_even) * 512, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                    }
                }
            }
        }
        kv.pos = keep_pos;
    });
    kv_.pos = keep_pos;
    if (paged_kv_enabled_) {
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            kv_page_mgr_.truncate_pages(slot_pages_ref(active_slot_, ks), tp_kv_[0].comp[ks].clen);
        }
    }
}

void Dsv41Engine::run_layer_range_tp4(
    int l_begin, int l_end_excl, int T, int pos0, bool capture_dspark_taps, bool need_cand_out
) {
    if (T > 8) ensure_ephemeral_tp4(false);
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int hpg = cfg.num_attention_heads / cfg.o_groups;
    const int T_attn = std::min(T, opts_.attn_tile_t);

    // Submit Engram reads once on main thread (or reuse in-flight early prefetch!)
    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    std::shared_ptr<Dsv41EngramBatch> eg_pf_use[2][kMaxEgPrefetch];
    bool eg_use_pf = false;
    const uint8_t* eg_src_codes[2] = {};
    const uint8_t* eg_src_scales[2] = {};
    const bool need_eg0 = (l_begin <= 1 && 1 < l_end_excl);
    const bool need_eg1 = (l_begin <= 14 && 14 < l_end_excl);
    if ((need_eg0 || need_eg1) && static_cast<int>(token_history_.size()) >= pos0 + T) {
        if (T <= kMaxEgPrefetch && eg_pf_pos_ == pos0 && static_cast<int>(eg_pf_toks_.size()) >= T &&
            h_eg_codes_pin_[0] && h_eg_codes_pin_[1]) {
            bool match = true;
            for (int t = 0; t < T; ++t) {
                if (eg_pf_toks_[t] != token_history_[pos0 + t]) { match = false; break; }
            }
            if (match) {
                eg_use_pf = true;
                for (int ei = 0; ei < 2; ++ei) {
                    eg_src_codes[ei]  = h_eg_codes_pin_[ei];
                    eg_src_scales[ei] = h_eg_scales_pin_[ei];
                    for (int t = 0; t < T; ++t) eg_pf_use[ei][t] = std::move(eg_pf_batches_[ei][t]);
                }
                flush_engram_prefetch();
            }
        }
        if (!eg_use_pf) {
            if (eg_pf_pos_ >= 0) flush_engram_prefetch();
            eg_row_ids_host_.resize(static_cast<size_t>(T) * 2 * 24);
            tokenizer_.compute_engram_rows(token_history_.data(), pos0 + T, pos0, T, eg_row_ids_host_.data());
            const bool use_pin = (T <= kMaxEgPrefetch && h_eg_codes_pin_[0] && h_eg_codes_pin_[1]);
            for (int ei = 0; ei < 2; ++ei) {
                if ((ei == 0 && !need_eg0) || (ei == 1 && !need_eg1)) continue;
                eg_flat_ids_[ei].resize(static_cast<size_t>(T) * 24);
                for (int t = 0; t < T; ++t) {
                    std::memcpy(&eg_flat_ids_[ei][static_cast<size_t>(t) * 24],
                                &eg_row_ids_host_[(static_cast<size_t>(t) * 2 + ei) * 24], 24 * sizeof(int64_t));
                }
                uint8_t* dst_c = use_pin ? h_eg_codes_pin_[ei] : nullptr;
                uint8_t* dst_s = use_pin ? h_eg_scales_pin_[ei] : nullptr;
                if (!use_pin) {
                    eg_codes_host_[ei].resize(static_cast<size_t>(T) * 24 * 256);
                    eg_scales_host_[ei].resize(static_cast<size_t>(T) * 24 * 8);
                    dst_c = eg_codes_host_[ei].data();
                    dst_s = eg_scales_host_[ei].data();
                }
                eg_src_codes[ei] = dst_c;
                eg_src_scales[ei] = dst_s;
                eg_batch[ei] = weights_.engram_reader().submit_rows(ei, eg_flat_ids_[ei].data(), T * 24, dst_c, dst_s);
            }
        }
    }

    const bool do_prof = (T <= 8) ? (std::getenv("NEFON_DSV41_TIMING") != nullptr) : (std::getenv("NEFON_DSV41_PREFILL_PROF") != nullptr);
    const bool do_eprof = (std::getenv("NEFON_DSV41_EVENT_PROF") != nullptr && T <= 8 && (l_end_excl - l_begin) <= 48);
    const char* cg_env = std::getenv("NEFON_DSV41_CUDA_GRAPH");
    const bool use_graph = !(cg_env && cg_env[0] == '0') && (T >= 1 && T <= kGraphMaxT);
    const char* fm_env = std::getenv("NEFON_DSV41_FLAT_MOE");
    const bool cur_flat_moe = !(fm_env && fm_env[0] == '0');
    if (cur_flat_moe != last_flat_moe_) {
        invalidate_tp4_graphs();
        last_flat_moe_ = cur_flat_moe;
    }
    const int ep_val = (T <= 8 && verify_exact_prefix_ > 0 && verify_exact_prefix_ < T) ? verify_exact_prefix_ : 999;
    const char* pg_env = std::getenv("NEFON_DSV41_PREGATE");
    const bool use_pregate = (pg_env && pg_env[0] == '1') && (T <= 8) && (weights_.host_expert_count() > 0) &&
                             !(std::getenv("NEFON_DSV41_DEV_MOE") && std::getenv("NEFON_DSV41_DEV_MOE")[0] == '0');
    int max_pg = 2;
    if (const char* pm = std::getenv("NEFON_DSV41_PREGATE_MAX"); pm && pm[0] >= '0' && pm[0] <= '9') {
        max_pg = std::atoi(pm);
    }
    float pg_min_w = 0.22f;
    if (const char* pw = std::getenv("NEFON_DSV41_PREGATE_MIN_W"); pw && pw[0] != '\0') {
        pg_min_w = std::clamp(static_cast<float>(std::atof(pw)), 0.0f, 1.0f);
    }

    if (paged_kv_enabled_) {
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            const int lid = Dsv41KvState::kKvSrcLayers[ks];
            if (lid >= l_begin && lid < l_end_excl) {
                const auto& cb0 = tp_kv_[0].comp[ks];
                const int ratio = cfg.ratio_for_layer(lid);
                const int delta = (ratio == 1) ? T : ((T + (cb0.has_half ? 1 : 0)) / 2);
                if (delta > 0) prepare_slot_pages_for_write_tp4(active_slot_, ks, cb0.clen, cb0.clen + delta);
            }
        }
    }

    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto& kv = tp_kv_[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        if (l_begin == 0) ws_[r].step_dirty_mask = 0u;
        if (T <= 32 && ws_[r].dev_moe_ready && ws_[r].d_exact_prefix && ws_[r].h_exact_prefix && ws_[r].last_exact_prefix != ep_val) {
            *ws_[r].h_exact_prefix = ep_val;
            HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].d_exact_prefix, ws_[r].h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ws_[r].last_exact_prefix = ep_val;
        }
        int active_kv_src = -1;
        int cur_topk_cnt = 0;
        double t_eg = 0, t_attn = 0, t_moe = 0, t_idx = 0, t_aar = 0, t_mar = 0;
        cudaEvent_t pev[48][8] = {};
        if (do_eprof && r == 0) {
            for (int li = l_begin; li < l_end_excl; ++li)
                for (int k = 0; k < 8; ++k) cudaEventCreate(&pev[li - l_begin][k]);
        }
        auto prec = [&](int li, int k) { if (do_eprof && r == 0) cudaEventRecord(pev[li - l_begin][k], s); };

        for (int li = l_begin; li < l_end_excl; ++li) {
            const auto& lw = weights_.tp_layer(r, li);
            const int inter_r = Dsv41Weights::tp_inter_size(li, r);

            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                if (Dsv41KvState::kKvSrcLayers[ks] <= li) active_kv_src = ks;
            }
            if (capture_dspark_taps && opts_.enable_dspark && weights_.num_mtp_layers() == 3 &&
                (li == 37 || li == 38 || li == 39) && tap_cap_ > 0) {
                const int j = li - 37;
                const int n_tap = std::min(T, tap_cap_);
                const int tap_start = T - n_tap;
                launch_dsv41_hc_mean(b.h + static_cast<size_t>(tap_start) * hc * H,
                                     b.d_taps + static_cast<size_t>(j) * H, 3 * H, n_tap, H, hc, s);
            }

            // Engram: owner rank applies and broadcasts updated h[T, hc, H]
            prec(li, 0);
            auto teg0 = std::chrono::steady_clock::now();
            if ((li == 1 && need_eg0) || (li == 14 && need_eg1)) {
                const int ei = (li == 1) ? 0 : 1;
                const int owner = Dsv41Weights::tp_engram_owner(ei);
                if (r == owner && lw.engram.present && (eg_batch[ei] || eg_use_pf)) {
                    if (eg_use_pf) {
                        for (int t = 0; t < T; ++t) {
                            if (eg_pf_use[ei][t]) weights_.engram_reader().wait_batch(eg_pf_use[ei][t]);
                        }
                    } else {
                        weights_.engram_reader().wait_batch(eg_batch[ei]);
                    }
                    for (int t0 = 0; t0 < T; t0 += T_attn) {
                        const int tb = std::min(T_attn, T - t0);
                        HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_codes,  eg_src_codes[ei]  + static_cast<size_t>(t0) * 24 * 256, static_cast<size_t>(tb) * 24 * 256, cudaMemcpyHostToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_scales, eg_src_scales[ei] + static_cast<size_t>(t0) * 24 * 8,   static_cast<size_t>(tb) * 24 * 8,   cudaMemcpyHostToDevice, s));
                        launch_dsv41_engram_apply(ws_[r].cublas, lw.engram, b.eg_codes, b.eg_scales,
                                                  b.eg_e16, b.eg_kv, b.h + static_cast<size_t>(t0) * hc * H,
                                                  cfg.rms_norm_eps, tb, H, hc, s);
                    }
                }
                if (T <= Dsv41Tp4Comm::kMaxTokensFast) tp4_comm_.broadcast_f32(r, owner, b.h, b.h, T * hc * H, s);
                else tp4_comm_.broadcast_large_host_f32(r, owner, b.h, b.h, T * hc * H, s);
                if (do_prof && r == 0) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_eg += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - teg0).count(); }
            }

            prec(li, 1);
            auto tat0 = std::chrono::steady_clock::now();
            // For large prefill chunks (T >= 2048), virtually 100% of all 384 experts are routed in every layer
            // (avg >= 32 tok/expert; 128 at T=8192). Pre-issue up to 128 cold experts of layer `li` onto
            // copy_stream BEFORE attn compute so H2D DDR4 DMA overlaps with dense MLA + sparse_attn + indexer!
            if (T >= 2048 && !lw.expert_host_ptrs.empty() && weights_.host_expert_count() > 0 && ws_[r].lru.capacity >= 64) {
                static const int env_preissue = []() {
                    const char* p = std::getenv("NEFON_DSV41_PREFILL_PREISSUE");
                    return (p && p[0] != '\0') ? std::max(0, std::atoi(p)) : 0;
                }();
                const int max_pre = std::min(env_preissue, ws_[r].lru.capacity - 48);
                int issued_pre = 0;
                const int E = cfg.n_routed_experts;
                for (int e = 0; e < E && issued_pre < max_pre; ++e) {
                    if (lw.expert_vram_ptrs[e] != nullptr || lw.expert_host_ptrs[e] == nullptr) continue;
                    if (ws_[r].lru.touch_slot(li, e) >= 0) { ++issued_pre; continue; }
                    const int slot = ws_[r].lru.acquire_slot_evict_skip(li, e, li, nullptr, nullptr);
                    HF_CUDA_CHECK(cudaStreamWaitEvent(ws_[r].copy_stream, ws_[r].lru.done_events[slot], 0));
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        ws_[r].lru.slot_ptr(slot), lw.expert_host_ptrs[e],
                        lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws_[r].copy_stream));
                    HF_CUDA_CHECK(cudaEventRecord(ws_[r].lru.ready_events[slot], ws_[r].copy_stream));
                    ++issued_pre;
                }
            }
            const bool do_pg = !has_vis_toks_ && use_pregate && max_pg > 0 && ws_[r].dev_moe_ready && ws_[r].lru.capacity >= 64 &&
                               (T * cfg.num_experts_per_tok <= 64);
            const bool g_ok = use_graph && tp_graphs_[r] && li < kGraphMaxL && (T_attn >= T);
            const float* eff_gb = (core_sidecar_.layer_dev(r, li) && core_sidecar_.layer_dev(r, li)->gate_bias)
                ? core_sidecar_.layer_dev(r, li)->gate_bias : lw.gate_bias;
            const float* eff_gbvl = (core_sidecar_.layer_dev(r, li) && core_sidecar_.layer_dev(r, li)->gate_bias_vl)
                ? core_sidecar_.layer_dev(r, li)->gate_bias_vl : lw.gate_bias_vl;
            auto emit_attn_pre = [&]() {
                launch_dsv41_hc_mix_split(b.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          T, H, hc, b.a_pre, b.a_post, b.a_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, lw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);
                if (do_pg) {
                    // Apply a_pre * a_comb^T so pre-gate predicts in the exact Sinkhorn-mixed FFN basis (before attn_out).
                    launch_dsv41_hc_pre_comb_rmsnorm(b.h, b.a_pre, b.a_comb, lw.ffn_norm, cfg.rms_norm_eps, T, H, hc, ws_[r].moe_x_exp, s);
                    launch_dsv41_moe_route(ws_[r].cublas, ws_[r].moe_x_exp, lw.gate_weight, eff_gb, cfg.routed_scaling_factor,
                                           T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, ws_[r].d_pg_idx, ws_[r].d_pg_w, b.moe_sc, s,
                                           eff_gbvl, has_vis_toks_ ? b.d_is_vis : nullptr);
                }
                if (g_ok) {
                    if (lw.wq_a.bits == lw.wkv.bits && (lw.wq_a.bits == 4 || lw.wq_a.bits == 5 || lw.wq_a.bits == 6)) {
                        Exl3MultiProj6 mp;
                        mp.count = 2;
                        mp.w[0] = &lw.wq_a; mp.y_f32[0] = b.qr;
                        mp.w[1] = &lw.wkv;  mp.y_f32[1] = b.kv;
                        launch_exl3_multi_linear_kbit(b.x_f16, ws_[r].exl3_scratch, mp, T, lw.wq_a.bits, s);
                    } else {
                        launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, lw.wq_a, b.qr, nullptr, T, s);
                        launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, lw.wkv, b.kv, nullptr, T, s);
                    }
                    launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                        Dsv41QuantMode::NONE, b.qr_f16, s);
                    launch_exl3_linear(b.qr_f16, ws_[r].exl3_scratch, lw.wq_b, b.q, nullptr, T, s);
                }
            };
            if (g_ok) {
                auto& sl = tp_graphs_[r]->attn_pre[li][T - 1][do_pg ? 1 : 0];
                tp4_run_graph_slot(sl.exec, sl.state, true, s, emit_attn_pre);
            } else {
                emit_attn_pre();
            }
            const int pg_n = std::min(T, ep_val) * cfg.num_experts_per_tok;
            if (do_pg && pg_n > 0) {
                cudaStream_t pfs = ws_[r].prefetch_stream ? ws_[r].prefetch_stream : ws_[r].copy_stream;
                HF_CUDA_CHECK(cudaEventRecord(ws_[r].ev_pg_ready, s));
                HF_CUDA_CHECK(cudaStreamWaitEvent(pfs, ws_[r].ev_pg_ready, 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_pg_idx, ws_[r].d_pg_idx,
                                              static_cast<size_t>(pg_n) * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, pfs));
                if (ws_[r].h_pg_w) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_pg_w, ws_[r].d_pg_w,
                                                  static_cast<size_t>(pg_n) * sizeof(float),
                                                  cudaMemcpyDeviceToHost, pfs));
                }
            }

            prec(li, 2);
            const int ratio = cfg.ratio_for_layer(li);
            const float* fc = reinterpret_cast<const float*>(ratio ? b.rope_comp : b.rope_win);

            const uint8_t *d_ckv_c = nullptr, *d_ckv_s = nullptr, *d_ik_c = nullptr, *d_ik_s = nullptr;
            int cur_clen = 0;
            if (ratio > 0 && active_kv_src >= 0) {
                auto& cb = kv.comp[active_kv_src];
                if (lw.compressor.present) {
                    const int old_clen = cb.clen;
                    int new_clen = 0;
                    if (ratio == 1) {
                        new_clen = T;
                        launch_dsv41_compress(ws_[r].cublas, lw.compressor, b.x_f16, b.ckv_tmp,
                                              b.comp_scr16, b.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                    } else {
                        launch_dsv41_compress_step_ratio2(
                            ws_[r].cublas, lw.compressor, b.x_f16,
                            cb.half_kvc, cb.half_sc, cb.has_half,
                            pos0, T, H, cfg.head_dim, cfg.rms_norm_eps,
                            b.ckv_tmp, b.comp_scr, new_clen, s);
                        if (T <= Dsv41KvState::kMaxSpecBackup && cb.spec_kvc && cb.spec_sc) {
                            HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_kvc, b.comp_scr, static_cast<size_t>(T) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
                            HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_sc, b.comp_scr + static_cast<size_t>(T) * cfg.head_dim, static_cast<size_t>(T) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
                        }
                    }
                    if (new_clen > 0) {
                        const int rope_pos0 = old_clen * ratio + cb.causal_offset;
                        if (lw.indexer.present && lw.indexer.owns_kv) {
                            const float alpha = 1.0f, beta = 0.0f;
                            HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
                            launch_dsv41_f32_to_f16(b.ckv_tmp, b.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                            HF_CUBLAS_CHECK(cublasGemmEx(
                                ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                                lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                                b.comp_scr16, CUDA_R_16F, cfg.head_dim,
                                &beta, b.ik_tmp, CUDA_R_32F, cfg.index_head_dim,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                            const int32_t* d_pt_w = cb.paged ? cb.d_page_table : nullptr;
                            launch_dsv41_finish_pos(b.ik_tmp, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                    new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                    fc, nullptr, rope_pos0, 1, ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                    cb.paged ? cb.ik_codes  : (cb.ik_codes  + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes),
                                                    cb.paged ? cb.ik_scales : (cb.ik_scales + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes),
                                                    d_pt_w, cb.paged ? old_clen : 0);
                            if (cb.ik_bmin && cb.ik_bmax) {
                                launch_dsv41_update_quest_minmax(
                                    cb.ik_codes, cb.ik_scales, old_clen, old_clen + new_clen,
                                    cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s, d_pt_w);
                            }
                        }
                        const int32_t* d_pt_c = cb.paged ? cb.d_page_table : nullptr;
                        launch_dsv41_finish_pos(b.ckv_tmp, nullptr, 0.0f, new_clen, cfg.head_dim,
                                                cfg.qk_rope_head_dim, fc, nullptr, rope_pos0, 1, ratio, false,
                                                Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                                cb.paged ? cb.ckv_codes  : (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes),
                                                cb.paged ? cb.ckv_scales : (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes),
                                                d_pt_c, cb.paged ? old_clen : 0);
                        cb.clen += new_clen;
                    }
                }
                d_ckv_c = cb.ckv_codes; d_ckv_s = cb.ckv_scales;
                d_ik_c  = cb.ik_codes;  d_ik_s  = cb.ik_scales;
                cur_clen = cb.clen;
            }

            if (!g_ok) {
                if (T <= 8 && lw.wq_a.bits == lw.wkv.bits && (lw.wq_a.bits == 4 || lw.wq_a.bits == 5 || lw.wq_a.bits == 6)) {
                    Exl3MultiProj6 mp;
                    mp.count = 2;
                    mp.w[0] = &lw.wq_a; mp.y_f32[0] = b.qr;
                    mp.w[1] = &lw.wkv;  mp.y_f32[1] = b.kv;
                    launch_exl3_multi_linear_kbit(b.x_f16, ws_[r].exl3_scratch, mp, T, lw.wq_a.bits, s);
                    launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                        Dsv41QuantMode::NONE, b.qr_f16, s);
                } else {
                    // Slice at 4096 so gemm_trellis_prefill's 64 MiB x_rot scratch (4096*5120*2 = 40 MiB) never overflows when T > 4096.
                    constexpr int kMaxExl3M = 4096;
                    for (int m0 = 0; m0 < T; m0 += kMaxExl3M) {
                        const int mb = std::min(kMaxExl3M, T - m0);
                        launch_exl3_linear(b.x_f16 + static_cast<size_t>(m0) * H, ws_[r].exl3_scratch, lw.wq_a,
                                           b.qr + static_cast<size_t>(m0) * cfg.q_lora_rank, nullptr, mb, s);
                        launch_exl3_linear(b.x_f16 + static_cast<size_t>(m0) * H, ws_[r].exl3_scratch, lw.wkv,
                                           b.kv + static_cast<size_t>(m0) * cfg.head_dim, nullptr, mb, s);
                    }
                    launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                        Dsv41QuantMode::NONE, b.qr_f16, s);
                }
            }
            launch_dsv41_finish_pos(b.kv, lw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, nullptr, pos0, 1, 1, false,
                                    Dsv41QuantMode::FP8_E4M3, nullptr, s);
            if (lw.indexer.present && ratio > 0) cur_topk_cnt = std::min(cfg.index_topk, cur_clen);
            else if (active_kv_src >= 0 && ratio > 0 && cur_topk_cnt == 0) cur_topk_cnt = std::min(cfg.index_topk, cur_clen);
            const int causal_off = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].causal_offset : 0;
            const half* d_qbmin  = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_bmin : nullptr;
            const half* d_qbmax  = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_bmax : nullptr;
            const half* d_qb2min = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_b256_min : nullptr;
            const half* d_qb2max = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_b256_max : nullptr;
            const bool comp_cand_layer = (li == cfg.candidate_source_layer_id) && need_cand_out;
            const bool use_cand_layer  = (li > cfg.candidate_source_layer_id);
            const bool shard_indexer = lw.indexer.present && ratio > 0 && (T >= 64) && (cur_clen > 512) &&
                !(std::getenv("NEFON_DSV41_NO_SHARD_IDX") && std::getenv("NEFON_DSV41_NO_SHARD_IDX")[0] == '1');
            auto tidx0 = std::chrono::steady_clock::now();
            if (shard_indexer) {
                const int my_t0 = (T * r) / 4;
                const int my_t1 = (T * (r + 1)) / 4;
                for (int q0 = my_t0; q0 < my_t1; q0 += T_attn) {
                    const int qb = std::min(T_attn, my_t1 - q0);
                    launch_dsv41_indexer_topk_pos(
                        ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                        b.x_f16 + static_cast<size_t>(q0) * H,
                        b.qr    + static_cast<size_t>(q0) * cfg.q_lora_rank,
                        nullptr, b.rope_comp, nullptr, q0,
                        pos0 + q0, pos0 + q0 - causal_off, ratio, qb, cur_clen, 0, cur_topk_cnt,
                        comp_cand_layer, use_cand_layer,
                        cfg.candidate_topk_blocks, cfg.candidate_block_size,
                        b.cand_mask + static_cast<size_t>(q0) * b.cand_stride,
                        b.cand_stride, b.topk_idx + static_cast<size_t>(q0) * cfg.index_topk,
                        b.idx_work, b.idx_work_elems, nullptr, s,
                        d_ik_c, d_ik_s, d_qbmin, d_qbmax, d_qb2min, d_qb2max,
                        nullptr, nullptr, 0, nullptr,
                        (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr);
                }
                size_t toffs[4], tbytes[4];
                for (int rr = 0; rr < 4; ++rr) {
                    const int rt0 = (T * rr) / 4, rt1 = (T * (rr + 1)) / 4;
                    toffs[rr]  = static_cast<size_t>(rt0) * cfg.index_topk * sizeof(int32_t);
                    tbytes[rr] = static_cast<size_t>(rt1 - rt0) * cfg.index_topk * sizeof(int32_t);
                }
                tp4_comm_.allgather_large_host_bytes(
                    r, b.topk_idx + static_cast<size_t>(my_t0) * cfg.index_topk, b.topk_idx, toffs, tbytes, s);
                if (comp_cand_layer) {
                    size_t coffs[4], cbytes[4];
                    for (int rr = 0; rr < 4; ++rr) {
                        const int rt0 = (T * rr) / 4, rt1 = (T * (rr + 1)) / 4;
                        coffs[rr]  = static_cast<size_t>(rt0) * b.cand_stride;
                        cbytes[rr] = static_cast<size_t>(rt1 - rt0) * b.cand_stride;
                    }
                    tp4_comm_.allgather_large_host_bytes(
                        r, b.cand_mask + static_cast<size_t>(my_t0) * b.cand_stride, b.cand_mask, coffs, cbytes, s);
                }
                if (do_prof && r == 0 && T > 8) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_idx += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tidx0).count(); }
            }

            for (int t0 = 0; t0 < T; t0 += T_attn) {
                const int tb = std::min(T_attn, T - t0);
                const int sub_pos0 = pos0 + t0;
                const half* qr16_sub = b.qr_f16 + static_cast<size_t>(t0) * cfg.q_lora_rank;
                const half* x16_sub  = b.x_f16  + static_cast<size_t>(t0) * H;
                const float* qr_sub  = b.qr     + static_cast<size_t>(t0) * cfg.q_lora_rank;

                if (!g_ok) launch_exl3_linear(qr16_sub, ws_[r].exl3_scratch, lw.wq_b, b.q, nullptr, tb, s);
                launch_dsv41_finish_pos(b.q, nullptr, 0.0f, tb * nh_r, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, nullptr, sub_pos0, nh_r, 1, false,
                                        Dsv41QuantMode::NONE, nullptr, s);

                int32_t* topk_sub = b.topk_idx + static_cast<size_t>(t0) * cfg.index_topk;
                if (lw.indexer.present && ratio > 0 && !shard_indexer) {
                    const bool shard_idx_dec = (T <= 16 && tb == T && cur_clen >= 24576 && d_ik_c != nullptr && d_ik_s != nullptr) &&
                        !(std::getenv("NEFON_DSV41_NO_SHARD_IDX_DEC") && std::getenv("NEFON_DSV41_NO_SHARD_IDX_DEC")[0] == '1');
                    if (shard_idx_dec) {
                        const int k0 = ((cur_clen * r) / 4) & ~255;
                        const int k1 = (r == 3) ? cur_clen : (((cur_clen * (r + 1)) / 4) & ~255);
                        const int local_clen = k1 - k0;
                        // Pack local top-K pairs into exl3_scratch tail (safe: iw.wq_b uses exl3_scratch earlier, <= 2 MiB for T<=16)
                        uint8_t* sc_base = reinterpret_cast<uint8_t*>(ws_[r].exl3_scratch) + (16ULL << 20);
                        float* d_loc_tk = reinterpret_cast<float*>(sc_base);
                        float* d_gath_tk = reinterpret_cast<float*>(sc_base + (1ULL << 20));
                        float* d_loc_cd = comp_cand_layer ? reinterpret_cast<float*>(sc_base + (5ULL << 20)) : nullptr;
                        float* d_gath_cd = comp_cand_layer ? reinterpret_cast<float*>(sc_base + (6ULL << 20)) : nullptr;
                        int32_t* d_tmp_ci = comp_cand_layer ? reinterpret_cast<int32_t*>(sc_base + (10ULL << 20)) : nullptr;
                        uint8_t* cand_sub = b.cand_mask + static_cast<size_t>(t0) * b.cand_stride + (use_cand_layer ? (k0 / 64) : 0);
                        const int32_t* d_pt_i = (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr;
                        const half* sh_bmin  = d_pt_i ? d_qbmin  : (d_qbmin  ? (d_qbmin  + static_cast<size_t>(k0 / 64)  * cfg.index_head_dim) : nullptr);
                        const half* sh_bmax  = d_pt_i ? d_qbmax  : (d_qbmax  ? (d_qbmax  + static_cast<size_t>(k0 / 64)  * cfg.index_head_dim) : nullptr);
                        const half* sh_b2min = d_pt_i ? d_qb2min : (d_qb2min ? (d_qb2min + static_cast<size_t>(k0 / 256) * cfg.index_head_dim) : nullptr);
                        const half* sh_b2max = d_pt_i ? d_qb2max : (d_qb2max ? (d_qb2max + static_cast<size_t>(k0 / 256) * cfg.index_head_dim) : nullptr);
                        launch_dsv41_indexer_topk_pos(
                            ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                            x16_sub, qr_sub, nullptr, b.rope_comp,
                            nullptr, t0, sub_pos0, (sub_pos0 - causal_off) - k0 * ratio, ratio, tb, local_clen, 0, cur_topk_cnt,
                            comp_cand_layer, use_cand_layer,
                            cfg.candidate_topk_blocks, cfg.candidate_block_size,
                            use_cand_layer ? cand_sub : nullptr,
                            b.cand_stride, topk_sub, b.idx_work, b.idx_work_elems, nullptr, s,
                            d_pt_i ? d_ik_c : (d_ik_c + static_cast<size_t>(k0) * kDsv41IkCodeBytes),
                            d_pt_i ? d_ik_s : (d_ik_s + static_cast<size_t>(k0) * kDsv41IkScaleBytes),
                            sh_bmin, sh_bmax, sh_b2min, sh_b2max,
                            d_loc_tk, d_loc_cd, k0, d_tmp_ci, d_pt_i);
                        tp4_comm_.allgather_fast_f32(r, d_loc_tk, d_gath_tk, tb * cur_topk_cnt * 2, s);
                        launch_dsv41_merge_tp4_topk(d_gath_tk, tb, cur_topk_cnt, topk_sub, nullptr, 0, 0, s);
                        if (comp_cand_layer) {
                            const int nb_tot = (cur_clen + cfg.candidate_block_size - 1) / cfg.candidate_block_size;
                            tp4_comm_.allgather_fast_f32(r, d_loc_cd, d_gath_cd, tb * cfg.candidate_topk_blocks * 2, s);
                            launch_dsv41_merge_tp4_topk(d_gath_cd, tb, cfg.candidate_topk_blocks, nullptr,
                                                        b.cand_mask + static_cast<size_t>(t0) * b.cand_stride,
                                                        b.cand_stride, nb_tot, s);
                        }
                    } else {
                        launch_dsv41_indexer_topk_pos(
                            ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                            x16_sub, qr_sub, nullptr, b.rope_comp,
                            nullptr, t0, sub_pos0, sub_pos0 - causal_off, ratio, tb, cur_clen, 0, cur_topk_cnt,
                            comp_cand_layer, use_cand_layer,
                            cfg.candidate_topk_blocks, cfg.candidate_block_size,
                            b.cand_mask + static_cast<size_t>(t0) * b.cand_stride,
                            b.cand_stride, topk_sub, b.idx_work, b.idx_work_elems, nullptr, s,
                            d_ik_c, d_ik_s, d_qbmin, d_qbmax, d_qb2min, d_qb2max,
                            nullptr, nullptr, 0, nullptr,
                            (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr);
                    }
                }

                float* split_scr = (tb <= 16) ? reinterpret_cast<float*>(ws_[r].exl3_scratch) : nullptr;
                launch_dsv41_sparse_attn_fast(
                    b.q, kv.layer_ring_kv[li], nullptr, lw.attn_sink,
                    (ratio > 0 && cur_topk_cnt > 0 ? topk_sub : nullptr),
                    (ratio > 0 ? cur_topk_cnt : 0),
                    tb, nh_r, cfg.head_dim,
                    sub_pos0, 0, cfg.sliding_window,
                    1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                    b.o_attn, /*ring_mode=*/true, /*bidir_end=*/-1,
                    split_scr, nullptr, pos0 + t0, s, b.kv, pos0,
                    d_ckv_c, d_ckv_s,
                    (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr);

                if (do_pg && t0 == 0 && pg_n > 0) {
                    launch_dsv41_moe_pregate_issue(ws_[r], lw, pg_n, max_pg, s, pg_min_w);
                }
                launch_dsv41_finish_pos(b.o_attn, nullptr, 0.0f, tb * nh_r, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, nullptr, sub_pos0, nh_r, 1, true,
                                        Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

                if (!g_ok && tb == 1) {
                    Exl3GroupOp wop;
                    wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                    for (int g = 0; g < og_r; ++g) {
                        wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                        wop.x[g] = b.o_f16 + static_cast<size_t>(g) * 4096;
                        wop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank;
                    }
                    launch_exl3_group_linear(wop, ws_[r].exl3_scratch, 1, s);
                    launch_exl3_linear(b.wo_parts, ws_[r].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, 1, s);
                } else if (!g_ok && tb <= 8) {
                    k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, tb, og_r), 256, 0, s>>>(b.o_f16, b.wo_cat, tb, og_r, 4096);
                    Exl3GroupOp wop;
                    wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                    for (int g = 0; g < og_r; ++g) {
                        wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                        wop.x[g] = b.wo_cat + static_cast<size_t>(g) * tb * 4096;
                        wop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank;
                    }
                    launch_exl3_group_linear(wop, ws_[r].exl3_scratch, tb, s);
                    k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, og_r), 256, 0, s>>>(
                        b.wo_parts, b.wo_cat, og_r, tb, cfg.o_lora_rank);
                    launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, tb, s);
                } else if (!g_ok) {
                    for (int g = 0; g < og_r; ++g) {
                        HF_CUDA_CHECK(cudaMemcpy2DAsync(
                            b.wo_cat, 4096 * sizeof(half),
                            b.o_f16 + static_cast<size_t>(g) * 4096, og_r * 4096 * sizeof(half),
                            4096 * sizeof(half), tb, cudaMemcpyDeviceToDevice, s));
                        launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, lw.wo_a[g], nullptr,
                                           b.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank, tb, s);
                    }
                    k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, og_r), 256, 0, s>>>(
                        b.wo_parts, b.wo_cat, og_r, tb, cfg.o_lora_rank);
                    launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, lw.wo_b, b.y_f32 + static_cast<size_t>(t0) * H, nullptr, tb, s);
                }
            }

            {
                const int n_ring_w = std::min(T, cfg.sliding_window);
                const int w_off = T - n_ring_w;
                launch_dsv41_write_ring(b.kv + static_cast<size_t>(w_off) * cfg.head_dim,
                                        kv.layer_ring_kv[li], pos0 + w_off, n_ring_w, cfg.head_dim, cfg.sliding_window, s);
            }

            prec(li, 3);
            // Fused wo_a + wo_b + TP=4 AllReduce + HC post-residual update!
            if (g_ok) {
                auto& sl = tp_graphs_[r]->attn_post[li][T - 1];
                tp4_run_graph_slot(sl.exec, sl.state, true, s, [&]() {
                    Exl3GroupOp wop;
                    wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                    if (T == 1) {
                        for (int g = 0; g < og_r; ++g) {
                            wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                            wop.x[g] = b.o_f16 + static_cast<size_t>(g) * 4096;
                            wop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank;
                        }
                        launch_exl3_group_linear(wop, ws_[r].exl3_scratch, 1, s);
                        launch_exl3_linear(b.wo_parts, ws_[r].exl3_scratch, lw.wo_b, b.y_f32, nullptr, 1, s);
                    } else {
                        k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, T, og_r), 256, 0, s>>>(b.o_f16, b.wo_cat, T, og_r, 4096);
                        for (int g = 0; g < og_r; ++g) {
                            wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                            wop.x[g] = b.wo_cat + static_cast<size_t>(g) * T * 4096;
                            wop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank;
                        }
                        launch_exl3_group_linear(wop, ws_[r].exl3_scratch, T, s);
                        k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, T, og_r), 256, 0, s>>>(
                            b.wo_parts, b.wo_cat, og_r, T, cfg.o_lora_rank);
                        launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, lw.wo_b, b.y_f32, nullptr, T, s);
                    }
                    tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.h, b.a_post, b.a_comb, T, hc, s);
                });
            } else if (T <= Dsv41Tp4Comm::kMaxTokensFast) {
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.h, b.a_post, b.a_comb, T, hc, s);
            } else {
                auto taar0 = std::chrono::steady_clock::now();
                tp4_comm_.allreduce_large_host_f32(r, b.y_f32, b.y_f32, T, s, b.x_f32);
                if (do_prof && r == 0 && T > 8) t_aar += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - taar0).count();
                launch_dsv41_hc_post(b.y_f32, b.h, b.a_post, b.a_comb, T, H, hc, b.h, s);
            }
            if (do_prof && r == 0) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_attn += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tat0).count(); }

            prec(li, 4);
            auto tmo0 = std::chrono::steady_clock::now();
            if (ws_[r].dev_moe_ready) {
                if (ws_[r].pf_pending) {
                    HF_CUDA_CHECK(cudaStreamWaitEvent(s, ws_[r].ev_pf_ready, 0));
                    ws_[r].pf_pending = false;
                }
                ws_[r].flush_ptr_patches(s);
            }
            const float solo_ub_alpha = (active_slot_ >= 0 && active_slot_ < kMaxBatchSlots) ? slot_unbound_alpha_[active_slot_] : 0.0f;
            const bool solo_vl_iso = has_vis_toks_ ||
                (active_slot_ >= 0 && active_slot_ < kMaxBatchSlots && slot_has_vision_[active_slot_] != 0);
            bool sidecar_baked_in_graph = false;
            // Sidecar gate_bias pointers stay valid until reload_sidecar_tp4() calls invalidate_tp4_graphs(),
            // so capturing eff_gb inside moe_pre CUDA graph is 100% safe and keeps L20..L39 graphed + async-DMA overlapped!
            if (g_ok && !has_vis_toks_ && dsv41_moe_dev_eligible(ws_[r], lw, false, T, cfg.num_experts_per_tok)) {
                const bool has_any_routed = !lw.expert_vram_ptrs.empty() &&
                    (lw.expert_vram_ptrs[0] != nullptr || (!lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr));
                auto& sl_pre = tp_graphs_[r]->moe_pre[li][T - 1];
                tp4_run_graph_slot(sl_pre.exec, sl_pre.state, true, s, [&]() {
                    launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                              cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                              T, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                              reinterpret_cast<float*>(ws_[r].exl3_scratch));
                    launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
                    launch_dsv41_moe_route(ws_[r].cublas, b.x_f16, lw.gate_weight, eff_gb, cfg.routed_scaling_factor,
                                           T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
                    if (has_any_routed) {
                        // Resolve before shared expert so ev_resolve + cold-expert PCIe DMA overlap
                        // with BOTH shared expert (~45 us/layer) and moe_buckets!
                        launch_dsv41_moe_dev_resolve(
                            ws_[r], lw, false, 0, b.x_f16, b.moe_idx, b.moe_w,
                            T, H, inter_r, cfg.num_experts_per_tok, s);
                    } else {
                        launch_dsv41_moe_dev_shared(ws_[r], lw, b.x_f16, T, inter_r, cfg.swiglu_limit, b.y_f32, s);
                    }
                });
                if (!has_any_routed) { prec(li, 5); prec(li, 6); } else {
                    HF_CUDA_CHECK(cudaEventRecord(ws_[r].ev_resolve, s));
                    HF_CUDA_CHECK(cudaStreamWaitEvent(ws_[r].copy_stream, ws_[r].ev_resolve, 0));
                    HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_moe_miss, ws_[r].d_moe_miss, sizeof(Dsv41DevMoeMiss), cudaMemcpyDeviceToHost, ws_[r].copy_stream));
                    prec(li, 5);
                    const bool bake_sc = core_sidecar_.loaded && !solo_vl_iso && !(unbound_sidecar_.loaded && solo_ub_alpha > 0.0f);
                    auto& sl_bk = tp_graphs_[r]->moe_buckets[li][T - 1][bake_sc ? 1 : 0];
                    tp4_run_graph_slot(sl_bk.exec, sl_bk.state, true, s, [&]() {
                        launch_dsv41_moe_dev_shared(ws_[r], lw, b.x_f16, T, inter_r, cfg.swiglu_limit, b.y_f32, s);
                        launch_dsv41_moe_dev_buckets(
                            ws_[r], lw, false, b.x_f16, T, H, inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
                        if (bake_sc) {
                            apply_dsv41_sidecar_ffn(core_sidecar_, unbound_sidecar_, r, li, b.x_f16, b.y_f32, T, H, 0.25f,
                                                    0.0f, nullptr, s, false, 0u);
                        }
                    });
                    sidecar_baked_in_graph = bake_sc;
                    prec(li, 6);
                    launch_dsv41_moe_dev_drain_cold(ws_[r], lw, b.x_f16, H, inter_r, cfg.swiglu_limit, b.y_f32, s);
                }
            } else {
                launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          T, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
                launch_dsv41_moe_route(ws_[r].cublas, b.x_f16, lw.gate_weight, eff_gb, cfg.routed_scaling_factor,
                                       T, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s,
                                       eff_gbvl, has_vis_toks_ ? b.d_is_vis : nullptr);
                if (r == 0 && record_pf_hist_ && ws_[0].d_pf_hist) {
                    launch_dsv41_accum_pf_hist(b.moe_idx, T, cfg.num_experts_per_tok, cfg.n_routed_experts,
                                               ws_[0].d_pf_hist + static_cast<size_t>(li) * Dsv41GpuExpertLru::kMaxExperts, s);
                }
                prec(li, 5);
                launch_dsv41_moe_forward_dev(ws_[r], lw, false, 0, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                             inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
                prec(li, 6);
            }

            if (!sidecar_baked_in_graph && (core_sidecar_.loaded || (unbound_sidecar_.loaded && solo_ub_alpha > 0.0f))) {
                apply_dsv41_sidecar_ffn(core_sidecar_, unbound_sidecar_, r, li, b.x_f16, b.y_f32, T, H, 0.25f,
                                        solo_ub_alpha, nullptr, s, solo_vl_iso, 0u);
            }
            if (T <= Dsv41Tp4Comm::kMaxTokensFast) {
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.h, b.f_post, b.f_comb, T, hc, s);
            } else {
                auto tmar0 = std::chrono::steady_clock::now();
                tp4_comm_.allreduce_large_host_f32(r, b.y_f32, b.y_f32, T, s, b.x_f32);
                if (do_prof && r == 0 && T > 8) t_mar += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tmar0).count();
                launch_dsv41_hc_post(b.y_f32, b.h, b.f_post, b.f_comb, T, H, hc, b.h, s);
            }
            if (unbound_sidecar_.loaded && solo_ub_alpha > 0.0f) {
                apply_dsv41_sidecar_unbound_proj(unbound_sidecar_, r, li, b.h, T, H, hc, solo_ub_alpha, nullptr, s);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(b.pre, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
            prec(li, 7);
            if (do_prof && r == 0) { HF_CUDA_CHECK(cudaStreamSynchronize(s)); t_moe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tmo0).count(); }
        }
        if (do_eprof && r == 0) {
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            double sum[7] = {};
            for (int li = l_begin; li < l_end_excl; ++li) {
                for (int k = 0; k < 7; ++k) {
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pev[li - l_begin][k], pev[li - l_begin][k + 1]);
                    sum[k] += ms;
                }
                for (int k = 0; k < 8; ++k) cudaEventDestroy(pev[li - l_begin][k]);
            }
            double tot = sum[0]+sum[1]+sum[2]+sum[3]+sum[4]+sum[5]+sum[6];
            std::printf("  [EPROF T=%d] tot=%.2f | eg=%.2f apre=%.2f amid=%.2f apost=%.2f mpre=%.2f mbk=%.2f mcold+ar=%.2f\n",
                        T, tot, sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6]);
        }
        if (do_prof && r == 0) {
            if (T > 8) std::printf("  [TP4 T=%d break] eg=%.1f | attn=%.1f (idx=%.1f aar=%.1f) | moe=%.1f (mar=%.1f) ms\n", T, t_eg, t_attn, t_idx, t_aar, t_moe, t_mar);
            else std::printf("  [TP4 T=%d break] eg=%.2f ms | attn=%.2f ms | moe=%.2f ms (eg_pf=%d)\n", T, t_eg, t_attn, t_moe, eg_use_pf ? 1 : 0);
        }
    });
    if (eg_use_pf) {
        for (int ei = 0; ei < 2; ++ei) {
            for (int t = 0; t < T; ++t) {
                if (eg_pf_use[ei][t]) weights_.engram_reader().wait_batch(eg_pf_use[ei][t]);
            }
        }
    }
    if (T > 8 && weights_.host_expert_count() > 0) {
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].compute_stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].copy_stream));
        }
        sync_dev_moe_tables_tp4();
    }
}

void Dsv41Engine::compute_head_logits_tp4(int T_rows, bool need_all_logits, std::vector<float>& host_logits) {
    const auto& cfg = weights_.config();
    const int n_out = need_all_logits ? T_rows : 1;
    const int t_start = need_all_logits ? 0 : (T_rows - 1);
    host_logits.resize(static_cast<size_t>(n_out) * cfg.vocab_size);

    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        if (n_out > head_logits_cap_) {
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            cudaFree(b.d_logits_local);
            HF_CUDA_CHECK(cudaMalloc(&b.d_logits_local, static_cast<size_t>(n_out) * lv * sizeof(float)));
        }
        launch_dsv41_hc_pre_rmsnorm(b.h + static_cast<size_t>(t_start) * cfg.hc_mult * cfg.hidden_size,
                                    b.pre + static_cast<size_t>(t_start) * cfg.hc_mult,
                                    weights_.tp_final_norm(r), cfg.rms_norm_eps,
                                    n_out, cfg.hidden_size, cfg.hc_mult, nullptr, b.x_f16, s);
        launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), b.d_logits_local, nullptr, n_out, s);
        for (int t = 0; t < n_out; ++t) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                host_logits.data() + static_cast<size_t>(t) * cfg.vocab_size + vo,
                b.d_logits_local + static_cast<size_t>(t) * lv,
                static_cast<size_t>(lv) * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    });
    if (n_out > head_logits_cap_) head_logits_cap_ = n_out;
}

void Dsv41Engine::compute_head_argmax_tp4(int T_rows, bool need_all, std::vector<int32_t>& out_gids) {
    const auto& cfg = weights_.config();
    const int n_out = need_all ? T_rows : 1;
    const int t_start = need_all ? 0 : (T_rows - 1);
    out_gids.resize(n_out);

    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        launch_dsv41_hc_pre_rmsnorm(b.h + static_cast<size_t>(t_start) * cfg.hc_mult * cfg.hidden_size,
                                    b.pre + static_cast<size_t>(t_start) * cfg.hc_mult,
                                    weights_.tp_final_norm(r), cfg.rms_norm_eps,
                                    n_out, cfg.hidden_size, cfg.hc_mult, nullptr, b.x_f16, s);
        launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), b.d_logits_local, nullptr, n_out, s);
        tp4_comm_.argmax_sharded_f32(r, b.d_logits_local, n_out, lv, vo, b.d_argmax_gid, nullptr, s);
        if (r == 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, b.d_argmax_gid, static_cast<size_t>(n_out) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    });
    std::memcpy(out_gids.data(), h_argmax_pin_, static_cast<size_t>(n_out) * sizeof(int32_t));
}


struct Tp4LogitCand {
    float val;
    int32_t gid;
};

__global__ void k_tp4_row_max_and_filter(
    const float* __restrict__ logits, // [T, lv]
    int T, int lv, int vo,
    float delta,                      // keep logits >= row_max - delta
    int cap,                          // max candidates per row per rank
    Tp4LogitCand* __restrict__ out_c, // [T, cap]
    int32_t* __restrict__ out_cnt,    // [T] (exact count; if > cap -> overflow)
    float* __restrict__ out_rmax      // [T]
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + static_cast<size_t>(t) * lv;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < lv; i += blockDim.x) {
        mx = fmaxf(mx, row[i]);
    }
    __shared__ float sm[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = (lane < (blockDim.x >> 5)) ? sm[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) { sm[0] = mx; out_rmax[t] = mx; out_cnt[t] = 0; }
    }
    __syncthreads();
    const float thresh = sm[0] - delta;
    Tp4LogitCand* dst = out_c + static_cast<size_t>(t) * cap;
    for (int i = threadIdx.x; i < lv; i += blockDim.x) {
        const float v = row[i];
        if (v >= thresh) {
            const int slot = atomicAdd(&out_cnt[t], 1);
            if (slot < cap) { dst[slot].val = v; dst[slot].gid = vo + i; }
        }
    }
}

bool Dsv41Engine::compute_head_sample_tp4(
    int T_rows, int max_chk, float temperature, float top_p, int top_k,
    uint64_t& rng_state, const int32_t* drafts, int K,
    std::vector<int32_t>& out_toks
) {
    if (T_rows <= 0 || T_rows > 16 || temperature <= 1e-6f) return false;
    constexpr int kCap = 256;
    const int k = std::clamp(top_k > 0 ? top_k : 40, 1, weights_.config().vocab_size);
    if (k > 128) return false;
    // Any token with logit < global_max - 18*T has exp(-(18)) = 1.5e-8 relative probability.
    const float delta = std::max(18.0f * temperature, 12.0f);

    struct RankScratch {
        Tp4LogitCand cands[16 * kCap];
        int32_t cnt[16];
        float rmax[16];
    };
    static std::mutex s_scr_mu;
    static RankScratch* h_pin[4] = {};
    static RankScratch* d_scr[4] = {};
    {
        std::lock_guard<std::mutex> lk(s_scr_mu);
        for (int r = 0; r < 4; ++r) {
            if (!h_pin[r]) {
                HF_CUDA_CHECK(cudaHostAlloc(&h_pin[r], sizeof(RankScratch), cudaHostAllocPortable));
                HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
                HF_CUDA_CHECK(cudaMalloc(&d_scr[r], sizeof(RankScratch)));
            }
        }
    }

    const auto& cfg = weights_.config();
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, weights_.tp_final_norm(r), cfg.rms_norm_eps,
                                    T_rows, cfg.hidden_size, cfg.hc_mult, nullptr, b.x_f16, s);
        launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), b.d_logits_local, nullptr, T_rows, s);
        k_tp4_row_max_and_filter<<<T_rows, 256, 0, s>>>(
            b.d_logits_local, T_rows, lv, vo, delta, kCap,
            d_scr[r]->cands, d_scr[r]->cnt, d_scr[r]->rmax);
        // Copy only cnt + rmax + active rows' candidates (~8 KB/token instead of 517 KB!)
        HF_CUDA_CHECK(cudaMemcpyAsync(h_pin[r], d_scr[r], sizeof(RankScratch), cudaMemcpyDeviceToHost, s));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    });

    out_toks.assign(T_rows, -1);
    std::vector<Tp4LogitCand> merged;
    merged.reserve(4 * kCap);
    const int n_eval = std::min(T_rows, max_chk + 1);
    for (int t = 0; t < n_eval; ++t) {
        float gmax = -1e30f;
        for (int r = 0; r < 4; ++r) gmax = std::max(gmax, h_pin[r]->rmax[t]);
        const float gthresh = gmax - delta;
        merged.clear();
        for (int r = 0; r < 4; ++r) {
            if (h_pin[r]->rmax[t] < gthresh) continue;
            // If this rank had > kCap tokens within its local delta AND its local floor <= gthresh,
            // it's safe only if cnt <= kCap; otherwise fall back to exact full logits.
            if (h_pin[r]->cnt[t] > kCap) return false;
            const int nc = h_pin[r]->cnt[t];
            const Tp4LogitCand* src = h_pin[r]->cands + static_cast<size_t>(t) * kCap;
            for (int i = 0; i < nc; ++i) {
                if (src[i].val >= gthresh) merged.push_back(src[i]);
            }
        }
        if (merged.empty()) return false;
        const int keep_k = std::min(k, static_cast<int>(merged.size()));
        std::partial_sort(merged.begin(), merged.begin() + keep_k, merged.end(),
                          [](const Tp4LogitCand& a, const Tp4LogitCand& b) {
                              return (a.val != b.val) ? (a.val > b.val) : (a.gid < b.gid);
                          });
        const float inv_t = 1.0f / temperature;
        double probs[128];
        double sum = 0.0;
        for (int i = 0; i < keep_k; ++i) {
            probs[i] = std::exp(static_cast<double>(merged[i].val - gmax) * inv_t);
            sum += probs[i];
        }
        double cum = 0.0;
        int keep = keep_k;
        for (int i = 0; i < keep_k; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>((rng_state >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
        double rv = u * cum;
        int32_t chosen = merged[0].gid;
        for (int i = 0; i < keep; ++i) {
            rv -= probs[i];
            if (rv <= 0.0) { chosen = merged[i].gid; break; }
        }
        out_toks[t] = chosen;
        // Stop early once we hit the first rejected draft token!
        if (drafts && t < K && chosen != drafts[t]) break;
    }
    return true;
}

__global__ void k_tp4_row_max_and_filter_v2(
    const float* __restrict__ logits, // [T, lv]
    int T, int lv, int vo,
    const float* __restrict__ d_delta, // [T]: <= 0 means greedy (skip filter)
    int cap,
    Tp4LogitCand* __restrict__ out_c,  // [T, cap]
    int32_t* __restrict__ out_cnt,     // [T]
    float* __restrict__ out_rmax,      // [T]
    int32_t* __restrict__ out_rarg     // [T]
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float* row = logits + static_cast<size_t>(t) * lv;
    float mx = -1e30f;
    int32_t arg = 0;
    for (int i = threadIdx.x; i < lv; i += blockDim.x) {
        const float v = row[i];
        if (v > mx || (v == mx && i < arg)) { mx = v; arg = i; }
    }
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, arg, off);
        if (ov > mx || (ov == mx && oi < arg)) { mx = ov; arg = oi; }
    }
    if (lane == 0) { sm_v[warp] = mx; sm_i[warp] = arg; }
    __syncthreads();
    if (warp == 0) {
        mx  = (lane < (blockDim.x >> 5)) ? sm_v[lane] : -1e30f;
        arg = (lane < (blockDim.x >> 5)) ? sm_i[lane] : 0x7FFFFFFF;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, arg, off);
            if (ov > mx || (ov == mx && oi < arg)) { mx = ov; arg = oi; }
        }
        if (lane == 0) {
            sm_v[0] = mx;
            out_rmax[t] = mx;
            out_rarg[t] = vo + arg;
            out_cnt[t] = 0;
        }
    }
    __syncthreads();
    const float delta = d_delta[t];
    if (delta <= 0.0f) return;
    const float thresh = sm_v[0] - delta;
    Tp4LogitCand* dst = out_c + static_cast<size_t>(t) * cap;
    for (int i = threadIdx.x; i < lv; i += blockDim.x) {
        const float v = row[i];
        if (v >= thresh) {
            const int slot = atomicAdd(&out_cnt[t], 1);
            if (slot < cap) { dst[slot].val = v; dst[slot].gid = vo + i; }
        }
    }
}

__global__ void k_tp4_apply_row_logit_bias(
    float* __restrict__ logits_local, int M_rows, int lv, int vo,
    const int32_t* __restrict__ row_tok, const float* __restrict__ row_bias
) {
    const int m = threadIdx.x;
    if (m >= M_rows) return;
    const int32_t tk = row_tok[m];
    const float b = row_bias[m];
    if (tk >= 0 && b != 0.0f) {
        if (tk >= vo && tk < vo + lv) {
            logits_local[static_cast<size_t>(m) * lv + (tk - vo)] += b;
        }
        // Co-suppress EOS (id=1) while holding </think> open (b < 0) to prevent premature ThinkLeakGuard bypass.
        if (b < 0.0f && 1 >= vo && 1 < vo + lv && tk != 1) {
            logits_local[static_cast<size_t>(m) * lv + (1 - vo)] += b;
        }
    }
}

void Dsv41Engine::compute_head_sample_ragged_tp4(
    int M_rows, int B,
    const int32_t* slot_off, const int32_t* slot_len,
    const float* slot_temp, const float* slot_top_p, const int* slot_top_k,
    const float* slot_min_p,
    uint64_t* const* slot_rng, const int32_t* const* slot_drafts,
    std::vector<int32_t>& out_toks,
    const int32_t* slot_sup_tok, const float* slot_sup_bias,
    const uint32_t* const* slot_grammar_mask, const int* slot_forced_cnt,
    const int* slot_grammar_stride
) {
    out_toks.assign(M_rows, -1);
    if (M_rows <= 0 || B <= 0 || M_rows > 32) return;

    bool any_sup = false;
    if (slot_sup_tok && slot_sup_bias) {
        for (int b = 0; b < B; ++b) {
            if (slot_sup_tok[b] >= 0 && std::fabs(slot_sup_bias[b]) > 1e-6f) { any_sup = true; break; }
        }
    }
    bool any_grammar = false;
    if (slot_grammar_mask) {
        for (int b = 0; b < B; ++b) {
            if (slot_grammar_mask[b] != nullptr) { any_grammar = true; break; }
        }
    }
    bool all_greedy = !any_sup && !any_grammar;
    for (int b = 0; b < B && all_greedy; ++b) {
        if (slot_temp[b] > 1e-6f) { all_greedy = false; break; }
    }
    if (all_greedy) {
        compute_head_argmax_tp4(M_rows, true, out_toks);
        return;
    }

    constexpr int kCap = 256;
    // Place per-row metadata BEFORE `cands[32 * kCap]` so D2H copies only active `M_rows` rows (~8-12 KB instead of 66 KB)!
    struct RankScratch32 {
        int32_t cnt[32];
        float rmax[32];
        int32_t rarg[32];
        Tp4LogitCand cands[32 * kCap];
        float delta[32];
        int32_t sup_tok[32];
        float sup_bias[32];
    };
    static std::mutex s_scr32_mu;
    static RankScratch32* h_pin32[4] = {};
    static RankScratch32* d_scr32[4] = {};
    {
        std::lock_guard<std::mutex> lk(s_scr32_mu);
        for (int r = 0; r < 4; ++r) {
            if (!h_pin32[r]) {
                HF_CUDA_CHECK(cudaHostAlloc(&h_pin32[r], sizeof(RankScratch32), cudaHostAllocPortable));
                HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
                HF_CUDA_CHECK(cudaMalloc(&d_scr32[r], sizeof(RankScratch32)));
            }
        }
    }

    static const bool grammar_gpu_fast = !(std::getenv("NEFON_DSV41_GRAMMAR_GPU_FAST") && std::getenv("NEFON_DSV41_GRAMMAR_GPU_FAST")[0] == '0');
    const auto& cfg = weights_.config();
    const int vocab = cfg.vocab_size;
    float h_delta[32] = {};
    bool need_cands = false;
    for (int b = 0; b < B; ++b) {
        const bool has_gm = (slot_grammar_mask && slot_grammar_mask[b] != nullptr);
        const float dval = (slot_temp[b] > 1e-6f)
            ? std::max(18.0f * slot_temp[b], 12.0f)
            : ((has_gm && grammar_gpu_fast) ? 12.0f : 0.0f);
        if (dval > 0.0f) need_cands = true;
        for (int lt = 0; lt < slot_len[b]; ++lt) h_delta[slot_off[b] + lt] = dval;
    }
    int32_t h_sup_tok[32];
    float h_sup_bias[32];
    for (int m = 0; m < M_rows; ++m) { h_sup_tok[m] = -1; h_sup_bias[m] = 0.0f; }
    if (any_sup) {
        for (int b = 0; b < B; ++b) {
            for (int lt = 0; lt < slot_len[b]; ++lt) {
                h_sup_tok[slot_off[b] + lt] = slot_sup_tok[b];
                h_sup_bias[slot_off[b] + lt] = slot_sup_bias[b];
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        std::memcpy(h_pin32[r]->delta, h_delta, static_cast<size_t>(M_rows) * sizeof(float));
        std::memcpy(h_pin32[r]->sup_tok, h_sup_tok, static_cast<size_t>(M_rows) * sizeof(int32_t));
        std::memcpy(h_pin32[r]->sup_bias, h_sup_bias, static_cast<size_t>(M_rows) * sizeof(float));
    }

    const size_t copy_bytes = need_cands
        ? (offsetof(RankScratch32, cands) + static_cast<size_t>(M_rows) * kCap * sizeof(Tp4LogitCand))
        : offsetof(RankScratch32, cands);
    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto s = ws_[r].compute_stream;
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        launch_dsv41_hc_pre_rmsnorm(gb.h, gb.pre, weights_.tp_final_norm(r), cfg.rms_norm_eps,
                                    M_rows, cfg.hidden_size, cfg.hc_mult, nullptr, gb.x_f16, s);
        launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), gb.d_logits_local, nullptr, M_rows, s);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_scr32[r]->delta, h_pin32[r]->delta, static_cast<size_t>(M_rows) * sizeof(float), cudaMemcpyHostToDevice, s));
        if (any_sup) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_scr32[r]->sup_tok, h_pin32[r]->sup_tok, static_cast<size_t>(M_rows) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_scr32[r]->sup_bias, h_pin32[r]->sup_bias, static_cast<size_t>(M_rows) * sizeof(float), cudaMemcpyHostToDevice, s));
            k_tp4_apply_row_logit_bias<<<1, M_rows, 0, s>>>(gb.d_logits_local, M_rows, lv, vo, d_scr32[r]->sup_tok, d_scr32[r]->sup_bias);
        }
        k_tp4_row_max_and_filter_v2<<<M_rows, 256, 0, s>>>(
            gb.d_logits_local, M_rows, lv, vo, d_scr32[r]->delta, kCap,
            d_scr32[r]->cands, d_scr32[r]->cnt, d_scr32[r]->rmax, d_scr32[r]->rarg);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_pin32[r], d_scr32[r], copy_bytes, cudaMemcpyDeviceToHost, s));
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
    });

    std::vector<Tp4LogitCand> merged;
    merged.reserve(4 * kCap);
    std::vector<float> fallback_row;

    auto sample_fallback_row = [&](int m, float temp, float top_p, int top_k, float min_p, uint64_t& rng, const uint32_t* gmask = nullptr) -> int32_t {
        fallback_row.resize(static_cast<size_t>(vocab));
        run_tp4_parallel([&](int r) {
            const int lv = Dsv41Weights::tp_vocab_size(r);
            const int vo = Dsv41Weights::tp_vocab_offset(r);
            auto s = ws_[r].compute_stream;
            HF_CUDA_CHECK(cudaMemcpyAsync(fallback_row.data() + vo,
                                          gb_[r].d_logits_local + static_cast<size_t>(m) * lv,
                                          static_cast<size_t>(lv) * sizeof(float), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
        });
        if (gmask) {
            return static_cast<int32_t>(hf::sample_masked_token(fallback_row.data(), vocab, gmask, temp, top_p, top_k, rng));
        }
        return sample_logits(fallback_row.data(), vocab, temp, top_p, top_k, rng, min_p);
    };

    for (int b = 0; b < B; ++b) {
        const float temp = slot_temp[b];
        const float top_p = slot_top_p[b];
        const float min_p = slot_min_p ? slot_min_p[b] : 0.0f;
        const int eff_k = std::clamp(slot_top_k[b] > 0 ? slot_top_k[b] : 40, 1, vocab);
        const int off = slot_off[b];
        const int len = slot_len[b];
        const int32_t* dr = slot_drafts ? slot_drafts[b] : nullptr;
        const uint32_t* gmask = slot_grammar_mask ? slot_grammar_mask[b] : nullptr;
        const int gstride = (gmask && slot_grammar_stride) ? std::max(0, slot_grammar_stride[b]) : 0;
        const int fcnt = (gmask && slot_forced_cnt) ? std::max(0, slot_forced_cnt[b]) : 0;
        uint64_t dummy_rng = 0x9e3779b97f4a7c15ULL;
        uint64_t& rng = slot_rng[b] ? *slot_rng[b] : dummy_rng;

        for (int lt = 0; lt < len; ++lt) {
            const int m = off + lt;
            if (gmask && lt < fcnt && dr) {
                out_toks[m] = dr[lt];
                continue;
            }
            const uint32_t* row_gm = gmask ? ((gstride > 0) ? (gmask + static_cast<size_t>(lt) * gstride) : gmask) : nullptr;
            int32_t chosen = 0;
            if (row_gm) {
                auto gm_ok = [row_gm, vocab](int32_t gid) noexcept {
                    return gid >= 0 && gid < vocab && (((row_gm[gid >> 5] >> (gid & 31)) & 1u) != 0u);
                };
                bool solved_fast = false;
                if (grammar_gpu_fast) {
                    float gmax = -1e30f;
                    int32_t best_id = 0x7FFFFFFF;
                    for (int r = 0; r < 4; ++r) {
                        const float rv = h_pin32[r]->rmax[m];
                        const int32_t ri = h_pin32[r]->rarg[m];
                        if (rv > gmax || (rv == gmax && ri < best_id)) { gmax = rv; best_id = ri; }
                    }
                    if (temp <= 1e-6f) {
                        if (gm_ok(best_id)) {
                            chosen = best_id;
                            solved_fast = true;
                        } else {
                            // Scan GPU top-256 candidates within gmax - delta: guaranteed exact global masked argmax if non-empty & no overflow!
                            const float gthresh = gmax - h_delta[m];
                            bool ovf = false;
                            float bv = -1e30f;
                            int32_t bi = -1;
                            for (int r = 0; r < 4; ++r) {
                                if (h_pin32[r]->rmax[m] < gthresh) continue;
                                if (h_pin32[r]->cnt[m] > kCap) { ovf = true; break; }
                                const int nc = h_pin32[r]->cnt[m];
                                const Tp4LogitCand* src = h_pin32[r]->cands + static_cast<size_t>(m) * kCap;
                                for (int i = 0; i < nc; ++i) {
                                    if (src[i].val >= gthresh && gm_ok(src[i].gid)) {
                                        if (bi < 0 || src[i].val > bv || (src[i].val == bv && src[i].gid < bi)) {
                                            bv = src[i].val; bi = src[i].gid;
                                        }
                                    }
                                }
                            }
                            if (!ovf && bi >= 0) { chosen = bi; solved_fast = true; }
                        }
                    } else if (eff_k <= 128) {
                        const float gthresh = gmax - h_delta[m];
                        bool ovf = false;
                        merged.clear();
                        for (int r = 0; r < 4; ++r) {
                            if (h_pin32[r]->rmax[m] < gthresh) continue;
                            if (h_pin32[r]->cnt[m] > kCap) { ovf = true; break; }
                            const int nc = h_pin32[r]->cnt[m];
                            const Tp4LogitCand* src = h_pin32[r]->cands + static_cast<size_t>(m) * kCap;
                            for (int i = 0; i < nc; ++i) {
                                if (src[i].val >= gthresh && gm_ok(src[i].gid)) merged.push_back(src[i]);
                            }
                        }
                        if (!ovf && !merged.empty()) {
                            const int keep_k = std::min(eff_k, static_cast<int>(merged.size()));
                            std::partial_sort(merged.begin(), merged.begin() + keep_k, merged.end(),
                                              [](const Tp4LogitCand& a, const Tp4LogitCand& c) {
                                                  return (a.val != c.val) ? (a.val > c.val) : (a.gid < c.gid);
                                              });
                            const float m_max = merged[0].val;
                            // Exact iff all allowed tokens within 18*T of m_max were captured (m_max - 18*T >= gthresh)
                            if (m_max - 18.0f * temp >= gthresh - 1e-3f) {
                                const float inv_t = 1.0f / temp;
                                double probs[128];
                                double sum = 0.0;
                                for (int i = 0; i < keep_k; ++i) {
                                    probs[i] = std::exp(static_cast<double>(merged[i].val - m_max) * inv_t);
                                    sum += probs[i];
                                }
                                double cum = 0.0;
                                int keep = keep_k;
                                for (int i = 0; i < keep_k; ++i) {
                                    probs[i] /= sum;
                                    cum += probs[i];
                                    if (cum >= top_p) { keep = i + 1; break; }
                                }
                                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                                const double u = static_cast<double>((rng >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
                                double rv = u * cum;
                                chosen = merged[0].gid;
                                for (int i = 0; i < keep; ++i) {
                                    rv -= probs[i];
                                    if (rv <= 0.0) { chosen = merged[i].gid; break; }
                                }
                                solved_fast = true;
                            }
                        }
                    }
                }
                if (!solved_fast) {
                    chosen = sample_fallback_row(m, temp, top_p, eff_k, min_p, rng, row_gm);
                }
            } else if (temp <= 1e-6f) {
                float best_v = -1e30f;
                int32_t best_id = 0x7FFFFFFF;
                for (int r = 0; r < 4; ++r) {
                    const float rv = h_pin32[r]->rmax[m];
                    const int32_t ri = h_pin32[r]->rarg[m];
                    if (rv > best_v || (rv == best_v && ri < best_id)) { best_v = rv; best_id = ri; }
                }
                chosen = best_id;
            } else {
                const float delta = h_delta[m];
                float gmax = -1e30f;
                for (int r = 0; r < 4; ++r) gmax = std::max(gmax, h_pin32[r]->rmax[m]);
                const float gthresh = gmax - delta;
                bool overflow = (eff_k > 128);
                if (!overflow) {
                    merged.clear();
                    for (int r = 0; r < 4; ++r) {
                        if (h_pin32[r]->rmax[m] < gthresh) continue;
                        if (h_pin32[r]->cnt[m] > kCap) { overflow = true; break; }
                        const int nc = h_pin32[r]->cnt[m];
                        const Tp4LogitCand* src = h_pin32[r]->cands + static_cast<size_t>(m) * kCap;
                        for (int i = 0; i < nc; ++i) {
                            if (src[i].val >= gthresh) merged.push_back(src[i]);
                        }
                    }
                    if (merged.empty()) overflow = true;
                }
                if (overflow) {
                    chosen = sample_fallback_row(m, temp, top_p, slot_top_k[b], min_p, rng);
                } else {
                    const int keep_k = std::min(eff_k, static_cast<int>(merged.size()));
                    std::partial_sort(merged.begin(), merged.begin() + keep_k, merged.end(),
                                      [](const Tp4LogitCand& a, const Tp4LogitCand& c) {
                                          return (a.val != c.val) ? (a.val > c.val) : (a.gid < c.gid);
                                      });
                    const float inv_t = 1.0f / temp;
                    double probs[128];
                    double sum = 0.0;
                    for (int i = 0; i < keep_k; ++i) {
                        probs[i] = std::exp(static_cast<double>(merged[i].val - gmax) * inv_t);
                        sum += probs[i];
                    }
                    for (int i = 0; i < keep_k; ++i) probs[i] /= sum;
                    const double p_cut = (min_p > 0.0f) ? (probs[0] * static_cast<double>(min_p)) : 0.0;
                    double cum = 0.0;
                    int keep = keep_k;
                    for (int i = 0; i < keep_k; ++i) {
                        if (i > 0 && p_cut > 0.0 && probs[i] < p_cut) { keep = i; break; }
                        cum += probs[i];
                        if (cum >= top_p) { keep = i + 1; break; }
                    }
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    const double u = static_cast<double>((rng >> 11) & ((1ULL << 53) - 1)) / static_cast<double>(1ULL << 53);
                    double rv = u * cum;
                    chosen = merged[0].gid;
                    for (int i = 0; i < keep; ++i) {
                        rv -= probs[i];
                        if (rv <= 0.0) { chosen = merged[i].gid; break; }
                    }
                }
            }
            out_toks[m] = chosen;
            if (dr && lt < len - 1 && chosen != dr[lt]) break;
        }
    }
}

void Dsv41Engine::prefill_causal_cone_tp4(const int32_t* tokens, int N, std::vector<float>& last_logits) {
    if (N <= 0) return;
    if (N > 8) ensure_ephemeral_tp4(false);
    if (kv_.pos + N > opts_.max_seq_len) {
        throw std::runtime_error("Dsv41Engine::prefill_causal_cone_tp4: sequence exceeds max_seq_len");
    }
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int pos_start = kv_.pos;
    // L21..L39 (19 layers) own ZERO long-range KV; only the last 128 + (39 - li) * 127 tokens
    // can causally affect the final logit & final 128-token sliding rings & DSpark taps.
    constexpr int kConeBase = 128 + 18 * 127; // 2414
    const int chunk = std::max(kConeBase, opts_.prefill_chunk);

    if (static_cast<int>(token_history_.size()) < pos_start) token_history_.resize(pos_start, tokenizer_.pad_token_id());
    token_history_.resize(pos_start + N);
    for (int i = 0; i < N; ++i) token_history_[pos_start + i] = tokens[i];

    // Partition [0, N) into chunks <= chunk such that the LAST chunk has size >= kConeBase (when N >= kConeBase).
    std::vector<std::pair<int, int>> chunks;
    for (int p = 0; p < N; ) {
        const int rem = N - p;
        if (rem <= chunk) {
            chunks.emplace_back(p, rem);
            break;
        }
        if (rem < chunk + kConeBase) {
            const int second = std::min(chunk, kConeBase + (rem - kConeBase) / 2);
            const int first = rem - second;
            chunks.emplace_back(p, first);
            chunks.emplace_back(p + first, second);
            break;
        }
        chunks.emplace_back(p, chunk);
        p += chunk;
    }

    const __nv_bfloat16* he = weights_.host_embed_weight();
    // Stage 1: Exact L0..L20 across ALL N tokens (100% populated ckv/ik at L2, L8, L14, L20 for multi-turn!)
    int tb_last = 0;
    bool last_chunk_any_vis = false;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const int c0 = chunks[ci].first;
        const int tb = chunks[ci].second;
        const bool is_last_chunk = (ci + 1 == chunks.size());
        bool any_vis = false;
        for (int i = 0; i < tb; ++i) {
            const __nv_bfloat16* src = he + static_cast<size_t>(tokens[c0 + i]) * H;
            uint8_t is_v = 0;
            if (!embed_override_map_.empty()) {
                auto it = embed_override_map_.find(pos_start + c0 + i);
                if (it != embed_override_map_.end()) { src = it->second; is_v = 1; any_vis = true; }
            }
            h_is_vis_stage_[i] = is_v;
            std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * H, src, static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        }
        const size_t eb = static_cast<size_t>(tb) * H * sizeof(__nv_bfloat16);
        run_tp4_parallel([&](int r) {
            auto& b = gb_[r];
            auto s = ws_[r].compute_stream;
            HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, eb, cudaMemcpyHostToDevice, s));
            if (any_vis) HF_CUDA_CHECK(cudaMemcpyAsync(b.d_is_vis, h_is_vis_stage_, static_cast<size_t>(tb), cudaMemcpyHostToDevice, s));
            launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.h, b.pre, tb, H, hc, s);
        });
        has_vis_toks_ = any_vis;
        record_pf_hist_ = is_last_chunk;
        run_layer_range_tp4(0, 21, tb, pos_start + c0, false, /*need_cand_out=*/is_last_chunk);
        record_pf_hist_ = false;
        has_vis_toks_ = false;
        const int end_pos = pos_start + c0 + tb;
        if (!is_last_chunk && (end_pos & 1) == 0 && (end_pos % 2048 == 0)) {
            capture_mid_ckpt_tp4(end_pos);
        }
        tb_last = tb;
        last_chunk_any_vis = any_vis;
    }

    // Stage 2: Exact Progressive Causal-Cone on L21..L39 (2414 -> 128) via zero-copy pointer windowing
    // Save base buffer pointers on all 4 ranks and advance to the exact tail of the last chunk.
    float*   orig_h[4];
    float*   orig_pre[4];
    uint8_t* orig_cand[4];
    int32_t* orig_topk[4];
    uint8_t* orig_is_vis[4];
    for (int r = 0; r < 4; ++r) {
        orig_h[r]      = gb_[r].h;
        orig_pre[r]    = gb_[r].pre;
        orig_cand[r]   = gb_[r].cand_mask;
        orig_topk[r]   = gb_[r].topk_idx;
        orig_is_vis[r] = gb_[r].d_is_vis;
    }
    int cur_tail = tb_last;
    int cur_off = 0;
    int final_tail = tb_last;
    has_vis_toks_ = last_chunk_any_vis;
    try {
        for (int li = 21; li < cfg.num_hidden_layers; ++li) {
            const int need = std::min(tb_last, 128 + (cfg.num_hidden_layers - 1 - li) * 127);
            const int delta = cur_tail - need;
            if (delta > 0) {
                cur_off += delta;
                cur_tail = need;
                for (int r = 0; r < 4; ++r) {
                    gb_[r].h         = orig_h[r]      + static_cast<size_t>(cur_off) * hc * H;
                    gb_[r].pre       = orig_pre[r]    + static_cast<size_t>(cur_off) * hc;
                    gb_[r].cand_mask = orig_cand[r]   + static_cast<size_t>(cur_off) * gb_[r].cand_stride;
                    gb_[r].topk_idx  = orig_topk[r]   + static_cast<size_t>(cur_off) * cfg.index_topk;
                    gb_[r].d_is_vis  = orig_is_vis[r] + static_cast<size_t>(cur_off);
                }
            }
            const bool cap_taps = (li >= 37);
            record_pf_hist_ = true;
            run_layer_range_tp4(li, li + 1, cur_tail, pos_start + N - cur_tail, cap_taps);
            record_pf_hist_ = false;
            final_tail = cur_tail;
        }
        kv_.pos = pos_start + N;
        for (int r = 0; r < 4; ++r) tp_kv_[r].pos = kv_.pos;
        compute_head_logits_tp4(final_tail, false, last_logits);
    } catch (...) {
        record_pf_hist_ = false;
        has_vis_toks_ = false;
        for (int r = 0; r < 4; ++r) {
            gb_[r].h = orig_h[r]; gb_[r].pre = orig_pre[r]; gb_[r].cand_mask = orig_cand[r]; gb_[r].topk_idx = orig_topk[r]; gb_[r].d_is_vis = orig_is_vis[r];
        }
        throw;
    }
    has_vis_toks_ = false;
    for (int r = 0; r < 4; ++r) {
        gb_[r].h = orig_h[r]; gb_[r].pre = orig_pre[r]; gb_[r].cand_mask = orig_cand[r]; gb_[r].topk_idx = orig_topk[r]; gb_[r].d_is_vis = orig_is_vis[r];
    }

    if (opts_.enable_dspark && weights_.num_mtp_layers() == 3) {
        const int n_seed = std::min({final_tail, tap_cap_, 128});
        dspark_seed_tp4(pos_start + N - n_seed, n_seed, 0);
    }
}

void Dsv41Engine::ensure_ephemeral_tp4(bool enable) {
    if (!weights_.is_tp() || ws_.empty() || !ws_[0].dev_moe_ready) return;
    if (ws_[0].lru.total_capacity <= ws_[0].lru.base_capacity) return;
    if (ws_[0].lru.ephemeral_enabled == enable) return;
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].compute_stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].copy_stream));
        if (ws_[r].prefetch_stream) HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].prefetch_stream));
        ws_[r].pf_pending = false;
        ws_[r].ptr_patches.count = 0;
        ws_[r].lru.set_ephemeral_enabled(enable);
    }
    sync_dev_moe_tables_tp4();
}

void Dsv41Engine::warm_cache_from_prefill_tp4(bool fresh_prompt) {
    ensure_ephemeral_tp4(true);
    if (!pf_hist_valid_ || !weights_.is_tp() || ws_.empty() || !ws_[0].dev_moe_ready || !ws_[0].d_pf_hist || !ws_[0].h_pf_hist) {
        pf_hist_valid_ = false;
        return;
    }
    pf_hist_valid_ = false;
    const int cap = std::min({ws_[0].lru.capacity, ws_[1].lru.capacity, ws_[2].lru.capacity, ws_[3].lru.capacity});
    if (cap <= 4 || weights_.host_expert_count() == 0) return;
    int env_max_warm = -1;
    if (const char* pw = std::getenv("NEFON_DSV41_PREFILL_WARM"); pw && pw[0] != 0) {
        env_max_warm = std::max(0, std::atoi(pw));
        if (env_max_warm <= 0) return;
    }

    constexpr int kML = Dsv41GpuExpertLru::kMaxLayers;
    constexpr int kME = Dsv41GpuExpertLru::kMaxExperts;
    const int nl = weights_.config().num_hidden_layers;
    const int E  = weights_.config().n_routed_experts;

    HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
    HF_CUDA_CHECK(cudaMemcpyAsync(ws_[0].h_pf_hist, ws_[0].d_pf_hist,
                                  static_cast<size_t>(kML) * kME * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, ws_[0].compute_stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(ws_[0].compute_stream));

    struct Cand { double score; int li; int e; uint32_t cnt; };
    std::vector<Cand> cands;
    cands.reserve(512);
    int strong_cnt = 0;
    for (int li = 0; li < nl; ++li) {
        const auto& lw0 = weights_.tp_layer(0, li);
        const uint32_t* row = ws_[0].h_pf_hist + static_cast<size_t>(li) * kME;
        for (int e = 0; e < E; ++e) {
            if (row[e] >= 8u && lw0.expert_vram_ptrs[e] == nullptr && lw0.expert_host_ptrs[e] != nullptr) {
                ++strong_cnt;
            }
        }
    }
    // On already-warm prompts (few recurring cold experts), only warm experts hit >= 2x in the
    // recent tail (c >= 8); on cold domains (strong_cnt >= 16), also include c >= 4 candidates.
    const uint32_t min_c = (strong_cnt >= 16) ? 4u : 8u;
    const int default_cap = (strong_cnt >= 48) ? 224 : ((strong_cnt >= 16) ? 128 : 48);
    int max_warm = (env_max_warm >= 0) ? env_max_warm : std::min(cap / 2, default_cap);
    max_warm = std::min(max_warm, cap - 4);
    if (max_warm <= 0) return;

    for (int li = 0; li < nl; ++li) {
        const auto& lw0 = weights_.tp_layer(0, li);
        const double inv_b = 1.0 / static_cast<double>(std::max<size_t>(1, lw0.expert_layout.total_bytes));
        const uint32_t* row = ws_[0].h_pf_hist + static_cast<size_t>(li) * kME;
        for (int e = 0; e < E; ++e) {
            const uint32_t c = row[e];
            if (c >= min_c && lw0.expert_vram_ptrs[e] == nullptr && lw0.expert_host_ptrs[e] != nullptr) {
                cands.push_back({static_cast<double>(c) * inv_b, li, e, c});
            }
        }
    }
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return (a.li != b.li) ? (a.li < b.li) : (a.e < b.e);
    });
    if (static_cast<int>(cands.size()) > max_warm) cands.resize(max_warm);
    const bool do_age = fresh_prompt && (strong_cnt >= 24);

    run_tp4_parallel([&](int r) {
        auto& ws = ws_[r];
        auto s = ws.compute_stream;
        HF_CUDA_CHECK(cudaStreamSynchronize(s));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws.copy_stream));
        ws.pf_pending = false;
        if (do_age) ws.lru.age_freqs();
        int issued = 0;
        for (const auto& cd : cands) {
            const auto& lw = weights_.tp_layer(r, cd.li);
            const uint8_t* hptr = lw.expert_host_ptrs[cd.e];
            if (!hptr) continue;
            const uint16_t boost = static_cast<uint16_t>(std::min<uint32_t>(16u, cd.cnt / 4u));
            ws.lru.boost_freq(cd.li, cd.e, boost);
            if (ws.lru.touch_slot(cd.li, cd.e) >= 0) continue;
            int ev_l = -1, ev_e = -1;
            const int slot = ws.lru.acquire_slot_evict_skip(cd.li, cd.e, -1, &ev_l, &ev_e);
            if (slot < 0) break;
            if (ws.lru.use_s3fifo && slot < static_cast<int>(ws.lru.slot_freq.size())) {
                ws.lru.slot_freq[slot] = std::max<uint8_t>(ws.lru.slot_freq[slot], 2u);
            }
            if (ev_l >= 0) ws.queue_ptr_patch(ev_l, ev_e, nullptr, s);
            ws.queue_ptr_patch(cd.li, cd.e, ws.lru.slot_ptr(slot), s);
            HF_CUDA_CHECK(cudaMemcpyAsync(ws.lru.slot_ptr(slot), hptr,
                                          lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
            ++issued;
        }
        if (issued > 0 || ws.ptr_patches.count > 0) {
            ws.flush_ptr_patches(s);
        }
        if (issued > 0) {
            // Finish prefill-warm DMAs before returning so decode step 1 does not stall waiting
            // across ranks on DDR4-bound H2D traffic (and prefill_ms reflects warm cost).
            HF_CUDA_CHECK(cudaStreamSynchronize(ws.copy_stream));
            ws.pf_pending = false;
        }
    });
}

void Dsv41Engine::forward_trunk_tp4(
    const int32_t* tokens, int T, bool need_all_logits,
    std::vector<float>* host_logits, int max_layer_excl, bool capture_dspark_taps
) {
    if (T <= 0) return;
    ensure_ephemeral_tp4(T <= 8);
    if (kv_.pos + T > opts_.max_seq_len) throw std::runtime_error("Dsv41Engine::forward_trunk_tp4: sequence exceeds max_seq_len");
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int nl_end = (max_layer_excl > 0 && max_layer_excl <= cfg.num_hidden_layers) ? max_layer_excl : cfg.num_hidden_layers;

    if (static_cast<int>(token_history_.size()) < kv_.pos) token_history_.resize(kv_.pos, tokenizer_.pad_token_id());
    token_history_.resize(kv_.pos + T);
    for (int i = 0; i < T; ++i) token_history_[kv_.pos + i] = tokens[i];

    // Gather BF16 embeddings from pinned host table into h_embed_stage_ and broadcast H2D to all 4 GPUs
    const __nv_bfloat16* he = weights_.host_embed_weight();
    bool any_vis = false;
    for (int i = 0; i < T; ++i) {
        const __nv_bfloat16* src = he + static_cast<size_t>(tokens[i]) * H;
        uint8_t is_v = 0;
        if (!embed_override_map_.empty()) {
            auto it = embed_override_map_.find(kv_.pos + i);
            if (it != embed_override_map_.end()) { src = it->second; is_v = 1; any_vis = true; }
        }
        h_is_vis_stage_[i] = is_v;
        std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * H, src, static_cast<size_t>(H) * sizeof(__nv_bfloat16));
    }
    const size_t eb = static_cast<size_t>(T) * H * sizeof(__nv_bfloat16);
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, eb, cudaMemcpyHostToDevice, s));
        if (any_vis) HF_CUDA_CHECK(cudaMemcpyAsync(b.d_is_vis, h_is_vis_stage_, static_cast<size_t>(T), cudaMemcpyHostToDevice, s));
        launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.h, b.pre, T, H, cfg.hc_mult, s);
    });

    has_vis_toks_ = any_vis;
    run_layer_range_tp4(0, nl_end, T, kv_.pos, capture_dspark_taps);
    has_vis_toks_ = false;
    kv_.pos += T;
    for (int r = 0; r < 4; ++r) tp_kv_[r].pos = kv_.pos;

    if (host_logits != nullptr && nl_end == cfg.num_hidden_layers) {
        compute_head_logits_tp4(T, need_all_logits, *host_logits);
    }
}

void Dsv41Engine::dspark_seed_tp4(int p0, int n_rows, int tap_row_offset) {
    if (n_rows > 8) ensure_ephemeral_tp4(false);
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3 || n_rows <= 0) return;
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto& kv = tp_kv_[r];
        auto s = ws_[r].compute_stream;
        const auto& m0 = weights_.tp_mtp_layer(r, 0);
        const float* taps_ptr = b.d_taps + static_cast<size_t>(tap_row_offset) * 3 * H;
        launch_dsv41_f32_to_f16(taps_ptr, b.x_f16, static_cast<size_t>(n_rows) * 3 * H, s);
        launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, m0.main_proj, b.d_ds_main_x, nullptr, n_rows, s);
        launch_dsv41_finish(b.d_ds_main_x, m0.main_norm, cfg.rms_norm_eps, n_rows, H, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, b.x_f16, s);
        const float* fc = reinterpret_cast<const float*>(b.rope_win);
        for (int mb = 0; mb < 3; ++mb) {
            const auto& mw = weights_.tp_mtp_layer(r, mb);
            launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, mw.wkv, b.d_ds_kv_tmp, nullptr, n_rows, s);
            launch_dsv41_finish(b.d_ds_kv_tmp, mw.kv_norm, cfg.rms_norm_eps, n_rows, cfg.head_dim,
                                cfg.qk_rope_head_dim, fc, p0, 1, 1, false, Dsv41QuantMode::FP8_E4M3, nullptr, s);
            launch_dsv41_write_ring(b.d_ds_kv_tmp, kv.dspark_ring_kv[mb], p0, n_rows, cfg.head_dim, cfg.sliding_window, s);
        }
        kv.dspark_pos = p0 + n_rows;
    });
    kv_.dspark_pos = p0 + n_rows;
}

void Dsv41Engine::dspark_draft_tp4(
    int32_t prev_tok, int p0,
    std::vector<int32_t>& out_tokens, std::vector<float>& out_confs
) {
    out_tokens.clear();
    out_confs.clear();
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3) return;

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T = cfg.dspark_block_size;
    const int hpg = cfg.num_attention_heads / cfg.o_groups;
    const int nl = cfg.num_hidden_layers;

    std::memcpy(h_embed_stage_, weights_.host_embed_weight() + static_cast<size_t>(prev_tok) * H,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16));

    // Run the 3 TP=4 DSpark layers + sharded lm_head in parallel across all 4 GPUs
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto& kv = tp_kv_[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
        launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.d_ds_h, b.d_ds_pre, 1, H, hc, s);
        for (int t = 1; t < T; ++t) {
            launch_dsv41_embed_expand(b.d_ds_noise, b.d_iota_tok,
                                      b.d_ds_h + static_cast<size_t>(t) * hc * H,
                                      b.d_ds_pre + static_cast<size_t>(t) * hc, 1, H, hc, s);
        }

        const float* fc = reinterpret_cast<const float*>(b.rope_win);
        const int ring_start = std::max(0, p0 - cfg.sliding_window);
        const int ring_end = std::min(p0, kv.dspark_pos);
        const int n_ring = std::max(0, ring_end - ring_start);

        for (int mb = 0; mb < 3; ++mb) {
            const auto& mw = weights_.tp_mtp_layer(r, mb);
            const int inter_r = Dsv41Weights::tp_inter_size(nl + mb, r);
            const char* cg_ds = std::getenv("NEFON_DSV41_CUDA_GRAPH");
            const bool ds_pre_g = !(cg_ds && cg_ds[0] == '0') && tp_graphs_[r];
            auto emit_ds_pre = [&]() {
                launch_dsv41_hc_mix_split(b.d_ds_h, mw.hc_attn_fn, mw.hc_attn_scale, mw.hc_attn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          T, H, hc, b.a_pre, b.a_post, b.a_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.d_ds_h, b.d_ds_pre, mw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);

                if (T <= 8 && mw.wq_a.bits == mw.wkv.bits && (mw.wq_a.bits == 4 || mw.wq_a.bits == 5 || mw.wq_a.bits == 6)) {
                    Exl3MultiProj6 mp;
                    mp.count = 2;
                    mp.w[0] = &mw.wq_a; mp.y_f32[0] = b.qr;
                    mp.w[1] = &mw.wkv;  mp.y_f32[1] = b.kv;
                    launch_exl3_multi_linear_kbit(b.x_f16, ws_[r].exl3_scratch, mp, T, mw.wq_a.bits, s);
                } else {
                    launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, mw.wq_a, b.qr, nullptr, T, s);
                    launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, mw.wkv, b.kv, nullptr, T, s);
                }
                launch_dsv41_finish(b.qr, mw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                    Dsv41QuantMode::NONE, b.qr_f16, s);
                launch_exl3_linear(b.qr_f16, ws_[r].exl3_scratch, mw.wq_b, b.q, nullptr, T, s);
            };
            if (ds_pre_g) {
                auto& sl_p = tp_graphs_[r]->ds_pre[mb];
                tp4_run_graph_slot(sl_p.exec, sl_p.state, true, s, emit_ds_pre);
            } else {
                emit_ds_pre();
            }
            launch_dsv41_finish(b.q, nullptr, 0.0f, T * nh_r, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, nh_r, 1, false,
                                Dsv41QuantMode::NONE, nullptr, s);
            launch_dsv41_finish(b.kv, mw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                                Dsv41QuantMode::FP8_E4M3, nullptr, s);

            if (n_ring > 0) {
                launch_dsv41_gather_ring(kv.dspark_ring_kv[mb], b.d_ds_allkv, ring_start, n_ring, cfg.head_dim, cfg.sliding_window, s);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(b.d_ds_allkv + static_cast<size_t>(n_ring) * cfg.head_dim, b.kv,
                                          static_cast<size_t>(T) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));

            launch_dsv41_sparse_attn_ex(
                b.q, b.d_ds_allkv, nullptr, mw.attn_sink, nullptr, 0,
                T, nh_r, cfg.head_dim, 0, 0, n_ring + T,
                1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                b.o_attn, /*ring_mode=*/false, /*bidir_end=*/n_ring + T, s);

            launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * nh_r, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, nh_r, 1, true,
                                Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

            const bool ds_g = ds_pre_g && dsv41_moe_dev_eligible(ws_[r], mw, true, T, cfg.dspark_num_experts_per_tok);
            auto emit_ds_post = [&]() {
                k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, T, og_r), 256, 0, s>>>(b.o_f16, b.wo_cat, T, og_r, 4096);
                Exl3GroupOp mwop;
                mwop.count = og_r; mwop.K = 4096; mwop.N = cfg.o_lora_rank; mwop.bits = mw.wo_a[0].bits;
                for (int g = 0; g < og_r; ++g) {
                    mwop.trellis[g] = mw.wo_a[g].trellis; mwop.suh[g] = mw.wo_a[g].suh; mwop.svh[g] = mw.wo_a[g].svh;
                    mwop.x[g] = b.wo_cat + static_cast<size_t>(g) * T * 4096;
                    mwop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank;
                }
                launch_exl3_group_linear(mwop, ws_[r].exl3_scratch, T, s);
                k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, T, og_r), 256, 0, s>>>(
                    b.wo_parts, b.wo_cat, og_r, T, cfg.o_lora_rank);
                launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, mw.wo_b, b.y_f32, nullptr, T, s);
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.d_ds_h, b.a_post, b.a_comb, T, hc, s);

                launch_dsv41_hc_mix_split(b.d_ds_h, mw.hc_ffn_fn, mw.hc_ffn_scale, mw.hc_ffn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          T, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.d_ds_h, b.a_pre, mw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
                launch_dsv41_moe_route(ws_[r].cublas, b.x_f16, mw.gate_weight, mw.gate_bias, cfg.routed_scaling_factor,
                                       T, H, cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
                launch_dsv41_moe_forward_dev(ws_[r], mw, true, mb, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                             inter_r, cfg.dspark_num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.d_ds_h, b.f_post, b.f_comb, T, hc, s);
                HF_CUDA_CHECK(cudaMemcpyAsync(b.d_ds_pre, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
            };
            if (ds_g) {
                auto& sl = tp_graphs_[r]->ds_post[mb];
                tp4_run_graph_slot(sl.exec, sl.state, true, s, emit_ds_post);
            } else {
                emit_ds_post();
            }
        }

        const auto& m2 = weights_.tp_mtp_layer(r, 2);
        const char* cg_dh = std::getenv("NEFON_DSV41_CUDA_GRAPH");
        const bool dh_g = !(cg_dh && cg_dh[0] == '0') && tp_graphs_[r];
        auto emit_ds_head = [&]() {
            k_tp4_hc_collapse<<<dim3((H + 255) / 256, T), 256, 0, s>>>(b.d_ds_h, b.d_ds_pre, b.y_f32, T, H, hc);
            launch_dsv41_hc_pre_rmsnorm(b.d_ds_h, b.d_ds_pre, m2.mtp_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
            launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), b.d_ds_logits, nullptr, T, s);
        };
        if (dh_g) {
            tp4_run_graph_slot(tp_graphs_[r]->ds_head.exec, tp_graphs_[r]->ds_head.state, true, s, emit_ds_head);
        } else {
            emit_ds_head();
        }

        // GPU-resident single-pass Markov head chain (i = 0..T-1) inside the SAME run_tp4_parallel (0 extra host sync!).
        // Fused 64-CTA vectorized uint4 dot+add+argmax when mr==128 (opt-out NEFON_DSV41_FUSED_MARKOV=0).
        const int mr = cfg.dspark_markov_rank;
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        static const bool fused_markov = !(std::getenv("NEFON_DSV41_FUSED_MARKOV") && std::getenv("NEFON_DSV41_FUSED_MARKOV")[0] == '0');
        const bool use_fused_mk = fused_markov && (mr == 128);
        const float alpha = 1.0f, beta = 0.0f;
        if (!use_fused_mk) HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
        for (int i = 0; i < T; ++i) {
            const int32_t* d_prev = (i > 0) ? (b.d_argmax_gid + i - 1) : nullptr;
            k_tp4_gather_bf16_row_to_f16<<<1, mr, 0, s>>>(m2.markov_w1, d_prev, prev_tok, b.d_ds_m1_f16, mr);
            if (r == 0) {
                k_tp4_dspark_conf_dot<<<1, 256, 0, s>>>(
                    b.y_f32 + static_cast<size_t>(i) * H, m2.markov_w1, m2.confidence_proj,
                    d_prev, prev_tok, H, mr, b.d_ds_conf + i);
            }
            if (use_fused_mk) {
                tp4_comm_.argmax_markov_sharded_f32(
                    r, m2.markov_w2, b.d_ds_m1_f16,
                    b.d_ds_logits + static_cast<size_t>(i) * lv,
                    lv, vo, mr, b.d_ds_m_logits, b.d_argmax_gid + i, nullptr, s);
            } else {
                HF_CUBLAS_CHECK(cublasGemmEx(
                    ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    lv, 1, mr, &alpha,
                    m2.markov_w2, CUDA_R_16F, mr,
                    b.d_ds_m1_f16, CUDA_R_16F, mr,
                    &beta, b.d_ds_m_logits, CUDA_R_32F, lv,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                k_tp4_add_f32<<<(lv + 255) / 256, 256, 0, s>>>(
                    b.d_ds_logits + static_cast<size_t>(i) * lv, b.d_ds_m_logits, lv);
                tp4_comm_.argmax_sharded_f32(r, b.d_ds_m_logits, 1, lv, vo, b.d_argmax_gid + i, nullptr, s);
            }
        }
        if (r == 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_tok_pin_, b.d_argmax_gid, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_conf_pin_, b.d_ds_conf, static_cast<size_t>(T) * sizeof(float), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    });
    float cum_th = (dspark_cum_th_ >= 0.0f) ? dspark_cum_th_ : 0.22f;
    if (dspark_cum_th_ < 0.0f) {
        if (const char* cm = std::getenv("NEFON_DSV41_DSPARK_CUM"); cm && cm[0] != '\0') {
            cum_th = std::clamp(static_cast<float>(std::atof(cm)), 0.0f, 1.0f);
        }
    }
    float cum = 1.0f;
    for (int i = 0; i < T; ++i) {
        const float cf = h_dspark_conf_pin_[i];
        const int32_t tk = h_dspark_tok_pin_[i];
        cum *= std::clamp(cf, 0.0f, 1.0f);
        if (i > 0 && (cf < opts_.dspark_conf_threshold || (cum_th > 0.0f && cum < cum_th))) break;
        out_tokens.push_back(tk);
        out_confs.push_back(cf);
        prefetch_engram_append(tk);
        if (tk == tokenizer_.eos_token_id()) break;
    }
}

void Dsv41Engine::dspark_draft_tree_tp4(
    int slot, int32_t prev_tok, int max_nodes,
    std::vector<int32_t>& out_drafts,
    std::vector<float>& out_confs,
    std::vector<int32_t>& out_parents
) {
    out_drafts.clear();
    out_confs.clear();
    out_parents.clear();
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3 || max_nodes < 3) return;

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T = cfg.dspark_block_size; // 5
    const int hpg = cfg.num_attention_heads / cfg.o_groups;
    const int nl = cfg.num_hidden_layers;
    const int p0 = (slot == active_slot_) ? kv_.pos : batch_slots_[slot].pos;

    std::memcpy(h_embed_stage_, weights_.host_embed_weight() + static_cast<size_t>(prev_tok) * H,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16));

    // 1. Standard 3-layer DSpark MTP forward + tp_lm_head (CUDA-graphed ds_pre, ds_post, ds_head!)
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto& kv = (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, static_cast<size_t>(H) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
        launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.d_ds_h, b.d_ds_pre, 1, H, hc, s);
        for (int t = 1; t < T; ++t) {
            launch_dsv41_embed_expand(b.d_ds_noise, b.d_iota_tok,
                                      b.d_ds_h + static_cast<size_t>(t) * hc * H,
                                      b.d_ds_pre + static_cast<size_t>(t) * hc, 1, H, hc, s);
        }
        const float* fc = reinterpret_cast<const float*>(b.rope_win);
        const int ring_start = std::max(0, p0 - cfg.sliding_window);
        const int ring_end = std::min(p0, kv.dspark_pos);
        const int n_ring = std::max(0, ring_end - ring_start);
        const char* cg_ds = std::getenv("NEFON_DSV41_CUDA_GRAPH");
        const bool ds_pre_g = !(cg_ds && cg_ds[0] == '0') && tp_graphs_[r];

        for (int mb = 0; mb < 3; ++mb) {
            const auto& mw = weights_.tp_mtp_layer(r, mb);
            const int inter_r = Dsv41Weights::tp_inter_size(nl + mb, r);
            auto emit_ds_pre = [&]() {
                launch_dsv41_hc_mix_split(b.d_ds_h, mw.hc_attn_fn, mw.hc_attn_scale, mw.hc_attn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          T, H, hc, b.a_pre, b.a_post, b.a_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.d_ds_h, b.d_ds_pre, mw.attn_norm, cfg.rms_norm_eps, T, H, hc, b.x_f32, b.x_f16, s);
                if (T <= 8 && mw.wq_a.bits == mw.wkv.bits && (mw.wq_a.bits == 4 || mw.wq_a.bits == 5 || mw.wq_a.bits == 6)) {
                    Exl3MultiProj6 mp; mp.count = 2;
                    mp.w[0] = &mw.wq_a; mp.y_f32[0] = b.qr;
                    mp.w[1] = &mw.wkv;  mp.y_f32[1] = b.kv;
                    launch_exl3_multi_linear_kbit(b.x_f16, ws_[r].exl3_scratch, mp, T, mw.wq_a.bits, s);
                } else {
                    launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, mw.wq_a, b.qr, nullptr, T, s);
                    launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, mw.wkv,  b.kv, nullptr, T, s);
                }
                launch_dsv41_finish(b.qr, mw.q_norm, cfg.rms_norm_eps, T, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                    Dsv41QuantMode::NONE, b.qr_f16, s);
                launch_exl3_linear(b.qr_f16, ws_[r].exl3_scratch, mw.wq_b, b.q, nullptr, T, s);
            };
            if (ds_pre_g) {
                auto& sl_p = tp_graphs_[r]->ds_pre[mb];
                tp4_run_graph_slot(sl_p.exec, sl_p.state, true, s, emit_ds_pre);
            } else {
                emit_ds_pre();
            }
            launch_dsv41_finish(b.q, nullptr, 0.0f, T * nh_r, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, nh_r, 1, false,
                                Dsv41QuantMode::NONE, nullptr, s);
            launch_dsv41_finish(b.kv, mw.kv_norm, cfg.rms_norm_eps, T, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                                Dsv41QuantMode::FP8_E4M3, nullptr, s);
            if (n_ring > 0) {
                launch_dsv41_gather_ring(kv.dspark_ring_kv[mb], b.d_ds_allkv, ring_start, n_ring, cfg.head_dim, cfg.sliding_window, s);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(b.d_ds_allkv + static_cast<size_t>(n_ring) * cfg.head_dim, b.kv,
                                          static_cast<size_t>(T) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
            launch_dsv41_sparse_attn_ex(
                b.q, b.d_ds_allkv, nullptr, mw.attn_sink, nullptr, 0,
                T, nh_r, cfg.head_dim, 0, 0, n_ring + T,
                1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                b.o_attn, /*ring_mode=*/false, /*bidir_end=*/n_ring + T, s);
            launch_dsv41_finish(b.o_attn, nullptr, 0.0f, T * nh_r, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, nh_r, 1, true,
                                Dsv41QuantMode::FP8_E4M3, b.o_f16, s);

            const bool ds_g = ds_pre_g && dsv41_moe_dev_eligible(ws_[r], mw, true, T, cfg.dspark_num_experts_per_tok);
            auto emit_ds_post = [&]() {
                k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, T, og_r), 256, 0, s>>>(b.o_f16, b.wo_cat, T, og_r, 4096);
                Exl3GroupOp mwop;
                mwop.count = og_r; mwop.K = 4096; mwop.N = cfg.o_lora_rank; mwop.bits = mw.wo_a[0].bits;
                for (int g = 0; g < og_r; ++g) {
                    mwop.trellis[g] = mw.wo_a[g].trellis; mwop.suh[g] = mw.wo_a[g].suh; mwop.svh[g] = mw.wo_a[g].svh;
                    mwop.x[g] = b.wo_cat + static_cast<size_t>(g) * T * 4096;
                    mwop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * T * cfg.o_lora_rank;
                }
                launch_exl3_group_linear(mwop, ws_[r].exl3_scratch, T, s);
                k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, T, og_r), 256, 0, s>>>(
                    b.wo_parts, b.wo_cat, og_r, T, cfg.o_lora_rank);
                launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, mw.wo_b, b.y_f32, nullptr, T, s);
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.d_ds_h, b.a_post, b.a_comb, T, hc, s);
                launch_dsv41_hc_mix_split(b.d_ds_h, mw.hc_ffn_fn, mw.hc_ffn_scale, mw.hc_ffn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          T, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.d_ds_h, b.a_pre, mw.ffn_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
                launch_dsv41_moe_route(ws_[r].cublas, b.x_f16, mw.gate_weight, mw.gate_bias, cfg.routed_scaling_factor,
                                       T, H, cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
                launch_dsv41_moe_forward_dev(ws_[r], mw, true, mb, b.x_f16, b.moe_idx, b.moe_w, T, H,
                                             inter_r, cfg.dspark_num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.d_ds_h, b.f_post, b.f_comb, T, hc, s);
                HF_CUDA_CHECK(cudaMemcpyAsync(b.d_ds_pre, b.f_pre, static_cast<size_t>(T) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
            };
            if (ds_g) {
                auto& sl = tp_graphs_[r]->ds_post[mb];
                tp4_run_graph_slot(sl.exec, sl.state, true, s, emit_ds_post);
            } else {
                emit_ds_post();
            }
        }
        const auto& m2 = weights_.tp_mtp_layer(r, 2);
        auto emit_ds_head = [&]() {
            k_tp4_hc_collapse<<<dim3((H + 255) / 256, T), 256, 0, s>>>(b.d_ds_h, b.d_ds_pre, b.y_f32, T, H, hc);
            launch_dsv41_hc_pre_rmsnorm(b.d_ds_h, b.d_ds_pre, m2.mtp_norm, cfg.rms_norm_eps, T, H, hc, nullptr, b.x_f16, s);
            launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), b.d_ds_logits, nullptr, T, s);
        };
        if (ds_pre_g) tp4_run_graph_slot(tp_graphs_[r]->ds_head.exec, tp_graphs_[r]->ds_head.state, true, s, emit_ds_head);
        else emit_ds_head();
    });

    // 2. Branching Markov head reusing already-computed d_ds_logits[0..T-1] (<0.15ms extra!):
    //    Slots in d_argmax_gid: [0..4]=main(t0_a..t4_a), [5]=t0_b(top2@0), [6]=t1_alt0(after t0_b), [7]=t1_b(top2@1)
    const int mr = cfg.dspark_markov_rank;
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        const auto& m2 = weights_.tp_mtp_layer(r, 2);
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        const float alpha = 1.0f, beta = 0.0f;
        HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
        for (int i = 0; i < T; ++i) {
            const int32_t* d_prev = (i > 0) ? (b.d_argmax_gid + i - 1) : nullptr;
            k_tp4_gather_bf16_row_to_f16<<<1, mr, 0, s>>>(m2.markov_w1, d_prev, prev_tok, b.d_ds_m1_f16, mr);
            if (r == 0) {
                k_tp4_dspark_conf_dot<<<1, 256, 0, s>>>(
                    b.y_f32 + static_cast<size_t>(i) * H, m2.markov_w1, m2.confidence_proj,
                    d_prev, prev_tok, H, mr, b.d_ds_conf + i);
            }
            HF_CUBLAS_CHECK(cublasGemmEx(
                ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                lv, 1, mr, &alpha, m2.markov_w2, CUDA_R_16F, mr,
                b.d_ds_m1_f16, CUDA_R_16F, mr, &beta, b.d_ds_m_logits, CUDA_R_32F, lv,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_tp4_add_f32<<<(lv + 255) / 256, 256, 0, s>>>(b.d_ds_logits + static_cast<size_t>(i) * lv, b.d_ds_m_logits, lv);
            tp4_comm_.argmax_sharded_f32(r, b.d_ds_m_logits, 1, lv, vo, b.d_argmax_gid + i, nullptr, s);
            if (i == 0) {
                k_tp4_mask_token_f32<<<1, 1, 0, s>>>(b.d_ds_m_logits, b.d_argmax_gid + 0, vo, lv, -1e30f);
                tp4_comm_.argmax_sharded_f32(r, b.d_ds_m_logits, 1, lv, vo, b.d_argmax_gid + 5, nullptr, s);
            } else if (i == 1) {
                k_tp4_mask_token_f32<<<1, 1, 0, s>>>(b.d_ds_m_logits, b.d_argmax_gid + 1, vo, lv, -1e30f);
                tp4_comm_.argmax_sharded_f32(r, b.d_ds_m_logits, 1, lv, vo, b.d_argmax_gid + 7, nullptr, s);
            }
        }
        if (T >= 2) {
            // Compute Branch B0 continuation t1_alt0 from t0_b (gid[5]) using already-computed d_ds_logits[1]!
            k_tp4_gather_bf16_row_to_f16<<<1, mr, 0, s>>>(m2.markov_w1, b.d_argmax_gid + 5, 0, b.d_ds_m1_f16, mr);
            HF_CUBLAS_CHECK(cublasGemmEx(
                ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                lv, 1, mr, &alpha, m2.markov_w2, CUDA_R_16F, mr,
                b.d_ds_m1_f16, CUDA_R_16F, mr, &beta, b.d_ds_m_logits, CUDA_R_32F, lv,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_tp4_add_f32<<<(lv + 255) / 256, 256, 0, s>>>(b.d_ds_logits + static_cast<size_t>(1) * lv, b.d_ds_m_logits, lv);
            tp4_comm_.argmax_sharded_f32(r, b.d_ds_m_logits, 1, lv, vo, b.d_argmax_gid + 6, nullptr, s);
        }
        if (r == 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_tok_pin_, b.d_argmax_gid, 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_conf_pin_, b.d_ds_conf, static_cast<size_t>(T) * sizeof(float), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    });

    const int32_t eos_id = tokenizer_.eos_token_id();
    const int cap_nodes = std::min(8, max_nodes);
    float cum_th = (dspark_cum_th_ >= 0.0f) ? dspark_cum_th_ : 0.18f;
    if (dspark_cum_th_ < 0.0f) {
        if (const char* cm = std::getenv("NEFON_DSV41_DSPARK_CUM"); cm && cm[0] != '\0') {
            cum_th = std::clamp(static_cast<float>(std::atof(cm)), 0.0f, 1.0f);
        }
    }
    const float c0 = std::clamp(h_dspark_conf_pin_[0], 0.0f, 1.0f);
    const int32_t t0_a = h_dspark_tok_pin_[0];
    const int32_t t0_b = h_dspark_tok_pin_[5];
    const int32_t t1_alt0 = h_dspark_tok_pin_[6];
    const int32_t t1_b = h_dspark_tok_pin_[7];

    // Adaptive 8-node tree: high-conf (c0>=0.92, e.g. JSON) keeps depth-5 main chain + top-2 forks;
    // medium/low-conf (EN/VI prose) allocates 2-step Branch B0 (t0_b -> t1_alt0) + Branch B1 (t1_b).
    const bool high_c0 = (c0 >= 0.92f);
    const int main_cap = std::min(T, high_c0 ? 5 : 4);

    out_parents.push_back(-1); // node 0 = cur_tok (root)
    int main_nodes = 0;
    float cum = 1.0f;
    for (int i = 0; i < main_cap && static_cast<int>(out_parents.size()) < cap_nodes; ++i) {
        const float cf = std::clamp(h_dspark_conf_pin_[i], 0.0f, 1.0f);
        const int32_t tk = h_dspark_tok_pin_[i];
        cum *= cf;
        if (i > 0 && (cf < opts_.dspark_conf_threshold || (cum_th > 0.0f && cum < cum_th))) break;
        const int parent_idx = (i == 0) ? 0 : i;
        out_drafts.push_back(tk);
        out_confs.push_back(cf);
        out_parents.push_back(parent_idx);
        ++main_nodes;
        if (tk == eos_id) break;
    }

    bool added_branch = false;
    if (static_cast<int>(out_parents.size()) < cap_nodes && t0_b >= 0 && t0_b != t0_a) {
        const int b0_idx = static_cast<int>(out_parents.size());
        out_drafts.push_back(t0_b);
        out_confs.push_back(std::max(0.05f, 1.0f - c0));
        out_parents.push_back(0);
        added_branch = true;
        if (!high_c0 && t0_b != eos_id && t1_alt0 >= 0 && static_cast<int>(out_parents.size()) < cap_nodes) {
            out_drafts.push_back(t1_alt0);
            out_confs.push_back(0.25f);
            out_parents.push_back(b0_idx);
        }
    }
    if (static_cast<int>(out_parents.size()) < cap_nodes && main_nodes >= 2 &&
        t0_a != eos_id && t1_b >= 0 && t1_b != h_dspark_tok_pin_[1]) {
        out_drafts.push_back(t1_b);
        out_confs.push_back(std::max(0.05f, 1.0f - std::clamp(h_dspark_conf_pin_[1], 0.0f, 1.0f)));
        out_parents.push_back(1);
        added_branch = true;
    }

    if (!added_branch) {
        out_parents.clear(); // fall back cleanly to linear verify when no secondary branch exists
    }
}


void Dsv41Engine::set_active_slot(int slot) {
    if (max_batch_slots_ <= 1 || slot < 0 || slot >= max_batch_slots_ || slot == active_slot_) return;
    flush_engram_prefetch();
    auto swap_with = [&](BatchSlotState& bs) {
        for (int r = 0; r < 4; ++r) {
            std::swap(tp_kv_[r], bs.tp_kv[r]);
            std::swap(d_ring_ptrs_[r], bs.d_ring_ptrs[r]);
            std::swap(d_bak_ptrs_[r], bs.d_bak_ptrs[r]);
        }
        std::swap(kv_.pos, bs.pos);
        std::swap(kv_.dspark_pos, bs.dspark_pos);
        std::swap(token_history_, bs.token_history);
        std::swap(live_last_logits_, bs.live_last_logits);
        std::swap(live_last_logits_pos_, bs.live_last_logits_pos);
        std::swap(live_first_img_pos_, bs.live_first_img_pos);
        std::swap(live_img_spans_, bs.live_img_spans);
        std::swap(active_mid_ckpts_, bs.active_mid_ckpts);
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            std::swap(slot_comp_pages_[ks], bs.comp_pages[ks]);
        }
    };
    swap_with(batch_slots_[active_slot_]);
    swap_with(batch_slots_[slot]);
    active_slot_ = slot;
}

int Dsv41Engine::slot_pos(int slot) const {
    if (max_batch_slots_ <= 1 || slot == active_slot_) return kv_.pos;
    return batch_slots_[slot].pos;
}

uint64_t Dsv41Engine::compute_mode_salt(uint64_t epoch, float unbound_alpha) {
    const uint32_t aq = (unbound_alpha > 1e-5f) ? static_cast<uint32_t>(std::lround(unbound_alpha * 1000.0f)) : 0u;
    if (epoch == 0 && aq == 0u) return 0ULL;
    uint64_t h = (epoch + 1ULL) * 0x9E3779B97F4A7C15ULL;
    if (aq != 0u) h ^= (static_cast<uint64_t>(aq) * 0xBF58476D1CE4E5B9ULL) ^ 0x55AB00D1CAFEBABEULL;
    h ^= (h >> 33); h *= 0xFF51AFD7ED558CCDULL; h ^= (h >> 33);
    return (h == 0ULL) ? 1ULL : h;
}

void Dsv41Engine::set_slot_unbound_alpha(int slot, float alpha) {
    if (slot < 0 || slot >= kMaxBatchSlots) return;
    slot_unbound_alpha_[slot] = std::clamp(alpha, 0.0f, 2.0f);
    slot_mode_salt_[slot] = compute_mode_salt(sidecar_epoch_, slot_unbound_alpha_[slot]);
}

float Dsv41Engine::slot_unbound_alpha(int slot) const {
    if (slot < 0 || slot >= kMaxBatchSlots) return 0.0f;
    return slot_unbound_alpha_[slot];
}

void Dsv41Engine::set_slot_has_vision(int slot, bool has_vis) {
    if (slot < 0 || slot >= kMaxBatchSlots) return;
    slot_has_vision_[slot] = has_vis ? 1u : 0u;
}

bool Dsv41Engine::slot_has_vision(int slot) const {
    if (slot < 0 || slot >= kMaxBatchSlots) return false;
    return slot_has_vision_[slot] != 0u;
}

void Dsv41Engine::reload_sidecar_tp4(
    bool update_core, const std::string& core_path,
    bool update_unbound, const std::string& unbound_path
) {
    if (!weights_.is_tp()) throw std::runtime_error("reload_sidecar_tp4 requires TP4 engine");
    const auto& cfg = weights_.config();
    const int T_act = std::max(8, opts_.prefill_chunk);
    const bool core_changed = update_core && (core_path != core_sidecar_.path);
    const bool ub_changed   = update_unbound && (unbound_path != unbound_sidecar_.path);
    flush_engram_prefetch();
    if (core_changed || ub_changed) {
        // Destroy all captured CUDA graphs BEFORE freeing old sidecar device pointers!
        invalidate_tp4_graphs();
    }
    for (int r = 0; r < 4; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].compute_stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].copy_stream));
        if (core_changed || ub_changed) {
            HF_CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    if (core_changed) {
        if (core_path.empty()) core_sidecar_.release();
        else core_sidecar_.load(core_path, weights_.gpus(), cfg.num_hidden_layers, cfg.hidden_size, cfg.n_routed_experts, T_act);
    }
    if (ub_changed) {
        if (unbound_path.empty()) unbound_sidecar_.release();
        else unbound_sidecar_.load(unbound_path, weights_.gpus(), cfg.num_hidden_layers, cfg.hidden_size, cfg.n_routed_experts, T_act);
    }
    if (core_changed || ub_changed) {
        ++sidecar_epoch_;
        for (int s = 0; s < kMaxBatchSlots; ++s) {
            slot_mode_salt_[s] = compute_mode_salt(sidecar_epoch_, slot_unbound_alpha_[s]);
        }
    }
    if (core_changed) {
        // Core weight change invalidates all previously cached prefix snapshots/KV.
        clear_prefix_cache();
        for (int s = 0; s < kMaxBatchSlots; ++s) live_slot_kv_salt_[s] = ~0ULL;
    }
}

Dsv41Engine::SidecarStatus Dsv41Engine::sidecar_status() const {
    SidecarStatus st;
    st.epoch = sidecar_epoch_;
    st.core_path = core_sidecar_.path;
    st.unbound_path = unbound_sidecar_.path;
    st.core_ffn_layers = core_sidecar_.active_ffn_layers;
    st.core_bias_layers = core_sidecar_.active_bias_layers;
    st.unbound_ffn_layers = unbound_sidecar_.active_ffn_layers;
    st.unbound_proj_layers = unbound_sidecar_.active_unbound_layers;
    return st;
}

void Dsv41Engine::extract_last_layer_states_tp4(
    const std::vector<int32_t>& tokens,
    const std::vector<int>& layers,
    std::vector<std::vector<float>>& out_mean_h,
    std::vector<std::vector<uint32_t>>* out_moe_hist,
    float unbound_alpha
) {
    if (!weights_.is_tp() || tokens.empty()) return;
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int nl = cfg.num_hidden_layers;
    const int E = cfg.n_routed_experts;
    const int topk = cfg.num_experts_per_tok;
    const int T = std::min(static_cast<int>(tokens.size()), opts_.prefill_chunk);
    if (T > 8) ensure_ephemeral_tp4(false);

    set_active_slot(0);
    const float prev_alpha = slot_unbound_alpha_[0];
    set_slot_unbound_alpha(0, unbound_alpha);
    reset();
    token_history_.assign(tokens.begin(), tokens.begin() + T);

    int max_li = 0;
    std::vector<int> layer_to_out(nl, -1);
    out_mean_h.assign(layers.size(), std::vector<float>(H, 0.0f));
    for (size_t i = 0; i < layers.size(); ++i) {
        if (layers[i] >= 0 && layers[i] < nl) {
            layer_to_out[layers[i]] = static_cast<int>(i);
            max_li = std::max(max_li, layers[i]);
        }
    }
    if (out_moe_hist) {
        out_moe_hist->assign(nl, std::vector<uint32_t>(E, 0u));
        max_li = nl - 1;
    }

    const __nv_bfloat16* he = weights_.host_embed_weight();
    for (int i = 0; i < T; ++i) {
        std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * H,
                    he + static_cast<size_t>(tokens[i]) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16));
    }
    const size_t eb = static_cast<size_t>(T) * H * sizeof(__nv_bfloat16);
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, eb, cudaMemcpyHostToDevice, s));
        launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.h, b.pre, T, H, hc, s);
    });

    std::vector<float> h_last(static_cast<size_t>(hc) * H);
    std::vector<int32_t> h_moe_idx;
    if (out_moe_hist) h_moe_idx.resize(static_cast<size_t>(T) * topk);
    for (int li = 0; li <= max_li; ++li) {
        run_layer_range_tp4(li, li + 1, T, 0, false, false);
        if (layer_to_out[li] >= 0) {
            HF_CUDA_CHECK(cudaSetDevice(gb_[0].device_id));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_last.data(),
                gb_[0].h + static_cast<size_t>(T - 1) * hc * H,
                static_cast<size_t>(hc) * H * sizeof(float),
                cudaMemcpyDeviceToHost, ws_[0].compute_stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[0].compute_stream));
            auto& dst = out_mean_h[layer_to_out[li]];
            const float inv_hc = 1.0f / static_cast<float>(hc);
            for (int i = 0; i < H; ++i) {
                float s = 0.0f;
                for (int c = 0; c < hc; ++c) s += h_last[static_cast<size_t>(c) * H + i];
                dst[i] = s * inv_hc;
            }
        }
        if (out_moe_hist) {
            HF_CUDA_CHECK(cudaSetDevice(gb_[0].device_id));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_moe_idx.data(), gb_[0].moe_idx,
                h_moe_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, ws_[0].compute_stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[0].compute_stream));
            auto& hist = (*out_moe_hist)[li];
            for (int32_t e : h_moe_idx) {
                if (e >= 0 && e < E) ++hist[e];
            }
        }
    }
    reset();
    set_slot_unbound_alpha(0, prev_alpha);
}

void Dsv41Engine::invalidate_slot_live_logits() {
    live_last_logits_.clear();
    live_last_logits_pos_ = -1;
}

size_t Dsv41Engine::prefix_match_len(const std::vector<int32_t>& prompt_tokens) const {
    auto lcp_vec = [&](const std::vector<int32_t>& h, size_t max_pos) -> size_t {
        const size_t n = std::min({prompt_tokens.size(), h.size(), max_pos});
        size_t i = 0;
        while (i < n && prompt_tokens[i] == h[i]) ++i;
        return i;
    };
    size_t best = lcp_vec(token_history_, static_cast<size_t>(std::max(0, kv_.pos)));
    for (int sl = 0; sl < max_batch_slots_; ++sl) {
        if (sl == active_slot_ || sl >= static_cast<int>(batch_slots_.size())) continue;
        best = std::max(best, lcp_vec(batch_slots_[sl].token_history, static_cast<size_t>(std::max(0, batch_slots_[sl].pos))));
    }
    for (const auto& sn : prefix_cache_) {
        if (static_cast<size_t>(sn.pos) <= best) continue;
        best = std::max(best, lcp_vec(sn.tokens, static_cast<size_t>(sn.pos)));
    }
    return best;
}

void Dsv41Engine::decode_batch_tp4(
    const int* slots, const int32_t* tokens, int B, bool all_greedy,
    int32_t* out_argmax, std::vector<float>* out_logits
) {
    if (B <= 0 || B > kMaxBatchSlots || !weights_.is_tp()) return;
    ensure_ephemeral_tp4(true);
    flush_engram_prefetch();
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int hpg = cfg.num_attention_heads / cfg.o_groups;

    auto get_kv = [&](int slot, int r) -> Dsv41KvState& {
        return (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
    };
    auto get_hist = [&](int slot) -> std::vector<int32_t>& {
        return (slot == active_slot_) ? token_history_ : batch_slots_[slot].token_history;
    };

    // 1. Append tokens[idx] to each slot's token_history & compute per-slot Engram row IDs
    int pos_arr[kMaxBatchSlots] = {};
    eg_row_ids_host_.resize(static_cast<size_t>(B) * 2 * 24);
    for (int idx = 0; idx < B; ++idx) {
        const int sl = slots[idx];
        auto& hist = get_hist(sl);
        const int pb = (sl == active_slot_) ? kv_.pos : batch_slots_[sl].pos;
        pos_arr[idx] = pb;
        if (static_cast<int>(hist.size()) < pb) hist.resize(pb, tokenizer_.pad_token_id());
        hist.resize(pb + 1);
        hist[pb] = tokens[idx];
        tokenizer_.compute_engram_rows(hist.data(), pb + 1, pb, 1, eg_row_ids_host_.data() + static_cast<size_t>(idx) * 2 * 24);
        if (sl == active_slot_) {
            live_last_logits_.clear();
            live_last_logits_pos_ = -1;
        } else {
            batch_slots_[sl].live_last_logits.clear();
            batch_slots_[sl].live_last_logits_pos = -1;
        }
    }
    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    const uint8_t* eg_src_codes[2] = {};
    const uint8_t* eg_src_scales[2] = {};
    for (int ei = 0; ei < 2; ++ei) {
        eg_flat_ids_[ei].resize(static_cast<size_t>(B) * 24);
        for (int idx = 0; idx < B; ++idx) {
            std::memcpy(&eg_flat_ids_[ei][static_cast<size_t>(idx) * 24],
                        &eg_row_ids_host_[(static_cast<size_t>(idx) * 2 + ei) * 24], 24 * sizeof(int64_t));
        }
        eg_src_codes[ei] = h_eg_codes_pin_[ei];
        eg_src_scales[ei] = h_eg_scales_pin_[ei];
        eg_batch[ei] = weights_.engram_reader().submit_rows(ei, eg_flat_ids_[ei].data(), B * 24,
                                                            h_eg_codes_pin_[ei], h_eg_scales_pin_[ei]);
    }

    // 2. Gather B BF16 embeddings and broadcast to all 4 GPUs
    const __nv_bfloat16* he = weights_.host_embed_weight();
    for (int idx = 0; idx < B; ++idx) {
        std::memcpy(h_embed_stage_ + static_cast<size_t>(idx) * H,
                    he + static_cast<size_t>(tokens[idx]) * H, static_cast<size_t>(H) * sizeof(__nv_bfloat16));
    }
    const size_t eb = static_cast<size_t>(B) * H * sizeof(__nv_bfloat16);
    const char* cg_env = std::getenv("NEFON_DSV41_CUDA_GRAPH");
    const bool use_graph = !(cg_env && cg_env[0] == '0') && (B >= 1 && B <= kGraphMaxT);
    const char* fm_env = std::getenv("NEFON_DSV41_FLAT_MOE");
    const bool cur_flat_moe = !(fm_env && fm_env[0] == '0');
    if (cur_flat_moe != last_flat_moe_) { invalidate_tp4_graphs(); last_flat_moe_ = cur_flat_moe; }

    if (paged_kv_enabled_) {
        for (int idx = 0; idx < B; ++idx) {
            const int sl = slots[idx];
            const auto& kv0 = get_kv(sl, 0);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                const auto& cb0 = kv0.comp[ks];
                const int delta = (cb0.ratio == 1) ? 1 : (cb0.has_half ? 1 : 0);
                if (delta > 0) prepare_slot_pages_for_write_tp4(sl, ks, cb0.clen, cb0.clen + delta);
            }
        }
    }

    // 3. Run all 40 layers across 4 GPUs in lockstep (sharing attn_pre, attn_post, moe, AllReduce!)
    run_tp4_parallel([&](int r) {
        auto& b = gb_[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        ws_[r].step_dirty_mask = 0u;
        if (ws_[r].dev_moe_ready && ws_[r].d_exact_prefix && ws_[r].h_exact_prefix && ws_[r].last_exact_prefix != B) {
            *ws_[r].h_exact_prefix = B;
            HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].d_exact_prefix, ws_[r].h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ws_[r].last_exact_prefix = B;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, eb, cudaMemcpyHostToDevice, s));
        launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.h, b.pre, B, H, hc, s);

        int active_kv_src = -1;
        int cur_topk_cnt[kMaxBatchSlots] = {};

        for (int li = 0; li < cfg.num_hidden_layers; ++li) {
            const auto& lw = weights_.tp_layer(r, li);
            const int inter_r = Dsv41Weights::tp_inter_size(li, r);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                if (Dsv41KvState::kKvSrcLayers[ks] <= li) active_kv_src = ks;
            }

            if (li == 1 || li == 14) {
                const int ei = (li == 1) ? 0 : 1;
                const int owner = Dsv41Weights::tp_engram_owner(ei);
                if (r == owner && lw.engram.present && eg_batch[ei]) {
                    weights_.engram_reader().wait_batch(eg_batch[ei]);
                    HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_codes,  eg_src_codes[ei],  static_cast<size_t>(B) * 24 * 256, cudaMemcpyHostToDevice, s));
                    HF_CUDA_CHECK(cudaMemcpyAsync(b.eg_scales, eg_src_scales[ei], static_cast<size_t>(B) * 24 * 8,   cudaMemcpyHostToDevice, s));
                    launch_dsv41_engram_apply(ws_[r].cublas, lw.engram, b.eg_codes, b.eg_scales,
                                              b.eg_e16, b.eg_kv, b.h, cfg.rms_norm_eps, B, H, hc, s);
                }
                tp4_comm_.broadcast_f32(r, owner, b.h, b.h, B * hc * H, s);
            }

            const bool g_ok = use_graph && tp_graphs_[r] && li < kGraphMaxL;
            auto emit_attn_pre = [&]() {
                launch_dsv41_hc_mix_split(b.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          B, H, hc, b.a_pre, b.a_post, b.a_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.h, b.pre, lw.attn_norm, cfg.rms_norm_eps, B, H, hc, b.x_f32, b.x_f16, s);
                if (lw.wq_a.bits == lw.wkv.bits && (lw.wq_a.bits == 4 || lw.wq_a.bits == 5 || lw.wq_a.bits == 6)) {
                    Exl3MultiProj6 mp; mp.count = 2;
                    mp.w[0] = &lw.wq_a; mp.y_f32[0] = b.qr;
                    mp.w[1] = &lw.wkv;  mp.y_f32[1] = b.kv;
                    launch_exl3_multi_linear_kbit(b.x_f16, ws_[r].exl3_scratch, mp, B, lw.wq_a.bits, s);
                } else {
                    launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, lw.wq_a, b.qr, nullptr, B, s);
                    launch_exl3_linear(b.x_f16, ws_[r].exl3_scratch, lw.wkv, b.kv, nullptr, B, s);
                }
                launch_dsv41_finish(b.qr, lw.q_norm, cfg.rms_norm_eps, B, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                    Dsv41QuantMode::NONE, b.qr_f16, s);
                launch_exl3_linear(b.qr_f16, ws_[r].exl3_scratch, lw.wq_b, b.q, nullptr, B, s);
            };
            if (g_ok) {
                auto& sl = tp_graphs_[r]->attn_pre[li][B - 1][0];
                tp4_run_graph_slot(sl.exec, sl.state, true, s, emit_attn_pre);
            } else {
                emit_attn_pre();
            }

            const int ratio = cfg.ratio_for_layer(li);
            const float* fc = reinterpret_cast<const float*>(ratio ? b.rope_comp : b.rope_win);
            const bool comp_cand_layer = (li == cfg.candidate_source_layer_id);
            const bool use_cand_layer  = (li > cfg.candidate_source_layer_id);

            // Per-slot KV compress, RoPE, sparse indexer, sparse attention, ring write (T=1 each)
            for (int idx = 0; idx < B; ++idx) {
                auto& kv = get_kv(slots[idx], r);
                const int pb = pos_arr[idx];
                const half*  x16_i = b.x_f16 + static_cast<size_t>(idx) * H;
                const float* qr_i  = b.qr    + static_cast<size_t>(idx) * cfg.q_lora_rank;
                float* kv_i = b.kv + static_cast<size_t>(idx) * cfg.head_dim;
                float* q_i  = b.q  + static_cast<size_t>(idx) * nh_r * cfg.head_dim;
                float* o_i  = b.o_attn + static_cast<size_t>(idx) * nh_r * cfg.head_dim;
                half* of_i  = b.o_f16  + static_cast<size_t>(idx) * og_r * 4096;
                int32_t* tk_i = b.topk_idx + static_cast<size_t>(idx) * cfg.index_topk;
                uint8_t* cm_i = b.cand_mask + static_cast<size_t>(idx) * b.cand_stride;

                const uint8_t *d_ckv_c = nullptr, *d_ckv_s = nullptr, *d_ik_c = nullptr, *d_ik_s = nullptr;
                int cur_clen = 0;
                if (ratio > 0 && active_kv_src >= 0) {
                    auto& cb = kv.comp[active_kv_src];
                    if (lw.compressor.present) {
                        const int old_clen = cb.clen;
                        int new_clen = 0;
                        if (ratio == 1) {
                            new_clen = 1;
                            launch_dsv41_compress(ws_[r].cublas, lw.compressor, x16_i, b.ckv_tmp,
                                                  b.comp_scr16, b.comp_scr, cfg.rms_norm_eps, 1, H, cfg.head_dim, s);
                        } else {
                            launch_dsv41_compress_step_ratio2(
                                ws_[r].cublas, lw.compressor, x16_i,
                                cb.half_kvc, cb.half_sc, cb.has_half,
                                pb, 1, H, cfg.head_dim, cfg.rms_norm_eps,
                                b.ckv_tmp, b.comp_scr, new_clen, s);
                        }
                        if (new_clen > 0) {
                            const int rope_pos0 = old_clen * ratio + cb.causal_offset;
                            if (lw.indexer.present && lw.indexer.owns_kv) {
                                const float alpha = 1.0f, beta = 0.0f;
                                HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
                                launch_dsv41_f32_to_f16(b.ckv_tmp, b.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                                HF_CUBLAS_CHECK(cublasGemmEx(
                                    ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                                    lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                                    b.comp_scr16, CUDA_R_16F, cfg.head_dim,
                                    &beta, b.ik_tmp, CUDA_R_32F, cfg.index_head_dim,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                                const int32_t* d_pt_w = cb.paged ? cb.d_page_table : nullptr;
                                launch_dsv41_finish_pos(b.ik_tmp, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                        new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                        fc, nullptr, rope_pos0, 1, ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                        cb.paged ? cb.ik_codes  : (cb.ik_codes  + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes),
                                                        cb.paged ? cb.ik_scales : (cb.ik_scales + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes),
                                                        d_pt_w, cb.paged ? old_clen : 0);
                                if (cb.ik_bmin && cb.ik_bmax) {
                                    launch_dsv41_update_quest_minmax(
                                        cb.ik_codes, cb.ik_scales, old_clen, old_clen + new_clen,
                                        cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s, d_pt_w);
                                }
                            }
                            const int32_t* d_pt_c = cb.paged ? cb.d_page_table : nullptr;
                            launch_dsv41_finish_pos(b.ckv_tmp, nullptr, 0.0f, new_clen, cfg.head_dim,
                                                    cfg.qk_rope_head_dim, fc, nullptr, rope_pos0, 1, ratio, false,
                                                    Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                                    cb.paged ? cb.ckv_codes  : (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes),
                                                    cb.paged ? cb.ckv_scales : (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes),
                                                    d_pt_c, cb.paged ? old_clen : 0);
                            cb.clen += new_clen;
                        }
                    }
                    d_ckv_c = cb.ckv_codes; d_ckv_s = cb.ckv_scales;
                    d_ik_c  = cb.ik_codes;  d_ik_s  = cb.ik_scales;
                    cur_clen = cb.clen;
                }

                launch_dsv41_finish_pos(kv_i, lw.kv_norm, cfg.rms_norm_eps, 1, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, nullptr, pb, 1, 1, false,
                                        Dsv41QuantMode::FP8_E4M3, nullptr, s);
                launch_dsv41_finish_pos(q_i, nullptr, 0.0f, nh_r, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, nullptr, pb, nh_r, 1, false,
                                        Dsv41QuantMode::NONE, nullptr, s);
                if (lw.indexer.present && ratio > 0) cur_topk_cnt[idx] = std::min(cfg.index_topk, cur_clen);
                else if (active_kv_src >= 0 && ratio > 0 && cur_topk_cnt[idx] == 0) cur_topk_cnt[idx] = std::min(cfg.index_topk, cur_clen);

                if (lw.indexer.present && ratio > 0) {
                    const int causal_off = (active_kv_src >= 0) ? kv.comp[active_kv_src].causal_offset : 0;
                    const half* d_qbmin  = (active_kv_src >= 0) ? kv.comp[active_kv_src].ik_bmin : nullptr;
                    const half* d_qbmax  = (active_kv_src >= 0) ? kv.comp[active_kv_src].ik_bmax : nullptr;
                    const half* d_qb2min = (active_kv_src >= 0) ? kv.comp[active_kv_src].ik_b256_min : nullptr;
                    const half* d_qb2max = (active_kv_src >= 0) ? kv.comp[active_kv_src].ik_b256_max : nullptr;
                    launch_dsv41_indexer_topk_pos(
                        ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                        x16_i, qr_i, nullptr, b.rope_comp, nullptr, 0,
                        pb, pb - causal_off, ratio, 1, cur_clen, 0, cur_topk_cnt[idx],
                        comp_cand_layer, use_cand_layer,
                        cfg.candidate_topk_blocks, cfg.candidate_block_size,
                        cm_i, b.cand_stride, tk_i, b.idx_work, b.idx_work_elems, nullptr, s,
                        d_ik_c, d_ik_s, d_qbmin, d_qbmax, d_qb2min, d_qb2max,
                        nullptr, nullptr, 0, nullptr,
                        (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr);
                }

                launch_dsv41_sparse_attn_fast(
                    q_i, kv.layer_ring_kv[li], nullptr, lw.attn_sink,
                    (ratio > 0 && cur_topk_cnt[idx] > 0 ? tk_i : nullptr),
                    (ratio > 0 ? cur_topk_cnt[idx] : 0),
                    1, nh_r, cfg.head_dim, pb, 0, cfg.sliding_window,
                    1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                    o_i, /*ring_mode=*/true, /*bidir_end=*/-1,
                    reinterpret_cast<float*>(ws_[r].exl3_scratch), nullptr, pb, s, kv_i, pb,
                    d_ckv_c, d_ckv_s,
                    (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr);
                launch_dsv41_finish_pos(o_i, nullptr, 0.0f, nh_r, cfg.head_dim,
                                        cfg.qk_rope_head_dim, fc, nullptr, pb, nh_r, 1, true,
                                        Dsv41QuantMode::FP8_E4M3, of_i, s);
                launch_dsv41_write_ring(kv_i, kv.layer_ring_kv[li], pb, 1, cfg.head_dim, cfg.sliding_window, s);
            }

            // Shared attn_post + AllReduce across all B slots (CUDA-Graphed!)
            auto emit_attn_post = [&]() {
                Exl3GroupOp wop;
                wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                if (B == 1) {
                    for (int g = 0; g < og_r; ++g) {
                        wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                        wop.x[g] = b.o_f16 + static_cast<size_t>(g) * 4096;
                        wop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank;
                    }
                    launch_exl3_group_linear(wop, ws_[r].exl3_scratch, 1, s);
                    launch_exl3_linear(b.wo_parts, ws_[r].exl3_scratch, lw.wo_b, b.y_f32, nullptr, 1, s);
                } else {
                    k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, B, og_r), 256, 0, s>>>(b.o_f16, b.wo_cat, B, og_r, 4096);
                    for (int g = 0; g < og_r; ++g) {
                        wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                        wop.x[g] = b.wo_cat + static_cast<size_t>(g) * B * 4096;
                        wop.y_f16[g] = b.wo_parts + static_cast<size_t>(g) * B * cfg.o_lora_rank;
                    }
                    launch_exl3_group_linear(wop, ws_[r].exl3_scratch, B, s);
                    k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, B, og_r), 256, 0, s>>>(
                        b.wo_parts, b.wo_cat, og_r, B, cfg.o_lora_rank);
                    launch_exl3_linear(b.wo_cat, ws_[r].exl3_scratch, lw.wo_b, b.y_f32, nullptr, B, s);
                }
                tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.h, b.a_post, b.a_comb, B, hc, s);
            };
            if (g_ok) {
                auto& sl = tp_graphs_[r]->attn_post[li][B - 1];
                tp4_run_graph_slot(sl.exec, sl.state, true, s, emit_attn_post);
            } else {
                emit_attn_post();
            }

            // Shared MoE across all B slots (CUDA-Graphed, shares static + cold experts!)
            if (ws_[r].dev_moe_ready) {
                if (ws_[r].pf_pending) {
                    HF_CUDA_CHECK(cudaStreamWaitEvent(s, ws_[r].ev_pf_ready, 0));
                    ws_[r].pf_pending = false;
                }
                ws_[r].flush_ptr_patches(s);
            }
            if (g_ok && dsv41_moe_dev_eligible(ws_[r], lw, false, B, cfg.num_experts_per_tok)) {
                const bool has_any_routed = !lw.expert_vram_ptrs.empty() &&
                    (lw.expert_vram_ptrs[0] != nullptr || (!lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr));
                auto& sl_pre = tp_graphs_[r]->moe_pre[li][B - 1];
                tp4_run_graph_slot(sl_pre.exec, sl_pre.state, true, s, [&]() {
                    launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                              cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                              B, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                              reinterpret_cast<float*>(ws_[r].exl3_scratch));
                    launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, B, H, hc, nullptr, b.x_f16, s);
                    launch_dsv41_moe_route(ws_[r].cublas, b.x_f16, lw.gate_weight, lw.gate_bias, cfg.routed_scaling_factor,
                                           B, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
                    if (has_any_routed) {
                        launch_dsv41_moe_dev_resolve(ws_[r], lw, false, 0, b.x_f16, b.moe_idx, b.moe_w,
                                                     B, H, inter_r, cfg.num_experts_per_tok, s);
                    } else {
                        launch_dsv41_moe_dev_shared(ws_[r], lw, b.x_f16, B, inter_r, cfg.swiglu_limit, b.y_f32, s);
                    }
                });
                if (has_any_routed) {
                    HF_CUDA_CHECK(cudaEventRecord(ws_[r].ev_resolve, s));
                    HF_CUDA_CHECK(cudaStreamWaitEvent(ws_[r].copy_stream, ws_[r].ev_resolve, 0));
                    HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_moe_miss, ws_[r].d_moe_miss, sizeof(Dsv41DevMoeMiss), cudaMemcpyDeviceToHost, ws_[r].copy_stream));
                    auto& sl_bk = tp_graphs_[r]->moe_buckets[li][B - 1][0];
                    tp4_run_graph_slot(sl_bk.exec, sl_bk.state, true, s, [&]() {
                        launch_dsv41_moe_dev_shared(ws_[r], lw, b.x_f16, B, inter_r, cfg.swiglu_limit, b.y_f32, s);
                        launch_dsv41_moe_dev_buckets(ws_[r], lw, false, b.x_f16, B, H, inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
                    });
                    launch_dsv41_moe_dev_drain_cold(ws_[r], lw, b.x_f16, H, inter_r, cfg.swiglu_limit, b.y_f32, s);
                }
            } else {
                launch_dsv41_hc_mix_split(b.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          B, H, hc, b.f_pre, b.f_post, b.f_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(b.h, b.a_pre, lw.ffn_norm, cfg.rms_norm_eps, B, H, hc, nullptr, b.x_f16, s);
                launch_dsv41_moe_route(ws_[r].cublas, b.x_f16, lw.gate_weight, lw.gate_bias, cfg.routed_scaling_factor,
                                       B, H, cfg.n_routed_experts, cfg.num_experts_per_tok, b.moe_idx, b.moe_w, b.moe_sc, s);
                launch_dsv41_moe_forward_dev(ws_[r], lw, false, 0, b.x_f16, b.moe_idx, b.moe_w, B, H,
                                             inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, b.y_f32, s);
            }
            tp4_comm_.allreduce_hc_post_f32(r, b.y_f32, b.h, b.f_post, b.f_comb, B, hc, s);
            HF_CUDA_CHECK(cudaMemcpyAsync(b.pre, b.f_pre, static_cast<size_t>(B) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
    });

    for (int idx = 0; idx < B; ++idx) {
        const int sl = slots[idx];
        const int np = pos_arr[idx] + 1;
        if (sl == active_slot_) kv_.pos = np;
        else batch_slots_[sl].pos = np;
        for (int r = 0; r < 4; ++r) get_kv(sl, r).pos = np;
    }

    if (all_greedy && out_argmax) {
        std::vector<int32_t> ag;
        compute_head_argmax_tp4(B, true, ag);
        for (int idx = 0; idx < B; ++idx) out_argmax[idx] = ag[idx];
    } else if (out_logits) {
        compute_head_logits_tp4(B, true, *out_logits);
    }
}


void Dsv41Engine::get_slot_token_history(int slot, std::vector<int32_t>& out) const {
    if (max_batch_slots_ <= 1 || slot == active_slot_) {
        out = token_history_;
    } else if (slot >= 0 && slot < max_batch_slots_) {
        out = batch_slots_[slot].token_history;
    } else {
        out.clear();
    }
}

void Dsv41Engine::dspark_draft_batch_tp4(
    const int* slots, const int32_t* prev_toks, int B_ds,
    std::vector<int32_t>* out_tokens, std::vector<float>* out_confs
) {
    if (B_ds <= 0 || !opts_.enable_dspark || weights_.num_mtp_layers() < 3) return;
    for (int b = 0; b < B_ds; ++b) {
        out_tokens[b].clear();
        out_confs[b].clear();
    }
    if (B_ds == 1) {
        const int sl = slots[0];
        if (sl != active_slot_) set_active_slot(sl);
        dspark_draft_tp4(prev_toks[0], kv_.pos, out_tokens[0], out_confs[0]);
        return;
    }
    if (B_ds > 8) B_ds = 8;

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int T_ds = (B_ds <= 6) ? cfg.dspark_block_size : std::min(cfg.dspark_block_size, 4);
    const int M_ds = B_ds * T_ds; // <= 32!
    const int hpg = cfg.num_attention_heads / cfg.o_groups;
    const int nl = cfg.num_hidden_layers;

    auto get_kv = [&](int slot, int r) -> Dsv41KvState& {
        return (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
    };
    int p0_arr[8] = {};
    const __nv_bfloat16* he = weights_.host_embed_weight();
    for (int b = 0; b < B_ds; ++b) {
        const int sl = slots[b];
        p0_arr[b] = (sl == active_slot_) ? kv_.pos : batch_slots_[sl].pos;
        std::memcpy(h_embed_stage_ + static_cast<size_t>(b) * H,
                    he + static_cast<size_t>(prev_toks[b]) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16));
    }

    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_embed_in, h_embed_stage_,
                                      static_cast<size_t>(B_ds) * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_ds_prev_toks, prev_toks,
                                      static_cast<size_t>(B_ds) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        for (int b = 0; b < B_ds; ++b) {
            const size_t row0 = static_cast<size_t>(b) * T_ds;
            launch_dsv41_embed_expand(gb.d_embed_in + static_cast<size_t>(b) * H, gb.d_iota_tok,
                                      gb.d_ds_h + row0 * hc * H, gb.d_ds_pre + row0 * hc, 1, H, hc, s);
            for (int t = 1; t < T_ds; ++t) {
                launch_dsv41_embed_expand(gb.d_ds_noise, gb.d_iota_tok,
                                          gb.d_ds_h + (row0 + t) * hc * H,
                                          gb.d_ds_pre + (row0 + t) * hc, 1, H, hc, s);
            }
        }

        const float* fc = reinterpret_cast<const float*>(gb.rope_win);
        for (int mb = 0; mb < 3; ++mb) {
            const auto& mw = weights_.tp_mtp_layer(r, mb);
            const int inter_r = Dsv41Weights::tp_inter_size(nl + mb, r);

            launch_dsv41_hc_mix_split(gb.d_ds_h, mw.hc_attn_fn, mw.hc_attn_scale, mw.hc_attn_base,
                                      cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                      M_ds, H, hc, gb.a_pre, gb.a_post, gb.a_comb, s,
                                      reinterpret_cast<float*>(ws_[r].exl3_scratch));
            launch_dsv41_hc_pre_rmsnorm(gb.d_ds_h, gb.d_ds_pre, mw.attn_norm, cfg.rms_norm_eps, M_ds, H, hc, gb.x_f32, gb.x_f16, s);
            launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, mw.wq_a, gb.qr, nullptr, M_ds, s);
            launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, mw.wkv,  gb.kv, nullptr, M_ds, s);
            launch_dsv41_finish(gb.qr, mw.q_norm, cfg.rms_norm_eps, M_ds, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::NONE, gb.qr_f16, s);
            launch_exl3_linear(gb.qr_f16, ws_[r].exl3_scratch, mw.wq_b, gb.q, nullptr, M_ds, s);

            for (int b = 0; b < B_ds; ++b) {
                auto& kv = get_kv(slots[b], r);
                const int p0 = p0_arr[b];
                const size_t row0 = static_cast<size_t>(b) * T_ds;
                float* q_b  = gb.q      + row0 * nh_r * cfg.head_dim;
                float* kv_b = gb.kv     + row0 * cfg.head_dim;
                float* o_b  = gb.o_attn + row0 * nh_r * cfg.head_dim;

                launch_dsv41_finish(q_b, nullptr, 0.0f, T_ds * nh_r, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, nh_r, 1, false,
                                    Dsv41QuantMode::NONE, nullptr, s);
                launch_dsv41_finish(kv_b, mw.kv_norm, cfg.rms_norm_eps, T_ds, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, 1, 1, false,
                                    Dsv41QuantMode::FP8_E4M3, nullptr, s);

                const int ring_start = std::max(0, p0 - cfg.sliding_window);
                const int ring_end = std::min(p0, kv.dspark_pos);
                const int n_ring = std::max(0, ring_end - ring_start);
                if (n_ring > 0) {
                    launch_dsv41_gather_ring(kv.dspark_ring_kv[mb], gb.d_ds_allkv, ring_start, n_ring, cfg.head_dim, cfg.sliding_window, s);
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_ds_allkv + static_cast<size_t>(n_ring) * cfg.head_dim, kv_b,
                                              static_cast<size_t>(T_ds) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
                launch_dsv41_sparse_attn_ex(
                    q_b, gb.d_ds_allkv, nullptr, mw.attn_sink, nullptr, 0,
                    T_ds, nh_r, cfg.head_dim, 0, 0, n_ring + T_ds,
                    1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                    o_b, /*ring_mode=*/false, /*bidir_end=*/n_ring + T_ds, s);
                launch_dsv41_finish(o_b, nullptr, 0.0f, T_ds * nh_r, cfg.head_dim, cfg.qk_rope_head_dim, fc, p0, nh_r, 1, true,
                                    Dsv41QuantMode::NONE, nullptr, s);
            }
            launch_dsv41_finish(gb.o_attn, nullptr, 0.0f, M_ds * og_r, 4096, 0, nullptr, 0, 1, 1, false,
                                Dsv41QuantMode::FP8_E4M3, gb.o_f16, s);

            k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, M_ds, og_r), 256, 0, s>>>(gb.o_f16, gb.wo_cat, M_ds, og_r, 4096);
            Exl3GroupOp mwop;
            mwop.count = og_r; mwop.K = 4096; mwop.N = cfg.o_lora_rank; mwop.bits = mw.wo_a[0].bits;
            for (int g = 0; g < og_r; ++g) {
                mwop.trellis[g] = mw.wo_a[g].trellis; mwop.suh[g] = mw.wo_a[g].suh; mwop.svh[g] = mw.wo_a[g].svh;
                mwop.x[g] = gb.wo_cat + static_cast<size_t>(g) * M_ds * 4096;
                mwop.y_f16[g] = gb.wo_parts + static_cast<size_t>(g) * M_ds * cfg.o_lora_rank;
            }
            launch_exl3_group_linear(mwop, ws_[r].exl3_scratch, M_ds, s);
            k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, M_ds, og_r), 256, 0, s>>>(
                gb.wo_parts, gb.wo_cat, og_r, M_ds, cfg.o_lora_rank);
            launch_exl3_linear(gb.wo_cat, ws_[r].exl3_scratch, mw.wo_b, gb.y_f32, nullptr, M_ds, s);
            tp4_comm_.allreduce_hc_post_f32(r, gb.y_f32, gb.d_ds_h, gb.a_post, gb.a_comb, M_ds, hc, s);

            launch_dsv41_hc_mix_split(gb.d_ds_h, mw.hc_ffn_fn, mw.hc_ffn_scale, mw.hc_ffn_base,
                                      cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                      M_ds, H, hc, gb.f_pre, gb.f_post, gb.f_comb, s,
                                      reinterpret_cast<float*>(ws_[r].exl3_scratch));
            launch_dsv41_hc_pre_rmsnorm(gb.d_ds_h, gb.a_pre, mw.ffn_norm, cfg.rms_norm_eps, M_ds, H, hc, nullptr, gb.x_f16, s);
            launch_dsv41_moe_route(ws_[r].cublas, gb.x_f16, mw.gate_weight, mw.gate_bias, cfg.routed_scaling_factor,
                                   M_ds, H, cfg.dspark_n_routed_experts, cfg.dspark_num_experts_per_tok, gb.moe_idx, gb.moe_w, gb.moe_sc, s);
            launch_dsv41_moe_forward_dev(ws_[r], mw, true, mb, gb.x_f16, gb.moe_idx, gb.moe_w, M_ds, H,
                                         inter_r, cfg.dspark_num_experts_per_tok, cfg.swiglu_limit, gb.y_f32, s);
            tp4_comm_.allreduce_hc_post_f32(r, gb.y_f32, gb.d_ds_h, gb.f_post, gb.f_comb, M_ds, hc, s);
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_ds_pre, gb.f_pre, static_cast<size_t>(M_ds) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }

        const auto& m2 = weights_.tp_mtp_layer(r, 2);
        k_tp4_hc_collapse<<<dim3((H + 255) / 256, M_ds), 256, 0, s>>>(gb.d_ds_h, gb.d_ds_pre, gb.y_f32, M_ds, H, hc);
        launch_dsv41_hc_pre_rmsnorm(gb.d_ds_h, gb.d_ds_pre, m2.mtp_norm, cfg.rms_norm_eps, M_ds, H, hc, nullptr, gb.x_f16, s);
        launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), gb.d_ds_logits, nullptr, M_ds, s);
    });

    const int mr = cfg.dspark_markov_rank;
    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto s = ws_[r].compute_stream;
        const auto& m2 = weights_.tp_mtp_layer(r, 2);
        const int lv = Dsv41Weights::tp_vocab_size(r);
        const int vo = Dsv41Weights::tp_vocab_offset(r);
        const float alpha = 1.0f, beta = 0.0f;
        HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
        for (int i = 0; i < T_ds; ++i) {
            const int32_t* d_prev = (i > 0) ? (gb.d_argmax_gid + (i - 1) * B_ds) : gb.d_ds_prev_toks;
            k_tp4_gather_bf16_rows_to_f16<<<B_ds, mr, 0, s>>>(m2.markov_w1, d_prev, gb.d_ds_m1_f16, B_ds, mr);
            if (r == 0) {
                k_tp4_dspark_conf_dot_batch<<<B_ds, 256, 0, s>>>(
                    gb.y_f32, m2.markov_w1, m2.confidence_proj, d_prev, B_ds, T_ds, i, H, mr, gb.d_ds_conf + i * B_ds);
            }
            HF_CUBLAS_CHECK(cublasGemmEx(
                ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                lv, B_ds, mr, &alpha,
                m2.markov_w2, CUDA_R_16F, mr,
                gb.d_ds_m1_f16, CUDA_R_16F, mr,
                &beta, gb.d_ds_m_logits, CUDA_R_32F, lv,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            k_tp4_add_strided_f32<<<dim3((lv + 255) / 256, B_ds), 256, 0, s>>>(
                gb.d_ds_logits, gb.d_ds_m_logits, B_ds, T_ds, i, lv);
            tp4_comm_.argmax_sharded_f32(r, gb.d_ds_m_logits, B_ds, lv, vo, gb.d_argmax_gid + i * B_ds, nullptr, s);
        }
        if (r == 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_tok_pin_, gb.d_argmax_gid, static_cast<size_t>(M_ds) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_dspark_conf_pin_, gb.d_ds_conf, static_cast<size_t>(M_ds) * sizeof(float), cudaMemcpyDeviceToHost, s));
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    });

    float cum_th = (dspark_cum_th_ >= 0.0f) ? dspark_cum_th_ : 0.22f;
    if (dspark_cum_th_ < 0.0f) {
        if (const char* cm = std::getenv("NEFON_DSV41_DSPARK_CUM"); cm && cm[0] != '\0') {
            cum_th = std::clamp(static_cast<float>(std::atof(cm)), 0.0f, 1.0f);
        }
    }
    for (int b = 0; b < B_ds; ++b) {
        float cum = 1.0f;
        for (int i = 0; i < T_ds; ++i) {
            const float cf = h_dspark_conf_pin_[i * B_ds + b];
            const int32_t tk = h_dspark_tok_pin_[i * B_ds + b];
            cum *= std::clamp(cf, 0.0f, 1.0f);
            if (i > 0 && (cf < opts_.dspark_conf_threshold || (cum_th > 0.0f && cum < cum_th))) break;
            out_tokens[b].push_back(tk);
            out_confs[b].push_back(cf);
            if (tk == tokenizer_.eos_token_id()) break;
        }
    }
}

void Dsv41Engine::dspark_seed_ragged_tp4(
    const int32_t keep_n[kDsv41RaggedMaxSlots], int M, int B, const int* slots, const int* pos0_arr
) {
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3 || M <= 0 || B <= 0) return;
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    auto get_kv = [&](int slot, int r) -> Dsv41KvState& {
        return (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
    };
    std::memcpy(h_ragged_keep_pin_, keep_n, static_cast<size_t>(B) * sizeof(int32_t));
    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto s = ws_[r].compute_stream;
        const auto& m0 = weights_.tp_mtp_layer(r, 0);
        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_ragged_keep, h_ragged_keep_pin_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
        launch_dsv41_f32_to_f16(gb.d_taps, gb.x_f16, static_cast<size_t>(M) * 3 * H, s);
        launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, m0.main_proj, gb.d_ds_main_x, nullptr, M, s);
        launch_dsv41_finish(gb.d_ds_main_x, m0.main_norm, cfg.rms_norm_eps, M, H, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, gb.x_f16, s);
        const float* fc = reinterpret_cast<const float*>(gb.rope_win);
        for (int mb = 0; mb < 3; ++mb) {
            const auto& mw = weights_.tp_mtp_layer(r, mb);
            launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, mw.wkv, gb.d_ds_kv_tmp, nullptr, M, s);
            launch_dsv41_finish_pos(gb.d_ds_kv_tmp, mw.kv_norm, cfg.rms_norm_eps, M, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, gb.d_ragged_meta->row_pos, 0, 1, 1, false,
                                    Dsv41QuantMode::FP8_E4M3, nullptr, s);
            launch_dsv41_ragged_write_dspark_ring(gb.d_ds_kv_tmp, gb.d_ragged_meta, gb.d_ragged_keep,
                                                  mb, M, cfg.head_dim, cfg.sliding_window, s);
        }
        for (int b = 0; b < B; ++b) {
            get_kv(slots[b], r).dspark_pos = pos0_arr[b] + keep_n[b];
        }
    });
    for (int b = 0; b < B; ++b) {
        const int sl = slots[b];
        const int dp = pos0_arr[b] + keep_n[b];
        if (sl == active_slot_) kv_.dspark_pos = dp;
        else batch_slots_[sl].dspark_pos = dp;
    }
}

void Dsv41Engine::decode_ragged_spec_tp4(
    const RaggedSpecSlotIn* inputs, int B, RaggedSpecSlotOut* outputs
) {
    if (B <= 0 || B > kMaxBatchSlots || !weights_.is_tp()) return;
    static const bool rprof = (std::getenv("NEFON_DSV41_RAGGED_PROF") && std::getenv("NEFON_DSV41_RAGGED_PROF")[0] == '1');
    static uint64_t rprof_calls = 0;
    const auto rp_t0 = rprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    double rp_rank_ms[4] = {};
    double rp_rank_cold_ms[4] = {};
    uint64_t rp_cm0 = 0, rp_vh0 = 0, rp_lh0 = 0;
    if (rprof) get_moe_stats(rp_vh0, rp_lh0, rp_cm0);
    ensure_ephemeral_tp4(true);
    flush_engram_prefetch();

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int hpg = cfg.num_attention_heads / cfg.o_groups;
    const int nl = cfg.num_hidden_layers;

    auto get_kv = [&](int slot, int r) -> Dsv41KvState& {
        return (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
    };
    auto get_hist = [&](int slot) -> std::vector<int32_t>& {
        return (slot == active_slot_) ? token_history_ : batch_slots_[slot].token_history;
    };

    // 1. Pack M_tot <= 32 tokens across all B slots (clamp per-slot drafts if needed)
    int slots_arr[kMaxBatchSlots] = {};
    int pos0_arr[kMaxBatchSlots] = {};
    int32_t slot_off[kMaxBatchSlots] = {};
    int32_t slot_len[kMaxBatchSlots] = {};
    float slot_temp[kMaxBatchSlots] = {};
    float slot_top_p[kMaxBatchSlots] = {};
    int slot_top_k[kMaxBatchSlots] = {};
    float slot_min_p[kMaxBatchSlots] = {};
    int32_t slot_sup_tok[kMaxBatchSlots];
    float slot_sup_bias[kMaxBatchSlots] = {};
    for (int i = 0; i < kMaxBatchSlots; ++i) slot_sup_tok[i] = -1;
    bool any_unbound_dec = false;
    float h_dec_alphas[32] = {};
    uint64_t* slot_rng[kMaxBatchSlots] = {};
    const int32_t* slot_drafts[kMaxBatchSlots] = {};
    const uint32_t* slot_grammar_mask[kMaxBatchSlots] = {};
    int slot_forced_cnt[kMaxBatchSlots] = {};
    int slot_grammar_stride[kMaxBatchSlots] = {};
    int32_t packed_toks[32] = {};
    int M_tot = 0;
    bool any_spec = false;

    for (int b = 0; b < B; ++b) {
        outputs[b].accepted = 0;
        outputs[b].emitted.clear();
        const int sl = inputs[b].slot;
        slots_arr[b] = sl;
        const int pb = (sl == active_slot_) ? kv_.pos : batch_slots_[sl].pos;
        pos0_arr[b] = pb;
        const int max_k_for_slot = std::min(
            Dsv41KvState::kMaxSpecBackup - 1,
            std::max(0, (32 - M_tot) - (B - b))); // reserve >=1 row for each remaining slot
        const int K_b = std::min(static_cast<int>(inputs[b].drafts.size()), max_k_for_slot);
        const int len_b = 1 + K_b;
        if (K_b > 0) any_spec = true;

        slot_off[b] = M_tot;
        slot_len[b] = len_b;
        slot_temp[b] = inputs[b].temperature;
        slot_top_p[b] = inputs[b].top_p;
        slot_top_k[b] = inputs[b].top_k;
        slot_min_p[b] = inputs[b].min_p;
        slot_sup_tok[b] = inputs[b].suppress_tok;
        slot_sup_bias[b] = inputs[b].suppress_bias;
        slot_rng[b] = inputs[b].rng;
        slot_drafts[b] = (K_b > 0) ? inputs[b].drafts.data() : nullptr;
        slot_grammar_mask[b] = inputs[b].grammar_mask;
        slot_forced_cnt[b] = std::min(K_b, std::max(0, inputs[b].forced_accept_count));
        slot_grammar_stride[b] = inputs[b].grammar_mask_stride;

        const float ub_b = slot_unbound_alpha_[slots_arr[b]];
        if (ub_b > 0.0f) any_unbound_dec = true;
        for (int lt = 0; lt < len_b; ++lt) h_dec_alphas[M_tot + lt] = ub_b;
        packed_toks[M_tot] = inputs[b].cur_tok;
        for (int i = 0; i < K_b; ++i) packed_toks[M_tot + 1 + i] = inputs[b].drafts[i];
        M_tot += len_b;

        if (sl == active_slot_) {
            live_last_logits_.clear();
            live_last_logits_pos_ = -1;
        } else {
            batch_slots_[sl].live_last_logits.clear();
            batch_slots_[sl].live_last_logits_pos = -1;
        }
    }

    const bool is_tree_step = (B == 1 && inputs[0].grammar_mask == nullptr &&
                               !inputs[0].tree_parents.empty() &&
                               static_cast<int>(inputs[0].tree_parents.size()) == slot_len[0] &&
                               slot_len[0] >= 3 && slot_len[0] <= 8);
    int node_depth[8] = {};
    uint32_t node_vis_mask[8] = {};
    int tree_comp_cnt[Dsv41KvState::kNumKvSrc] = {};
    int tree_old_clen_host[Dsv41KvState::kNumKvSrc] = {};
    int tree_odd_rows[Dsv41KvState::kNumKvSrc][8] = {};
    int tree_parent_rows[Dsv41KvState::kNumKvSrc][8] = {};
    int32_t tree_pair_pos[Dsv41KvState::kNumKvSrc][8] = {};
    uint32_t tree_comp_mask[Dsv41KvState::kNumKvSrc][8] = {};
    if (is_tree_step) {
        slot_drafts[0] = nullptr; // sample all M_tot tree nodes without early linear break
        node_depth[0] = 0;
        node_vis_mask[0] = 1u;
        for (int m = 1; m < M_tot; ++m) {
            const int par = inputs[0].tree_parents[m];
            node_depth[m] = node_depth[par] + 1;
            node_vis_mask[m] = node_vis_mask[par] | (1u << m);
        }
        const auto& kv0 = get_kv(slots_arr[0], 0);
        const int pb0 = pos0_arr[0];
        for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
            const auto& cb = kv0.comp[ks];
            tree_old_clen_host[ks] = cb.clen;
            if (cb.ratio == 1) {
                tree_comp_cnt[ks] = M_tot;
                for (int m = 0; m < M_tot; ++m) {
                    tree_pair_pos[ks][m] = pb0 + node_depth[m];
                    tree_comp_mask[ks][m] = node_vis_mask[m];
                }
            } else {
                int np = 0;
                for (int m = 0; m < M_tot; ++m) {
                    const int rpos = pb0 + node_depth[m];
                    if (rpos >= cb.causal_offset && (((rpos - cb.causal_offset) & 1) == 1)) {
                        if (m == 0 && !cb.has_half) continue;
                        tree_odd_rows[ks][np] = m;
                        tree_parent_rows[ks][np] = (m == 0) ? -1 : inputs[0].tree_parents[m];
                        tree_pair_pos[ks][np] = rpos - 1;
                        ++np;
                    }
                }
                tree_comp_cnt[ks] = np;
                for (int q = 0; q < M_tot; ++q) {
                    uint32_t cm = 0u;
                    for (int p = 0; p < np; ++p) {
                        if ((node_vis_mask[q] >> tree_odd_rows[ks][p]) & 1u) cm |= (1u << p);
                    }
                    tree_comp_mask[ks][q] = cm;
                }
            }
        }
    }

    // 2. Append packed tokens to each slot's token_history & submit async Engram reads
    eg_row_ids_host_.resize(static_cast<size_t>(M_tot) * 2 * 24);
    if (is_tree_step) {
        const int sl = slots_arr[0];
        const int pb = pos0_arr[0];
        auto& hist = get_hist(sl);
        if (static_cast<int>(hist.size()) < pb) hist.resize(pb, tokenizer_.pad_token_id());
        const int ctx_start = std::max(0, pb - 8);
        const int ctx_len = pb - ctx_start;
        std::vector<int32_t> tmp_hist;
        tmp_hist.reserve(static_cast<size_t>(ctx_len + 8));
        for (int m = 0; m < M_tot; ++m) {
            tmp_hist.assign(hist.begin() + ctx_start, hist.begin() + pb);
            int chain[8];
            int cl = 0;
            for (int cur = m; cur >= 0; cur = inputs[0].tree_parents[cur]) chain[cl++] = cur;
            for (int ci = cl - 1; ci >= 0; --ci) tmp_hist.push_back(packed_toks[chain[ci]]);
            tokenizer_.compute_engram_rows(tmp_hist.data(), static_cast<int>(tmp_hist.size()),
                                           static_cast<int>(tmp_hist.size()) - 1, 1,
                                           eg_row_ids_host_.data() + static_cast<size_t>(m) * 2 * 24);
        }
    } else {
        for (int b = 0; b < B; ++b) {
            const int sl = slots_arr[b];
            const int pb = pos0_arr[b];
            const int off = slot_off[b];
            const int len = slot_len[b];
            auto& hist = get_hist(sl);
            if (static_cast<int>(hist.size()) < pb) hist.resize(pb, tokenizer_.pad_token_id());
            hist.resize(pb + len);
            for (int i = 0; i < len; ++i) hist[pb + i] = packed_toks[off + i];
            tokenizer_.compute_engram_rows(hist.data(), pb + len, pb, len,
                                           eg_row_ids_host_.data() + static_cast<size_t>(off) * 2 * 24);
        }
    }
    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    for (int ei = 0; ei < 2; ++ei) {
        eg_flat_ids_[ei].resize(static_cast<size_t>(M_tot) * 24);
        for (int m = 0; m < M_tot; ++m) {
            std::memcpy(&eg_flat_ids_[ei][static_cast<size_t>(m) * 24],
                        &eg_row_ids_host_[(static_cast<size_t>(m) * 2 + ei) * 24], 24 * sizeof(int64_t));
        }
        eg_batch[ei] = weights_.engram_reader().submit_rows(ei, eg_flat_ids_[ei].data(), M_tot * 24,
                                                            h_eg_codes_pin_[ei], h_eg_scales_pin_[ei]);
    }

    // 3. Pre-allocate / COW paged KV pages for all B slots before rank loop
    if (paged_kv_enabled_) {
        for (int b = 0; b < B; ++b) {
            const int sl = slots_arr[b];
            const int len = slot_len[b];
            const auto& kv0 = get_kv(sl, 0);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                const auto& cb0 = kv0.comp[ks];
                const int delta = is_tree_step
                    ? tree_comp_cnt[ks]
                    : ((cb0.ratio == 1) ? len : ((len + (cb0.has_half ? 1 : 0)) / 2));
                if (delta > 0) prepare_slot_pages_for_write_tp4(sl, ks, cb0.clen, cb0.clen + delta);
            }
        }
    }

    // 4. Populate per-rank Dsv41RaggedMeta (pinned host -> 1 async H2D)
    for (int r = 0; r < 4; ++r) {
        auto& meta = *h_ragged_meta_pin_[r];
        std::memset(&meta, 0, sizeof(meta));
        meta.M = M_tot;
        meta.B = B;
        for (int b = 0; b < B; ++b) {
            const int sl = slots_arr[b];
            const auto& kv = get_kv(sl, r);
            meta.slot_pos0[b] = pos0_arr[b];
            meta.slot_len[b]  = slot_len[b];
            meta.slot_off[b]  = slot_off[b];
            for (int lt = 0; lt < slot_len[b]; ++lt) {
                const int m = slot_off[b] + lt;
                meta.row_slot[m]     = b;
                meta.row_pos[m]      = is_tree_step ? (pos0_arr[b] + node_depth[lt]) : (pos0_arr[b] + lt);
                meta.row_local_t[m]  = lt;
                meta.row_vis_mask[m] = is_tree_step ? node_vis_mask[lt] : 0u;
            }
            for (int li = 0; li < nl; ++li) {
                meta.slot_ring_kv[li][b]  = kv.layer_ring_kv[li];
                meta.slot_bak_ring[li][b] = kv.bak_layer_rings[li];
            }
            for (int mb = 0; mb < 3; ++mb) {
                meta.slot_dspark_ring[mb][b] = kv.dspark_ring_kv[mb];
            }
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                const auto& cb = kv.comp[ks];
                const int delta = is_tree_step
                    ? tree_comp_cnt[ks]
                    : ((cb.ratio == 1) ? slot_len[b] : ((slot_len[b] + (cb.has_half ? 1 : 0)) / 2));
                const int clen_after = cb.clen + delta;
                meta.slot_topk_cnt[ks][b]   = std::min(cfg.index_topk, clen_after);
                meta.slot_page_table[ks][b] = cb.paged ? cb.d_page_table : nullptr;
                meta.slot_ckv_codes[ks][b]  = cb.ckv_codes;
                meta.slot_ckv_scales[ks][b] = cb.ckv_scales;
            }
        }
    }

    // 5. Gather M_tot BF16 embeddings
    const __nv_bfloat16* he = weights_.host_embed_weight();
    for (int m = 0; m < M_tot; ++m) {
        std::memcpy(h_embed_stage_ + static_cast<size_t>(m) * H,
                    he + static_cast<size_t>(packed_toks[m]) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16));
    }

    int M_pad = M_tot;
    const int graph_bi = tp4_graph_bucket(M_tot, M_pad);
    const char* cg_env = std::getenv("NEFON_DSV41_CUDA_GRAPH");
    const bool use_graph = !(cg_env && cg_env[0] == '0') && (graph_bi >= 0);
    if (!use_graph) M_pad = M_tot;
    const char* fm_env = std::getenv("NEFON_DSV41_FLAT_MOE");
    const bool cur_flat_moe = !(fm_env && fm_env[0] == '0');
    if (cur_flat_moe != last_flat_moe_) { invalidate_tp4_graphs(); last_flat_moe_ = cur_flat_moe; }
    const bool cap_taps = opts_.enable_dspark && weights_.num_mtp_layers() == 3 && tap_cap_ >= M_tot;

    uint32_t vl_row_mask = 0u;
    for (int b = 0; b < B; ++b) {
        if (slot_has_vision_[slots_arr[b]] != 0u) {
            for (int lt = 0; lt < slot_len[b]; ++lt) {
                const int m = slot_off[b] + lt;
                if (m < 32) vl_row_mask |= (1u << m);
            }
        }
    }

    const char* pg_env_d = std::getenv("NEFON_DSV41_PREGATE");
    const bool use_pregate_d = (pg_env_d && pg_env_d[0] == '1') && (M_pad <= 8) && (weights_.host_expert_count() > 0) &&
                               !(std::getenv("NEFON_DSV41_DEV_MOE") && std::getenv("NEFON_DSV41_DEV_MOE")[0] == '0');
    int max_pg_d = 2;
    if (const char* pm = std::getenv("NEFON_DSV41_PREGATE_MAX"); pm && pm[0] >= '0' && pm[0] <= '9') {
        max_pg_d = std::atoi(pm);
    }
    float pg_min_w_d = 0.22f;
    if (const char* pw = std::getenv("NEFON_DSV41_PREGATE_MIN_W"); pw && pw[0] != '\0') {
        pg_min_w_d = std::clamp(static_cast<float>(std::atof(pw)), 0.0f, 1.0f);
    }
    const char* ir_env_d = std::getenv("NEFON_DSV41_VERIFY_IDX_REUSE");
    const bool use_idx_reuse_d = (ir_env_d && ir_env_d[0] == '1');

    // 100% Lossless Causal Prefix-Certified Ghost-Cold Speculative Gating (KL = 0):
    // For solo B=1 speculative verification (tree or linear), root row 0 and high-survival prefix rows
    // [0..exact_m-1] execute with full exact cold-expert DMA; tail/branch rows [exact_m..M_tot-1] skip
    // cold-expert PCIe DMA and set their bit in `step_dirty_mask` if an uncached expert is hit.
    // Verification ONLY advances into a node whose `step_dm` bit is 0 across ALL 4 ranks!
    int ep_val_d = 999;
    if (B == 1 && M_tot >= 3 && (inputs[0].grammar_mask == nullptr || inputs[0].grammar_mask_stride > 0) &&
        weights_.host_expert_count() > 0) {
        static const int ghost_rag_env = []() {
            const char* e = std::getenv("NEFON_DSV41_GHOST_COLD");
            return (e && e[0] == '1') ? 1 : 0;
        }();
        const int ghost_rag = (ghost_cold_mode_ >= 0) ? ghost_cold_mode_ : ghost_rag_env;
        if (ghost_rag != 0) {
            static const double ghost_surv = []() {
                if (const char* e = std::getenv("NEFON_DSV41_GHOST_SURV"); e && e[0] != '\0')
                    return std::clamp(std::atof(e), 0.05, 0.99);
                return 0.45;
            }();
            static const int ghost_cap = []() {
                if (const char* e = std::getenv("NEFON_DSV41_GHOST_MAX_EXACT"); e && e[0] >= '1' && e[0] <= '8')
                    return std::atoi(e);
                return 2;
            }();
            int exact_m = 1; // row 0 (root cur_tok) is ALWAYS certified exact
            double surv = 1.0;
            const int cap_m = std::min(M_tot, ghost_cap);
            const int n_cf = static_cast<int>(inputs[0].confs.size());
            for (int i = 0; i < n_cf && exact_m < cap_m; ++i) {
                if (is_tree_step && inputs[0].tree_parents[1 + i] != i) break; // stop at end of main chain
                surv *= std::clamp<double>(inputs[0].confs[i], 0.0, 1.0);
                if (surv >= ghost_surv) ++exact_m;
                else break;
            }
            if (exact_m < M_tot) ep_val_d = exact_m;
        }
    }

    // 6. Parallel 4-GPU 40-layer ragged speculative forward (with optional Hybrid CPU+GPU Cold-Expert Pool)
    const char* cpu_cold_env = std::getenv("NEFON_DSV41_CPU_COLD");
    const bool use_cpu_cold_step = !(cpu_cold_env && cpu_cold_env[0] == '0') &&
                                   cpu_exl3_pool_.active() && use_graph &&
                                   (M_pad <= 32) && (weights_.host_expert_count() > 0) &&
                                   h_x_cpu_f16_ != nullptr && h_y_cpu_f32_ != nullptr && gb_[0].d_y_cpu_f32 != nullptr;
    int cpu_cold_max_m = 2;
    if (cpu_cold_max_m_ > 0) {
        cpu_cold_max_m = std::clamp(cpu_cold_max_m_, 1, 8);
    } else if (const char* e = std::getenv("NEFON_DSV41_CPU_COLD_MAX_M"); e && e[0] >= '1' && e[0] <= '8') {
        cpu_cold_max_m = std::clamp(std::atoi(e), 1, 8);
    }
    double cpu_cold_ratio = 0.85;
    if (cpu_cold_ratio_ >= 0.0f) {
        cpu_cold_ratio = std::clamp<double>(cpu_cold_ratio_, 0.0, 4.0);
    } else if (const char* e = std::getenv("NEFON_DSV41_CPU_COLD_RATIO"); e && e[0] != '\0') {
        cpu_cold_ratio = std::clamp(std::atof(e), 0.0, 4.0);
    }
    int cpu_cold_min_gpu = 1;
    if (cpu_cold_min_gpu_ > 0) {
        cpu_cold_min_gpu = std::clamp(cpu_cold_min_gpu_, 1, 16);
    } else if (const char* e = std::getenv("NEFON_DSV41_CPU_COLD_MIN_GPU"); e && e[0] >= '1' && e[0] <= '9') {
        cpu_cold_min_gpu = std::clamp(std::atoi(e), 1, 16);
    }
    double cpu_cold_overlap_credit = 0.0; // both GPU copy_stream and CPU start at ev_resolve; makespan floor handles sl_bk overlap
    if (cpu_cold_credit_ >= 0.0f) {
        cpu_cold_overlap_credit = std::clamp<double>(cpu_cold_credit_, 0.0, 1.0);
    } else if (const char* e = std::getenv("NEFON_DSV41_CPU_COLD_CREDIT"); e && e[0] != '\0') {
        cpu_cold_overlap_credit = std::clamp(std::atof(e), 0.0, 1.0);
    }

    struct LayerColdBarrier {
        std::atomic<int> arrived{0};
        std::atomic<int> phase{0};
        uint8_t cpu_skip[4][Dsv41DevMoeMiss::kMaxRoutes] = {};
        int n_cpu_tasks = 0;
        uint64_t total_cpu_exp = 0;
        double total_cpu_wait_ms = 0.0;
    } cold_bar;

    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        ws_[r].step_dirty_mask = 0u;
        if (ws_[r].dev_moe_ready && ws_[r].d_exact_prefix && ws_[r].h_exact_prefix && ws_[r].last_exact_prefix != ep_val_d) {
            *ws_[r].h_exact_prefix = ep_val_d;
            HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].d_exact_prefix, ws_[r].h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ws_[r].last_exact_prefix = ep_val_d;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_ragged_meta, h_ragged_meta_pin_[r], sizeof(Dsv41RaggedMeta), cudaMemcpyHostToDevice, s));
        if (is_tree_step) {
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_tree_comp_mask, tree_comp_mask, sizeof(tree_comp_mask), cudaMemcpyHostToDevice, s));
        }

        // Save speculative checkpoints for all B slots in 1 kernel launch + ratio-2 half backups
        if (any_spec && !is_tree_step) {
            for (int b = 0; b < B; ++b) {
                auto& kv = get_kv(slots_arr[b], r);
                kv.bak_pos = pos0_arr[b];
                for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                    kv.bak_clen[ks] = kv.comp[ks].clen;
                    kv.bak_has_half[ks] = kv.comp[ks].has_half;
                    if (kv.comp[ks].ratio > 1 && kv.comp[ks].has_half) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(kv.bak_half_kvc[ks], kv.comp[ks].half_kvc, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(kv.bak_half_sc[ks],  kv.comp[ks].half_sc,  512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                    }
                }
            }
            launch_dsv41_ragged_ring_backup(gb.d_ragged_meta, M_tot, nl, s);
        }

        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_embed_in, h_embed_stage_,
                                      static_cast<size_t>(M_tot) * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, s));
        if (any_unbound_dec && unbound_sidecar_.loaded) {
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_row_alphas, h_dec_alphas,
                                          static_cast<size_t>(M_pad) * sizeof(float), cudaMemcpyHostToDevice, s));
        }
        launch_dsv41_embed_expand(gb.d_embed_in, gb.d_iota_tok, gb.h, gb.pre, M_tot, H, hc, s);
        if (M_pad > M_tot) {
            k_tp4_pad_rows_f32<<<dim3((hc * H + 255) / 256, M_pad - M_tot), 256, 0, s>>>(gb.h, M_tot, M_pad, hc * H);
            k_tp4_pad_rows_f32<<<dim3(1, M_pad - M_tot), 32, 0, s>>>(gb.pre, M_tot, M_pad, hc);
        }

        int active_kv_src = -1;
        for (int li = 0; li < nl; ++li) {
            const auto& lw = weights_.tp_layer(r, li);
            const int inter_r = Dsv41Weights::tp_inter_size(li, r);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                if (Dsv41KvState::kKvSrcLayers[ks] <= li) active_kv_src = ks;
            }
            if (cap_taps && (li == 37 || li == 38 || li == 39)) {
                const int j = li - 37;
                launch_dsv41_hc_mean(gb.h, gb.d_taps + static_cast<size_t>(j) * H, 3 * H, M_tot, H, hc, s);
            }

            if (li == 1 || li == 14) {
                const int ei = (li == 1) ? 0 : 1;
                const int owner = Dsv41Weights::tp_engram_owner(ei);
                if (r == owner && lw.engram.present && eg_batch[ei]) {
                    weights_.engram_reader().wait_batch(eg_batch[ei]);
                    HF_CUDA_CHECK(cudaMemcpyAsync(gb.eg_codes,  h_eg_codes_pin_[ei],  static_cast<size_t>(M_tot) * 24 * 256, cudaMemcpyHostToDevice, s));
                    HF_CUDA_CHECK(cudaMemcpyAsync(gb.eg_scales, h_eg_scales_pin_[ei], static_cast<size_t>(M_tot) * 24 * 8,   cudaMemcpyHostToDevice, s));
                    launch_dsv41_engram_apply(ws_[r].cublas, lw.engram, gb.eg_codes, gb.eg_scales,
                                              gb.eg_e16, gb.eg_kv, gb.h, cfg.rms_norm_eps, M_tot, H, hc, s);
                }
                tp4_comm_.broadcast_f32(r, owner, gb.h, gb.h, M_tot * hc * H, s);
                if (M_pad > M_tot) {
                    k_tp4_pad_rows_f32<<<dim3((hc * H + 255) / 256, M_pad - M_tot), 256, 0, s>>>(gb.h, M_tot, M_pad, hc * H);
                }
            }

            const float* eff_gb_d = (core_sidecar_.layer_dev(r, li) && core_sidecar_.layer_dev(r, li)->gate_bias)
                ? core_sidecar_.layer_dev(r, li)->gate_bias : lw.gate_bias;
            const bool do_pg_d = use_pregate_d && max_pg_d > 0 && (vl_row_mask == 0u) &&
                                 ws_[r].dev_moe_ready && ws_[r].lru.capacity >= 64 &&
                                 (M_pad * cfg.num_experts_per_tok <= 64);
            const bool g_ok = use_graph && tp_graphs_[r] && li < kGraphMaxL;
            auto emit_attn_pre = [&]() {
                launch_dsv41_hc_mix_split(gb.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          M_pad, H, hc, gb.a_pre, gb.a_post, gb.a_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(gb.h, gb.pre, lw.attn_norm, cfg.rms_norm_eps, M_pad, H, hc, gb.x_f32, gb.x_f16, s);
                if (do_pg_d) {
                    launch_dsv41_hc_pre_comb_rmsnorm(gb.h, gb.a_pre, gb.a_comb, lw.ffn_norm, cfg.rms_norm_eps, M_pad, H, hc, ws_[r].moe_x_exp, s);
                    launch_dsv41_moe_route(ws_[r].cublas, ws_[r].moe_x_exp, lw.gate_weight, eff_gb_d, cfg.routed_scaling_factor,
                                           M_pad, H, cfg.n_routed_experts, cfg.num_experts_per_tok, ws_[r].d_pg_idx, ws_[r].d_pg_w, gb.moe_sc, s);
                }
                if (M_pad <= 8 && lw.wq_a.bits == lw.wkv.bits && (lw.wq_a.bits == 4 || lw.wq_a.bits == 5 || lw.wq_a.bits == 6)) {
                    Exl3MultiProj6 mp; mp.count = 2;
                    mp.w[0] = &lw.wq_a; mp.y_f32[0] = gb.qr;
                    mp.w[1] = &lw.wkv;  mp.y_f32[1] = gb.kv;
                    launch_exl3_multi_linear_kbit(gb.x_f16, ws_[r].exl3_scratch, mp, M_pad, lw.wq_a.bits, s);
                } else {
                    launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, lw.wq_a, gb.qr, nullptr, M_pad, s);
                    launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, lw.wkv,  gb.kv, nullptr, M_pad, s);
                }
                launch_dsv41_finish(gb.qr, lw.q_norm, cfg.rms_norm_eps, M_pad, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                    Dsv41QuantMode::NONE, gb.qr_f16, s);
                launch_exl3_linear(gb.qr_f16, ws_[r].exl3_scratch, lw.wq_b, gb.q, nullptr, M_pad, s);
            };
            if (g_ok) {
                auto& sl_g = tp_graphs_[r]->attn_pre[li][graph_bi][do_pg_d ? 1 : 0];
                tp4_run_graph_slot(sl_g.exec, sl_g.state, true, s, emit_attn_pre);
            } else {
                emit_attn_pre();
            }
            const int pg_n_d = M_tot * cfg.num_experts_per_tok;
            if (do_pg_d && pg_n_d > 0) {
                cudaStream_t pfs = ws_[r].prefetch_stream ? ws_[r].prefetch_stream : ws_[r].copy_stream;
                HF_CUDA_CHECK(cudaEventRecord(ws_[r].ev_pg_ready, s));
                HF_CUDA_CHECK(cudaStreamWaitEvent(pfs, ws_[r].ev_pg_ready, 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_pg_idx, ws_[r].d_pg_idx,
                                              static_cast<size_t>(pg_n_d) * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, pfs));
                if (ws_[r].h_pg_w) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_pg_w, ws_[r].d_pg_w,
                                                  static_cast<size_t>(pg_n_d) * sizeof(float),
                                                  cudaMemcpyDeviceToHost, pfs));
                }
            }

            const int ratio = cfg.ratio_for_layer(li);
            const float* fc = reinterpret_cast<const float*>(ratio ? gb.rope_comp : gb.rope_win);
            const bool comp_cand_layer = (li == cfg.candidate_source_layer_id);
            const bool use_cand_layer  = (li > cfg.candidate_source_layer_id);

            // 1. Per-slot KV compressor (only 4 layers: L2, L8, L14, L20)
            if (ratio > 0 && active_kv_src >= 0 && lw.compressor.present) {
                if (is_tree_step) {
                    auto& kv = get_kv(slots_arr[0], r);
                    auto& cb = kv.comp[active_kv_src];
                    HF_CUDA_CHECK(cudaMemcpyAsync(
                        gb.d_tree_comp_x + static_cast<size_t>(active_kv_src) * 8 * H,
                        gb.x_f16, static_cast<size_t>(M_tot) * H * sizeof(half), cudaMemcpyDeviceToDevice, s));
                    const int old_clen = cb.clen;
                    const int new_clen = tree_comp_cnt[active_kv_src];
                    if (new_clen > 0) {
                        if (ratio == 1) {
                            launch_dsv41_compress(ws_[r].cublas, lw.compressor, gb.x_f16, gb.ckv_tmp,
                                                  gb.comp_scr16, gb.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                        } else {
                            launch_dsv41_compress_tree_ratio2(
                                ws_[r].cublas, lw.compressor, gb.x_f16,
                                cb.half_kvc, cb.half_sc, cb.has_half,
                                tree_odd_rows[active_kv_src], tree_parent_rows[active_kv_src], new_clen,
                                M_tot, H, cfg.head_dim, cfg.rms_norm_eps, gb.ckv_tmp, gb.comp_scr, s);
                        }
                        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_tree_pair_pos, tree_pair_pos[active_kv_src],
                                                      static_cast<size_t>(new_clen) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
                        const int32_t* d_pt_w = cb.paged ? cb.d_page_table : nullptr;
                        if (lw.indexer.present && lw.indexer.owns_kv) {
                            const float alpha = 1.0f, beta = 0.0f;
                            HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
                            launch_dsv41_f32_to_f16(gb.ckv_tmp, gb.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                            HF_CUBLAS_CHECK(cublasGemmEx(
                                ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                                lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                                gb.comp_scr16, CUDA_R_16F, cfg.head_dim,
                                &beta, gb.ik_tmp, CUDA_R_32F, cfg.index_head_dim,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                            launch_dsv41_finish_pos(gb.ik_tmp, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                    new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                    fc, gb.d_tree_pair_pos, 0, 1, 1, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                    cb.paged ? cb.ik_codes  : (cb.ik_codes  + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes),
                                                    cb.paged ? cb.ik_scales : (cb.ik_scales + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes),
                                                    d_pt_w, cb.paged ? old_clen : 0);
                        }
                        launch_dsv41_finish_pos(gb.ckv_tmp, nullptr, 0.0f, new_clen, cfg.head_dim,
                                                cfg.qk_rope_head_dim, fc, gb.d_tree_pair_pos, 0, 1, 1, false,
                                                Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                                cb.paged ? cb.ckv_codes  : (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes),
                                                cb.paged ? cb.ckv_scales : (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes),
                                                d_pt_w, cb.paged ? old_clen : 0);
                        cb.clen += new_clen;
                    }
                } else {
                for (int b = 0; b < B; ++b) {
                    auto& kv = get_kv(slots_arr[b], r);
                    auto& cb = kv.comp[active_kv_src];
                    const int pb = pos0_arr[b];
                    const int off = slot_off[b];
                    const int len = slot_len[b];
                    const half* x16_b = gb.x_f16 + static_cast<size_t>(off) * H;
                    const int old_clen = cb.clen;
                    int new_clen = 0;
                    if (ratio == 1) {
                        new_clen = len;
                        launch_dsv41_compress(ws_[r].cublas, lw.compressor, x16_b, gb.ckv_tmp,
                                              gb.comp_scr16, gb.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                    } else {
                        launch_dsv41_compress_step_ratio2(
                            ws_[r].cublas, lw.compressor, x16_b,
                            cb.half_kvc, cb.half_sc, cb.has_half,
                            pb, len, H, cfg.head_dim, cfg.rms_norm_eps,
                            gb.ckv_tmp, gb.comp_scr, new_clen, s);
                        if (any_spec && len <= Dsv41KvState::kMaxSpecBackup && cb.spec_kvc && cb.spec_sc) {
                            HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_kvc, gb.comp_scr, static_cast<size_t>(len) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
                            HF_CUDA_CHECK(cudaMemcpyAsync(cb.spec_sc,  gb.comp_scr + static_cast<size_t>(len) * cfg.head_dim, static_cast<size_t>(len) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
                        }
                    }
                    if (new_clen > 0) {
                        const int rope_pos0 = old_clen * ratio + cb.causal_offset;
                        const int32_t* d_pt_w = cb.paged ? cb.d_page_table : nullptr;
                        if (lw.indexer.present && lw.indexer.owns_kv) {
                            const float alpha = 1.0f, beta = 0.0f;
                            HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
                            launch_dsv41_f32_to_f16(gb.ckv_tmp, gb.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                            HF_CUBLAS_CHECK(cublasGemmEx(
                                ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                                lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                                gb.comp_scr16, CUDA_R_16F, cfg.head_dim,
                                &beta, gb.ik_tmp, CUDA_R_32F, cfg.index_head_dim,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                            launch_dsv41_finish_pos(gb.ik_tmp, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                    new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                    fc, nullptr, rope_pos0, 1, ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                    cb.paged ? cb.ik_codes  : (cb.ik_codes  + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes),
                                                    cb.paged ? cb.ik_scales : (cb.ik_scales + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes),
                                                    d_pt_w, cb.paged ? old_clen : 0);
                            if (cb.ik_bmin && cb.ik_bmax) {
                                launch_dsv41_update_quest_minmax(
                                    cb.ik_codes, cb.ik_scales, old_clen, old_clen + new_clen,
                                    cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s, d_pt_w);
                            }
                        }
                        launch_dsv41_finish_pos(gb.ckv_tmp, nullptr, 0.0f, new_clen, cfg.head_dim,
                                                cfg.qk_rope_head_dim, fc, nullptr, rope_pos0, 1, ratio, false,
                                                Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                                cb.paged ? cb.ckv_codes  : (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes),
                                                cb.paged ? cb.ckv_scales : (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes),
                                                d_pt_w, cb.paged ? old_clen : 0);
                        cb.clen += new_clen;
                    }
                }
                }
            }

            // 2. Fused ragged RoPE + FP8 on kv & q across ALL M_tot rows in 2 launches!
            launch_dsv41_finish_pos(gb.kv, lw.kv_norm, cfg.rms_norm_eps, M_tot, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, gb.d_ragged_meta->row_pos, 0, 1, 1, false,
                                    Dsv41QuantMode::FP8_E4M3, nullptr, s);
            launch_dsv41_finish_pos(gb.q, nullptr, 0.0f, M_tot * nh_r, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, gb.d_ragged_meta->row_pos, 0, nh_r, 1, false,
                                    Dsv41QuantMode::NONE, nullptr, s);

            // 3. Per-slot tiled FP4 sparse indexer (L0..L20 only; len_b = 1+K_b hits tiled dp4a kernel!)
            if (lw.indexer.present && ratio > 0 && active_kv_src >= 0) {
                for (int b = 0; b < B; ++b) {
                    auto& kv = get_kv(slots_arr[b], r);
                    const auto& cb = kv.comp[active_kv_src];
                    const int pb = pos0_arr[b];
                    const int off = slot_off[b];
                    const int len = slot_len[b];
                    const int tk_b = h_ragged_meta_pin_[r]->slot_topk_cnt[active_kv_src][b];
                    if (tk_b <= 0) continue;
                    const bool reuse_step0 = !is_tree_step && use_idx_reuse_d && (len >= 2) && (len <= 16) && (cb.clen >= 24576);
                    const int idx_len = reuse_step0 ? 1 : len;
                    int32_t* tk_base = gb.topk_idx + static_cast<size_t>(off) * cfg.index_topk;
                    uint8_t* cm_base = gb.cand_mask + static_cast<size_t>(off) * gb.cand_stride;
                    launch_dsv41_indexer_topk_pos(
                        ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                        gb.x_f16 + static_cast<size_t>(off) * H,
                        gb.qr + static_cast<size_t>(off) * cfg.q_lora_rank,
                        nullptr, gb.rope_comp,
                        is_tree_step ? gb.d_ragged_meta->row_pos : nullptr, 0,
                        pb, pb - cb.causal_offset, ratio, idx_len, cb.clen, 0, tk_b,
                        comp_cand_layer, use_cand_layer,
                        cfg.candidate_topk_blocks, cfg.candidate_block_size,
                        cm_base, gb.cand_stride,
                        tk_base,
                        gb.idx_work, gb.idx_work_elems, nullptr, s,
                        cb.ik_codes, cb.ik_scales, cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max,
                        nullptr, nullptr, 0, nullptr,
                        cb.paged ? cb.d_page_table : nullptr,
                        is_tree_step ? tree_old_clen_host[active_kv_src] : -1,
                        is_tree_step ? (gb.d_tree_comp_mask + static_cast<size_t>(active_kv_src) * 8) : nullptr);
                    if (reuse_step0) {
                        for (int lt = 1; lt < len; ++lt) {
                            HF_CUDA_CHECK(cudaMemcpyAsync(
                                tk_base + static_cast<size_t>(lt) * tk_b, tk_base,
                                static_cast<size_t>(tk_b) * sizeof(int32_t), cudaMemcpyDeviceToDevice, s));
                            if (comp_cand_layer) {
                                HF_CUDA_CHECK(cudaMemcpyAsync(
                                    cm_base + static_cast<size_t>(lt) * gb.cand_stride, cm_base,
                                    static_cast<size_t>(gb.cand_stride), cudaMemcpyDeviceToDevice, s));
                            }
                        }
                    }
                }
            }

            // 4. Fused ragged paged split-K sparse attention + inv-RoPE + ring write (ALL M_tot rows!)
            launch_dsv41_ragged_sparse_attn_splitk(
                gb.q, gb.kv, lw.attn_sink,
                (ratio > 0 ? gb.topk_idx : nullptr), cfg.index_topk,
                gb.d_ragged_meta, li, (ratio > 0 ? active_kv_src : -1),
                M_tot, nh_r, cfg.head_dim, cfg.sliding_window,
                1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                gb.o_attn, reinterpret_cast<float*>(ws_[r].exl3_scratch), s);
            if (do_pg_d && pg_n_d > 0) {
                launch_dsv41_moe_pregate_issue(ws_[r], lw, pg_n_d, max_pg_d, s, pg_min_w_d);
            }
            launch_dsv41_finish_pos(gb.o_attn, nullptr, 0.0f, M_tot * nh_r, cfg.head_dim,
                                    cfg.qk_rope_head_dim, fc, gb.d_ragged_meta->row_pos, 0, nh_r, 1, true,
                                    Dsv41QuantMode::FP8_E4M3, gb.o_f16, s);
            if (is_tree_step) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    gb.d_tree_kv_save + static_cast<size_t>(li) * 8 * cfg.head_dim,
                    gb.kv, static_cast<size_t>(M_tot) * cfg.head_dim * sizeof(float), cudaMemcpyDeviceToDevice, s));
            } else {
                launch_dsv41_ragged_write_ring(gb.kv, gb.d_ragged_meta, li, M_tot, cfg.head_dim, cfg.sliding_window, s);
            }
            if (M_pad > M_tot) {
                k_tp4_pad_rows_f16<<<dim3((og_r * 4096 + 255) / 256, M_pad - M_tot), 256, 0, s>>>(gb.o_f16, M_tot, M_pad, og_r * 4096);
            }

            // 5. Shared CUDA-Graphed attn_post + AllReduce (M_pad rows)
            auto emit_attn_post = [&]() {
                Exl3GroupOp wop;
                wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                if (M_pad == 1) {
                    for (int g = 0; g < og_r; ++g) {
                        wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                        wop.x[g] = gb.o_f16 + static_cast<size_t>(g) * 4096;
                        wop.y_f16[g] = gb.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank;
                    }
                    launch_exl3_group_linear(wop, ws_[r].exl3_scratch, 1, s);
                    launch_exl3_linear(gb.wo_parts, ws_[r].exl3_scratch, lw.wo_b, gb.y_f32, nullptr, 1, s);
                } else {
                    k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, M_pad, og_r), 256, 0, s>>>(gb.o_f16, gb.wo_cat, M_pad, og_r, 4096);
                    for (int g = 0; g < og_r; ++g) {
                        wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                        wop.x[g] = gb.wo_cat + static_cast<size_t>(g) * M_pad * 4096;
                        wop.y_f16[g] = gb.wo_parts + static_cast<size_t>(g) * M_pad * cfg.o_lora_rank;
                    }
                    launch_exl3_group_linear(wop, ws_[r].exl3_scratch, M_pad, s);
                    k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, M_pad, og_r), 256, 0, s>>>(
                        gb.wo_parts, gb.wo_cat, og_r, M_pad, cfg.o_lora_rank);
                    launch_exl3_linear(gb.wo_cat, ws_[r].exl3_scratch, lw.wo_b, gb.y_f32, nullptr, M_pad, s);
                }
                tp4_comm_.allreduce_hc_post_f32(r, gb.y_f32, gb.h, gb.a_post, gb.a_comb, M_pad, hc, s);
            };
            if (g_ok) {
                auto& sl_g = tp_graphs_[r]->attn_post[li][graph_bi];
                tp4_run_graph_slot(sl_g.exec, sl_g.state, true, s, emit_attn_post);
            } else {
                emit_attn_post();
            }

            // 6. Shared CUDA-Graphed Flat-CSR Dev MoE + async cold drain + AllReduce (M_pad rows)
            if (ws_[r].dev_moe_ready) {
                if (ws_[r].pf_pending) {
                    HF_CUDA_CHECK(cudaStreamWaitEvent(s, ws_[r].ev_pf_ready, 0));
                    ws_[r].pf_pending = false;
                }
                ws_[r].flush_ptr_patches(s);
            }
            bool sidecar_baked_d = false;
            // Sidecar gate_bias pointers are invalidated before reload via invalidate_tp4_graphs() -> safe to graph!
            if (g_ok && dsv41_moe_dev_eligible(ws_[r], lw, false, M_pad, cfg.num_experts_per_tok)) {
                const bool has_any_routed = !lw.expert_vram_ptrs.empty() &&
                    (lw.expert_vram_ptrs[0] != nullptr || (!lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr));
                auto& sl_pre = tp_graphs_[r]->moe_pre[li][graph_bi];
                tp4_run_graph_slot(sl_pre.exec, sl_pre.state, true, s, [&]() {
                    launch_dsv41_hc_mix_split(gb.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                              cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                              M_pad, H, hc, gb.f_pre, gb.f_post, gb.f_comb, s,
                                              reinterpret_cast<float*>(ws_[r].exl3_scratch));
                    launch_dsv41_hc_pre_rmsnorm(gb.h, gb.a_pre, lw.ffn_norm, cfg.rms_norm_eps, M_pad, H, hc, nullptr, gb.x_f16, s);
                    launch_dsv41_moe_route(ws_[r].cublas, gb.x_f16, lw.gate_weight, eff_gb_d, cfg.routed_scaling_factor,
                                           M_pad, H, cfg.n_routed_experts, cfg.num_experts_per_tok, gb.moe_idx, gb.moe_w, gb.moe_sc, s);
                    if (has_any_routed) {
                        launch_dsv41_moe_dev_resolve(ws_[r], lw, false, 0, gb.x_f16, gb.moe_idx, gb.moe_w,
                                                     M_pad, H, inter_r, cfg.num_experts_per_tok, s);
                    } else {
                        launch_dsv41_moe_dev_shared(ws_[r], lw, gb.x_f16, M_pad, inter_r, cfg.swiglu_limit, gb.y_f32, s);
                    }
                });
                if (has_any_routed) {
                    const bool layer_cpu_cold = use_cpu_cold_step && (cpu_cold_ratio > 0.0) &&
                        dsv41_moe_dev_eligible(ws_[0], weights_.tp_layer(0, li), false, M_pad, cfg.num_experts_per_tok) &&
                        dsv41_moe_dev_eligible(ws_[1], weights_.tp_layer(1, li), false, M_pad, cfg.num_experts_per_tok) &&
                        dsv41_moe_dev_eligible(ws_[2], weights_.tp_layer(2, li), false, M_pad, cfg.num_experts_per_tok) &&
                        dsv41_moe_dev_eligible(ws_[3], weights_.tp_layer(3, li), false, M_pad, cfg.num_experts_per_tok);
                    HF_CUDA_CHECK(cudaEventRecord(ws_[r].ev_resolve, s));
                    HF_CUDA_CHECK(cudaStreamWaitEvent(ws_[r].copy_stream, ws_[r].ev_resolve, 0));
                    HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].h_moe_miss, ws_[r].d_moe_miss, sizeof(Dsv41DevMoeMiss), cudaMemcpyDeviceToHost, ws_[r].copy_stream));
                    if (r == 0 && layer_cpu_cold) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(h_x_cpu_f16_, gb.x_f16, static_cast<size_t>(M_pad) * H * sizeof(half), cudaMemcpyDeviceToHost, ws_[0].copy_stream));
                    }
                    const bool bake_sc_d = core_sidecar_.loaded && !(any_unbound_dec && unbound_sidecar_.loaded) && (vl_row_mask == 0u);
                    auto& sl_bk = tp_graphs_[r]->moe_buckets[li][graph_bi][bake_sc_d ? 1 : 0];
                    tp4_run_graph_slot(sl_bk.exec, sl_bk.state, true, s, [&]() {
                        launch_dsv41_moe_dev_shared(ws_[r], lw, gb.x_f16, M_pad, inter_r, cfg.swiglu_limit, gb.y_f32, s);
                        launch_dsv41_moe_dev_buckets(ws_[r], lw, false, gb.x_f16, M_pad, H, inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, gb.y_f32, s);
                        if (bake_sc_d) {
                            apply_dsv41_sidecar_ffn(core_sidecar_, unbound_sidecar_, r, li, gb.x_f16, gb.y_f32, M_pad, H, 0.25f,
                                                    0.0f, nullptr, s, false, 0u);
                        }
                    });
                    sidecar_baked_d = bake_sc_d;
                    const auto tc0 = rprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (layer_cpu_cold) {
                        HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].copy_stream));
                        const int want_phase = li + 1;
                        if (cold_bar.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == 4) {
                            cold_bar.arrived.store(0, std::memory_order_relaxed);
                            cold_bar.n_cpu_tasks = 0;
                            int max_nm = 0;
                            int nm[4] = {};
                            for (int rr = 0; rr < 4; ++rr) {
                                nm[rr] = ws_[rr].h_moe_miss->miss_cnt;
                                if (nm[rr] > 0) std::memset(cold_bar.cpu_skip[rr], 0, static_cast<size_t>(nm[rr]));
                                max_nm = std::max(max_nm, nm[rr]);
                            }
                            if (max_nm >= cpu_cold_min_gpu) {
                                double mb_r[4] = {};
                                double dma_ms[4] = {};
                                double gpu_est[4] = {};
                                bool rank_ok[4] = {};
                                for (int rr = 0; rr < 4; ++rr) {
                                    const auto& lay_rr = weights_.tp_layer(rr, li).expert_layout;
                                    mb_r[rr] = static_cast<double>(lay_rr.total_bytes) / (1024.0 * 1024.0);
                                    dma_ms[rr] = mb_r[rr] / tp4_pcie_mib_per_ms_[rr];
                                    gpu_est[rr] = (nm[rr] > 0) ? std::max(0.0, nm[rr] * dma_ms[rr] - cpu_cold_overlap_credit) : 0.0;
                                    const bool b_ok = ((lay_rr.bits_w1 == 3 || lay_rr.bits_w1 == 25) &&
                                                       (lay_rr.bits_w3 == 3 || lay_rr.bits_w3 == 25) &&
                                                       (lay_rr.bits_w2 == 3 || lay_rr.bits_w2 == 25) &&
                                                       ((lay_rr.inter_features & 127) == 0));
                                    rank_ok[rr] = b_ok;
                                }
                                const double cpu_bw = 29.0 * (std::min(cpu_exl3_pool_.num_threads(), 16) / 12.0) * cpu_cold_ratio;
                                double cpu_est = 0.04; // dispatch + H2D + add overhead
                                auto calc_makespan = [&](double ce) {
                                    double mx = ce;
                                    for (int rr = 0; rr < 4; ++rr) mx = std::max(mx, gpu_est[rr]);
                                    return mx;
                                };
                                const double init_makespan = calc_makespan(0.0);
                                double best_makespan = init_makespan;
                                int best_nt = 0;
                                struct CandPick { int rr; int ci; int mc; };
                                CandPick picks[64];
                                uint8_t picked[4][Dsv41DevMoeMiss::kMaxRoutes] = {};
                                int np = 0;
                                while (np < 64) {
                                    int best_r = -1;
                                    double best_g = 0.0;
                                    int best_ci = -1;
                                    int best_mc = 999;
                                    for (int rr = 0; rr < 4; ++rr) {
                                        if (!rank_ok[rr] || gpu_est[rr] <= best_g) continue;
                                        const auto& lw_rr = weights_.tp_layer(rr, li);
                                        const auto* mm = ws_[rr].h_moe_miss;
                                        int cand_ci = -1, cand_mc = 999;
                                        uint32_t cand_freq = 0xFFFFFFFFu;
                                        for (int ci = 0; ci < nm[rr]; ++ci) {
                                            if (picked[rr][ci]) continue;
                                            const int e = mm->miss_exp[ci];
                                            if (lw_rr.expert_host_ptrs[e] == nullptr) continue;
                                            const int mc = mm->miss_off[ci + 1] - mm->miss_off[ci];
                                            if (mc < 1 || mc > cpu_cold_max_m) continue;
                                            const uint32_t fr = (!ws_[rr].lru.freq_table.empty())
                                                ? ws_[rr].lru.freq_table[li * Dsv41GpuExpertLru::kMaxExperts + e] : 0u;
                                            if (mc < cand_mc || (mc == cand_mc && fr < cand_freq)) {
                                                cand_ci = ci; cand_mc = mc; cand_freq = fr;
                                            }
                                        }
                                        if (cand_ci >= 0) {
                                            best_r = rr; best_g = gpu_est[rr];
                                            best_ci = cand_ci; best_mc = cand_mc;
                                        }
                                    }
                                    if (best_r < 0 || best_ci < 0) break;
                                    const double m_scale = (best_mc == 1) ? 1.0 : (best_mc == 2 ? 1.22 : (0.65 + 0.25 * best_mc));
                                    const double t_cpu = (mb_r[best_r] / std::max(1.0, cpu_bw)) * m_scale;
                                    if (cpu_est + t_cpu >= init_makespan) break;
                                    picked[best_r][best_ci] = 1;
                                    gpu_est[best_r] = std::max(0.0, gpu_est[best_r] - dma_ms[best_r]);
                                    cpu_est += t_cpu;
                                    picks[np++] = {best_r, best_ci, best_mc};
                                    const double cur_ms = calc_makespan(cpu_est);
                                    if (cur_ms < best_makespan - 0.005) {
                                        best_makespan = cur_ms;
                                        best_nt = np;
                                    }
                                }
                                if (best_nt > 0 && best_makespan < init_makespan - 0.015) {
                                    Tp4ColdShardTask tasks[64];
                                    for (int pi = 0; pi < best_nt; ++pi) {
                                        const int rr = picks[pi].rr;
                                        const int ci = picks[pi].ci;
                                        const int mc = picks[pi].mc;
                                        cold_bar.cpu_skip[rr][ci] = 1;
                                        const auto* mm = ws_[rr].h_moe_miss;
                                        const int off0 = mm->miss_off[ci];
                                        auto& tk = tasks[pi];
                                        tk.lw = &weights_.tp_layer(rr, li);
                                        tk.expert_id = mm->miss_exp[ci];
                                        tk.M = mc;
                                        for (int i = 0; i < mc; ++i) {
                                            tk.rows[i] = mm->miss_rows[off0 + i];
                                            tk.wts[i]  = mm->miss_wts[off0 + i];
                                        }
                                    }
                                    cold_bar.n_cpu_tasks = best_nt;
                                    cold_bar.total_cpu_exp += static_cast<uint64_t>(best_nt);
                                    cpu_exl3_pool_.dispatch_tp4_cold_shards(
                                        tasks, best_nt, h_x_cpu_f16_, M_pad, H, cfg.swiglu_limit, h_y_cpu_f32_, /*accumulate=*/false);
                                }
                            }
                            cold_bar.phase.store(want_phase, std::memory_order_release);
                        } else {
                            while (cold_bar.phase.load(std::memory_order_acquire) < want_phase) {
#if defined(__x86_64__) || defined(_M_X64)
                                __builtin_ia32_pause();
#endif
                            }
                        }
                        launch_dsv41_moe_dev_drain_cold(ws_[r], lw, gb.x_f16, H, inter_r, cfg.swiglu_limit, gb.y_f32, s,
                                                        cold_bar.cpu_skip[r], /*copy_stream_synced=*/true);
                        if (r == 0 && cold_bar.n_cpu_tasks > 0) {
                            const auto tw0 = rprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                            cpu_exl3_pool_.wait_tp4_cold_shards();
                            if (rprof) {
                                cold_bar.total_cpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                            }
                            const int n_elems = M_pad * H;
                            HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_y_cpu_f32, h_y_cpu_f32_, static_cast<size_t>(n_elems) * sizeof(float), cudaMemcpyHostToDevice, s));
                            k_tp4_add_f32<<<(n_elems + 255) / 256, 256, 0, s>>>(gb.d_y_cpu_f32, gb.y_f32, n_elems);
                        }
                    } else {
                        launch_dsv41_moe_dev_drain_cold(ws_[r], lw, gb.x_f16, H, inter_r, cfg.swiglu_limit, gb.y_f32, s);
                    }
                    if (rprof) {
                        HF_CUDA_CHECK(cudaStreamSynchronize(s));
                        rp_rank_cold_ms[r] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                    }
                }
            } else {
                launch_dsv41_hc_mix_split(gb.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                          cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                          M_pad, H, hc, gb.f_pre, gb.f_post, gb.f_comb, s,
                                          reinterpret_cast<float*>(ws_[r].exl3_scratch));
                launch_dsv41_hc_pre_rmsnorm(gb.h, gb.a_pre, lw.ffn_norm, cfg.rms_norm_eps, M_pad, H, hc, nullptr, gb.x_f16, s);
                launch_dsv41_moe_route(ws_[r].cublas, gb.x_f16, lw.gate_weight, eff_gb_d, cfg.routed_scaling_factor,
                                       M_pad, H, cfg.n_routed_experts, cfg.num_experts_per_tok, gb.moe_idx, gb.moe_w, gb.moe_sc, s);
                launch_dsv41_moe_forward_dev(ws_[r], lw, false, 0, gb.x_f16, gb.moe_idx, gb.moe_w, M_pad, H,
                                             inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, gb.y_f32, s);
            }
            if (!sidecar_baked_d && (core_sidecar_.loaded || (any_unbound_dec && unbound_sidecar_.loaded))) {
                apply_dsv41_sidecar_ffn(core_sidecar_, unbound_sidecar_, r, li, gb.x_f16, gb.y_f32, M_pad, H, 0.25f,
                                        0.0f, (any_unbound_dec && unbound_sidecar_.loaded) ? gb.d_row_alphas : nullptr, s,
                                        false, vl_row_mask);
            }
            tp4_comm_.allreduce_hc_post_f32(r, gb.y_f32, gb.h, gb.f_post, gb.f_comb, M_pad, hc, s);
            if (any_unbound_dec && unbound_sidecar_.loaded) {
                apply_dsv41_sidecar_unbound_proj(unbound_sidecar_, r, li, gb.h, M_pad, H, hc, 0.0f, gb.d_row_alphas, s);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.pre, gb.f_pre, static_cast<size_t>(M_pad) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        if (rprof) {
            HF_CUDA_CHECK(cudaStreamSynchronize(s));
            rp_rank_ms[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rp_t0).count();
        }
    });

    const auto rp_t_head = rprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // 7. Mixed-temperature GPU top-K / argmax sampling across all M_tot rows (0 full-logit D2H unless masked!)
    std::vector<int32_t> sampled;
    compute_head_sample_ragged_tp4(
        M_tot, B, slot_off, slot_len, slot_temp, slot_top_p, slot_top_k, slot_min_p, slot_rng, slot_drafts, sampled,
        slot_sup_tok, slot_sup_bias, slot_grammar_mask, slot_forced_cnt, slot_grammar_stride);

    // 8. Per-slot lossless verification + Ghost-Cold dirty certification + determine keep_n[b] = 1 + accepted[b]
    uint32_t step_dm = 0u;
    if (ep_val_d < M_tot) {
        for (int r = 0; r < 4; ++r) step_dm |= ws_[r].step_dirty_mask;
    }
    int32_t keep_n[kDsv41RaggedMaxSlots] = {};
    bool any_rollback = false;
    int32_t tree_win_rows[8] = {};
    int tree_keep = 0;
    if (is_tree_step) {
        int cur = 0;
        int acc = 0;
        tree_win_rows[tree_keep++] = 0;
        while (true) {
            const int32_t t_samp = sampled[cur];
            outputs[0].emitted.push_back(t_samp);
            if (inputs[0].stop_spec_at_tok >= 0 && t_samp == inputs[0].stop_spec_at_tok) {
                break;
            }
            int next_node = -1;
            for (int c = cur + 1; c < M_tot; ++c) {
                if (inputs[0].tree_parents[c] == cur && packed_toks[c] == t_samp) {
                    next_node = c;
                    break;
                }
            }
            // Lossless Ghost-Cold check: ONLY enter `next_node` if ALL 4 ranks computed it with 0 skipped cold experts.
            if (next_node >= 0 && ((step_dm & (1u << next_node)) == 0u)) {
                tree_win_rows[tree_keep++] = next_node;
                cur = next_node;
                ++acc;
            } else {
                break;
            }
        }
        outputs[0].accepted = acc;
        keep_n[0] = tree_keep;
        const int sl = slots_arr[0];
        const int keep_pos = pos0_arr[0] + tree_keep;
        auto& hist = get_hist(sl);
        hist.resize(static_cast<size_t>(keep_pos));
        for (int k = 0; k < tree_keep; ++k) hist[pos0_arr[0] + k] = packed_toks[tree_win_rows[k]];
        if (sl == active_slot_) kv_.pos = keep_pos;
        else batch_slots_[sl].pos = keep_pos;
    } else {
        const int first_dirty_0 = (B == 1 && step_dm != 0u) ? std::max(1, std::min(slot_len[0], __builtin_ctz(step_dm))) : 999;
        for (int b = 0; b < B; ++b) {
            const int off = slot_off[b];
            const int len = slot_len[b];
            const int K_b = len - 1;
            const int fd_b = (b == 0) ? first_dirty_0 : 999;
            int acc = 0;
            bool hit_boundary = false;
            for (int i = 0; i < K_b; ++i) {
                const int32_t t_samp = sampled[off + i];
                outputs[b].emitted.push_back(t_samp);
                if (inputs[b].stop_spec_at_tok >= 0 && t_samp == inputs[b].stop_spec_at_tok) {
                    hit_boundary = true;
                    break;
                }
                if (t_samp == slot_drafts[b][i]) {
                    if (i + 1 >= fd_b) {
                        hit_boundary = true;
                        break;
                    }
                    ++acc;
                } else {
                    break;
                }
            }
            if (!hit_boundary && acc == K_b) {
                outputs[b].emitted.push_back(sampled[off + K_b]);
            }
            outputs[b].accepted = acc;
            keep_n[b] = 1 + acc;
            if (keep_n[b] < len) any_rollback = true;

            const int sl = slots_arr[b];
            const int keep_pos = pos0_arr[b] + keep_n[b];
            auto& hist = get_hist(sl);
            hist.resize(static_cast<size_t>(keep_pos));
            if (sl == active_slot_) kv_.pos = keep_pos;
            else batch_slots_[sl].pos = keep_pos;
        }
    }

    auto log_rprof = [&]() {
        if (!rprof) return;
        const auto rp_t_end = std::chrono::steady_clock::now();
        ++rprof_calls;
        if ((rprof_calls <= 5) || (rprof_calls % 25) == 0) {
            uint64_t vh1 = 0, lh1 = 0, cm1 = 0;
            get_moe_stats(vh1, lh1, cm1);
            const double tot_ms = std::chrono::duration<double, std::milli>(rp_t_end - rp_t0).count();
            const double head_ms = std::chrono::duration<double, std::milli>(rp_t_end - rp_t_head).count();
            std::fprintf(stderr,
                "[RAGGED_PROF #%llu] B=%d M=%d ep=%d dm=0x%x tree=%d acc=%d tot=%.2fms (L0..39 r=[%.1f,%.1f,%.1f,%.1f]ms cold=[%.1f,%.1f,%.1f,%.1f]ms cpu_exp=%llu cpu_w=%.1fms head+commit+seed=%.2fms) d_cm=%llu\n",
                static_cast<unsigned long long>(rprof_calls), B, M_tot, ep_val_d, step_dm, is_tree_step ? 1 : 0, outputs[0].accepted,
                tot_ms, rp_rank_ms[0], rp_rank_ms[1], rp_rank_ms[2], rp_rank_ms[3],
                rp_rank_cold_ms[0], rp_rank_cold_ms[1], rp_rank_cold_ms[2], rp_rank_cold_ms[3],
                static_cast<unsigned long long>(cold_bar.total_cpu_exp), cold_bar.total_cpu_wait_ms,
                head_ms, static_cast<unsigned long long>(cm1 - rp_cm0));
            std::fflush(stderr);
        }
    };

    // 9. Exact Winning-Chain Commit (tree mode) OR Per-slot rollback (linear mode)
    if (is_tree_step) {
        const int sl = slots_arr[0];
        const int pb = pos0_arr[0];
        const int keep_pos = pb + tree_keep;
        run_tp4_parallel([&](int r) {
            auto& gb = gb_[r];
            auto& kv = get_kv(sl, r);
            auto s = ws_[r].compute_stream;
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_tree_win_rows, tree_win_rows,
                                          static_cast<size_t>(tree_keep) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            launch_dsv41_tree_commit_ring(gb.d_tree_kv_save, gb.d_ragged_meta, gb.d_tree_win_rows,
                                          tree_keep, pb, nl, 8, cfg.head_dim, cfg.sliding_window, s);
            const float* fc_comp = reinterpret_cast<const float*>(gb.rope_comp);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                const int li = Dsv41KvState::kKvSrcLayers[ks];
                const auto& lw = weights_.tp_layer(r, li);
                if (!lw.compressor.present) continue;
                auto& cb = kv.comp[ks];
                const int old_clen = tree_old_clen_host[ks];
                cb.clen = old_clen;
                cb.mirror_clen = std::min(cb.mirror_clen, old_clen);
                launch_dsv41_tree_gather_f16(
                    gb.d_tree_comp_x + static_cast<size_t>(ks) * 8 * H,
                    gb.x_f16, gb.d_tree_win_rows, tree_keep, H, s);
                int new_clen = 0;
                if (cb.ratio == 1) {
                    new_clen = tree_keep;
                    launch_dsv41_compress(ws_[r].cublas, lw.compressor, gb.x_f16, gb.ckv_tmp,
                                          gb.comp_scr16, gb.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                } else {
                    launch_dsv41_compress_step_ratio2(
                        ws_[r].cublas, lw.compressor, gb.x_f16,
                        cb.half_kvc, cb.half_sc, cb.has_half,
                        pb, tree_keep, H, cfg.head_dim, cfg.rms_norm_eps,
                        gb.ckv_tmp, gb.comp_scr, new_clen, s);
                }
                if (new_clen > 0) {
                    const int rope_pos0 = old_clen * cb.ratio + cb.causal_offset;
                    const int32_t* d_pt_w = cb.paged ? cb.d_page_table : nullptr;
                    if (lw.indexer.present && lw.indexer.owns_kv) {
                        const float alpha = 1.0f, beta = 0.0f;
                        HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
                        launch_dsv41_f32_to_f16(gb.ckv_tmp, gb.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                        HF_CUBLAS_CHECK(cublasGemmEx(
                            ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                            lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                            gb.comp_scr16, CUDA_R_16F, cfg.head_dim,
                            &beta, gb.ik_tmp, CUDA_R_32F, cfg.index_head_dim,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        launch_dsv41_finish_pos(gb.ik_tmp, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                fc_comp, nullptr, rope_pos0, 1, cb.ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                cb.paged ? cb.ik_codes  : (cb.ik_codes  + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes),
                                                cb.paged ? cb.ik_scales : (cb.ik_scales + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes),
                                                d_pt_w, cb.paged ? old_clen : 0);
                        if (cb.ik_bmin && cb.ik_bmax) {
                            launch_dsv41_update_quest_minmax(
                                cb.ik_codes, cb.ik_scales, old_clen, old_clen + new_clen,
                                cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s, d_pt_w);
                        }
                    }
                    launch_dsv41_finish_pos(gb.ckv_tmp, nullptr, 0.0f, new_clen, cfg.head_dim,
                                            cfg.qk_rope_head_dim, fc_comp, nullptr, rope_pos0, 1, cb.ratio, false,
                                            Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                            cb.paged ? cb.ckv_codes  : (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes),
                                            cb.paged ? cb.ckv_scales : (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes),
                                            d_pt_w, cb.paged ? old_clen : 0);
                    cb.clen += new_clen;
                }
            }
            if (cap_taps) {
                launch_dsv41_tree_gather_f32(gb.d_taps, gb.h, gb.d_tree_win_rows, tree_keep, 3 * H, s);
                HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_taps, gb.h, static_cast<size_t>(tree_keep) * 3 * H * sizeof(float), cudaMemcpyDeviceToDevice, s));
            }
            kv.pos = keep_pos;
        });
        if (paged_kv_enabled_) {
            const auto& kv0 = get_kv(sl, 0);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                kv_page_mgr_.truncate_pages(slot_pages_ref(sl, ks), kv0.comp[ks].clen);
            }
        }
        if (cap_taps) {
            dspark_seed_slot_tp4(sl, pb, tree_keep, 0);
        }
        log_rprof();
        return;
    }

    if (any_rollback) {
        std::memcpy(h_ragged_keep_pin_, keep_n, static_cast<size_t>(B) * sizeof(int32_t));
        run_tp4_parallel([&](int r) {
            auto& gb = gb_[r];
            auto s = ws_[r].compute_stream;
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_ragged_keep, h_ragged_keep_pin_, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
            launch_dsv41_ragged_ring_restore(gb.d_ragged_meta, gb.d_ragged_keep, M_tot, nl, s);
            for (int b = 0; b < B; ++b) {
                auto& kv = get_kv(slots_arr[b], r);
                const int keep_pos = pos0_arr[b] + keep_n[b];
                if (keep_n[b] < slot_len[b]) {
                    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                        auto& cb = kv.comp[ks];
                        cb.clen = std::max(0, (keep_pos - cb.causal_offset)) / cb.ratio;
                        cb.mirror_clen = std::min(cb.mirror_clen, cb.clen);
                        if (cb.ratio == 2) {
                            cb.has_half = ((keep_pos & 1) != 0);
                            if (cb.has_half) {
                                if (keep_pos == kv.bak_pos) {
                                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, kv.bak_half_kvc[ks], 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc,  kv.bak_half_sc[ks],  512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                                } else {
                                    const int idx_even = (keep_pos - 1) - kv.bak_pos;
                                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_kvc, cb.spec_kvc + static_cast<size_t>(idx_even) * 512, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                                    HF_CUDA_CHECK(cudaMemcpyAsync(cb.half_sc,  cb.spec_sc  + static_cast<size_t>(idx_even) * 512, 512 * sizeof(float), cudaMemcpyDeviceToDevice, s));
                                }
                            }
                        }
                    }
                }
                kv.pos = keep_pos;
            }
        });
        if (paged_kv_enabled_) {
            for (int b = 0; b < B; ++b) {
                if (keep_n[b] < slot_len[b]) {
                    const int sl = slots_arr[b];
                    const auto& kv0 = get_kv(sl, 0);
                    for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                        kv_page_mgr_.truncate_pages(slot_pages_ref(sl, ks), kv0.comp[ks].clen);
                    }
                }
            }
        }
    } else {
        for (int b = 0; b < B; ++b) {
            const int sl = slots_arr[b];
            const int keep_pos = pos0_arr[b] + keep_n[b];
            for (int r = 0; r < 4; ++r) get_kv(sl, r).pos = keep_pos;
        }
    }

    // 10. Seed DSpark sliding rings for ALL B slots from captured d_taps in 1 pass!
    if (cap_taps) {
        dspark_seed_ragged_tp4(keep_n, M_tot, B, slots_arr, pos0_arr);
    }
    log_rprof();
}


void Dsv41Engine::dspark_seed_slot_tp4(int slot, int p0, int n_rows, int tap_row_offset) {
    if (!opts_.enable_dspark || weights_.num_mtp_layers() < 3 || n_rows <= 0) return;
    const int n_clamped = std::min(n_rows, 128);
    // 128 * 3 * 5120 * 2B = 3.75 MiB < 4 MiB keep_b on x_f16 -> safe with ephemeral LRU enabled!
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    auto get_kv = [&](int sl, int r) -> Dsv41KvState& {
        return (sl == active_slot_) ? tp_kv_[r] : batch_slots_[sl].tp_kv[r];
    };
    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto& kv = get_kv(slot, r);
        auto s = ws_[r].compute_stream;
        const auto& m0 = weights_.tp_mtp_layer(r, 0);
        const float* taps_ptr = gb.d_taps + static_cast<size_t>(tap_row_offset) * 3 * H;
        launch_dsv41_f32_to_f16(taps_ptr, gb.x_f16, static_cast<size_t>(n_clamped) * 3 * H, s);
        launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, m0.main_proj, gb.d_ds_main_x, nullptr, n_clamped, s);
        launch_dsv41_finish(gb.d_ds_main_x, m0.main_norm, cfg.rms_norm_eps, n_clamped, H, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, gb.x_f16, s);
        const float* fc = reinterpret_cast<const float*>(gb.rope_win);
        for (int mb = 0; mb < 3; ++mb) {
            const auto& mw = weights_.tp_mtp_layer(r, mb);
            launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, mw.wkv, gb.d_ds_kv_tmp, nullptr, n_clamped, s);
            launch_dsv41_finish(gb.d_ds_kv_tmp, mw.kv_norm, cfg.rms_norm_eps, n_clamped, cfg.head_dim,
                                cfg.qk_rope_head_dim, fc, p0, 1, 1, false, Dsv41QuantMode::FP8_E4M3, nullptr, s);
            launch_dsv41_write_ring(gb.d_ds_kv_tmp, kv.dspark_ring_kv[mb], p0, n_clamped, cfg.head_dim, cfg.sliding_window, s);
        }
        kv.dspark_pos = p0 + n_clamped;
    });
    if (slot == active_slot_) kv_.dspark_pos = p0 + n_clamped;
    else batch_slots_[slot].dspark_pos = p0 + n_clamped;
}

int Dsv41Engine::prepare_slot_prefix_tp4(
    int slot, const std::vector<int32_t>& prompt_tokens,
    std::vector<float>* out_exact_logits, int max_hit_pos
) {
    set_active_slot(slot);
    if (prompt_tokens.empty()) { reset(); return 0; }
    const int N_prompt = static_cast<int>(prompt_tokens.size());
    const bool use_pcache = weights_.is_tp() &&
        !(std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') &&
        prefix_cache_limit_bytes() > 0 && N_prompt >= 64;
    int p_hit = 0;
    if (use_pcache) {
        p_hit = try_restore_prefix_tp4(prompt_tokens.data(), N_prompt, out_exact_logits, max_hit_pos);
    }
    if (p_hit == 0) reset();
    live_slot_kv_salt_[slot] = slot_mode_salt_[slot];
    return p_hit;
}

void Dsv41Engine::finalize_slot_prefill_tp4(
    int slot, int N_prompt, int p_hit,
    const std::vector<float>& last_logits,
    bool save_snapshot, bool pin_root
) {
    set_active_slot(slot);
    if (weights_.is_tp() && !last_logits.empty()) {
        live_last_logits_ = last_logits;
        live_last_logits_pos_ = N_prompt;
    }
    if (paged_kv_enabled_) {
        publish_slot_radix_tp4(slot, pin_root);
    }
    const bool use_pcache = weights_.is_tp() &&
        !(std::getenv("NEFON_DSV41_NO_PREFIX_CACHE") && std::getenv("NEFON_DSV41_NO_PREFIX_CACHE")[0] == '1') &&
        prefix_cache_limit_bytes() > 0;
    if (save_snapshot && use_pcache && N_prompt >= 64 && p_hit < N_prompt) {
        save_prefix_snapshot_tp4(true, last_logits.empty() ? nullptr : &last_logits, pin_root);
    }
    if (weights_.is_tp() && pf_hist_valid_) {
        warm_cache_from_prefill_tp4(p_hit == 0);
    }
}

void Dsv41Engine::prefill_multi_tp4(const MultiPrefillReq* reqs, int K) {
    if (K <= 0 || K > kMaxBatchSlots || !weights_.is_tp()) return;

    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int hpg = cfg.num_attention_heads / cfg.o_groups;
    const int nl = cfg.num_hidden_layers;
    const int max_chunk = std::max(128 + 18 * 127, opts_.prefill_chunk);

    int M_tot = 0;
    int req_off[kMaxBatchSlots] = {};
    int req_len[kMaxBatchSlots] = {};
    int req_pos0[kMaxBatchSlots] = {};
    bool any_l21 = false;
    int K_final = 0;

    auto get_kv = [&](int slot, int r) -> Dsv41KvState& {
        return (slot == active_slot_) ? tp_kv_[r] : batch_slots_[slot].tp_kv[r];
    };
    auto get_hist = [&](int slot) -> std::vector<int32_t>& {
        return (slot == active_slot_) ? token_history_ : batch_slots_[slot].token_history;
    };

    for (int k = 0; k < K; ++k) {
        const int sl = reqs[k].slot;
        const int len = reqs[k].len;
        if (len <= 0 || !reqs[k].tokens) continue;
        const int p0 = (sl == active_slot_) ? kv_.pos : batch_slots_[sl].pos;
        if (p0 + len > opts_.max_seq_len) {
            throw std::runtime_error("Dsv41Engine::prefill_multi_tp4: sequence exceeds max_seq_len");
        }
        req_off[k] = M_tot;
        req_len[k] = len;
        req_pos0[k] = p0;
        M_tot += len;
        if (reqs[k].run_l21_39) { any_l21 = true; ++K_final; }
    }
    if (M_tot <= 0) return;
    if (M_tot > max_chunk) {
        throw std::runtime_error("Dsv41Engine::prefill_multi_tp4: M_tot=" + std::to_string(M_tot) +
                                 " exceeds prefill_chunk=" + std::to_string(max_chunk));
    }

    flush_engram_prefetch();
    const bool force_host_moe = (M_tot > 32);
    if (M_tot > 8) ensure_ephemeral_tp4(false);

    // 1. Append tokens to each slot's history & submit unified Engram batch across all M_tot tokens
    eg_row_ids_host_.resize(static_cast<size_t>(M_tot) * 2 * 24);
    for (int k = 0; k < K; ++k) {
        if (req_len[k] <= 0) continue;
        const int sl = reqs[k].slot;
        const int p0 = req_pos0[k];
        const int len = req_len[k];
        auto& hist = get_hist(sl);
        if (static_cast<int>(hist.size()) < p0) hist.resize(p0, tokenizer_.pad_token_id());
        hist.resize(p0 + len);
        for (int i = 0; i < len; ++i) hist[p0 + i] = reqs[k].tokens[i];
        tokenizer_.compute_engram_rows(hist.data(), p0 + len, p0, len,
                                       eg_row_ids_host_.data() + static_cast<size_t>(req_off[k]) * 2 * 24);
        if (sl == active_slot_) {
            live_last_logits_.clear();
            live_last_logits_pos_ = -1;
        } else {
            batch_slots_[sl].live_last_logits.clear();
            batch_slots_[sl].live_last_logits_pos = -1;
        }
    }

    std::shared_ptr<Dsv41EngramBatch> eg_batch[2];
    const uint8_t* eg_src_codes[2] = {};
    const uint8_t* eg_src_scales[2] = {};
    for (int ei = 0; ei < 2; ++ei) {
        eg_flat_ids_[ei].resize(static_cast<size_t>(M_tot) * 24);
        for (int m = 0; m < M_tot; ++m) {
            std::memcpy(&eg_flat_ids_[ei][static_cast<size_t>(m) * 24],
                        &eg_row_ids_host_[(static_cast<size_t>(m) * 2 + ei) * 24], 24 * sizeof(int64_t));
        }
        uint8_t *dst_c = nullptr, *dst_s = nullptr;
        if (M_tot <= kMaxEgPrefetch && h_eg_codes_pin_[ei] && h_eg_scales_pin_[ei]) {
            dst_c = h_eg_codes_pin_[ei];
            dst_s = h_eg_scales_pin_[ei];
        } else {
            eg_codes_host_[ei].resize(static_cast<size_t>(M_tot) * 24 * 256);
            eg_scales_host_[ei].resize(static_cast<size_t>(M_tot) * 24 * 8);
            dst_c = eg_codes_host_[ei].data();
            dst_s = eg_scales_host_[ei].data();
        }
        eg_src_codes[ei] = dst_c;
        eg_src_scales[ei] = dst_s;
        eg_batch[ei] = weights_.engram_reader().submit_rows(ei, eg_flat_ids_[ei].data(), M_tot * 24, dst_c, dst_s);
    }

    // 2. Pre-allocate / COW paged KV pages for all K slots across L0..L20 compressors
    if (paged_kv_enabled_) {
        for (int k = 0; k < K; ++k) {
            if (req_len[k] <= 0) continue;
            const int sl = reqs[k].slot;
            const auto& kv0 = get_kv(sl, 0);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                const auto& cb0 = kv0.comp[ks];
                const int delta = (cb0.ratio == 1) ? req_len[k] : ((req_len[k] + (cb0.has_half ? 1 : 0)) / 2);
                if (delta > 0) prepare_slot_pages_for_write_tp4(sl, ks, cb0.clen, cb0.clen + delta);
            }
        }
    }

    // 3. Gather all M_tot BF16 embeddings (with optional per-request multimodal overrides)
    const __nv_bfloat16* he = weights_.host_embed_weight();
    bool any_vis_batch = false;
    bool any_unbound_batch = false;
    for (int k = 0; k < K; ++k) {
        const int len = req_len[k];
        if (len <= 0) continue;
        const int off = req_off[k];
        const int p0 = req_pos0[k];
        const float ub_k = slot_unbound_alpha_[reqs[k].slot];
        if (ub_k > 0.0f) any_unbound_batch = true;
        const auto* ov = reqs[k].embed_overrides;
        for (int i = 0; i < len; ++i) {
            const __nv_bfloat16* src = he + static_cast<size_t>(reqs[k].tokens[i]) * H;
            uint8_t is_v = 0;
            if (ov && !ov->empty()) {
                auto it = ov->find(p0 + i);
                if (it != ov->end()) { src = it->second; is_v = 1; any_vis_batch = true; }
            }
            h_is_vis_stage_[off + i] = is_v;
            h_row_alphas_stage_[off + i] = ub_k;
            std::memcpy(h_embed_stage_ + static_cast<size_t>(off + i) * H, src, static_cast<size_t>(H) * sizeof(__nv_bfloat16));
        }
    }
    const size_t eb = static_cast<size_t>(M_tot) * H * sizeof(__nv_bfloat16);
    const int T_attn = std::min(M_tot, opts_.attn_tile_t);
    const bool cap_taps = any_l21 && opts_.enable_dspark && weights_.num_mtp_layers() == 3 && tap_cap_ > 0;
    const int max_tap_per_req = (K_final > 0) ? std::min(128, std::max(1, tap_cap_ / K_final)) : 0;

    // Precompute final tap lengths & offsets in d_taps for each run_l21_39 request
    int tap_len[kMaxBatchSlots] = {};
    int tap_off[kMaxBatchSlots] = {};
    {
        int toff = 0;
        for (int k = 0; k < K; ++k) {
            if (req_len[k] > 0 && reqs[k].run_l21_39) {
                tap_len[k] = std::min(req_len[k], max_tap_per_req);
                tap_off[k] = toff;
                toff += tap_len[k];
            }
        }
    }

    // Track dynamic slice layout for Stage 2 progressive causal cone (L21..L39)
    int final_off[kMaxBatchSlots] = {};
    int final_len[kMaxBatchSlots] = {};

    // Helper: race-free in-place left-shift compaction on a single CUDA stream (zero overlap!)
    auto shift_left_d2d = [](uint8_t* base, size_t dst_off_b, size_t src_off_b, size_t nbytes, cudaStream_t s) {
        if (nbytes == 0 || dst_off_b == src_off_b) return;
        if (dst_off_b + nbytes <= src_off_b) {
            HF_CUDA_CHECK(cudaMemcpyAsync(base + dst_off_b, base + src_off_b, nbytes, cudaMemcpyDeviceToDevice, s));
            return;
        }
        const size_t gap = src_off_b - dst_off_b;
        for (size_t p = 0; p < nbytes; p += gap) {
            const size_t c = std::min(gap, nbytes - p);
            HF_CUDA_CHECK(cudaMemcpyAsync(base + dst_off_b + p, base + src_off_b + p, c, cudaMemcpyDeviceToDevice, s));
        }
    };

    // 4. Parallel 4-GPU execution: Stage 1 (L0..L20 across all K requests) + Stage 2 (L21..L39 causal cone)
    if (any_l21 && ws_[0].d_pf_hist) {
        HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[0]));
        HF_CUDA_CHECK(cudaMemsetAsync(ws_[0].d_pf_hist, 0,
            static_cast<size_t>(Dsv41GpuExpertLru::kMaxLayers) * Dsv41GpuExpertLru::kMaxExperts * sizeof(uint32_t),
            ws_[0].compute_stream));
        pf_hist_valid_ = true;
    }

    // NEF-06: Medium-Turn & L21..L39 Causal-Cone Hybrid CPU+GPU Prefill (32 < M_cur <= pf_cpu_max_t)
    const char* pf_cc_env = std::getenv("NEFON_DSV41_PREFILL_CPU_COLD");
    int pf_cpu_max_t = 1280;
    if (pf_cpu_max_t_ >= 0) {
        pf_cpu_max_t = std::clamp(pf_cpu_max_t_, 0, 8192);
    } else if (const char* et = std::getenv("NEFON_DSV41_PREFILL_CPU_MAX_T"); et && et[0] >= '0' && et[0] <= '9') {
        pf_cpu_max_t = std::clamp(std::atoi(et), 0, 8192);
    }
    int pf_cpu_max_m = 6;
    if (pf_cpu_max_m_ > 0) {
        pf_cpu_max_m = std::clamp(pf_cpu_max_m_, 1, 8);
    } else if (const char* em = std::getenv("NEFON_DSV41_PREFILL_CPU_MAX_M"); em && em[0] >= '1' && em[0] <= '8') {
        pf_cpu_max_m = std::clamp(std::atoi(em), 1, 8);
    }
    double pf_cpu_ratio = 0.80;
    if (pf_cpu_ratio_ >= 0.0f) {
        pf_cpu_ratio = std::clamp<double>(pf_cpu_ratio_, 0.0, 4.0);
    } else if (const char* er = std::getenv("NEFON_DSV41_PREFILL_CPU_RATIO"); er && er[0] != '\0') {
        pf_cpu_ratio = std::clamp(std::atof(er), 0.0, 4.0);
    }
    const bool use_pf_cpu_cold = force_host_moe && !(pf_cc_env && pf_cc_env[0] == '0') &&
                                 (pf_cpu_max_t > 32) && (pf_cpu_ratio > 0.01) && cpu_exl3_pool_.active() &&
                                 (weights_.host_expert_count() > 0) && ev_pf_x_ready_ != nullptr && ev_pf_x_done_ != nullptr;
    if (use_pf_cpu_cold) {
        const int need_cap = std::min(M_tot, pf_cpu_max_t);
        if (h_pf_cpu_cap_t_ < need_cap) {
            if (h_x_pf_f16_) { cudaFreeHost(h_x_pf_f16_); h_x_pf_f16_ = nullptr; }
            if (h_y_pf_f32_) { cudaFreeHost(h_y_pf_f32_); h_y_pf_f32_ = nullptr; }
            HF_CUDA_CHECK(cudaHostAlloc(&h_x_pf_f16_, static_cast<size_t>(need_cap) * H * sizeof(half),  cudaHostAllocPortable));
            HF_CUDA_CHECK(cudaHostAlloc(&h_y_pf_f32_, static_cast<size_t>(need_cap) * H * sizeof(float), cudaHostAllocPortable));
            h_pf_cpu_cap_t_ = need_cap;
        }
    }
    struct PfColdBar {
        std::atomic<int> arrived{0};
        std::atomic<int> phase{0};
        int n_cold[4] = {};
        uint8_t* skip_ptr[4] = {};
        int n_cpu_tasks = 0;
        int cur_li = 0;
        int cur_m = 0;
        uint64_t total_cpu_exp = 0;
        uint64_t total_gpu_exp = 0;
        double total_cpu_wait_ms = 0.0;
    } pf_bar;
    struct PfRankCtx {
        Dsv41Engine* eng = nullptr;
        PfColdBar* bar = nullptr;
        int r = 0;
        int li = 0;
        int M_cur = 0;
        int H = 0;
        float swiglu_limit = 10.0f;
        int pf_cpu_max_m = 6;
        double pf_cpu_ratio = 0.90;
    };
    static const auto pf_on_cold_ready = [](void* vctx, int n_cold, uint8_t* skip_cold) {
        auto* c = static_cast<PfRankCtx*>(vctx);
        auto& bar = *c->bar;
        auto& eng = *c->eng;
        const int r = c->r;
        const int li = c->li;
        const int M_cur = c->M_cur;
        bar.n_cold[r] = n_cold;
        bar.skip_ptr[r] = skip_cold;
        const int want_phase = li + 1;
        if (bar.arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == 4) {
            bar.arrived.store(0, std::memory_order_relaxed);
            bar.n_cpu_tasks = 0;
            int max_nc = 0;
            for (int rr = 0; rr < 4; ++rr) max_nc = std::max(max_nc, bar.n_cold[rr]);
            if (max_nc >= 4) {
                double mb_r[4] = {};
                double dma_ms[4] = {};
                double gpu_est[4] = {};
                bool rank_ok[4] = {};
                for (int rr = 0; rr < 4; ++rr) {
                    const auto& lay_rr = eng.weights_.tp_layer(rr, li).expert_layout;
                    mb_r[rr] = static_cast<double>(lay_rr.total_bytes) / (1024.0 * 1024.0);
                    dma_ms[rr] = mb_r[rr] / eng.tp4_pcie_mib_per_ms_[rr];
                    gpu_est[rr] = bar.n_cold[rr] * dma_ms[rr];
                    rank_ok[rr] = ((lay_rr.bits_w1 == 3 || lay_rr.bits_w1 == 25) &&
                                   (lay_rr.bits_w3 == 3 || lay_rr.bits_w3 == 25) &&
                                   (lay_rr.bits_w2 == 3 || lay_rr.bits_w2 == 25) &&
                                   ((lay_rr.inter_features & 127) == 0));
                }
                const double cpu_bw = 29.0 * (std::min(eng.cpu_exl3_pool_.num_threads(), 16) / 12.0) * c->pf_cpu_ratio;
                // Account for H2D of h_y_pf_f32_ on rank 0 (M_cur * 20 KiB / 19 MiB/ms) + dispatch overhead
                double cpu_est = 0.15 + (static_cast<double>(M_cur) * c->H * 4.0) / (1024.0 * 1024.0 * eng.tp4_pcie_mib_per_ms_[0]);
                auto calc_makespan = [&](double ce) {
                    double mx = ce;
                    for (int rr = 0; rr < 4; ++rr) mx = std::max(mx, gpu_est[rr]);
                    return mx;
                };
                const double init_ms = calc_makespan(0.0);
                double best_ms = init_ms;
                int best_nt = 0;
                constexpr int kMaxPfTasks = 256;
                struct CandPick { int rr; int ci; int e; int mc; };
                CandPick picks[kMaxPfTasks];
                uint8_t picked[4][Dsv41GpuExpertLru::kMaxExperts] = {};
                int np = 0;
                while (np < kMaxPfTasks) {
                    int best_r = -1;
                    double best_g = 0.0;
                    int best_ci = -1, best_e = -1, best_mc = 999;
                    for (int rr = 0; rr < 4; ++rr) {
                        if (!rank_ok[rr] || gpu_est[rr] <= best_g) continue;
                        const auto& lw_rr = eng.weights_.tp_layer(rr, li);
                        const auto& ws_rr = eng.ws_[rr];
                        int cand_ci = -1, cand_e = -1, cand_mc = 999;
                        uint32_t cand_freq = 0xFFFFFFFFu;
                        for (int ci = 0; ci < bar.n_cold[rr]; ++ci) {
                            if (picked[rr][ci]) continue;
                            const int e = ws_rr.cpu_cold_list[ci];
                            if (lw_rr.expert_host_ptrs[e] == nullptr) continue;
                            const int mc = ws_rr.cpu_counts[e];
                            if (mc < 1 || mc > c->pf_cpu_max_m) continue;
                            const uint32_t fr = (!ws_rr.lru.freq_table.empty())
                                ? ws_rr.lru.freq_table[li * Dsv41GpuExpertLru::kMaxExperts + e] : 0u;
                            if (mc < cand_mc || (mc == cand_mc && fr < cand_freq)) {
                                cand_ci = ci; cand_e = e; cand_mc = mc; cand_freq = fr;
                            }
                        }
                        if (cand_ci >= 0) {
                            best_r = rr; best_g = gpu_est[rr];
                            best_ci = cand_ci; best_e = cand_e; best_mc = cand_mc;
                        }
                    }
                    if (best_r < 0 || best_ci < 0) break;
                    const double m_scale = (best_mc == 1) ? 1.0 : (best_mc == 2 ? 1.25 : (0.70 + 0.30 * best_mc));
                    const double t_cpu = (mb_r[best_r] / std::max(1.0, cpu_bw)) * m_scale;
                    if (cpu_est + t_cpu >= init_ms) break;
                    picked[best_r][best_ci] = 1;
                    gpu_est[best_r] = std::max(0.0, gpu_est[best_r] - dma_ms[best_r]);
                    cpu_est += t_cpu;
                    picks[np++] = {best_r, best_ci, best_e, best_mc};
                    const double cur_ms = calc_makespan(cpu_est);
                    if (cur_ms < best_ms - 0.02) {
                        best_ms = cur_ms;
                        best_nt = np;
                    }
                }
                if (best_nt > 0 && best_ms < init_ms - 0.05) {
                    Tp4ColdShardTask tasks[kMaxPfTasks];
                    for (int pi = 0; pi < best_nt; ++pi) {
                        const int rr = picks[pi].rr;
                        const int ci = picks[pi].ci;
                        const int e  = picks[pi].e;
                        const int mc = picks[pi].mc;
                        bar.skip_ptr[rr][ci] = 1;
                        const auto& ws_rr = eng.ws_[rr];
                        const int off0 = ws_rr.cpu_offs[e];
                        auto& tk = tasks[pi];
                        tk.lw = &eng.weights_.tp_layer(rr, li);
                        tk.expert_id = e;
                        tk.M = mc;
                        for (int i = 0; i < mc; ++i) {
                            tk.rows[i] = ws_rr.h_moe_rows_flat[off0 + i];
                            tk.wts[i]  = ws_rr.h_moe_wts_flat[off0 + i];
                        }
                    }
                    bar.n_cpu_tasks = best_nt;
                    bar.total_cpu_exp += static_cast<uint64_t>(best_nt);
                    for (int rr = 0; rr < 4; ++rr) bar.total_gpu_exp += static_cast<uint64_t>(bar.n_cold[rr]);
                    bar.total_gpu_exp -= static_cast<uint64_t>(best_nt);
                    // Ensure rank-0 async D2H of gb.x_f16 -> h_x_pf_f16_ on copy_stream has completed before CPU reads!
                    HF_CUDA_CHECK(cudaEventSynchronize(eng.ev_pf_x_done_));
                    eng.cpu_exl3_pool_.dispatch_tp4_cold_shards(
                        tasks, best_nt, eng.h_x_pf_f16_, M_cur, c->H, c->swiglu_limit, eng.h_y_pf_f32_, /*accumulate=*/false);
                }
            }
            bar.phase.store(want_phase, std::memory_order_release);
        } else {
            while (bar.phase.load(std::memory_order_acquire) < want_phase) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
    };
    const bool pf_prof_cpu = (std::getenv("NEFON_DSV41_PREFILL_PROF") && std::getenv("NEFON_DSV41_PREFILL_PROF")[0] == '1');
    static const bool pprof = (std::getenv("NEFON_DSV41_PREFILL_PROF") && std::getenv("NEFON_DSV41_PREFILL_PROF")[0] == '1');
    const auto pp_t0 = pprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    double pp_eg[4] = {}, pp_apre[4] = {}, pp_idx[4] = {}, pp_attn[4] = {}, pp_aar[4] = {}, pp_moe[4] = {}, pp_mar[4] = {};

    run_tp4_parallel([&](int r) {
        auto& gb = gb_[r];
        auto s = ws_[r].compute_stream;
        const int og_r = Dsv41Weights::tp_og_size(r);
        const int nh_r = og_r * hpg;
        ws_[r].step_dirty_mask = 0u;
        if (ws_[r].dev_moe_ready && ws_[r].d_exact_prefix && ws_[r].h_exact_prefix && ws_[r].last_exact_prefix != 999) {
            *ws_[r].h_exact_prefix = 999;
            HF_CUDA_CHECK(cudaMemcpyAsync(ws_[r].d_exact_prefix, ws_[r].h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice, s));
            ws_[r].last_exact_prefix = 999;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_embed_in, h_embed_stage_, eb, cudaMemcpyHostToDevice, s));
        if (any_vis_batch) HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_is_vis, h_is_vis_stage_, static_cast<size_t>(M_tot), cudaMemcpyHostToDevice, s));
        if (any_unbound_batch && unbound_sidecar_.loaded) HF_CUDA_CHECK(cudaMemcpyAsync(gb.d_row_alphas, h_row_alphas_stage_, static_cast<size_t>(M_tot) * sizeof(float), cudaMemcpyHostToDevice, s));
        launch_dsv41_embed_expand(gb.d_embed_in, gb.d_iota_tok, gb.h, gb.pre, M_tot, H, hc, s);

        int cur_off[kMaxBatchSlots];
        int cur_len[kMaxBatchSlots];
        int cur_pos0[kMaxBatchSlots];
        for (int k = 0; k < K; ++k) {
            cur_off[k] = req_off[k];
            cur_len[k] = req_len[k];
            cur_pos0[k] = req_pos0[k];
        }
        int M_cur = M_tot;
        int active_kv_src = -1;
        int cur_topk_cnt[kMaxBatchSlots] = {};
        const int nl_end = any_l21 ? nl : 21;

        for (int li = 0; li < nl_end; ++li) {
            const auto& lw = weights_.tp_layer(r, li);
            const int inter_r = Dsv41Weights::tp_inter_size(li, r);
            for (int ks = 0; ks < Dsv41KvState::kNumKvSrc; ++ks) {
                if (Dsv41KvState::kKvSrcLayers[ks] <= li) active_kv_src = ks;
            }

            // Stage 2 progressive causal-cone compaction on L21..L39 (per-request shrinking!)
            if (li >= 21) {
                int new_off[kMaxBatchSlots] = {};
                int new_len[kMaxBatchSlots] = {};
                int src_off[kMaxBatchSlots] = {};
                int new_pos0[kMaxBatchSlots] = {};
                int M_new = 0;
                bool need_compact = false;
                const int cone_lim = 128 + (nl - 1 - li) * 127;
                for (int k = 0; k < K; ++k) {
                    if (cur_len[k] <= 0 || !reqs[k].run_l21_39) {
                        new_len[k] = 0;
                        if (cur_len[k] > 0) need_compact = true;
                        continue;
                    }
                    const int nd = std::min(cur_len[k], cone_lim);
                    const int trim = cur_len[k] - nd;
                    src_off[k] = cur_off[k] + trim;
                    new_off[k] = M_new;
                    new_len[k] = nd;
                    new_pos0[k] = cur_pos0[k] + trim;
                    if (new_off[k] != src_off[k] || trim > 0) need_compact = true;
                    M_new += nd;
                }
                if (M_new <= 0) break;
                if (need_compact) {
                    const size_t h_row_b = static_cast<size_t>(hc) * H * sizeof(float);
                    const size_t p_row_b = static_cast<size_t>(hc) * sizeof(float);
                    for (int k = 0; k < K; ++k) {
                        if (new_len[k] <= 0) continue;
                        shift_left_d2d(reinterpret_cast<uint8_t*>(gb.h),
                                       static_cast<size_t>(new_off[k]) * h_row_b,
                                       static_cast<size_t>(src_off[k]) * h_row_b,
                                       static_cast<size_t>(new_len[k]) * h_row_b, s);
                        shift_left_d2d(reinterpret_cast<uint8_t*>(gb.pre),
                                       static_cast<size_t>(new_off[k]) * p_row_b,
                                       static_cast<size_t>(src_off[k]) * p_row_b,
                                       static_cast<size_t>(new_len[k]) * p_row_b, s);
                        if (any_vis_batch) {
                            shift_left_d2d(gb.d_is_vis,
                                           static_cast<size_t>(new_off[k]),
                                           static_cast<size_t>(src_off[k]),
                                           static_cast<size_t>(new_len[k]), s);
                        }
                        if (any_unbound_batch && unbound_sidecar_.loaded) {
                            shift_left_d2d(reinterpret_cast<uint8_t*>(gb.d_row_alphas),
                                           static_cast<size_t>(new_off[k]) * sizeof(float),
                                           static_cast<size_t>(src_off[k]) * sizeof(float),
                                           static_cast<size_t>(new_len[k]) * sizeof(float), s);
                        }
                    }
                }
                for (int k = 0; k < K; ++k) {
                    cur_off[k] = new_off[k];
                    cur_len[k] = new_len[k];
                    cur_pos0[k] = new_pos0[k];
                }
                M_cur = M_new;
            }

            // Capture DSpark taps for every run_l21_39 request on L37, L38, L39
            if (cap_taps && (li == 37 || li == 38 || li == 39)) {
                const int j = li - 37;
                for (int k = 0; k < K; ++k) {
                    if (cur_len[k] <= 0 || tap_len[k] <= 0) continue;
                    const int nt = std::min(cur_len[k], tap_len[k]);
                    const int ts = cur_off[k] + (cur_len[k] - nt);
                    launch_dsv41_hc_mean(gb.h + static_cast<size_t>(ts) * hc * H,
                                         gb.d_taps + static_cast<size_t>(tap_off[k]) * 3 * H + static_cast<size_t>(j) * H,
                                         3 * H, nt, H, hc, s);
                }
            }

            // Shared Engram on L1 & L14 across all M_cur tokens
            auto pp_mark = [&](double& acc, std::chrono::steady_clock::time_point& ts) {
                if (!pprof) return;
                HF_CUDA_CHECK(cudaStreamSynchronize(s));
                auto now = std::chrono::steady_clock::now();
                acc += std::chrono::duration<double, std::milli>(now - ts).count();
                ts = now;
            };
            auto pp_ts = pprof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (li == 1 || li == 14) {
                const int ei = (li == 1) ? 0 : 1;
                const int owner = Dsv41Weights::tp_engram_owner(ei);
                if (r == owner && lw.engram.present && eg_batch[ei]) {
                    weights_.engram_reader().wait_batch(eg_batch[ei]);
                    for (int t0 = 0; t0 < M_cur; t0 += T_attn) {
                        const int tb = std::min(T_attn, M_cur - t0);
                        HF_CUDA_CHECK(cudaMemcpyAsync(gb.eg_codes,  eg_src_codes[ei]  + static_cast<size_t>(t0) * 24 * 256, static_cast<size_t>(tb) * 24 * 256, cudaMemcpyHostToDevice, s));
                        HF_CUDA_CHECK(cudaMemcpyAsync(gb.eg_scales, eg_src_scales[ei] + static_cast<size_t>(t0) * 24 * 8,   static_cast<size_t>(tb) * 24 * 8,   cudaMemcpyHostToDevice, s));
                        launch_dsv41_engram_apply(ws_[r].cublas, lw.engram, gb.eg_codes, gb.eg_scales,
                                                  gb.eg_e16, gb.eg_kv, gb.h + static_cast<size_t>(t0) * hc * H,
                                                  cfg.rms_norm_eps, tb, H, hc, s);
                    }
                }
                if (M_cur <= Dsv41Tp4Comm::kMaxTokensFast) tp4_comm_.broadcast_f32(r, owner, gb.h, gb.h, M_cur * hc * H, s);
                else tp4_comm_.broadcast_large_host_f32(r, owner, gb.h, gb.h, M_cur * hc * H, s);
                pp_mark(pp_eg[r], pp_ts);
            }

            const int ratio = cfg.ratio_for_layer(li);
            const float* fc = reinterpret_cast<const float*>(ratio ? gb.rope_comp : gb.rope_win);
            const bool comp_cand_layer = (li == cfg.candidate_source_layer_id);
            const bool use_cand_layer  = (li > cfg.candidate_source_layer_id);

            auto split_weighted = [&](int total_n, int rr, int& out_t0, int& out_t1) {
                const int w_sum = tp4_prefill_w_[0] + tp4_prefill_w_[1] + tp4_prefill_w_[2] + tp4_prefill_w_[3];
                int p0 = 0;
                for (int i = 0; i < rr; ++i) p0 += tp4_prefill_w_[i];
                const int p1 = p0 + tp4_prefill_w_[rr];
                out_t0 = (total_n * p0) / w_sum;
                out_t1 = (total_n * p1) / w_sum;
            };

            static const bool no_shard_idx = (std::getenv("NEFON_DSV41_NO_SHARD_IDX") && std::getenv("NEFON_DSV41_NO_SHARD_IDX")[0] == '1');
            static const bool allow_shard_apre = !(std::getenv("NEFON_DSV41_SHARD_APRE") && std::getenv("NEFON_DSV41_SHARD_APRE")[0] == '0');

            // Shared attn_pre across all M_cur tokens!
            // When M_cur >= 1024 and gb.qr is either unused or consumed only on rank r's own shard_idx slice,
            // shard replicated wq_a + wkv + q_norm (+ bit-exact BF16-packed FP8 kv_norm/RoPE for K==1) across GPUs.
            launch_dsv41_hc_mix_split(gb.h, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                                      cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                      M_cur, H, hc, gb.a_pre, gb.a_post, gb.a_comb, s,
                                      reinterpret_cast<float*>(ws_[r].exl3_scratch));
            launch_dsv41_hc_pre_rmsnorm(gb.h, gb.pre, lw.attn_norm, cfg.rms_norm_eps, M_cur, H, hc, gb.x_f32, gb.x_f16, s);

            bool will_shard_idx0 = false;
            if (K == 1 && lw.indexer.present && ratio > 0 && !no_shard_idx && cur_len[0] >= 64 && active_kv_src >= 0) {
                const auto& cb0 = get_kv(reqs[0].slot, r).comp[active_kv_src];
                int pred_new = 0;
                if (lw.compressor.present) {
                    pred_new = (ratio == 1) ? cur_len[0] : ((cur_len[0] + (cb0.has_half ? 1 : 0)) / 2);
                }
                // Stride invariant: indexer writes rows at stride cur_topk_cnt = min(index_topk, clen), while
                // shard_idx AllGather + sparse_attn slice by cfg.index_topk -> require clen >= cfg.index_topk!
                will_shard_idx0 = (cb0.clen + pred_new >= cfg.index_topk);
            }
            const bool shard_apre = allow_shard_apre && (M_cur >= 1024) &&
                ((!lw.indexer.present || ratio == 0) || (K == 1 && will_shard_idx0));
            bool kv_finished_in_apre = false;
            if (shard_apre) {
                int ap_t0 = 0, ap_t1 = 0;
                split_weighted(M_cur, r, ap_t0, ap_t1);
                const int ap_len = ap_t1 - ap_t0;
                if (ap_len > 0) {
                    for (int m0 = ap_t0; m0 < ap_t1; m0 += T_attn) {
                        const int mb = std::min(T_attn, ap_t1 - m0);
                        launch_exl3_linear(gb.x_f16 + static_cast<size_t>(m0) * H, ws_[r].exl3_scratch, lw.wq_a,
                                           gb.qr + static_cast<size_t>(m0) * cfg.q_lora_rank, nullptr, mb, s);
                        launch_exl3_linear(gb.x_f16 + static_cast<size_t>(m0) * H, ws_[r].exl3_scratch, lw.wkv,
                                           gb.kv + static_cast<size_t>(m0) * cfg.head_dim, nullptr, mb, s);
                    }
                    launch_dsv41_finish(gb.qr + static_cast<size_t>(ap_t0) * cfg.q_lora_rank, lw.q_norm,
                                        cfg.rms_norm_eps, ap_len, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                        Dsv41QuantMode::NONE, gb.qr_f16 + static_cast<size_t>(ap_t0) * cfg.q_lora_rank, s);
                }
                size_t qoffs[4], qbytes[4];
                for (int rr = 0; rr < 4; ++rr) {
                    int rt0 = 0, rt1 = 0;
                    split_weighted(M_cur, rr, rt0, rt1);
                    qoffs[rr]  = static_cast<size_t>(rt0) * cfg.q_lora_rank * sizeof(half);
                    qbytes[rr] = static_cast<size_t>(rt1 - rt0) * cfg.q_lora_rank * sizeof(half);
                }
                tp4_comm_.allgather_large_host_bytes(
                    r, gb.qr_f16 + static_cast<size_t>(ap_t0) * cfg.q_lora_rank, gb.qr_f16, qoffs, qbytes, s);

                if (K == 1) {
                    // FP8_E4M3 * 2^k values are 100% bit-exact in BF16 (7 >= 3 mantissa bits, identical 8-bit exp),
                    // halving kv AllGather PCIe bytes (16 -> 8 MiB at 8K) with 0 ULP error!
                    kv_finished_in_apre = true;
                    auto* kv_bf16 = reinterpret_cast<__nv_bfloat16*>(gb.comp_scr16);
                    if (ap_len > 0) {
                        launch_dsv41_finish_pos(gb.kv + static_cast<size_t>(ap_t0) * cfg.head_dim, lw.kv_norm,
                                                cfg.rms_norm_eps, ap_len, cfg.head_dim, cfg.qk_rope_head_dim,
                                                fc, nullptr, cur_pos0[0] + ap_t0, 1, 1, false,
                                                Dsv41QuantMode::FP8_E4M3, nullptr, s);
                        launch_dsv41_f32_to_bf16(gb.kv + static_cast<size_t>(ap_t0) * cfg.head_dim,
                                                 kv_bf16 + static_cast<size_t>(ap_t0) * cfg.head_dim,
                                                 static_cast<size_t>(ap_len) * cfg.head_dim, s);
                    }
                    size_t koffs[4], kbytes[4];
                    for (int rr = 0; rr < 4; ++rr) {
                        int rt0 = 0, rt1 = 0;
                        split_weighted(M_cur, rr, rt0, rt1);
                        koffs[rr]  = static_cast<size_t>(rt0) * cfg.head_dim * sizeof(__nv_bfloat16);
                        kbytes[rr] = static_cast<size_t>(rt1 - rt0) * cfg.head_dim * sizeof(__nv_bfloat16);
                    }
                    tp4_comm_.allgather_large_host_bytes(
                        r, kv_bf16 + static_cast<size_t>(ap_t0) * cfg.head_dim, kv_bf16, koffs, kbytes, s);
                    if (ap_t0 > 0) {
                        launch_dsv41_bf16_to_f32(kv_bf16, gb.kv, static_cast<size_t>(ap_t0) * cfg.head_dim, s);
                    }
                    if (ap_t1 < M_cur) {
                        launch_dsv41_bf16_to_f32(kv_bf16 + static_cast<size_t>(ap_t1) * cfg.head_dim,
                                                 gb.kv + static_cast<size_t>(ap_t1) * cfg.head_dim,
                                                 static_cast<size_t>(M_cur - ap_t1) * cfg.head_dim, s);
                    }
                } else {
                    size_t koffs[4], kbytes[4];
                    for (int rr = 0; rr < 4; ++rr) {
                        int rt0 = 0, rt1 = 0;
                        split_weighted(M_cur, rr, rt0, rt1);
                        koffs[rr]  = static_cast<size_t>(rt0) * cfg.head_dim * sizeof(float);
                        kbytes[rr] = static_cast<size_t>(rt1 - rt0) * cfg.head_dim * sizeof(float);
                    }
                    tp4_comm_.allgather_large_host_bytes(
                        r, gb.kv + static_cast<size_t>(ap_t0) * cfg.head_dim, gb.kv, koffs, kbytes, s);
                }
            } else {
                for (int m0 = 0; m0 < M_cur; m0 += T_attn) {
                    const int mb = std::min(T_attn, M_cur - m0);
                    launch_exl3_linear(gb.x_f16 + static_cast<size_t>(m0) * H, ws_[r].exl3_scratch, lw.wq_a,
                                       gb.qr + static_cast<size_t>(m0) * cfg.q_lora_rank, nullptr, mb, s);
                    launch_exl3_linear(gb.x_f16 + static_cast<size_t>(m0) * H, ws_[r].exl3_scratch, lw.wkv,
                                       gb.kv + static_cast<size_t>(m0) * cfg.head_dim, nullptr, mb, s);
                }
                launch_dsv41_finish(gb.qr, lw.q_norm, cfg.rms_norm_eps, M_cur, cfg.q_lora_rank, 0, nullptr, 0, 1, 1, false,
                                    Dsv41QuantMode::NONE, gb.qr_f16, s);
            }
            pp_mark(pp_apre[r], pp_ts);

            // Per-request KV compress, RoPE, tiled indexer, sparse attention, wo_a/wo_b -> gb.y_f32 + off*H, ring write
            for (int k = 0; k < K; ++k) {
                const int len = cur_len[k];
                if (len <= 0) continue;
                const int off = cur_off[k];
                const int p0 = cur_pos0[k];
                auto& kv = get_kv(reqs[k].slot, r);

                const uint8_t *d_ckv_c = nullptr, *d_ckv_s = nullptr, *d_ik_c = nullptr, *d_ik_s = nullptr;
                int cur_clen = 0;
                if (ratio > 0 && active_kv_src >= 0) {
                    auto& cb = kv.comp[active_kv_src];
                    if (lw.compressor.present) {
                        const int old_clen = cb.clen;
                        int new_clen = 0;
                        const half* x16_k = gb.x_f16 + static_cast<size_t>(off) * H;
                        if (ratio == 1) {
                            new_clen = len;
                            launch_dsv41_compress(ws_[r].cublas, lw.compressor, x16_k, gb.ckv_tmp,
                                                  gb.comp_scr16, gb.comp_scr, cfg.rms_norm_eps, new_clen, H, cfg.head_dim, s);
                        } else {
                            launch_dsv41_compress_step_ratio2(
                                ws_[r].cublas, lw.compressor, x16_k,
                                cb.half_kvc, cb.half_sc, cb.has_half,
                                p0, len, H, cfg.head_dim, cfg.rms_norm_eps,
                                gb.ckv_tmp, gb.comp_scr, new_clen, s);
                        }
                        if (new_clen > 0) {
                            const int rope_pos0 = old_clen * ratio + cb.causal_offset;
                            const int32_t* d_pt_w = cb.paged ? cb.d_page_table : nullptr;
                            if (lw.indexer.present && lw.indexer.owns_kv) {
                                const float alpha = 1.0f, beta = 0.0f;
                                HF_CUBLAS_CHECK(cublasSetStream(ws_[r].cublas, s));
                                launch_dsv41_f32_to_f16(gb.ckv_tmp, gb.comp_scr16, static_cast<size_t>(new_clen) * cfg.head_dim, s);
                                HF_CUBLAS_CHECK(cublasGemmEx(
                                    ws_[r].cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    cfg.index_head_dim, new_clen, cfg.head_dim, &alpha,
                                    lw.indexer.wk, CUDA_R_16F, cfg.head_dim,
                                    gb.comp_scr16, CUDA_R_16F, cfg.head_dim,
                                    &beta, gb.ik_tmp, CUDA_R_32F, cfg.index_head_dim,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                                launch_dsv41_finish_pos(gb.ik_tmp, lw.indexer.k_norm, cfg.rms_norm_eps,
                                                        new_clen, cfg.index_head_dim, cfg.qk_rope_head_dim,
                                                        fc, nullptr, rope_pos0, 1, ratio, false, Dsv41QuantMode::FP4_E8M0, nullptr, s,
                                                        cb.paged ? cb.ik_codes  : (cb.ik_codes  + static_cast<size_t>(old_clen) * kDsv41IkCodeBytes),
                                                        cb.paged ? cb.ik_scales : (cb.ik_scales + static_cast<size_t>(old_clen) * kDsv41IkScaleBytes),
                                                        d_pt_w, cb.paged ? old_clen : 0);
                                if (cb.ik_bmin && cb.ik_bmax) {
                                    launch_dsv41_update_quest_minmax(
                                        cb.ik_codes, cb.ik_scales, old_clen, old_clen + new_clen,
                                        cb.ik_bmin, cb.ik_bmax, cb.ik_b256_min, cb.ik_b256_max, s, d_pt_w);
                                }
                            }
                            launch_dsv41_finish_pos(gb.ckv_tmp, nullptr, 0.0f, new_clen, cfg.head_dim,
                                                    cfg.qk_rope_head_dim, fc, nullptr, rope_pos0, 1, ratio, false,
                                                    Dsv41QuantMode::FP4_E4M3, nullptr, s,
                                                    cb.paged ? cb.ckv_codes  : (cb.ckv_codes  + static_cast<size_t>(old_clen) * kDsv41CkvCodeBytes),
                                                    cb.paged ? cb.ckv_scales : (cb.ckv_scales + static_cast<size_t>(old_clen) * kDsv41CkvScaleBytes),
                                                    d_pt_w, cb.paged ? old_clen : 0);
                            cb.clen += new_clen;
                        }
                    }
                    d_ckv_c = cb.ckv_codes; d_ckv_s = cb.ckv_scales;
                    d_ik_c  = cb.ik_codes;  d_ik_s  = cb.ik_scales;
                    cur_clen = cb.clen;
                }

                float* kv_k = gb.kv + static_cast<size_t>(off) * cfg.head_dim;
                if (!kv_finished_in_apre) {
                    launch_dsv41_finish_pos(kv_k, lw.kv_norm, cfg.rms_norm_eps, len, cfg.head_dim,
                                            cfg.qk_rope_head_dim, fc, nullptr, p0, 1, 1, false,
                                            Dsv41QuantMode::FP8_E4M3, nullptr, s);
                }
                if (lw.indexer.present && ratio > 0) cur_topk_cnt[k] = std::min(cfg.index_topk, cur_clen);
                else if (active_kv_src >= 0 && ratio > 0 && cur_topk_cnt[k] == 0) cur_topk_cnt[k] = std::min(cfg.index_topk, cur_clen);

                const int32_t* d_pt_k = (active_kv_src >= 0 && kv.comp[active_kv_src].paged) ? kv.comp[active_kv_src].d_page_table : nullptr;
                const int causal_off = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].causal_offset : 0;
                const half* d_qbmin  = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_bmin : nullptr;
                const half* d_qbmax  = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_bmax : nullptr;
                const half* d_qb2min = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_b256_min : nullptr;
                const half* d_qb2max = (active_kv_src >= 0 && ratio > 0) ? kv.comp[active_kv_src].ik_b256_max : nullptr;
                // Require cur_clen >= cfg.index_topk so cur_topk_cnt[k] == cfg.index_topk (exact topk_idx row stride!)
                const bool shard_idx = lw.indexer.present && ratio > 0 && cur_topk_cnt[k] == cfg.index_topk && (len >= 64) && (cur_clen >= cfg.index_topk) && !no_shard_idx;
                if (shard_idx) {
                    int my_t0 = 0, my_t1 = 0;
                    split_weighted(len, r, my_t0, my_t1);
                    for (int q0 = my_t0; q0 < my_t1; q0 += T_attn) {
                        const int qb = std::min(T_attn, my_t1 - q0);
                        launch_dsv41_indexer_topk_pos(
                            ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                            gb.x_f16 + static_cast<size_t>(off + q0) * H,
                            gb.qr    + static_cast<size_t>(off + q0) * cfg.q_lora_rank,
                            nullptr, gb.rope_comp, nullptr, q0,
                            p0 + q0, p0 + q0 - causal_off, ratio, qb, cur_clen, 0, cur_topk_cnt[k],
                            comp_cand_layer, use_cand_layer,
                            cfg.candidate_topk_blocks, cfg.candidate_block_size,
                            gb.cand_mask + static_cast<size_t>(off + q0) * gb.cand_stride,
                            gb.cand_stride, gb.topk_idx + static_cast<size_t>(off + q0) * cfg.index_topk,
                            gb.idx_work, gb.idx_work_elems, nullptr, s,
                            d_ik_c, d_ik_s, d_qbmin, d_qbmax, d_qb2min, d_qb2max,
                            nullptr, nullptr, 0, nullptr, d_pt_k);
                    }
                    size_t toffs[4], tbytes[4];
                    for (int rr = 0; rr < 4; ++rr) {
                        int rt0 = 0, rt1 = 0;
                        split_weighted(len, rr, rt0, rt1);
                        toffs[rr]  = static_cast<size_t>(rt0) * cfg.index_topk * sizeof(int32_t);
                        tbytes[rr] = static_cast<size_t>(rt1 - rt0) * cfg.index_topk * sizeof(int32_t);
                    }
                    tp4_comm_.allgather_large_host_bytes(
                        r, gb.topk_idx + static_cast<size_t>(off + my_t0) * cfg.index_topk,
                        gb.topk_idx + static_cast<size_t>(off) * cfg.index_topk, toffs, tbytes, s);
                    if (comp_cand_layer) {
                        size_t coffs[4], cbytes[4];
                        for (int rr = 0; rr < 4; ++rr) {
                            int rt0 = 0, rt1 = 0;
                            split_weighted(len, rr, rt0, rt1);
                            coffs[rr]  = static_cast<size_t>(rt0) * gb.cand_stride;
                            cbytes[rr] = static_cast<size_t>(rt1 - rt0) * gb.cand_stride;
                        }
                        tp4_comm_.allgather_large_host_bytes(
                            r, gb.cand_mask + static_cast<size_t>(off + my_t0) * gb.cand_stride,
                            gb.cand_mask + static_cast<size_t>(off) * gb.cand_stride, coffs, cbytes, s);
                    }
                    pp_mark(pp_idx[r], pp_ts);
                }
                for (int t0 = 0; t0 < len; t0 += T_attn) {
                    const int tb = std::min(T_attn, len - t0);
                    const int sub_pos0 = p0 + t0;
                    const half*  x16_sub = gb.x_f16  + static_cast<size_t>(off + t0) * H;
                    const float* qr_sub  = gb.qr     + static_cast<size_t>(off + t0) * cfg.q_lora_rank;
                    const half*  qrf_sub = gb.qr_f16 + static_cast<size_t>(off + t0) * cfg.q_lora_rank;
                    int32_t* topk_sub    = gb.topk_idx + static_cast<size_t>(off + t0) * cfg.index_topk;
                    uint8_t* cand_sub    = gb.cand_mask + static_cast<size_t>(off + t0) * gb.cand_stride;

                    launch_exl3_linear(qrf_sub, ws_[r].exl3_scratch, lw.wq_b, gb.q, nullptr, tb, s);
                    launch_dsv41_finish_pos(gb.q, nullptr, 0.0f, tb * nh_r, cfg.head_dim,
                                            cfg.qk_rope_head_dim, fc, nullptr, sub_pos0, nh_r, 1, false,
                                            Dsv41QuantMode::NONE, nullptr, s);

                    if (!shard_idx && lw.indexer.present && ratio > 0 && cur_topk_cnt[k] > 0) {
                        launch_dsv41_indexer_topk_pos(
                            ws_[r].cublas, lw.indexer, ws_[r].exl3_scratch,
                            x16_sub, qr_sub, nullptr, gb.rope_comp,
                            nullptr, t0, sub_pos0, sub_pos0 - causal_off, ratio, tb, cur_clen, 0, cur_topk_cnt[k],
                            comp_cand_layer, use_cand_layer,
                            cfg.candidate_topk_blocks, cfg.candidate_block_size,
                            cand_sub, gb.cand_stride, topk_sub, gb.idx_work, gb.idx_work_elems, nullptr, s,
                            d_ik_c, d_ik_s, d_qbmin, d_qbmax, d_qb2min, d_qb2max,
                            nullptr, nullptr, 0, nullptr, d_pt_k);
                    }

                    float* split_scr = (tb <= 16) ? reinterpret_cast<float*>(ws_[r].exl3_scratch) : nullptr;
                    launch_dsv41_sparse_attn_fast(
                        gb.q, kv.layer_ring_kv[li], nullptr, lw.attn_sink,
                        (ratio > 0 && cur_topk_cnt[k] > 0 ? topk_sub : nullptr),
                        (ratio > 0 ? cur_topk_cnt[k] : 0),
                        tb, nh_r, cfg.head_dim, sub_pos0, 0, cfg.sliding_window,
                        1.0f / std::sqrt(static_cast<float>(cfg.head_dim)),
                        gb.o_attn, /*ring_mode=*/true, /*bidir_end=*/-1,
                        split_scr, nullptr, sub_pos0, s, kv_k, p0,
                        d_ckv_c, d_ckv_s, d_pt_k);

                    launch_dsv41_finish_pos(gb.o_attn, nullptr, 0.0f, tb * nh_r, cfg.head_dim,
                                            cfg.qk_rope_head_dim, fc, nullptr, sub_pos0, nh_r, 1, true,
                                            Dsv41QuantMode::FP8_E4M3, gb.o_f16, s);

                    float* y_dst = gb.y_f32 + static_cast<size_t>(off + t0) * H;
                    if (tb == 1) {
                        Exl3GroupOp wop;
                        wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                        for (int g = 0; g < og_r; ++g) {
                            wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                            wop.x[g] = gb.o_f16 + static_cast<size_t>(g) * 4096;
                            wop.y_f16[g] = gb.wo_parts + static_cast<size_t>(g) * cfg.o_lora_rank;
                        }
                        launch_exl3_group_linear(wop, ws_[r].exl3_scratch, 1, s);
                        launch_exl3_linear(gb.wo_parts, ws_[r].exl3_scratch, lw.wo_b, y_dst, nullptr, 1, s);
                    } else if (tb <= 8) {
                        k_tp4_untangle_o_f16<<<dim3((4096 + 255) / 256, tb, og_r), 256, 0, s>>>(gb.o_f16, gb.wo_cat, tb, og_r, 4096);
                        Exl3GroupOp wop;
                        wop.count = og_r; wop.K = 4096; wop.N = cfg.o_lora_rank; wop.bits = lw.wo_a[0].bits;
                        for (int g = 0; g < og_r; ++g) {
                            wop.trellis[g] = lw.wo_a[g].trellis; wop.suh[g] = lw.wo_a[g].suh; wop.svh[g] = lw.wo_a[g].svh;
                            wop.x[g] = gb.wo_cat + static_cast<size_t>(g) * tb * 4096;
                            wop.y_f16[g] = gb.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank;
                        }
                        launch_exl3_group_linear(wop, ws_[r].exl3_scratch, tb, s);
                        k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, og_r), 256, 0, s>>>(
                            gb.wo_parts, gb.wo_cat, og_r, tb, cfg.o_lora_rank);
                        launch_exl3_linear(gb.wo_cat, ws_[r].exl3_scratch, lw.wo_b, y_dst, nullptr, tb, s);
                    } else {
                        for (int g = 0; g < og_r; ++g) {
                            HF_CUDA_CHECK(cudaMemcpy2DAsync(
                                gb.wo_cat, 4096 * sizeof(half),
                                gb.o_f16 + static_cast<size_t>(g) * 4096, og_r * 4096 * sizeof(half),
                                4096 * sizeof(half), tb, cudaMemcpyDeviceToDevice, s));
                            launch_exl3_linear(gb.wo_cat, ws_[r].exl3_scratch, lw.wo_a[g], nullptr,
                                               gb.wo_parts + static_cast<size_t>(g) * tb * cfg.o_lora_rank, tb, s);
                        }
                        k_tp4_transpose_slices_f16<<<dim3((cfg.o_lora_rank + 255) / 256, tb, og_r), 256, 0, s>>>(
                            gb.wo_parts, gb.wo_cat, og_r, tb, cfg.o_lora_rank);
                        launch_exl3_linear(gb.wo_cat, ws_[r].exl3_scratch, lw.wo_b, y_dst, nullptr, tb, s);
                    }
                }

                // Write last min(len, 128) KV rows into this request's sliding ring
                const int n_rw = std::min(len, cfg.sliding_window);
                const int w_off = len - n_rw;
                launch_dsv41_write_ring(kv_k + static_cast<size_t>(w_off) * cfg.head_dim,
                                        kv.layer_ring_kv[li], p0 + w_off, n_rw, cfg.head_dim, cfg.sliding_window, s);
            }

            // Shared attn AllReduce + HC post across all M_cur tokens!
            pp_mark(pp_attn[r], pp_ts);
            if (M_cur <= Dsv41Tp4Comm::kMaxTokensFast) {
                tp4_comm_.allreduce_hc_post_f32(r, gb.y_f32, gb.h, gb.a_post, gb.a_comb, M_cur, hc, s);
            } else {
                tp4_comm_.allreduce_large_host_f32(r, gb.y_f32, gb.y_f32, M_cur, s, gb.x_f32, ws_[r].copy_stream);
                launch_dsv41_hc_post(gb.y_f32, gb.h, gb.a_post, gb.a_comb, M_cur, H, hc, gb.h, s);
            }
            pp_mark(pp_aar[r], pp_ts);

            // Shared MoE across ALL K requests at once (amortizes 100% of cold-expert DDR4 DMA!)
            if (ws_[r].dev_moe_ready) {
                if (ws_[r].pf_pending) {
                    HF_CUDA_CHECK(cudaStreamWaitEvent(s, ws_[r].ev_pf_ready, 0));
                    ws_[r].pf_pending = false;
                }
                if (!force_host_moe) ws_[r].flush_ptr_patches(s);
            }
            launch_dsv41_hc_mix_split(gb.h, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                                      cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_sinkhorn_iters,
                                      M_cur, H, hc, gb.f_pre, gb.f_post, gb.f_comb, s,
                                      reinterpret_cast<float*>(ws_[r].exl3_scratch));
            launch_dsv41_hc_pre_rmsnorm(gb.h, gb.a_pre, lw.ffn_norm, cfg.rms_norm_eps, M_cur, H, hc, nullptr, gb.x_f16, s);
            const bool layer_pf_cpu = use_pf_cpu_cold && (M_cur > 32) && (M_cur <= pf_cpu_max_t) && (M_cur <= h_pf_cpu_cap_t_);
            if (layer_pf_cpu && r == 0) {
                // Async D2H of gb.x_f16 on ws_[0].copy_stream overlaps 100% with moe_route + shared_w1/w3/w2!
                HF_CUDA_CHECK(cudaEventRecord(ev_pf_x_ready_, s));
                HF_CUDA_CHECK(cudaStreamWaitEvent(ws_[0].copy_stream, ev_pf_x_ready_, 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(h_x_pf_f16_, gb.x_f16,
                                              static_cast<size_t>(M_cur) * H * sizeof(half),
                                              cudaMemcpyDeviceToHost, ws_[0].copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ev_pf_x_done_, ws_[0].copy_stream));
            }
            const float* eff_gb_p = (core_sidecar_.layer_dev(r, li) && core_sidecar_.layer_dev(r, li)->gate_bias)
                ? core_sidecar_.layer_dev(r, li)->gate_bias : lw.gate_bias;
            const float* eff_gbvl_p = (core_sidecar_.layer_dev(r, li) && core_sidecar_.layer_dev(r, li)->gate_bias_vl)
                ? core_sidecar_.layer_dev(r, li)->gate_bias_vl : lw.gate_bias_vl;
            launch_dsv41_moe_route(ws_[r].cublas, gb.x_f16, lw.gate_weight, eff_gb_p, cfg.routed_scaling_factor,
                                   M_cur, H, cfg.n_routed_experts, cfg.num_experts_per_tok, gb.moe_idx, gb.moe_w, gb.moe_sc, s,
                                   eff_gbvl_p, any_vis_batch ? gb.d_is_vis : nullptr);
            if (r == 0 && any_l21 && ws_[0].d_pf_hist) {
                launch_dsv41_accum_pf_hist(gb.moe_idx, M_cur, cfg.num_experts_per_tok, cfg.n_routed_experts,
                                           ws_[0].d_pf_hist + static_cast<size_t>(li) * Dsv41GpuExpertLru::kMaxExperts, s);
            }
            if (force_host_moe) {
                Dsv41PrefillColdHook hook{};
                PfRankCtx rctx{this, &pf_bar, r, li, M_cur, H, cfg.swiglu_limit, pf_cpu_max_m, pf_cpu_ratio};
                if (layer_pf_cpu) {
                    hook.on_cold_ready = pf_on_cold_ready;
                    hook.ctx = &rctx;
                }
                launch_dsv41_moe_forward(ws_[r], lw, gb.x_f16, gb.moe_idx, gb.moe_w, M_cur, H,
                                         inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, gb.y_f32, s, hook);
                if (layer_pf_cpu && r == 0 && pf_bar.n_cpu_tasks > 0) {
                    const auto tw0 = pf_prof_cpu ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    cpu_exl3_pool_.wait_tp4_cold_shards();
                    if (pf_prof_cpu) {
                        pf_bar.total_cpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    }
                    // Reuse gb.x_f32 (unused during MoE, only needed later by allreduce_large_host_f32) -> 0 extra VRAM!
                    const int n_elems = M_cur * H;
                    HF_CUDA_CHECK(cudaMemcpyAsync(gb.x_f32, h_y_pf_f32_,
                                                  static_cast<size_t>(n_elems) * sizeof(float),
                                                  cudaMemcpyHostToDevice, s));
                    k_tp4_add_f32<<<(n_elems + 255) / 256, 256, 0, s>>>(gb.x_f32, gb.y_f32, n_elems);
                }
            } else {
                launch_dsv41_moe_forward_dev(ws_[r], lw, false, 0, gb.x_f16, gb.moe_idx, gb.moe_w, M_cur, H,
                                             inter_r, cfg.num_experts_per_tok, cfg.swiglu_limit, gb.y_f32, s);
            }
            if (core_sidecar_.loaded || (any_unbound_batch && unbound_sidecar_.loaded)) {
                apply_dsv41_sidecar_ffn(core_sidecar_, unbound_sidecar_, r, li, gb.x_f16, gb.y_f32, M_cur, H, 0.25f,
                                        0.0f, (any_unbound_batch && unbound_sidecar_.loaded) ? gb.d_row_alphas : nullptr, s);
            }
            pp_mark(pp_moe[r], pp_ts);
            if (M_cur <= Dsv41Tp4Comm::kMaxTokensFast) {
                tp4_comm_.allreduce_hc_post_f32(r, gb.y_f32, gb.h, gb.f_post, gb.f_comb, M_cur, hc, s);
            } else {
                tp4_comm_.allreduce_large_host_f32(r, gb.y_f32, gb.y_f32, M_cur, s, gb.x_f32, ws_[r].copy_stream);
                launch_dsv41_hc_post(gb.y_f32, gb.h, gb.f_post, gb.f_comb, M_cur, H, hc, gb.h, s);
            }
            if (any_unbound_batch && unbound_sidecar_.loaded) {
                apply_dsv41_sidecar_unbound_proj(unbound_sidecar_, r, li, gb.h, M_cur, H, hc, 0.0f, gb.d_row_alphas, s);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(gb.pre, gb.f_pre, static_cast<size_t>(M_cur) * hc * sizeof(float), cudaMemcpyDeviceToDevice, s));
            pp_mark(pp_mar[r], pp_ts);
        }

        if (r == 0) {
            for (int k = 0; k < K; ++k) { final_off[k] = cur_off[k]; final_len[k] = cur_len[k]; }
        }
    });

    if (pf_prof_cpu && pf_bar.total_cpu_exp > 0) {
        std::fprintf(stderr, "[PF_CPU_COLD] M_tot=%d l21=%d cpu_exp=%llu gpu_exp=%llu cpu_wait=%.1fms\n",
                     M_tot, any_l21 ? 1 : 0,
                     static_cast<unsigned long long>(pf_bar.total_cpu_exp),
                     static_cast<unsigned long long>(pf_bar.total_gpu_exp),
                     pf_bar.total_cpu_wait_ms);
        std::fflush(stderr);
    }
    if (pprof) {
        const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pp_t0).count();
        std::fprintf(stderr,
            "[PREFILL_PROF] M_tot=%d K=%d l21=%d tot=%.1fms (%.1f tok/s) | r0: eg=%.0f apre=%.0f idx=%.0f attn=%.0f aar=%.0f moe=%.0f mar=%.0f | apre=[%.0f,%.0f,%.0f,%.0f] attn=[%.0f,%.0f,%.0f,%.0f] moe=[%.0f,%.0f,%.0f,%.0f] aar+mar=[%.0f,%.0f,%.0f,%.0f]\n",
            M_tot, K, any_l21 ? 1 : 0, tot_ms, (tot_ms > 0 ? M_tot * 1000.0 / tot_ms : 0.0),
            pp_eg[0], pp_apre[0], pp_idx[0], pp_attn[0], pp_aar[0], pp_moe[0], pp_mar[0],
            pp_apre[0], pp_apre[1], pp_apre[2], pp_apre[3],
            pp_attn[0], pp_attn[1], pp_attn[2], pp_attn[3],
            pp_moe[0], pp_moe[1], pp_moe[2], pp_moe[3],
            pp_aar[0] + pp_mar[0], pp_aar[1] + pp_mar[1], pp_aar[2] + pp_mar[2], pp_aar[3] + pp_mar[3]);
        std::fflush(stderr);
    }

    if (force_host_moe && weights_.host_expert_count() > 0) {
        for (int r = 0; r < 4; ++r) {
            HF_CUDA_CHECK(cudaSetDevice(weights_.gpus()[r]));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].compute_stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[r].copy_stream));
        }
        sync_dev_moe_tables_tp4();
    }

    // 5. Update slot positions on all 4 GPUs + host (+ capture L0..L20 mid-ckpts for prefix restore)
    for (int k = 0; k < K; ++k) {
        if (req_len[k] <= 0) continue;
        const int sl = reqs[k].slot;
        const int np = req_pos0[k] + req_len[k];
        if (sl == active_slot_) kv_.pos = np;
        else batch_slots_[sl].pos = np;
        for (int r = 0; r < 4; ++r) get_kv(sl, r).pos = np;
        if (!reqs[k].run_l21_39 && (np & 1) == 0 && np >= 2048) {
            capture_mid_ckpt_slot_tp4(sl, np);
        }
    }

    // 6. Compute final logits for ALL run_l21_39 requests in ONE batched lm_head call!
    if (any_l21) {
        int logit_reqs[kMaxBatchSlots] = {};
        int logit_rows[kMaxBatchSlots] = {};
        int n_lr = 0;
        for (int k = 0; k < K; ++k) {
            if (req_len[k] > 0 && reqs[k].run_l21_39 && reqs[k].out_last_logits && final_len[k] > 0) {
                logit_reqs[n_lr] = k;
                logit_rows[n_lr] = final_off[k] + final_len[k] - 1;
                ++n_lr;
            }
        }
        if (n_lr > 0) {
            const int vocab = cfg.vocab_size;
            for (int i = 0; i < n_lr; ++i) reqs[logit_reqs[i]].out_last_logits->resize(static_cast<size_t>(vocab));
            run_tp4_parallel([&](int r) {
                auto& gb = gb_[r];
                auto s = ws_[r].compute_stream;
                const int lv = Dsv41Weights::tp_vocab_size(r);
                const int vo = Dsv41Weights::tp_vocab_offset(r);
                for (int i = 0; i < n_lr; ++i) {
                    const int row = logit_rows[i];
                    launch_dsv41_hc_pre_rmsnorm(
                        gb.h + static_cast<size_t>(row) * hc * H,
                        gb.pre + static_cast<size_t>(row) * hc,
                        weights_.tp_final_norm(r), cfg.rms_norm_eps, 1, H, hc, nullptr,
                        gb.x_f16 + static_cast<size_t>(i) * H, s);
                }
                launch_exl3_linear(gb.x_f16, ws_[r].exl3_scratch, weights_.tp_lm_head(r), gb.d_logits_local, nullptr, n_lr, s);
                for (int i = 0; i < n_lr; ++i) {
                    float* dst = reqs[logit_reqs[i]].out_last_logits->data() + vo;
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst, gb.d_logits_local + static_cast<size_t>(i) * lv,
                                                  static_cast<size_t>(lv) * sizeof(float), cudaMemcpyDeviceToHost, s));
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(s));
            });
        }

        // 7. Seed DSpark sliding rings for every run_l21_39 request from captured d_taps
        if (cap_taps) {
            for (int k = 0; k < K; ++k) {
                if (req_len[k] > 0 && reqs[k].run_l21_39 && tap_len[k] > 0 && final_len[k] > 0) {
                    const int nt = std::min(final_len[k], tap_len[k]);
                    const int end_p = req_pos0[k] + req_len[k];
                    dspark_seed_slot_tp4(reqs[k].slot, end_p - nt, nt, tap_off[k]);
                }
            }
        }
    }
}


void Dsv41Engine::extract_l20_boundary_tp4(
    const std::vector<int32_t>& tokens,
    std::vector<uint16_t>& out_h20_bf16,
    std::vector<float>& out_pre19,
    std::vector<float>& out_ref_logprobs,
    std::vector<int32_t>& out_top1_ids,
    std::vector<float>& out_top1_vals
) {
    if (!weights_.is_tp()) throw std::runtime_error("extract_l20_boundary_tp4 requires TP4");
    const int T = static_cast<int>(tokens.size());
    if (T < 2 || T > opts_.max_seq_len) {
        throw std::runtime_error("extract_l20_boundary_tp4: invalid T=" + std::to_string(T) +
                                 " (max_seq_len=" + std::to_string(opts_.max_seq_len) + ")");
    }
    const auto& cfg = weights_.config();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int V = cfg.vocab_size;
    const int chunk = std::max(64, opts_.prefill_chunk);

    reset();
    token_history_ = tokens;

    const size_t total_h_elems = static_cast<size_t>(T) * hc * H;
    const size_t total_pre_elems = static_cast<size_t>(T) * hc;
    out_h20_bf16.resize(total_h_elems);
    out_pre19.resize(total_pre_elems);

    const int Tm1 = T - 1;
    out_ref_logprobs.resize(Tm1);
    out_top1_ids.resize(Tm1);
    out_top1_vals.resize(Tm1);

    const __nv_bfloat16* he = weights_.host_embed_weight();
    std::vector<float> h_tmp;
    std::vector<float> chunk_logits;
    constexpr int kHeadChunk = 64;

    float* orig_h[4];
    float* orig_pre[4];
    for (int r = 0; r < 4; ++r) { orig_h[r] = gb_[r].h; orig_pre[r] = gb_[r].pre; }

    try {
        for (int p0 = 0; p0 < T; p0 += chunk) {
            const int tb = std::min(chunk, T - p0);
            ensure_ephemeral_tp4(false);
            for (int r = 0; r < 4; ++r) {
                orig_h[r] = gb_[r].h;
                orig_pre[r] = gb_[r].pre;
            }

            // 1. Gather BF16 embeddings for [p0, p0 + tb) with optional multimodal embed_override_map_
            bool any_vis = false;
            for (int i = 0; i < tb; ++i) {
                const __nv_bfloat16* src = he + static_cast<size_t>(tokens[p0 + i]) * H;
                uint8_t is_v = 0;
                if (!embed_override_map_.empty()) {
                    auto it = embed_override_map_.find(p0 + i);
                    if (it != embed_override_map_.end()) { src = it->second; is_v = 1; any_vis = true; }
                }
                h_is_vis_stage_[i] = is_v;
                std::memcpy(h_embed_stage_ + static_cast<size_t>(i) * H, src,
                            static_cast<size_t>(H) * sizeof(__nv_bfloat16));
            }
            const size_t eb = static_cast<size_t>(tb) * H * sizeof(__nv_bfloat16);
            run_tp4_parallel([&](int r) {
                auto& b = gb_[r];
                auto s = ws_[r].compute_stream;
                HF_CUDA_CHECK(cudaMemcpyAsync(b.d_embed_in, h_embed_stage_, eb, cudaMemcpyHostToDevice, s));
                if (any_vis) HF_CUDA_CHECK(cudaMemcpyAsync(b.d_is_vis, h_is_vis_stage_, static_cast<size_t>(tb), cudaMemcpyHostToDevice, s));
                launch_dsv41_embed_expand(b.d_embed_in, b.d_iota_tok, b.h, b.pre, tb, H, hc, s);
            });

            // 2. Run L0..L19 exact TP4 forward at position p0
            has_vis_toks_ = any_vis;
            run_layer_range_tp4(0, 20, tb, p0, false, false);

            // 3. Copy h20 [tb, 4, 5120] f32 -> bf16 and pre19 [tb, 4] f32 from GPU 0
            const size_t ch_h_elems = static_cast<size_t>(tb) * hc * H;
            const size_t ch_pre_elems = static_cast<size_t>(tb) * hc;
            h_tmp.resize(ch_h_elems);
            HF_CUDA_CHECK(cudaSetDevice(gb_[0].device_id));
            HF_CUDA_CHECK(cudaMemcpyAsync(h_tmp.data(), gb_[0].h, ch_h_elems * sizeof(float),
                                          cudaMemcpyDeviceToHost, ws_[0].compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(out_pre19.data() + static_cast<size_t>(p0) * hc, gb_[0].pre,
                                          ch_pre_elems * sizeof(float), cudaMemcpyDeviceToHost, ws_[0].compute_stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(ws_[0].compute_stream));

            uint16_t* h20_dst = out_h20_bf16.data() + static_cast<size_t>(p0) * hc * H;
            for (size_t i = 0; i < ch_h_elems; ++i) {
                uint32_t bits = 0;
                std::memcpy(&bits, &h_tmp[i], sizeof(uint32_t));
                uint32_t lsb = (bits >> 16) & 1u;
                uint32_t rounded = bits + 0x7FFFu + lsb;
                h20_dst[i] = static_cast<uint16_t>(rounded >> 16);
            }

            // 4. Run L20..L39 exact TP4 forward at position p0 (causal, full KV across chunks)
            run_layer_range_tp4(20, cfg.num_hidden_layers, tb, p0, false, true);
            has_vis_toks_ = false;
            kv_.pos = p0 + tb;
            for (int r = 0; r < 4; ++r) tp_kv_[r].pos = kv_.pos;

            // 5. Compute exact per-token base ref_logprobs + top1 for positions [p0, min(p0 + tb, T - 1))
            const int n_eval = std::min(tb, Tm1 - p0);
            for (int t0 = 0; t0 < n_eval; t0 += kHeadChunk) {
                const int hb = std::min(kHeadChunk, n_eval - t0);
                for (int r = 0; r < 4; ++r) {
                    gb_[r].h   = orig_h[r]   + static_cast<size_t>(t0) * hc * H;
                    gb_[r].pre = orig_pre[r] + static_cast<size_t>(t0) * hc;
                }
                compute_head_logits_tp4(hb, /*need_all_logits=*/true, chunk_logits);
                for (int i = 0; i < hb; ++i) {
                    const float* row = chunk_logits.data() + static_cast<size_t>(i) * V;
                    float mx = row[0];
                    int32_t arg = 0;
                    for (int v = 1; v < V; ++v) {
                        if (row[v] > mx) { mx = row[v]; arg = v; }
                    }
                    double sum_exp = 0.0;
                    for (int v = 0; v < V; ++v) {
                        sum_exp += std::exp(static_cast<double>(row[v] - mx));
                    }
                    const double lse = std::log(sum_exp) + static_cast<double>(mx);
                    const int gpos = p0 + t0 + i;
                    const int32_t tgt = tokens[gpos + 1];
                    out_ref_logprobs[gpos] = static_cast<float>(static_cast<double>(row[tgt]) - lse);
                    out_top1_ids[gpos] = arg;
                    out_top1_vals[gpos] = mx;
                }
            }
            for (int r = 0; r < 4; ++r) { gb_[r].h = orig_h[r]; gb_[r].pre = orig_pre[r]; }
        }
    } catch (...) {
        for (int r = 0; r < 4; ++r) { gb_[r].h = orig_h[r]; gb_[r].pre = orig_pre[r]; }
        throw;
    }
}

} // namespace dsv41
} // namespace hf
