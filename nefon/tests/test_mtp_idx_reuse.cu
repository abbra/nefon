// GPU unit test for MTP Step-0 QSA Indexer Reuse (NEFON_MTP_IDX_REUSE) and
// forced-tool LM-head skip parity (synthetic EXL3 weights, no model directory).
//
// Covered:
//   1. Below sparse threshold (pos=512): idx_reuse_mode=0 vs 1 bit-exact.
//   2. Sparse idempotence (pos=3072): mode=0 vs step-0 snapshot mode=1 bit-exact.
//   3. Sparse boundary crossing (4095 -> 4096 -> 4100): step-0 bit-exact,
//      step-1/2 mode=2 matches the reference with step-0 selection + newly
//      completed boundary blocks; helper selection explicitly contains them.
//   4. Ring-wrapped sparse regime (pos=16386): step-0 bit-exact + step-mode
//      boundary block mapped to the ring physical block id.
//   5. Zero block id / duplicate / 512-slot cap guards in the patch helper.
//   6. LM-head skip parity: skipping lm_head on intermediate synthetic MTP
//      single steps leaves streams + KV bit-exact and final logits bit-identical.
//
// Exit code 0 = all checks passed, 1 = failure.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "arena_allocator.cuh"
#include "engine.hpp"
#include "host_hugepage_dma.cuh"
#include "hyperfold_config.hpp"
#include "kernel_contract.cuh"
#include "model_weights.cuh"

namespace hf {
void launch_qsa_idx_reuse_patch_tail_blocks(
    const int32_t* snap_blks,
    const int32_t* snap_cnt,
    int32_t* sel_blks,
    int32_t* sel_cnt,
    int base_pos,
    int past_len,
    int block_limit,
    int ring_max_tokens,
    int ring_sink,
    int ring_len,
    cudaStream_t stream);
}

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

__global__ void fill_half_pattern_kernel(half* p, size_t n, float amp, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float v = (static_cast<float>(h & 0xFFFFu) / 32767.5f - 1.0f) * amp;
    p[i] = __float2half_rn(v);
}

__global__ void fill_half_scale_kernel(half* p, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
    p[i] = __float2half_rn(0.005f + 0.03f * (static_cast<float>(h & 0xFFFFu) / 65535.0f));
}

__global__ void fill_i8_pattern_kernel(int8_t* p, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    p[i] = static_cast<int8_t>(static_cast<int>(h % 129u) - 64);
}

__global__ void fill_f32_pattern_kernel(float* p, size_t n, float base, float amp, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    const float v = (static_cast<float>(h & 0xFFFFu) / 32767.5f - 1.0f) * amp;
    p[i] = base + v;
}

__global__ void fill_u16_pattern_kernel(uint16_t* p, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u + salt * 97u + 0x9e3779b9u;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
    p[i] = static_cast<uint16_t>(h >> 16);
}

struct TestBuffers {
    std::vector<void*> ptrs;

    ~TestBuffers() {
        for (void* p : ptrs) {
            if (p != nullptr) (void)cudaFree(p);
        }
    }

    void* alloc_bytes(size_t bytes, bool zero) {
        void* p = nullptr;
        const size_t n = (bytes == 0) ? 1 : bytes;
        HF_CUDA_CHECK(cudaMalloc(&p, n));
        if (zero && bytes != 0) HF_CUDA_CHECK(cudaMemset(p, 0, bytes));
        ptrs.push_back(p);
        return p;
    }

    template <typename T>
    T* alloc_typed(size_t n, bool zero) {
        return static_cast<T*>(alloc_bytes(n * sizeof(T), zero));
    }

    half* make_half(size_t n, float amp, uint32_t salt) {
        half* p = alloc_typed<half>(n, false);
        fill_half_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, amp, salt);
        return p;
    }

    float* make_f32(size_t n, float base, float amp, uint32_t salt) {
        float* p = alloc_typed<float>(n, false);
        fill_f32_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, base, amp, salt);
        return p;
    }

    uint16_t* make_u16(size_t n, uint32_t salt) {
        uint16_t* p = alloc_typed<uint16_t>(n, false);
        fill_u16_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, salt);
        return p;
    }
};

size_t exl3_trellis_words(int K, int N, int bits) {
    return static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) * static_cast<size_t>(16 * bits);
}

void setup_exl3(TestBuffers& b, Exl3Linear& lin, int K, int N, int bits, uint32_t salt) {
    lin.trellis = b.make_u16(exl3_trellis_words(K, N, bits), salt);
    lin.suh = b.make_half(static_cast<size_t>(K), 0.25f, salt + 1u);
    lin.svh = b.make_half(static_cast<size_t>(N), 0.25f, salt + 2u);
    lin.in_features = K;
    lin.out_features = N;
    lin.bits = bits;
}

GatedResidualWeights make_hc(TestBuffers& b, bool has_inject, uint32_t salt) {
    GatedResidualWeights gr{};
    gr.hc_norm_plus1 = b.make_half(static_cast<size_t>(ModelConfig::HC_FLAT_DIM), 0.05f, salt);
    gr.down = b.make_half(static_cast<size_t>(ModelConfig::HC_RANK + 4) * ModelConfig::HC_FLAT_DIM, 0.02f, salt + 1u);
    gr.up = b.make_half(static_cast<size_t>(ModelConfig::HC_RANK) * ModelConfig::HC_FLAT_DIM, 0.02f, salt + 2u);
    gr.has_inject = has_inject;
    gr.inject = has_inject ? b.make_half(static_cast<size_t>(ModelConfig::HC_MULT) * ModelConfig::HC_FLAT_DIM, 0.05f, salt + 3u) : nullptr;
    return gr;
}

void setup_synthetic_mtp_weights(Qwen4ModelWeights& w, TestBuffers& b) {
    const int D = ModelConfig::HIDDEN_SIZE;
    const int HD = ModelConfig::HC_FLAT_DIM;
    const int MID = ModelConfig::MOE_INTERMEDIATE;

    w.mtp.loaded = true;
    w.mtp.pre_fc_norm_hidden_p1 = b.make_f32(static_cast<size_t>(HD), 1.0f, 0.05f, 11u);
    w.mtp.pre_fc_norm_embed_p1 = b.make_f32(static_cast<size_t>(D), 1.0f, 0.05f, 12u);
    setup_exl3(b, w.mtp.fc_hidden, D, D, 4, 13u);
    setup_exl3(b, w.mtp.fc_embedding, D, D, 4, 14u);

    LayerWeights& l0 = w.mtp.layer0;
    l0.is_qsa = true;
    QSAWeights& q = l0.qsa;
    setup_exl3(b, q.q_proj, D, ModelConfig::QSA_Q_OUT_DIM, 6, 21u);
    setup_exl3(b, q.k_proj, D, ModelConfig::QSA_KV_OUT_DIM, 6, 22u);
    setup_exl3(b, q.v_proj, D, ModelConfig::QSA_KV_OUT_DIM, 6, 23u);
    setup_exl3(b, q.o_proj, ModelConfig::QSA_O_IN_DIM, D, 6, 24u);
    setup_exl3(b, q.index_qk_proj, D, ModelConfig::QSA_IDX_OUT_DIM, 6, 25u);
    q.q_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_HEAD_DIM), 1.0f, 0.05f, 26u);
    q.k_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_HEAD_DIM), 1.0f, 0.05f, 27u);
    q.idx_q_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_IDX_HEAD_DIM), 1.0f, 0.05f, 28u);
    q.idx_k_norm_p1 = b.make_f32(static_cast<size_t>(ModelConfig::QSA_IDX_HEAD_DIM), 1.0f, 0.05f, 29u);

    l0.attn_hc = make_hc(b, true, 31u);
    l0.mlp_hc = make_hc(b, true, 41u);
    w.mtp.final_mixer = make_hc(b, false, 51u);

    MoEWeights& moe = l0.moe;
    moe.router_gate = b.alloc_typed<half>(static_cast<size_t>(ModelConfig::NUM_EXPERTS) * D, true);
    moe.shared_expert_gate = b.alloc_typed<half>(static_cast<size_t>(D), true);
    setup_exl3(b, moe.shared_gate, D, MID, 6, 61u);
    setup_exl3(b, moe.shared_up, D, MID, 6, 62u);
    setup_exl3(b, moe.shared_down, MID, D, 6, 63u);

    constexpr int kExperts = 8;
    const size_t expert_stride = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;
    moe.gate_trellis = b.make_u16(expert_stride * kExperts, 71u);
    moe.up_trellis = b.make_u16(expert_stride * kExperts, 72u);
    moe.down_trellis = b.make_u16(expert_stride * kExperts, 73u);
    moe.gate_suh = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 74u);
    moe.gate_svh = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 75u);
    moe.up_suh = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 76u);
    moe.up_svh = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 77u);
    moe.down_suh = b.make_half(static_cast<size_t>(kExperts) * MID, 0.25f, 78u);
    moe.down_svh = b.make_half(static_cast<size_t>(kExperts) * D, 0.25f, 79u);

    // Synthetic lm_head writes 256 logits into the full-vocab output buffer.
    setup_exl3(b, w.lm_head, D, 256, 6, 81u);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<float> read_f32(const float* d, size_t n) {
    std::vector<float> h(n);
    if (n != 0) HF_CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e30f;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30f;
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

int host_ring_phys_slot(int logical, int max_tokens, int sink, int len) {
    if (max_tokens <= 0) return 0;
    if (sink < 0 || len <= 0 || sink >= max_tokens) return logical % max_tokens;
    if (logical < sink) return logical;
    return sink + (logical - sink) % len;
}

void fill_cache_pattern(QsaPagedKvCache& kv, uint32_t salt, int ring_tag_base) {
    const int vram_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t kv_elems = static_cast<size_t>(kv.max_tokens) * 2 * 256;
    const size_t sc_elems = static_cast<size_t>(kv.max_tokens) * 2 * 8;
    const size_t idx_elems = static_cast<size_t>(vram_blocks) * 128;
    const unsigned kv_blocks = static_cast<unsigned>((kv_elems + 255) / 256);
    const unsigned sc_blocks = static_cast<unsigned>((sc_elems + 255) / 256);
    const unsigned idx_blocks = static_cast<unsigned>((idx_elems + 255) / 256);
    fill_i8_pattern_kernel<<<kv_blocks, 256>>>(kv.k_int8, kv_elems, salt);
    fill_i8_pattern_kernel<<<kv_blocks, 256>>>(kv.v_int8, kv_elems, salt + 1u);
    fill_half_scale_kernel<<<sc_blocks, 256>>>(kv.k_scale, sc_elems, salt + 2u);
    fill_half_scale_kernel<<<sc_blocks, 256>>>(kv.v_scale, sc_elems, salt + 3u);
    fill_half_pattern_kernel<<<idx_blocks, 256>>>(kv.idx_pool, idx_elems, 0.4f, salt + 4u);
    fill_half_pattern_kernel<<<2, 256>>>(kv.idx_raw, 4 * 128, 0.4f, salt + 5u);
    if (kv.ring_enabled() && ring_tag_base >= 0) {
        std::vector<int32_t> tags(static_cast<size_t>(kv.max_tokens), -1);
        for (int p = 0; p < kv.ring_sink && p < kv.max_tokens; ++p) tags[static_cast<size_t>(p)] = p;
        const int win_lo = std::max(kv.ring_sink, ring_tag_base + 1 - kv.ring_len);
        for (int t = win_lo; t <= ring_tag_base; ++t) {
            const int phys = host_ring_phys_slot(t, kv.max_tokens, kv.ring_sink, kv.ring_len);
            if (phys >= 0 && phys < kv.max_tokens) tags[static_cast<size_t>(phys)] = t;
        }
        HF_CUDA_CHECK(cudaMemcpy(kv.slot_logical_pos, tags.data(),
                                 tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    kv.seq_len = (ring_tag_base >= 0) ? ring_tag_base : 0;
    kv.ring_wrapped_flag = 0;
    kv.idx_reuse_base_pos = -1;
    kv.idx_reuse_num_blks = 0;
    if (kv.idx_reuse_cnt != nullptr) HF_CUDA_CHECK(cudaMemset(kv.idx_reuse_cnt, 0, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaDeviceSynchronize());
}

bool bytes_equal(const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    HF_CUDA_CHECK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    return std::memcmp(ha.data(), hb.data(), bytes) == 0;
}

bool kv_bit_exact(const QsaPagedKvCache& a, const QsaPagedKvCache& b) {
    if (a.max_tokens != b.max_tokens || a.num_pages != b.num_pages) return false;
    const size_t kv_bytes = static_cast<size_t>(a.max_tokens) * 2 * 256;
    const size_t sc_bytes = static_cast<size_t>(a.max_tokens) * 2 * 8 * sizeof(half);
    const int blocks = a.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t idx_bytes = static_cast<size_t>(blocks) * 128 * sizeof(half);
    const size_t raw_bytes = 4 * 128 * sizeof(half);
    bool ok = bytes_equal(a.k_int8, b.k_int8, kv_bytes) &&
              bytes_equal(a.v_int8, b.v_int8, kv_bytes) &&
              bytes_equal(a.k_scale, b.k_scale, sc_bytes) &&
              bytes_equal(a.v_scale, b.v_scale, sc_bytes) &&
              bytes_equal(a.idx_pool, b.idx_pool, idx_bytes) &&
              bytes_equal(a.idx_raw, b.idx_raw, raw_bytes);
    if (ok && a.ring_enabled() && b.ring_enabled()) {
        ok = bytes_equal(a.slot_logical_pos, b.slot_logical_pos,
                         static_cast<size_t>(a.max_tokens) * sizeof(int32_t));
    }
    return ok;
}

void fill_input_half(TestBuffers& b, half* d, size_t n, uint32_t salt) {
    fill_half_pattern_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(d, n, 0.2f, salt);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<int32_t> read_reuse_snapshot(const QsaPagedKvCache& kv, int* cnt_out) {
    std::vector<int32_t> blks(ModelConfig::QSA_IDX_TOPK_BLOCKS, 0);
    int32_t c = 0;
    HF_CUDA_CHECK(cudaMemcpy(blks.data(), kv.idx_reuse_top_blks,
                             blks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(&c, kv.idx_reuse_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (cnt_out != nullptr) *cnt_out = c;
    return blks;
}

void upload_reuse_snapshot(QsaPagedKvCache& kv, const std::vector<int32_t>& blks, int cnt, int base_pos) {
    std::vector<int32_t> full(ModelConfig::QSA_IDX_TOPK_BLOCKS, 0);
    for (int i = 0; i < cnt && i < ModelConfig::QSA_IDX_TOPK_BLOCKS; ++i) full[static_cast<size_t>(i)] = blks[static_cast<size_t>(i)];
    HF_CUDA_CHECK(cudaMemcpy(kv.idx_reuse_top_blks, full.data(),
                             full.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    int32_t c = cnt;
    HF_CUDA_CHECK(cudaMemcpy(kv.idx_reuse_cnt, &c, sizeof(int32_t), cudaMemcpyHostToDevice));
    kv.idx_reuse_base_pos = base_pos;
}

struct PatchedSel {
    std::vector<int32_t> blks;
    int cnt = 0;
};

PatchedSel mirror_patch(const std::vector<int32_t>& snap, int base_pos, int past_len,
                        int block_limit, int ring_max, int ring_sink, int ring_len) {
    constexpr int KMAX = ModelConfig::QSA_IDX_TOPK_BLOCKS;
    std::vector<int32_t> out(KMAX, 0);
    int n0 = static_cast<int>(snap.size());
    if (n0 < 0) n0 = 0;
    if (n0 > KMAX) n0 = KMAX;
    for (int i = 0; i < n0; ++i) out[static_cast<size_t>(i)] = snap[static_cast<size_t>(i)];
    int n = n0;
    int first_lb = base_pos >> 2;
    const int last_lb = ((past_len + 1) >> 2) - 1;
    if (first_lb < 0) first_lb = 0;
    if (last_lb - first_lb + 1 > KMAX) first_lb = last_lb - KMAX + 1;
    auto map_tail_blk = [&](int lb) -> int {
        int phys_blk = lb;
        if (ring_max > 0) {
            const int phys_pos = host_ring_phys_slot(lb * 4, ring_max, ring_sink, ring_len);
            phys_blk = phys_pos >> 2;
            const int ring_blks = ring_max >> 2;
            if (phys_blk < 0 || phys_blk >= ring_blks) return -1;
        }
        if (block_limit > 0 && phys_blk >= block_limit) return -1;
        return phys_blk;
    };
    int replace_pos = n0 - 1;
    for (int lb = first_lb; lb <= last_lb; ++lb) {
        const int phys_blk = map_tail_blk(lb);
        if (phys_blk < 0) continue;
        bool found = false;
        for (int i = 0; i < n; ++i) {
            if (out[static_cast<size_t>(i)] == phys_blk) {
                found = true;
                break;
            }
        }
        if (found) continue;
        if (n < KMAX) {
            out[static_cast<size_t>(n++)] = phys_blk;
        } else {
            while (replace_pos >= 0) {
                const int32_t cand = out[static_cast<size_t>(replace_pos)];
                bool is_tail = false;
                for (int pb = first_lb; pb <= last_lb; ++pb) {
                    if (cand == map_tail_blk(pb)) {
                        is_tail = true;
                        break;
                    }
                }
                if (!is_tail) break;
                --replace_pos;
            }
            if (replace_pos >= 0) {
                out[static_cast<size_t>(replace_pos--)] = phys_blk;
            }
        }
    }
    PatchedSel r;
    r.blks = std::move(out);
    r.cnt = n;
    return r;
}

bool contains_block(const std::vector<int32_t>& blks, int cnt, int32_t blk) {
    for (int i = 0; i < cnt; ++i) {
        if (blks[static_cast<size_t>(i)] == blk) return true;
    }
    return false;
}

bool unique_prefix(const std::vector<int32_t>& blks, int cnt) {
    for (int i = 0; i < cnt; ++i) {
        for (int j = i + 1; j < cnt; ++j) {
            if (blks[static_cast<size_t>(i)] == blks[static_cast<size_t>(j)]) return false;
        }
    }
    return true;
}

} // namespace

using namespace hf;

int main() {
    try {
        std::printf("== test_mtp_idx_reuse ==\n");
        Qwen4ModelWeights weights{};
        TestBuffers weights_bufs;
        setup_synthetic_mtp_weights(weights, weights_bufs);
        const QSAWeights& qsa = weights.mtp.layer0.qsa;

        cudaStream_t stream = nullptr;
        HF_CUDA_CHECK(cudaStreamCreate(&stream));
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");

        TestBuffers runtime_bufs;
        constexpr size_t kHidden = ModelConfig::HIDDEN_SIZE;
        half* d_x = runtime_bufs.alloc_typed<half>(kHidden, false);
        float* d_out = runtime_bufs.alloc_typed<float>(kHidden, true);
        void* scratch = runtime_bufs.alloc_bytes(192ULL << 20, false);

        auto run_qsa_step = [&](QsaPagedKvCache& kv, int past, int mode) {
            launch_qsa_forward(
                d_x, qsa, /*qsa_ord=*/0, kv, past, d_out, scratch, 1, stream,
                /*d_past_len=*/nullptr, /*force_sparse_graph=*/false, cublas,
                /*speculative_verify=*/false, /*photon=*/nullptr, /*tier2=*/nullptr,
                /*d_branch_b_idx=*/nullptr, /*batch_desc=*/nullptr,
                /*kv_base_offset=*/0, /*idx_raw_override=*/nullptr,
                /*hoist_wht_override=*/-1, /*kv_slot_id=*/0, mode);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            return read_f32(d_out, kHidden);
        };

        TestBuffers helper_bufs;
        int32_t* d_snap = helper_bufs.alloc_typed<int32_t>(512, true);
        int32_t* d_snap_cnt = helper_bufs.alloc_typed<int32_t>(1, true);
        int32_t* d_sel = helper_bufs.alloc_typed<int32_t>(512, true);
        int32_t* d_sel_cnt = helper_bufs.alloc_typed<int32_t>(1, true);

        auto run_patch_helper = [&](const std::vector<int32_t>& snap, int snap_cnt,
                                    int base_pos, int past_len, int block_limit,
                                    int ring_max, int ring_sink, int ring_len,
                                    std::vector<int32_t>& out_blks, int& out_cnt) {
            std::vector<int32_t> full(512, 0);
            for (int i = 0; i < snap_cnt && i < 512; ++i) full[static_cast<size_t>(i)] = snap[static_cast<size_t>(i)];
            HF_CUDA_CHECK(cudaMemcpy(d_snap, full.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemcpy(d_snap_cnt, &snap_cnt, sizeof(int32_t), cudaMemcpyHostToDevice));
            HF_CUDA_CHECK(cudaMemset(d_sel, 0, 512 * sizeof(int32_t)));
            HF_CUDA_CHECK(cudaMemset(d_sel_cnt, 0, sizeof(int32_t)));
            launch_qsa_idx_reuse_patch_tail_blocks(
                d_snap, d_snap_cnt, d_sel, d_sel_cnt,
                base_pos, past_len, block_limit, ring_max, ring_sink, ring_len, stream);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            out_blks.assign(512, 0);
            HF_CUDA_CHECK(cudaMemcpy(out_blks.data(), d_sel, 512 * sizeof(int32_t), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(&out_cnt, d_sel_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
        };

        // Arena for MTP KV caches (linear 4608-token + ring 16384-token caches).
        StaticGpuArena arena;
        arena.init(0, 160ULL << 20);

        // ------------------------------------------------------------------
        // 1. Below sparse threshold (pos=512): mode 0 vs mode 1 bit-exact
        // ------------------------------------------------------------------
        std::printf("-- 1. below sparse threshold pos=512 --\n");
        set_env("NEFON_MTP_RING", "0");
        QsaPagedKvCache lin_m0{}, lin_m1{}, lin_ref{};
        init_mtp_kv_cache(lin_m0, arena, 4608);
        init_mtp_kv_cache(lin_m1, arena, 4608);
        init_mtp_kv_cache(lin_ref, arena, 4608);
        fill_cache_pattern(lin_m0, 101u, -1);
        fill_cache_pattern(lin_m1, 101u, -1);
        lin_m0.seq_len = 512;
        lin_m1.seq_len = 512;
        fill_input_half(runtime_bufs, d_x, kHidden, 512u);
        const std::vector<float> out512_m0 = run_qsa_step(lin_m0, 512, 0);
        const std::vector<float> out512_m1 = run_qsa_step(lin_m1, 512, 1);
        check(max_abs_diff(out512_m0, out512_m1) == 0.0f,
              "pos=512 mode=0 vs mode=1 output bit-exact");
        check(kv_bit_exact(lin_m0, lin_m1), "pos=512 mode=0 vs mode=1 KV bit-exact");
        check(lin_m0.idx_reuse_base_pos == -1 && lin_m1.idx_reuse_base_pos == -1,
              "pos=512 below threshold leaves indexer snapshot untouched");

        fill_cache_pattern(lin_ref, 101u, -1);
        lin_ref.seq_len = 512;
        const std::vector<float> out512_ref = run_qsa_step(lin_ref, 512, 1);
        check(max_abs_diff(out512_m0, out512_ref) == 0.0f,
              "pos=512 reference cache mode=1 matches mode=0");
        fill_cache_pattern(lin_ref, 101u, -1);
        lin_ref.seq_len = 512;
        const std::vector<float> out512_nosnap = run_qsa_step(lin_ref, 512, 2);
        check(max_abs_diff(out512_m0, out512_nosnap) == 0.0f,
              "pos=512 mode=2 without snapshot falls back to exact normal path");
        fill_cache_pattern(lin_ref, 101u, -1);
        lin_ref.seq_len = 512;
        int32_t* saved_top = lin_ref.idx_reuse_top_blks;
        int32_t* saved_cnt = lin_ref.idx_reuse_cnt;
        lin_ref.idx_reuse_top_blks = nullptr;
        lin_ref.idx_reuse_cnt = nullptr;
        const std::vector<float> out512_null = run_qsa_step(lin_ref, 512, 1);
        check(max_abs_diff(out512_m0, out512_null) == 0.0f,
              "null reuse pointers mode=1 falls back to exact normal path");
        lin_ref.idx_reuse_top_blks = saved_top;
        lin_ref.idx_reuse_cnt = saved_cnt;
        // ------------------------------------------------------------------
        // 2. Sparse idempotence (pos=3072): mode 0 vs step-0 snapshot mode 1
        // ------------------------------------------------------------------
        std::printf("-- 2. sparse step-0 pos=3072 --\n");
        fill_cache_pattern(lin_m0, 111u, -1);
        fill_cache_pattern(lin_m1, 111u, -1);
        lin_m0.seq_len = 3072;
        lin_m1.seq_len = 3072;
        fill_input_half(runtime_bufs, d_x, kHidden, 3072u);
        const std::vector<float> out3072_m0 = run_qsa_step(lin_m0, 3072, 0);
        const std::vector<float> out3072_m1 = run_qsa_step(lin_m1, 3072, 1);
        check(max_abs_diff(out3072_m0, out3072_m1) == 0.0f,
              "pos=3072 mode=0 vs mode=1 bit-exact");
        check(kv_bit_exact(lin_m0, lin_m1), "pos=3072 mode=0 vs mode=1 KV bit-exact");
        check(lin_m1.idx_reuse_base_pos == 3072 && lin_m0.idx_reuse_base_pos == -1,
              "pos=3072 mode=1 records base_pos, mode=0 leaves -1");
        {
            int cnt0 = 0;
            (void)read_reuse_snapshot(lin_m0, &cnt0);
            check(cnt0 == 0, "mode=0 leaves idx_reuse_cnt untouched (fallback baseline)");
        }
        int cnt3072 = 0;
        (void)read_reuse_snapshot(lin_m1, &cnt3072);
        {
            fill_cache_pattern(lin_ref, 111u, -1);
            lin_ref.seq_len = 3072;
            int32_t* saved_top = lin_ref.idx_reuse_top_blks;
            int32_t* saved_cnt = lin_ref.idx_reuse_cnt;
            lin_ref.idx_reuse_top_blks = nullptr;
            lin_ref.idx_reuse_cnt = nullptr;
            const std::vector<float> out_null = run_qsa_step(lin_ref, 3072, 1);
            check(max_abs_diff(out3072_m0, out_null) == 0.0f,
                  "sparse mode=1 with null reuse buffers runs exact normal path");
            lin_ref.idx_reuse_top_blks = saved_top;
            lin_ref.idx_reuse_cnt = saved_cnt;
        }
        check(cnt3072 == ModelConfig::QSA_IDX_TOPK_BLOCKS, "pos=3072 snapshot captures 512 blocks");

        // ------------------------------------------------------------------
        // 3. Sparse boundary crossing 4095 -> 4096 -> 4100
        // ------------------------------------------------------------------
        std::printf("-- 3. sparse boundary crossing 4095 -> 4096 -> 4100 --\n");
        fill_cache_pattern(lin_m0, 121u, -1);
        fill_cache_pattern(lin_m1, 121u, -1);
        fill_cache_pattern(lin_ref, 121u, -1);
        lin_m0.seq_len = 4095;
        lin_m1.seq_len = 4095;
        lin_ref.seq_len = 4095;
        fill_input_half(runtime_bufs, d_x, kHidden, 4095u);
        const std::vector<float> out4095_m0 = run_qsa_step(lin_m0, 4095, 0);
        const std::vector<float> out4095_m1 = run_qsa_step(lin_m1, 4095, 1);
        const std::vector<float> out4095_ref = run_qsa_step(lin_ref, 4095, 1);
        check(max_abs_diff(out4095_m0, out4095_m1) == 0.0f,
              "pos=4095 step-0 mode=0 vs mode=1 bit-exact");
        check(max_abs_diff(out4095_m1, out4095_ref) == 0.0f,
              "pos=4095 mode=1 reference cache bit-exact");
        check(kv_bit_exact(lin_m0, lin_m1), "pos=4095 mode=0 vs mode=1 KV bit-exact");
        check(lin_m1.idx_reuse_base_pos == 4095 && lin_m0.idx_reuse_base_pos == -1,
              "pos=4095 mode=1 records base_pos, mode=0 leaves -1");

        int snap_cnt = 0;
        const std::vector<int32_t> snap_blks = read_reuse_snapshot(lin_m1, &snap_cnt);
        check(snap_cnt == ModelConfig::QSA_IDX_TOPK_BLOCKS, "pos=4095 snapshot count is 512");
        const std::vector<int32_t> snap_vec(snap_blks.begin(), snap_blks.begin() + snap_cnt);

        const int cross_pos[2] = {4096, 4100};
        for (int ci = 0; ci < 2; ++ci) {
            const int past = cross_pos[ci];
            const PatchedSel expected = mirror_patch(
                snap_vec, 4095, past, (past + 1) >> 2, 0, -1, 0);
            check(contains_block(expected.blks, expected.cnt, 1023),
                  "past=" + std::to_string(past) + " expected selection includes base block 1023");
            if (past >= 4100) {
                check(contains_block(expected.blks, expected.cnt, 1024),
                      "past=4100 expected selection includes newly completed block 1024");
            }
            upload_reuse_snapshot(lin_ref, expected.blks, expected.cnt, past);

            fill_input_half(runtime_bufs, d_x, kHidden, static_cast<uint32_t>(past) + 7u);
            const std::vector<float> out_reuse = run_qsa_step(lin_m1, past, 2);
            const std::vector<float> out_ref = run_qsa_step(lin_ref, past, 2);
            const float diff = max_abs_diff(out_reuse, out_ref);
            check(all_finite(out_reuse) && diff < 1e-4f,
                  "past=" + std::to_string(past) + " mode=2 matches patched-selection reference (max_abs_diff=" +
                  std::to_string(diff) + ")");
            check(kv_bit_exact(lin_m1, lin_ref),
                  "past=" + std::to_string(past) + " mode=2 KV update bit-exact vs reference");
            check(lin_m1.idx_reuse_base_pos == 4095,
                  "past=" + std::to_string(past) + " mode=2 keeps step-0 snapshot base_pos");
        }

        // Direct helper boundary checks (4095 -> 4096/4099/4100).
        {
            std::vector<int32_t> h_blks;
            int h_cnt = 0;
            run_patch_helper(snap_vec, snap_cnt, 4095, 4096, (4096 + 1) >> 2, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 512 && contains_block(h_blks, h_cnt, 1023) && unique_prefix(h_blks, h_cnt),
                  "patch helper past=4096 contains block 1023 (512 unique)");
            run_patch_helper(snap_vec, snap_cnt, 4095, 4099, (4099 + 1) >> 2, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 512 && contains_block(h_blks, h_cnt, 1023) &&
                  contains_block(h_blks, h_cnt, 1024) && unique_prefix(h_blks, h_cnt),
                  "patch helper past=4099 contains block 1024 at completion");
            run_patch_helper(snap_vec, snap_cnt, 4095, 4100, (4100 + 1) >> 2, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 512 && contains_block(h_blks, h_cnt, 1023) &&
                  contains_block(h_blks, h_cnt, 1024) && unique_prefix(h_blks, h_cnt),
                  "patch helper past=4100 contains blocks 1023 and 1024");
        }

        // ------------------------------------------------------------------
        // 4. Ring-wrapped sparse regime (pos=16386)
        // ------------------------------------------------------------------
        std::printf("-- 4. ring-wrapped sparse pos=16386 --\n");
        set_env("NEFON_MTP_RING", "1");
        set_env("NEFON_MTP_SINK", "128");
        QsaPagedKvCache ring_m0{}, ring_m1{}, ring_ref{};
        init_mtp_kv_cache(ring_m0, arena, 16384);
        init_mtp_kv_cache(ring_m1, arena, 16384);
        init_mtp_kv_cache(ring_ref, arena, 16384);
        check(ring_m1.ring_enabled() && ring_m1.ring_sink == 128 && ring_m1.ring_len == 16256,
              "ring MTP cache initialized with sink=128/ring_len=16256");
        fill_cache_pattern(ring_m0, 131u, 16386);
        fill_cache_pattern(ring_m1, 131u, 16386);
        fill_cache_pattern(ring_ref, 131u, 16386);
        ring_m0.seq_len = 16386;
        ring_m1.seq_len = 16386;
        ring_ref.seq_len = 16386;
        fill_input_half(runtime_bufs, d_x, kHidden, 16386u);
        const std::vector<float> out16386_m0 = run_qsa_step(ring_m0, 16386, 0);
        const std::vector<float> out16386_m1 = run_qsa_step(ring_m1, 16386, 1);
        const std::vector<float> out16386_ref = run_qsa_step(ring_ref, 16386, 1);
        check(max_abs_diff(out16386_m0, out16386_m1) == 0.0f,
              "pos=16386 ring mode=0 vs mode=1 bit-exact");
        check(max_abs_diff(out16386_m1, out16386_ref) == 0.0f,
              "pos=16386 ring mode=1 reference cache bit-exact");
        check(kv_bit_exact(ring_m0, ring_m1), "pos=16386 ring mode=0 vs mode=1 KV/tags bit-exact");
        check(ring_m0.ring_wrapped_flag != 0 && ring_m1.ring_wrapped_flag != 0,
              "pos=16386 latches ring_wrapped_flag");
        check(ring_m1.idx_reuse_base_pos == 16386 && ring_m0.idx_reuse_base_pos == -1,
              "pos=16386 ring mode=1 records base_pos, mode=0 leaves -1");

        int ring_snap_cnt = 0;
        const std::vector<int32_t> ring_snap = read_reuse_snapshot(ring_m1, &ring_snap_cnt);
        check(ring_snap_cnt == ModelConfig::QSA_IDX_TOPK_BLOCKS, "ring snapshot count is 512");
        const std::vector<int32_t> ring_snap_vec(ring_snap.begin(), ring_snap.begin() + ring_snap_cnt);
        const int ring_past[2] = {16387, 16388};
        const int expected_boundary_phys = host_ring_phys_slot(16384, 16384, 128, 16256) >> 2; // 32
        for (int ci = 0; ci < 2; ++ci) {
            const int past = ring_past[ci];
            const PatchedSel expected = mirror_patch(
                ring_snap_vec, 16386, past, ring_m1.num_pages * QsaPagedKvCache::BLOCKS_PAGE,
                16384, 128, 16256);
            check(contains_block(expected.blks, expected.cnt, expected_boundary_phys) && expected.cnt == 512,
                  "ring past=" + std::to_string(past) + " expected includes physical block " +
                  std::to_string(expected_boundary_phys));
            upload_reuse_snapshot(ring_ref, expected.blks, expected.cnt, past);

            fill_input_half(runtime_bufs, d_x, kHidden, static_cast<uint32_t>(past) + 13u);
            const std::vector<float> out_reuse = run_qsa_step(ring_m1, past, 2);
            const std::vector<float> out_ref = run_qsa_step(ring_ref, past, 2);
            const float diff = max_abs_diff(out_reuse, out_ref);
            check(all_finite(out_reuse) && diff < 1e-4f,
                  "ring past=" + std::to_string(past) + " mode=2 matches patched-selection reference (max_abs_diff=" +
                  std::to_string(diff) + ")");
            check(kv_bit_exact(ring_m1, ring_ref),
                  "ring past=" + std::to_string(past) + " mode=2 KV/tags bit-exact vs reference");
        }
        {
            std::vector<int32_t> h_blks;
            int h_cnt = 0;
            run_patch_helper(ring_snap_vec, ring_snap_cnt, 16386, 16387,
                             ring_m1.num_pages * QsaPagedKvCache::BLOCKS_PAGE,
                             16384, 128, 16256, h_blks, h_cnt);
            check(h_cnt == 512 && contains_block(h_blks, h_cnt, expected_boundary_phys) &&
                  unique_prefix(h_blks, h_cnt),
                  "ring patch helper maps completed logical block 4096 -> physical block 32");
        }

        // ------------------------------------------------------------------
        // 5. Zero / duplicate / 512-slot cap guards
        // ------------------------------------------------------------------
        std::printf("-- 5. patch helper zero/duplicate/cap guards --\n");
        {
            std::vector<int32_t> zero_snap;
            std::vector<int32_t> h_blks;
            int h_cnt = 0;
            run_patch_helper(zero_snap, 0, 0, 3, 1024, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 1 && h_blks[0] == 0 && contains_block(h_blks, h_cnt, 0),
                  "zero snapshot + logical block 0 is kept as a valid block id");
            run_patch_helper(zero_snap, 0, -4, 3, 1024, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 1 && h_blks[0] == 0, "negative base_pos clamps to logical block 0");

            std::vector<int32_t> dup_snap = {5};
            run_patch_helper(dup_snap, 1, 20, 23, 1024, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 1 && h_blks[0] == 5, "duplicate new block is not appended twice");
            std::vector<int32_t> dup_snap2 = {7, 5};
            run_patch_helper(dup_snap2, 2, 20, 23, 1024, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 2 && h_blks[0] == 7 && h_blks[1] == 5,
                  "existing block in snapshot is deduped without reordering");

            std::vector<int32_t> full_snap(512);
            for (int i = 0; i < 512; ++i) full_snap[static_cast<size_t>(i)] = i;
            run_patch_helper(full_snap, 512, 2400, 2403, 1024, 0, -1, 0, h_blks, h_cnt);
            check(h_cnt == 512 && contains_block(h_blks, h_cnt, 600) && unique_prefix(h_blks, h_cnt),
                  "512-slot cap evicts trailing snapshot slot for new block 600");
        }

        // Cached env fallbacks to exact baseline.
        set_env("NEFON_MTP_IDX_REUSE", "0");
        check(!mtp_idx_reuse_enabled(), "NEFON_MTP_IDX_REUSE=0 disables reuse");

        (void)cublasDestroy(cublas);
        (void)cudaStreamDestroy(stream);
        std::printf("%s: pass=%d fail=%d\n",
                    g_fail == 0 ? "ALL MTP IDX REUSE TESTS PASSED" : "MTP IDX REUSE TESTS FAILED",
                    g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("[FAIL] exception: %s\n", e.what());
        return 1;
    }
}
