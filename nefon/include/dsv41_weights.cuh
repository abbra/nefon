#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "arena_allocator.cuh"
#include "dsv41_config.hpp"
#include "model_weights.cuh"
#include "safetensors_loader.hpp"

namespace hf {
namespace dsv41 {

inline constexpr int dsv41_bits_from_last_dim(int64_t last_dim) {
    return (last_dim % 16 == 0) ? static_cast<int>(last_dim / 16) : static_cast<int>(5 * (last_dim / 8));
}
inline constexpr size_t dsv41_trellis_u16_per_tile(int bits) {
    return (bits == 15 || bits == 25 || bits == 35) ? static_cast<size_t>(8 * (bits / 5)) : static_cast<size_t>(16 * bits);
}

// Byte layout of a single packed routed/MTP expert stored contiguously in VRAM or pinned Host RAM.
// Enables single-DMA H2D streaming of (w1, w3, w2) trellis + suh + svh into any GPU slot.
struct Dsv41ExpertBlobLayout {
    int in_features = 0;
    int inter_features = 0;
    int bits_w1 = 3;
    int bits_w3 = 3;
    int bits_w2 = 3;

    size_t w1_tr_bytes = 0, w3_tr_bytes = 0, w2_tr_bytes = 0;
    size_t suh_in_bytes = 0, svh_inter_bytes = 0; // w1/w3: in -> inter
    size_t suh_inter_bytes = 0, svh_out_bytes = 0; // w2: inter -> in

    size_t off_w1_tr = 0, off_w3_tr = 0, off_w2_tr = 0;
    size_t off_w1_suh = 0, off_w1_svh = 0;
    size_t off_w3_suh = 0, off_w3_svh = 0;
    size_t off_w2_suh = 0, off_w2_svh = 0;
    size_t total_bytes = 0;

    static Dsv41ExpertBlobLayout make(int hidden, int inter, int bw1, int bw3, int bw2) {
        Dsv41ExpertBlobLayout l;
        l.in_features = hidden;
        l.inter_features = inter;
        l.bits_w1 = bw1;
        l.bits_w3 = bw3;
        l.bits_w2 = bw2;
        const size_t kt_in = static_cast<size_t>(hidden / 16);
        const size_t kt_inter = static_cast<size_t>(inter / 16);
        l.w1_tr_bytes = kt_in * kt_inter * dsv41_trellis_u16_per_tile(bw1) * sizeof(uint16_t);
        l.w3_tr_bytes = kt_in * kt_inter * dsv41_trellis_u16_per_tile(bw3) * sizeof(uint16_t);
        l.w2_tr_bytes = kt_inter * kt_in * dsv41_trellis_u16_per_tile(bw2) * sizeof(uint16_t);
        l.suh_in_bytes = static_cast<size_t>(hidden) * sizeof(half);
        l.svh_inter_bytes = static_cast<size_t>(inter) * sizeof(half);
        l.suh_inter_bytes = static_cast<size_t>(inter) * sizeof(half);
        l.svh_out_bytes = static_cast<size_t>(hidden) * sizeof(half);

        size_t cur = 0;
        auto place = [&](size_t bytes) -> size_t {
            cur = align_up(cur, 256);
            size_t off = cur;
            cur += bytes;
            return off;
        };
        l.off_w1_tr = place(l.w1_tr_bytes);
        l.off_w3_tr = place(l.w3_tr_bytes);
        l.off_w2_tr = place(l.w2_tr_bytes);
        l.off_w1_suh = place(l.suh_in_bytes);
        l.off_w1_svh = place(l.svh_inter_bytes);
        l.off_w3_suh = place(l.suh_in_bytes);
        l.off_w3_svh = place(l.svh_inter_bytes);
        l.off_w2_suh = place(l.suh_inter_bytes);
        l.off_w2_svh = place(l.svh_out_bytes);
        l.total_bytes = align_up(cur, 256);
        return l;
    }

    inline void build_views(const uint8_t* base, Exl3Linear& w1, Exl3Linear& w3, Exl3Linear& w2) const {
        w1.trellis = reinterpret_cast<const uint16_t*>(base + off_w1_tr);
        w1.suh     = reinterpret_cast<const half*>(base + off_w1_suh);
        w1.svh     = reinterpret_cast<const half*>(base + off_w1_svh);
        w1.in_features = in_features;
        w1.out_features = inter_features;
        w1.bits = bits_w1;

        w3.trellis = reinterpret_cast<const uint16_t*>(base + off_w3_tr);
        w3.suh     = reinterpret_cast<const half*>(base + off_w3_suh);
        w3.svh     = reinterpret_cast<const half*>(base + off_w3_svh);
        w3.in_features = in_features;
        w3.out_features = inter_features;
        w3.bits = bits_w3;

        w2.trellis = reinterpret_cast<const uint16_t*>(base + off_w2_tr);
        w2.suh     = reinterpret_cast<const half*>(base + off_w2_suh);
        w2.svh     = reinterpret_cast<const half*>(base + off_w2_svh);
        w2.in_features = inter_features;
        w2.out_features = in_features;
        w2.bits = bits_w2;
    }
};

struct Dsv41CompressorWeights {
    bool present = false;
    int ratio = 0;                 // 0 (none), 1 (layer 20), 2 (layers 2, 8, 14)
    const float* ape = nullptr;    // [max(1,ratio), 512] F32
    const float* norm = nullptr;   // [512] F32
    const half*  wkv = nullptr;    // [512, 5120] F16
    const half*  wgate = nullptr;  // [512, 5120] F16 (nullptr when ratio == 1)
};

struct Dsv41IndexerWeights {
    bool present = false;
    bool owns_kv = false;          // true on kv_source_layer_ids [2, 8, 14, 20]
    Exl3Linear wq_b;               // 1280 -> 4096 (6 bpw)
    const half* weights_proj = nullptr; // [32, 5120] F16
    const float* k_norm = nullptr;      // [128] F32 (only if owns_kv)
    const half*  wk = nullptr;          // [128, 512] F16 (only if owns_kv)
};

struct Dsv41EngramLayerWeights {
    bool present = false;
    int engram_idx = -1;           // 0 for L1, 1 for L14
    const float* qk_prod = nullptr;// [4, 5120] F32 = q_weight * k_weight precomputed
    const half*  wkv = nullptr;    // [25600, 6144] F16
};

struct Dsv41DenseLayerWeights {
    int layer_id = -1;
    int gpu_idx = 0;               // index into Dsv41Weights::gpus()
    int device_id = 0;             // CUDA device id

    const float* attn_norm = nullptr; // [5120] F32
    const float* ffn_norm = nullptr;  // [5120] F32

    const float* hc_attn_base = nullptr;  // [24] F32
    const float* hc_attn_fn = nullptr;    // [24, 20480] F32
    const float* hc_attn_scale = nullptr; // [3] F32
    const float* hc_ffn_base = nullptr;   // [24] F32
    const float* hc_ffn_fn = nullptr;     // [24, 20480] F32
    const float* hc_ffn_scale = nullptr;  // [3] F32

    const float* attn_sink = nullptr;     // [64] F32
    const float* q_norm = nullptr;        // [1280] F32
    const float* kv_norm = nullptr;       // [512] F32
    Exl3Linear wq_a;                      // 5120 -> 1280
    Exl3Linear wq_b;                      // 1280 -> 32768 (64 * 512)
    Exl3Linear wkv;                       // 5120 -> 512
    Exl3Linear wo_a[8];                   // 8 slices: 4096 -> 1024
    Exl3Linear wo_b;                      // 8192 -> 5120

    Dsv41CompressorWeights compressor;
    Dsv41IndexerWeights indexer;
    Dsv41EngramLayerWeights engram;

    // MoE Router + Shared Experts
    const half*  gate_weight = nullptr;   // [n_routed, 5120] F16
    const float* gate_bias = nullptr;     // [n_routed] F32
    const float* gate_bias_vl = nullptr;  // [n_routed] F32 (optional vision router bias)
    Exl3Linear shared_w1;                 // 5120 -> 2304
    Exl3Linear shared_w3;                 // 5120 -> 2304
    Exl3Linear shared_w2;                 // 2304 -> 5120

    // Optional MTP head/projection weights (main_norm/proj on mtp.0; norm/conf/markov on mtp.2)
    const float* main_norm = nullptr;             // [5120] F32
    Exl3Linear main_proj;                         // 15360 -> 5120
    const float* mtp_norm = nullptr;              // [5120] F32
    const half*  confidence_proj = nullptr;       // [1, 5376] F16
    const __nv_bfloat16* markov_w1 = nullptr;     // [129280, 256] BF16
    const half*  markov_w2 = nullptr;             // [129280, 256] F16

    // Routed experts placement (dense pointers for fast lookup)
    int num_experts = 0;
    Dsv41ExpertBlobLayout expert_layout;
    std::vector<const uint8_t*> expert_vram_ptrs; // [num_experts], nullptr if not resident in VRAM
    std::vector<const uint8_t*> expert_host_ptrs; // [num_experts], nullptr if 100% resident in VRAM
    mutable std::vector<uint32_t> expert_hits;    // [num_experts] routing frequency counters
};

// Bounded Clock row cache for Engram F8_E4M3 codes (256 B) + F8_E8M0 scales (8 B).
class Dsv41EngramRowCache {
public:
    static constexpr size_t kCodeBytes = 256;
    static constexpr size_t kScaleBytes = 8;
    static constexpr size_t kRowBytes = kCodeBytes + kScaleBytes;

    void init(size_t capacity_rows);
    const uint8_t* find(uint64_t key);
    uint8_t* put(uint64_t key);
    size_t size() const { return keys_.size(); }
    size_t capacity() const { return cap_; }

private:
    static constexpr uint32_t kBlockRows = 4096;
    uint8_t* slot_ptr(uint32_t slot) {
        return blocks_[slot / kBlockRows].get() + static_cast<size_t>(slot % kBlockRows) * kRowBytes;
    }
    size_t cap_ = 0;
    uint32_t hand_ = 0;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
};

struct Dsv41EngramBatch {
    int layer_idx = 0; // 0 (L1) or 1 (L14)
    int n_rows = 0;
    uint8_t* dst_codes = nullptr;  // [n_rows * 256] caller buffer
    uint8_t* dst_scales = nullptr; // [n_rows * 8] caller buffer

    struct Task {
        int dst_idx = 0;
        int64_t row_id = 0;
        uint64_t key = 0;
    };
    std::vector<Task> misses;
    std::vector<std::pair<int, int>> dups; // (dst_idx, src_idx inside batch)
    std::atomic<int> next_miss{0};
    int chunk_size = 128;
    std::atomic<int> remaining{0};
    std::mutex mu;
    std::condition_variable cv;
};

// Multi-threaded asynchronous io_uring / POSIX pread() reader + 16-way sharded clock cache for Engram F8 tables.
class Dsv41EngramReader {
public:
    static constexpr int kCacheShards = 16;

    Dsv41EngramReader() = default;
    ~Dsv41EngramReader();

    Dsv41EngramReader(const Dsv41EngramReader&) = delete;
    Dsv41EngramReader& operator=(const Dsv41EngramReader&) = delete;

    void open(const std::string& model_dir, const Dsv41Config& cfg,
              int io_threads = 8, size_t cache_rows = 2097152);
    void close();

    // Asynchronous batch lookup (fills cache hits synchronously, queues disk misses).
    std::shared_ptr<Dsv41EngramBatch> submit_rows(
        int engram_idx, const int64_t* row_ids, int n_rows,
        uint8_t* dst_codes, uint8_t* dst_scales);

    void wait_batch(const std::shared_ptr<Dsv41EngramBatch>& batch);

    bool is_open() const { return open_; }
    bool uses_io_uring() const { return io_uring_active_.load(std::memory_order_relaxed); }
    size_t cache_rows() const { return cache_total_cap_; }
    int64_t num_embeddings(int engram_idx) const {
        return (engram_idx >= 0 && engram_idx < 2) ? layer_files_[engram_idx].num_rows : 0;
    }

private:
    struct LayerFileMeta {
        std::string path;
        size_t codes_offset = 0;
        size_t scales_offset = 0;
        int64_t num_rows = 0;
    };

    static inline uint32_t shard_of(uint64_t key) noexcept {
        uint64_t x = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<uint32_t>(x & static_cast<uint64_t>(kCacheShards - 1));
    }

    static void parse_safetensors_engram_file(
        const std::string& path, int layer_id, LayerFileMeta& out);
    void worker_loop(int worker_id);

    bool open_ = false;
    bool io_uring_want_ = true;
    bool sort_misses_ = true;
    int chunk_max_ = 128;
    std::atomic<bool> io_uring_active_{false};
    std::atomic<int> ready_workers_{0};
    LayerFileMeta layer_files_[2];
    std::vector<uint8_t> scales_ram_[2];
    size_t cache_total_cap_ = 0;
    Dsv41EngramRowCache cache_shards_[kCacheShards];
    std::mutex cache_mu_[kCacheShards];

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<Dsv41EngramBatch>> queue_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

struct Dsv41LoadOptions {
    std::vector<int> gpus = {0, 1, 2, 3}; // Empty = single GPU 0; default 4x RTX 3090
    size_t vram_reserve_bytes = 2560ULL << 20; // Reserve ~2.5 GiB per GPU for KV/activations/scratch
    double vram_experts_frac = 1.0;       // Scale VRAM expert allocation (for tests)
    bool pin_cold_experts = true;         // Pin cold experts in Host RAM for full-speed PCIe DMA
    bool load_routed_experts = true;      // False = dense-only fast load
    bool load_mtp = true;
    bool load_engram = true;
    int engram_io_threads = 24;
    size_t engram_cache_rows = 16777216;  // ~4.4 GB bounded clock row cache
    int max_layers = -1;                  // -1 = all layers
    bool enable_tp = false;               // 4-GPU Tensor Parallelism ([5,5,4,4]/[4,4,5,5]x128 alternating)
    std::vector<float> layer_vram_weights; // optional per-layer Zipf VRAM weight (size num_layers)
    bool verbose = true;
};

class Dsv41Weights {
public:
    Dsv41Weights() = default;
    ~Dsv41Weights();

    Dsv41Weights(const Dsv41Weights&) = delete;
    Dsv41Weights& operator=(const Dsv41Weights&) = delete;

    void load(const std::string& model_dir, const Dsv41LoadOptions& opts = {});
    void release();

    const Dsv41Config& config() const { return cfg_; }
    const std::vector<int>& gpus() const { return gpus_; }
    int num_gpus() const { return static_cast<int>(gpus_.size()); }
    int layer_to_gpu_idx(int layer_id) const { return layer_gpu_idx_[layer_id]; }
    int layer_to_device(int layer_id) const { return gpus_[layer_gpu_idx_[layer_id]]; }

    static constexpr int kTpRanks = 4;
    // Parse NEFON_DSV41_TP4_SHARDS: "a,b,c,d" (all layers) or "a,b,c,d;e,f,g,h" (even;odd layers).
    // Each row must have 4 positive integers summing to 18 (18 * 128 = 2304).
    static inline bool parse_tp_inter_shards(const char* spec, int out8[8]) {
        if (!spec || !spec[0]) return false;
        int vals[8] = {};
        int n = 0;
        const char* p = spec;
        bool saw_semi = false;
        while (*p && n < 8) {
            while (*p == ' ' || *p == '\t') ++p;
            if (!*p) break;
            if (*p < '0' || *p > '9') return false;
            int v = 0;
            while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
            vals[n++] = v;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == ',') { ++p; }
            else if (*p == ';') {
                if (n != 4 || saw_semi) return false;
                saw_semi = true;
                ++p;
            } else if (*p != '\0') {
                return false;
            }
        }
        if (n == 4 && !saw_semi) {
            for (int r = 0; r < 4; ++r) vals[4 + r] = vals[r];
            n = 8;
        }
        if (n != 8) return false;
        for (int row = 0; row < 2; ++row) {
            int s = 0;
            for (int r = 0; r < 4; ++r) {
                if (vals[row * 4 + r] < 1) return false;
                s += vals[row * 4 + r];
            }
            if (s != 18) return false;
        }
        for (int i = 0; i < 8; ++i) out8[i] = vals[i];
        return true;
    }
    static inline const int* tp_inter_tiles_table() {
        static const struct Table {
            int t[8];
            Table() {
                // Default: alternating [5,5,4,4] (even) / [4,4,5,5] (odd) -> exact 25.00% VRAM/GPU
                int def[8] = {5, 5, 4, 4, 4, 4, 5, 5};
                for (int i = 0; i < 8; ++i) t[i] = def[i];
                if (const char* env = std::getenv("NEFON_DSV41_TP4_SHARDS"); env && env[0] != '\0') {
                    int parsed[8] = {};
                    if (parse_tp_inter_shards(env, parsed)) {
                        for (int i = 0; i < 8; ++i) t[i] = parsed[i];
                        std::fprintf(stderr,
                            "[Dsv41Weights TP=4] Custom NEFON_DSV41_TP4_SHARDS: even=[%d,%d,%d,%d] odd=[%d,%d,%d,%d]\n",
                            t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
                    } else {
                        std::fprintf(stderr,
                            "[Dsv41Weights TP=4] WARNING: ignoring invalid NEFON_DSV41_TP4_SHARDS='%s' (expected 4 or 4;4 positive ints summing to 18)\n",
                            env);
                    }
                }
            }
        } tbl;
        return tbl.t;
    }
    static inline int tp_inter_tiles(int layer_id, int rank) {
        return tp_inter_tiles_table()[((layer_id & 1) << 2) + rank];
    }
    static inline int tp_inter_size(int layer_id, int rank) { return tp_inter_tiles(layer_id, rank) * 128; }
    static inline int tp_inter_offset(int layer_id, int rank) {
        int off = 0;
        for (int r = 0; r < rank; ++r) off += tp_inter_size(layer_id, r);
        return off;
    }
    // Parse NEFON_DSV41_TP4_ATTN_SHARDS: "a,b,c,d" (4 positive ints summing to 8 o_groups = 64 heads).
    static inline bool parse_tp_attn_shards(const char* spec, int out4[4]) {
        if (!spec || !spec[0]) return false;
        int vals[4] = {};
        int n = 0;
        const char* p = spec;
        while (*p && n < 4) {
            while (*p == ' ' || *p == '\t') ++p;
            if (!*p) break;
            if (*p < '0' || *p > '9') return false;
            int v = 0;
            while (*p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
            vals[n++] = v;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == ',') { ++p; }
            else if (*p != '\0') return false;
        }
        if (n != 4 || *p != '\0') return false;
        int s = 0;
        for (int r = 0; r < 4; ++r) {
            if (vals[r] < 1) return false;
            s += vals[r];
        }
        if (s != 8) return false;
        for (int r = 0; r < 4; ++r) out4[r] = vals[r];
        return true;
    }
    static inline const int* tp_attn_og_table() {
        static const struct Table {
            int t[4];
            Table() {
                t[0] = t[1] = t[2] = t[3] = 2;
                if (const char* env = std::getenv("NEFON_DSV41_TP4_ATTN_SHARDS"); env && env[0] != '\0') {
                    int parsed[4] = {};
                    if (parse_tp_attn_shards(env, parsed)) {
                        for (int r = 0; r < 4; ++r) t[r] = parsed[r];
                        std::fprintf(stderr,
                            "[Dsv41Weights TP=4] Custom NEFON_DSV41_TP4_ATTN_SHARDS: o_groups=[%d,%d,%d,%d] (heads=[%d,%d,%d,%d])\n",
                            t[0], t[1], t[2], t[3], t[0] * 8, t[1] * 8, t[2] * 8, t[3] * 8);
                    } else {
                        std::fprintf(stderr,
                            "[Dsv41Weights TP=4] WARNING: ignoring invalid NEFON_DSV41_TP4_ATTN_SHARDS='%s' (expected 4 positive ints summing to 8)\n",
                            env);
                    }
                }
            }
        } tbl;
        return tbl.t;
    }
    static inline int tp_og_size(int rank) { return tp_attn_og_table()[rank]; }
    static inline int tp_og_offset(int rank) {
        int off = 0;
        for (int r = 0; r < rank; ++r) off += tp_og_size(r);
        return off;
    }
    // 129,280 / 128 = 1010 = 253 + 253 + 252 + 252 -> [32384, 32384, 32256, 32256]
    static inline int tp_vocab_size(int rank) { return (rank < 2 ? 253 : 252) * 128; }
    static inline int tp_vocab_offset(int rank) {
        int off = 0;
        for (int r = 0; r < rank; ++r) off += tp_vocab_size(r);
        return off;
    }

    bool is_tp() const { return tp_mode_; }
    bool has_hot_profile() const { return has_hot_profile_; }
    const __nv_bfloat16* embed_weight() const { return d_embed_bf16_; }
    const __nv_bfloat16* host_embed_weight() const { return h_embed_bf16_; }
    const float* final_norm() const { return d_final_norm_f32_; }
    const Exl3Linear& lm_head() const { return head_; }
    const float* tp_final_norm(int rank) const { return tp_final_norm_[rank]; }
    const Exl3Linear& tp_lm_head(int rank) const { return tp_head_[rank]; }

    const Dsv41DenseLayerWeights& layer(int li) const { return tp_mode_ ? tp_layers_[0][li] : layers_[li]; }
    const Dsv41DenseLayerWeights& tp_layer(int rank, int li) const { return tp_layers_[rank][li]; }
    const Dsv41DenseLayerWeights& mtp_layer(int mi) const { return tp_mode_ ? tp_mtp_layers_[0][mi] : mtp_layers_[mi]; }
    const Dsv41DenseLayerWeights& tp_mtp_layer(int rank, int mi) const { return tp_mtp_layers_[rank][mi]; }
    int num_mtp_layers() const { return static_cast<int>(tp_mode_ ? tp_mtp_layers_[0].size() : mtp_layers_.size()); }
    static inline int tp_engram_owner(int engram_idx) { return (engram_idx == 0) ? 0 : 1; }

    Dsv41EngramReader& engram_reader() { return engram_reader_; }
    const Dsv41EngramReader& engram_reader() const { return engram_reader_; }

    size_t total_vram_used_bytes() const;
    size_t total_host_pinned_bytes() const { return total_host_pinned_bytes_; }
    size_t vram_expert_count() const { return vram_expert_count_; }
    size_t host_expert_count() const { return host_expert_count_; }

    // Swaps hot cold-host experts with coldest static-VRAM experts in-place (zero extra VRAM, 100% lossless).
    size_t promote_hot_experts(
        int max_swaps_per_layer = 24,
        const std::function<void(int gi, int li, int e_hot, int e_cold)>& on_swap = nullptr
    );

    // Reference helper: dequantize an Exl3Linear into row-major FP16 [out, in] on active GPU.
    static void dequant_exl3_to_f16(const Exl3Linear& w, half* d_out_f16, cudaStream_t stream = nullptr);

private:
    struct HostSlab {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool hugetlb = false;
        bool cuda_registered = false;
    };

    void load_tp4(const std::string& model_dir, const SafetensorsLoader& st, const Dsv41LoadOptions& opts);
    void* alloc_host_pinned_slab(size_t bytes);
    void free_host_slabs();

    Dsv41Config cfg_;
    Dsv41LoadOptions opts_;
    std::vector<int> gpus_;
    std::vector<int> layer_gpu_idx_; // [num_hidden_layers]
    std::vector<std::unique_ptr<StaticGpuArena>> arenas_;

    const __nv_bfloat16* d_embed_bf16_ = nullptr;
    const float* d_final_norm_f32_ = nullptr;
    Exl3Linear head_;

    bool tp_mode_ = false;
    bool has_hot_profile_ = false;
    std::vector<Dsv41DenseLayerWeights> layers_;
    std::vector<Dsv41DenseLayerWeights> mtp_layers_;
    std::vector<Dsv41DenseLayerWeights> tp_layers_[kTpRanks];
    std::vector<Dsv41DenseLayerWeights> tp_mtp_layers_[kTpRanks];
    Exl3Linear tp_head_[kTpRanks];
    const float* tp_final_norm_[kTpRanks] = {};
    const __nv_bfloat16* h_embed_bf16_ = nullptr;

    std::vector<HostSlab> host_slabs_;
    std::vector<uint8_t*> swap_bounce_pin_;
    cudaStream_t swap_stream_[kTpRanks] = {};
    cudaEvent_t  swap_ev_[kTpRanks][2] = {};
    size_t total_host_pinned_bytes_ = 0;
    size_t huge_cap_bytes_ = 0;
    size_t vram_expert_count_ = 0;
    size_t host_expert_count_ = 0;

    Dsv41EngramReader engram_reader_;
};

} // namespace dsv41
} // namespace hf
