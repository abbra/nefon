#include "muse_glimmer_vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hf {
namespace muse_glimmer {

namespace {

#ifdef _OPENMP
int mg_vit_thread_count() {
    const int procs = omp_get_num_procs();
    const int want = omp_get_max_threads();
    if (want < procs) return want;
    return std::max(1, procs - std::max(2, procs / 8));
}

struct OmpThreadGuard {
    int saved;
    explicit OmpThreadGuard(int n) : saved(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~OmpThreadGuard() { omp_set_num_threads(saved); }
};

struct SpinBarrier {
    std::atomic<int> arrived{0};
    std::atomic<unsigned> generation{0};
    void wait(int n) {
        const unsigned g = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            arrived.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            int spins = 0;
            while (generation.load(std::memory_order_acquire) == g) {
                if (++spins > 2048) {
                    std::this_thread::yield();
                } else {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                }
            }
        }
    }
};
#else
struct OmpThreadGuard {
    explicit OmpThreadGuard(int) {}
};
#endif

struct Team {
    int tid = 0;
    int nth = 1;
#ifdef _OPENMP
    SpinBarrier* barrier = nullptr;
#endif
    void sync() const {
#ifdef _OPENMP
        if (barrier) barrier->wait(nth);
#endif
    }
    void split(int n, int& i0, int& i1) const {
        const int per = (n + nth - 1) / nth;
        i0 = std::min(n, tid * per);
        i1 = std::min(n, (tid + 1) * per);
    }
};

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float f = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32_one(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752f));
}

// Dequantize one row [cols] of GGUF weight matrix into FP32 `dst_row`.
void dequant_row_to_f32(const void* src_base, uint32_t type, int row, int cols, float* dst_row) {
    if (type == uint32_t(GgmlType::F32)) {
        const float* s = static_cast<const float*>(src_base) + size_t(row) * size_t(cols);
        std::memcpy(dst_row, s, size_t(cols) * sizeof(float));
    } else if (type == uint32_t(GgmlType::BF16)) {
        const uint16_t* s = static_cast<const uint16_t*>(src_base) + size_t(row) * size_t(cols);
        for (int k = 0; k < cols; ++k) dst_row[k] = bf16_to_f32_one(s[k]);
    } else if (type == uint32_t(GgmlType::F16)) {
        const uint16_t* s = static_cast<const uint16_t*>(src_base) + size_t(row) * size_t(cols);
        for (int k = 0; k < cols; ++k) dst_row[k] = f16_to_f32(s[k]);
    } else if (type == uint32_t(GgmlType::Q4_1)) {
        const int n_blk = cols / 32;
        const uint8_t* row_p = static_cast<const uint8_t*>(src_base) + size_t(row) * size_t(n_blk) * 20ULL;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = row_p + size_t(b) * 20ULL;
            uint16_t dh, mh;
            std::memcpy(&dh, bp, 2);
            std::memcpy(&mh, bp + 2, 2);
            const float d = f16_to_f32(dh);
            const float m = f16_to_f32(mh);
            float* out = dst_row + b * 32;
            const uint8_t* qs = bp + 4;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = qs[j];
                out[j]      = static_cast<float>(byte & 0x0Fu) * d + m;
                out[j + 16] = static_cast<float>(byte >> 4)    * d + m;
            }
        }
    } else if (type == uint32_t(GgmlType::Q8_0)) {
        const int n_blk = cols / 32;
        const uint8_t* row_p = static_cast<const uint8_t*>(src_base) + size_t(row) * size_t(n_blk) * 34ULL;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = row_p + size_t(b) * 34ULL;
            uint16_t dh;
            std::memcpy(&dh, bp, 2);
            const float d = f16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            float* out = dst_row + b * 32;
            for (int j = 0; j < 32; ++j) {
                out[j] = static_cast<float>(qs[j]) * d;
            }
        }
    } else {
        throw std::runtime_error("MuseGlimmerVisionTower: unsupported GGUF weight dtype " +
                                 std::string(ggml_type_name(type)));
    }
}

// Parallel dequantize + transpose W[N, K] (row-major in GGUF) -> W_T[K, N] (row-major for GEMM).
// Each thread owns a disjoint slice of output columns n in [n0, n1), so writes to W_T[k * N + n]
// never race across threads. Caller calls tm.sync() after this before reading W_T.
void dequant_transpose_team(
    const Team& tm, const void* src_base, uint32_t type, int N, int K,
    float* W_T, std::vector<float>& row_tmp)
{
    if (static_cast<int>(row_tmp.size()) < K) row_tmp.resize(static_cast<size_t>(K));
    int n0 = 0, n1 = 0;
    tm.split(N, n0, n1);
    for (int n = n0; n < n1; ++n) {
        dequant_row_to_f32(src_base, type, n, K, row_tmp.data());
        for (int k = 0; k < K; ++k) {
            W_T[size_t(k) * size_t(N) + size_t(n)] = row_tmp[size_t(k)];
        }
    }
}

constexpr int kKt = 256;
constexpr int kNt = 512;
constexpr int kRows = 4;

void gemm_panel_f32(
    const float* A, int M, const float* B, const float* bias, int N, float* out,
    int lda, int ldb, int ldc, int mb0, int mb1, int kt, int ke, int nt, int ne, bool init)
{
    for (int mb = mb0; mb < mb1; ++mb) {
        const int m0 = mb * kRows;
        const int rows = std::min(kRows, M - m0);
        const float* a0 = A + size_t(m0) * size_t(lda);
        float* o0 = out + size_t(m0) * size_t(ldc);
        if (rows == kRows) {
            float* o1 = o0 + ldc;
            float* o2 = o0 + 2 * ldc;
            float* o3 = o0 + 3 * ldc;
            const float* a1 = a0 + lda;
            const float* a2 = a0 + 2 * lda;
            const float* a3 = a0 + 3 * lda;
            if (init) {
                for (int n = nt; n < ne; ++n) {
                    const float v = bias ? bias[n] : 0.0f;
                    o0[n] = v; o1[n] = v; o2[n] = v; o3[n] = v;
                }
            }
            for (int k = kt; k < ke; ++k) {
                const float* b = B + size_t(k) * size_t(ldb);
                const float a0k = a0[k], a1k = a1[k], a2k = a2[k], a3k = a3[k];
                #pragma omp simd
                for (int n = nt; n < ne; ++n) {
                    const float w = b[n];
                    o0[n] += a0k * w;
                    o1[n] += a1k * w;
                    o2[n] += a2k * w;
                    o3[n] += a3k * w;
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const float* a = a0 + size_t(r) * size_t(lda);
                float* o = o0 + size_t(r) * size_t(ldc);
                if (init) {
                    for (int n = nt; n < ne; ++n) o[n] = bias ? bias[n] : 0.0f;
                }
                for (int k = kt; k < ke; ++k) {
                    const float ak = a[k];
                    const float* b = B + size_t(k) * size_t(ldb);
                    #pragma omp simd
                    for (int n = nt; n < ne; ++n) o[n] += ak * b[n];
                }
            }
        }
    }
}

void linear_f32_part(
    const float* A, int M, const float* B, const float* bias, int K, int N, float* out,
    int lda, int ldb, int ldc, int mb0, int mb1)
{
    if (M <= 0 || N <= 0) return;
    if (lda <= 0) lda = K;
    if (ldb <= 0) ldb = N;
    if (ldc <= 0) ldc = N;
    const int blocks = (M + kRows - 1) / kRows;
    mb0 = std::clamp(mb0, 0, blocks);
    mb1 = std::clamp(mb1, mb0, blocks);
    for (int kt = 0;; kt += kKt) {
        const int ke = std::min(K, kt + kKt);
        for (int nt = 0; nt < N; nt += kNt) {
            gemm_panel_f32(A, M, B, bias, N, out, lda, ldb, ldc, mb0, mb1,
                           kt, ke, nt, std::min(N, nt + kNt), kt == 0);
        }
        if (ke >= K) break;
    }
}

void linear_f32_team(
    const Team& tm, const float* A, int M, const float* B, const float* bias, int K, int N, float* out,
    int lda = 0, int ldb = 0, int ldc = 0)
{
    if (M <= 0 || N <= 0) return;
    if (lda <= 0) lda = K;
    if (ldb <= 0) ldb = N;
    if (ldc <= 0) ldc = N;
    int mb0 = 0, mb1 = 0;
    tm.split((M + kRows - 1) / kRows, mb0, mb1);
    for (int kt = 0;; kt += kKt) {
        const int ke = std::min(K, kt + kKt);
        for (int nt = 0; nt < N; nt += kNt) {
            gemm_panel_f32(A, M, B, bias, N, out, lda, ldb, ldc, mb0, mb1,
                           kt, ke, nt, std::min(N, nt + kNt), kt == 0);
        }
        if (ke >= K) break;
    }
}

void layernorm_rows(
    const float* x, const float* w, const float* b, int p0, int p1, int H, float eps, float* out)
{
    for (int p = p0; p < p1; ++p) {
        const float* xr = x + size_t(p) * size_t(H);
        float* yr = out + size_t(p) * size_t(H);
        double mean = 0.0;
        for (int c = 0; c < H; ++c) mean += xr[c];
        mean /= static_cast<double>(H);
        double var = 0.0;
        for (int c = 0; c < H; ++c) {
            const double d = static_cast<double>(xr[c]) - mean;
            var += d * d;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(H) + static_cast<double>(eps)));
        const float mf = static_cast<float>(mean);
        for (int c = 0; c < H; ++c) {
            yr[c] = (xr[c] - mf) * inv * w[c] + b[c];
        }
    }
}

void rmsnorm_weightless_rows(float* x, int p0, int p1, int H, float eps) {
    for (int p = p0; p < p1; ++p) {
        float* xr = x + size_t(p) * size_t(H);
        double ss = 0.0;
        for (int c = 0; c < H; ++c) ss += double(xr[c]) * double(xr[c]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(H) + double(eps)));
        for (int c = 0; c < H; ++c) xr[c] *= inv;
    }
}

// Variable-length segment bidirectional attention (works for both window_attention and full_attention).
// `segments` lists contiguous [start, end) token spans inside [0, N).
void attention_segments_team(
    const Team& tm, const float* q, const float* k_t, const float* v,
    int N, int H, int nheads, float inv_sqrt_hd,
    const std::vector<std::pair<int, int>>& segments,
    float* attn)
{
    const int hd = H / nheads;
    struct WorkItem { int h; int sb; int slen; int r0; int rows; };
    // Build lightweight work list (typically <= 256 items even for 4096 patches).
    std::vector<WorkItem> items;
    items.reserve(size_t(nheads) * segments.size() * 4ULL);
    int max_slen = 0;
    for (const auto& seg : segments) {
        const int slen = seg.second - seg.first;
        if (slen <= 0) continue;
        max_slen = std::max(max_slen, slen);
        for (int h = 0; h < nheads; ++h) {
            for (int r0 = 0; r0 < slen; r0 += 64) {
                items.push_back({h, seg.first, slen, r0, std::min(64, slen - r0)});
            }
        }
    }
    if (items.empty()) return;
    std::vector<float> scratch(size_t(64) * size_t(max_slen));
    const int n_items = static_cast<int>(items.size());
    for (int it = tm.tid; it < n_items; it += tm.nth) {
        const auto& wi = items[size_t(it)];
        float* srows = scratch.data();
        // Q[rows, hd] @ K_t[hd, slen] -> scores[rows, slen]
        linear_f32_part(q + size_t(wi.sb + wi.r0) * size_t(H) + size_t(wi.h) * size_t(hd),
                        wi.rows,
                        k_t + size_t(wi.h) * size_t(hd) * size_t(N) + size_t(wi.sb),
                        nullptr, hd, wi.slen, srows, H, N, wi.slen, 0, (wi.rows + 3) / 4);
        for (int m = 0; m < wi.rows; ++m) {
            float* srow = srows + size_t(m) * size_t(wi.slen);
            float mx = srow[0];
            for (int n = 1; n < wi.slen; ++n) mx = std::max(mx, srow[n]);
            mx *= inv_sqrt_hd;
            double sum = 0.0;
            for (int n = 0; n < wi.slen; ++n) {
                srow[n] = std::exp(srow[n] * inv_sqrt_hd - mx);
                sum += srow[n];
            }
            const float inv_sum = static_cast<float>(1.0 / sum);
            for (int n = 0; n < wi.slen; ++n) srow[n] *= inv_sum;
        }
        // P[rows, slen] @ V[slen, hd] -> attn[rows, hd]
        linear_f32_part(srows, wi.rows,
                        v + size_t(wi.sb) * size_t(H) + size_t(wi.h) * size_t(hd),
                        nullptr, wi.slen, hd,
                        attn + size_t(wi.sb + wi.r0) * size_t(H) + size_t(wi.h) * size_t(hd),
                        wi.slen, H, H, 0, (wi.rows + 3) / 4);
    }
}

size_t tensor_elems(const GgufTensorInfo& ti) {
    size_t n = 1;
    for (uint64_t d : ti.dims) n *= size_t(d);
    return n;
}

std::mutex g_mg_vision_embed_mtx;

} // namespace

MuseGlimmerVisionTower::~MuseGlimmerVisionTower() {
    release_gpu();
    gguf_.close();
}

void MuseGlimmerVisionTower::interp_pos_embed_muse(
    const float* pos_table, int pos_grid, int hidden,
    int gh, int gw, std::vector<float>& out, bool swap_wh)
{
    const int n_tok = gh * gw;
    out.assign(size_t(n_tok) * size_t(hidden), 0.0f);
    if (n_tok <= 0 || pos_grid <= 0) return;

    const int dim_h = swap_wh ? gw : gh;
    const int dim_w = swap_wh ? gh : gw;

    // Bilinear resize of [pos_grid, pos_grid, hidden] to [dim_h, dim_w, hidden]
    // with align_corners=False (matching ggml_interpolate / F.grid_sample).
    // For muse-glimmer 1.0 (swap_wh=true): padding=zeros; for 1.5 (swap_wh=false): clamp border.
    for (int p = 0; p < n_tok; ++p) {
        const int row_p = p / dim_w;
        const int col_p = p % dim_w;
        float sy = (static_cast<float>(row_p) + 0.5f) * static_cast<float>(pos_grid) / static_cast<float>(dim_h) - 0.5f;
        float sx = (static_cast<float>(col_p) + 0.5f) * static_cast<float>(pos_grid) / static_cast<float>(dim_w) - 0.5f;
        if (!swap_wh) {
            sy = std::clamp(sy, 0.0f, static_cast<float>(pos_grid - 1));
            sx = std::clamp(sx, 0.0f, static_cast<float>(pos_grid - 1));
        }
        const int y0 = static_cast<int>(std::floor(sy));
        const int x0 = static_cast<int>(std::floor(sx));
        const float dy = sy - static_cast<float>(y0);
        const float dx = sx - static_cast<float>(x0);
        const int ys[2] = {y0, y0 + 1};
        const int xs[2] = {x0, x0 + 1};
        const float wy[2] = {1.0f - dy, dy};
        const float wx[2] = {1.0f - dx, dx};
        float* dst = out.data() + size_t(p) * size_t(hidden);
        for (int iy = 0; iy < 2; ++iy) {
            if (ys[iy] < 0 || ys[iy] >= pos_grid) continue;
            for (int ix = 0; ix < 2; ++ix) {
                if (xs[ix] < 0 || xs[ix] >= pos_grid) continue;
                const float w = wy[iy] * wx[ix];
                if (w <= 0.0f) continue;
                const float* src = pos_table + size_t(ys[iy] * pos_grid + xs[ix]) * size_t(hidden);
                for (int c = 0; c < hidden; ++c) dst[c] += w * src[c];
            }
        }
    }
}

void MuseGlimmerVisionTower::build_window_perm(
    int T, int gh, int gw, int win_p,
    std::vector<int>& sp_perm,
    std::vector<std::pair<int, int>>& win_bounds)
{
    sp_perm.clear();
    win_bounds.clear();
    const int seg_len = gh * gw;
    sp_perm.reserve(size_t(T) * size_t(seg_len));
    const int nwh = (gh + win_p - 1) / win_p;
    const int nww = (gw + win_p - 1) / win_p;
    for (int t = 0; t < T; ++t) {
        const int base = t * seg_len;
        for (int wy = 0; wy < nwh; ++wy) {
            const int y0 = wy * win_p;
            const int y1 = std::min(gh, y0 + win_p);
            for (int wx = 0; wx < nww; ++wx) {
                const int x0 = wx * win_p;
                const int x1 = std::min(gw, x0 + win_p);
                const int b0 = static_cast<int>(sp_perm.size());
                for (int gy = y0; gy < y1; ++gy) {
                    for (int gx = x0; gx < x1; ++gx) {
                        sp_perm.push_back(base + gy * gw + gx);
                    }
                }
                const int b1 = static_cast<int>(sp_perm.size());
                if (b1 > b0) win_bounds.push_back({b0, b1});
            }
        }
    }
}

void MuseGlimmerVisionTower::load_from_gguf(const std::string& gguf_path) {
    release_gpu();
    gguf_.close();
    loaded_ = false;
    gguf_path_ = gguf_path;
    gguf_.open(gguf_path);

    cfg_ = Config{};
    cfg_.depth               = static_cast<int>(gguf_.get_int("clip.vision.block_count", 50));
    cfg_.hidden_size         = static_cast<int>(gguf_.get_int("clip.vision.embedding_length", 1536));
    cfg_.num_heads           = static_cast<int>(gguf_.get_int("clip.vision.attention.head_count", 16));
    cfg_.intermediate_size   = static_cast<int>(gguf_.get_int("clip.vision.feed_forward_length", 8960));
    cfg_.out_hidden_size     = static_cast<int>(gguf_.get_int("clip.vision.projection_dim", 6656));
    cfg_.patch_size          = static_cast<int>(gguf_.get_int("clip.vision.patch_size", 14));
    cfg_.spatial_merge_size  = static_cast<int>(gguf_.get_int("clip.vision.spatial_merge_size", 2));
    cfg_.ln_eps              = static_cast<float>(gguf_.get_float("clip.vision.attention.layer_norm_epsilon", 1e-5));
    const std::string proj_type = gguf_.get_string("clip.vision.projector_type", "muse-glimmer-1.5");
    cfg_.swap_pos_wh         = (proj_type == "muse-glimmer");
    cfg_.temporal_patch_size = gguf_.has_tensor("v.patch_embd.weight.1") ? 2 : 1;

    if (gguf_.has_tensor("v.position_embd.weight")) {
        const auto& pi = gguf_.get_tensor("v.position_embd.weight");
        if (pi.dims.size() >= 2) {
            const int npos = static_cast<int>(pi.dims[1]);
            const int g = static_cast<int>(std::round(std::sqrt(static_cast<double>(npos))));
            if (g * g == npos) cfg_.pos_grid = g;
        }
    }
    if (gguf_.has_tensor("mm.0.weight")) {
        const auto& mi = gguf_.get_tensor("mm.0.weight");
        if (mi.dims.size() >= 2) cfg_.projector_hidden_size = static_cast<int>(mi.dims[1]);
    }

    auto load_f32_vec = [&](const std::string& name, size_t expect) -> std::vector<float> {
        const auto& ti = gguf_.get_tensor(name);
        const size_t ne = tensor_elems(ti);
        if (ne != expect) {
            throw std::runtime_error("MuseGlimmerVisionTower: tensor '" + name + "' size mismatch (" +
                                     std::to_string(ne) + " vs " + std::to_string(expect) + ")");
        }
        std::vector<float> out(expect);
        dequant_row_to_f32(gguf_.raw_ptr(name), ti.type, 0, static_cast<int>(expect), out.data());
        return out;
    };

    auto ref_mat = [&](const std::string& name, int expect_rows, int expect_cols) -> RawMatrix {
        const auto& ti = gguf_.get_tensor(name);
        if (ti.dims.size() != 2 ||
            static_cast<int>(ti.dims[0]) != expect_cols ||
            static_cast<int>(ti.dims[1]) != expect_rows) {
            throw std::runtime_error("MuseGlimmerVisionTower: matrix '" + name + "' shape mismatch");
        }
        RawMatrix m;
        m.ptr  = gguf_.raw_ptr(name);
        m.type = ti.type;
        m.rows = expect_rows;
        m.cols = expect_cols;
        return m;
    };

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int P = cfg_.patch_size;
    const int C = cfg_.in_channels;
    const size_t patch_elems = size_t(H) * size_t(C) * size_t(P) * size_t(P);

    patch_embed_w0_ = load_f32_vec("v.patch_embd.weight", patch_elems);
    if (gguf_.has_tensor("v.patch_embd.weight.1")) {
        patch_embed_w1_ = load_f32_vec("v.patch_embd.weight.1", patch_elems);
    } else {
        patch_embed_w1_.clear();
    }
    pos_embed_ = load_f32_vec("v.position_embd.weight", size_t(cfg_.pos_grid) * size_t(cfg_.pos_grid) * size_t(H));
    pre_ln_w_  = load_f32_vec("v.pre_ln.weight", size_t(H));
    pre_ln_b_  = load_f32_vec("v.pre_ln.bias",   size_t(H));
    post_ln_w_ = load_f32_vec("v.post_ln.weight", size_t(H));
    post_ln_b_ = load_f32_vec("v.post_ln.bias",   size_t(H));

    blocks_.resize(size_t(cfg_.depth));
    for (int l = 0; l < cfg_.depth; ++l) {
        auto& b = blocks_[size_t(l)];
        const std::string p = "v.blk." + std::to_string(l) + ".";
        b.norm1_w = load_f32_vec(p + "ln1.weight", size_t(H));
        b.norm1_b = load_f32_vec(p + "ln1.bias",   size_t(H));
        b.norm2_w = load_f32_vec(p + "ln2.weight", size_t(H));
        b.norm2_b = load_f32_vec(p + "ln2.bias",   size_t(H));
        b.q_b     = load_f32_vec(p + "attn_q.bias",   size_t(H));
        b.k_b     = load_f32_vec(p + "attn_k.bias",   size_t(H));
        b.v_b     = load_f32_vec(p + "attn_v.bias",   size_t(H));
        b.out_b   = load_f32_vec(p + "attn_out.bias", size_t(H));
        b.fc1_b   = load_f32_vec(p + "ffn_up.bias",   size_t(I));
        b.fc2_b   = load_f32_vec(p + "ffn_down.bias", size_t(H));

        b.q_w     = ref_mat(p + "attn_q.weight",   H, H);
        b.k_w     = ref_mat(p + "attn_k.weight",   H, H);
        b.v_w     = ref_mat(p + "attn_v.weight",   H, H);
        b.out_w   = ref_mat(p + "attn_out.weight", H, H);
        b.fc1_w   = ref_mat(p + "ffn_up.weight",   I, H);
        b.fc2_w   = ref_mat(p + "ffn_down.weight", H, I);
    }

    const int M4 = cfg_.spatial_merge_size * cfg_.spatial_merge_size * H;
    const int PH = cfg_.projector_hidden_size;
    mm0_w_ = ref_mat("mm.0.weight", PH, M4);
    mm1_w_ = ref_mat("mm.1.weight", PH, PH);
    mm2_w_ = ref_mat("mm.2.weight", cfg_.out_hidden_size, PH);

    loaded_ = true;
}

int MuseGlimmerVisionTower::output_token_count(const PreprocessedClip& pp, bool is_video) const {
    const int P = cfg_.patch_size;
    const int gh = pp.height / P;
    const int gw = pp.width / P;
    const int pf = (is_video && cfg_.video_pool_factor > 1 &&
                    (gh % (cfg_.spatial_merge_size * cfg_.video_pool_factor) == 0) &&
                    (gw % (cfg_.spatial_merge_size * cfg_.video_pool_factor) == 0))
                   ? cfg_.video_pool_factor : 1;
    const int mgh = (gh / pf) / cfg_.spatial_merge_size;
    const int mgw = (gw / pf) / cfg_.spatial_merge_size;
    return pp.temporal_patches * mgh * mgw;
}

std::vector<float> MuseGlimmerVisionTower::embed(const PreprocessedClip& pp, bool is_video) const {
    std::lock_guard<std::mutex> lk(g_mg_vision_embed_mtx);
    if (!loaded_) throw std::runtime_error("MuseGlimmerVisionTower::embed: weights not loaded");
    if (pp.pixels.empty()) throw std::runtime_error("MuseGlimmerVisionTower::embed: empty clip");
    if (gpu_ctx_ != nullptr) {
        std::vector<float> gpu_out;
        if (embed_gpu(pp, is_video, gpu_out)) {
            return gpu_out;
        }
    }
#ifdef _OPENMP
    const OmpThreadGuard vit_threads(mg_vit_thread_count());
#endif
    const auto t0 = std::chrono::steady_clock::now();

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int P = cfg_.patch_size;
    const int TP = cfg_.temporal_patch_size;
    const int C = cfg_.in_channels;
    const int gh = pp.height / P;
    const int gw = pp.width / P;
    const int T = pp.temporal_patches;
    const int seg_len = gh * gw;
    const int N = T * seg_len;
    const int merge = cfg_.spatial_merge_size;
    if (gh < merge || gw < merge || (gh % merge) != 0 || (gw % merge) != 0 || T < 1) {
        throw std::runtime_error("MuseGlimmerVisionTower::embed: invalid patch grid (" +
                                 std::to_string(gh) + "x" + std::to_string(gw) + ")");
    }

    const int pf = (is_video && cfg_.video_pool_factor > 1 &&
                    (gh % (merge * cfg_.video_pool_factor) == 0) &&
                    (gw % (merge * cfg_.video_pool_factor) == 0))
                   ? cfg_.video_pool_factor : 1;
    const int pgh = gh / pf;
    const int pgw = gw / pf;
    const int mgh = pgh / merge;
    const int mgw = pgw / merge;
    const int M4 = merge * merge * H;
    const int PH = cfg_.projector_hidden_size;
    const int N_out = T * mgh * mgw;

    const int nheads = cfg_.num_heads;
    const int hd = H / nheads; // 96
    const int hd_half = hd / 2; // 48
    const int n_freq = hd_half / 2; // 24
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));

    // Precompute bilinear pos_embed [seg_len, H]
    std::vector<float> pos;
    interp_pos_embed_muse(pos_embed_.data(), cfg_.pos_grid, H, gh, gw, pos, cfg_.swap_pos_wh);

    // Precompute window permutation + segment bounds
    std::vector<int> sp_perm;
    std::vector<std::pair<int, int>> win_bounds;
    build_window_perm(T, gh, gw, cfg_.pos_grid, sp_perm, win_bounds);

    std::vector<std::pair<int, int>> full_bounds;
    full_bounds.reserve(size_t(T));
    for (int t = 0; t < T; ++t) full_bounds.push_back({t * seg_len, (t + 1) * seg_len});

    // Precompute 1-indexed 2D axial RoPE in sp_perm order:
    //   d in [0, 24)  -> pos_w = gx + 1 (width)
    //   d in [24, 48) -> pos_h = gy + 1 (height)
    std::vector<float> inv_freq(static_cast<size_t>(n_freq));
    for (int i = 0; i < n_freq; ++i) {
        inv_freq[size_t(i)] = std::pow(cfg_.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd_half));
    }
    std::vector<float> rope_cos(size_t(N) * size_t(hd_half));
    std::vector<float> rope_sin(size_t(N) * size_t(hd_half));
    for (int wi = 0; wi < N; ++wi) {
        const int p = sp_perm[size_t(wi)];
        const int rem = p % seg_len;
        const int gy = rem / gw;
        const int gx = rem % gw;
        const float pos_w = static_cast<float>(gx + 1);
        const float pos_h = static_cast<float>(gy + 1);
        for (int d = 0; d < hd_half; ++d) {
            const float coord = (d < n_freq) ? pos_w : pos_h;
            const float ang = coord * inv_freq[size_t(d % n_freq)];
            rope_cos[size_t(wi) * size_t(hd_half) + size_t(d)] = std::cos(ang);
            rope_sin[size_t(wi) * size_t(hd_half) + size_t(d)] = std::sin(ang);
        }
    }

    // Reusable buffers
    const size_t max_w_elems = std::max({
        size_t(H) * size_t(I),
        size_t(M4) * size_t(PH),
        size_t(PH) * size_t(cfg_.out_hidden_size),
    });
    std::vector<float> W_T(max_w_elems);
    std::vector<float> x_raster(size_t(N) * size_t(H));
    std::vector<float> x(size_t(N) * size_t(H));
    std::vector<float> normed(size_t(N) * size_t(H));
    std::vector<float> q_buf(size_t(N) * size_t(H));
    std::vector<float> k_buf(size_t(N) * size_t(H));
    std::vector<float> v_buf(size_t(N) * size_t(H));
    std::vector<float> k_t(size_t(nheads) * size_t(hd) * size_t(N));
    std::vector<float> attn_out(size_t(N) * size_t(H));
    std::vector<float> proj_out(size_t(N) * size_t(H));
    std::vector<float> mlp_mid(size_t(N) * size_t(I));
    std::vector<float> pooled(pf > 1 ? size_t(T) * size_t(pgh) * size_t(pgw) * size_t(H) : 0);
    std::vector<float> merged(size_t(N_out) * size_t(M4));
    std::vector<float> mm0_out(size_t(N_out) * size_t(PH));
    std::vector<float> mm1_out(size_t(N_out) * size_t(PH));
    std::vector<float> out(size_t(N_out) * size_t(cfg_.out_hidden_size));

    const bool has_w1 = !patch_embed_w1_.empty();
    const int pp_area = P * P;
    const int w_plane = C * pp_area;

    auto run = [&](const Team& tm) {
        std::vector<float> row_tmp;
        int mb0 = 0, mb1 = 0;
        tm.split((N + kRows - 1) / kRows, mb0, mb1);
        const int p0 = std::min(N, mb0 * kRows);
        const int p1 = std::min(N, mb1 * kRows);

        // 1. Patch embed (Conv3d tp=2, P=14, C=3, no bias) + pos_embed
        for (int p = p0; p < p1; ++p) {
            const int t = p / seg_len;
            const int rem = p % seg_len;
            const int gy = rem / gw;
            const int gx = rem % gw;
            const float* f0 = pp.pixels.data() + size_t(t) * size_t(TP) * size_t(pp.height) * size_t(pp.width) * 3ULL;
            const float* f1 = (TP >= 2) ? (f0 + size_t(pp.height) * size_t(pp.width) * 3ULL) : f0;
            // Pack patch pixels into contiguous [C, P, P] for fast dot product
            float patch0[3 * 14 * 14];
            float patch1[3 * 14 * 14];
            if (P == 14) {
                for (int py = 0; py < 14; ++py) {
                    const float* r0 = f0 + size_t((gy * 14 + py) * pp.width + gx * 14) * 3ULL;
                    const float* r1 = f1 + size_t((gy * 14 + py) * pp.width + gx * 14) * 3ULL;
                    for (int px = 0; px < 14; ++px) {
                        const int pi = py * 14 + px;
                        patch0[0 * 196 + pi] = r0[px * 3 + 0];
                        patch0[1 * 196 + pi] = r0[px * 3 + 1];
                        patch0[2 * 196 + pi] = r0[px * 3 + 2];
                        patch1[0 * 196 + pi] = r1[px * 3 + 0];
                        patch1[1 * 196 + pi] = r1[px * 3 + 1];
                        patch1[2 * 196 + pi] = r1[px * 3 + 2];
                    }
                }
                float* xrow = x_raster.data() + size_t(p) * size_t(H);
                const float* prow = pos.data() + size_t(rem) * size_t(H);
                for (int o = 0; o < H; ++o) {
                    const float* w0 = patch_embed_w0_.data() + size_t(o) * size_t(w_plane);
                    float acc = 0.0f;
                    if (has_w1) {
                        const float* w1 = patch_embed_w1_.data() + size_t(o) * size_t(w_plane);
                        #pragma omp simd reduction(+:acc)
                        for (int j = 0; j < 3 * 196; ++j) acc += w0[j] * patch0[j] + w1[j] * patch1[j];
                    } else {
                        #pragma omp simd reduction(+:acc)
                        for (int j = 0; j < 3 * 196; ++j) acc += w0[j] * (0.5f * (patch0[j] + patch1[j]));
                    }
                    xrow[o] = acc + prow[o];
                }
            } else {
                float* xrow = x_raster.data() + size_t(p) * size_t(H);
                const float* prow = pos.data() + size_t(rem) * size_t(H);
                for (int o = 0; o < H; ++o) {
                    const float* w0 = patch_embed_w0_.data() + size_t(o) * size_t(w_plane);
                    const float* w1 = has_w1 ? (patch_embed_w1_.data() + size_t(o) * size_t(w_plane)) : nullptr;
                    float acc = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        for (int py = 0; py < P; ++py) {
                            for (int px = 0; px < P; ++px) {
                                const size_t off = size_t((gy * P + py) * pp.width + (gx * P + px)) * 3ULL + size_t(c);
                                const int wi_off = (c * P + py) * P + px;
                                if (w1) acc += w0[wi_off] * f0[off] + w1[wi_off] * f1[off];
                                else acc += w0[wi_off] * (0.5f * (f0[off] + f1[off]));
                            }
                        }
                    }
                    xrow[o] = acc + prow[o];
                }
            }
        }

        // 2. ln_pre (token-wise) then permute into window order x[wi] = normed[sp_perm[wi]]
        layernorm_rows(x_raster.data(), pre_ln_w_.data(), pre_ln_b_.data(), p0, p1, H, cfg_.ln_eps, normed.data());
        tm.sync();
        for (int wi = p0; wi < p1; ++wi) {
            std::memcpy(x.data() + size_t(wi) * size_t(H),
                        normed.data() + size_t(sp_perm[size_t(wi)]) * size_t(H),
                        size_t(H) * sizeof(float));
        }
        tm.sync();

        auto matmul_raw = [&](const RawMatrix& W, const float* A, int M, const float* bias, float* Y) {
            dequant_transpose_team(tm, W.ptr, W.type, W.rows, W.cols, W_T.data(), row_tmp);
            tm.sync();
            linear_f32_team(tm, A, M, W_T.data(), bias, W.cols, W.rows, Y);
        };

        // 3. 50 transformer layers
        for (int l = 0; l < cfg_.depth; ++l) {
            const auto& b = blocks_[size_t(l)];
            const bool is_global = (l == cfg_.depth - 1) || (((l + 1) % cfg_.sparse_factor) == 0);

            layernorm_rows(x.data(), b.norm1_w.data(), b.norm1_b.data(), p0, p1, H, cfg_.ln_eps, normed.data());
            tm.sync();

            matmul_raw(b.q_w, normed.data(), N, b.q_b.data(), q_buf.data());
            tm.sync();
            matmul_raw(b.k_w, normed.data(), N, b.k_b.data(), k_buf.data());
            tm.sync();
            matmul_raw(b.v_w, normed.data(), N, b.v_b.data(), v_buf.data());

            // Apply 1-indexed 2D axial RoPE (GGML_ROPE_TYPE_NORMAL adjacent pairs (2i, 2i+1),
            // matching llama.cpp build_rope_2d(..., interleave_freq=false):
            //   first half  dims [0, hd/2)  -> pairs (2i, 2i+1) rotated with pos_w
            //   second half dims [hd/2, hd) -> pairs (hd/2 + 2i, hd/2 + 2i + 1) rotated with pos_h)
            for (int wi = p0; wi < p1; ++wi) {
                const float* cs = rope_cos.data() + size_t(wi) * size_t(hd_half);
                const float* sn = rope_sin.data() + size_t(wi) * size_t(hd_half);
                for (int h = 0; h < nheads; ++h) {
                    float* q = q_buf.data() + size_t(wi) * size_t(H) + size_t(h) * size_t(hd);
                    float* k = k_buf.data() + size_t(wi) * size_t(H) + size_t(h) * size_t(hd);
                    float* kt = k_t.data() + size_t(h) * size_t(hd) * size_t(N) + size_t(wi);
                    for (int i = 0; i < n_freq; ++i) {
                        const int d0 = 2 * i;
                        const int d1 = d0 + 1;
                        const float cw = cs[i], sw = sn[i];
                        const float q0 = q[d0], q1 = q[d1];
                        q[d0] = q0 * cw - q1 * sw;
                        q[d1] = q0 * sw + q1 * cw;
                        const float k0 = k[d0], k1 = k[d1];
                        kt[size_t(d0) * size_t(N)] = k0 * cw - k1 * sw;
                        kt[size_t(d1) * size_t(N)] = k0 * sw + k1 * cw;

                        const int e0 = hd_half + 2 * i;
                        const int e1 = e0 + 1;
                        const float ch = cs[n_freq + i], sh = sn[n_freq + i];
                        const float qh0 = q[e0], qh1 = q[e1];
                        q[e0] = qh0 * ch - qh1 * sh;
                        q[e1] = qh0 * sh + qh1 * ch;
                        const float kh0 = k[e0], kh1 = k[e1];
                        kt[size_t(e0) * size_t(N)] = kh0 * ch - kh1 * sh;
                        kt[size_t(e1) * size_t(N)] = kh0 * sh + kh1 * ch;
                    }
                }
            }
            tm.sync();

            attention_segments_team(
                tm, q_buf.data(), k_t.data(), v_buf.data(),
                N, H, nheads, inv_sqrt_hd,
                is_global ? full_bounds : win_bounds,
                attn_out.data());
            tm.sync();

            matmul_raw(b.out_w, attn_out.data(), N, b.out_b.data(), proj_out.data());
            for (int wi = p0; wi < p1; ++wi) {
                float* xr = x.data() + size_t(wi) * size_t(H);
                const float* o = proj_out.data() + size_t(wi) * size_t(H);
                for (int c = 0; c < H; ++c) xr[c] += o[c];
            }

            // MLP: pre-LN -> fc1 -> exact GELU -> fc2 + residual
            layernorm_rows(x.data(), b.norm2_w.data(), b.norm2_b.data(), p0, p1, H, cfg_.ln_eps, normed.data());
            tm.sync();
            matmul_raw(b.fc1_w, normed.data(), N, b.fc1_b.data(), mlp_mid.data());
            for (int wi = p0; wi < p1; ++wi) {
                float* mr = mlp_mid.data() + size_t(wi) * size_t(I);
                for (int c = 0; c < I; ++c) mr[c] = gelu_exact(mr[c]);
            }
            tm.sync();
            matmul_raw(b.fc2_w, mlp_mid.data(), N, b.fc2_b.data(), proj_out.data());
            for (int wi = p0; wi < p1; ++wi) {
                float* xr = x.data() + size_t(wi) * size_t(H);
                const float* o = proj_out.data() + size_t(wi) * size_t(H);
                for (int c = 0; c < H; ++c) xr[c] += o[c];
            }
            tm.sync();
        }

        // 4. ln_post + un-permute back to raster grid order
        layernorm_rows(x.data(), post_ln_w_.data(), post_ln_b_.data(), p0, p1, H, cfg_.ln_eps, normed.data());
        for (int wi = p0; wi < p1; ++wi) {
            std::memcpy(x_raster.data() + size_t(sp_perm[size_t(wi)]) * size_t(H),
                        normed.data() + size_t(wi) * size_t(H),
                        size_t(H) * sizeof(float));
        }
        tm.sync();

        // 5. Optional video pf x pf average pool before pixel_shuffle
        const float* shuffle_src = x_raster.data();
        if (pf > 1) {
            const int n_pooled = T * pgh * pgw;
            int pp0 = 0, pp1 = 0;
            tm.split(n_pooled, pp0, pp1);
            const float inv_area = 1.0f / static_cast<float>(pf * pf);
            for (int q = pp0; q < pp1; ++q) {
                const int t = q / (pgh * pgw);
                const int rem = q % (pgh * pgw);
                const int py = rem / pgw;
                const int px = rem % pgw;
                float* dst = pooled.data() + size_t(q) * size_t(H);
                std::memset(dst, 0, size_t(H) * sizeof(float));
                for (int dy = 0; dy < pf; ++dy) {
                    for (int dx = 0; dx < pf; ++dx) {
                        const float* src = x_raster.data() +
                            size_t(t * seg_len + (py * pf + dy) * gw + (px * pf + dx)) * size_t(H);
                        for (int c = 0; c < H; ++c) dst[c] += src[c];
                    }
                }
                for (int c = 0; c < H; ++c) dst[c] *= inv_area;
            }
            tm.sync();
            shuffle_src = pooled.data();
        }

        // 6. Channel-outer 2x2 pixel_shuffle:
        //    merged[q, c * 4 + (sy * 2 + sx)] = shuffle_src[t, my*2+sy, mx*2+sx, c]
        int ob0 = 0, ob1 = 0;
        tm.split((N_out + kRows - 1) / kRows, ob0, ob1);
        const int q0 = std::min(N_out, ob0 * kRows);
        const int q1 = std::min(N_out, ob1 * kRows);
        const int m2 = merge * merge;
        for (int q = q0; q < q1; ++q) {
            const int t = q / (mgh * mgw);
            const int rem = q % (mgh * mgw);
            const int my = rem / mgw;
            const int mx = rem % mgw;
            float* dst = merged.data() + size_t(q) * size_t(M4);
            const float* sptrs[4];
            for (int sy = 0; sy < merge; ++sy) {
                for (int sx = 0; sx < merge; ++sx) {
                    const int gy = my * merge + sy;
                    const int gx = mx * merge + sx;
                    sptrs[sy * merge + sx] = shuffle_src +
                        size_t(t * pgh * pgw + gy * pgw + gx) * size_t(H);
                }
            }
            for (int c = 0; c < H; ++c) {
                float* dc = dst + size_t(c) * size_t(m2);
                for (int s = 0; s < m2; ++s) dc[s] = sptrs[s][c];
            }
        }
        tm.sync();

        // 7. Adapter + projection: mm.0 (6144->4096) -> GELU -> mm.1 (4096->4096) -> GELU -> mm.2 (4096->6656)
        matmul_raw(mm0_w_, merged.data(), N_out, nullptr, mm0_out.data());
        for (int q = q0; q < q1; ++q) {
            float* r = mm0_out.data() + size_t(q) * size_t(PH);
            for (int c = 0; c < PH; ++c) r[c] = gelu_exact(r[c]);
        }
        tm.sync();

        matmul_raw(mm1_w_, mm0_out.data(), N_out, nullptr, mm1_out.data());
        for (int q = q0; q < q1; ++q) {
            float* r = mm1_out.data() + size_t(q) * size_t(PH);
            for (int c = 0; c < PH; ++c) r[c] = gelu_exact(r[c]);
        }
        tm.sync();

        matmul_raw(mm2_w_, mm1_out.data(), N_out, nullptr, out.data());

        // 8. perception_emb_norm: weightless RMSNorm(eps=text_rms_eps)
        rmsnorm_weightless_rows(out.data(), q0, q1, cfg_.out_hidden_size, cfg_.text_rms_eps);
    };

#ifdef _OPENMP
    SpinBarrier barrier;
    #pragma omp parallel
    {
        Team tm;
        tm.tid = omp_get_thread_num();
        tm.nth = omp_get_num_threads();
        tm.barrier = &barrier;
        run(tm);
    }
#else
    {
        Team tm;
        run(tm);
    }
#endif

    if (std::getenv("NEFON_VISION_DEBUG") != nullptr) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[MuseGlimmerVision] embed %dx%d (%d patches -> %d tokens) in %.0f ms\n",
                     pp.width, pp.height, N, N_out, ms);
    }
    return out;
}

} // namespace muse_glimmer
} // namespace hf
