#include "cpu_exl3_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NEFON_CPU_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define NEFON_CPU_AVX2
#endif

namespace hf {

namespace {

inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
}

inline void had128_inplace(float* v) noexcept {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    constexpr float s = 0.08838834764831845f; // 1/sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

inline void prepare_input_wht128(const float* x, const uint16_t* suh_u16, int K, float* x_rot) noexcept {
    for (int b = 0; b < K; b += 128) {
        for (int i = 0; i < 128; ++i) {
            x_rot[b + i] = x[b + i] * fp16_bits_to_f32(suh_u16[b + i]);
        }
        had128_inplace(x_rot + b);
    }
}

// Bit-exact EXL3 mul1 & mcg single-state scalar decoders (matches mcg_codebook.cuh)
inline float decode_mul1_scalar(uint32_t state16) noexcept {
    const uint32_t x = (state16 & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu) + 0x6400u;
    const float h = fp16_bits_to_f32(static_cast<uint16_t>(sum));
    return h * fp16_bits_to_f32(0x1EEEu) + fp16_bits_to_f32(0xC931u);
}

inline float decode_mcg_scalar(uint32_t state16) noexcept {
    uint32_t x = (state16 & 0xFFFFu) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return fp16_bits_to_f32(static_cast<uint16_t>(x & 0xFFFFu)) +
           fp16_bits_to_f32(static_cast<uint16_t>(x >> 16));
}

struct TilePermTable {
    uint16_t p_for_rc[256] = {};
    constexpr TilePermTable() {
        for (int p = 0; p < 256; ++p) {
            const int lane = p >> 3;
            const int j    = p & 7;
            const int r    = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
            const int c    = (lane >> 2) + 8 * (j >> 2);
            p_for_rc[r * 16 + c] = static_cast<uint16_t>(p);
        }
    }
};
static constexpr TilePermTable kPerm;

template <int K2>
struct alignas(32) StateSimdTable {
    int32_t i0_lo[16][8] = {};
    int32_t i1_lo[16][8] = {};
    int32_t shl_lo[16][8] = {};
    int32_t shr_lo[16][8] = {};
    int32_t i0_hi[16][8] = {};
    int32_t i1_hi[16][8] = {};
    int32_t shl_hi[16][8] = {};
    int32_t shr_hi[16][8] = {};
    constexpr StateSimdTable() {
        constexpr int W = 4 * K2; // uint32 words per 16x16 tile (bits_x2 * 4)
        for (int c = 0; c < 16; ++c) {
            for (int r = 0; r < 16; ++r) {
                const int p  = kPerm.p_for_rc[r * 16 + c];
                const int b1 = ((p + 1) * K2) / 2 + 128 * K2;
                const int w1 = (b1 - 1) >> 5;
                const int w0 = (b1 - 16) >> 5;
                const int i0 = w0 % W;
                const int i1 = w1 % W;
                const int sh = ((w1 + 1) << 5) - b1;
                const int shl = (w0 == w1) ? 32 : (32 - sh);
                if (r < 8) {
                    i0_lo[c][r] = i0; i1_lo[c][r] = i1;
                    shl_lo[c][r] = shl; shr_lo[c][r] = sh;
                } else {
                    i0_hi[c][r - 8] = i0; i1_hi[c][r - 8] = i1;
                    shl_hi[c][r - 8] = shl; shr_hi[c][r - 8] = sh;
                }
            }
        }
    }
};

static constexpr StateSimdTable<4>  kSimdTab4;  // 2.0 bpw
static constexpr StateSimdTable<5>  kSimdTab5;  // 2.5 bpw
static constexpr StateSimdTable<6>  kSimdTab6;  // 3.0 bpw
static constexpr StateSimdTable<7>  kSimdTab7;  // 3.5 bpw
static constexpr StateSimdTable<8>  kSimdTab8;  // 4.0 bpw (Qwen4 primary)
static constexpr StateSimdTable<9>  kSimdTab9;  // 4.5 bpw
static constexpr StateSimdTable<10> kSimdTab10; // 5.0 bpw
static constexpr StateSimdTable<12> kSimdTab12; // 6.0 bpw

// Portable exact fallback for arbitrary bits_x2 (2..16), both mul1 and mcg, and non-x86_64 hosts.
void eval_128row_block_portable(
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ svh_u16,
    int K, int N, int bits_x2, bool is_mcg, int block_b,
    const float* const* x_rots,
    float* const* y_outs,
    int M
) {
    const int W = 4 * bits_x2;
    const int total_bits = 128 * bits_x2;
    const int nt_total = N >> 4;
    const int kt_total = K >> 4;
    const int tc_base  = block_b << 3;

    alignas(32) float acc[16][128] = {};
    for (int kt = 0; kt < kt_total; ++kt) {
        const uint32_t* row_tiles = trellis_u32 + (static_cast<size_t>(kt) * nt_total + tc_base) * W;
        const int k_off = kt << 4;
        for (int loc_t = 0; loc_t < 8; ++loc_t) {
            const uint32_t* tp = row_tiles + static_cast<size_t>(loc_t) * W;
            for (int c = 0; c < 16; ++c) {
                const int out_col = loc_t * 16 + c;
                float wcol[16];
                for (int r = 0; r < 16; ++r) {
                    const int p = kPerm.p_for_rc[r * 16 + c];
                    const int b1 = ((p + 1) * bits_x2) / 2 + total_bits;
                    const int w1 = (b1 - 1) >> 5;
                    const int w0 = (b1 - 16) >> 5;
                    const int i0 = w0 % W;
                    const int i1 = w1 % W;
                    const int sh = ((w1 + 1) << 5) - b1;
                    uint32_t st = 0u;
                    if (w0 == w1) {
                        st = (tp[i1] >> sh) & 0xFFFFu;
                    } else {
                        st = ((tp[i0] << (32 - sh)) | (tp[i1] >> sh)) & 0xFFFFu;
                    }
                    wcol[r] = is_mcg ? decode_mcg_scalar(st) : decode_mul1_scalar(st);
                }
                for (int m = 0; m < M; ++m) {
                    const float* xm = x_rots[m] + k_off;
                    float dot = 0.0f;
                    for (int r = 0; r < 16; ++r) dot += wcol[r] * xm[r];
                    acc[m][out_col] += dot;
                }
            }
        }
    }

    const int n_off = block_b << 7;
    for (int m = 0; m < M; ++m) {
        had128_inplace(acc[m]);
        float* ym = y_outs[m] + n_off;
        for (int i = 0; i < 128; ++i) {
            ym[i] = acc[m][i] * fp16_bits_to_f32(svh_u16[n_off + i]);
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
template <int K2>
NEFON_CPU_AVX2 void eval_128row_block_avx2_mul1(
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ svh_u16,
    int K, int N, int block_b,
    const float* const* x_rots,
    float* const* y_outs,
    int M
) {
    constexpr int W = 4 * K2;
    const StateSimdTable<K2>* tab = nullptr;
    if constexpr (K2 == 4) tab = &kSimdTab4;
    else if constexpr (K2 == 5) tab = &kSimdTab5;
    else if constexpr (K2 == 6) tab = &kSimdTab6;
    else if constexpr (K2 == 7) tab = &kSimdTab7;
    else if constexpr (K2 == 8) tab = &kSimdTab8;
    else if constexpr (K2 == 9) tab = &kSimdTab9;
    else if constexpr (K2 == 10) tab = &kSimdTab10;
    else tab = &kSimdTab12;

    const int nt_total = N >> 4;
    const int kt_total = K >> 4;
    const int tc_base  = block_b << 3;

    alignas(32) float acc8[8][128][8] = {};
    const __m256i mul_v  = _mm256_set1_epi32(static_cast<int>(0x83DCD12Du));
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    const __m256i ones1  = _mm256_set1_epi8(1);
    const __m256i ones2  = _mm256_set1_epi16(1);
    const __m256 kinv_v  = _mm256_set1_ps(fp16_bits_to_f32(0x1EEEu));
    const __m256 kbias_v = _mm256_set1_ps(1024.0f * fp16_bits_to_f32(0x1EEEu) + fp16_bits_to_f32(0xC931u));

    for (int kt = 0; kt < kt_total; ++kt) {
        const uint32_t* row_tiles = trellis_u32 + (static_cast<size_t>(kt) * nt_total + tc_base) * W;
        const int k_off = kt << 4;

        __m256 xv_lo[8], xv_hi[8];
        for (int m = 0; m < M; ++m) {
            xv_lo[m] = _mm256_loadu_ps(x_rots[m] + k_off);
            xv_hi[m] = _mm256_loadu_ps(x_rots[m] + k_off + 8);
        }

        for (int loc_t = 0; loc_t < 8; ++loc_t) {
            const int* wi = reinterpret_cast<const int*>(row_tiles + static_cast<size_t>(loc_t) * W);
            for (int c = 0; c < 16; ++c) {
                const __m256i v_i0_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i0_lo[c]));
                const __m256i v_i1_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i1_lo[c]));
                const __m256i v_shl0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shl_lo[c]));
                const __m256i v_shr0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shr_lo[c]));
                const __m256i w0_lo   = _mm256_i32gather_epi32(wi, v_i0_lo, 4);
                const __m256i w1_lo   = _mm256_i32gather_epi32(wi, v_i1_lo, 4);
                const __m256i s0      = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(w0_lo, v_shl0), _mm256_srlv_epi32(w1_lo, v_shr0)), mask16);

                const __m256i v_i0_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i0_hi[c]));
                const __m256i v_i1_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->i1_hi[c]));
                const __m256i v_shl1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shl_hi[c]));
                const __m256i v_shr1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(tab->shr_hi[c]));
                const __m256i w0_hi   = _mm256_i32gather_epi32(wi, v_i0_hi, 4);
                const __m256i w1_hi   = _mm256_i32gather_epi32(wi, v_i1_hi, 4);
                const __m256i s1      = _mm256_and_si256(_mm256_or_si256(_mm256_sllv_epi32(w0_hi, v_shl1), _mm256_srlv_epi32(w1_hi, v_shr1)), mask16);

                const __m256i x0  = _mm256_mullo_epi32(s0, mul_v);
                const __m256i x1  = _mm256_mullo_epi32(s1, mul_v);
                const __m256i b0  = _mm256_madd_epi16(_mm256_maddubs_epi16(x0, ones1), ones2);
                const __m256i b1  = _mm256_madd_epi16(_mm256_maddubs_epi16(x1, ones1), ones2);
                const __m256 wf0  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b0), kinv_v, kbias_v);
                const __m256 wf1  = _mm256_fmadd_ps(_mm256_cvtepi32_ps(b1), kinv_v, kbias_v);

                const int out_col = loc_t * 16 + c;
                for (int m = 0; m < M; ++m) {
                    __m256 av = _mm256_load_ps(acc8[m][out_col]);
                    av = _mm256_fmadd_ps(wf0, xv_lo[m], av);
                    av = _mm256_fmadd_ps(wf1, xv_hi[m], av);
                    _mm256_store_ps(acc8[m][out_col], av);
                }
            }
        }
    }

    const int n_off = block_b << 7;
    for (int m = 0; m < M; ++m) {
        alignas(32) float acc[128];
        for (int i = 0; i < 128; ++i) {
            __m256 av = _mm256_load_ps(acc8[m][i]);
            __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(av), _mm256_extractf128_ps(av, 1));
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            acc[i] = _mm_cvtss_f32(s4);
        }
        had128_inplace(acc);
        float* ym = y_outs[m] + n_off;
        for (int i = 0; i < 128; ++i) {
            ym[i] = acc[i] * fp16_bits_to_f32(svh_u16[n_off + i]);
        }
    }
}
#endif

void eval_128row_block_dispatch(
    const uint16_t* trellis_u16,
    const uint16_t* svh_u16,
    int K, int N, int bits_x2, bool is_mcg, int block_b,
    const float* const* x_rots,
    float* const* y_outs,
    int M
) {
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(trellis_u16);
    for (int off = 0; off < M; off += 8) {
        const int cur = std::min(8, M - off);
#if defined(__x86_64__) || defined(_M_X64)
        if (!is_mcg) {
            switch (bits_x2) {
                case 4:  eval_128row_block_avx2_mul1<4>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 5:  eval_128row_block_avx2_mul1<5>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 6:  eval_128row_block_avx2_mul1<6>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 7:  eval_128row_block_avx2_mul1<7>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 8:  eval_128row_block_avx2_mul1<8>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 9:  eval_128row_block_avx2_mul1<9>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 10: eval_128row_block_avx2_mul1<10>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                case 12: eval_128row_block_avx2_mul1<12>(tr, svh_u16, K, N, block_b, x_rots + off, y_outs + off, cur); continue;
                default: break;
            }
        }
#endif
        eval_128row_block_portable(tr, svh_u16, K, N, bits_x2, is_mcg, block_b, x_rots + off, y_outs + off, cur);
    }
}

} // namespace

CpuExl3MoEPool::~CpuExl3MoEPool() {
    shutdown();
}

void CpuExl3MoEPool::init(int num_threads) {
    shutdown();
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    n_threads_ = (num_threads > 0) ? num_threads : std::max(1, std::min(hw > 0 ? hw : 16, 32));
    stop_ = false;
    epoch_ = 0;
    for (int i = 0; i < n_threads_; ++i) {
        threads_.emplace_back(&CpuExl3MoEPool::worker_loop, this);
    }
}

void CpuExl3MoEPool::shutdown() {
    if (!threads_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
    }
}

void CpuExl3MoEPool::eval_exl3_linear_cpu(
    const uint16_t* trellis,
    const uint16_t* suh_f16,
    const uint16_t* svh_f16,
    int K, int N, int bits_x2, bool is_mcg,
    const float* x_f32, float* y_f32, int M
) {
    std::vector<float> x_rot(static_cast<size_t>(M) * K);
    std::vector<const float*> xr_ptrs(M);
    std::vector<float*> yr_ptrs(M);
    for (int m = 0; m < M; ++m) {
        prepare_input_wht128(x_f32 + static_cast<size_t>(m) * K, suh_f16, K,
                             x_rot.data() + static_cast<size_t>(m) * K);
        xr_ptrs[m] = x_rot.data() + static_cast<size_t>(m) * K;
        yr_ptrs[m] = y_f32 + static_cast<size_t>(m) * N;
    }
    const int n_blocks = N / 128;
    for (int b = 0; b < n_blocks; ++b) {
        eval_128row_block_dispatch(trellis, svh_f16, K, N, bits_x2, is_mcg, b,
                                   xr_ptrs.data(), yr_ptrs.data(), M);
    }
}

void CpuExl3MoEPool::worker_loop() {
    uint64_t seen_epoch = 0;
    while (true) {
        int phase = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || epoch_ != seen_epoch; });
            if (stop_) return;
            seen_epoch = epoch_;
            phase = active_phase_;
        }

        while (true) {
            const int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= static_cast<int>(items_.size())) break;
            const auto& it = items_[static_cast<size_t>(idx)];
            const auto& blk = *it.blk;
            const int H = blk.hidden_size;
            const int I = blk.intermediate_size;
            const int hs = it.host_slot;
            const int m_cnt = it.m_count;

            std::vector<const float*> xr(static_cast<size_t>(m_cnt));
            std::vector<float*> yo(static_cast<size_t>(m_cnt));

            if (phase == 1) {
                const bool up = (it.is_up != 0);
                const uint16_t* tr = up
                    ? (blk.up_trellis.data()   + static_cast<size_t>(hs) * blk.up_trellis_stride)
                    : (blk.gate_trellis.data() + static_cast<size_t>(hs) * blk.gate_trellis_stride);
                const uint16_t* sv = up
                    ? (blk.up_svh.data()   + static_cast<size_t>(hs) * I)
                    : (blk.gate_svh.data() + static_cast<size_t>(hs) * I);
                const int bits_x2 = up ? blk.up_bits_x2 : blk.gate_bits_x2;
                const bool is_mcg = ((up ? blk.up_codebook : blk.gate_codebook) == 1);
                for (int j = 0; j < m_cnt; ++j) {
                    xr[j] = (up ? it.x_rot_up : it.x_rot_gate) + static_cast<size_t>(j) * H;
                    yo[j] = (up ? it.up_f32   : it.gate_f32)   + static_cast<size_t>(j) * I;
                }
                eval_128row_block_dispatch(tr, sv, H, I, bits_x2, is_mcg, it.block_b,
                                           xr.data(), yo.data(), m_cnt);
            } else {
                const uint16_t* tr = blk.down_trellis.data() + static_cast<size_t>(hs) * blk.down_trellis_stride;
                const uint16_t* sv = blk.down_svh.data()     + static_cast<size_t>(hs) * H;
                const bool is_mcg = (blk.down_codebook == 1);
                for (int j = 0; j < m_cnt; ++j) {
                    xr[j] = it.inter_rot + static_cast<size_t>(j) * I;
                    yo[j] = it.y_exp     + static_cast<size_t>(j) * H;
                }
                eval_128row_block_dispatch(tr, sv, I, H, blk.down_bits_x2, is_mcg, it.block_b,
                                           xr.data(), yo.data(), m_cnt);
            }
        }

        if (workers_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            done_cv_.notify_one();
        }
    }
}

void CpuExl3MoEPool::dispatch_phase(int phase) {
    if (items_.empty()) return;
    if (threads_.empty()) init(0);
    next_idx_.store(0, std::memory_order_relaxed);
    workers_left_.store(n_threads_, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_phase_ = phase;
        ++epoch_;
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return workers_left_.load(std::memory_order_acquire) == 0; });
}

int CpuExl3MoEPool::run_cold_experts(
    const CpuExl3LayerBlock& blk,
    const uint16_t* x_f16,
    const int32_t* topk_ids,
    const float* topk_weights,
    int M,
    int top_k,
    float* y_out_f32
) {
    const int H = blk.hidden_size;
    const int I = blk.intermediate_size;
    std::memset(y_out_f32, 0, static_cast<size_t>(M) * H * sizeof(float));
    if (blk.num_host_experts <= 0 || M <= 0) return 0;

    // Group active cold (host_slot -> token rows & weights)
    std::vector<int> slot_to_active(static_cast<size_t>(blk.num_host_experts), -1);
    active_.clear();
    int total_cold_pairs = 0;
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < top_k; ++k) {
            const int slot = m * top_k + k;
            const int eid = topk_ids[slot];
            if (eid < 0 || eid >= blk.num_experts) continue;
            const int hs = blk.expert_to_host[static_cast<size_t>(eid)];
            if (hs < 0) continue;
            int ai = slot_to_active[static_cast<size_t>(hs)];
            if (ai < 0) {
                ai = static_cast<int>(active_.size());
                slot_to_active[static_cast<size_t>(hs)] = ai;
                ActiveExpert ae{};
                ae.host_slot = hs;
                active_.push_back(std::move(ae));
            }
            active_[static_cast<size_t>(ai)].tok_rows.push_back(m);
            active_[static_cast<size_t>(ai)].tok_wts.push_back(topk_weights[slot]);
            ++total_cold_pairs;
        }
    }
    if (active_.empty()) return 0;

    // Convert x_f16 -> x_f32 once
    x_f32_buf_.resize(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < x_f32_buf_.size(); ++i) {
        x_f32_buf_[i] = fp16_bits_to_f32(x_f16[i]);
    }

    // Prepare WHT-128 rotated inputs & build Phase-1 (gate & up) work items
    items_.clear();
    const int n_inter_blks = I / 128;
    const int n_hid_blks   = H / 128;
    for (auto& ae : active_) {
        const int mc = static_cast<int>(ae.tok_rows.size());
        ae.x_rot_gate.resize(static_cast<size_t>(mc) * H);
        ae.x_rot_up.resize(static_cast<size_t>(mc) * H);
        ae.gate_f32.resize(static_cast<size_t>(mc) * I);
        ae.up_f32.resize(static_cast<size_t>(mc) * I);
        ae.inter_rot.resize(static_cast<size_t>(mc) * I);
        ae.y_exp.resize(static_cast<size_t>(mc) * H);

        const uint16_t* gsu = blk.gate_suh.data() + static_cast<size_t>(ae.host_slot) * H;
        const uint16_t* usu = blk.up_suh.data()   + static_cast<size_t>(ae.host_slot) * H;
        for (int j = 0; j < mc; ++j) {
            const float* xm = x_f32_buf_.data() + static_cast<size_t>(ae.tok_rows[j]) * H;
            prepare_input_wht128(xm, gsu, H, ae.x_rot_gate.data() + static_cast<size_t>(j) * H);
            prepare_input_wht128(xm, usu, H, ae.x_rot_up.data()   + static_cast<size_t>(j) * H);
        }
        for (int is_up = 0; is_up < 2; ++is_up) {
            for (int b = 0; b < n_inter_blks; ++b) {
                WorkItem wi{};
                wi.blk        = &blk;
                wi.host_slot  = ae.host_slot;
                wi.block_b    = b;
                wi.is_up      = is_up;
                wi.m_count    = mc;
                wi.tok_rows   = ae.tok_rows.data();
                wi.x_rot_gate = ae.x_rot_gate.data();
                wi.x_rot_up   = ae.x_rot_up.data();
                wi.gate_f32   = ae.gate_f32.data();
                wi.up_f32     = ae.up_f32.data();
                items_.push_back(wi);
            }
        }
    }
    dispatch_phase(1);

    // SwiGLU(gate) * up -> WHT-128 rotate for down_proj, then build Phase-2 work items
    items_.clear();
    for (auto& ae : active_) {
        const int mc = static_cast<int>(ae.tok_rows.size());
        const uint16_t* dsu = blk.down_suh.data() + static_cast<size_t>(ae.host_slot) * I;
        for (int j = 0; j < mc; ++j) {
            const float* g = ae.gate_f32.data()  + static_cast<size_t>(j) * I;
            const float* u = ae.up_f32.data()    + static_cast<size_t>(j) * I;
            float* ir      = ae.inter_rot.data() + static_cast<size_t>(j) * I;
            for (int b = 0; b < I; b += 128) {
                for (int i = 0; i < 128; ++i) {
                    const float gv = g[b + i];
                    const float act = (gv / (1.0f + std::exp(-gv))) * u[b + i];
                    ir[b + i] = act * fp16_bits_to_f32(dsu[b + i]);
                }
                had128_inplace(ir + b);
            }
        }
        for (int b = 0; b < n_hid_blks; ++b) {
            WorkItem wi{};
            wi.blk       = &blk;
            wi.host_slot = ae.host_slot;
            wi.block_b   = b;
            wi.m_count   = mc;
            wi.inter_rot = ae.inter_rot.data();
            wi.y_exp     = ae.y_exp.data();
            items_.push_back(wi);
        }
    }
    dispatch_phase(2);

    // Weighted sum into y_out_f32[M, H]
    for (const auto& ae : active_) {
        const int mc = static_cast<int>(ae.tok_rows.size());
        for (int j = 0; j < mc; ++j) {
            const float w = ae.tok_wts[static_cast<size_t>(j)];
            const float* src = ae.y_exp.data() + static_cast<size_t>(j) * H;
            float* dst = y_out_f32 + static_cast<size_t>(ae.tok_rows[static_cast<size_t>(j)]) * H;
            for (int d = 0; d < H; ++d) dst[d] += w * src[d];
        }
    }
    return total_cold_pairs;
}

CpuExl3MoEPool& global_cpu_exl3_pool() {
    static CpuExl3MoEPool pool;
    return pool;
}

} // namespace hf
