#include "photon_adapter.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace hf {

// ============================================================================
// 1. Load Post-L2 PHOTON Adapter (`.hfp`, ~79.6 MiB <= 248 MiB) into StaticGpuArena
// ============================================================================
void PhotonAdapterWeights::load(const std::string& hfp_path, StaticGpuArena& arena, cudaStream_t stream,
                                uint64_t expected_model_fingerprint) {
    std::ifstream f(hfp_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open PHOTON adapter file: " + hfp_path);

    const size_t start_off = arena.used();
    has_fingerprint = false;
    model_fingerprint = 0;
    f.read(reinterpret_cast<char*>(&hdr), sizeof(PhotonHeader));
    const bool is_hfp4 = (std::memcmp(hdr.magic, "HFP4", 4) == 0 && hdr.version == 1);
    const bool is_hfp5 = (std::memcmp(hdr.magic, "HFP5", 4) == 0 && hdr.version == 2);
    if (!is_hfp4 && !is_hfp5) {
        throw std::runtime_error("Invalid PHOTON .hfp header in " + hfp_path);
    }

    std::vector<uint8_t> tmp;
    bool any_nonzero_chunker_mlp = false;
    auto check_nonzero = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (p[i] != 0) { any_nonzero_chunker_mlp = true; return; }
        }
    };
    auto read_gpu = [&](size_t bytes, const char* tag, bool inspect_zero = false) -> void* {
        tmp.resize(bytes);
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error(std::string("Truncated .hfp file reading ") + tag);
        if (inspect_zero && !any_nonzero_chunker_mlp) check_nonzero(tmp.data(), bytes);
        void* d_ptr = arena.alloc(bytes, tag, 256);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), bytes, cudaMemcpyHostToDevice, stream));
        return d_ptr;
    };
    auto load_f32 = [&](size_t n, const char* tag) -> const float* {
        return static_cast<const float*>(read_gpu(n * sizeof(float), tag, false));
    };
    auto load_f16 = [&](size_t n, const char* tag, bool inspect_zero = false) -> const half* {
        return static_cast<const half*>(read_gpu(n * sizeof(half), tag, inspect_zero));
    };
    auto alloc_const_f32 = [&](const std::vector<float>& vals, const char* tag) -> const float* {
        const size_t bytes = vals.size() * sizeof(float);
        void* d_ptr = arena.alloc(bytes, tag, 256);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, vals.data(), bytes, cudaMemcpyHostToDevice, stream));
        return static_cast<const float*>(d_ptr);
    };

    const size_t H  = hdr.hidden_size;      // 2048
    const size_t S  = hdr.num_streams;      // 4
    const size_t C  = hdr.compress_factor;  // 8
    const size_t GD = hdr.chunk_gate_dim;   // 256
    const size_t RD = hdr.chunk_refine_dim; // 512
    const size_t SH = hdr.skip_hidden_dim;  // 1024 or 1536
    const size_t SO = hdr.skip_out_dim;     // 1152

    // 1. Post-L2 Chunker
    collapse_w    = load_f32(S, "ph_collapse_w");
    gate_norm_w   = load_f32(H, "ph_gate_norm");
    gate_w1       = load_f16(GD * H, "ph_gate_w1", true);
    gate_w2       = load_f16(S * GD, "ph_gate_w2", true);
    gate_pos_bias = load_f32(S * C, "ph_gate_pbias");
    for (int s = 0; s < 4; ++s) {
        refine_norm_w[s] = load_f32(H, "ph_ref_norm");
        refine_down[s]   = load_f16(RD * H, "ph_ref_down", true);
        refine_up[s]     = load_f16(H * RD, "ph_ref_up", true);
    }
    chunker_fast_rmspool = !any_nonzero_chunker_mlp;

    // 2. 30x GDN Coarse Jump-Step Gates
    const std::vector<float> default_ceff_one(ModelConfig::GDN_NUM_V_HEADS, 1.0f);
    const std::vector<float> default_ceff_c8(ModelConfig::GDN_NUM_V_HEADS, 4.4f);
    for (int l = 0; l < ModelConfig::NUM_GDN_LAYERS; ++l) {
        gdn_gates[l].decay_mult = load_f32(ModelConfig::GDN_NUM_V_HEADS, "ph_gdn_dmult");
        gdn_gates[l].beta_bias  = load_f32(ModelConfig::GDN_NUM_V_HEADS, "ph_gdn_bbias");
        gdn_gates[l].v_scale    = load_f32(ModelConfig::GDN_NUM_V_HEADS, "ph_gdn_vsc");
        if (is_hfp5) {
            gdn_gates[l].c_eff  = load_f32(ModelConfig::GDN_NUM_V_HEADS, "ph_gdn_ceff");
        } else {
            gdn_gates[l].c_eff  = alloc_const_f32((l < 3) ? default_ceff_one : default_ceff_c8, "ph_gdn_ceff");
        }
    }

    // 3. 10x QSA Layer-2 Skip-KV MLPs (HFP4 pointwise or HFP5 Causal-Conv + Chunk-Diff + Causal-Interp!)
    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
        if (is_hfp5) {
            qsa_skip[q].norm_w       = load_f32(C * H, "ph_skip_norm8");
            qsa_skip[q].pos_bias     = load_f32(C * H, "ph_skip_pbias8");
            qsa_skip[q].conv_w       = load_f32(4 * H, "ph_skip_conv4");
            qsa_skip[q].diff_w       = load_f32(H,     "ph_skip_diffw");
            qsa_skip[q].coarse_alpha = load_f32(C * 3, "ph_skip_calpha");
            qsa_skip[q].w1           = load_f16(SH * H,  "ph_skip_w1");
            qsa_skip[q].w2           = load_f16(SO * SH, "ph_skip_w2");
            qsa_skip[q].skip_hidden  = static_cast<int>(SH);
            qsa_skip[q].is_v3        = true;
        } else {
            qsa_skip[q].norm_w       = load_f32(H, "ph_skip_norm");
            qsa_skip[q].w1           = load_f16(SH * H,  "ph_skip_w1");
            qsa_skip[q].w2           = load_f16(SO * SH, "ph_skip_w2");
            qsa_skip[q].skip_hidden  = static_cast<int>(SH);
            qsa_skip[q].is_v3        = false;
        }
    }

    // Optional trailing 32-byte calibration footer ("HFFP" v1) with checkpoint fingerprint
    PhotonFooter footer{};
    if (f.read(reinterpret_cast<char*>(&footer), sizeof(PhotonFooter)) &&
        std::memcmp(footer.magic, "HFFP", 4) == 0 && footer.version == 1) {
        has_fingerprint = true;
        model_fingerprint = footer.model_fingerprint;
        if (expected_model_fingerprint != 0 && model_fingerprint != 0 &&
            expected_model_fingerprint != model_fingerprint) {
            std::fprintf(stderr,
                         "[PHOTON] WARNING: .hfp checkpoint fingerprint 0x%016llx does not match loaded model "
                         "0x%016llx (consider re-calibrating with `nefon-calibrate-photon`)\n",
                         static_cast<unsigned long long>(model_fingerprint),
                         static_cast<unsigned long long>(expected_model_fingerprint));
        }
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    total_vram_bytes = arena.used() - start_off;
    loaded = true;

    std::fprintf(stderr,
                 "[PHOTON] Loaded Post-L2 %s C=%u adapter from %s: %.2f MiB VRAM (fast_rmspool=%d, fp=%s, budget <= 248.00 MiB)\n",
                 is_hfp5 ? "v3 (HFP5)" : "v2 (HFP4)",
                 hdr.compress_factor, hfp_path.c_str(), double(total_vram_bytes) / (1024.0 * 1024.0),
                 chunker_fast_rmspool ? 1 : 0,
                 has_fingerprint ? "present" : "legacy");
}

namespace {

// ============================================================================
// 2. Post-L2 Chunker CUDA Kernels (C = 8)
// ============================================================================

// Single-launch fused 4-stream collapse -> h_bar [8*M_c, 2048] FP16 + Stream-RMS-Energy-Preserving C=8 pool -> [M_c, 4, 2048] FP32!
// Eliminates 10 redundant cuBLAS GEMMs + 9 intermediate kernel launches per sub-chunk!
__global__ __launch_bounds__(256)
void photon_collapse_and_rmspool_c8_fused_kernel(
    const float* __restrict__ streams_in, // [8*M_c, 4, 2048] FP32
    const float* __restrict__ collapse_w, // [4]
    const float* __restrict__ gate_pbias, // [4, 8]
    half* __restrict__ h_bar_out,         // [8*M_c, 2048] FP16
    float* __restrict__ coarse_out,       // [M_c, 4, 2048] FP32
    int M_c
) {
    constexpr int D = 2048;
    const int m = blockIdx.x;
    if (m >= M_c) return;
    const int tid = threadIdx.x; // 0..255 -> 8 dims/thread
    const int d0 = tid * 8;

    const float cw0 = collapse_w[0], cw1 = collapse_w[1], cw2 = collapse_w[2], cw3 = collapse_w[3];

    __shared__ float s_alpha[4][8];
    if (tid < 4) {
        const int s = tid;
        float g[8];
        float mx = -1e30f;
        for (int r = 0; r < 8; ++r) {
            g[r] = gate_pbias[s * 8 + r];
            if (g[r] > mx) mx = g[r];
        }
        float sm = 0.0f;
        for (int r = 0; r < 8; ++r) { g[r] = expf(g[r] - mx); sm += g[r]; }
        const float inv_s = 1.0f / fmaxf(sm, 1e-12f);
        for (int r = 0; r < 8; ++r) s_alpha[s][r] = g[r] * inv_s;
    }
    __syncthreads();

    // 1. Write exact 1x h_bar_out[8*m + r] while accumulating Stream 0..3 in registers!
    float acc0[8] = {0}, acc1[8] = {0}, acc2[8] = {0}, acc3[8] = {0};
    float tsq0 = 0.0f, tsq1 = 0.0f, tsq2 = 0.0f, tsq3 = 0.0f;

    for (int r = 0; r < 8; ++r) {
        const int t = m * 8 + r;
        const float* base = streams_in + static_cast<size_t>(t) * 4 * D + d0;
        const float4 s0a = *reinterpret_cast<const float4*>(base + 0 * D);
        const float4 s0b = *reinterpret_cast<const float4*>(base + 0 * D + 4);
        const float4 s1a = *reinterpret_cast<const float4*>(base + 1 * D);
        const float4 s1b = *reinterpret_cast<const float4*>(base + 1 * D + 4);
        const float4 s2a = *reinterpret_cast<const float4*>(base + 2 * D);
        const float4 s2b = *reinterpret_cast<const float4*>(base + 2 * D + 4);
        const float4 s3a = *reinterpret_cast<const float4*>(base + 3 * D);
        const float4 s3b = *reinterpret_cast<const float4*>(base + 3 * D + 4);

        half* hd = h_bar_out + static_cast<size_t>(t) * D + d0;
        hd[0] = __float2half(cw0*s0a.x + cw1*s1a.x + cw2*s2a.x + cw3*s3a.x);
        hd[1] = __float2half(cw0*s0a.y + cw1*s1a.y + cw2*s2a.y + cw3*s3a.y);
        hd[2] = __float2half(cw0*s0a.z + cw1*s1a.z + cw2*s2a.z + cw3*s3a.z);
        hd[3] = __float2half(cw0*s0a.w + cw1*s1a.w + cw2*s2a.w + cw3*s3a.w);
        hd[4] = __float2half(cw0*s0b.x + cw1*s1b.x + cw2*s2b.x + cw3*s3b.x);
        hd[5] = __float2half(cw0*s0b.y + cw1*s1b.y + cw2*s2b.y + cw3*s3b.y);
        hd[6] = __float2half(cw0*s0b.z + cw1*s1b.z + cw2*s2b.z + cw3*s3b.z);
        hd[7] = __float2half(cw0*s0b.w + cw1*s1b.w + cw2*s2b.w + cw3*s3b.w);

        const float a0 = s_alpha[0][r], a1 = s_alpha[1][r], a2 = s_alpha[2][r], a3 = s_alpha[3][r];
        tsq0 += a0 * (s0a.x*s0a.x + s0a.y*s0a.y + s0a.z*s0a.z + s0a.w*s0a.w + s0b.x*s0b.x + s0b.y*s0b.y + s0b.z*s0b.z + s0b.w*s0b.w);
        tsq1 += a1 * (s1a.x*s1a.x + s1a.y*s1a.y + s1a.z*s1a.z + s1a.w*s1a.w + s1b.x*s1b.x + s1b.y*s1b.y + s1b.z*s1b.z + s1b.w*s1b.w);
        tsq2 += a2 * (s2a.x*s2a.x + s2a.y*s2a.y + s2a.z*s2a.z + s2a.w*s2a.w + s2b.x*s2b.x + s2b.y*s2b.y + s2b.z*s2b.z + s2b.w*s2b.w);
        tsq3 += a3 * (s3a.x*s3a.x + s3a.y*s3a.y + s3a.z*s3a.z + s3a.w*s3a.w + s3b.x*s3b.x + s3b.y*s3b.y + s3b.z*s3b.z + s3b.w*s3b.w);

        acc0[0]=fmaf(a0,s0a.x,acc0[0]); acc0[1]=fmaf(a0,s0a.y,acc0[1]); acc0[2]=fmaf(a0,s0a.z,acc0[2]); acc0[3]=fmaf(a0,s0a.w,acc0[3]);
        acc0[4]=fmaf(a0,s0b.x,acc0[4]); acc0[5]=fmaf(a0,s0b.y,acc0[5]); acc0[6]=fmaf(a0,s0b.z,acc0[6]); acc0[7]=fmaf(a0,s0b.w,acc0[7]);
        acc1[0]=fmaf(a1,s1a.x,acc1[0]); acc1[1]=fmaf(a1,s1a.y,acc1[1]); acc1[2]=fmaf(a1,s1a.z,acc1[2]); acc1[3]=fmaf(a1,s1a.w,acc1[3]);
        acc1[4]=fmaf(a1,s1b.x,acc1[4]); acc1[5]=fmaf(a1,s1b.y,acc1[5]); acc1[6]=fmaf(a1,s1b.z,acc1[6]); acc1[7]=fmaf(a1,s1b.w,acc1[7]);
        acc2[0]=fmaf(a2,s2a.x,acc2[0]); acc2[1]=fmaf(a2,s2a.y,acc2[1]); acc2[2]=fmaf(a2,s2a.z,acc2[2]); acc2[3]=fmaf(a2,s2a.w,acc2[3]);
        acc2[4]=fmaf(a2,s2b.x,acc2[4]); acc2[5]=fmaf(a2,s2b.y,acc2[5]); acc2[6]=fmaf(a2,s2b.z,acc2[6]); acc2[7]=fmaf(a2,s2b.w,acc2[7]);
        acc3[0]=fmaf(a3,s3a.x,acc3[0]); acc3[1]=fmaf(a3,s3a.y,acc3[1]); acc3[2]=fmaf(a3,s3a.z,acc3[2]); acc3[3]=fmaf(a3,s3a.w,acc3[3]);
        acc3[4]=fmaf(a3,s3b.x,acc3[4]); acc3[5]=fmaf(a3,s3b.y,acc3[5]); acc3[6]=fmaf(a3,s3b.z,acc3[6]); acc3[7]=fmaf(a3,s3b.w,acc3[7]);
    }

    __shared__ float s_tsq[4][8], s_msq[4][8], s_gain[4];
    auto reduce_gain = [&](int s, const float (&ac)[8], float tsq) {
        float msq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) msq += ac[i] * ac[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsq += __shfl_down_sync(0xFFFFFFFFu, tsq, off);
            msq += __shfl_down_sync(0xFFFFFFFFu, msq, off);
        }
        if ((tid & 31) == 0) {
            s_tsq[s][tid >> 5] = tsq;
            s_msq[s][tid >> 5] = msq;
        }
    };
    reduce_gain(0, acc0, tsq0);
    reduce_gain(1, acc1, tsq1);
    reduce_gain(2, acc2, tsq2);
    reduce_gain(3, acc3, tsq3);
    __syncthreads();
    if (tid < 4) {
        float tt = 0.0f, mt = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tt += s_tsq[tid][w]; mt += s_msq[tid][w]; }
        const float g = sqrtf(fmaxf(tt, 1e-12f) / fmaxf(mt, 1e-12f));
        s_gain[tid] = fminf(fmaxf(g, 1.0f), 2.2f);
    }
    __syncthreads();

    auto write_stream = [&](int s, const float (&ac)[8]) {
        const float g = s_gain[s];
        float* dst = coarse_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
        *reinterpret_cast<float4*>(dst)     = make_float4(ac[0]*g, ac[1]*g, ac[2]*g, ac[3]*g);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(ac[4]*g, ac[5]*g, ac[6]*g, ac[7]*g);
    };
    write_stream(0, acc0);
    write_stream(1, acc1);
    write_stream(2, acc2);
    write_stream(3, acc3);
}

// Collapse 4 streams -> h_bar [N, 2048] FP16 + RMSNorm(h_bar) * gate_norm_w -> h_bar_norm [N, 2048] FP16
__global__ __launch_bounds__(256)
void photon_collapse_and_rmsnorm_kernel(
    const float* __restrict__ streams_in, // [N, 4, 2048] FP32
    const float* __restrict__ collapse_w, // [4]
    const float* __restrict__ gate_norm_w,// [2048]
    half* __restrict__ h_bar_out,         // [N, 2048] FP16
    half* __restrict__ h_bar_norm_out,    // [N, 2048] FP16
    int N
) {
    constexpr int D = 2048;
    const int t = blockIdx.x;
    if (t >= N) return;
    const int tid = threadIdx.x; // 0..255 -> 8 elems/thread
    const int d0 = tid * 8;

    const float cw0 = collapse_w[0], cw1 = collapse_w[1], cw2 = collapse_w[2], cw3 = collapse_w[3];
    const float* base = streams_in + static_cast<size_t>(t) * 4 * D;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = d0 + i;
        float val = cw0 * base[0 * D + d] + cw1 * base[1 * D + d]
                  + cw2 * base[2 * D + d] + cw3 * base[3 * D + d];
        v[i] = val;
        sq += val * val;
        h_bar_out[static_cast<size_t>(t) * D + d] = __float2half(val);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = d0 + i;
        h_bar_norm_out[static_cast<size_t>(t) * D + d] = __float2half(v[i] * inv * gate_norm_w[d]);
    }
}

__global__ __launch_bounds__(256)
void photon_silu_f16_inplace_kernel(half* __restrict__ x, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(x[i]);
    x[i] = __float2half(v / (1.0f + __expf(-v)));
}

// Per-stream C=8 content-gated weighted pool + RMSNorm prep for bottleneck refinement
template <typename GateT = float>
__global__ __launch_bounds__(256)
void photon_gated_pool_c8_stream_kernel(
    const float* __restrict__ streams_in,   // [8*M_c, 4, 2048] FP32
    const GateT* __restrict__ gate_logits,  // [8*M_c, 4] FP32 or FP16
    const float* __restrict__ gate_pbias,   // [4, 8] FP32
    const float* __restrict__ ref_norm_w,   // [2048] FP32 for stream `s`
    float* __restrict__ coarse_out,         // [M_c, 4, 2048] FP32
    half* __restrict__ coarse_norm_s,       // [M_c, 2048] FP16 for stream `s`
    int M_c,
    int s
) {
    constexpr int D = 2048;
    const int m = blockIdx.x;
    if (m >= M_c) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;

    __shared__ float s_alpha[8];
    if (tid == 0) {
        float g[8];
        float mx = -1e30f;
        for (int r = 0; r < 8; ++r) {
            const float gl = [&]() -> float {
                if constexpr (std::is_same_v<GateT, half>) {
                    return __half2float(gate_logits[static_cast<size_t>(m * 8 + r) * 4 + s]);
                } else {
                    return gate_logits[static_cast<size_t>(m * 8 + r) * 4 + s];
                }
            }();
            g[r] = gl + gate_pbias[s * 8 + r];
            if (g[r] > mx) mx = g[r];
        }
        float sm = 0.0f;
        for (int r = 0; r < 8; ++r) { g[r] = expf(g[r] - mx); sm += g[r]; }
        float inv_s = 1.0f / fmaxf(sm, 1e-12f);
        for (int r = 0; r < 8; ++r) s_alpha[r] = g[r] * inv_s;
    }
    __syncthreads();

    float acc[8] = {0,0,0,0,0,0,0,0};
    float tok_sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float a = s_alpha[r];
        const float* src = streams_in + (static_cast<size_t>(m * 8 + r) * 4 + s) * D + d0;
        float4 v0 = *reinterpret_cast<const float4*>(src);
        float4 v1 = *reinterpret_cast<const float4*>(src + 4);
        tok_sq += a * (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                     + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
        acc[0] = fmaf(a, v0.x, acc[0]); acc[1] = fmaf(a, v0.y, acc[1]);
        acc[2] = fmaf(a, v0.z, acc[2]); acc[3] = fmaf(a, v0.w, acc[3]);
        acc[4] = fmaf(a, v1.x, acc[4]); acc[5] = fmaf(a, v1.y, acc[5]);
        acc[6] = fmaf(a, v1.z, acc[6]); acc[7] = fmaf(a, v1.w, acc[7]);
    }

    float mean_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mean_sq += acc[i] * acc[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tok_sq  += __shfl_down_sync(0xFFFFFFFFu, tok_sq, off);
        mean_sq += __shfl_down_sync(0xFFFFFFFFu, mean_sq, off);
    }
    __shared__ float s_tsq[8], s_msq[8];
    if ((tid & 31) == 0) { s_tsq[tid >> 5] = tok_sq; s_msq[tid >> 5] = mean_sq; }
    __syncthreads();
    if (tid == 0) {
        float tt = 0.0f, mt = 0.0f;
        for (int w = 0; w < 8; ++w) { tt += s_tsq[w]; mt += s_msq[w]; }
        float gain = sqrtf(fmaxf(tt, 1e-12f) / fmaxf(mt, 1e-12f));
        s_tsq[0] = fminf(fmaxf(gain, 1.0f), 2.2f);
    }
    __syncthreads();
    const float rms_gain = s_tsq[0];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= rms_gain;

    float* dst_c = coarse_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
    *reinterpret_cast<float4*>(dst_c)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst_c + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq += acc[i] * acc[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];
    half* dst_n = coarse_norm_s + static_cast<size_t>(m) * D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst_n[i] = __float2half(acc[i] * inv * ref_norm_w[d0 + i]);
}

// Add refinement residual [M_c, 2048] FP32/FP16 into stream `s` of coarse_out [M_c, 4, 2048]
template <typename DeltaT = float>
__global__ __launch_bounds__(256)
void photon_add_stream_residual_kernel(
    float* __restrict__ coarse_out,  // [M_c, 4, 2048]
    const DeltaT* __restrict__ delta,// [M_c, 2048]
    int M_c, int s
) {
    constexpr int D = 2048;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M_c) * D;
    if (idx >= total) return;
    const size_t m = idx / D;
    const size_t d = idx % D;
    float dv;
    if constexpr (std::is_same_v<DeltaT, half>) dv = __half2float(delta[idx]);
    else dv = delta[idx];
    coarse_out[(m * 4 + s) * D + d] += dv;
}

// ============================================================================
// 3. Mode A Skip-KV MLP Kernels (Exact Token-Level K, V, Indexer_K!)
// ============================================================================
__global__ __launch_bounds__(256)
void photon_rmsnorm_f16_rows_kernel(
    const half* __restrict__ x_in,   // [T, 2048] FP16
    const float* __restrict__ norm_w,// [2048] FP32
    half* __restrict__ x_out,        // [T, 2048] FP16
    int T
) {
    constexpr int D = 2048;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;

    uint4 raw = *reinterpret_cast<const uint4*>(x_in + static_cast<size_t>(t) * D + d0);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq += v[i] * v[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    half* dst = x_out + static_cast<size_t>(t) * D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = __float2half(v[i] * inv * norm_w[d0 + i]);
}

// HFP5 v3 Skip-KV Prep Kernel: Fuses 4-tap Causal Depthwise Conv1D + 8-token Chunk-Mean Differential
// + RMSNorm + Intra-Chunk Phase-r (t & 7) Scale & Bias in ONE single launch (ZERO extra GEMMs)!
__global__ __launch_bounds__(256)
void photon_skip_v3_conv_diff_rmsnorm_kernel(
    const half* __restrict__ h_bar_full, // [N_tok, 2048] FP16 full window
    const float* __restrict__ conv_w,    // [4, 2048] FP32 (t-3, t-2, t-1, t)
    const float* __restrict__ diff_w,    // [2048] FP32
    const float* __restrict__ norm_w8,   // [8, 2048] FP32
    const float* __restrict__ pos_b8,    // [8, 2048] FP32
    half* __restrict__ x_out,            // [T_tile, 2048] FP16
    int tile_offset,
    int T_tile
) {
    constexpr int D = 2048;
    const int lt = blockIdx.x;
    if (lt >= T_tile) return;
    const int tid = threadIdx.x;
    const int d0  = tid * 8;

    const int t  = tile_offset + lt;
    const int c0 = t & ~7;
    const int r  = t & 7;

    auto load8 = [&](int pos, float (&dst)[8]) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(h_bar_full + static_cast<size_t>(pos) * D + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        dst[0]=f0.x; dst[1]=f0.y; dst[2]=f1.x; dst[3]=f1.y;
        dst[4]=f2.x; dst[5]=f2.y; dst[6]=f3.x; dst[7]=f3.y;
    };

    float cmean[8] = {0,0,0,0,0,0,0,0};
    float cur_h[8];
    for (int j = 0; j < 8; ++j) {
        float tmp[8];
        load8(c0 + j, tmp);
        if (j == r) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) cur_h[i] = tmp[i];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) cmean[i] += tmp[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) cmean[i] *= 0.125f;

    float hm3[8], hm2[8], hm1[8];
    load8((t >= 3) ? (t - 3) : 0, hm3);
    load8((t >= 2) ? (t - 2) : 0, hm2);
    load8((t >= 1) ? (t - 1) : 0, hm1);

    float u[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = d0 + i;
        const float cv = conv_w[0 * D + d] * hm3[i]
                       + conv_w[1 * D + d] * hm2[i]
                       + conv_w[2 * D + d] * hm1[i]
                       + conv_w[3 * D + d] * cur_h[i];
        const float val = cur_h[i] + diff_w[d] * (cur_h[i] - cmean[i]) + cv;
        u[i] = val;
        sq += val * val;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = s_red[0];

    const float* nw = norm_w8 + static_cast<size_t>(r) * D + d0;
    const float* pb = pos_b8  + static_cast<size_t>(r) * D + d0;
    half* dst = x_out + static_cast<size_t>(lt) * D + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = __float2half(u[i] * inv * nw[i] + pb[i]);
    }
}

// Fuse Causal-Interpolated K_coarse_raw + dK[t], apply EXACT k_norm_p1 + EXACT position-(base+t) NEOX RoPE-64,
// quantize per-32-group INT8 K & V, and write into VRAM or Tier-2 Cold KV!
// Grid: (T_tile, 2 KV-heads), 256 threads/CTA
template <typename SkipT = float>
__global__ __launch_bounds__(256)
void photon_skip_kv_fuse_f16_kernel(
    const float* __restrict__ k_coarse_raw,
    const float* __restrict__ v_coarse,
    const SkipT* __restrict__ skip_out,
    const float* __restrict__ k_norm_p1,
    const float* __restrict__ coarse_alpha,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int base_token_pos,
    int tile_token_offset,
    int T_tile
) {
    constexpr int D = 256;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lt = blockIdx.x;
    const int h  = blockIdx.y;
    if (lt >= T_tile) return;
    const int d    = threadIdx.x;
    const int grp  = d >> 5;
    const int lane = d & 31;

    const int rel_t  = tile_token_offset + lt;
    const int m      = rel_t >> 3;
    const int m_prev = (m > 0) ? (m - 1) : 0;
    const int r      = rel_t & 7;
    const int pos    = base_token_pos + rel_t;

    const float ak = coarse_alpha ? coarse_alpha[r * 3 + 0] : 1.0f;
    const float av = coarse_alpha ? coarse_alpha[r * 3 + 1] : 1.0f;
    const float kc = (1.0f - ak) * k_coarse_raw[static_cast<size_t>(m_prev) * 512 + h * D + d]
                   + ak          * k_coarse_raw[static_cast<size_t>(m)      * 512 + h * D + d];
    const float vc = (1.0f - av) * v_coarse[static_cast<size_t>(m_prev) * 512 + h * D + d]
                   + av          * v_coarse[static_cast<size_t>(m)      * 512 + h * D + d];

    auto rd_skip = [&](size_t idx) -> float {
        if constexpr (std::is_same_v<SkipT, half>) return __half2float(skip_out[idx]);
        else return skip_out[idx];
    };
    const float kv = kc + rd_skip(static_cast<size_t>(lt) * 1152 + h * D + d);
    const float vv = vc + rd_skip(static_cast<size_t>(lt) * 1152 + 512 + h * D + d);

    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[R];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }
    const size_t dst = (static_cast<size_t>(lt) * 2 + h) * D + d;
    k_out[dst] = __float2half(kn);
    v_out[dst] = __float2half(vv);
}

template <typename SkipT = float>
__global__ __launch_bounds__(256)
void photon_skip_kv_fuse_quant_store_kernel(
    const float* __restrict__ k_coarse_raw, // [M_c, 512]
    const float* __restrict__ v_coarse,     // [M_c, 512]
    const SkipT* __restrict__ skip_out,     // [T_tile, 1152] (0..511 dK, 512..1023 dV, 1024..1151 dIdxK)
    const float* __restrict__ k_norm_p1,    // [256]
    const float* __restrict__ coarse_alpha, // optional [8, 3] causal left-chunk interp weights (K, V, IdxK)
    int8_t* __restrict__ vram_k,            // [vram_cap, 2, 256]
    int8_t* __restrict__ vram_v,            // [vram_cap, 2, 256]
    half* __restrict__ vram_ks,             // [vram_cap, 2, 8]
    half* __restrict__ vram_vs,             // [vram_cap, 2, 8]
    int vram_cap,
    int8_t* __restrict__ t2_k,              // optional Tier-2 mapped [cold_max, 2, 256]
    int8_t* __restrict__ t2_v,
    half* __restrict__ t2_ks,
    half* __restrict__ t2_vs,
    int t2_cap,
    int base_token_pos,
    int tile_token_offset,
    int T_tile,
    int8_t* __restrict__ t2_ring_k = nullptr,
    int8_t* __restrict__ t2_ring_v = nullptr,
    half* __restrict__ t2_ring_ks = nullptr,
    half* __restrict__ t2_ring_vs = nullptr
) {
    constexpr int D = 256;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lt = blockIdx.x; // 0..T_tile-1
    const int h  = blockIdx.y; // 0..1
    if (lt >= T_tile) return;
    const int d   = threadIdx.x; // 0..255
    const int grp = d >> 5;
    const int lane = d & 31;

    const int rel_t  = tile_token_offset + lt;
    const int m      = rel_t >> 3; // chunk index in 0..M_c-1
    const int m_prev = (m > 0) ? (m - 1) : 0;
    const int r      = rel_t & 7;
    const int pos    = base_token_pos + rel_t;

    const float ak = coarse_alpha ? coarse_alpha[r * 3 + 0] : 1.0f;
    const float av = coarse_alpha ? coarse_alpha[r * 3 + 1] : 1.0f;
    const float kc = (1.0f - ak) * k_coarse_raw[static_cast<size_t>(m_prev) * 512 + h * D + d]
                   + ak          * k_coarse_raw[static_cast<size_t>(m)      * 512 + h * D + d];
    const float vc = (1.0f - av) * v_coarse[static_cast<size_t>(m_prev) * 512 + h * D + d]
                   + av          * v_coarse[static_cast<size_t>(m)      * 512 + h * D + d];

    auto rd_skip = [&](size_t idx) -> float {
        if constexpr (std::is_same_v<SkipT, half>) return __half2float(skip_out[idx]);
        else return skip_out[idx];
    };
    const float kv = kc + rd_skip(static_cast<size_t>(lt) * 1152 + h * D + d);
    const float vv = vc + rd_skip(static_cast<size_t>(lt) * 1152 + 512 + h * D + d);

    // Exact k_norm (+1.0)
    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[R];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    float k_amax = fabsf(kn);
    float v_amax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xFFFFFFFFu, k_amax, off));
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xFFFFFFFFu, v_amax, off));
    }
    const float ks = fmaxf(k_amax / 127.0f, 1e-8f);
    const float vs = fmaxf(v_amax / 127.0f, 1e-8f);
    const int8_t kq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / ks, -127.0f), 127.0f)));
    const int8_t vq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));

    if (pos < vram_cap) {
        const size_t dst = (static_cast<size_t>(pos) * 2 + h) * D + d;
        vram_k[dst] = kq;
        vram_v[dst] = vq;
        if (lane == 0) {
            const size_t sc = (static_cast<size_t>(pos) * 2 + h) * 8 + grp;
            vram_ks[sc] = __float2half(ks);
            vram_vs[sc] = __float2half(vs);
        }
    } else if (t2_k != nullptr && (pos - vram_cap) < t2_cap) {
        const int cpos = pos - vram_cap;
        const size_t dst = (static_cast<size_t>(cpos) * 2 + h) * D + d;
        t2_k[dst] = kq;
        t2_v[dst] = vq;
        if (lane == 0) {
            const size_t sc = (static_cast<size_t>(cpos) * 2 + h) * 8 + grp;
            t2_ks[sc] = __float2half(ks);
            t2_vs[sc] = __float2half(vs);
        }
        if (t2_ring_k != nullptr) {
            const int rpos = pos & Tier2ColdKvPool::LOCAL_RING_MASK;
            const size_t rdst = (static_cast<size_t>(rpos) * 2 + h) * D + d;
            t2_ring_k[rdst] = kq;
            t2_ring_v[rdst] = vq;
            if (lane == 0) {
                const size_t rsc = (static_cast<size_t>(rpos) * 2 + h) * 8 + grp;
                t2_ring_ks[rsc] = __float2half(ks);
                t2_ring_vs[rsc] = __float2half(vs);
            }
        }
    }
}

// Pool every 4 consecutive exact tokens' idx_k_raw = idx_k_coarse[t/8] + dIdxK[t]
// -> exact idx_k_norm_p1 + exact NEOX RoPE at block start position 4*b -> FP16 idx_pool[b]!
// Grid: T_tile / 4 blocks, 128 threads/CTA
template <typename SkipT = float>
__global__ __launch_bounds__(128)
void photon_skip_idx_pool_store_kernel(
    const float* __restrict__ idx_qk_coarse, // [M_c, 640] (raw K at cols 512..639)
    const SkipT* __restrict__ skip_out,      // [T_tile, 1152] (dIdxK at cols 1024..1151)
    const float* __restrict__ idx_k_norm_p1, // [128]
    const float* __restrict__ coarse_alpha,  // optional [8, 3] causal left-chunk interp weights
    half* __restrict__ vram_idx_pool,        // [vram_blocks, 128]
    int vram_blocks,
    half* __restrict__ t2_idx_pool,          // optional [t2_blocks, 128]
    int t2_blocks,
    int base_token_pos,
    int tile_token_offset,
    int num_tile_blocks,
    int8_t* __restrict__ t2_idx_i8 = nullptr,
    half* __restrict__ t2_idx_sc = nullptr,
    int8_t* __restrict__ vram_idx_i8 = nullptr,   // [vram_blocks, 128] INT8 keys (NEFON_QSA_IDX_INT8=1)
    half* __restrict__ vram_idx_scale = nullptr   // [vram_blocks] per-block scales
) {
    constexpr int D = 128;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lb = blockIdx.x;
    if (lb >= num_tile_blocks) return;
    const int d = threadIdx.x; // 0..127

    const int lt0    = lb * 4;
    const int rel_t  = tile_token_offset + lt0;
    const int m      = rel_t >> 3; // all 4 tokens belong to the same 8-token chunk m!
    const int m_prev = (m > 0) ? (m - 1) : 0;
    const int r0     = rel_t & 7;  // 0 or 4
    const int blk    = (base_token_pos + rel_t) >> 2;

    const float ai = coarse_alpha
        ? 0.25f * (coarse_alpha[(r0 + 0) * 3 + 2] + coarse_alpha[(r0 + 1) * 3 + 2]
                 + coarse_alpha[(r0 + 2) * 3 + 2] + coarse_alpha[(r0 + 3) * 3 + 2])
        : 1.0f;
    const float base_k = (1.0f - ai) * idx_qk_coarse[static_cast<size_t>(m_prev) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]
                       + ai          * idx_qk_coarse[static_cast<size_t>(m)      * ModelConfig::QSA_IDX_OUT_DIM + 512 + d];
    auto rd_skip = [&](size_t idx) -> float {
        if constexpr (std::is_same_v<SkipT, half>) return __half2float(skip_out[idx]);
        else return skip_out[idx];
    };
    float avg = base_k + 0.25f * (
        rd_skip(static_cast<size_t>(lt0 + 0) * 1152 + 1024 + d) +
        rd_skip(static_cast<size_t>(lt0 + 1) * 1152 + 1024 + d) +
        rd_skip(static_cast<size_t>(lt0 + 2) * 1152 + 1024 + d) +
        rd_skip(static_cast<size_t>(lt0 + 3) * 1152 + 1024 + d));

    float sq = avg * avg;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    __shared__ float s_k[R];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = avg * s_red[0] * idx_k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float start_pos = float(blk * 4);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(start_pos * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    const int cb = blk - vram_blocks;
    const bool in_vram = (blk < vram_blocks);
    const bool use_vram_i8 = in_vram && (vram_idx_i8 != nullptr);
    const bool use_t2_i8 = !in_vram && (cb >= 0 && cb < t2_blocks) &&
                           (t2_idx_i8 != nullptr && t2_idx_sc != nullptr);
    if (use_vram_i8 || use_t2_i8) {
        float amax = fabsf(kn);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((d & 31) == 0) s_red[d >> 5] = amax;
        __syncthreads();
        const float mx = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        if (use_vram_i8) {
            const float scale = fmaxf(mx / 127.0f, 1e-6f);
            vram_idx_i8[static_cast<size_t>(blk) * D + d] =
                static_cast<int8_t>(rintf(fminf(fmaxf(kn / scale, -127.0f), 127.0f)));
            if (d == 0) vram_idx_scale[blk] = __float2half(scale);
        } else {
            const float scale = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
            t2_idx_i8[static_cast<size_t>(cb) * D + d] =
                static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / scale, -127.0f), 127.0f)));
            if (d == 0) t2_idx_sc[cb] = __float2half(scale);
        }
    } else if (in_vram) {
        if (vram_idx_pool != nullptr) vram_idx_pool[static_cast<size_t>(blk) * D + d] = __float2half(kn);
    } else if (cb >= 0 && cb < t2_blocks && t2_idx_pool != nullptr) {
        t2_idx_pool[static_cast<size_t>(cb) * D + d] = __float2half(kn);
    }
}

// ============================================================================
// 4. Mode B RecGen Compaction Kernel (8 exact KV slots -> 1 compressed summary slot)
// ============================================================================
__global__ __launch_bounds__(256)
void photon_mode_b_compact_kv_safe_kernel(
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    int max_tokens,
    int num_chunks
) {
    constexpr int D = 256;
    const int layer = blockIdx.x; // 0..9
    const int h     = blockIdx.y; // 0..1
    const int d     = threadIdx.x; // 0..255
    const int grp   = d >> 5;
    const int lane  = d & 31;

    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 2 * D;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 2 * 8;
    int8_t* kl  = k_int8  + layer * l_kv_stride;
    int8_t* vl  = v_int8  + layer * l_kv_stride;
    half*   ksl = k_scale + layer * l_sc_stride;
    half*   vsl = v_scale + layer * l_sc_stride;

    // Strictly monotonic m = 0..num_chunks-1 reads [8m..8m+7] and writes [m] (8m >= m -> 100% hazard-free in-place!)
    for (int m = 0; m < num_chunks; ++m) {
        float ka = 0.0f, va = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int pos = m * 8 + r;
            const size_t off = (static_cast<size_t>(pos) * 2 + h) * D + d;
            const size_t sc  = (static_cast<size_t>(pos) * 2 + h) * 8 + grp;
            ka += float(kl[off]) * __half2float(ksl[sc]);
            va += float(vl[off]) * __half2float(vsl[sc]);
        }
        ka *= 0.125f;
        va *= 0.125f;

        float kamax = fabsf(ka), vamax = fabsf(va);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, off));
            vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, off));
        }
        const float ks = fmaxf(kamax / 127.0f, 1e-8f);
        const float vs = fmaxf(vamax / 127.0f, 1e-8f);
        const size_t dst = (static_cast<size_t>(m) * 2 + h) * D + d;
        kl[dst] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(ka / ks, -127.0f), 127.0f)));
        vl[dst] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(va / vs, -127.0f), 127.0f)));
        if (lane == 0) {
            const size_t dsc = (static_cast<size_t>(m) * 2 + h) * 8 + grp;
            ksl[dsc] = __float2half(ks);
            vsl[dsc] = __float2half(vs);
        }
    }
}

__global__ __launch_bounds__(128)
void photon_mode_b_compact_idx_safe_kernel(
    half* __restrict__ idx_pool,
    int max_blocks,
    int num_out_blocks // (num_exact_tokens / 8) / 4
) {
    constexpr int D = 128;
    const int layer = blockIdx.x; // 0..9
    const int d     = threadIdx.x; // 0..127
    half* pl = idx_pool + static_cast<size_t>(layer) * max_blocks * D;

    for (int b = 0; b < num_out_blocks; ++b) {
        float avg = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) avg += __half2float(pl[static_cast<size_t>(b * 8 + r) * D + d]);
        pl[static_cast<size_t>(b) * D + d] = __float2half(avg * 0.125f);
    }
}

// NEFON_QSA_IDX_INT8=1 Mode B compaction: dequantize 8 INT8 blocks, mean-pool, requantize.
__global__ __launch_bounds__(128)
void photon_mode_b_compact_idx_i8_safe_kernel(
    int8_t* __restrict__ idx_pool_i8,
    half* __restrict__ idx_pool_i8_scale,
    int max_blocks,
    int num_out_blocks
) {
    constexpr int D = 128;
    const int layer = blockIdx.x; // 0..9
    const int d     = threadIdx.x; // 0..127
    int8_t* pl = idx_pool_i8 + static_cast<size_t>(layer) * max_blocks * D;
    half*   sl = idx_pool_i8_scale + static_cast<size_t>(layer) * max_blocks;
    __shared__ float s_red[4];

    for (int b = 0; b < num_out_blocks; ++b) {
        float avg = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            avg += static_cast<float>(pl[static_cast<size_t>(b * 8 + r) * D + d]) * __half2float(sl[b * 8 + r]);
        }
        avg *= 0.125f;
        float amax = fabsf(avg);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((d & 31) == 0) s_red[d >> 5] = amax;
        __syncthreads();
        const float scale = fmaxf(fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])) / 127.0f, 1e-6f);
        pl[static_cast<size_t>(b) * D + d] =
            static_cast<int8_t>(rintf(fminf(fmaxf(avg / scale, -127.0f), 127.0f)));
        if (d == 0) sl[b] = __float2half(scale);
        __syncthreads();
    }
}

// ============================================================================
// 5. Issue #24: Post-L2 Surprisal / Hidden-Delta Gate & Mixed 1:1 / 4:1 / 8:1 Chunker
// ============================================================================

// Computes per-8-token-group mean normalized hidden delta:
//   delta[g] = mean_{r=0..7} ( ||h_t - h_{t-1}||_2 / (||h_t||_2 + 1e-6) )
// where t = 8*g + r (t == 0 compares against itself -> 0).
// Grid: N_tok / 8 blocks, 256 threads/CTA (8 dims/thread = 2048).
__global__ __launch_bounds__(256)
void photon_post_l2_surprisal_kernel(
    const half* __restrict__ h_bar_2, // [N_tok, 2048] FP16
    float* __restrict__ delta_out,    // [N_tok / 8] FP32
    int num_groups
) {
    constexpr int D = 2048;
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const int tid = threadIdx.x;
    const int d0  = tid * 8;

    auto load8 = [&](int pos, float (&dst)[8]) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(h_bar_2 + static_cast<size_t>(pos) * D + d0));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        dst[0]=f0.x; dst[1]=f0.y; dst[2]=f1.x; dst[3]=f1.y;
        dst[4]=f2.x; dst[5]=f2.y; dst[6]=f3.x; dst[7]=f3.y;
    };

    float prev[8];
    const int t0 = g * 8;
    load8((t0 > 0) ? (t0 - 1) : 0, prev);

    __shared__ float s_diff[8];
    __shared__ float s_norm[8];
    float sum_ratio = 0.0f;

    for (int r = 0; r < 8; ++r) {
        float cur[8];
        load8(t0 + r, cur);
        float dsq = 0.0f, nsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float df = cur[i] - prev[i];
            dsq += df * df;
            nsq += cur[i] * cur[i];
            prev[i] = cur[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dsq += __shfl_down_sync(0xFFFFFFFFu, dsq, off);
            nsq += __shfl_down_sync(0xFFFFFFFFu, nsq, off);
        }
        if ((tid & 31) == 0) {
            s_diff[tid >> 5] = dsq;
            s_norm[tid >> 5] = nsq;
        }
        __syncthreads();
        if (tid == 0) {
            float dtot = 0.0f, ntot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { dtot += s_diff[w]; ntot += s_norm[w]; }
            sum_ratio += sqrtf(dtot) / (sqrtf(ntot) + 1e-6f);
        }
        __syncthreads();
    }
    if (tid == 0) {
        delta_out[g] = sum_ratio * 0.125f;
    }
}

// Pools FP16 Post-L2 4-stream tensor [win_tokens, 4, 2048] according to mixed schedule:
//   - span == 1: exact verbatim copy -> zero distortion!
//   - span == 4: RMS-energy-preserving 4->1 weighted pool
//   - span == 8: RMS-energy-preserving 8->1 weighted pool
// Grid: M_sched blocks, 256 threads/CTA (8 dims/thread across all 4 streams).
__global__ __launch_bounds__(256)
void photon_mixed_pool_post_l2_kernel(
    const half* __restrict__ h2_streams_f16, // [win_tokens, 4, 2048] FP16
    const float* __restrict__ gate_pbias,    // optional [4, 8] FP32
    const int32_t* __restrict__ step_tok_start, // [M_sched]
    const uint8_t* __restrict__ step_span,   // [M_sched] in {1, 4, 8}
    float* __restrict__ mixed_out,           // [M_sched, 4, 2048] FP32
    int M_sched
) {
    constexpr int D = 2048;
    const int m = blockIdx.x;
    if (m >= M_sched) return;
    const int tid = threadIdx.x;
    const int d0  = tid * 8;

    const int t0   = step_tok_start[m];
    const int span = static_cast<int>(step_span[m]);

    auto load8_h = [&](int tok, int s, float (&dst)[8]) {
        const half* src = h2_streams_f16 + (static_cast<size_t>(tok) * 4 + s) * D + d0;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
        dst[0]=f0.x; dst[1]=f0.y; dst[2]=f1.x; dst[3]=f1.y;
        dst[4]=f2.x; dst[5]=f2.y; dst[6]=f3.x; dst[7]=f3.y;
    };

    if (span <= 1) {
        for (int s = 0; s < 4; ++s) {
            float v[8];
            load8_h(t0, s, v);
            float* dst = mixed_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
            *reinterpret_cast<float4*>(dst)     = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
        return;
    }

    __shared__ float s_alpha[4][8];
    if (tid < 4) {
        const int s = tid;
        float g[8];
        float mx = -1e30f;
        for (int r = 0; r < span; ++r) {
            if (gate_pbias != nullptr) {
                g[r] = (span == 4)
                    ? 0.5f * (gate_pbias[s * 8 + 2 * r] + gate_pbias[s * 8 + 2 * r + 1])
                    : gate_pbias[s * 8 + r];
            } else {
                g[r] = 0.0f;
            }
            if (g[r] > mx) mx = g[r];
        }
        float sm = 0.0f;
        for (int r = 0; r < span; ++r) { g[r] = expf(g[r] - mx); sm += g[r]; }
        const float inv_s = 1.0f / fmaxf(sm, 1e-12f);
        for (int r = 0; r < span; ++r) s_alpha[s][r] = g[r] * inv_s;
    }
    __syncthreads();

    __shared__ float s_tsq[8];
    __shared__ float s_msq[8];
    __shared__ float s_gain;

    for (int s = 0; s < 4; ++s) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        float tsq = 0.0f;
        for (int r = 0; r < span; ++r) {
            float v[8];
            load8_h(t0 + r, s, v);
            const float a = s_alpha[s][r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tsq += a * v[i] * v[i];
                acc[i] = fmaf(a, v[i], acc[i]);
            }
        }
        float msq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) msq += acc[i] * acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tsq += __shfl_down_sync(0xFFFFFFFFu, tsq, off);
            msq += __shfl_down_sync(0xFFFFFFFFu, msq, off);
        }
        if ((tid & 31) == 0) {
            s_tsq[tid >> 5] = tsq;
            s_msq[tid >> 5] = msq;
        }
        __syncthreads();
        if (tid == 0) {
            float tt = 0.0f, mt = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { tt += s_tsq[w]; mt += s_msq[w]; }
            const float g = sqrtf(fmaxf(tt, 1e-12f) / fmaxf(mt, 1e-12f));
            s_gain = fminf(fmaxf(g, 1.0f), 2.2f);
        }
        __syncthreads();
        const float gn = s_gain;
        float* dst = mixed_out + (static_cast<size_t>(m) * 4 + s) * D + d0;
        *reinterpret_cast<float4*>(dst)     = make_float4(acc[0]*gn, acc[1]*gn, acc[2]*gn, acc[3]*gn);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4]*gn, acc[5]*gn, acc[6]*gn, acc[7]*gn);
        __syncthreads();
    }
}

// Mixed 1:1 / 4:1 / 8:1 KV fuse -> FP16 output (for KVarN path)
template <typename SkipT = float>
__global__ __launch_bounds__(256)
void photon_skip_kv_mixed_fuse_f16_kernel(
    const float* __restrict__ k_step_raw,    // [M_sched, 512]
    const float* __restrict__ v_step,        // [M_sched, 512]
    const SkipT* __restrict__ skip_out,      // [T_tile, 1152]
    const int32_t* __restrict__ tok_to_step, // [win_tokens]
    const uint8_t* __restrict__ step_span,   // [M_sched]
    const float* __restrict__ k_norm_p1,     // [256]
    const float* __restrict__ coarse_alpha,  // optional [8, 3]
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int base_token_pos,
    int tile_token_offset,
    int T_tile
) {
    constexpr int D = 256;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lt = blockIdx.x;
    const int h  = blockIdx.y;
    if (lt >= T_tile) return;
    const int d    = threadIdx.x;
    const int grp  = d >> 5;
    const int lane = d & 31;

    const int rel_t  = tile_token_offset + lt;
    const int m      = tok_to_step[rel_t];
    const int span   = static_cast<int>(step_span[m]);
    const int pos    = base_token_pos + rel_t;

    float kv, vv;
    if (span <= 1) {
        kv = k_step_raw[static_cast<size_t>(m) * 512 + h * D + d];
        vv = v_step[static_cast<size_t>(m)     * 512 + h * D + d];
    } else {
        const bool interp_left = (span == 8 && m > 0 && step_span[m - 1] == 8u && coarse_alpha != nullptr);
        const int m_prev = interp_left ? (m - 1) : m;
        const int r = rel_t & 7;
        const float ak = interp_left ? coarse_alpha[r * 3 + 0] : 1.0f;
        const float av = interp_left ? coarse_alpha[r * 3 + 1] : 1.0f;
        const float kc = (1.0f - ak) * k_step_raw[static_cast<size_t>(m_prev) * 512 + h * D + d]
                       + ak          * k_step_raw[static_cast<size_t>(m)      * 512 + h * D + d];
        const float vc = (1.0f - av) * v_step[static_cast<size_t>(m_prev)     * 512 + h * D + d]
                       + av          * v_step[static_cast<size_t>(m)          * 512 + h * D + d];
        auto rd_skip = [&](size_t idx) -> float {
            if constexpr (std::is_same_v<SkipT, half>) return __half2float(skip_out[idx]);
            else return skip_out[idx];
        };
        const float w_skip = (span == 4) ? 0.70f : 1.0f;
        kv = kc + w_skip * rd_skip(static_cast<size_t>(lt) * 1152 + h * D + d);
        vv = vc + w_skip * rd_skip(static_cast<size_t>(lt) * 1152 + 512 + h * D + d);
    }

    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[R];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }
    const size_t dst = (static_cast<size_t>(lt) * 2 + h) * D + d;
    k_out[dst] = __float2half(kn);
    v_out[dst] = __float2half(vv);
}

// Mixed 1:1 / 4:1 / 8:1 KV fuse -> INT8 quant + store (VRAM + Tier-2 + Local Ring)
template <typename SkipT = float>
__global__ __launch_bounds__(256)
void photon_skip_kv_mixed_fuse_quant_store_kernel(
    const float* __restrict__ k_step_raw,
    const float* __restrict__ v_step,
    const SkipT* __restrict__ skip_out,
    const int32_t* __restrict__ tok_to_step,
    const uint8_t* __restrict__ step_span,
    const float* __restrict__ k_norm_p1,
    const float* __restrict__ coarse_alpha,
    int8_t* __restrict__ vram_k,
    int8_t* __restrict__ vram_v,
    half* __restrict__ vram_ks,
    half* __restrict__ vram_vs,
    int vram_cap,
    int8_t* __restrict__ t2_k,
    int8_t* __restrict__ t2_v,
    half* __restrict__ t2_ks,
    half* __restrict__ t2_vs,
    int t2_cap,
    int base_token_pos,
    int tile_token_offset,
    int T_tile,
    int8_t* __restrict__ t2_ring_k = nullptr,
    int8_t* __restrict__ t2_ring_v = nullptr,
    half* __restrict__ t2_ring_ks = nullptr,
    half* __restrict__ t2_ring_vs = nullptr
) {
    constexpr int D = 256;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lt = blockIdx.x;
    const int h  = blockIdx.y;
    if (lt >= T_tile) return;
    const int d    = threadIdx.x;
    const int grp  = d >> 5;
    const int lane = d & 31;

    const int rel_t  = tile_token_offset + lt;
    const int m      = tok_to_step[rel_t];
    const int span   = static_cast<int>(step_span[m]);
    const int pos    = base_token_pos + rel_t;

    float kv, vv;
    if (span <= 1) {
        kv = k_step_raw[static_cast<size_t>(m) * 512 + h * D + d];
        vv = v_step[static_cast<size_t>(m)     * 512 + h * D + d];
    } else {
        const bool interp_left = (span == 8 && m > 0 && step_span[m - 1] == 8u && coarse_alpha != nullptr);
        const int m_prev = interp_left ? (m - 1) : m;
        const int r = rel_t & 7;
        const float ak = interp_left ? coarse_alpha[r * 3 + 0] : 1.0f;
        const float av = interp_left ? coarse_alpha[r * 3 + 1] : 1.0f;
        const float kc = (1.0f - ak) * k_step_raw[static_cast<size_t>(m_prev) * 512 + h * D + d]
                       + ak          * k_step_raw[static_cast<size_t>(m)      * 512 + h * D + d];
        const float vc = (1.0f - av) * v_step[static_cast<size_t>(m_prev)     * 512 + h * D + d]
                       + av          * v_step[static_cast<size_t>(m)          * 512 + h * D + d];
        auto rd_skip = [&](size_t idx) -> float {
            if constexpr (std::is_same_v<SkipT, half>) return __half2float(skip_out[idx]);
            else return skip_out[idx];
        };
        const float w_skip = (span == 4) ? 0.70f : 1.0f;
        kv = kc + w_skip * rd_skip(static_cast<size_t>(lt) * 1152 + h * D + d);
        vv = vc + w_skip * rd_skip(static_cast<size_t>(lt) * 1152 + 512 + h * D + d);
    }

    float sq = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    __shared__ float s_k[R];
    if (lane == 0) s_red[grp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = kv * s_red[0] * k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(pos) * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    float k_amax = fabsf(kn);
    float v_amax = fabsf(vv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xFFFFFFFFu, k_amax, off));
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xFFFFFFFFu, v_amax, off));
    }
    const float ks = fmaxf(k_amax / 127.0f, 1e-8f);
    const float vs = fmaxf(v_amax / 127.0f, 1e-8f);
    const int8_t kq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / ks, -127.0f), 127.0f)));
    const int8_t vq = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(vv / vs, -127.0f), 127.0f)));

    if (pos < vram_cap) {
        const size_t dst = (static_cast<size_t>(pos) * 2 + h) * D + d;
        vram_k[dst] = kq;
        vram_v[dst] = vq;
        if (lane == 0) {
            const size_t sc = (static_cast<size_t>(pos) * 2 + h) * 8 + grp;
            vram_ks[sc] = __float2half(ks);
            vram_vs[sc] = __float2half(vs);
        }
    } else if (t2_k != nullptr && (pos - vram_cap) < t2_cap) {
        const int cpos = pos - vram_cap;
        const size_t dst = (static_cast<size_t>(cpos) * 2 + h) * D + d;
        t2_k[dst] = kq;
        t2_v[dst] = vq;
        if (lane == 0) {
            const size_t sc = (static_cast<size_t>(cpos) * 2 + h) * 8 + grp;
            t2_ks[sc] = __float2half(ks);
            t2_vs[sc] = __float2half(vs);
        }
        if (t2_ring_k != nullptr) {
            const int rpos = pos & Tier2ColdKvPool::LOCAL_RING_MASK;
            const size_t rdst = (static_cast<size_t>(rpos) * 2 + h) * D + d;
            t2_ring_k[rdst] = kq;
            t2_ring_v[rdst] = vq;
            if (lane == 0) {
                const size_t rsc = (static_cast<size_t>(rpos) * 2 + h) * 8 + grp;
                t2_ring_ks[rsc] = __float2half(ks);
                t2_ring_vs[rsc] = __float2half(vs);
            }
        }
    }
}

// Mixed 1:1 / 4:1 / 8:1 4-token Indexer Pool Store
template <typename SkipT = float>
__global__ __launch_bounds__(128)
void photon_skip_idx_pool_mixed_store_kernel(
    const float* __restrict__ idx_qk_step,   // [M_sched, 640] (raw K at cols 512..639)
    const SkipT* __restrict__ skip_out,      // [T_tile, 1152] (dIdxK at cols 1024..1151)
    const int32_t* __restrict__ tok_to_step, // [win_tokens]
    const uint8_t* __restrict__ step_span,   // [M_sched]
    const float* __restrict__ idx_k_norm_p1, // [128]
    const float* __restrict__ coarse_alpha,  // optional [8, 3]
    half* __restrict__ vram_idx_pool,
    int vram_blocks,
    half* __restrict__ t2_idx_pool,
    int t2_blocks,
    int base_token_pos,
    int tile_token_offset,
    int num_tile_blocks,
    int8_t* __restrict__ t2_idx_i8 = nullptr,
    half* __restrict__ t2_idx_sc = nullptr,
    int8_t* __restrict__ vram_idx_i8 = nullptr,
    half* __restrict__ vram_idx_scale = nullptr
) {
    constexpr int D = 128;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int lb = blockIdx.x;
    if (lb >= num_tile_blocks) return;
    const int d = threadIdx.x;

    const int lt0   = lb * 4;
    const int rel_t = tile_token_offset + lt0;
    const int blk   = (base_token_pos + rel_t) >> 2;

    const int m0    = tok_to_step[rel_t];
    const int span0 = static_cast<int>(step_span[m0]);

    float avg = 0.0f;
    if (span0 <= 1) {
        // All 4 tokens of this 4-token block ran at exact 1:1 (since groups are 8-token aligned!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int mk = tok_to_step[rel_t + k];
            avg += idx_qk_step[static_cast<size_t>(mk) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d];
        }
        avg *= 0.25f;
    } else {
        const bool interp_left = (span0 == 8 && m0 > 0 && step_span[m0 - 1] == 8u && coarse_alpha != nullptr);
        const int m_prev = interp_left ? (m0 - 1) : m0;
        const int r0 = rel_t & 7;
        const float ai = interp_left
            ? 0.25f * (coarse_alpha[(r0 + 0) * 3 + 2] + coarse_alpha[(r0 + 1) * 3 + 2] +
                       coarse_alpha[(r0 + 2) * 3 + 2] + coarse_alpha[(r0 + 3) * 3 + 2])
            : 1.0f;
        const float base_k = (1.0f - ai) * idx_qk_step[static_cast<size_t>(m_prev) * ModelConfig::QSA_IDX_OUT_DIM + 512 + d]
                           + ai          * idx_qk_step[static_cast<size_t>(m0)     * ModelConfig::QSA_IDX_OUT_DIM + 512 + d];
        auto rd_skip = [&](size_t idx) -> float {
            if constexpr (std::is_same_v<SkipT, half>) return __half2float(skip_out[idx]);
            else return skip_out[idx];
        };
        const float w_skip = (span0 == 4) ? 0.70f : 1.0f;
        avg = base_k + w_skip * 0.25f * (
            rd_skip(static_cast<size_t>(lt0 + 0) * 1152 + 1024 + d) +
            rd_skip(static_cast<size_t>(lt0 + 1) * 1152 + 1024 + d) +
            rd_skip(static_cast<size_t>(lt0 + 2) * 1152 + 1024 + d) +
            rd_skip(static_cast<size_t>(lt0 + 3) * 1152 + 1024 + d));
    }

    float sq = avg * avg;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[4];
    __shared__ float s_k[R];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float kn = avg * s_red[0] * idx_k_norm_p1[d];
    if (d < R) s_k[d] = kn;
    __syncthreads();
    if (d < R) {
        const int pair = (d < HALF_R) ? d : (d - HALF_R);
        const float start_pos = float(blk * 4);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(start_pos * inv_freq, &sn, &cs);
        kn = (d < HALF_R) ? (s_k[pair] * cs - s_k[pair + HALF_R] * sn)
                          : (s_k[pair + HALF_R] * cs + s_k[pair] * sn);
    }

    const int cb = blk - vram_blocks;
    const bool in_vram = (blk < vram_blocks);
    const bool use_vram_i8 = in_vram && (vram_idx_i8 != nullptr);
    const bool use_t2_i8 = !in_vram && (cb >= 0 && cb < t2_blocks) &&
                           (t2_idx_i8 != nullptr && t2_idx_sc != nullptr);
    if (use_vram_i8 || use_t2_i8) {
        float amax = fabsf(kn);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((d & 31) == 0) s_red[d >> 5] = amax;
        __syncthreads();
        const float mx = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        if (use_vram_i8) {
            const float scale = fmaxf(mx / 127.0f, 1e-6f);
            vram_idx_i8[static_cast<size_t>(blk) * D + d] =
                static_cast<int8_t>(rintf(fminf(fmaxf(kn / scale, -127.0f), 127.0f)));
            if (d == 0) vram_idx_scale[blk] = __float2half(scale);
        } else {
            const float scale = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
            t2_idx_i8[static_cast<size_t>(cb) * D + d] =
                static_cast<int8_t>(__float2int_rn(fminf(fmaxf(kn / scale, -127.0f), 127.0f)));
            if (d == 0) t2_idx_sc[cb] = __float2half(scale);
        }
    } else if (in_vram) {
        if (vram_idx_pool != nullptr) vram_idx_pool[static_cast<size_t>(blk) * D + d] = __float2half(kn);
    } else if (cb >= 0 && cb < t2_blocks && t2_idx_pool != nullptr) {
        t2_idx_pool[static_cast<size_t>(cb) * D + d] = __float2half(kn);
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================
void launch_photon_chunk_post_l2(
    const float* d_streams_in,
    const PhotonAdapterWeights& ph,
    half* d_h_bar_out,
    float* d_coarse_streams_out,
    void* d_scratch,
    cublasHandle_t cublas,
    int N_sub,
    cudaStream_t stream
) {
    if (N_sub <= 0 || (N_sub & 7) != 0) {
        throw std::runtime_error("launch_photon_chunk_post_l2 requires positive multiple-of-8 N_sub");
    }
    const int M_c = N_sub / 8;

    // Ultra-fast single-kernel fused path when chunker MLPs are identity/zero (saves 10 cuBLAS GEMMs per sub-chunk!)
    if (ph.chunker_fast_rmspool) {
        photon_collapse_and_rmspool_c8_fused_kernel<<<M_c, 256, 0, stream>>>(
            d_streams_in, ph.collapse_w, ph.gate_pos_bias, d_h_bar_out, d_coarse_streams_out, M_c);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    ScratchBumpAllocator sb(d_scratch, 64ULL << 20);
    auto* d_hbar_norm = sb.alloc_typed<half>(static_cast<size_t>(N_sub) * 2048);
    auto* d_gate_mid  = sb.alloc_typed<half>(static_cast<size_t>(N_sub) * 256);
#if defined(__HIP_PLATFORM_AMD__)
    // On AMD HIP, FP16 output with FP32 accumulation avoids rocBLAS's slower F16->F32 fallback!
    auto* d_gate_out  = sb.alloc_typed<half>(static_cast<size_t>(N_sub) * 4);
    auto* d_ref_in    = sb.alloc_typed<half>(static_cast<size_t>(M_c) * 2048);
    auto* d_ref_mid   = sb.alloc_typed<half>(static_cast<size_t>(M_c) * 512);
    auto* d_ref_out   = sb.alloc_typed<half>(static_cast<size_t>(M_c) * 2048);
#else
    auto* d_gate_out  = sb.alloc_typed<float>(static_cast<size_t>(N_sub) * 4);
    auto* d_ref_in    = sb.alloc_typed<half>(static_cast<size_t>(M_c) * 2048);
    auto* d_ref_mid   = sb.alloc_typed<half>(static_cast<size_t>(M_c) * 512);
    auto* d_ref_out   = sb.alloc_typed<float>(static_cast<size_t>(M_c) * 2048);
#endif

    // 1. Collapse 4-stream H^(2) -> h_bar^(2) [N_sub, 2048] + RMSNorm
    photon_collapse_and_rmsnorm_kernel<<<N_sub, 256, 0, stream>>>(
        d_streams_in, ph.collapse_w, ph.gate_norm_w, d_h_bar_out, d_hbar_norm, N_sub);

    // 2. Content-gate MLP: [N_sub, 2048] -> [N_sub, 256] (SiLU) -> [N_sub, 4]
    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 256, N_sub, 2048,
                 &one, ph.gate_w1, CUDA_R_16F, 2048,
                 d_hbar_norm, CUDA_R_16F, 2048,
                 &zero, d_gate_mid, CUDA_R_16F, 256,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    const size_t gate_elems = static_cast<size_t>(N_sub) * 256;
    photon_silu_f16_inplace_kernel<<<(gate_elems + 255) / 256, 256, 0, stream>>>(d_gate_mid, gate_elems);
#if defined(__HIP_PLATFORM_AMD__)
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 4, N_sub, 256,
                 &one, ph.gate_w2, CUDA_R_16F, 256,
                 d_gate_mid, CUDA_R_16F, 256,
                 &zero, d_gate_out, CUDA_R_16F, 4,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 4, N_sub, 256,
                 &one, ph.gate_w2, CUDA_R_16F, 256,
                 d_gate_mid, CUDA_R_16F, 256,
                 &zero, d_gate_out, CUDA_R_32F, 4,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif

    // 3. Per-stream C=8 content-gated pooling + bottleneck refinement (2048 -> 512 SiLU -> 2048)
    for (int s = 0; s < 4; ++s) {
#if defined(__HIP_PLATFORM_AMD__)
        photon_gated_pool_c8_stream_kernel<half><<<M_c, 256, 0, stream>>>(
            d_streams_in, d_gate_out, ph.gate_pos_bias, ph.refine_norm_w[s],
            d_coarse_streams_out, d_ref_in, M_c, s);
#else
        photon_gated_pool_c8_stream_kernel<float><<<M_c, 256, 0, stream>>>(
            d_streams_in, d_gate_out, ph.gate_pos_bias, ph.refine_norm_w[s],
            d_coarse_streams_out, d_ref_in, M_c, s);
#endif

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     512, M_c, 2048,
                     &one, ph.refine_down[s], CUDA_R_16F, 2048,
                     d_ref_in, CUDA_R_16F, 2048,
                     &zero, d_ref_mid, CUDA_R_16F, 512,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const size_t mid_elems = static_cast<size_t>(M_c) * 512;
        photon_silu_f16_inplace_kernel<<<(mid_elems + 255) / 256, 256, 0, stream>>>(d_ref_mid, mid_elems);
#if defined(__HIP_PLATFORM_AMD__)
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     2048, M_c, 512,
                     &one, ph.refine_up[s], CUDA_R_16F, 512,
                     d_ref_mid, CUDA_R_16F, 512,
                     &zero, d_ref_out, CUDA_R_16F, 2048,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const size_t out_elems = static_cast<size_t>(M_c) * 2048;
        photon_add_stream_residual_kernel<half><<<(out_elems + 255) / 256, 256, 0, stream>>>(
            d_coarse_streams_out, d_ref_out, M_c, s);
#else
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     2048, M_c, 512,
                     &one, ph.refine_up[s], CUDA_R_16F, 512,
                     d_ref_mid, CUDA_R_16F, 512,
                     &zero, d_ref_out, CUDA_R_32F, 2048,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const size_t out_elems = static_cast<size_t>(M_c) * 2048;
        photon_add_stream_residual_kernel<float><<<(out_elems + 255) / 256, 256, 0, stream>>>(
            d_coarse_streams_out, d_ref_out, M_c, s);
#endif
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_skip_kv_write_mode_a(
    const float* k_coarse_raw,
    const float* v_coarse,
    const float* idx_qk_coarse,
    const half* h_bar_2,
    const PhotonQsaSkipLayer& skip,
    const QSAWeights& qsa,
    int qsa_ord,
    QsaPagedKvCache& kv,
    const Tier2ColdKvPool* tier2,
    int base_token_pos,
    int M_c,
    void* d_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    const int N_tok = M_c * 8;
    const int SH = skip.skip_hidden;
    const int T_TILE = (SH > 1024) ? 1024 : 2048; // multiple of 8 & 4; stays <= 24 MiB scratch!
    ScratchBumpAllocator sb(d_scratch, 48ULL << 20);
    auto* d_xn       = sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 2048);
    auto* d_mid      = sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * SH);
#if defined(__HIP_PLATFORM_AMD__)
    auto* d_skip_out = sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 1152);
#else
    auto* d_skip_out = sb.alloc_typed<float>(static_cast<size_t>(T_TILE) * 1152);
#endif
    half* d_kvarn_k  = (kv.kvarn_mode != kvarn::KVarNMode::OFF) ? sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 512) : nullptr;
    half* d_kvarn_v  = (kv.kvarn_mode != kvarn::KVarNMode::OFF) ? sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 512) : nullptr;

    const size_t l_kv_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 256;
    const size_t l_sc_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 8;
    const int    vram_blocks  = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128;

    int8_t* vram_k   = kv.k_int8   + qsa_ord * l_kv_stride;
    int8_t* vram_v   = kv.v_int8   + qsa_ord * l_kv_stride;
    half*   vram_ks  = kv.k_scale  + qsa_ord * l_sc_stride;
    half*   vram_vs  = kv.v_scale  + qsa_ord * l_sc_stride;
    const bool idx_i8 = (kv.idx_pool_i8 != nullptr);
    int8_t* vram_idx_i8    = idx_i8 ? (kv.idx_pool_i8 + qsa_ord * l_idx_stride) : nullptr;
    half*   vram_idx_scale = idx_i8 ? (kv.idx_pool_i8_scale + qsa_ord * static_cast<size_t>(vram_blocks)) : nullptr;
    half*   vram_idx       = idx_i8 ? nullptr : (kv.idx_pool + qsa_ord * l_idx_stride);

    int8_t* t2_k   = nullptr;
    int8_t* t2_v   = nullptr;
    half*   t2_ks  = nullptr;
    half*   t2_vs  = nullptr;
    half*   t2_idx = nullptr;
    int8_t* t2_idx_i8 = nullptr;
    half*   t2_idx_sc = nullptr;
    int8_t* t2_rk  = nullptr;
    int8_t* t2_rv  = nullptr;
    half*   t2_rks = nullptr;
    half*   t2_rvs = nullptr;
    int t2_cap = 0, t2_blocks = 0;
    if (tier2 && tier2->enabled) {
        t2_cap    = tier2->cold_max_tokens;
        t2_blocks = t2_cap / 4;
        t2_k   = tier2->d_k_int8   + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 256;
        t2_v   = tier2->d_v_int8   + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 256;
        t2_ks  = tier2->d_k_scale  + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 8;
        t2_vs  = tier2->d_v_scale  + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 8;
        t2_idx = tier2->d_idx_pool + static_cast<size_t>(qsa_ord) * t2_blocks * 128;
        if (tier2->has_vram_idx_i8 && tier2->d_idx_i8 != nullptr && tier2->d_idx_sc != nullptr) {
            t2_idx_i8 = tier2->d_idx_i8 + static_cast<size_t>(qsa_ord) * t2_blocks * 128;
            t2_idx_sc = tier2->d_idx_sc + static_cast<size_t>(qsa_ord) * t2_blocks;
        }
        if (tier2->d_ring_k != nullptr) {
            t2_rk  = tier2->d_ring_k  + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 256;
            t2_rv  = tier2->d_ring_v  + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 256;
            t2_rks = tier2->d_ring_ks + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 8;
            t2_rvs = tier2->d_ring_vs + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 8;
        }
    }

    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;

    for (int off = 0; off < N_tok; off += T_TILE) {
        const int cur = std::min(T_TILE, N_tok - off);

        if (skip.is_v3) {
            photon_skip_v3_conv_diff_rmsnorm_kernel<<<cur, 256, 0, stream>>>(
                h_bar_2, skip.conv_w, skip.diff_w, skip.norm_w, skip.pos_bias, d_xn, off, cur);
        } else {
            photon_rmsnorm_f16_rows_kernel<<<cur, 256, 0, stream>>>(
                h_bar_2 + static_cast<size_t>(off) * 2048, skip.norm_w, d_xn, cur);
        }

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     SH, cur, 2048,
                     &one, skip.w1, CUDA_R_16F, 2048,
                     d_xn, CUDA_R_16F, 2048,
                     &zero, d_mid, CUDA_R_16F, SH,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const size_t mid_n = static_cast<size_t>(cur) * SH;
        photon_silu_f16_inplace_kernel<<<(mid_n + 255) / 256, 256, 0, stream>>>(d_mid, mid_n);

#if defined(__HIP_PLATFORM_AMD__)
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     1152, cur, SH,
                     &one, skip.w2, CUDA_R_16F, SH,
                     d_mid, CUDA_R_16F, SH,
                     &zero, d_skip_out, CUDA_R_16F, 1152,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        const float* c_alpha = skip.is_v3 ? skip.coarse_alpha : nullptr;
        if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
            photon_skip_kv_fuse_f16_kernel<half><<<dim3(cur, 2), 256, 0, stream>>>(
                k_coarse_raw, v_coarse, d_skip_out, qsa.k_norm_p1, c_alpha,
                d_kvarn_k, d_kvarn_v, base_token_pos, off, cur);
            const size_t l_tile_stride = static_cast<size_t>(kv.kvarn_num_tiles) * 2ULL * kv.kvarn_tile_bytes;
            const size_t l_sink_stride = 128ULL * 2ULL * 256ULL;
            const size_t l_tail_stride = 256ULL * 2ULL * 256ULL;
            launch_qsa_kvarn_write_and_flush(
                d_kvarn_k, d_kvarn_v,
                kv.k_kvarn_sink + qsa_ord * l_sink_stride,
                kv.v_kvarn_sink + qsa_ord * l_sink_stride,
                kv.k_kvarn_tail + qsa_ord * l_tail_stride,
                kv.v_kvarn_tail + qsa_ord * l_tail_stride,
                kv.kvarn_tiles  + qsa_ord * l_tile_stride,
                kv.kvarn_rot_scratch,
                cur, base_token_pos + off, nullptr, kv.max_tokens, kv.kvarn_mode, stream);
        } else {
            photon_skip_kv_fuse_quant_store_kernel<half><<<dim3(cur, 2), 256, 0, stream>>>(
                k_coarse_raw, v_coarse, d_skip_out, qsa.k_norm_p1, c_alpha,
                vram_k, vram_v, vram_ks, vram_vs, kv.max_tokens,
                t2_k, t2_v, t2_ks, t2_vs, t2_cap,
                base_token_pos, off, cur,
                t2_rk, t2_rv, t2_rks, t2_rvs);
        }

        photon_skip_idx_pool_store_kernel<half><<<cur / 4, 128, 0, stream>>>(
            idx_qk_coarse, d_skip_out, qsa.idx_k_norm_p1, c_alpha,
            vram_idx, vram_blocks, t2_idx, t2_blocks,
            base_token_pos, off, cur / 4, t2_idx_i8, t2_idx_sc, vram_idx_i8, vram_idx_scale);
#else
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     1152, cur, SH,
                     &one, skip.w2, CUDA_R_16F, SH,
                     d_mid, CUDA_R_16F, SH,
                     &zero, d_skip_out, CUDA_R_32F, 1152,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        const float* c_alpha = skip.is_v3 ? skip.coarse_alpha : nullptr;
        if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
            photon_skip_kv_fuse_f16_kernel<float><<<dim3(cur, 2), 256, 0, stream>>>(
                k_coarse_raw, v_coarse, d_skip_out, qsa.k_norm_p1, c_alpha,
                d_kvarn_k, d_kvarn_v, base_token_pos, off, cur);
            const size_t l_tile_stride = static_cast<size_t>(kv.kvarn_num_tiles) * 2ULL * kv.kvarn_tile_bytes;
            const size_t l_sink_stride = 128ULL * 2ULL * 256ULL;
            const size_t l_tail_stride = 256ULL * 2ULL * 256ULL;
            launch_qsa_kvarn_write_and_flush(
                d_kvarn_k, d_kvarn_v,
                kv.k_kvarn_sink + qsa_ord * l_sink_stride,
                kv.v_kvarn_sink + qsa_ord * l_sink_stride,
                kv.k_kvarn_tail + qsa_ord * l_tail_stride,
                kv.v_kvarn_tail + qsa_ord * l_tail_stride,
                kv.kvarn_tiles  + qsa_ord * l_tile_stride,
                kv.kvarn_rot_scratch,
                cur, base_token_pos + off, nullptr, kv.max_tokens, kv.kvarn_mode, stream);
        } else {
            photon_skip_kv_fuse_quant_store_kernel<float><<<dim3(cur, 2), 256, 0, stream>>>(
                k_coarse_raw, v_coarse, d_skip_out, qsa.k_norm_p1, c_alpha,
                vram_k, vram_v, vram_ks, vram_vs, kv.max_tokens,
                t2_k, t2_v, t2_ks, t2_vs, t2_cap,
                base_token_pos, off, cur,
                t2_rk, t2_rv, t2_rks, t2_rvs);
        }

        photon_skip_idx_pool_store_kernel<float><<<cur / 4, 128, 0, stream>>>(
            idx_qk_coarse, d_skip_out, qsa.idx_k_norm_p1, c_alpha,
            vram_idx, vram_blocks, t2_idx, t2_blocks,
            base_token_pos, off, cur / 4, t2_idx_i8, t2_idx_sc, vram_idx_i8, vram_idx_scale);
#endif
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_post_l2_surprisal(
    const half* d_h_bar_2,
    float* d_delta_out,
    int N_tok,
    cudaStream_t stream
) {
    if (N_tok <= 0 || (N_tok & 7) != 0) {
        throw std::runtime_error("launch_photon_post_l2_surprisal requires positive multiple-of-8 N_tok");
    }
    const int num_groups = N_tok / 8;
    photon_post_l2_surprisal_kernel<<<num_groups, 256, 0, stream>>>(d_h_bar_2, d_delta_out, num_groups);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_mixed_pool_post_l2(
    const half* d_h2_streams_f16,
    const float* d_gate_pos_bias,
    const int32_t* d_step_tok_start,
    const uint8_t* d_step_span,
    float* d_mixed_streams_out,
    int M_sched,
    cudaStream_t stream
) {
    if (M_sched <= 0) return;
    photon_mixed_pool_post_l2_kernel<<<M_sched, 256, 0, stream>>>(
        d_h2_streams_f16, d_gate_pos_bias, d_step_tok_start, d_step_span, d_mixed_streams_out, M_sched);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_skip_kv_mixed_write_mode_a(
    const float* k_step_raw,
    const float* v_step,
    const float* idx_qk_step,
    const half* h_bar_2,
    const int32_t* d_tok_to_step,
    const uint8_t* d_step_span,
    const PhotonQsaSkipLayer& skip,
    const QSAWeights& qsa,
    int qsa_ord,
    QsaPagedKvCache& kv,
    const Tier2ColdKvPool* tier2,
    int base_token_pos,
    int win_tokens,
    int M_sched,
    void* d_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream
) {
    (void)M_sched;
    if (win_tokens <= 0 || (win_tokens & 7) != 0) return;
    const int N_tok = win_tokens;
    const int SH = skip.skip_hidden;
    const int T_TILE = (SH > 1024) ? 1024 : 2048;
    ScratchBumpAllocator sb(d_scratch, 48ULL << 20);
    auto* d_xn       = sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 2048);
    auto* d_mid      = sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * SH);
#if defined(__HIP_PLATFORM_AMD__)
    auto* d_skip_out = sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 1152);
#else
    auto* d_skip_out = sb.alloc_typed<float>(static_cast<size_t>(T_TILE) * 1152);
#endif
    half* d_kvarn_k  = (kv.kvarn_mode != kvarn::KVarNMode::OFF) ? sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 512) : nullptr;
    half* d_kvarn_v  = (kv.kvarn_mode != kvarn::KVarNMode::OFF) ? sb.alloc_typed<half>(static_cast<size_t>(T_TILE) * 512) : nullptr;

    const size_t l_kv_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 256;
    const size_t l_sc_stride  = static_cast<size_t>(kv.max_tokens) * 2 * 8;
    const int    vram_blocks  = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    const size_t l_idx_stride = static_cast<size_t>(vram_blocks) * 128;

    int8_t* vram_k   = kv.k_int8   + qsa_ord * l_kv_stride;
    int8_t* vram_v   = kv.v_int8   + qsa_ord * l_kv_stride;
    half*   vram_ks  = kv.k_scale  + qsa_ord * l_sc_stride;
    half*   vram_vs  = kv.v_scale  + qsa_ord * l_sc_stride;
    const bool idx_i8 = (kv.idx_pool_i8 != nullptr);
    int8_t* vram_idx_i8    = idx_i8 ? (kv.idx_pool_i8 + qsa_ord * l_idx_stride) : nullptr;
    half*   vram_idx_scale = idx_i8 ? (kv.idx_pool_i8_scale + qsa_ord * static_cast<size_t>(vram_blocks)) : nullptr;
    half*   vram_idx       = idx_i8 ? nullptr : (kv.idx_pool + qsa_ord * l_idx_stride);

    int8_t* t2_k   = nullptr; int8_t* t2_v   = nullptr;
    half*   t2_ks  = nullptr; half*   t2_vs  = nullptr;
    half*   t2_idx = nullptr; int8_t* t2_idx_i8 = nullptr; half* t2_idx_sc = nullptr;
    int8_t* t2_rk  = nullptr; int8_t* t2_rv  = nullptr;
    half*   t2_rks = nullptr; half*   t2_rvs = nullptr;
    int t2_cap = 0, t2_blocks = 0;
    if (tier2 && tier2->enabled) {
        t2_cap    = tier2->cold_max_tokens;
        t2_blocks = t2_cap / 4;
        t2_k   = tier2->d_k_int8   + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 256;
        t2_v   = tier2->d_v_int8   + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 256;
        t2_ks  = tier2->d_k_scale  + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 8;
        t2_vs  = tier2->d_v_scale  + static_cast<size_t>(qsa_ord) * t2_cap * 2 * 8;
        t2_idx = tier2->d_idx_pool + static_cast<size_t>(qsa_ord) * t2_blocks * 128;
        if (tier2->has_vram_idx_i8 && tier2->d_idx_i8 != nullptr && tier2->d_idx_sc != nullptr) {
            t2_idx_i8 = tier2->d_idx_i8 + static_cast<size_t>(qsa_ord) * t2_blocks * 128;
            t2_idx_sc = tier2->d_idx_sc + static_cast<size_t>(qsa_ord) * t2_blocks;
        }
        if (tier2->d_ring_k != nullptr) {
            t2_rk  = tier2->d_ring_k  + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 256;
            t2_rv  = tier2->d_ring_v  + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 256;
            t2_rks = tier2->d_ring_ks + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 8;
            t2_rvs = tier2->d_ring_vs + static_cast<size_t>(qsa_ord) * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 8;
        }
    }

    cublasSetStream(cublas, stream);
    const float one = 1.0f, zero = 0.0f;

    for (int off = 0; off < N_tok; off += T_TILE) {
        const int cur = std::min(T_TILE, N_tok - off);

        if (skip.is_v3) {
            photon_skip_v3_conv_diff_rmsnorm_kernel<<<cur, 256, 0, stream>>>(
                h_bar_2, skip.conv_w, skip.diff_w, skip.norm_w, skip.pos_bias, d_xn, off, cur);
        } else {
            photon_rmsnorm_f16_rows_kernel<<<cur, 256, 0, stream>>>(
                h_bar_2 + static_cast<size_t>(off) * 2048, skip.norm_w, d_xn, cur);
        }

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     SH, cur, 2048,
                     &one, skip.w1, CUDA_R_16F, 2048,
                     d_xn, CUDA_R_16F, 2048,
                     &zero, d_mid, CUDA_R_16F, SH,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        const size_t mid_n = static_cast<size_t>(cur) * SH;
        photon_silu_f16_inplace_kernel<<<(mid_n + 255) / 256, 256, 0, stream>>>(d_mid, mid_n);

#if defined(__HIP_PLATFORM_AMD__)
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     1152, cur, SH,
                     &one, skip.w2, CUDA_R_16F, SH,
                     d_mid, CUDA_R_16F, SH,
                     &zero, d_skip_out, CUDA_R_16F, 1152,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        using SkipT = half;
#else
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     1152, cur, SH,
                     &one, skip.w2, CUDA_R_16F, SH,
                     d_mid, CUDA_R_16F, SH,
                     &zero, d_skip_out, CUDA_R_32F, 1152,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        using SkipT = float;
#endif
        const float* c_alpha = skip.is_v3 ? skip.coarse_alpha : nullptr;
        if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
            photon_skip_kv_mixed_fuse_f16_kernel<SkipT><<<dim3(cur, 2), 256, 0, stream>>>(
                k_step_raw, v_step, d_skip_out, d_tok_to_step, d_step_span, qsa.k_norm_p1, c_alpha,
                d_kvarn_k, d_kvarn_v, base_token_pos, off, cur);
            const size_t l_tile_stride = static_cast<size_t>(kv.kvarn_num_tiles) * 2ULL * kv.kvarn_tile_bytes;
            const size_t l_sink_stride = 128ULL * 2ULL * 256ULL;
            const size_t l_tail_stride = 256ULL * 2ULL * 256ULL;
            launch_qsa_kvarn_write_and_flush(
                d_kvarn_k, d_kvarn_v,
                kv.k_kvarn_sink + qsa_ord * l_sink_stride,
                kv.v_kvarn_sink + qsa_ord * l_sink_stride,
                kv.k_kvarn_tail + qsa_ord * l_tail_stride,
                kv.v_kvarn_tail + qsa_ord * l_tail_stride,
                kv.kvarn_tiles  + qsa_ord * l_tile_stride,
                kv.kvarn_rot_scratch,
                cur, base_token_pos + off, nullptr, kv.max_tokens, kv.kvarn_mode, stream);
        } else {
            photon_skip_kv_mixed_fuse_quant_store_kernel<SkipT><<<dim3(cur, 2), 256, 0, stream>>>(
                k_step_raw, v_step, d_skip_out, d_tok_to_step, d_step_span, qsa.k_norm_p1, c_alpha,
                vram_k, vram_v, vram_ks, vram_vs, kv.max_tokens,
                t2_k, t2_v, t2_ks, t2_vs, t2_cap,
                base_token_pos, off, cur,
                t2_rk, t2_rv, t2_rks, t2_rvs);
        }

        photon_skip_idx_pool_mixed_store_kernel<SkipT><<<cur / 4, 128, 0, stream>>>(
            idx_qk_step, d_skip_out, d_tok_to_step, d_step_span, qsa.idx_k_norm_p1, c_alpha,
            vram_idx, vram_blocks, t2_idx, t2_blocks,
            base_token_pos, off, cur / 4, t2_idx_i8, t2_idx_sc, vram_idx_i8, vram_idx_scale);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_photon_mode_b_compact(
    QsaPagedKvCache& kv,
    int num_exact_tokens,
    cudaStream_t stream
) {
    if (num_exact_tokens <= 0 || (num_exact_tokens & 31) != 0) return;
    const int num_chunks = num_exact_tokens / 8;
    photon_mode_b_compact_kv_safe_kernel<<<dim3(ModelConfig::NUM_QSA_LAYERS, 2), 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.max_tokens, num_chunks);
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.idx_pool_i8 != nullptr) {
        photon_mode_b_compact_idx_i8_safe_kernel<<<ModelConfig::NUM_QSA_LAYERS, 128, 0, stream>>>(
            kv.idx_pool_i8, kv.idx_pool_i8_scale, max_blocks, num_chunks / 4);
    } else {
        photon_mode_b_compact_idx_safe_kernel<<<ModelConfig::NUM_QSA_LAYERS, 128, 0, stream>>>(
            kv.idx_pool, max_blocks, num_chunks / 4);
    }
    kv.seq_len = num_chunks;
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Issue #25: Checkpoint Fingerprint, `.hfp` Host Serializer/Reader & GPU Calibrator
// ============================================================================
namespace {

inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

__global__ __launch_bounds__(256)
void calib_f16_to_f32_kernel(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ __launch_bounds__(256)
void calib_f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ __launch_bounds__(256)
void calib_silu_fwd_kernel(const float* __restrict__ a, float* __restrict__ z, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = a[i];
    const float s = 1.0f / (1.0f + expf(-x));
    z[i] = x * s;
}

__global__ __launch_bounds__(256)
void calib_silu_bwd_kernel(const float* __restrict__ a, const float* __restrict__ dz,
                           float* __restrict__ da, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = a[i];
    const float s = 1.0f / (1.0f + expf(-x));
    const float ds = s * (1.0f + x * (1.0f - s));
    da[i] = dz[i] * ds;
}

// Compute weighted MSE gradient dY = (2 / (B * SO)) * w_c * (pred - target) and accumulate unweighted squared error.
__global__ __launch_bounds__(256)
void calib_mse_grad_kernel(
    const float* __restrict__ pred,    // [B, SO]
    const float* __restrict__ target,  // [B, SO]
    float* __restrict__ grad_out,      // [B, SO]
    float* __restrict__ mse_acc,       // [1] FP32 atomicAdd (sum of unweighted sq err)
    int B, int SO, float inv_denom
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(B) * static_cast<size_t>(SO);
    float sq = 0.0f;
    if (idx < tot) {
        const int col = static_cast<int>(idx % static_cast<size_t>(SO));
        // Weight dK (0..511) and dIdxK (1024..1151) 1.5x to protect attention recall & KL
        const float cw = (col < 512 || col >= 1024) ? 1.5f : 1.0f;
        const float diff = pred[idx] - target[idx];
        grad_out[idx] = diff * (2.0f * cw * inv_denom);
        sq = diff * diff;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_sq = 0.0f;
        for (int w = 0; w < 8; ++w) tot_sq += s_red[w];
        atomicAdd(mse_acc, tot_sq);
    }
}

__global__ __launch_bounds__(256)
void calib_adamw_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    size_t n,
    float lr,
    float wd,
    float b1,
    float b2,
    float inv_bc1,
    float inv_bc2,
    float grad_clip
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    if (!isfinite(g)) return;
    if (g > grad_clip) g = grad_clip;
    if (g < -grad_clip) g = -grad_clip;
    const float m = b1 * m_buf[i] + (1.0f - b1) * g;
    const float v = b2 * v_buf[i] + (1.0f - b2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    const float m_hat = m * inv_bc1;
    const float v_hat = v * inv_bc2;
    float p = param[i];
    p -= lr * (m_hat / (sqrtf(v_hat) + 1e-8f) + wd * p);
    // Keep weights strictly representable in FP16 range
    p = fminf(fmaxf(p, -32.0f), 32.0f);
    param[i] = p;
}

// Compute residual target Y[t, c] = exact[t, c] - ((1-a)*coarse[m_prev, c] + a*coarse[m, c]) in FP32.
__global__ __launch_bounds__(256)
void calib_build_targets_kernel(
    const half* __restrict__ exact_qsa,    // [N, 1152]
    const half* __restrict__ coarse_qsa,   // [N/8, 1152]
    const float* __restrict__ coarse_alpha,// [8, 3] or nullptr
    float* __restrict__ target_out,        // [N, 1152]
    int N
) {
    constexpr int SO = 1152;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * SO;
    if (idx >= tot) return;
    const int t = static_cast<int>(idx / SO);
    const int c = static_cast<int>(idx % SO);
    const int m = t >> 3;
    const int m_prev = (m > 0) ? (m - 1) : 0;
    const int r = t & 7;
    const int grp = (c < 512) ? 0 : ((c < 1024) ? 1 : 2);
    const float a = coarse_alpha ? coarse_alpha[r * 3 + grp] : 1.0f;
    const float cm = __half2float(coarse_qsa[static_cast<size_t>(m) * SO + c]);
    const float cp = __half2float(coarse_qsa[static_cast<size_t>(m_prev) * SO + c]);
    const float ex = __half2float(exact_qsa[idx]);
    target_out[idx] = ex - ((1.0f - a) * cp + a * cm);
}

// Row-major FP32 GEMM C[M, N] = op(A) * op(B) via cross-backend cublasGemmEx (CUDA + HIP!).
void calib_gemm_f32(
    cublasHandle_t cublas,
    bool trans_a, bool trans_b,
    int M, int N, int K,
    const float* A, int lda,
    const float* B, int ldb,
    float* C, int ldc,
    float alpha = 1.0f, float beta = 0.0f
) {
    // Row-major C[M, N] = A_rm * B_rm  <=>  Col-major C^T[N, M] = B_rm^T * A_rm^T
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmEx(
        cublas, op_b, op_a,
        N, M, K,
        &alpha,
        B, CUDA_R_32F, ldb,
        A, CUDA_R_32F, lda,
        &beta,
        C, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("calib_gemm_f32: cublasGemmEx failed with status " + std::to_string(static_cast<int>(st)));
    }
}

// Solve SPD linear system G[D, D] * X[D, R] = B[D, R] in FP64 via Cholesky L * L^T.
bool solve_spd_cholesky_f64(int D, int R, const std::vector<float>& G_f32,
                            const std::vector<float>& B_f32, double ridge,
                            std::vector<float>& X_out_f32) {
    std::vector<double> L(static_cast<size_t>(D) * D, 0.0);
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = 0.5 * (static_cast<double>(G_f32[static_cast<size_t>(i) * D + j]) +
                              static_cast<double>(G_f32[static_cast<size_t>(j) * D + i]));
            if (i == j) v += ridge;
            L[static_cast<size_t>(i) * D + j] = v;
        }
    }
    for (int j = 0; j < D; ++j) {
        double diag = L[static_cast<size_t>(j) * D + j];
        for (int k = 0; k < j; ++k) {
            const double ljk = L[static_cast<size_t>(j) * D + k];
            diag -= ljk * ljk;
        }
        if (!(diag > 1e-12)) return false;
        const double ljj = std::sqrt(diag);
        L[static_cast<size_t>(j) * D + j] = ljj;
        const double inv_ljj = 1.0 / ljj;
        for (int i = j + 1; i < D; ++i) {
            double s = L[static_cast<size_t>(i) * D + j];
            const double* li = L.data() + static_cast<size_t>(i) * D;
            const double* lj = L.data() + static_cast<size_t>(j) * D;
            for (int k = 0; k < j; ++k) s -= li[k] * lj[k];
            L[static_cast<size_t>(i) * D + j] = s * inv_ljj;
        }
    }
    std::vector<double> Y(static_cast<size_t>(D) * R, 0.0);
    // Forward solve L * Y = B
    for (int i = 0; i < D; ++i) {
        const double* li = L.data() + static_cast<size_t>(i) * D;
        const double inv_lii = 1.0 / li[i];
        double* yi = Y.data() + static_cast<size_t>(i) * R;
        const float* bi = B_f32.data() + static_cast<size_t>(i) * R;
        for (int r = 0; r < R; ++r) yi[r] = static_cast<double>(bi[r]);
        for (int k = 0; k < i; ++k) {
            const double lik = li[k];
            const double* yk = Y.data() + static_cast<size_t>(k) * R;
            for (int r = 0; r < R; ++r) yi[r] -= lik * yk[r];
        }
        for (int r = 0; r < R; ++r) yi[r] *= inv_lii;
    }
    // Backward solve L^T * X = Y
    for (int i = D - 1; i >= 0; --i) {
        const double inv_lii = 1.0 / L[static_cast<size_t>(i) * D + i];
        double* yi = Y.data() + static_cast<size_t>(i) * R;
        for (int k = i + 1; k < D; ++k) {
            const double lki = L[static_cast<size_t>(k) * D + i];
            const double* yk = Y.data() + static_cast<size_t>(k) * R;
            for (int r = 0; r < R; ++r) yi[r] -= lki * yk[r];
        }
        for (int r = 0; r < R; ++r) yi[r] *= inv_lii;
    }
    X_out_f32.resize(static_cast<size_t>(D) * R);
    for (size_t idx = 0; idx < X_out_f32.size(); ++idx) {
        X_out_f32[idx] = static_cast<float>(Y[idx]);
    }
    return true;
}

} // namespace

uint64_t compute_model_fingerprint(const std::string& model_dir) {
    namespace fs = std::filesystem;
    if (model_dir.empty() || !fs::exists(model_dir)) return 0;
    uint64_t h = 14695981039346656037ULL;
    // Hash config.json contents if present
    const fs::path cfg_p = fs::path(model_dir) / "config.json";
    if (fs::is_regular_file(cfg_p)) {
        std::ifstream cf(cfg_p, std::ios::binary);
        std::vector<char> buf((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        h = fnv1a64_update(h, "config.json", 11);
        h = fnv1a64_update(h, buf.data(), buf.size());
    }
    // Hash sorted safetensors/gguf filenames + byte sizes (fast, <1 ms, detects fine-tune & quant changes)
    std::vector<std::pair<std::string, uint64_t>> entries;
    std::error_code ec;
    for (const auto& de : fs::directory_iterator(model_dir, ec)) {
        if (!de.is_regular_file(ec)) continue;
        const std::string fn = de.path().filename().string();
        if (fn.find(".safetensors") != std::string::npos || fn.find(".gguf") != std::string::npos) {
            entries.emplace_back(fn, static_cast<uint64_t>(de.file_size(ec)));
        }
    }
    std::sort(entries.begin(), entries.end());
    for (const auto& e : entries) {
        h = fnv1a64_update(h, e.first.data(), e.first.size());
        h = fnv1a64_update(h, &e.second, sizeof(uint64_t));
    }
    return (h == 0) ? 1ULL : h;
}

PhotonHostAdapter make_default_photon_adapter_hfp5(uint32_t skip_hidden_dim) {
    PhotonHostAdapter ad{};
    ad.is_hfp5 = true;
    std::memcpy(ad.hdr.magic, "HFP5", 4);
    ad.hdr.version          = 2;
    ad.hdr.hidden_size      = ModelConfig::HIDDEN_SIZE;      // 2048
    ad.hdr.num_streams      = ModelConfig::HC_MULT;          // 4
    ad.hdr.compress_factor  = 8;
    ad.hdr.chunk_gate_dim   = 256;
    ad.hdr.chunk_refine_dim = 512;
    ad.hdr.skip_hidden_dim  = skip_hidden_dim;
    ad.hdr.skip_out_dim     = 1152;
    ad.hdr.num_gdn_layers   = ModelConfig::NUM_GDN_LAYERS;   // 30
    ad.hdr.num_qsa_layers   = ModelConfig::NUM_QSA_LAYERS;   // 10

    const size_t H  = ad.hdr.hidden_size;
    const size_t S  = ad.hdr.num_streams;
    const size_t C  = ad.hdr.compress_factor;
    const size_t GD = ad.hdr.chunk_gate_dim;
    const size_t RD = ad.hdr.chunk_refine_dim;
    const size_t SH = ad.hdr.skip_hidden_dim;
    const size_t SO = ad.hdr.skip_out_dim;

    // Fast RMS-preserving pool chunker (zero gate/refine MLPs -> 1-kernel fused pool!)
    ad.collapse_w.assign(S, 0.25f);
    ad.gate_norm_w.assign(H, 1.0f);
    ad.gate_w1.assign(GD * H, 0u);
    ad.gate_w2.assign(S * GD, 0u);
    ad.gate_pos_bias.assign(S * C, 0.0f);
    for (int s = 0; s < 4; ++s) {
        ad.refine_norm_w[s].assign(H, 1.0f);
        ad.refine_down[s].assign(RD * H, 0u);
        ad.refine_up[s].assign(H * RD, 0u);
    }

    // 30x GDN jump-step gates (L0..2 exact 1x; L3..29 C=8 decay_mult=8.0, c_eff=4.4, v_scale=1.0)
    for (int l = 0; l < ModelConfig::NUM_GDN_LAYERS; ++l) {
        ad.gdn_gates[l].decay_mult.assign(ModelConfig::GDN_NUM_V_HEADS, (l < 3) ? 1.0f : 8.0f);
        ad.gdn_gates[l].beta_bias.assign(ModelConfig::GDN_NUM_V_HEADS, 0.0f);
        ad.gdn_gates[l].v_scale.assign(ModelConfig::GDN_NUM_V_HEADS, 1.0f);
        ad.gdn_gates[l].c_eff.assign(ModelConfig::GDN_NUM_V_HEADS, (l < 3) ? 1.0f : 4.4f);
    }

    // 10x QSA Skip-KV layers (HFP5)
    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
        auto& sk = ad.qsa_skip[q];
        sk.norm_w.assign(C * H, 1.0f);
        sk.pos_bias.assign(C * H, 0.0f);
        sk.conv_w.assign(4 * H, 0.0f);
        sk.diff_w.assign(H, 0.25f);
        sk.coarse_alpha.assign(C * 3, 1.0f);
        sk.w1.assign(SH * H, 0u);
        sk.w2.assign(SO * SH, 0u);
    }
    return ad;
}

void save_photon_adapter_hfp(const std::string& path, const PhotonHostAdapter& ad,
                             const PhotonFooter* footer) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot open output .hfp for writing: " + path);

    auto wr = [&](const void* ptr, size_t bytes, const char* tag) {
        f.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error(std::string("Write error serializing .hfp field ") + tag);
    };

    const bool is_hfp5 = (std::memcmp(ad.hdr.magic, "HFP5", 4) == 0 && ad.hdr.version == 2);
    wr(&ad.hdr, sizeof(PhotonHeader), "header");
    wr(ad.collapse_w.data(), ad.collapse_w.size() * sizeof(float), "collapse_w");
    wr(ad.gate_norm_w.data(), ad.gate_norm_w.size() * sizeof(float), "gate_norm_w");
    wr(ad.gate_w1.data(), ad.gate_w1.size() * sizeof(uint16_t), "gate_w1");
    wr(ad.gate_w2.data(), ad.gate_w2.size() * sizeof(uint16_t), "gate_w2");
    wr(ad.gate_pos_bias.data(), ad.gate_pos_bias.size() * sizeof(float), "gate_pos_bias");
    for (int s = 0; s < 4; ++s) {
        wr(ad.refine_norm_w[s].data(), ad.refine_norm_w[s].size() * sizeof(float), "refine_norm_w");
        wr(ad.refine_down[s].data(), ad.refine_down[s].size() * sizeof(uint16_t), "refine_down");
        wr(ad.refine_up[s].data(), ad.refine_up[s].size() * sizeof(uint16_t), "refine_up");
    }
    for (int l = 0; l < ModelConfig::NUM_GDN_LAYERS; ++l) {
        wr(ad.gdn_gates[l].decay_mult.data(), ad.gdn_gates[l].decay_mult.size() * sizeof(float), "gdn_decay_mult");
        wr(ad.gdn_gates[l].beta_bias.data(), ad.gdn_gates[l].beta_bias.size() * sizeof(float), "gdn_beta_bias");
        wr(ad.gdn_gates[l].v_scale.data(), ad.gdn_gates[l].v_scale.size() * sizeof(float), "gdn_v_scale");
        if (is_hfp5) {
            wr(ad.gdn_gates[l].c_eff.data(), ad.gdn_gates[l].c_eff.size() * sizeof(float), "gdn_c_eff");
        }
    }
    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
        const auto& sk = ad.qsa_skip[q];
        if (is_hfp5) {
            wr(sk.norm_w.data(), sk.norm_w.size() * sizeof(float), "skip_norm8");
            wr(sk.pos_bias.data(), sk.pos_bias.size() * sizeof(float), "skip_pbias8");
            wr(sk.conv_w.data(), sk.conv_w.size() * sizeof(float), "skip_conv4");
            wr(sk.diff_w.data(), sk.diff_w.size() * sizeof(float), "skip_diffw");
            wr(sk.coarse_alpha.data(), sk.coarse_alpha.size() * sizeof(float), "skip_calpha");
            wr(sk.w1.data(), sk.w1.size() * sizeof(uint16_t), "skip_w1");
            wr(sk.w2.data(), sk.w2.size() * sizeof(uint16_t), "skip_w2");
        } else {
            wr(sk.norm_w.data(), sk.norm_w.size() * sizeof(float), "skip_norm");
            wr(sk.w1.data(), sk.w1.size() * sizeof(uint16_t), "skip_w1");
            wr(sk.w2.data(), sk.w2.size() * sizeof(uint16_t), "skip_w2");
        }
    }
    if (footer != nullptr) {
        wr(footer, sizeof(PhotonFooter), "footer");
    }
    f.flush();
    if (!f) throw std::runtime_error("Failed flushing .hfp file: " + path);
}

void read_photon_adapter_hfp(const std::string& path, PhotonHostAdapter& out,
                             PhotonFooter* footer_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open .hfp file for reading: " + path);

    out = PhotonHostAdapter{};
    f.read(reinterpret_cast<char*>(&out.hdr), sizeof(PhotonHeader));
    const bool is_hfp4 = (std::memcmp(out.hdr.magic, "HFP4", 4) == 0 && out.hdr.version == 1);
    const bool is_hfp5 = (std::memcmp(out.hdr.magic, "HFP5", 4) == 0 && out.hdr.version == 2);
    if (!f || (!is_hfp4 && !is_hfp5)) {
        throw std::runtime_error("Invalid PHOTON .hfp header in " + path);
    }
    out.is_hfp5 = is_hfp5;

    auto rd_f32 = [&](std::vector<float>& v, size_t n, const char* tag) {
        v.resize(n);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
        if (!f) throw std::runtime_error(std::string("Truncated .hfp reading ") + tag);
    };
    auto rd_u16 = [&](std::vector<uint16_t>& v, size_t n, const char* tag) {
        v.resize(n);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(uint16_t)));
        if (!f) throw std::runtime_error(std::string("Truncated .hfp reading ") + tag);
    };

    const size_t H  = out.hdr.hidden_size;
    const size_t S  = out.hdr.num_streams;
    const size_t C  = out.hdr.compress_factor;
    const size_t GD = out.hdr.chunk_gate_dim;
    const size_t RD = out.hdr.chunk_refine_dim;
    const size_t SH = out.hdr.skip_hidden_dim;
    const size_t SO = out.hdr.skip_out_dim;

    rd_f32(out.collapse_w, S, "collapse_w");
    rd_f32(out.gate_norm_w, H, "gate_norm_w");
    rd_u16(out.gate_w1, GD * H, "gate_w1");
    rd_u16(out.gate_w2, S * GD, "gate_w2");
    rd_f32(out.gate_pos_bias, S * C, "gate_pos_bias");
    for (int s = 0; s < 4; ++s) {
        rd_f32(out.refine_norm_w[s], H, "refine_norm_w");
        rd_u16(out.refine_down[s], RD * H, "refine_down");
        rd_u16(out.refine_up[s], H * RD, "refine_up");
    }
    for (int l = 0; l < ModelConfig::NUM_GDN_LAYERS; ++l) {
        rd_f32(out.gdn_gates[l].decay_mult, ModelConfig::GDN_NUM_V_HEADS, "gdn_decay_mult");
        rd_f32(out.gdn_gates[l].beta_bias, ModelConfig::GDN_NUM_V_HEADS, "gdn_beta_bias");
        rd_f32(out.gdn_gates[l].v_scale, ModelConfig::GDN_NUM_V_HEADS, "gdn_v_scale");
        if (is_hfp5) {
            rd_f32(out.gdn_gates[l].c_eff, ModelConfig::GDN_NUM_V_HEADS, "gdn_c_eff");
        } else {
            out.gdn_gates[l].c_eff.assign(ModelConfig::GDN_NUM_V_HEADS, (l < 3) ? 1.0f : 4.4f);
        }
    }
    for (int q = 0; q < ModelConfig::NUM_QSA_LAYERS; ++q) {
        auto& sk = out.qsa_skip[q];
        if (is_hfp5) {
            rd_f32(sk.norm_w, C * H, "skip_norm8");
            rd_f32(sk.pos_bias, C * H, "skip_pbias8");
            rd_f32(sk.conv_w, 4 * H, "skip_conv4");
            rd_f32(sk.diff_w, H, "skip_diffw");
            rd_f32(sk.coarse_alpha, C * 3, "skip_calpha");
            rd_u16(sk.w1, SH * H, "skip_w1");
            rd_u16(sk.w2, SO * SH, "skip_w2");
        } else {
            rd_f32(sk.norm_w, H, "skip_norm");
            rd_u16(sk.w1, SH * H, "skip_w1");
            rd_u16(sk.w2, SO * SH, "skip_w2");
        }
    }
    if (footer_out != nullptr) {
        std::memset(footer_out, 0, sizeof(PhotonFooter));
        PhotonFooter tmp{};
        if (f.read(reinterpret_cast<char*>(&tmp), sizeof(PhotonFooter)) &&
            std::memcmp(tmp.magic, "HFFP", 4) == 0 && tmp.version == 1) {
            *footer_out = tmp;
        }
    }
}

PhotonSkipCalibMetrics calibrate_photon_qsa_skip_layer_gpu(
    int N_tokens,
    const uint16_t* h_hbar2_f16,
    const uint16_t* h_exact_qsa_f16,
    const uint16_t* h_coarse_qsa_f16,
    PhotonHostQsaSkip& skip,
    int skip_hidden,
    bool is_v3,
    int adam_steps,
    int batch_size,
    float lr,
    float ridge_lambda,
    float weight_decay,
    uint32_t seed,
    cudaStream_t stream
) {
    constexpr int H  = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int SO = 1152;
    if (N_tokens <= 0 || (N_tokens & 7) != 0) {
        throw std::runtime_error("calibrate_photon_qsa_skip_layer_gpu requires positive N_tokens multiple of 8");
    }
    const int M_c = N_tokens / 8;
    const int SH = skip_hidden;
    PhotonSkipCalibMetrics met{};

    // 1. Solve closed-form per-phase coarse_alpha[8, 3] on host (fast ~10 ms) & measure raw/interp MSE.
    double raw_sq = 0.0, interp_sq = 0.0;
    auto f16_to_f32_host = [](uint16_t u) -> float {
        half h;
        std::memcpy(static_cast<void*>(&h), &u, sizeof(uint16_t));
        return __half2float(h);
    };
    if (is_v3) {
        double num[8][3] = {}, den[8][3] = {};
        for (int t = 0; t < N_tokens; ++t) {
            const int m = t >> 3;
            const int mp = (m > 0) ? (m - 1) : 0;
            const int r = t & 7;
            const uint16_t* ex = h_exact_qsa_f16 + static_cast<size_t>(t) * SO;
            const uint16_t* cm = h_coarse_qsa_f16 + static_cast<size_t>(m) * SO;
            const uint16_t* cp = h_coarse_qsa_f16 + static_cast<size_t>(mp) * SO;
            for (int c = 0; c < SO; ++c) {
                const double e = f16_to_f32_host(ex[c]);
                const double v1 = f16_to_f32_host(cm[c]);
                const double v0 = f16_to_f32_host(cp[c]);
                const double d_raw = e - v1;
                raw_sq += d_raw * d_raw;
                if (m > 0) {
                    const int g = (c < 512) ? 0 : ((c < 1024) ? 1 : 2);
                    const double dv = v1 - v0;
                    num[r][g] += (e - v0) * dv;
                    den[r][g] += dv * dv;
                }
            }
        }
        skip.coarse_alpha.resize(24, 1.0f);
        for (int r = 0; r < 8; ++r) {
            for (int g = 0; g < 3; ++g) {
                float a = (den[r][g] > 1e-8) ? static_cast<float>(num[r][g] / den[r][g]) : 1.0f;
                skip.coarse_alpha[r * 3 + g] = std::clamp(a, 0.50f, 1.00f);
            }
        }
        for (int t = 0; t < N_tokens; ++t) {
            const int m = t >> 3;
            const int mp = (m > 0) ? (m - 1) : 0;
            const int r = t & 7;
            const uint16_t* ex = h_exact_qsa_f16 + static_cast<size_t>(t) * SO;
            const uint16_t* cm = h_coarse_qsa_f16 + static_cast<size_t>(m) * SO;
            const uint16_t* cp = h_coarse_qsa_f16 + static_cast<size_t>(mp) * SO;
            for (int c = 0; c < SO; ++c) {
                const int g = (c < 512) ? 0 : ((c < 1024) ? 1 : 2);
                const double a = skip.coarse_alpha[r * 3 + g];
                const double pred = (1.0 - a) * f16_to_f32_host(cp[c]) + a * f16_to_f32_host(cm[c]);
                const double d = f16_to_f32_host(ex[c]) - pred;
                interp_sq += d * d;
            }
        }
    } else {
        for (int t = 0; t < N_tokens; ++t) {
            const int m = t >> 3;
            const uint16_t* ex = h_exact_qsa_f16 + static_cast<size_t>(t) * SO;
            const uint16_t* cm = h_coarse_qsa_f16 + static_cast<size_t>(m) * SO;
            for (int c = 0; c < SO; ++c) {
                const double d = f16_to_f32_host(ex[c]) - f16_to_f32_host(cm[c]);
                raw_sq += d * d;
            }
        }
        interp_sq = raw_sq;
    }
    met.raw_mse    = static_cast<float>(raw_sq / (static_cast<double>(N_tokens) * SO));
    met.interp_mse = static_cast<float>(interp_sq / (static_cast<double>(N_tokens) * SO));

    // 2. Allocate temporary GPU buffers for feature extraction, ridge init & AdamW
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("calibrate_photon_qsa_skip_layer_gpu: cublasCreate failed");
    }
    cublasSetStream(cublas, stream);

    std::vector<void*> gpu_allocs;
    auto galloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&p, bytes == 0 ? 1 : bytes));
        gpu_allocs.push_back(p);
        return p;
    };
    struct Cleanup {
        cublasHandle_t cb;
        std::vector<void*>& ptrs;
        ~Cleanup() {
            for (void* p : ptrs) if (p) (void)cudaFree(p);
            if (cb) cublasDestroy(cb);
        }
    } cleanup{cublas, gpu_allocs};

    half*  d_hbar2   = static_cast<half*>(galloc(static_cast<size_t>(N_tokens) * H * sizeof(half)));
    half*  d_x_f16   = static_cast<half*>(galloc(static_cast<size_t>(N_tokens) * H * sizeof(half)));
    float* d_X       = static_cast<float*>(galloc(static_cast<size_t>(N_tokens) * H * sizeof(float)));
    half*  d_ex_qsa  = static_cast<half*>(galloc(static_cast<size_t>(N_tokens) * SO * sizeof(half)));
    half*  d_co_qsa  = static_cast<half*>(galloc(static_cast<size_t>(M_c) * SO * sizeof(half)));
    float* d_Y       = static_cast<float*>(galloc(static_cast<size_t>(N_tokens) * SO * sizeof(float)));
    float* d_calpha  = is_v3 ? static_cast<float*>(galloc(24 * sizeof(float))) : nullptr;

    HF_CUDA_CHECK(cudaMemcpyAsync(d_hbar2, h_hbar2_f16, static_cast<size_t>(N_tokens) * H * sizeof(half), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_ex_qsa, h_exact_qsa_f16, static_cast<size_t>(N_tokens) * SO * sizeof(half), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_co_qsa, h_coarse_qsa_f16, static_cast<size_t>(M_c) * SO * sizeof(half), cudaMemcpyHostToDevice, stream));
    if (is_v3) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_calpha, skip.coarse_alpha.data(), 24 * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    // Extract EXACT runtime input features X using the identical inference kernel!
    if (is_v3) {
        float* d_nw8 = static_cast<float*>(galloc(8 * H * sizeof(float)));
        float* d_pb8 = static_cast<float*>(galloc(8 * H * sizeof(float)));
        float* d_cw4 = static_cast<float*>(galloc(4 * H * sizeof(float)));
        float* d_dw  = static_cast<float*>(galloc(H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_nw8, skip.norm_w.data(), 8 * H * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_pb8, skip.pos_bias.data(), 8 * H * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cw4, skip.conv_w.data(), 4 * H * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_dw,  skip.diff_w.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream));
        photon_skip_v3_conv_diff_rmsnorm_kernel<<<N_tokens, 256, 0, stream>>>(
            d_hbar2, d_cw4, d_dw, d_nw8, d_pb8, d_x_f16, 0, N_tokens);
    } else {
        float* d_nw = static_cast<float*>(galloc(H * sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_nw, skip.norm_w.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream));
        photon_rmsnorm_f16_rows_kernel<<<N_tokens, 256, 0, stream>>>(d_hbar2, d_nw, d_x_f16, N_tokens);
    }
    const size_t x_elems = static_cast<size_t>(N_tokens) * H;
    calib_f16_to_f32_kernel<<<static_cast<unsigned>((x_elems + 255) / 256), 256, 0, stream>>>(d_x_f16, d_X, x_elems);
    const size_t y_elems = static_cast<size_t>(N_tokens) * SO;
    calib_build_targets_kernel<<<static_cast<unsigned>((y_elems + 255) / 256), 256, 0, stream>>>(
        d_ex_qsa, d_co_qsa, d_calpha, d_Y, N_tokens);

    // 3. Initialize W1 [SH, H] and W2 [SO, SH] (detect cold-start zero vs warm-start)
    bool has_warm_w1 = false, has_warm_w2 = false;
    for (uint16_t u : skip.w1) { if (u != 0u) { has_warm_w1 = true; break; } }
    for (uint16_t u : skip.w2) { if (u != 0u) { has_warm_w2 = true; break; } }

    std::vector<float> h_w1(static_cast<size_t>(SH) * H);
    std::vector<float> h_w2(static_cast<size_t>(SO) * SH, 0.0f);
    if (has_warm_w1) {
        for (size_t i = 0; i < h_w1.size(); ++i) h_w1[i] = f16_to_f32_host(skip.w1[i]);
    } else {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, std::sqrt(2.0f / static_cast<float>(H)));
        for (float& v : h_w1) v = nd(rng);
    }
    if (has_warm_w2) {
        for (size_t i = 0; i < h_w2.size(); ++i) h_w2[i] = f16_to_f32_host(skip.w2[i]);
    }

    float* d_W1   = static_cast<float*>(galloc(static_cast<size_t>(SH) * H * sizeof(float)));
    float* d_W2   = static_cast<float*>(galloc(static_cast<size_t>(SO) * SH * sizeof(float)));
    float* d_gW1  = static_cast<float*>(galloc(static_cast<size_t>(SH) * H * sizeof(float)));
    float* d_gW2  = static_cast<float*>(galloc(static_cast<size_t>(SO) * SH * sizeof(float)));
    float* d_mW1  = static_cast<float*>(galloc(static_cast<size_t>(SH) * H * sizeof(float)));
    float* d_vW1  = static_cast<float*>(galloc(static_cast<size_t>(SH) * H * sizeof(float)));
    float* d_mW2  = static_cast<float*>(galloc(static_cast<size_t>(SO) * SH * sizeof(float)));
    float* d_vW2  = static_cast<float*>(galloc(static_cast<size_t>(SO) * SH * sizeof(float)));
    float* d_mse  = static_cast<float*>(galloc(sizeof(float)));

    HF_CUDA_CHECK(cudaMemcpyAsync(d_W1, h_w1.data(), h_w1.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_W2, h_w2.data(), h_w2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_mW1, 0, h_w1.size() * sizeof(float), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_vW1, 0, h_w1.size() * sizeof(float), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_mW2, 0, h_w2.size() * sizeof(float), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_vW2, 0, h_w2.size() * sizeof(float), stream));

    const int B = std::max(64, std::min(batch_size, N_tokens));
    float* d_A    = static_cast<float*>(galloc(static_cast<size_t>(B) * SH * sizeof(float)));
    float* d_Z    = static_cast<float*>(galloc(static_cast<size_t>(B) * SH * sizeof(float)));
    float* d_pred = static_cast<float*>(galloc(static_cast<size_t>(B) * SO * sizeof(float)));
    float* d_dY   = static_cast<float*>(galloc(static_cast<size_t>(B) * SO * sizeof(float)));
    float* d_dZ   = static_cast<float*>(galloc(static_cast<size_t>(B) * SH * sizeof(float)));
    float* d_dA   = static_cast<float*>(galloc(static_cast<size_t>(B) * SH * sizeof(float)));

    auto eval_full_mse = [&](const float* w1_ptr, const float* w2_ptr) -> float {
        HF_CUDA_CHECK(cudaMemsetAsync(d_mse, 0, sizeof(float), stream));
        for (int off = 0; off < N_tokens; off += B) {
            const int cur = std::min(B, N_tokens - off);
            const float* Xb = d_X + static_cast<size_t>(off) * H;
            const float* Yb = d_Y + static_cast<size_t>(off) * SO;
            calib_gemm_f32(cublas, false, true, cur, SH, H, Xb, H, w1_ptr, H, d_A, SH);
            const size_t n_az = static_cast<size_t>(cur) * SH;
            calib_silu_fwd_kernel<<<static_cast<unsigned>((n_az + 255) / 256), 256, 0, stream>>>(d_A, d_Z, n_az);
            calib_gemm_f32(cublas, false, true, cur, SO, SH, d_Z, SH, w2_ptr, SH, d_pred, SO);
            const size_t n_py = static_cast<size_t>(cur) * SO;
            calib_mse_grad_kernel<<<static_cast<unsigned>((n_py + 255) / 256), 256, 0, stream>>>(
                d_pred, Yb, d_dY, d_mse, cur, SO, 1.0f / static_cast<float>(n_py));
        }
        float tot_sq = 0.0f;
        HF_CUDA_CHECK(cudaMemcpyAsync(&tot_sq, d_mse, sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return tot_sq / (static_cast<float>(N_tokens) * static_cast<float>(SO));
    };

    if (has_warm_w1 && has_warm_w2) {
        met.warm_mse = eval_full_mse(d_W1, d_W2);
    }

    // 4. Closed-form cuBLAS/hipBLAS Ridge-Regression Initializer: (Z^T Z + lambda*I) W2^T = Z^T Y
    {
        float* d_G = static_cast<float*>(galloc(static_cast<size_t>(SH) * SH * sizeof(float)));
        float* d_B = static_cast<float*>(galloc(static_cast<size_t>(SH) * SO * sizeof(float)));
        HF_CUDA_CHECK(cudaMemsetAsync(d_G, 0, static_cast<size_t>(SH) * SH * sizeof(float), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(d_B, 0, static_cast<size_t>(SH) * SO * sizeof(float), stream));
        for (int off = 0; off < N_tokens; off += B) {
            const int cur = std::min(B, N_tokens - off);
            const float* Xb = d_X + static_cast<size_t>(off) * H;
            const float* Yb = d_Y + static_cast<size_t>(off) * SO;
            calib_gemm_f32(cublas, false, true, cur, SH, H, Xb, H, d_W1, H, d_A, SH);
            const size_t n_az = static_cast<size_t>(cur) * SH;
            calib_silu_fwd_kernel<<<static_cast<unsigned>((n_az + 255) / 256), 256, 0, stream>>>(d_A, d_Z, n_az);
            calib_gemm_f32(cublas, true, false, SH, SH, cur, d_Z, SH, d_Z, SH, d_G, SH, 1.0f, 1.0f);
            calib_gemm_f32(cublas, true, false, SH, SO, cur, d_Z, SH, Yb,  SO, d_B, SO, 1.0f, 1.0f);
        }
        std::vector<float> h_G(static_cast<size_t>(SH) * SH);
        std::vector<float> h_B(static_cast<size_t>(SH) * SO);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_G.data(), d_G, h_G.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_B.data(), d_B, h_B.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        // Scale ridge regularization proportionally to mean diagonal of Z^T Z for scale-invariance.
        // On warm-start, use proximal Tikhonov regularization toward W2_warm:
        //   (Z^T Z + lambda_prox * I) W2^T = Z^T Y + lambda_prox * W2_warm^T
        // preserving out-of-distribution generalization along unobserved directions.
        double tr = 0.0;
        for (int i = 0; i < SH; ++i) tr += static_cast<double>(h_G[static_cast<size_t>(i) * SH + i]);
        const double mean_diag = tr / static_cast<double>(SH);
        const double eff_ridge = std::max(
            1e-4,
            static_cast<double>(has_warm_w2 ? std::max(ridge_lambda, 0.25f) : ridge_lambda) * mean_diag);
        if (has_warm_w2) {
            for (int r = 0; r < SH; ++r) {
                for (int c = 0; c < SO; ++c) {
                    h_B[static_cast<size_t>(r) * SO + c] +=
                        static_cast<float>(eff_ridge) * h_w2[static_cast<size_t>(c) * SH + r];
                }
            }
        }
        std::vector<float> h_W2T;
        if (solve_spd_cholesky_f64(SH, SO, h_G, h_B, eff_ridge, h_W2T)) {
            std::vector<float> h_W2_ridge(static_cast<size_t>(SO) * SH);
            for (int r = 0; r < SH; ++r) {
                for (int c = 0; c < SO; ++c) {
                    h_W2_ridge[static_cast<size_t>(c) * SH + r] = h_W2T[static_cast<size_t>(r) * SO + c];
                }
            }
            float* d_W2_cand = static_cast<float*>(galloc(static_cast<size_t>(SO) * SH * sizeof(float)));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_W2_cand, h_W2_ridge.data(), h_W2_ridge.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            const float cand_mse = eval_full_mse(d_W1, d_W2_cand);
            if (!has_warm_w2 || cand_mse < met.warm_mse) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_W2, d_W2_cand, h_W2_ridge.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                met.ridge_mse = cand_mse;
            } else {
                met.ridge_mse = met.warm_mse;
            }
        } else {
            met.ridge_mse = has_warm_w2 ? met.warm_mse : met.interp_mse;
        }
    }

    // 5. Mini-batch GPU AdamW loop refining both W1 & W2 jointly (cosine LR schedule)
    const int n_batches = std::max(1, (N_tokens + B - 1) / B);
    std::mt19937 step_rng(seed ^ 0xA5A55A5Au);
    const float b1 = 0.9f, b2 = 0.999f;
    float b1_pow = 1.0f, b2_pow = 1.0f;
    const size_t n_w1 = static_cast<size_t>(SH) * H;
    const size_t n_w2 = static_cast<size_t>(SO) * SH;

    for (int step = 0; step < adam_steps; ++step) {
        const int bi = static_cast<int>(step_rng() % static_cast<uint32_t>(n_batches));
        const int off = std::min(bi * B, std::max(0, N_tokens - B));
        const int cur = std::min(B, N_tokens - off);
        const float* Xb = d_X + static_cast<size_t>(off) * H;
        const float* Yb = d_Y + static_cast<size_t>(off) * SO;

        // Forward: A = Xb * W1^T -> Z = SiLU(A) -> pred = Z * W2^T
        calib_gemm_f32(cublas, false, true, cur, SH, H, Xb, H, d_W1, H, d_A, SH);
        const size_t n_az = static_cast<size_t>(cur) * SH;
        calib_silu_fwd_kernel<<<static_cast<unsigned>((n_az + 255) / 256), 256, 0, stream>>>(d_A, d_Z, n_az);
        calib_gemm_f32(cublas, false, true, cur, SO, SH, d_Z, SH, d_W2, SH, d_pred, SO);

        // Loss grad: dY = 2 * cw / (cur * SO) * (pred - Yb)
        const size_t n_py = static_cast<size_t>(cur) * SO;
        calib_mse_grad_kernel<<<static_cast<unsigned>((n_py + 255) / 256), 256, 0, stream>>>(
            d_pred, Yb, d_dY, d_mse, cur, SO, 1.0f / static_cast<float>(n_py));

        // Backward: gW2 = dY^T * Z, dZ = dY * W2, dA = dZ * SiLU'(A), gW1 = dA^T * Xb
        calib_gemm_f32(cublas, true, false, SO, SH, cur, d_dY, SO, d_Z, SH, d_gW2, SH);
        calib_gemm_f32(cublas, false, false, cur, SH, SO, d_dY, SO, d_W2, SH, d_dZ, SH);
        calib_silu_bwd_kernel<<<static_cast<unsigned>((n_az + 255) / 256), 256, 0, stream>>>(d_A, d_dZ, d_dA, n_az);
        calib_gemm_f32(cublas, true, false, SH, H, cur, d_dA, SH, Xb, H, d_gW1, H);

        // Cosine LR schedule with 10% linear warmup
        const float prog = static_cast<float>(step + 1) / static_cast<float>(std::max(1, adam_steps));
        const float warm = std::min(1.0f, static_cast<float>(step + 1) / static_cast<float>(std::max(1, adam_steps / 10)));
        const float cos_s = 0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * prog));
        const float cur_lr = lr * warm * cos_s;

        b1_pow *= b1;
        b2_pow *= b2;
        const float inv_bc1 = 1.0f / (1.0f - b1_pow);
        const float inv_bc2 = 1.0f / (1.0f - b2_pow);

        calib_adamw_kernel<<<static_cast<unsigned>((n_w1 + 255) / 256), 256, 0, stream>>>(
            d_W1, d_gW1, d_mW1, d_vW1, n_w1, cur_lr, weight_decay, b1, b2, inv_bc1, inv_bc2, 1.0f);
        calib_adamw_kernel<<<static_cast<unsigned>((n_w2 + 255) / 256), 256, 0, stream>>>(
            d_W2, d_gW2, d_mW2, d_vW2, n_w2, cur_lr, weight_decay, b1, b2, inv_bc1, inv_bc2, 1.0f);
    }

    // 6. Round calibrated W1/W2 to FP16, evaluate exact post-FP16 MSE, and copy back to host!
    half* d_w1_h = static_cast<half*>(galloc(n_w1 * sizeof(half)));
    half* d_w2_h = static_cast<half*>(galloc(n_w2 * sizeof(half)));
    calib_f32_to_f16_kernel<<<static_cast<unsigned>((n_w1 + 255) / 256), 256, 0, stream>>>(d_W1, d_w1_h, n_w1);
    calib_f32_to_f16_kernel<<<static_cast<unsigned>((n_w2 + 255) / 256), 256, 0, stream>>>(d_W2, d_w2_h, n_w2);
    calib_f16_to_f32_kernel<<<static_cast<unsigned>((n_w1 + 255) / 256), 256, 0, stream>>>(d_w1_h, d_W1, n_w1);
    calib_f16_to_f32_kernel<<<static_cast<unsigned>((n_w2 + 255) / 256), 256, 0, stream>>>(d_w2_h, d_W2, n_w2);

    met.final_mse = eval_full_mse(d_W1, d_W2);
    met.r2 = (met.interp_mse > 1e-12f) ? (1.0f - met.final_mse / met.interp_mse) : 0.0f;

    skip.w1.resize(n_w1);
    skip.w2.resize(n_w2);
    HF_CUDA_CHECK(cudaMemcpyAsync(skip.w1.data(), d_w1_h, n_w1 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(skip.w2.data(), d_w2_h, n_w2 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    return met;
}

} // namespace hf
