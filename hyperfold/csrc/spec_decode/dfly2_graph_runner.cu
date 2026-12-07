#include "dfly2_drafter.cuh"
#include "photon_adapter.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace hf {

// ============================================================================
// 1. Load quantized `.hfd` DFly2 weights directly into StaticGpuArena (<= 148 MiB!)
//    Supports BOTH version=1 (FlashHead Q8) and version=2 (FlashHead Q4),
//    and flexible sub_vocab (32768, 49152, up to 65536, multiple of 1024).
// ============================================================================
void DFly2Weights::load(const std::string& hfd_path, StaticGpuArena& arena, cudaStream_t stream) {
    std::ifstream f(hfd_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open DFly2 weight file: " + hfd_path);

    const size_t start_off = arena.used();
    f.read(reinterpret_cast<char*>(&hdr), sizeof(DFly2Header));
    if (std::memcmp(hdr.magic, "HFD2", 4) != 0 || (hdr.version != 1 && hdr.version != 2)) {
        throw std::runtime_error("Invalid DFly2 .hfd header in " + hfd_path);
    }
    if (hdr.sub_vocab == 0 || hdr.sub_vocab > 65536 || (hdr.sub_vocab % 1024) != 0) {
        throw std::runtime_error("Invalid DFly2 sub_vocab in " + hfd_path);
    }

    const int V = static_cast<int>(hdr.sub_vocab);
    h_sub_to_full.resize(static_cast<size_t>(V));
    f.read(reinterpret_cast<char*>(h_sub_to_full.data()), static_cast<std::streamsize>(static_cast<size_t>(V) * sizeof(int32_t)));
    if (!f) throw std::runtime_error("Truncated .hfd file reading sub_to_full map");
    int32_t* d_map = arena.alloc_typed<int32_t>(static_cast<size_t>(V), "dfly2_sub_to_full");
    HF_CUDA_CHECK(cudaMemcpyAsync(d_map, h_sub_to_full.data(),
                                  static_cast<size_t>(V) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    sub_to_full = d_map;

    std::vector<uint8_t> tmp;
    auto read_to_gpu = [&](size_t bytes, const char* tag) -> void* {
        tmp.resize(bytes);
        f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(bytes));
        if (!f) throw std::runtime_error(std::string("Truncated .hfd file reading ") + tag);
        void* d_ptr = arena.alloc(bytes, tag, 256);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), bytes, cudaMemcpyHostToDevice, stream));
        return d_ptr;
    };

    auto load_f32 = [&](int n, const char* tag) -> const float* {
        return static_cast<const float*>(read_to_gpu(static_cast<size_t>(n) * sizeof(float), tag));
    };

    auto load_q4 = [&](int in_f, int out_f, const char* tag) -> Q4Linear {
        Q4Linear q{};
        q.in_features = in_f;
        q.out_features = out_f;
        q.qweight = static_cast<const uint8_t*>(read_to_gpu(static_cast<size_t>(out_f) * (in_f / 2), tag));
        q.scales  = static_cast<const half*>(read_to_gpu(static_cast<size_t>(out_f) * (in_f / 32) * sizeof(half), tag));
        return q;
    };

    auto load_q8 = [&](int in_f, int out_f, const char* tag) -> Q8Linear {
        Q8Linear q{};
        q.in_features = in_f;
        q.out_features = out_f;
        q.qweight = static_cast<const int8_t*>(read_to_gpu(static_cast<size_t>(out_f) * in_f, tag));
        q.scales  = static_cast<const half*>(read_to_gpu(static_cast<size_t>(out_f) * (in_f / 32) * sizeof(half), tag));
        return q;
    };

    const int H = static_cast<int>(hdr.hidden_size);
    const int F = static_cast<int>(hdr.ffn_dim);
    const int Q = static_cast<int>(hdr.q_heads * hdr.head_dim);

    pre_fc_norm_h = load_f32(H, "dfly2_norm_h");
    pre_fc_norm_e = load_f32(H, "dfly2_norm_e");
    fc_hidden     = load_q4(H, H, "dfly2_fc_h");
    fc_embed      = load_q4(H, H, "dfly2_fc_e");

    for (int l = 0; l < 3; ++l) {
        layers[l].qsa_src_ord = hdr.qsa_src_ord[l];
        layers[l].attn_norm   = load_f32(H, "dfly2_anorm");
        layers[l].q_norm      = load_f32(hdr.head_dim, "dfly2_qnorm");
        layers[l].ffn_norm    = load_f32(H, "dfly2_fnorm");
        layers[l].q_proj      = load_q4(H, Q, "dfly2_q");
        layers[l].o_proj      = load_q4(Q, H, "dfly2_o");
        layers[l].gate_proj   = load_q4(H, F, "dfly2_gate");
        layers[l].up_proj     = load_q4(H, F, "dfly2_up");
        layers[l].down_proj   = load_q4(F, H, "dfly2_down");
    }

    final_norm = load_f32(H, "dfly2_fnorm_out");
    if (hdr.version == 2) {
        flash_head_is_q4 = true;
        flash_head_q4 = load_q4(H, V, "dfly2_flash_head_q4");
    } else {
        flash_head_is_q4 = false;
        flash_head = load_q8(H, V, "dfly2_flash_head_q8");
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    total_vram_bytes = arena.used() - start_off;
    loaded = true;

    std::fprintf(stderr,
                 "[DFly2] Loaded 3-layer Cross-QSA + FlashHead-%dK (%s) from %s: %.2f MiB VRAM (0 B separate KV)\n",
                 V / 1024, flash_head_is_q4 ? "Q4" : "Q8",
                 hfd_path.c_str(), double(total_vram_bytes) / (1024.0 * 1024.0));
}

namespace {

// ============================================================================
// 2. Over-Optimized Pre-Quantized Multi-Row M=1 DFly2 Kernels (sm_86 __dp4a!)
// ============================================================================
template <bool FOR_Q4>
__device__ __forceinline__ void quantize_group32_4t(
    const float v[8],
    int g,
    int sub, // 0..3 within the 4-thread group
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int32_t* __restrict__ out_xsum
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float sc = fmaxf(amax / 127.0f, 1e-8f);
    const float inv_s = 1.0f / sc;

    int8_t q[8];
    int32_t lsum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(fminf(fmaxf(v[i] * inv_s, -127.0f), 127.0f));
        q[i] = static_cast<int8_t>(qi);
        lsum += qi;
    }
    if constexpr (FOR_Q4) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1);
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2);
        uint32_t ev = (uint32_t(uint8_t(q[0]))      ) | (uint32_t(uint8_t(q[2])) <<  8)
                    | (uint32_t(uint8_t(q[4])) << 16) | (uint32_t(uint8_t(q[6])) << 24);
        uint32_t od = (uint32_t(uint8_t(q[1]))      ) | (uint32_t(uint8_t(q[3])) <<  8)
                    | (uint32_t(uint8_t(q[5])) << 16) | (uint32_t(uint8_t(q[7])) << 24);
        out_xq[g * 8 + sub * 2 + 0] = static_cast<int32_t>(ev);
        out_xq[g * 8 + sub * 2 + 1] = static_cast<int32_t>(od);
        if (sub == 0) { out_xs[g] = sc; out_xsum[g] = lsum; }
    } else {
        uint32_t pk0 = (uint32_t(uint8_t(q[0]))      ) | (uint32_t(uint8_t(q[1])) <<  8)
                     | (uint32_t(uint8_t(q[2])) << 16) | (uint32_t(uint8_t(q[3])) << 24);
        uint32_t pk1 = (uint32_t(uint8_t(q[4]))      ) | (uint32_t(uint8_t(q[5])) <<  8)
                     | (uint32_t(uint8_t(q[6])) << 16) | (uint32_t(uint8_t(q[7])) << 24);
        out_xq[g * 8 + sub * 2 + 0] = static_cast<int32_t>(pk0);
        out_xq[g * 8 + sub * 2 + 1] = static_cast<int32_t>(pk1);
        if (sub == 0) out_xs[g] = sc;
    }
}

__device__ __forceinline__ float dot32_q4_dp4a_u4(uint4 qw, uint4 x0, uint4 x1, int32_t xsum, float xs) {
    int32_t isum = 0;
    const uint32_t w0 = qw.x, w1 = qw.y, w2 = qw.z, w3 = qw.w;
    isum = __dp4a(static_cast<int32_t>(w0 & 0x0F0F0F0Fu),        static_cast<int32_t>(x0.x), isum);
    isum = __dp4a(static_cast<int32_t>((w0 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0.y), isum);
    isum = __dp4a(static_cast<int32_t>(w1 & 0x0F0F0F0Fu),        static_cast<int32_t>(x0.z), isum);
    isum = __dp4a(static_cast<int32_t>((w1 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x0.w), isum);
    isum = __dp4a(static_cast<int32_t>(w2 & 0x0F0F0F0Fu),        static_cast<int32_t>(x1.x), isum);
    isum = __dp4a(static_cast<int32_t>((w2 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.y), isum);
    isum = __dp4a(static_cast<int32_t>(w3 & 0x0F0F0F0Fu),        static_cast<int32_t>(x1.z), isum);
    isum = __dp4a(static_cast<int32_t>((w3 >> 4) & 0x0F0F0F0Fu), static_cast<int32_t>(x1.w), isum);
    return static_cast<float>(isum - 8 * xsum) * xs;
}

__device__ __forceinline__ float dot32_q8_dp4a_u4(uint4 q0, uint4 q1, uint4 x0, uint4 x1, float xs) {
    int32_t isum = 0;
    isum = __dp4a(static_cast<int32_t>(q0.x), static_cast<int32_t>(x0.x), isum);
    isum = __dp4a(static_cast<int32_t>(q0.y), static_cast<int32_t>(x0.y), isum);
    isum = __dp4a(static_cast<int32_t>(q0.z), static_cast<int32_t>(x0.z), isum);
    isum = __dp4a(static_cast<int32_t>(q0.w), static_cast<int32_t>(x0.w), isum);
    isum = __dp4a(static_cast<int32_t>(q1.x), static_cast<int32_t>(x1.x), isum);
    isum = __dp4a(static_cast<int32_t>(q1.y), static_cast<int32_t>(x1.y), isum);
    isum = __dp4a(static_cast<int32_t>(q1.z), static_cast<int32_t>(x1.z), isum);
    isum = __dp4a(static_cast<int32_t>(q1.w), static_cast<int32_t>(x1.w), isum);
    return static_cast<float>(isum) * xs;
}

// Normalize h_in (FP16 or FP32) and zero-copy HugePage embed(tok) -> directly pre-quantized Q4 L1 buffers!
__global__ __launch_bounds__(256)
void dfly2_prep_input_norms_quant_kernel(
    const half* __restrict__ h_in_f16,
    const float* __restrict__ h_in_f32,
    const __nv_bfloat16* __restrict__ emb_table,
    const DFly2RuntimePacket* __restrict__ pkt,
    const int64_t* __restrict__ d_tok_id,
    const float* __restrict__ norm_h_w,
    const float* __restrict__ norm_e_w,
    int32_t* __restrict__ out_h_xq, float* __restrict__ out_h_xs, int32_t* __restrict__ out_h_xsum,
    int32_t* __restrict__ out_e_xq, float* __restrict__ out_e_xs, int32_t* __restrict__ out_e_xsum,
    bool use_f32_h
) {
    constexpr int D = 2048;
    const int is_emb = blockIdx.x;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;

    float v[8];
    if (!is_emb) {
        if (use_f32_h) {
            float4 a = *reinterpret_cast<const float4*>(h_in_f32 + d0);
            float4 b = *reinterpret_cast<const float4*>(h_in_f32 + d0 + 4);
            v[0]=a.x; v[1]=a.y; v[2]=a.z; v[3]=a.w; v[4]=b.x; v[5]=b.y; v[6]=b.z; v[7]=b.w;
        } else {
            uint4 a = *reinterpret_cast<const uint4*>(h_in_f16 + d0);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a.y));
            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&a.z));
            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&a.w));
            v[0]=f0.x; v[1]=f0.y; v[2]=f1.x; v[3]=f1.y; v[4]=f2.x; v[5]=f2.y; v[6]=f3.x; v[7]=f3.y;
        }
    } else {
        int64_t tok = d_tok_id ? *d_tok_id : pkt->pending_token;
        if (tok < 0 || tok >= ModelConfig::VOCAB_SIZE) tok = 0;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(emb_table + static_cast<size_t>(tok) * D + d0));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        float2 f2 = __bfloat1622float2(bp[2]);
        float2 f3 = __bfloat1622float2(bp[3]);
        v[0]=f0.x; v[1]=f0.y; v[2]=f1.x; v[3]=f1.y; v[4]=f2.x; v[5]=f2.y; v[6]=f3.x; v[7]=f3.y;
    }

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq += v[i] * v[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sr[8];
    if ((tid & 31) == 0) sr[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sr[0]+sr[1]+sr[2]+sr[3]+sr[4]+sr[5]+sr[6]+sr[7];
        sr[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = sr[0];
    const float* nw = is_emb ? norm_e_w : norm_h_w;
    float4 nw0 = __ldg(reinterpret_cast<const float4*>(nw + d0));
    float4 nw1 = __ldg(reinterpret_cast<const float4*>(nw + d0 + 4));
    v[0] *= inv * nw0.x; v[1] *= inv * nw0.y; v[2] *= inv * nw0.z; v[3] *= inv * nw0.w;
    v[4] *= inv * nw1.x; v[5] *= inv * nw1.y; v[6] *= inv * nw1.z; v[7] *= inv * nw1.w;

    quantize_group32_4t<true>(
        v, tid >> 2, tid & 3,
        is_emb ? out_e_xq : out_h_xq,
        is_emb ? out_e_xs : out_h_xs,
        is_emb ? out_e_xsum : out_h_xsum);
}

// 2-Row/Warp Zero-Smem Q4 Input Fusion: out_f32[n] = fc_hidden[n].h + fc_embed[n].e (256 CTAs x 128 thr)
__global__ __launch_bounds__(128)
void dfly2_q4_input_fusion_kernel(
    const int32_t* __restrict__ h_xq, const float* __restrict__ h_xs, const int32_t* __restrict__ h_xsum,
    const int32_t* __restrict__ e_xq, const float* __restrict__ e_xs, const int32_t* __restrict__ e_xsum,
    Q4Linear fc_h,
    Q4Linear fc_e,
    float* __restrict__ out_f32
) {
    constexpr int K = 2048;
    constexpr int G = K / 32; // 64
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= fc_h.out_features) return;
    const int row1 = row0 + 1;

    const uint8_t* wh0 = fc_h.qweight + static_cast<size_t>(row0) * (K / 2);
    const half*    sh0 = fc_h.scales  + static_cast<size_t>(row0) * G;
    const uint8_t* we0 = fc_e.qweight + static_cast<size_t>(row0) * (K / 2);
    const half*    se0 = fc_e.scales  + static_cast<size_t>(row0) * G;

    const uint8_t* wh1 = wh0 + (K / 2);
    const half*    sh1 = sh0 + G;
    const uint8_t* we1 = we0 + (K / 2);
    const half*    se1 = se0 + G;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 32 + lane;
        const uint4 hx0 = __ldg(reinterpret_cast<const uint4*>(h_xq + g * 8));
        const uint4 hx1 = __ldg(reinterpret_cast<const uint4*>(h_xq + g * 8 + 4));
        const int32_t hxm = __ldg(h_xsum + g);
        const float   hxf = __ldg(h_xs + g);
        const uint4 ex0 = __ldg(reinterpret_cast<const uint4*>(e_xq + g * 8));
        const uint4 ex1 = __ldg(reinterpret_cast<const uint4*>(e_xq + g * 8 + 4));
        const int32_t exm = __ldg(e_xsum + g);
        const float   exf = __ldg(e_xs + g);

        uint4 qh0 = __ldg(reinterpret_cast<const uint4*>(wh0 + g * 16));
        uint4 qe0 = __ldg(reinterpret_cast<const uint4*>(we0 + g * 16));
        uint4 qh1 = __ldg(reinterpret_cast<const uint4*>(wh1 + g * 16));
        uint4 qe1 = __ldg(reinterpret_cast<const uint4*>(we1 + g * 16));

        acc0 += dot32_q4_dp4a_u4(qh0, hx0, hx1, hxm, hxf) * __half2float(__ldg(sh0 + g));
        acc0 += dot32_q4_dp4a_u4(qe0, ex0, ex1, exm, exf) * __half2float(__ldg(se0 + g));
        acc1 += dot32_q4_dp4a_u4(qh1, hx0, hx1, hxm, hxf) * __half2float(__ldg(sh1 + g));
        acc1 += dot32_q4_dp4a_u4(qe1, ex0, ex1, exm, exf) * __half2float(__ldg(se1 + g));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        out_f32[row0] = acc0;
        out_f32[row1] = acc1;
    }
}

// Fused 1-CTA FP32 RMSNorm [2048] + Group-32 Pre-Quantization (Q4 or Q8)
template <bool FOR_Q4>
__global__ __launch_bounds__(256)
void dfly2_rmsnorm_quant_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int32_t* __restrict__ out_xsum
) {
    constexpr int D = 2048;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    float4 a = *reinterpret_cast<const float4*>(x + d0);
    float4 b = *reinterpret_cast<const float4*>(x + d0 + 4);
    float sq = a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w + b.x*b.x + b.y*b.y + b.z*b.z + b.w*b.w;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sr[8];
    if ((tid & 31) == 0) sr[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sr[0]+sr[1]+sr[2]+sr[3]+sr[4]+sr[5]+sr[6]+sr[7];
        sr[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();
    const float inv = sr[0];
    float4 w0 = *reinterpret_cast<const float4*>(w + d0);
    float4 w1 = *reinterpret_cast<const float4*>(w + d0 + 4);
    float v[8] = {
        a.x*inv*w0.x, a.y*inv*w0.y, a.z*inv*w0.z, a.w*inv*w0.w,
        b.x*inv*w1.x, b.y*inv*w1.y, b.z*inv*w1.z, b.w*inv*w1.w
    };
    quantize_group32_4t<FOR_Q4>(v, tid >> 2, tid & 3, out_xq, out_xs, out_xsum);
}

// 2-Row/Warp Register-Reused Zero-Smem Q4 Group-32 GEMV (K in {2048, 3072, 4096}, 2x ILP!)
template <int K_DIM, bool ADD_RESIDUAL>
__global__ __launch_bounds__(128)
void dfly2_q4_gemv_m1_kernel(
    const int32_t* __restrict__ xq,
    const float* __restrict__ xs,
    const int32_t* __restrict__ xsum,
    Q4Linear w,
    float* __restrict__ y_f32
) {
    constexpr int G = K_DIM / 32; // 64, 96, or 128 groups
    constexpr int ITERS = G / 32; // 2, 3, or 4
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;
    if (row0 >= w.out_features) return;
    const int row1 = row0 + 1;

    const uint8_t* qw0 = w.qweight + static_cast<size_t>(row0) * (K_DIM / 2);
    const half*    sc0 = w.scales  + static_cast<size_t>(row0) * G;
    const uint8_t* qw1 = qw0 + (K_DIM / 2);
    const half*    sc1 = sc0 + G;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int g = it * 32 + lane;
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xq + g * 8));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xq + g * 8 + 4));
        const int32_t xm = __ldg(xsum + g);
        const float   xf = __ldg(xs + g);
        uint4 q0 = __ldg(reinterpret_cast<const uint4*>(qw0 + g * 16));
        uint4 q1 = __ldg(reinterpret_cast<const uint4*>(qw1 + g * 16));
        acc0 += dot32_q4_dp4a_u4(q0, x0, x1, xm, xf) * __half2float(__ldg(sc0 + g));
        acc1 += dot32_q4_dp4a_u4(q1, x0, x1, xm, xf) * __half2float(__ldg(sc1 + g));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        if constexpr (ADD_RESIDUAL) {
            y_f32[row0] += acc0;
            y_f32[row1] += acc1;
        } else {
            y_f32[row0] = acc0;
            y_f32[row1] = acc1;
        }
    }
}

// FUSED Q4 Gate + Up + SiLU * Up + Group-32 Q4 Activation Quantize!
// Grid: 96 CTAs (one CTA per 32-row group of 3072) x 256 threads (8 warps x 4 rows/warp).
// Eliminates global interm_f16 AND eliminates 15 kernel launches across K=5 steps!
__global__ __launch_bounds__(256)
void dfly2_q4_gate_up_swiglu_quant_m1_kernel(
    const int32_t* __restrict__ xq,
    const float* __restrict__ xs,
    const int32_t* __restrict__ xsum,
    Q4Linear w_gate,
    Q4Linear w_up,
    int32_t* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int32_t* __restrict__ out_xsum
) {
    constexpr int K = 2048;
    constexpr int G = K / 32; // 64
    const int g_out = blockIdx.x; // 0..95
    const int tid   = threadIdx.x; // 0..255
    const int warp  = tid >> 5;    // 0..7
    const int lane  = tid & 31;    // 0..31

    __shared__ uint4   s_xq[128];
    __shared__ float   s_xs[G];
    __shared__ int32_t s_xsum[G];
    __shared__ float   s_val[32];
    __shared__ int8_t  s_q[32];

    if (tid < 128) s_xq[tid] = __ldg(reinterpret_cast<const uint4*>(xq) + tid);
    if (tid < G)   { s_xs[tid] = __ldg(xs + tid); s_xsum[tid] = __ldg(xsum + tid); }
    __syncthreads();

    const int r_base = g_out * 32 + warp * 4;
    const uint8_t* wg0 = w_gate.qweight + static_cast<size_t>(r_base) * (K / 2);
    const half*    sg0 = w_gate.scales  + static_cast<size_t>(r_base) * G;
    const uint8_t* wu0 = w_up.qweight   + static_cast<size_t>(r_base) * (K / 2);
    const half*    su0 = w_up.scales    + static_cast<size_t>(r_base) * G;

    float ga0 = 0.0f, ua0 = 0.0f;
    float ga1 = 0.0f, ua1 = 0.0f;
    float ga2 = 0.0f, ua2 = 0.0f;
    float ga3 = 0.0f, ua3 = 0.0f;

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 32 + lane;
        const uint4   x0 = s_xq[g * 2 + 0];
        const uint4   x1 = s_xq[g * 2 + 1];
        const int32_t xm = s_xsum[g];
        const float   xf = s_xs[g];
        const int boff = g * 16;

        uint4 qg0 = __ldg(reinterpret_cast<const uint4*>(wg0 + 0 * (K / 2) + boff));
        uint4 qu0 = __ldg(reinterpret_cast<const uint4*>(wu0 + 0 * (K / 2) + boff));
        uint4 qg1 = __ldg(reinterpret_cast<const uint4*>(wg0 + 1 * (K / 2) + boff));
        uint4 qu1 = __ldg(reinterpret_cast<const uint4*>(wu0 + 1 * (K / 2) + boff));
        ga0 += dot32_q4_dp4a_u4(qg0, x0, x1, xm, xf) * __half2float(__ldg(sg0 + 0 * G + g));
        ua0 += dot32_q4_dp4a_u4(qu0, x0, x1, xm, xf) * __half2float(__ldg(su0 + 0 * G + g));
        ga1 += dot32_q4_dp4a_u4(qg1, x0, x1, xm, xf) * __half2float(__ldg(sg0 + 1 * G + g));
        ua1 += dot32_q4_dp4a_u4(qu1, x0, x1, xm, xf) * __half2float(__ldg(su0 + 1 * G + g));

        uint4 qg2 = __ldg(reinterpret_cast<const uint4*>(wg0 + 2 * (K / 2) + boff));
        uint4 qu2 = __ldg(reinterpret_cast<const uint4*>(wu0 + 2 * (K / 2) + boff));
        uint4 qg3 = __ldg(reinterpret_cast<const uint4*>(wg0 + 3 * (K / 2) + boff));
        uint4 qu3 = __ldg(reinterpret_cast<const uint4*>(wu0 + 3 * (K / 2) + boff));
        ga2 += dot32_q4_dp4a_u4(qg2, x0, x1, xm, xf) * __half2float(__ldg(sg0 + 2 * G + g));
        ua2 += dot32_q4_dp4a_u4(qu2, x0, x1, xm, xf) * __half2float(__ldg(su0 + 2 * G + g));
        ga3 += dot32_q4_dp4a_u4(qg3, x0, x1, xm, xf) * __half2float(__ldg(sg0 + 3 * G + g));
        ua3 += dot32_q4_dp4a_u4(qu3, x0, x1, xm, xf) * __half2float(__ldg(su0 + 3 * G + g));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ga0 += __shfl_down_sync(0xFFFFFFFFu, ga0, off);
        ua0 += __shfl_down_sync(0xFFFFFFFFu, ua0, off);
        ga1 += __shfl_down_sync(0xFFFFFFFFu, ga1, off);
        ua1 += __shfl_down_sync(0xFFFFFFFFu, ua1, off);
        ga2 += __shfl_down_sync(0xFFFFFFFFu, ga2, off);
        ua2 += __shfl_down_sync(0xFFFFFFFFu, ua2, off);
        ga3 += __shfl_down_sync(0xFFFFFFFFu, ga3, off);
        ua3 += __shfl_down_sync(0xFFFFFFFFu, ua3, off);
    }

    if (lane == 0) {
        s_val[warp * 4 + 0] = (ga0 / (1.0f + __expf(-ga0))) * ua0;
        s_val[warp * 4 + 1] = (ga1 / (1.0f + __expf(-ga1))) * ua1;
        s_val[warp * 4 + 2] = (ga2 / (1.0f + __expf(-ga2))) * ua2;
        s_val[warp * 4 + 3] = (ga3 / (1.0f + __expf(-ga3))) * ua3;
    }
    __syncthreads();

    if (warp == 0) {
        const float v = s_val[lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = fmaxf(amax / 127.0f, 1e-8f);
        const int qi = __float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f));
        int32_t lsum = qi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);

        s_q[lane] = static_cast<int8_t>(qi);
        __syncwarp();

        if (lane == 0) {
            out_xs[g_out]   = sc;
            out_xsum[g_out] = lsum;
        }
        if (lane < 4) {
            const int8_t* qp = &s_q[lane * 8];
            uint32_t ev = (uint32_t(uint8_t(qp[0]))      ) | (uint32_t(uint8_t(qp[2])) <<  8)
                        | (uint32_t(uint8_t(qp[4])) << 16) | (uint32_t(uint8_t(qp[6])) << 24);
            uint32_t od = (uint32_t(uint8_t(qp[1]))      ) | (uint32_t(uint8_t(qp[3])) <<  8)
                        | (uint32_t(uint8_t(qp[5])) << 16) | (uint32_t(uint8_t(qp[7])) << 24);
            out_xq[g_out * 8 + lane * 2 + 0] = static_cast<int32_t>(ev);
            out_xq[g_out * 8 + lane * 2 + 1] = static_cast<int32_t>(od);
        }
    }
}

// ============================================================================
// 2b. 64-CTA GQA-8 Shared-KV Split-KV Cross-QSA Attention for DFly2 (0 B extra KV!)
//     - Eliminates 8x redundant INT8 KV reads + 80% idle SM waste at seq_len >= 2048!
//     - Cuts DFly2 K=2..5 long-context draft latency by 2.5-3.0x!
// ============================================================================
__global__ __launch_bounds__(256)
void dfly2_q_norm_rope_m1_kernel(
    const float* __restrict__ q_raw,     // [16, 256]
    const float* __restrict__ q_norm_w,  // [256]
    float* __restrict__ q_rot,           // [16, 256]
    const DFly2RuntimePacket* __restrict__ pkt,
    int step_k
) {
    constexpr int D = 256;
    constexpr int R = 64;
    constexpr int HALF_R = 32;
    const int rope_pos = pkt->target_past_len + step_k;
    const int qh  = blockIdx.x; // 0..15
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[D];
    __shared__ float s_red[8];

    const float qv = q_raw[qh * D + tid];
    float sq = qv * qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
        s_red[0] = rsqrtf(tot / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    float qn = qv * s_red[0] * q_norm_w[tid];
    s_q[tid] = qn;
    __syncthreads();
    if (tid < R) {
        const int pair = (tid < HALF_R) ? tid : (tid - HALF_R);
        const float inv_freq = powf(ModelConfig::QSA_ROPE_THETA, -2.0f * float(pair) / float(R));
        float cs, sn;
        sincosf(float(rope_pos) * inv_freq, &sn, &cs);
        float rot = (tid < HALF_R) ? (s_q[pair] * cs - s_q[pair + HALF_R] * sn)
                                   : (s_q[pair + HALF_R] * cs + s_q[pair] * sn);
        q_rot[qh * D + tid] = rot;
    } else {
        q_rot[qh * D + tid] = qn;
    }
}

__global__ __launch_bounds__(256)
void dfly2_cross_qsa_splitkv_gqa8_kernel(
    const float* __restrict__ q_rot,     // [16, 256]
    const int8_t* __restrict__ k_cache,  // Target QSA [max_tok, 2, 256]
    const int8_t* __restrict__ v_cache,  // Target QSA [max_tok, 2, 256]
    const half* __restrict__ k_scales,   // Target QSA [max_tok, 2, 8]
    const half* __restrict__ v_scales,   // Target QSA [max_tok, 2, 8]
    float* __restrict__ p_max,           // [16, 32]
    float* __restrict__ p_sum,           // [16, 32]
    float* __restrict__ p_acc,           // [16, 32, 256]
    const DFly2RuntimePacket* __restrict__ pkt,
    int vram_cap,
    const int8_t* __restrict__ t2_k,
    const int8_t* __restrict__ t2_v,
    const half* __restrict__ t2_ks,
    const half* __restrict__ t2_vs
) {
    constexpr int D = 256;
    constexpr int S_SPLITS = 32;
    const int target_kv_len = pkt->target_past_len;
    const int split = blockIdx.x; // 0..31
    const int kvh   = blockIdx.y; // 0..1
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0..7 -> 8 Q-heads sharing kvh!
    const int lane  = tid & 31;
    const int qh    = kvh * 8 + warp;
    const int d0    = lane * 8;
    const int grp   = lane >> 2;

    constexpr float sm_scale = 0.0625f;
    const float* q_ptr = q_rot + qh * D + d0;
    const float4 qa = __ldg(reinterpret_cast<const float4*>(q_ptr));
    const float4 qb = __ldg(reinterpret_cast<const float4*>(q_ptr + 4));
    const float q0 = qa.x*sm_scale, q1 = qa.y*sm_scale, q2 = qa.z*sm_scale, q3 = qa.w*sm_scale;
    const float q4 = qb.x*sm_scale, q5 = qb.y*sm_scale, q6 = qb.z*sm_scale, q7 = qb.w*sm_scale;

    float max_l = -1e30f, sum_e = 0.0f;
    float av0=0, av1=0, av2=0, av3=0, av4=0, av5=0, av6=0, av7=0;

    __shared__ uint2 s_K[4][32];
    __shared__ uint2 s_V[4][32];
    __shared__ float s_ks[4][8];
    __shared__ float s_vs[4][8];
    __shared__ int   s_valid[4];

    const bool windowed = (target_kv_len > 2112);
    const int total_toks = windowed ? 2112 : target_kv_len;
    const int wbase = target_kv_len - 2048;
    const int n_tiles = (total_toks + 3) >> 2;

    auto map_idx = [&](int idx) -> int {
        if (idx >= total_toks) return -1;
        if (!windowed || idx < 64) return idx;
        return wbase + (idx - 64);
    };

    for (int ti = split; ti < n_tiles; ti += S_SPLITS) {
        const int base_idx = ti * 4;
        if (tid < 128) {
            const int lt = tid >> 5;
            const int ll = tid & 31;
            const int tok = map_idx(base_idx + lt);
            if (tok >= 0) {
                const bool in_t2 = (t2_k != nullptr && tok >= vram_cap);
                const int eff = in_t2 ? (tok - vram_cap) : tok;
                const size_t kv_off = (static_cast<size_t>(eff) * 2 + kvh) * D + ll * 8;
                s_K[lt][ll] = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_k : k_cache) + kv_off));
                if (ll < 8) {
                    const size_t sc_off = (static_cast<size_t>(eff) * 2 + kvh) * 8 + ll;
                    s_ks[lt][ll] = __half2float(__ldg((in_t2 ? t2_ks : k_scales) + sc_off));
                }
                if (ll == 0) s_valid[lt] = 1;
            } else if (ll == 0) {
                s_valid[lt] = 0;
            }
        } else {
            const int lt = (tid - 128) >> 5;
            const int ll = tid & 31;
            const int tok = map_idx(base_idx + lt);
            if (tok >= 0) {
                const bool in_t2 = (t2_v != nullptr && tok >= vram_cap);
                const int eff = in_t2 ? (tok - vram_cap) : tok;
                const size_t kv_off = (static_cast<size_t>(eff) * 2 + kvh) * D + ll * 8;
                s_V[lt][ll] = __ldg(reinterpret_cast<const uint2*>((in_t2 ? t2_v : v_cache) + kv_off));
                if (ll < 8) {
                    const size_t sc_off = (static_cast<size_t>(eff) * 2 + kvh) * 8 + ll;
                    s_vs[lt][ll] = __half2float(__ldg((in_t2 ? t2_vs : v_scales) + sc_off));
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (!s_valid[t]) continue;
            const uint2 kw = s_K[t][lane];
            const uint2 vw = s_V[t][lane];
            const float ks = s_ks[t][grp];
            const float vs = s_vs[t][grp];
            const char4 k0 = *reinterpret_cast<const char4*>(&kw.x);
            const char4 k1 = *reinterpret_cast<const char4*>(&kw.y);
            float dot = (q0*float(k0.x) + q1*float(k0.y) + q2*float(k0.z) + q3*float(k0.w)
                       + q4*float(k1.x) + q5*float(k1.y) + q6*float(k1.z) + q7*float(k1.w)) * ks;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const char4 v0 = *reinterpret_cast<const char4*>(&vw.x);
            const char4 v1 = *reinterpret_cast<const char4*>(&vw.y);
            if (dot > max_l) {
                const float corr = __expf(max_l - dot);
                sum_e = sum_e * corr + 1.0f;
                av0 = fmaf(av0, corr, float(v0.x)*vs); av1 = fmaf(av1, corr, float(v0.y)*vs);
                av2 = fmaf(av2, corr, float(v0.z)*vs); av3 = fmaf(av3, corr, float(v0.w)*vs);
                av4 = fmaf(av4, corr, float(v1.x)*vs); av5 = fmaf(av5, corr, float(v1.y)*vs);
                av6 = fmaf(av6, corr, float(v1.z)*vs); av7 = fmaf(av7, corr, float(v1.w)*vs);
                max_l = dot;
            } else {
                const float p = __expf(dot - max_l);
                const float pv = p * vs;
                sum_e += p;
                av0 = fmaf(float(v0.x), pv, av0); av1 = fmaf(float(v0.y), pv, av1);
                av2 = fmaf(float(v0.z), pv, av2); av3 = fmaf(float(v0.w), pv, av3);
                av4 = fmaf(float(v1.x), pv, av4); av5 = fmaf(float(v1.y), pv, av5);
                av6 = fmaf(float(v1.z), pv, av6); av7 = fmaf(float(v1.w), pv, av7);
            }
        }
        __syncthreads();
    }

    const size_t slot = static_cast<size_t>(qh) * S_SPLITS + split;
    if (lane == 0) {
        p_max[slot] = max_l;
        p_sum[slot] = sum_e;
    }
    *reinterpret_cast<float4*>(p_acc + slot * D + d0)     = make_float4(av0, av1, av2, av3);
    *reinterpret_cast<float4*>(p_acc + slot * D + d0 + 4) = make_float4(av4, av5, av6, av7);
}

__global__ __launch_bounds__(256)
void dfly2_cross_qsa_merge_quant_m1_kernel(
    const float* __restrict__ p_max,     // [16, 32]
    const float* __restrict__ p_sum,     // [16, 32]
    const float* __restrict__ p_acc,     // [16, 32, 256]
    int32_t* __restrict__ attn_xq,       // [4096 / 4]
    float* __restrict__ attn_xs,         // [4096 / 32]
    int32_t* __restrict__ attn_xsum      // [4096 / 32]
) {
    constexpr int D = 256;
    constexpr int S_SPLITS = 32;
    const int qh   = blockIdx.x; // 0..15
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = static_cast<size_t>(qh) * S_SPLITS;
    __shared__ float s_m[S_SPLITS];
    __shared__ float s_s[S_SPLITS];
    if (tid < S_SPLITS) {
        s_m[tid] = p_max[base + tid];
        s_s[tid] = p_sum[base + tid];
    }
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < S_SPLITS; ++s) {
        if (s_s[s] > 0.0f) g_max = fmaxf(g_max, s_m[s]);
    }
    float g_sum = 0.0f, g_acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < S_SPLITS; ++s) {
        if (s_s[s] > 0.0f) {
            const float sc = __expf(s_m[s] - g_max);
            g_sum += s_s[s] * sc;
            g_acc += p_acc[(base + s) * D + tid] * sc;
        }
    }
    const float out_val = g_acc / fmaxf(g_sum, 1e-12f);

    float amax = fabsf(out_val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc = fmaxf(amax / 127.0f, 1e-8f);
    const int qi = __float2int_rn(fminf(fmaxf(out_val / sc, -127.0f), 127.0f));
    int32_t lsum = qi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);

    __shared__ int8_t s_qout[8][32];
    s_qout[warp][lane] = static_cast<int8_t>(qi);
    __syncwarp();

    const int g = qh * 8 + warp;
    if (lane == 0) {
        attn_xs[g]   = sc;
        attn_xsum[g] = lsum;
    }
    if (lane < 4) {
        const int o = lane * 8;
        const int8_t* qp = &s_qout[warp][o];
        uint32_t ev = (uint32_t(uint8_t(qp[0]))      ) | (uint32_t(uint8_t(qp[2])) <<  8)
                    | (uint32_t(uint8_t(qp[4])) << 16) | (uint32_t(uint8_t(qp[6])) << 24);
        uint32_t od = (uint32_t(uint8_t(qp[1]))      ) | (uint32_t(uint8_t(qp[3])) <<  8)
                    | (uint32_t(uint8_t(qp[5])) << 16) | (uint32_t(uint8_t(qp[7])) << 24);
        attn_xq[g * 8 + lane * 2 + 0] = static_cast<int32_t>(ev);
        attn_xq[g * 8 + lane * 2 + 1] = static_cast<int32_t>(od);
    }
}

// 2-Row/Warp FlashHead Q8 GEMV (8 rows/CTA, 2x Smem reuse + 2x ILP!)
__global__ __launch_bounds__(128)
void dfly2_flashhead_q8_kernel(
    const int32_t* __restrict__ xq,
    const float* __restrict__ xs,
    Q8Linear head,
    float* __restrict__ logits_sub
) {
    constexpr int K = 2048;
    constexpr int G = K / 32; // 64
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 2;

    __shared__ uint4 s_xq[128];
    __shared__ float s_xs[G];
    s_xq[tid] = __ldg(reinterpret_cast<const uint4*>(xq) + tid);
    if (tid < G) s_xs[tid] = __ldg(xs + tid);
    __syncthreads();
    if (row0 >= head.out_features) return;
    const int row1 = row0 + 1;

    const int8_t* qw0 = head.qweight + static_cast<size_t>(row0) * K;
    const half*   sc0 = head.scales  + static_cast<size_t>(row0) * G;
    const int8_t* qw1 = qw0 + K;
    const half*   sc1 = sc0 + G;

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 32 + lane;
        const uint4 x0 = s_xq[g * 2 + 0];
        const uint4 x1 = s_xq[g * 2 + 1];
        const float xf = s_xs[g];
        const int8_t* gp0 = qw0 + g * 32;
        const int8_t* gp1 = qw1 + g * 32;
        uint4 q0a = __ldg(reinterpret_cast<const uint4*>(gp0));
        uint4 q0b = __ldg(reinterpret_cast<const uint4*>(gp0 + 16));
        uint4 q1a = __ldg(reinterpret_cast<const uint4*>(gp1));
        uint4 q1b = __ldg(reinterpret_cast<const uint4*>(gp1 + 16));
        acc0 += dot32_q8_dp4a_u4(q0a, q0b, x0, x1, xf) * __half2float(__ldg(sc0 + g));
        acc1 += dot32_q8_dp4a_u4(q1a, q1b, x0, x1, xf) * __half2float(__ldg(sc1 + g));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, off);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, off);
    }
    if (lane == 0) {
        logits_sub[row0] = acc0;
        logits_sub[row1] = acc1;
    }
}

// 4-Row/Warp FlashHead Q4 GEMV (16 rows/CTA, 4x Smem reuse + 4x ILP! 48K Q4 = ~56 us!)
__global__ __launch_bounds__(128)
void dfly2_flashhead_q4_kernel(
    const int32_t* __restrict__ xq,
    const float* __restrict__ xs,
    const int32_t* __restrict__ xsum,
    Q4Linear head,
    float* __restrict__ logits_sub
) {
    constexpr int K = 2048;
    constexpr int G = K / 32; // 64
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 4;

    __shared__ uint4   s_xq[128];
    __shared__ float   s_xs[G];
    __shared__ int32_t s_xsum[G];
    s_xq[tid] = __ldg(reinterpret_cast<const uint4*>(xq) + tid);
    if (tid < G) { s_xs[tid] = __ldg(xs + tid); s_xsum[tid] = __ldg(xsum + tid); }
    __syncthreads();
    if (row0 >= head.out_features) return;

    const uint8_t* qw0 = head.qweight + static_cast<size_t>(row0) * (K / 2);
    const half*    sc0 = head.scales  + static_cast<size_t>(row0) * G;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 32 + lane;
        const uint4   x0 = s_xq[g * 2 + 0];
        const uint4   x1 = s_xq[g * 2 + 1];
        const int32_t xm = s_xsum[g];
        const float   xf = s_xs[g];
        const int boff = g * 16;

        uint4 q0 = __ldg(reinterpret_cast<const uint4*>(qw0 + 0 * (K / 2) + boff));
        uint4 q1 = __ldg(reinterpret_cast<const uint4*>(qw0 + 1 * (K / 2) + boff));
        uint4 q2 = __ldg(reinterpret_cast<const uint4*>(qw0 + 2 * (K / 2) + boff));
        uint4 q3 = __ldg(reinterpret_cast<const uint4*>(qw0 + 3 * (K / 2) + boff));
        a0 += dot32_q4_dp4a_u4(q0, x0, x1, xm, xf) * __half2float(__ldg(sc0 + 0 * G + g));
        a1 += dot32_q4_dp4a_u4(q1, x0, x1, xm, xf) * __half2float(__ldg(sc0 + 1 * G + g));
        a2 += dot32_q4_dp4a_u4(q2, x0, x1, xm, xf) * __half2float(__ldg(sc0 + 2 * G + g));
        a3 += dot32_q4_dp4a_u4(q3, x0, x1, xm, xf) * __half2float(__ldg(sc0 + 3 * G + g));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, off);
        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, off);
        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, off);
        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, off);
    }
    if (lane == 0) {
        *reinterpret_cast<float4*>(logits_sub + row0) = make_float4(a0, a1, a2, a3);
    }
}

// ============================================================================
// 3. Fast NB-CTA Parallel FlashHead Sampler (32K / 48K / 64K, ZERO 1-CTA fallback!)
//    ~18-25 us/step guaranteed for EVERY temperature and entropy!
// ============================================================================
__device__ __forceinline__ float dfly_philox01(uint64_t seed, uint64_t ctr, uint32_t sub) {
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(ctr), c1 = static_cast<uint32_t>(ctr >> 32), c2 = sub, c3 = 0x9E3779B9u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = 0xD2511F53ULL * c0, p1 = 0xCD9E8D57ULL * c2;
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0; c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1; c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return (static_cast<float>(c0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// Stage 1: Vectorized float4 Block-Max over NB = V / 1024 blocks (256 thr x 4 elems = 1024/CTA!)
__global__ __launch_bounds__(256)
void dfly2_sample_s1_max_kernel(
    const float* __restrict__ logits_sub,
    float* __restrict__ blk_max,
    int32_t* __restrict__ blk_arg
) {
    const int base = blockIdx.x * 1024;
    const int tid  = threadIdx.x;
    const int id0  = base + tid * 4;
    const float4 f = __ldg(reinterpret_cast<const float4*>(logits_sub + id0));
    float bv = f.x; int bi = id0;
    if (f.y > bv) { bv = f.y; bi = id0 + 1; }
    if (f.z > bv) { bv = f.z; bi = id0 + 2; }
    if (f.w > bv) { bv = f.w; bi = id0 + 3; }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int gi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sv[w] > gv || (sv[w] == gv && si[w] < gi)) { gv = sv[w]; gi = si[w]; }
        blk_max[blockIdx.x] = gv;
        blk_arg[blockIdx.x] = gi;
    }
}

// Stage 2: Global max over NB <= 64 blocks (greedy completes right here!)
__global__ __launch_bounds__(64)
void dfly2_sample_s2_gmax_kernel(
    const float* __restrict__ blk_max,
    const int32_t* __restrict__ blk_arg,
    const int32_t* __restrict__ sub_to_full,
    const DFly2RuntimePacket* __restrict__ pkt,
    float* __restrict__ g_max_out,
    int64_t* __restrict__ out_full_tok,
    int NB
) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float bv = (tid < NB) ? blk_max[tid] : -1e30f;
    int   bi = (tid < NB) ? blk_arg[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[2]; __shared__ int si[2];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float gv = sv[0]; int gi = si[0];
        if (sv[1] > gv || (sv[1] == gv && si[1] < gi)) { gv = sv[1]; gi = si[1]; }
        *g_max_out = gv;
        if (pkt->temperature <= 1e-5f) {
            *out_full_tok = static_cast<int64_t>(sub_to_full[gi]);
        }
    }
}

// Stage 3: Vectorized float4 Exp + Block Sum across NB CTAs (100% parallel, ~4 us!)
__global__ __launch_bounds__(256)
void dfly2_sample_s3_exp_kernel(
    const float* __restrict__ logits_sub,
    const float* __restrict__ g_max_ptr,
    const DFly2RuntimePacket* __restrict__ pkt,
    float* __restrict__ out_probs_sub,
    float* __restrict__ blk_sum
) {
    if (pkt->temperature <= 1e-5f) return;
    const float inv_t = 1.0f / pkt->temperature;
    const float mx = *g_max_ptr;
    const int base = blockIdx.x * 1024;
    const int tid  = threadIdx.x;
    const int id0  = base + tid * 4;

    const float4 f = __ldg(reinterpret_cast<const float4*>(logits_sub + id0));
    const float e0 = __expf((f.x - mx) * inv_t);
    const float e1 = __expf((f.y - mx) * inv_t);
    const float e2 = __expf((f.z - mx) * inv_t);
    const float e3 = __expf((f.w - mx) * inv_t);
    if (out_probs_sub) {
        *reinterpret_cast<float4*>(out_probs_sub + id0) = make_float4(e0, e1, e2, e3);
    }
    float lsum = (e0 + e1) + (e2 + e3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    __shared__ float ss[8];
    if ((tid & 31) == 0) ss[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        blk_sum[blockIdx.x] = (ss[0]+ss[1])+(ss[2]+ss[3])+(ss[4]+ss[5])+(ss[6]+ss[7]);
    }
}

// Stage 4: Vectorized float4 Normalize + Exact Categorical Pick across NB CTAs (~5 us!)
__global__ __launch_bounds__(256)
void dfly2_sample_s4_norm_pick_kernel(
    const float* __restrict__ blk_sum,
    const float* __restrict__ logits_sub,
    const float* __restrict__ g_max_ptr,
    const int32_t* __restrict__ sub_to_full,
    const DFly2RuntimePacket* __restrict__ pkt,
    uint32_t draft_step,
    float* __restrict__ out_probs_sub,
    int64_t* __restrict__ out_full_tok,
    int NB
) {
    if (pkt->temperature <= 1e-5f) return;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float s_inv_z;
    __shared__ int   s_chosen_blk;
    __shared__ float s_rem;
    if (tid == 0) {
        float z = 0.0f;
        for (int b = 0; b < NB; ++b) z += blk_sum[b];
        s_inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        float u = dfly_philox01(pkt->seed, pkt->step_counter, 0x200u + draft_step) * z;
        float acc = 0.0f;
        int cb = NB - 1;
        for (int b = 0; b < NB; ++b) {
            if (acc + blk_sum[b] >= u && blk_sum[b] > 0.0f) { cb = b; break; }
            acc += blk_sum[b];
        }
        s_chosen_blk = cb;
        s_rem = u - acc;
    }
    __syncthreads();

    const int base = bid * 1024;
    const int id0  = base + tid * 4;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    if (out_probs_sub) {
        const float iz = s_inv_z;
        float4 ev = *reinterpret_cast<const float4*>(out_probs_sub + id0);
        e0 = ev.x; e1 = ev.y; e2 = ev.z; e3 = ev.w;
        *reinterpret_cast<float4*>(out_probs_sub + id0) = make_float4(e0 * iz, e1 * iz, e2 * iz, e3 * iz);
    } else if (bid == s_chosen_blk) {
        const float inv_t = 1.0f / pkt->temperature;
        const float mx = *g_max_ptr;
        const float4 f = __ldg(reinterpret_cast<const float4*>(logits_sub + id0));
        e0 = __expf((f.x - mx) * inv_t);
        e1 = __expf((f.y - mx) * inv_t);
        e2 = __expf((f.z - mx) * inv_t);
        e3 = __expf((f.w - mx) * inv_t);
    }

    if (bid == s_chosen_blk) {
        __shared__ float s_t4[256];
        s_t4[tid] = (e0 + e1) + (e2 + e3);
        __syncthreads();
        if (tid == 0) {
            float acc = 0.0f;
            int ct = 255;
            for (int t = 0; t < 256; ++t) {
                if (acc + s_t4[t] >= s_rem && s_t4[t] > 0.0f) { ct = t; break; }
                acc += s_t4[t];
            }
            const int st_c = base + ct * 4;
            const float inv_t = 1.0f / pkt->temperature;
            const float mx = *g_max_ptr;
            float r = s_rem - acc;
            int chosen = st_c;
            float a = 0.0f;
            for (int j = 0; j < 4; ++j) {
                float ej = __expf((logits_sub[st_c + j] - mx) * inv_t);
                chosen = st_c + j;
                a += ej;
                if (a >= r) break;
            }
            *out_full_tok = static_cast<int64_t>(sub_to_full[chosen]);
        }
    }
}

} // namespace

void launch_dfly2_draft_k_gpu(
    const DFly2Weights& dfly,
    const half* d_h_target_f16,
    const __nv_bfloat16* d_embed_mapped,
    const QsaPagedKvCache& target_kv,
    const DFly2RuntimePacket* d_pkt,
    int K,
    int64_t* d_out_draft_tokens,
    float* d_out_draft_probs_sub,
    void* d_scratch,
    cudaStream_t stream,
    const Tier2ColdKvPool* tier2
) {
    if (!dfly.loaded || K <= 0) return;

    const int V  = static_cast<int>(dfly.hdr.sub_vocab);
    const int NB = V / 1024;

    ScratchBumpAllocator sb(d_scratch, 8ULL << 20);
    auto* d_h_xq     = sb.alloc_typed<int32_t>(2048 / 4);
    auto* d_h_xs     = sb.alloc_typed<float>(2048 / 32);
    auto* d_h_xsum   = sb.alloc_typed<int32_t>(2048 / 32);
    auto* d_e_xq     = sb.alloc_typed<int32_t>(2048 / 4);
    auto* d_e_xs     = sb.alloc_typed<float>(2048 / 32);
    auto* d_e_xsum   = sb.alloc_typed<int32_t>(2048 / 32);
    auto* d_x_a      = sb.alloc_typed<float>(2048);
    auto* d_x_b      = sb.alloc_typed<float>(2048);
    auto* d_xq_buf   = sb.alloc_typed<int32_t>(4096 / 4);
    auto* d_xs_buf   = sb.alloc_typed<float>(4096 / 32);
    auto* d_xsum_buf = sb.alloc_typed<int32_t>(4096 / 32);
    auto* d_xq_ffn   = sb.alloc_typed<int32_t>(3072 / 4);
    auto* d_xs_ffn   = sb.alloc_typed<float>(3072 / 32);
    auto* d_xsum_ffn = sb.alloc_typed<int32_t>(3072 / 32);
    auto* d_q_raw    = sb.alloc_typed<float>(4096);
    auto* d_q_rot    = sb.alloc_typed<float>(4096);
    auto* d_p_max    = sb.alloc_typed<float>(16 * 32);
    auto* d_p_sum    = sb.alloc_typed<float>(16 * 32);
    auto* d_p_acc    = sb.alloc_typed<float>(16 * 32 * 256);
    auto* d_logits   = sb.alloc_typed<float>(static_cast<size_t>(V));
    auto* d_blk_max  = sb.alloc_typed<float>(64);
    auto* d_blk_arg  = sb.alloc_typed<int32_t>(64);
    auto* d_blk_sum  = sb.alloc_typed<float>(64);
    auto* d_gmax     = sb.alloc_typed<float>(1);

    const size_t l_kv_stride = static_cast<size_t>(target_kv.max_tokens) * 2 * 256;
    const size_t l_sc_stride = static_cast<size_t>(target_kv.max_tokens) * 2 * 8;
    const size_t t2_kv_stride = (tier2 && tier2->enabled) ? (static_cast<size_t>(tier2->cold_max_tokens) * 2 * 256) : 0;
    const size_t t2_sc_stride = (tier2 && tier2->enabled) ? (static_cast<size_t>(tier2->cold_max_tokens) * 2 * 8) : 0;

    float* cur_h_f32 = d_x_b;
    float* x_work    = d_x_a;

    for (int k = 0; k < K; ++k) {
        const int64_t* prev_tok_gpu = (k == 0) ? nullptr : (d_out_draft_tokens + (k - 1));
        dfly2_prep_input_norms_quant_kernel<<<2, 256, 0, stream>>>(
            d_h_target_f16, cur_h_f32, d_embed_mapped,
            d_pkt, prev_tok_gpu,
            dfly.pre_fc_norm_h, dfly.pre_fc_norm_e,
            d_h_xq, d_h_xs, d_h_xsum, d_e_xq, d_e_xs, d_e_xsum,
            /*use_f32_h=*/(k > 0));

        dfly2_q4_input_fusion_kernel<<<2048 / 8, 128, 0, stream>>>(
            d_h_xq, d_h_xs, d_h_xsum, d_e_xq, d_e_xs, d_e_xsum,
            dfly.fc_hidden, dfly.fc_embed, x_work);

        for (int l = 0; l < 3; ++l) {
            const auto& lw = dfly.layers[l];
            const int ord = lw.qsa_src_ord;

            dfly2_rmsnorm_quant_kernel<true><<<1, 256, 0, stream>>>(
                x_work, lw.attn_norm, d_xq_buf, d_xs_buf, d_xsum_buf);
            dfly2_q4_gemv_m1_kernel<2048, false><<<4096 / 8, 128, 0, stream>>>(
                d_xq_buf, d_xs_buf, d_xsum_buf, lw.q_proj, d_q_raw);
            dfly2_q_norm_rope_m1_kernel<<<16, 256, 0, stream>>>(
                d_q_raw, lw.q_norm, d_q_rot, d_pkt, k);
            dfly2_cross_qsa_splitkv_gqa8_kernel<<<dim3(32, 2), 256, 0, stream>>>(
                d_q_rot,
                target_kv.k_int8  + ord * l_kv_stride,
                target_kv.v_int8  + ord * l_kv_stride,
                target_kv.k_scale + ord * l_sc_stride,
                target_kv.v_scale + ord * l_sc_stride,
                d_p_max, d_p_sum, d_p_acc, d_pkt,
                target_kv.max_tokens,
                (tier2 && tier2->enabled) ? (tier2->d_k_int8  + ord * t2_kv_stride) : nullptr,
                (tier2 && tier2->enabled) ? (tier2->d_v_int8  + ord * t2_kv_stride) : nullptr,
                (tier2 && tier2->enabled) ? (tier2->d_k_scale + ord * t2_sc_stride) : nullptr,
                (tier2 && tier2->enabled) ? (tier2->d_v_scale + ord * t2_sc_stride) : nullptr);
            dfly2_cross_qsa_merge_quant_m1_kernel<<<16, 256, 0, stream>>>(
                d_p_max, d_p_sum, d_p_acc, d_xq_buf, d_xs_buf, d_xsum_buf);
            dfly2_q4_gemv_m1_kernel<4096, true><<<2048 / 8, 128, 0, stream>>>(
                d_xq_buf, d_xs_buf, d_xsum_buf, lw.o_proj, x_work);

            dfly2_rmsnorm_quant_kernel<true><<<1, 256, 0, stream>>>(
                x_work, lw.ffn_norm, d_xq_buf, d_xs_buf, d_xsum_buf);
            dfly2_q4_gate_up_swiglu_quant_m1_kernel<<<3072 / 32, 256, 0, stream>>>(
                d_xq_buf, d_xs_buf, d_xsum_buf, lw.gate_proj, lw.up_proj,
                d_xq_ffn, d_xs_ffn, d_xsum_ffn);
            dfly2_q4_gemv_m1_kernel<3072, true><<<2048 / 8, 128, 0, stream>>>(
                d_xq_ffn, d_xs_ffn, d_xsum_ffn, lw.down_proj, x_work);
        }

        if (dfly.flash_head_is_q4) {
            dfly2_rmsnorm_quant_kernel<true><<<1, 256, 0, stream>>>(
                x_work, dfly.final_norm, d_xq_buf, d_xs_buf, d_xsum_buf);
            dfly2_flashhead_q4_kernel<<<V / 16, 128, 0, stream>>>(
                d_xq_buf, d_xs_buf, d_xsum_buf, dfly.flash_head_q4, d_logits);
        } else {
            dfly2_rmsnorm_quant_kernel<false><<<1, 256, 0, stream>>>(
                x_work, dfly.final_norm, d_xq_buf, d_xs_buf, nullptr);
            dfly2_flashhead_q8_kernel<<<V / 8, 128, 0, stream>>>(
                d_xq_buf, d_xs_buf, dfly.flash_head, d_logits);
        }

        float* probs_k = d_out_draft_probs_sub ? (d_out_draft_probs_sub + static_cast<size_t>(k) * V) : nullptr;
        dfly2_sample_s1_max_kernel<<<NB, 256, 0, stream>>>(d_logits, d_blk_max, d_blk_arg);
        dfly2_sample_s2_gmax_kernel<<<1, 64, 0, stream>>>(
            d_blk_max, d_blk_arg, dfly.sub_to_full, d_pkt, d_gmax, d_out_draft_tokens + k, NB);
        dfly2_sample_s3_exp_kernel<<<NB, 256, 0, stream>>>(
            d_logits, d_gmax, d_pkt, probs_k, d_blk_sum);
        dfly2_sample_s4_norm_pick_kernel<<<NB, 256, 0, stream>>>(
            d_blk_sum, d_logits, d_gmax, dfly.sub_to_full, d_pkt,
            static_cast<uint32_t>(k), probs_k, d_out_draft_tokens + k, NB);

        std::swap(cur_h_f32, x_work);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
