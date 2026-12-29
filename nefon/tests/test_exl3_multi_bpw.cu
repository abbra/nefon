// EXL3 multi-BPW GPU dequant + linear parity: K = 1, 2, 3, 4, 5, 6, 8.
//
// For every supported bit width the kernel:
//   1. decodes one 16x16 mul1 trellis tile with dq8_mul1_bits_mma_a<K> and compares
//      it bit-exactly against an independent in-kernel reference that walks the
//      ExLlamaV3 bit stream (MSB-first, tail-biting) without any lane shuffles;
//   2. checks the smem/direct overloads against the unified decoder where one exists;
//   3. scatters both results into the m16n8k16 Operand-A fragment layout and compares
//      a 16-wide linear projection (fragment mapping parity).
#include "exl3_sm86/mcg_codebook.cuh"
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("  [ok]   %s\n", msg);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", msg);
    }
}

// Independent reference: element t owns the 16-bit window ending at bit (t + 257) * BITS
// of the MSB-first tail-biting bit stream.
template <int BITS>
__device__ __forceinline__ uint16_t naive_state(const uint32_t* __restrict__ tile, int t) {
    constexpr int total_bits = 256 * BITS;
    const int b_start = (t + 257) * BITS - 16;
    uint32_t val = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int p = (b_start + i) % total_bits;
        const int w = p >> 5;
        const int bit_pos = 31 - (p & 31);
        val = (val << 1) | ((tile[w] >> bit_pos) & 1u);
    }
    return static_cast<uint16_t>(val);
}

template <int BITS>
__global__ void exl3_multi_bpw_kernel(
    const uint32_t* __restrict__ tiles,
    int* __restrict__ mismatch_dequant,
    int* __restrict__ mismatch_linear
) {
    __shared__ float wt[16][16];
    __shared__ float wr[16][16];
    __shared__ float xv[16];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint32_t* tp = tiles + static_cast<size_t>(blockIdx.x) * (8 * BITS);
    const hf::Dq5LaneMeta m5(lane);
    const hf::Dq6LaneMeta m6(lane);

    uint32_t a0, a1, a2, a3;
    hf::dq8_mul1_bits_mma_a<BITS>(tp, lane, m5, m6, a0, a1, a2, a3);

    uint16_t st[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = naive_state<BITS>(tp, lane * 8 + i);
    const half2 r00 = hf::decode_mul1_2(st[0], st[1]);
    const half2 r01 = hf::decode_mul1_2(st[2], st[3]);
    const half2 r10 = hf::decode_mul1_2(st[4], st[5]);
    const half2 r11 = hf::decode_mul1_2(st[6], st[7]);
    const uint32_t ref0 = *reinterpret_cast<const uint32_t*>(&r00);
    const uint32_t ref1 = *reinterpret_cast<const uint32_t*>(&r10);
    const uint32_t ref2 = *reinterpret_cast<const uint32_t*>(&r01);
    const uint32_t ref3 = *reinterpret_cast<const uint32_t*>(&r11);
    if (a0 != ref0 || a1 != ref1 || a2 != ref2 || a3 != ref3) atomicAdd(mismatch_dequant, 1);

    // Direct / smem-compatible overloads (where provided) must agree with the unified decoder.
    if constexpr (BITS == 1 || BITS == 2 || BITS == 3 || BITS == 4 || BITS == 6) {
        uint32_t b0, b1, b2, b3;
        if constexpr (BITS == 1)      hf::dq8_mul1_1bit_mma_a(tp, lane, b0, b1, b2, b3);
        else if constexpr (BITS == 2) hf::dq8_mul1_2bit_mma_a(tp, lane, b0, b1, b2, b3);
        else if constexpr (BITS == 3) hf::dq8_mul1_3bit_mma_a(tp, lane, b0, b1, b2, b3);
        else if constexpr (BITS == 4) hf::dq8_mul1_4bit_reg_mma_a(tp[lane], lane, b0, b1, b2, b3);
        else                          hf::dq8_mul1_6bit_vara_mma_a(tp, m6, b0, b1, b2, b3);
        if (b0 != a0 || b1 != a1 || b2 != a2 || b3 != a3) atomicAdd(mismatch_dequant, 1);
    }

    // Scatter into the m16n8k16 Operand-A layout:
    //   a0 -> (n, k), a1 -> (n+8, k), a2 -> (n, k+8), a3 -> (n+8, k+8)
    const int n0 = lane >> 2;
    const int k0 = (lane & 3) << 1;
    auto put = [&](float (*w)[16], uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
        const half2 p0 = *reinterpret_cast<const half2*>(&u0);
        const half2 p1 = *reinterpret_cast<const half2*>(&u1);
        const half2 p2 = *reinterpret_cast<const half2*>(&u2);
        const half2 p3 = *reinterpret_cast<const half2*>(&u3);
        w[n0][k0]         = __low2float(p0);  w[n0][k0 + 1]         = __high2float(p0);
        w[n0 + 8][k0]     = __low2float(p1);  w[n0 + 8][k0 + 1]     = __high2float(p1);
        w[n0][k0 + 8]     = __low2float(p2);  w[n0][k0 + 9]         = __high2float(p2);
        w[n0 + 8][k0 + 8] = __low2float(p3);  w[n0 + 8][k0 + 9]     = __high2float(p3);
    };
    put(wt, a0, a1, a2, a3);
    put(wr, ref0, ref1, ref2, ref3);
    if (lane < 16) xv[lane] = static_cast<float>(static_cast<int>(lane % 7) - 3);
    __syncthreads();

    if (lane < 16) {
        float yt = 0.0f, yr = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            yt += xv[k] * wt[lane][k];
            yr += xv[k] * wr[lane][k];
        }
        if (fabsf(yt - yr) > 1e-4f * (1.0f + fabsf(yr))) atomicAdd(mismatch_linear, 1);
    }
}

struct TestBuffers {
    uint32_t* tiles = nullptr;
    int* mismatch_dequant = nullptr;
    int* mismatch_linear = nullptr;
};

TestBuffers alloc_buffers(size_t n_words) {
    TestBuffers b;
    if (cudaMalloc(&b.tiles, n_words * sizeof(uint32_t)) != cudaSuccess) std::abort();
    if (cudaMalloc(&b.mismatch_dequant, sizeof(int)) != cudaSuccess) std::abort();
    if (cudaMalloc(&b.mismatch_linear, sizeof(int)) != cudaSuccess) std::abort();
    if (cudaMemset(b.mismatch_dequant, 0, sizeof(int)) != cudaSuccess) std::abort();
    if (cudaMemset(b.mismatch_linear, 0, sizeof(int)) != cudaSuccess) std::abort();
    return b;
}

void free_buffers(TestBuffers& b) {
    cudaFree(b.tiles);
    cudaFree(b.mismatch_dequant);
    cudaFree(b.mismatch_linear);
}

// Run one bit width; returns true when every check passed.
bool run_bits(int bits, const std::vector<uint32_t>& host_tiles, int n_tiles) {
    TestBuffers buf = alloc_buffers(host_tiles.size());
    if (cudaMemcpy(buf.tiles, host_tiles.data(), host_tiles.size() * sizeof(uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        std::abort();
    }
    switch (bits) {
        case 1: exl3_multi_bpw_kernel<1><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 2: exl3_multi_bpw_kernel<2><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 3: exl3_multi_bpw_kernel<3><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 4: exl3_multi_bpw_kernel<4><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 5: exl3_multi_bpw_kernel<5><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        case 6: exl3_multi_bpw_kernel<6><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
        default: exl3_multi_bpw_kernel<8><<<n_tiles, 32>>>(buf.tiles, buf.mismatch_dequant, buf.mismatch_linear); break;
    }
    int h_dequant = -1, h_linear = -1;
    const bool ok =
        cudaDeviceSynchronize() == cudaSuccess &&
        cudaMemcpy(&h_dequant, buf.mismatch_dequant, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
        cudaMemcpy(&h_linear, buf.mismatch_linear, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
        h_dequant == 0 && h_linear == 0;
    if (!ok) {
        std::printf("  K=%d: dequant mismatches=%d linear mismatches=%d\n", bits, h_dequant, h_linear);
    }
    free_buffers(buf);
    return ok;
}

} // namespace

int main() {
    std::printf("== EXL3 multi-BPW (K = 1,2,3,4,5,6,8) ==\n");

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaSetDevice(dev) != cudaSuccess) {
        std::printf("  [skip] no GPU device\n");
        return 0;
    }

    std::mt19937 rng(20261216u);
    const int n_tiles = 8;
    for (int bits : {1, 2, 3, 4, 5, 6, 8}) {
        std::vector<uint32_t> host_tiles(static_cast<size_t>(n_tiles) * 8 * bits);
        for (auto& v : host_tiles) v = rng();
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "K=%d (%d u32 / %d B per tile): GPU dequant bit-exact + fragment linear parity",
                      bits, 8 * bits, 32 * bits);
        check(run_bits(bits, host_tiles, n_tiles), msg);
    }

    if (g_fail == 0) std::printf("ALL PASS\n");
    return g_fail ? 1 : 0;
}
