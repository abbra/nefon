#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace hf {

// LDS-only workgroup barrier for RDNA3 / RDNA3.5 K-loops where threads communicate
// solely via __shared__ LDS (e.g. WMMA tile staging and per-CTA LUTs).
// Avoids HIP __syncthreads()'s buffer_gl0_inv on gfx11xx so the 32 KiB L0 data cache
// stays hot for activation tiles, superblock headers, and K/V cache reads.
// Falls back cleanly to __syncthreads() on gfx12xx and NVIDIA CUDA.
__device__ __forceinline__ void nefon_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

struct NefonGpuProfile {
    int num_cus = 0;            // cudaDeviceProp::multiProcessorCount (RDNA3 reports WGPs or CUs)
    size_t l2_bytes = 0;        // cudaDeviceProp::l2CacheSize
    size_t total_vram_bytes = 0;// cudaDeviceProp::totalGlobalMem
    bool is_uma = false;        // prop.integrated != 0
    bool is_rdna35 = false;     // gcnArchName starts with "gfx115"
    bool is_small_uma = false;  // integrated UMA iGPU with <= 16 CUs (e.g. gfx1150 8-WGP / 16-CU Radeon 890M)
    int wmma_group_m = 4;       // L2-aware M-tile swizzle group size for BM128 WMMA prefill kernels
    int attn_base_sk = 24;      // WGP-proportional base split-K for SWA / KVarN WMMA decode attention
};

inline const NefonGpuProfile& nefon_gpu_profile(int dev_arg = -1) {
    static NefonGpuProfile cache[32];
    static std::atomic<int> ready[32]{};
    int dev = dev_arg;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
    }
    const int slot = (dev >= 0 && dev < 32) ? dev : 0;
    if (ready[slot].load(std::memory_order_acquire) == 2) {
        return cache[slot];
    }
    NefonGpuProfile p{};
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, slot) == cudaSuccess) {
        p.num_cus = prop.multiProcessorCount;
        p.l2_bytes = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : 0ULL;
        p.total_vram_bytes = prop.totalGlobalMem;
        p.is_uma = (prop.integrated != 0);
#if defined(__HIP_PLATFORM_AMD__)
        p.is_rdna35 = (std::strncmp(prop.gcnArchName, "gfx115", 6) == 0);
        p.is_small_uma = (p.is_uma && p.num_cus > 0 && p.num_cus <= 16);
        if (p.is_small_uma || (p.l2_bytes > 0 && p.l2_bytes <= (2560ULL << 10))) {
            p.wmma_group_m = 1; // <= 2.5 MiB L2 (e.g. gfx1150 2 MiB): keep single 128-row X tile resident
        } else if (p.l2_bytes > 0 && p.l2_bytes <= (4608ULL << 10)) {
            p.wmma_group_m = 2; // 3-4 MiB L2
        } else {
            p.wmma_group_m = 4; // >= 6 MiB L2 (e.g. gfx1100 6 MiB + 96 MiB MALL)
        }
        if (p.is_small_uma) {
            // Small UMA iGPUs (e.g. 8-WGP / 16-CU gfx1150): 4 base CTAs * 8 = 32 CTAs
            // saturates all WGPs while cutting split-K UMA partial traffic & combine work 3x.
            p.attn_base_sk = 8;
        } else if (p.is_uma || p.is_rdna35) {
            // Larger UMA / RDNA3.5 (e.g. 40-CU Strix Halo gfx1151).
            p.attn_base_sk = 24;
        } else if (p.num_cus == 48 || p.num_cus == 96) {
            // 48-WGP / 96-CU RDNA3 (RX 7900 XTX): sk=24 gives 96 CTAs at M=16 (exact 2 CTAs/WGP)
            // and 192 CTAs at M=32 (exact 4 CTAs/WGP), avoiding sk=32's 33% wave tail.
            p.attn_base_sk = 24;
        } else if (p.num_cus >= 32) {
            p.attn_base_sk = 32;
        } else if (p.num_cus > 16) {
            p.attn_base_sk = 16;
        } else {
            p.attn_base_sk = 8;
        }
#else
        p.attn_base_sk = 32;
#endif
    }
    if (const char* env = std::getenv("NEFON_WMMA_GROUP_M"); env && env[0] != '\0') {
        int v = std::atoi(env);
        if (v == 1 || v == 2 || v == 4) p.wmma_group_m = v;
    }
    int expected = 0;
    if (ready[slot].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        cache[slot] = p;
        ready[slot].store(2, std::memory_order_release);
    } else {
        while (ready[slot].load(std::memory_order_acquire) != 2) {}
    }
    return cache[slot];
}

} // namespace hf
