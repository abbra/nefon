#include "arena_allocator.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace hf {

StaticGpuArena::~StaticGpuArena() {
    release();
}

void StaticGpuArena::init(int device_id, size_t target_bytes, size_t driver_headroom_bytes) {
    release();
    device_id_ = device_id;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    cudaDeviceProp prop{};
    HF_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id_));
#if defined(NEFON_USE_HIP)
    max_l2_persist_bytes_ = 0;
#else
    max_l2_persist_bytes_ = prop.persistingL2CacheMaxSize;
#endif

    size_t free_mem = 0, total_mem = 0;
    HF_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    size_t max_safe = (free_mem > driver_headroom_bytes) ? (free_mem - driver_headroom_bytes) : 0;
    size_t alloc_bytes = std::min(target_bytes, max_safe);
    alloc_bytes = alloc_bytes & ~((1ULL << 20) - 1); // 1 MiB granularity

    if (alloc_bytes == 0) {
        throw std::runtime_error("StaticGpuArena: insufficient free VRAM on GPU " +
                                 std::to_string(device_id_));
    }

    HF_CUDA_CHECK(cudaMalloc(&base_, alloc_bytes));
    capacity_ = alloc_bytes;
    offset_ = 0;
    frozen_ = false;

#if defined(NEFON_USE_HIP)
    std::fprintf(stderr,
                 "[Arena] GPU %d (%s, %s, %d CUs, integrated=%d): allocated static %.1f MiB / %.1f MiB total "
                 "(free before %.1f MiB)\n",
                 device_id_, prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.integrated,
                 double(capacity_) / (1024.0 * 1024.0),
                 double(total_mem) / (1024.0 * 1024.0),
                 double(free_mem) / (1024.0 * 1024.0));
#else
    std::fprintf(stderr,
                 "[Arena] GPU %d (%s, sm_%d%d): allocated static %.1f MiB / %.1f MiB total "
                 "(free before %.1f MiB, L2 persist max %.2f MiB)\n",
                 device_id_, prop.name, prop.major, prop.minor,
                 double(capacity_) / (1024.0 * 1024.0),
                 double(total_mem) / (1024.0 * 1024.0),
                 double(free_mem) / (1024.0 * 1024.0),
                 double(max_l2_persist_bytes_) / (1024.0 * 1024.0));
#endif
}

void StaticGpuArena::release() {
    if (base_ != nullptr) {
        cudaSetDevice(device_id_);
        cudaFree(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
    frozen_ = false;
}

void* StaticGpuArena::alloc(size_t bytes, const char* tag, size_t alignment) {
    if (frozen_) {
        throw std::runtime_error(std::string("StaticGpuArena is frozen; attempted runtime alloc: ") + tag);
    }
    size_t aligned_off = align_up(offset_, alignment);
    size_t next = aligned_off + bytes;
    if (next > capacity_) {
        throw std::runtime_error(std::string("StaticGpuArena OOM on '") + tag + "': need " +
                                 std::to_string(bytes / (1024.0 * 1024.0)) + " MiB, only " +
                                 std::to_string((capacity_ - aligned_off) / (1024.0 * 1024.0)) + " MiB left");
    }
    offset_ = next;
    return static_cast<uint8_t*>(base_) + aligned_off;
}

void* StaticGpuArena::alloc_remaining(size_t* out_bytes, const char* tag, size_t alignment) {
    if (frozen_) {
        throw std::runtime_error(std::string("StaticGpuArena is frozen; attempted alloc_remaining: ") + tag);
    }
    size_t aligned_off = align_up(offset_, alignment);
    if (aligned_off >= capacity_) {
        *out_bytes = 0;
        return nullptr;
    }
    size_t avail = capacity_ - aligned_off;
    offset_ = capacity_;
    *out_bytes = avail;
    std::fprintf(stderr, "[Arena] Claimed remaining %.2f MiB for '%s'\n",
                 double(avail) / (1024.0 * 1024.0), tag);
    return static_cast<uint8_t*>(base_) + aligned_off;
}

void StaticGpuArena::enable_l2_persistence(size_t window_bytes) {
#if defined(NEFON_USE_HIP)
    (void)window_bytes;
#else
    if (max_l2_persist_bytes_ == 0) return;
    size_t sz = std::min(window_bytes, max_l2_persist_bytes_);
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    HF_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, sz));
#endif
}

void StaticGpuArena::pin_l2_buffer(cudaStream_t stream, void* ptr, size_t bytes, float hit_ratio) {
#if defined(NEFON_USE_HIP)
    (void)stream; (void)ptr; (void)bytes; (void)hit_ratio;
#else
    if (max_l2_persist_bytes_ == 0 || bytes == 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = std::min(bytes, max_l2_persist_bytes_);
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    HF_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
#endif
}

void StaticGpuArena::reset_l2_policy(cudaStream_t stream) {
#if defined(NEFON_USE_HIP)
    (void)stream;
#else
    if (max_l2_persist_bytes_ == 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    HF_CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
    HF_CUDA_CHECK(cudaCtxResetPersistingL2Cache());
#endif
}

} // namespace hf
