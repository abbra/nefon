#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#define HF_CUDA_CHECK(call)                                                      \
    do {                                                                         \
        cudaError_t _err = (call);                                               \
        if (_err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ +  \
                                     ":" + std::to_string(__LINE__) + " (" +     \
                                     #call + "): " + cudaGetErrorString(_err));  \
        }                                                                        \
    } while (0)

namespace hf {

inline constexpr size_t align_up(size_t val, size_t alignment = 256) {
    return (val + alignment - 1) & ~(alignment - 1);
}

// Single contiguous static GPU VRAM arena (zero runtime cudaMalloc after init).
// Supports sub-arena partitioning and sm_86 4.5 MiB L2 persistence window pinning.
class StaticGpuArena {
public:
    StaticGpuArena() = default;
    ~StaticGpuArena();

    StaticGpuArena(const StaticGpuArena&) = delete;
    StaticGpuArena& operator=(const StaticGpuArena&) = delete;

    // Allocates `total_bytes` (or auto-caps to free_vram - driver_headroom_bytes).
    // 448 MiB headroom accommodates CUDA runtime, cuBLAS workspaces, multi-bitrate EXL3 CUBINs,
    // and pre-captured M=1 + bucketed M=2..8 verify + K=1..3 MTP CUDA graphs on 24 GB GPUs.
    void init(int device_id, size_t target_bytes, size_t driver_headroom_bytes = 448ULL << 20);
    void release();

    // Bump-allocate a 256-byte aligned slice from the static arena.
    void* alloc(size_t bytes, const char* tag = "anon", size_t alignment = 256);

    template <typename T>
    T* alloc_typed(size_t count, const char* tag = "typed", size_t alignment = 256) {
        return static_cast<T*>(alloc(count * sizeof(T), tag, alignment));
    }

    // Claims ALL remaining bytes in the arena (used for Dedicated QSA KV Cache Pool).
    void* alloc_remaining(size_t* out_bytes, const char* tag = "qsa_kv_pool", size_t alignment = 256);

    // Freeze arena: any further alloc() throws to guarantee zero runtime allocation.
    void freeze() { frozen_ = true; }

    // Configure sm_86 persisting L2 window (up to 4.5 MiB on RTX 3090).
    void enable_l2_persistence(size_t window_bytes = (45ULL << 20) / 10);
    void pin_l2_buffer(cudaStream_t stream, void* ptr, size_t bytes, float hit_ratio = 1.0f);
    void reset_l2_policy(cudaStream_t stream);

    void* base() const { return base_; }
    size_t capacity() const { return capacity_; }
    size_t used() const { return offset_; }
    size_t remaining() const { return capacity_ - offset_; }
    int device_id() const { return device_id_; }
    size_t max_l2_persist_bytes() const { return max_l2_persist_bytes_; }

private:
    int device_id_ = 0;
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t max_l2_persist_bytes_ = 0;
    bool frozen_ = false;
};

// Simple linear bump allocator over a pre-allocated scratch partition (reset per step, zero cudaMalloc).
class ScratchBumpAllocator {
public:
    ScratchBumpAllocator() = default;
    ScratchBumpAllocator(void* base, size_t capacity) : base_(static_cast<uint8_t*>(base)), capacity_(capacity) {}

    void init(void* base, size_t capacity) {
        base_ = static_cast<uint8_t*>(base);
        capacity_ = capacity;
        offset_ = 0;
        high_water_ = 0;
    }

    void reset() { offset_ = 0; }

    void* alloc(size_t bytes, size_t alignment = 256) {
        size_t aligned_off = align_up(offset_, alignment);
        size_t next = aligned_off + bytes;
        if (next > capacity_) {
            throw std::runtime_error("ScratchBumpAllocator overflow: need " + std::to_string(next) +
                                     " bytes, capacity " + std::to_string(capacity_));
        }
        offset_ = next;
        if (offset_ > high_water_) high_water_ = offset_;
        return base_ + aligned_off;
    }

    template <typename T>
    T* alloc_typed(size_t count, size_t alignment = 256) {
        return static_cast<T*>(alloc(count * sizeof(T), alignment));
    }

    size_t used() const { return offset_; }
    size_t high_water() const { return high_water_; }
    size_t capacity() const { return capacity_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t high_water_ = 0;
};

} // namespace hf
