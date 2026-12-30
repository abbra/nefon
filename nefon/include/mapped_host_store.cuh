#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "host_hugepage_dma.cuh"

namespace hf {

// Which routed-expert tensor a slot holds. The order defines the kind-major
// layout inside each layer block of the host slab (Gate, then Up, then Down).
enum class MoeTensorKind : int { Gate = 0, Up = 1, Down = 2 };

// Per-tensor byte counts and 256-byte-aligned per-expert strides for an
// L-layer, E-expert sparse MoE. `make()` derives aligned strides and the total
// host slab size. Layout is layer-major, then kind-major, then expert:
//   offset(l, e, k) = l * per_layer + kind_block_off(k) + e * stride_k
// where per_layer = E * (gate_stride + up_stride + down_stride).
struct MappedExpertLayout {
    int num_layers = 0;
    int num_experts = 0;
    size_t gate_bytes = 0;   // max bytes per expert across layers (VRAM bank copy bound)
    size_t up_bytes = 0;
    size_t down_bytes = 0;
    size_t gate_stride = 0;  // 256-byte aligned max stride per expert (VRAM bank slot stride)
    size_t up_stride = 0;
    size_t down_stride = 0;

    // Optional per-layer exact sizes/strides/host-slab offsets for heterogeneous-quant
    // checkpoints (e.g. GGUF UD-IQ3_XXS where layers mix IQ2_S/IQ3_XXS/IQ4_XS/Q2_0/IQ4_NL).
    // Empty when constructed via uniform `make(...)`.
    std::vector<size_t> per_layer_gate_bytes;
    std::vector<size_t> per_layer_up_bytes;
    std::vector<size_t> per_layer_down_bytes;
    std::vector<size_t> per_layer_gate_stride;
    std::vector<size_t> per_layer_up_stride;
    std::vector<size_t> per_layer_down_stride;
    std::vector<size_t> per_layer_gate_off;
    std::vector<size_t> per_layer_up_off;
    std::vector<size_t> per_layer_down_off;
    size_t heterogeneous_slab_bytes = 0;

    static MappedExpertLayout make(int num_layers, int num_experts,
                                   size_t gate_bytes, size_t up_bytes, size_t down_bytes);
    static MappedExpertLayout make_heterogeneous(
        int num_experts,
        const std::vector<size_t>& gate_bytes,
        const std::vector<size_t>& up_bytes,
        const std::vector<size_t>& down_bytes);

    bool is_heterogeneous() const { return !per_layer_gate_stride.empty(); }
    size_t stride(MoeTensorKind kind) const;
    size_t bytes(MoeTensorKind kind) const;
    size_t layer_stride(int layer, MoeTensorKind kind) const;
    size_t layer_bytes(int layer, MoeTensorKind kind) const;
    size_t layer_total_bytes(int layer) const;
    // Total host slab bytes (compact per-layer when heterogeneous, uniform otherwise).
    size_t total_slab_bytes() const;
};

// Tunables for MappedHostExpertStore::init().
struct MappedHostStoreOptions {
    bool allow_zero_copy = true;  // when false, skip cudaHostRegister (host-only fallback)
    size_t max_total_bytes = 0;   // 0 = unlimited; otherwise a hard cap on the slab
};

// Zero-copy, HugePage-backed host RAM store for oversized sparse-MoE expert
// weights (gate / up / down). Expert tensors live in pinned host DRAM registered
// with cudaHostRegisterMapped | cudaHostRegisterPortable so the GPU can read them
// over PCIe without a CPU bounce-copy. When registration is unavailable the store
// still works host-side (zero_copy_mapped() == false) and callers copy explicitly.
//
// VRAM footprint is ~0: the slab is host RAM; only a handful of device pointers
// are cached. Safe to init alongside a live :8082 server (< 8 MiB VRAM).
class MappedHostExpertStore {
public:
    MappedHostExpertStore() = default;
    ~MappedHostExpertStore();

    MappedHostExpertStore(const MappedHostExpertStore&) = delete;
    MappedHostExpertStore& operator=(const MappedHostExpertStore&) = delete;

    // Allocates the host slab (2 MiB hugepage-backed when available) and, when
    // opts.allow_zero_copy, registers it for zero-copy device access. Returns
    // true when the zero-copy device mapping is active, false on host-only
    // fallback. Idempotent: re-init frees any prior slab first.
    bool init(int device_id, const MappedExpertLayout& layout,
              const MappedHostStoreOptions& opts = {});
    void release();

    bool zero_copy_mapped() const { return zero_copy_mapped_; }
    bool initialized() const { return region_.ptr != nullptr; }
    const MappedExpertLayout& layout() const { return layout_; }
    size_t total_bytes() const { return layout_.total_slab_bytes(); }
    int device_id() const { return device_id_; }

    // Host pointer to one expert tensor; nullptr when out of range or released.
    uint8_t* host_expert_ptr(int layer, int expert, MoeTensorKind kind);
    const uint8_t* host_expert_ptr(int layer, int expert, MoeTensorKind kind) const;

    // Zero-copy device pointer; nullptr when not zero_copy_mapped() or out of range.
    const uint8_t* device_expert_ptr(int layer, int expert, MoeTensorKind kind) const;

    // Device-visible base of the (layer, kind) expert block; nullptr when not
    // zero_copy_mapped() or out of range. Handy for building pointer tables.
    const uint8_t* device_layer_base(int layer, MoeTensorKind kind) const;

    // Persistent device pointer table [num_layers] of device_layer_base(l, kind)
    // for the given kind. Pre-built inside init() when zero_copy_mapped() is true
    // so fill launchers stay 100% capture-safe (zero runtime cudaMalloc / sync).
    // Caller must NOT free it; release() frees the tables.
    const uint8_t* const* device_layer_bases(MoeTensorKind kind) const;

    static size_t slab_bytes_for(const MappedExpertLayout& layout);

private:
    size_t offset_of(int layer, int expert, MoeTensorKind kind) const;
    bool valid_layer(int layer) const;
    static bool valid_kind(MoeTensorKind kind);

    MappedExpertLayout layout_{};
    HugePageRegion region_{};          // host slab (munmap/free handled by free_hugepage)
    std::vector<void*> registered_chunks_;  // <= 2 GiB chunks registered via cudaHostRegister
    const uint8_t* d_slab_ = nullptr;  // device-visible base (verified via cudaPointerGetAttributes)
    int device_id_ = 0;
    bool zero_copy_mapped_ = false;
    // Device pointer tables built in init(), one per MoeTensorKind (Gate/Up/Down).
    std::array<const uint8_t* const*, 3> d_layer_base_tables_ = {nullptr, nullptr, nullptr};
};

// Test helper wrapper (no cross-TU __global__ launch!): copies `n_bytes` from
// mapped device pointer `d_src` to `d_dst` on GPU to verify zero-copy visibility.
void launch_mapped_probe_copy(const uint8_t* d_src, uint8_t* d_dst,
                              size_t n_bytes, cudaStream_t stream = nullptr);

}  // namespace hf
