// MappedHostExpertStore implementation (Task 1 of the In-Graph MoE Cache plan).
//
// Allocates a 2 MiB hugepage-backed host slab, registers it with
// cudaHostRegisterMapped | cudaHostRegisterPortable for zero-copy device reads,
// and caches the device-visible base pointer. Falls back to a host-only store
// (zero_copy_mapped() == false) when registration is unavailable or disabled.

#include "mapped_host_store.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "arena_allocator.cuh"  // HF_CUDA_CHECK, hf::align_up

namespace hf {

// --- MappedExpertLayout -------------------------------------------------------

MappedExpertLayout MappedExpertLayout::make(int num_layers, int num_experts,
                                            size_t gate_bytes, size_t up_bytes,
                                            size_t down_bytes) {
    MappedExpertLayout L;
    L.num_layers = num_layers;
    L.num_experts = num_experts;
    L.gate_bytes = gate_bytes;
    L.up_bytes = up_bytes;
    L.down_bytes = down_bytes;
    // 256-byte aligned per-expert strides (matches StaticGpuArena alignment).
    L.gate_stride = align_up(gate_bytes, 256);
    L.up_stride = align_up(up_bytes, 256);
    L.down_stride = align_up(down_bytes, 256);
    return L;
}

MappedExpertLayout MappedExpertLayout::make_heterogeneous(
    int num_experts,
    const std::vector<size_t>& gate_bytes,
    const std::vector<size_t>& up_bytes,
    const std::vector<size_t>& down_bytes) {
    MappedExpertLayout L;
    const int num_layers = static_cast<int>(gate_bytes.size());
    if (num_layers <= 0 || num_experts <= 0 ||
        up_bytes.size() != gate_bytes.size() ||
        down_bytes.size() != gate_bytes.size()) {
        return L;
    }
    L.num_layers = num_layers;
    L.num_experts = num_experts;
    L.per_layer_gate_bytes = gate_bytes;
    L.per_layer_up_bytes = up_bytes;
    L.per_layer_down_bytes = down_bytes;
    L.per_layer_gate_stride.resize(static_cast<size_t>(num_layers));
    L.per_layer_up_stride.resize(static_cast<size_t>(num_layers));
    L.per_layer_down_stride.resize(static_cast<size_t>(num_layers));
    L.per_layer_gate_off.resize(static_cast<size_t>(num_layers));
    L.per_layer_up_off.resize(static_cast<size_t>(num_layers));
    L.per_layer_down_off.resize(static_cast<size_t>(num_layers));

    const size_t E = static_cast<size_t>(num_experts);
    size_t cursor = 0;
    for (int l = 0; l < num_layers; ++l) {
        const size_t ul = static_cast<size_t>(l);
        const size_t gb = gate_bytes[ul];
        const size_t ub = up_bytes[ul];
        const size_t db = down_bytes[ul];
        const size_t gs = align_up(gb, 256);
        const size_t us = align_up(ub, 256);
        const size_t ds = align_up(db, 256);
        L.per_layer_gate_stride[ul] = gs;
        L.per_layer_up_stride[ul] = us;
        L.per_layer_down_stride[ul] = ds;
        // Page-align (4 KiB) each (layer, kind) block so chunked cudaHostRegister
        // splits strictly on block boundaries and NEVER cuts an expert tensor in half.
        cursor = align_up(cursor, 4096);
        L.per_layer_gate_off[ul] = cursor;
        cursor = align_up(cursor + E * gs, 4096);
        L.per_layer_up_off[ul] = cursor;
        cursor = align_up(cursor + E * us, 4096);
        L.per_layer_down_off[ul] = cursor;
        cursor += E * ds;

        L.gate_bytes = std::max(L.gate_bytes, gb);
        L.up_bytes = std::max(L.up_bytes, ub);
        L.down_bytes = std::max(L.down_bytes, db);
        L.gate_stride = std::max(L.gate_stride, gs);
        L.up_stride = std::max(L.up_stride, us);
        L.down_stride = std::max(L.down_stride, ds);
    }
    L.heterogeneous_slab_bytes = cursor;
    return L;
}

size_t MappedExpertLayout::stride(MoeTensorKind kind) const {
    switch (kind) {
        case MoeTensorKind::Gate: return gate_stride;
        case MoeTensorKind::Up: return up_stride;
        case MoeTensorKind::Down: return down_stride;
    }
    return 0;
}

size_t MappedExpertLayout::bytes(MoeTensorKind kind) const {
    switch (kind) {
        case MoeTensorKind::Gate: return gate_bytes;
        case MoeTensorKind::Up: return up_bytes;
        case MoeTensorKind::Down: return down_bytes;
    }
    return 0;
}

size_t MappedExpertLayout::layer_stride(int layer, MoeTensorKind kind) const {
    if (!is_heterogeneous() || layer < 0 || layer >= num_layers) return stride(kind);
    const size_t ul = static_cast<size_t>(layer);
    switch (kind) {
        case MoeTensorKind::Gate: return per_layer_gate_stride[ul];
        case MoeTensorKind::Up: return per_layer_up_stride[ul];
        case MoeTensorKind::Down: return per_layer_down_stride[ul];
    }
    return 0;
}

size_t MappedExpertLayout::layer_bytes(int layer, MoeTensorKind kind) const {
    if (!is_heterogeneous() || layer < 0 || layer >= num_layers) return bytes(kind);
    const size_t ul = static_cast<size_t>(layer);
    switch (kind) {
        case MoeTensorKind::Gate: return per_layer_gate_bytes[ul];
        case MoeTensorKind::Up: return per_layer_up_bytes[ul];
        case MoeTensorKind::Down: return per_layer_down_bytes[ul];
    }
    return 0;
}

size_t MappedExpertLayout::layer_total_bytes(int layer) const {
    return layer_bytes(layer, MoeTensorKind::Gate) +
           layer_bytes(layer, MoeTensorKind::Up) +
           layer_bytes(layer, MoeTensorKind::Down);
}

size_t MappedExpertLayout::total_slab_bytes() const {
    if (num_layers <= 0 || num_experts <= 0) return 0;
    if (is_heterogeneous()) return heterogeneous_slab_bytes;
    return static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts) *
           (gate_stride + up_stride + down_stride);
}

size_t MappedHostExpertStore::slab_bytes_for(const MappedExpertLayout& layout) {
    return layout.total_slab_bytes();
}

// --- MappedHostExpertStore ----------------------------------------------------

MappedHostExpertStore::~MappedHostExpertStore() { release(); }

bool MappedHostExpertStore::valid_layer(int layer) const {
    return layer >= 0 && layer < layout_.num_layers;
}

bool MappedHostExpertStore::valid_kind(MoeTensorKind kind) {
    const int k = static_cast<int>(kind);
    return k == static_cast<int>(MoeTensorKind::Gate) ||
           k == static_cast<int>(MoeTensorKind::Up) ||
           k == static_cast<int>(MoeTensorKind::Down);
}

size_t MappedHostExpertStore::offset_of(int layer, int expert, MoeTensorKind kind) const {
    if (layout_.is_heterogeneous()) {
        const size_t ul = static_cast<size_t>(layer);
        size_t block_off = 0;
        size_t s = 0;
        switch (kind) {
            case MoeTensorKind::Gate:
                block_off = layout_.per_layer_gate_off[ul];
                s = layout_.per_layer_gate_stride[ul];
                break;
            case MoeTensorKind::Up:
                block_off = layout_.per_layer_up_off[ul];
                s = layout_.per_layer_up_stride[ul];
                break;
            case MoeTensorKind::Down:
                block_off = layout_.per_layer_down_off[ul];
                s = layout_.per_layer_down_stride[ul];
                break;
        }
        return block_off + static_cast<size_t>(expert) * s;
    }

    const size_t E = static_cast<size_t>(layout_.num_experts);
    const size_t per_layer = E * (layout_.gate_stride + layout_.up_stride + layout_.down_stride);
    const size_t base = static_cast<size_t>(layer) * per_layer;

    size_t kind_off = 0;
    size_t stride = 0;
    switch (kind) {
        case MoeTensorKind::Gate:
            kind_off = 0;
            stride = layout_.gate_stride;
            break;
        case MoeTensorKind::Up:
            kind_off = E * layout_.gate_stride;
            stride = layout_.up_stride;
            break;
        case MoeTensorKind::Down:
            kind_off = E * (layout_.gate_stride + layout_.up_stride);
            stride = layout_.down_stride;
            break;
    }
    return base + kind_off + static_cast<size_t>(expert) * stride;
}

bool MappedHostExpertStore::init(int device_id, const MappedExpertLayout& layout,
                                 const MappedHostStoreOptions& opts) {
    release();  // idempotent: free any prior slab first
    layout_ = layout;
    device_id_ = device_id;
    zero_copy_mapped_ = false;
    d_slab_ = nullptr;

    HF_CUDA_CHECK(cudaSetDevice(device_id));

    const size_t total = layout.total_slab_bytes();
    if (total == 0) return false;  // empty layout: nothing to allocate
    if (opts.max_total_bytes > 0 && total > opts.max_total_bytes) {
        throw std::runtime_error(
            "MappedHostExpertStore: slab " + std::to_string(total) +
            " B exceeds cap " + std::to_string(opts.max_total_bytes) + " B");
    }

    // 2 MiB hugepage-backed host slab. register_cuda=false because we register
    // ourselves below so we can add cudaHostRegisterPortable.
    region_ = HostHugePageDma::alloc_hugepage(total, /*read_only=*/false,
                                              /*strict_hugepages=*/false,
                                              /*register_cuda=*/false);

    if (!opts.allow_zero_copy) return false;  // host-only fallback

    // Zero-copy registration in <= 2 GiB chunks so large slabs (40–90 GiB) do not
    // hit single-call cudaHostRegister driver limits. Split strictly on 4 KiB
    // page-aligned (layer, kind) block boundaries so NO expert tensor ever straddles
    // two separately registered host regions (cudaMemcpyAsync rejects cross-region copies).
    constexpr size_t kRegChunk = 2ULL << 30;
    std::vector<size_t> safe_splits;
    safe_splits.push_back(0);
    for (int l = 0; l < layout_.num_layers; ++l) {
        for (int k = 0; k < 3; ++k) {
            const size_t off = offset_of(l, 0, static_cast<MoeTensorKind>(k));
            if (off > safe_splits.back() && off < region_.bytes && (off & 4095ULL) == 0ULL) {
                safe_splits.push_back(off);
            }
        }
    }
    if (safe_splits.back() < region_.bytes) safe_splits.push_back(region_.bytes);

    std::vector<std::pair<size_t, size_t>> chunks;
    size_t c_start = 0;
    size_t last_fit = 0;
    for (size_t sp : safe_splits) {
        if (sp == c_start) continue;
        if (sp - c_start <= kRegChunk) {
            last_fit = sp;
            continue;
        }
        if (last_fit > c_start) {
            chunks.emplace_back(c_start, last_fit - c_start);
            c_start = last_fit;
        }
        // Handle the rare case where a single (layer, kind) block itself exceeds 2 GiB.
        while (sp - c_start > kRegChunk) {
            chunks.emplace_back(c_start, kRegChunk);
            c_start += kRegChunk;
        }
        last_fit = sp;
    }
    if (c_start < region_.bytes) {
        chunks.emplace_back(c_start, region_.bytes - c_start);
    }

    uint8_t* slab_u8 = static_cast<uint8_t*>(region_.ptr);
    bool reg_ok = true;
    for (const auto& [off, len] : chunks) {
        void* chunk_ptr = slab_u8 + off;
        cudaError_t reg = cudaHostRegister(
            chunk_ptr, len, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (reg != cudaSuccess) {
            cudaGetLastError();  // clear sticky error before rollback
            reg_ok = false;
            break;
        }
        registered_chunks_.push_back(chunk_ptr);
    }

    auto rollback_reg = [&]() {
        for (void* chunk_ptr : registered_chunks_) {
            cudaHostUnregister(chunk_ptr);
        }
        registered_chunks_.clear();
        cudaGetLastError();  // clear any sticky error
    };

    if (!reg_ok) {
        rollback_reg();
        return false;
    }

    // Obtain and verify the device-visible base pointer and check that EVERY
    // registered chunk maps contiguously at d_ptr + off. Never blindly assume
    // UVA contiguity across multi-chunk (> 2 GiB) registrations on IOMMU/HIP.
    void* d_ptr = nullptr;
    cudaError_t dp = cudaHostGetDevicePointer(&d_ptr, region_.ptr, 0);
    if (dp != cudaSuccess || d_ptr == nullptr) {
        rollback_reg();
        return false;
    }
    const auto* d_base_u8 = static_cast<const uint8_t*>(d_ptr);
    for (const auto& [off, len] : chunks) {
        (void)len;
        void* d_chunk = nullptr;
        cudaError_t cdp = cudaHostGetDevicePointer(&d_chunk, slab_u8 + off, 0);
        if (cdp != cudaSuccess || d_chunk == nullptr ||
            static_cast<const uint8_t*>(d_chunk) != d_base_u8 + off) {
            cudaGetLastError();
            rollback_reg();
            return false;
        }
    }
#if !defined(__HIP_PLATFORM_AMD__)
    cudaPointerAttributes attr{};
    cudaError_t pa = cudaPointerGetAttributes(&attr, d_ptr);
    const bool attr_ok = (pa == cudaSuccess) && (attr.devicePointer != nullptr);
    if (!attr_ok) {
        rollback_reg();
        return false;
    }
#endif

    d_slab_ = d_base_u8;
    zero_copy_mapped_ = true;

    // Pre-build the [num_layers] device pointer tables for Gate/Up/Down inside
    // init() so fill launchers stay 100% capture-safe (zero runtime cudaMalloc).
    const int L = layout_.num_layers;
    const size_t table_bytes = sizeof(const uint8_t*) * static_cast<size_t>(L);
    std::vector<const uint8_t*> host_table(static_cast<size_t>(L), nullptr);
    for (int k = 0; k < 3; ++k) {
        const MoeTensorKind kind = static_cast<MoeTensorKind>(k);
        for (int l = 0; l < L; ++l) {
            host_table[static_cast<size_t>(l)] = device_layer_base(l, kind);
        }
        void* raw = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&raw, table_bytes));
        HF_CUDA_CHECK(cudaMemcpy(raw, host_table.data(), table_bytes,
                                 cudaMemcpyHostToDevice));
        d_layer_base_tables_[k] = reinterpret_cast<const uint8_t* const*>(raw);
    }
    return true;
}

void MappedHostExpertStore::release() {
    for (auto& t : d_layer_base_tables_) {
        if (t != nullptr) {
            cudaFree(const_cast<const uint8_t**>(t));
            t = nullptr;
        }
    }
    for (void* chunk_ptr : registered_chunks_) {
        cudaHostUnregister(chunk_ptr);
    }
    registered_chunks_.clear();
    if (region_.ptr != nullptr) {
        // region_.cuda_registered stays false because we manage chunked unregister above.
        HostHugePageDma::free_hugepage(region_);
    }
    d_slab_ = nullptr;
    zero_copy_mapped_ = false;
    layout_ = MappedExpertLayout{};
}

const uint8_t* MappedHostExpertStore::host_expert_ptr(int layer, int expert,
                                                      MoeTensorKind kind) const {
    if (!initialized() || !valid_layer(layer) || expert < 0 ||
        expert >= layout_.num_experts || !valid_kind(kind)) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(region_.ptr) + offset_of(layer, expert, kind);
}

uint8_t* MappedHostExpertStore::host_expert_ptr(int layer, int expert, MoeTensorKind kind) {
    return const_cast<uint8_t*>(
        static_cast<const MappedHostExpertStore*>(this)->host_expert_ptr(layer, expert, kind));
}

const uint8_t* MappedHostExpertStore::device_expert_ptr(int layer, int expert,
                                                        MoeTensorKind kind) const {
    if (!zero_copy_mapped_ || d_slab_ == nullptr) return nullptr;
    if (!valid_layer(layer) || expert < 0 || expert >= layout_.num_experts ||
        !valid_kind(kind)) {
        return nullptr;
    }
    return d_slab_ + offset_of(layer, expert, kind);
}

const uint8_t* MappedHostExpertStore::device_layer_base(int layer, MoeTensorKind kind) const {
    if (!zero_copy_mapped_ || d_slab_ == nullptr) return nullptr;
    if (!valid_layer(layer) || !valid_kind(kind)) return nullptr;
    return d_slab_ + offset_of(layer, 0, kind);
}

const uint8_t* const* MappedHostExpertStore::device_layer_bases(MoeTensorKind kind) const {
    if (!zero_copy_mapped_ || d_slab_ == nullptr) return nullptr;
    if (!valid_kind(kind)) return nullptr;
    const int idx = static_cast<int>(kind);
    return (idx >= 0 && idx < 3) ? d_layer_base_tables_[idx] : nullptr;
}

namespace {

__global__ void mapped_probe_copy_kernel(const uint8_t* __restrict__ src,
                                         uint8_t* __restrict__ dst, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        dst[i] = src[i];
    }
}

}  // namespace

void launch_mapped_probe_copy(const uint8_t* d_src, uint8_t* d_dst,
                              size_t n_bytes, cudaStream_t stream) {
    if (n_bytes == 0 || !d_src || !d_dst) return;
    mapped_probe_copy_kernel<<<4, 256, 0, stream>>>(d_src, d_dst, n_bytes);
    HF_CUDA_CHECK(cudaGetLastError());
}

}  // namespace hf
