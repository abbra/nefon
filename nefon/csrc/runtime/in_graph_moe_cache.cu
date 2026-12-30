// in_graph_moe_cache.cu — Tasks 3 & 4 of the In-Graph MoE Cache plan.
//
// GPU streaming fill kernels (4x-unrolled coalesced __ldcs over zero-copy mapped
// host RAM) + GPU-resident InGraphMoeCache (assign / fill / async O(U) book
// kernels). 100% CUDA-Graph capturable with zero CPU sync on the hot path.

#include "in_graph_moe_cache.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "arena_allocator.cuh"  // HF_CUDA_CHECK
#include "kernel_contract.cuh"  // Exl3FlatMoeOp (Task 5 build target)

namespace hf {
namespace {

// Streaming load of one aligned chunk. __ldcs marks the line evict-first (streaming)
// on CUDA so a one-shot expert fill does not pollute L2; under HIP we fall back to a
// plain load. Caller guarantees `p` is aligned to sizeof(T).
template <typename T>
__device__ __forceinline__ T moe_ldcs(const T* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    return __ldcs(p);
#endif
}

// Warp-coalesced, 4x-unrolled streaming copy of `copy_bytes` from `src_u8` to
// `dst_u8` using aligned vector type `T` (uint4 / uint2 / uint / uint8_t), plus
// a safe scalar tail for `copy_bytes % sizeof(T)`.
//
// Neighboring threads in a warp access consecutive elements (`e`, `e + stride`,
// `e + 2*stride`, `e + 3*stride`), issuing 512-byte coalesced PCIe read bursts
// (for T=uint4) with 4x load-level parallelism and zero integer division.
template <typename T>
__device__ __forceinline__ void moe_fill_vec_4x(
        const uint8_t* __restrict__ src_u8,
        uint8_t* __restrict__ dst_u8,
        size_t copy_bytes,
        size_t tid,
        size_t stride) {
    const size_t n_vec = copy_bytes / sizeof(T);
    const T* __restrict__ src = reinterpret_cast<const T*>(src_u8);
    T* __restrict__ dst       = reinterpret_cast<T*>(dst_u8);

    size_t e = tid;
    const size_t step4 = stride * 4;
    for (; e + stride * 3 < n_vec; e += step4) {
        const T v0 = moe_ldcs(src + e);
        const T v1 = moe_ldcs(src + e + stride);
        const T v2 = moe_ldcs(src + e + stride * 2);
        const T v3 = moe_ldcs(src + e + stride * 3);
        dst[e]              = v0;
        dst[e + stride]     = v1;
        dst[e + stride * 2] = v2;
        dst[e + stride * 3] = v3;
    }
    for (; e < n_vec; e += stride) {
        dst[e] = moe_ldcs(src + e);
    }

    const size_t tail_start = n_vec * sizeof(T);
    for (size_t b = tail_start + tid; b < copy_bytes; b += stride) {
        dst_u8[b] = src_u8[b];
    }
}

// Grid-stride streaming copy of `copy_bytes` from each fill's mapped host expert
// tensor into its device bank slot. Early-exits when *d_n_fills <= 0.
__global__ void moe_cache_fill_ldcs_kernel(
        const uint8_t* const* d_host_layer_bases, uint8_t* d_bank,
        const MoeCacheFill* d_fills, const int32_t* d_n_fills,
        size_t host_stride, size_t bank_stride, size_t copy_bytes) {
    const int nf = *d_n_fills;
    if (nf <= 0 || copy_bytes == 0) return;

    const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (int f = 0; f < nf; ++f) {
        const MoeCacheFill fill = d_fills[f];
        const uint8_t* src_u8 = d_host_layer_bases[fill.layer_id] +
                                static_cast<size_t>(fill.expert_id) * host_stride;
        uint8_t* dst_u8 = d_bank + static_cast<size_t>(fill.dst_slot) * bank_stride;

        // Check actual alignment of BOTH source and destination pointers so an
        // unaligned bank_stride or bank base never triggers a misaligned vector op.
        const uintptr_t align_bits =
            reinterpret_cast<uintptr_t>(src_u8) | reinterpret_cast<uintptr_t>(dst_u8);
        if ((align_bits & 15u) == 0u) {
            moe_fill_vec_4x<uint4>(src_u8, dst_u8, copy_bytes, tid, stride);
        } else if ((align_bits & 7u) == 0u) {
            moe_fill_vec_4x<uint2>(src_u8, dst_u8, copy_bytes, tid, stride);
        } else if ((align_bits & 3u) == 0u) {
            moe_fill_vec_4x<uint>(src_u8, dst_u8, copy_bytes, tid, stride);
        } else {
            for (size_t b = tid; b < copy_bytes; b += stride) {
                dst_u8[b] = src_u8[b];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Task 5: build device-resident Exl3FlatMoeOps from ONE cache dispatch list.
//
// The dispatch list already carries the CSR routing (row_off / row_cnt / tok_row /
// exp_of_row / row_wt) and the per-expert VRAM slot_id. This kernel wires the op's
// per-expert weight pointers into the nine per-kind tensors at each assigned slot
// and copies the CSR rows into the op. Each per-kind pointer is the slot-0 tensor
// base; slot s of a kind lives at base + s*<kind>_stride, laid out
// [trellis | suh | svh] (moe_expert_sub_offsets), matching the fill kernel's copy.
// GPU kernel, CUDA-Graph capturable, zero CPU sync. Launched once per op (hit, miss).
// ---------------------------------------------------------------------------
__global__ void moe_cache_build_exl3_ops_kernel(
    const MoeCacheDispatchList* __restrict__ list,
    const uint8_t* __restrict__ gate_tr, const uint8_t* __restrict__ gate_suh, const uint8_t* __restrict__ gate_svh,
    const uint8_t* __restrict__ up_tr,   const uint8_t* __restrict__ up_suh,   const uint8_t* __restrict__ up_svh,
    const uint8_t* __restrict__ down_tr, const uint8_t* __restrict__ down_suh, const uint8_t* __restrict__ down_svh,
    const size_t gate_stride, const size_t up_stride, const size_t down_stride,
    Exl3FlatMoeOp* __restrict__ op) {
    const int U = min(list->num_unique, Exl3FlatMoeOp::kMaxExp);
    const int R = min(list->num_pairs, Exl3FlatMoeOp::kMaxRows);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // Phase 1: per-unique-expert weight pointers + CSR ranges.
    for (int u = tid; u < U; u += stride) {
        const size_t slot = static_cast<size_t>(list->slot_id[u]);
        op->w1_tr[u]  = reinterpret_cast<const uint16_t*>(gate_tr  + slot * gate_stride);
        op->w1_suh[u] = reinterpret_cast<const half*>(gate_suh + slot * gate_stride);
        op->w1_svh[u] = reinterpret_cast<const half*>(gate_svh + slot * gate_stride);
        op->w3_tr[u]  = reinterpret_cast<const uint16_t*>(up_tr   + slot * up_stride);
        op->w3_suh[u] = reinterpret_cast<const half*>(up_suh   + slot * up_stride);
        op->w3_svh[u] = reinterpret_cast<const half*>(up_svh   + slot * up_stride);
        op->w2_tr[u]  = reinterpret_cast<const uint16_t*>(down_tr + slot * down_stride);
        op->w2_suh[u] = reinterpret_cast<const half*>(down_suh + slot * down_stride);
        op->w2_svh[u] = reinterpret_cast<const half*>(down_svh + slot * down_stride);
        op->row_off[u] = list->row_off[u];
        op->m_cnt[u]   = list->row_cnt[u];
    }

    // Phase 2: per-(token, expert) CSR rows.
    for (int r = tid; r < R; r += stride) {
        op->tok_row[r]    = list->tok_row[r];
        op->exp_of_row[r] = list->exp_of_row[r];
        op->row_wt[r]     = list->row_wt[r];
    }

    if (tid == 0) {
        op->num_exp    = U;
        op->total_rows = R;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// launch_moe_cache_fill_tensor
// ---------------------------------------------------------------------------
void launch_moe_cache_fill_tensor(
        const uint8_t* const* d_host_layer_bases, uint8_t* d_bank,
        const MoeCacheFill* d_fills, const int32_t* d_n_fills,
        size_t host_stride, size_t bank_stride, size_t copy_bytes,
        int fill_ctas, cudaStream_t stream) {
    if (fill_ctas <= 0) fill_ctas = 4;  // empirical PCIe Gen4 sweet spot (plan: 4 CTAs)
    const int threads = 256;
    moe_cache_fill_ldcs_kernel<<<fill_ctas, threads, 0, stream>>>(
        d_host_layer_bases, d_bank, d_fills, d_n_fills,
        host_stride, bank_stride, copy_bytes);
    HF_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// launch_moe_cache_fill_split_join
// ---------------------------------------------------------------------------
void launch_moe_cache_fill_split_join(
        const MappedHostExpertStore& store,
        uint8_t* d_bank_gate, uint8_t* d_bank_up, uint8_t* d_bank_down,
        const MoeCacheFill* d_fills, const int32_t* d_n_fills,
        int fill_ctas, cudaStream_t stream_fill,
        cudaEvent_t ev_gu_done, cudaEvent_t ev_down_done,
        int layer_id) {
    const MappedExpertLayout& L = store.layout();

    // Pre-built in store.init() — zero runtime allocation, 100% capture-safe.
    const uint8_t* const* d_gate_bases = store.device_layer_bases(MoeTensorKind::Gate);
    const uint8_t* const* d_up_bases   = store.device_layer_bases(MoeTensorKind::Up);
    const uint8_t* const* d_down_bases = store.device_layer_bases(MoeTensorKind::Down);

    const size_t host_g_stride = (layer_id >= 0) ? L.layer_stride(layer_id, MoeTensorKind::Gate) : L.stride(MoeTensorKind::Gate);
    const size_t host_u_stride = (layer_id >= 0) ? L.layer_stride(layer_id, MoeTensorKind::Up)   : L.stride(MoeTensorKind::Up);
    const size_t host_d_stride = (layer_id >= 0) ? L.layer_stride(layer_id, MoeTensorKind::Down) : L.stride(MoeTensorKind::Down);
    const size_t copy_g_bytes  = (layer_id >= 0) ? L.layer_bytes(layer_id, MoeTensorKind::Gate)  : L.bytes(MoeTensorKind::Gate);
    const size_t copy_u_bytes  = (layer_id >= 0) ? L.layer_bytes(layer_id, MoeTensorKind::Up)    : L.bytes(MoeTensorKind::Up);
    const size_t copy_d_bytes  = (layer_id >= 0) ? L.layer_bytes(layer_id, MoeTensorKind::Down)  : L.bytes(MoeTensorKind::Down);

    // 1. fill(Gate) + fill(Up) -> record ev_gu_done.
    launch_moe_cache_fill_tensor(d_gate_bases, d_bank_gate, d_fills, d_n_fills,
                                 host_g_stride,
                                 L.stride(MoeTensorKind::Gate),
                                 copy_g_bytes, fill_ctas, stream_fill);
    launch_moe_cache_fill_tensor(d_up_bases, d_bank_up, d_fills, d_n_fills,
                                 host_u_stride,
                                 L.stride(MoeTensorKind::Up),
                                 copy_u_bytes, fill_ctas, stream_fill);
    HF_CUDA_CHECK(cudaEventRecord(ev_gu_done, stream_fill));

    // 2. fill(Down) -> record ev_down_done.
    launch_moe_cache_fill_tensor(d_down_bases, d_bank_down, d_fills, d_n_fills,
                                 host_d_stride,
                                 L.stride(MoeTensorKind::Down),
                                 copy_d_bytes, fill_ctas, stream_fill);
    HF_CUDA_CHECK(cudaEventRecord(ev_down_done, stream_fill));
}

// ---------------------------------------------------------------------------
// Task 5: launch_moe_cache_build_exl3_ops — wire the cache's hit & miss dispatch
// lists into two device-resident Exl3FlatMoeOps. GPU kernel, CUDA-Graph capturable,
// zero CPU sync. See moe_cache_build_exl3_ops_kernel for the layout it relies on.
// layer_id / hidden / inter are accepted for API symmetry; the cache's dispatch
// list is per-step and the kernel derives every pointer from the slot-0 bases.
// ---------------------------------------------------------------------------
void launch_moe_cache_build_exl3_ops(
    const InGraphMoeCache& cache,
    int layer_id,
    const uint16_t* d_gate_tr, const half* d_gate_suh, const half* d_gate_svh,
    const uint16_t* d_up_tr,   const half* d_up_suh,   const half* d_up_svh,
    const uint16_t* d_down_tr, const half* d_down_suh, const half* d_down_svh,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    int hidden, int inter,
    Exl3FlatMoeOp* d_hit_op, Exl3FlatMoeOp* d_miss_op,
    cudaStream_t stream) {
    (void)layer_id; (void)hidden; (void)inter;  // accepted for API symmetry
    const int threads = 256;
    const int blocks = 4;  // grid-stride; U<=kMaxExp, R<=kMaxRows
    const uint8_t* g_tr  = reinterpret_cast<const uint8_t*>(d_gate_tr);
    const uint8_t* g_suh = reinterpret_cast<const uint8_t*>(d_gate_suh);
    const uint8_t* g_svh = reinterpret_cast<const uint8_t*>(d_gate_svh);
    const uint8_t* u_tr  = reinterpret_cast<const uint8_t*>(d_up_tr);
    const uint8_t* u_suh = reinterpret_cast<const uint8_t*>(d_up_suh);
    const uint8_t* u_svh = reinterpret_cast<const uint8_t*>(d_up_svh);
    const uint8_t* d_tr  = reinterpret_cast<const uint8_t*>(d_down_tr);
    const uint8_t* d_suh = reinterpret_cast<const uint8_t*>(d_down_suh);
    const uint8_t* d_svh = reinterpret_cast<const uint8_t*>(d_down_svh);
    // Hit op wired from the cache's hit dispatch list.
    moe_cache_build_exl3_ops_kernel<<<blocks, threads, 0, stream>>>(
        cache.d_hit_list(), g_tr, g_suh, g_svh, u_tr, u_suh, u_svh, d_tr, d_suh, d_svh,
        gate_stride, up_stride, down_stride, d_hit_op);
    // Miss op wired from the cache's miss dispatch list.
    moe_cache_build_exl3_ops_kernel<<<blocks, threads, 0, stream>>>(
        cache.d_miss_list(), g_tr, g_suh, g_svh, u_tr, u_suh, u_svh, d_tr, d_suh, d_svh,
        gate_stride, up_stride, down_stride, d_miss_op);
    HF_CUDA_CHECK(cudaGetLastError());
}

__global__ void moe_cache_build_exl3_ops_resident_scales_kernel(
    const MoeCacheDispatchList* __restrict__ hit_list,
    const MoeCacheDispatchList* __restrict__ miss_list,
    const uint8_t* __restrict__ bank_gate,
    const uint8_t* __restrict__ bank_up,
    const uint8_t* __restrict__ bank_down,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    const half* __restrict__ layer_gate_suh, const half* __restrict__ layer_gate_svh,
    const half* __restrict__ layer_up_suh,   const half* __restrict__ layer_up_svh,
    const half* __restrict__ layer_down_suh, const half* __restrict__ layer_down_svh,
    int hidden, int inter,
    Exl3FlatMoeOp* __restrict__ hit_op,
    Exl3FlatMoeOp* __restrict__ miss_op
) {
    const bool is_miss = (blockIdx.x != 0);
    const MoeCacheDispatchList* list = is_miss ? miss_list : hit_list;
    Exl3FlatMoeOp* op = is_miss ? miss_op : hit_op;

    const int U = min(list->num_unique, Exl3FlatMoeOp::kMaxExp);
    const int R = min(list->num_pairs,  Exl3FlatMoeOp::kMaxRows);
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    if (tid == 0) {
        op->num_exp    = U;
        op->total_rows = R;
    }

    for (int u = tid; u < U; u += stride) {
        const size_t slot = static_cast<size_t>(list->slot_id[u]);
        const size_t exp  = static_cast<size_t>(list->expert_id[u]);
        op->w1_tr[u]  = reinterpret_cast<const uint16_t*>(bank_gate + slot * gate_stride);
        op->w1_suh[u] = layer_gate_suh + exp * static_cast<size_t>(hidden);
        op->w1_svh[u] = layer_gate_svh + exp * static_cast<size_t>(inter);
        op->w3_tr[u]  = reinterpret_cast<const uint16_t*>(bank_up + slot * up_stride);
        op->w3_suh[u] = layer_up_suh + exp * static_cast<size_t>(hidden);
        op->w3_svh[u] = layer_up_svh + exp * static_cast<size_t>(inter);
        op->w2_tr[u]  = reinterpret_cast<const uint16_t*>(bank_down + slot * down_stride);
        op->w2_suh[u] = layer_down_suh + exp * static_cast<size_t>(inter);
        op->w2_svh[u] = layer_down_svh + exp * static_cast<size_t>(hidden);
        const int off = list->row_off[u];
        const int cnt = list->row_cnt[u];
        op->row_off[u] = off;
        op->m_cnt[u]   = (off < R) ? min(cnt, R - off) : 0;
    }

    for (int r = tid; r < R; r += stride) {
        op->tok_row[r]    = list->tok_row[r];
        op->exp_of_row[r] = list->exp_of_row[r];
        op->row_wt[r]     = list->row_wt[r];
    }
}

void launch_moe_cache_build_exl3_ops_resident_scales(
    const InGraphMoeCache& cache,
    const half* d_layer_gate_suh, const half* d_layer_gate_svh,
    const half* d_layer_up_suh,   const half* d_layer_up_svh,
    const half* d_layer_down_suh, const half* d_layer_down_svh,
    int hidden, int inter,
    Exl3FlatMoeOp* d_hit_op, Exl3FlatMoeOp* d_miss_op,
    cudaStream_t stream
) {
    const MappedHostExpertStore* st = cache.store();
    if (!st) throw std::runtime_error("launch_moe_cache_build_exl3_ops_resident_scales: cache not initialized");
    const MappedExpertLayout& lay = st->layout();
    moe_cache_build_exl3_ops_resident_scales_kernel<<<2, 128, 0, stream>>>(
        cache.d_hit_list(), cache.d_miss_list(),
        cache.bank_ptr(MoeTensorKind::Gate),
        cache.bank_ptr(MoeTensorKind::Up),
        cache.bank_ptr(MoeTensorKind::Down),
        lay.gate_stride, lay.up_stride, lay.down_stride,
        d_layer_gate_suh, d_layer_gate_svh,
        d_layer_up_suh, d_layer_up_svh,
        d_layer_down_suh, d_layer_down_svh,
        hidden, inter,
        d_hit_op, d_miss_op);
    HF_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Task 4: GPU-resident InGraphMoeCache — assign & async O(U) book kernels.
// ---------------------------------------------------------------------------
namespace {

// Remove `slot` from its current class LRU (idempotent doubly-linked list splice).
__device__ __forceinline__ void gpu_remove_from_lru(
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail,
        int32_t* d_slot_class, int slot) {
    const int cls = d_slot_class[slot];
    if (cls < 0 || cls >= kMoeCacheClasses) return;
    const int32_t nxt = d_lru_next[slot];
    const int32_t prv = d_lru_prev[slot];
    if (prv >= 0) d_lru_next[prv] = nxt; else d_class_head[cls] = nxt;
    if (nxt >= 0) d_lru_prev[nxt] = prv; else d_class_tail[cls] = prv;
    d_lru_next[slot]   = -1;
    d_lru_prev[slot]   = -1;
    d_slot_class[slot] = -1;
}

// Insert `slot` at the MRU (front) of class `cls`'s LRU.
__device__ __forceinline__ void gpu_lru_push_front(
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail,
        int32_t* d_slot_class, int slot, int cls) {
    const int32_t head = d_class_head[cls];
    d_lru_next[slot] = head;
    d_lru_prev[slot] = -1;
    if (head >= 0) d_lru_prev[head] = slot; else d_class_tail[cls] = slot;
    d_class_head[cls]  = slot;
    d_slot_class[slot] = cls;
}

// Re-bucket: remove from old class (if any), insert at MRU of new class.
__device__ __forceinline__ void gpu_rebucket(
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail,
        int32_t* d_slot_class, int slot, int cls) {
    gpu_remove_from_lru(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                        d_slot_class, slot);
    gpu_lru_push_front(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                       d_slot_class, slot, cls);
}

// Choose a slot for a new (layer, expert) miss — faithful port of
// MoeCachePolicyCpu::allocate_slot. Prefers a free slot outside the borrowed
// range; else evicts the coldest non-pinned slot (walk classes coldest-first,
// LRU tail), unlinking it from the LRU and unmapping its owner.
__device__ __forceinline__ int gpu_allocate_slot(
        const int32_t* d_pinned,
        int32_t* d_owner_layer, int32_t* d_owner_expert, int32_t* d_in_use,
        int32_t* d_map, int num_experts, int num_slots,
        int32_t borrow_begin, int32_t borrow_end,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        uint64_t* total_evictions) {
    // 1. Prefer a free slot outside the borrowed range.
    for (int s = 0; s < num_slots; ++s) {
        if (borrow_begin >= 0 && s >= borrow_begin && s < borrow_end) continue;
        if (!d_in_use[s]) return s;
    }
    // 2. No free slot: evict the coldest non-pinned slot outside the borrowed range.
    ++(*total_evictions);
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        for (int32_t it = d_class_tail[c]; it >= 0; it = d_lru_prev[it]) {
            const int victim = it;
            if (borrow_begin >= 0 && victim >= borrow_begin && victim < borrow_end)
                continue;
            if (d_pinned[victim]) continue;
            const int l = d_owner_layer[victim];
            const int e = d_owner_expert[victim];
            if (l >= 0) d_map[static_cast<size_t>(l) * num_experts + e] = -1;
            gpu_remove_from_lru(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                                d_slot_class, victim);
            d_in_use[victim]       = 0;
            d_owner_layer[victim]  = -1;
            d_owner_expert[victim] = -1;
            return victim;
        }
    }
    // 3. Fallback: every allocatable slot is pinned — reuse the coldest class tail.
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        for (int32_t it = d_class_tail[c]; it >= 0; it = d_lru_prev[it]) {
            const int victim = it;
            if (borrow_begin >= 0 && victim >= borrow_begin && victim < borrow_end)
                continue;
            const int l = d_owner_layer[victim];
            const int e = d_owner_expert[victim];
            if (l >= 0) d_map[static_cast<size_t>(l) * num_experts + e] = -1;
            gpu_remove_from_lru(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                                d_slot_class, victim);
            d_in_use[victim]       = 0;
            d_owner_layer[victim]  = -1;
            d_owner_expert[victim] = -1;
            return victim;
        }
    }
    return 0;  // last resort
}

// ---------------------------------------------------------------------------
// Assign kernel — faithful port of MoeCachePolicyCpu::assign_and_book (minus the
// O(U) CRF/LRU re-bucketing, which runs asynchronously in moe_cache_book_kernel
// on stream_book while MoE compute executes).
// ---------------------------------------------------------------------------
__global__ void moe_cache_assign_kernel(
        int layer_id, const int32_t* d_topk_ids, const float* d_topk_w,
        int M, int K,
        int32_t* d_map,
        int32_t* d_owner_layer, int32_t* d_owner_expert,
        int32_t* d_in_use, int32_t* d_pinned, int32_t* d_tick,
        int32_t* d_borrow_begin, int32_t* d_borrow_end,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int32_t* d_row_idx, int32_t* d_uniq_exp, int32_t* d_uniq_cnt,
        int32_t* d_pair_tok, float* d_pair_wt,
        int32_t* d_pair_off, int32_t* d_pair_cnt,
        int32_t* d_touch_slot, int32_t* d_touch_le,
        int32_t* d_num_touched, int32_t* d_touch_tick,
        MoeCacheDispatchList* d_hit_list, MoeCacheDispatchList* d_miss_list,
        MoeCacheFill* d_fills, int32_t* d_n_fills,
        MoeCacheStats* d_stats,
        int num_experts, int num_slots, size_t bytes_per_expert_fill) {
    // Fresh step: clear per-step dispatch lists (d_pinned is kept 0 at exit in O(U)).
    d_hit_list->num_unique  = 0;
    d_hit_list->num_pairs   = 0;
    d_miss_list->num_unique = 0;
    d_miss_list->num_pairs  = 0;

    // 2-pass CSR dedup across M * K pairs, preserving first-seen order.
    // Pass A: identify unique experts (<= kMoeCacheMaxUnique) and count rows per expert.
    for (int e = 0; e < num_experts; ++e) d_row_idx[e] = -1;
    int32_t uniq = 0;
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < K; ++k) {
            const int32_t e = d_topk_ids[static_cast<size_t>(t) * K + k];
            if (e < 0 || e >= num_experts) continue;
            if (d_row_idx[e] < 0) {
                if (uniq >= kMoeCacheMaxUnique) continue;
                d_row_idx[e]    = uniq;
                d_uniq_exp[uniq] = e;
                d_pair_cnt[uniq] = 0;
                ++uniq;
            }
            ++d_pair_cnt[d_row_idx[e]];
        }
    }
    d_uniq_cnt[0] = uniq;

    // Prefix sum to compute non-overlapping CSR offsets into d_pair_tok / d_pair_wt.
    int32_t running_off = 0;
    for (int32_t u = 0; u < uniq; ++u) {
        d_pair_off[u] = running_off;
        running_off  += d_pair_cnt[u];
        d_pair_cnt[u] = 0;  // reused as write cursor in Pass B
    }

    // Pass B: scatter (token, weight) pairs into each unique expert's contiguous slice.
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < K; ++k) {
            const int32_t e = d_topk_ids[static_cast<size_t>(t) * K + k];
            if (e < 0 || e >= num_experts) continue;
            const int32_t row = d_row_idx[e];
            if (row < 0) continue;
            const int32_t idx = d_pair_off[row] + d_pair_cnt[row];
            if (idx < kMoeCacheMaxPairs) {
                d_pair_tok[idx] = t;
                d_pair_wt[idx]  = d_topk_w[static_cast<size_t>(t) * K + k];
                ++d_pair_cnt[row];
            }
        }
    }

    d_stats->total_lookups += static_cast<uint64_t>(M) * K;

    const int32_t tick         = *d_tick;
    const int32_t borrow_begin = *d_borrow_begin;
    const int32_t borrow_end   = *d_borrow_end;

    // Two-phase pin protection (Pass 1): pre-pin EVERY hit slot in this layer
    // BEFORE allocating/evicting any miss, so an earlier miss never evicts a hit
    // appearing later in d_uniq_exp.
    for (int32_t u = 0; u < uniq; ++u) {
        const int32_t e = d_uniq_exp[u];
        const int slot  = d_map[static_cast<size_t>(layer_id) * num_experts + e];
        if (slot >= 0) d_pinned[slot] = 1;
    }

    // Pass 2: assign slots for misses (pinning each newly placed miss immediately),
    // record touch log for async book kernel, and emit independent hit/miss CSRs.
    int32_t n_fills = 0;
    for (int32_t u = 0; u < uniq; ++u) {
        const int32_t e = d_uniq_exp[u];
        const size_t le = static_cast<size_t>(layer_id) * num_experts + e;
        const int slot  = d_map[le];
        const bool hit  = (slot >= 0);

        int dst = slot;
        if (!hit) {
            dst = gpu_allocate_slot(d_pinned, d_owner_layer, d_owner_expert,
                                    d_in_use, d_map, num_experts, num_slots,
                                    borrow_begin, borrow_end,
                                    d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                                    d_slot_class, &d_stats->total_evictions);
            d_owner_layer[dst]  = layer_id;
            d_owner_expert[dst] = e;
            d_in_use[dst]       = 1;
            d_map[le]           = dst;
            d_pinned[dst]       = 1;  // protect newly placed miss for the rest of this step

            if (n_fills < kMoeCacheMaxUnique) {
                MoeCacheFill& f = d_fills[n_fills];
                f.dst_slot  = dst;
                f.layer_id  = layer_id;
                f.expert_id = e;
                f.pad       = 0;
                ++n_fills;
            }
        }

        // Record for async O(U) book kernel on stream_book.
        d_touch_slot[u] = dst;
        d_touch_le[u]   = static_cast<int32_t>(le);

        // Append to hit or miss dispatch list with INDEPENDENT num_pairs cursor and
        // exp_of_row[r] = u_in_list in [0 .. list->num_unique - 1].
        MoeCacheDispatchList* list = hit ? d_hit_list : d_miss_list;
        if (list->num_unique < kMoeCacheMaxUnique) {
            const int32_t u_in_list = list->num_unique;
            const int32_t off       = list->num_pairs;
            int32_t cnt             = 0;
            const int32_t row_off   = d_pair_off[u];
            const int32_t row_cnt   = d_pair_cnt[u];
            for (int32_t p = 0; p < row_cnt; ++p) {
                if (list->num_pairs >= kMoeCacheMaxPairs) break;
                const int32_t src_idx = row_off + p;
                const int32_t r       = list->num_pairs;
                list->tok_row[r]    = d_pair_tok[src_idx];
                list->exp_of_row[r] = u_in_list;
                list->row_wt[r]     = d_pair_wt[src_idx];
                ++list->num_pairs;
                ++cnt;
            }
            list->slot_id[u_in_list]   = dst;
            list->expert_id[u_in_list] = e;
            list->row_off[u_in_list]   = off;
            list->row_cnt[u_in_list]   = cnt;
            ++list->num_unique;
        }

        if (hit) ++d_stats->total_hits;
        else ++d_stats->total_misses;
    }

    // Release per-step pin flags in O(U) so the next step enters with all d_pinned == 0.
    for (int32_t u = 0; u < uniq; ++u) {
        const int32_t s = d_touch_slot[u];
        if (s >= 0 && s < num_slots) d_pinned[s] = 0;
    }

    d_n_fills[0]             = n_fills;
    d_stats->total_bytes_h2d += static_cast<uint64_t>(n_fills) * bytes_per_expert_fill;
    d_num_touched[0]         = uniq;
    d_touch_tick[0]          = tick;
    *d_tick                  = tick + 1;
}

// ---------------------------------------------------------------------------
// Book kernel — async O(U) 8-class Decayed-CRF LRU update on stream_book.
//
// Processes only the `n <= kMoeCacheMaxUnique` experts touched in the last
// assign step (~2–4 us regardless of total num_slots, 0 bytes shared memory).
// Reproduces MoeCachePolicyCpu's exact CRF and per-class LRU order.
// ---------------------------------------------------------------------------
__global__ void moe_cache_book_kernel(
        const int32_t* d_num_touched, const int32_t* d_touch_tick,
        const int32_t* d_touch_slot, const int32_t* d_touch_le,
        const int32_t* d_owner_layer, const int32_t* d_owner_expert,
        const int32_t* d_in_use,
        float* d_crf, int32_t* d_last_step,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int num_experts, float crf_halflife) {
    const int32_t n    = *d_num_touched;
    const int32_t tick = *d_touch_tick;
    for (int32_t i = 0; i < n; ++i) {
        const int32_t s     = d_touch_slot[i];
        const int32_t le    = d_touch_le[i];
        const float old_crf = d_crf[le];
        const int32_t dt    = (old_crf > 0.0f) ? (tick - d_last_step[le]) : 0;
        const float new_crf = moe_crf_update(old_crf, dt, crf_halflife);
        d_crf[le]           = new_crf;
        d_last_step[le]     = tick;
        if (d_in_use[s] &&
            d_owner_layer[s] * num_experts + d_owner_expert[s] == le) {
            gpu_rebucket(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                         d_slot_class, s, moe_crf_to_class(new_crf));
        }
    }
}

// ---------------------------------------------------------------------------
// Task 7: prefill borrow invalidate / restore kernels.
//
// begin_prefill_borrow reserves the tail [N-borrow, N) as streaming banks:
// invalidate each resident (layer, expert) map entry there and unlink the slot
// from its class LRU so the decode assign path treats it as cold/free.
// ---------------------------------------------------------------------------
__global__ void moe_cache_invalidate_range_kernel(
        int32_t* d_map, int32_t* d_owner_layer, int32_t* d_owner_expert,
        int32_t* d_in_use, int32_t* d_pinned,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int32_t* d_borrow_begin, int32_t* d_borrow_end,
        int begin, int end, int num_experts) {
    for (int s = begin; s < end; ++s) {
        if (d_in_use[s]) {
            const int l = d_owner_layer[s];
            const int e = d_owner_expert[s];
            if (l >= 0 && e >= 0) d_map[static_cast<size_t>(l) * num_experts + e] = -1;
        }
        gpu_remove_from_lru(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                            d_slot_class, s);
        d_in_use[s]       = 0;
        d_owner_layer[s]  = -1;
        d_owner_expert[s] = -1;
        d_pinned[s]       = 0;
    }
    d_borrow_begin[0] = begin;
    d_borrow_end[0]   = end;
}

// end_prefill_borrow returns the tail [N-borrow, N) to the free/class-0 LRU and
// clears the borrow window so the full capacity is usable again.
__global__ void moe_cache_restore_range_kernel(
        int32_t* d_in_use, int32_t* d_owner_layer, int32_t* d_owner_expert,
        int32_t* d_pinned,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int32_t* d_borrow_begin, int32_t* d_borrow_end,
        int begin, int end, int free_class) {
    for (int s = begin; s < end; ++s) {
        d_in_use[s]       = 0;
        d_owner_layer[s]  = -1;
        d_owner_expert[s] = -1;
        d_pinned[s]       = 0;
        gpu_lru_push_front(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                           d_slot_class, s, free_class);
    }
    d_borrow_begin[0] = -1;
    d_borrow_end[0]   = -1;
}

// Reset kernel — cold cache: clear map/crf/last_step/owner/in_use/pinned/LRU/stats.
__global__ void moe_cache_reset_kernel(
        int32_t* d_map, float* d_crf, int32_t* d_last_step,
        int32_t* d_owner_layer, int32_t* d_owner_expert,
        int32_t* d_in_use, int32_t* d_pinned, int32_t* d_tick,
        int32_t* d_borrow_begin, int32_t* d_borrow_end,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int32_t* d_num_touched, int32_t* d_touch_tick,
        MoeCacheDispatchList* d_hit_list, MoeCacheDispatchList* d_miss_list,
        int32_t* d_n_fills, MoeCacheStats* d_stats,
        int num_layers, int num_experts, int num_slots) {
    const size_t total_le = static_cast<size_t>(num_layers) * num_experts;
    for (size_t le = 0; le < total_le; ++le) {
        d_map[le]       = -1;
        d_crf[le]       = 0.0f;
        d_last_step[le] = 0;
    }
    for (int s = 0; s < num_slots; ++s) {
        d_owner_layer[s]  = -1;
        d_owner_expert[s] = -1;
        d_in_use[s]       = 0;
        d_pinned[s]       = 0;
        d_slot_class[s]   = -1;
        d_lru_next[s]     = -1;
        d_lru_prev[s]     = -1;
    }
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        d_class_head[c] = -1;
        d_class_tail[c] = -1;
    }
    d_borrow_begin[0]        = -1;
    d_borrow_end[0]          = -1;
    *d_tick                  = 0;
    d_num_touched[0]         = 0;
    d_touch_tick[0]          = 0;
    d_hit_list->num_unique   = 0;
    d_hit_list->num_pairs    = 0;
    d_miss_list->num_unique  = 0;
    d_miss_list->num_pairs   = 0;
    d_n_fills[0]             = 0;
    d_stats->total_lookups   = 0;
    d_stats->total_hits      = 0;
    d_stats->total_misses    = 0;
    d_stats->total_evictions = 0;
    d_stats->total_bytes_h2d = 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// InGraphMoeCache method implementations.
// ---------------------------------------------------------------------------
void InGraphMoeCache::init(const MoeCacheConfig& cfg,
                           const MappedHostExpertStore& store,
                           void* vram_bank_base, size_t vram_bank_bytes,
                           int device_id) {
    release();  // idempotent: free any prior state
    cfg_        = cfg;
    store_      = &store;
    d_bank_base_ = vram_bank_base;
    bank_bytes_  = vram_bank_bytes;
    device_id_   = device_id;

    HF_CUDA_CHECK(cudaSetDevice(device_id_));

    const int L = cfg.num_layers;
    const int E = cfg.num_experts;
    const int S = cfg.num_slots;
    const size_t total_le = static_cast<size_t>(L) * E;

    // Partition vram_bank_base strictly by each tensor kind's 256B-aligned stride.
    const MappedExpertLayout& lay = store.layout();
    bytes_per_expert_fill_ = lay.gate_bytes + lay.up_bytes + lay.down_bytes;
    if (vram_bank_base != nullptr) {
        const size_t g_sz = static_cast<size_t>(S) * lay.gate_stride;
        const size_t u_sz = static_cast<size_t>(S) * lay.up_stride;
        const size_t d_sz = static_cast<size_t>(S) * lay.down_stride;
        const size_t need = g_sz + u_sz + d_sz;
        if (need > vram_bank_bytes) {
            throw std::runtime_error(
                "InGraphMoeCache: vram_bank_bytes (" + std::to_string(vram_bank_bytes) +
                ") < required (" + std::to_string(need) + ")");
        }
        uint8_t* base = static_cast<uint8_t*>(vram_bank_base);
        d_bank_gate_  = base;
        d_bank_up_    = base + g_sz;
        d_bank_down_  = base + g_sz + u_sz;
    }

    // Policy state (zero runtime cudaMalloc after init()).
    HF_CUDA_CHECK(cudaMalloc(&d_map_, sizeof(int32_t) * total_le));
    HF_CUDA_CHECK(cudaMalloc(&d_crf_, sizeof(float) * total_le));
    HF_CUDA_CHECK(cudaMalloc(&d_last_step_, sizeof(int32_t) * total_le));
    HF_CUDA_CHECK(cudaMalloc(&d_owner_layer_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_owner_expert_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_in_use_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_pinned_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_tick_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_borrow_begin_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_borrow_end_, sizeof(int32_t)));
    // 8-class LRU.
    HF_CUDA_CHECK(cudaMalloc(&d_lru_next_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_lru_prev_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_class_head_, sizeof(int32_t) * kMoeCacheClasses));
    HF_CUDA_CHECK(cudaMalloc(&d_class_tail_, sizeof(int32_t) * kMoeCacheClasses));
    HF_CUDA_CHECK(cudaMalloc(&d_slot_class_, sizeof(int32_t) * S));
    // Dedup + 2-pass CSR scratch.
    HF_CUDA_CHECK(cudaMalloc(&d_row_idx_, sizeof(int32_t) * E));
    HF_CUDA_CHECK(cudaMalloc(&d_uniq_exp_, sizeof(int32_t) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_uniq_cnt_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_tok_, sizeof(int32_t) * kMoeCacheMaxPairs));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_wt_, sizeof(float) * kMoeCacheMaxPairs));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_off_, sizeof(int32_t) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_cnt_, sizeof(int32_t) * kMoeCacheMaxUnique));
    // Touch log for async O(U) book kernel.
    HF_CUDA_CHECK(cudaMalloc(&d_touch_slot_, sizeof(int32_t) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_touch_le_, sizeof(int32_t) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_num_touched_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_touch_tick_, sizeof(int32_t)));
    // Dispatch outputs.
    HF_CUDA_CHECK(cudaMalloc(&d_hit_list_, sizeof(MoeCacheDispatchList)));
    HF_CUDA_CHECK(cudaMalloc(&d_miss_list_, sizeof(MoeCacheDispatchList)));
    HF_CUDA_CHECK(cudaMalloc(&d_fills_, sizeof(MoeCacheFill) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_n_fills_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_stats_, sizeof(MoeCacheStats)));

    // Non-blocking side streams + DisableTiming events (zero-overhead CUDA Graph fork/join).
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_fill_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_book_, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_assign_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gu_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_down_done_, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_book_done_, cudaEventDisableTiming));

    // Cold-cache reset on the fill stream, then sync so init returns a ready cache.
    reset(stream_fill_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_fill_));
}

void InGraphMoeCache::release() {
    if (d_map_) cudaFree(d_map_);
    if (d_crf_) cudaFree(d_crf_);
    if (d_last_step_) cudaFree(d_last_step_);
    if (d_owner_layer_) cudaFree(d_owner_layer_);
    if (d_owner_expert_) cudaFree(d_owner_expert_);
    if (d_in_use_) cudaFree(d_in_use_);
    if (d_pinned_) cudaFree(d_pinned_);
    if (d_tick_) cudaFree(d_tick_);
    if (d_borrow_begin_) cudaFree(d_borrow_begin_);
    if (d_borrow_end_) cudaFree(d_borrow_end_);
    if (d_lru_next_) cudaFree(d_lru_next_);
    if (d_lru_prev_) cudaFree(d_lru_prev_);
    if (d_class_head_) cudaFree(d_class_head_);
    if (d_class_tail_) cudaFree(d_class_tail_);
    if (d_slot_class_) cudaFree(d_slot_class_);
    if (d_row_idx_) cudaFree(d_row_idx_);
    if (d_uniq_exp_) cudaFree(d_uniq_exp_);
    if (d_uniq_cnt_) cudaFree(d_uniq_cnt_);
    if (d_pair_tok_) cudaFree(d_pair_tok_);
    if (d_pair_wt_) cudaFree(d_pair_wt_);
    if (d_pair_off_) cudaFree(d_pair_off_);
    if (d_pair_cnt_) cudaFree(d_pair_cnt_);
    if (d_touch_slot_) cudaFree(d_touch_slot_);
    if (d_touch_le_) cudaFree(d_touch_le_);
    if (d_num_touched_) cudaFree(d_num_touched_);
    if (d_touch_tick_) cudaFree(d_touch_tick_);
    if (d_hit_list_) cudaFree(d_hit_list_);
    if (d_miss_list_) cudaFree(d_miss_list_);
    if (d_fills_) cudaFree(d_fills_);
    if (d_n_fills_) cudaFree(d_n_fills_);
    if (d_stats_) cudaFree(d_stats_);
    if (stream_fill_) cudaStreamDestroy(stream_fill_);
    if (stream_book_) cudaStreamDestroy(stream_book_);
    if (ev_assign_done_) cudaEventDestroy(ev_assign_done_);
    if (ev_gu_done_) cudaEventDestroy(ev_gu_done_);
    if (ev_down_done_) cudaEventDestroy(ev_down_done_);
    if (ev_book_done_) cudaEventDestroy(ev_book_done_);

    d_map_ = nullptr; d_crf_ = nullptr; d_last_step_ = nullptr;
    d_owner_layer_ = nullptr; d_owner_expert_ = nullptr;
    d_in_use_ = nullptr; d_pinned_ = nullptr; d_tick_ = nullptr;
    d_borrow_begin_ = nullptr; d_borrow_end_ = nullptr;
    d_lru_next_ = nullptr; d_lru_prev_ = nullptr;
    d_class_head_ = nullptr; d_class_tail_ = nullptr; d_slot_class_ = nullptr;
    d_row_idx_ = nullptr; d_uniq_exp_ = nullptr; d_uniq_cnt_ = nullptr;
    d_pair_tok_ = nullptr; d_pair_wt_ = nullptr;
    d_pair_off_ = nullptr; d_pair_cnt_ = nullptr;
    d_touch_slot_ = nullptr; d_touch_le_ = nullptr;
    d_num_touched_ = nullptr; d_touch_tick_ = nullptr;
    d_hit_list_ = nullptr; d_miss_list_ = nullptr; d_fills_ = nullptr;
    d_n_fills_ = nullptr; d_stats_ = nullptr;
    stream_fill_ = nullptr; stream_book_ = nullptr;
    ev_assign_done_ = nullptr; ev_gu_done_ = nullptr;
    ev_down_done_ = nullptr; ev_book_done_ = nullptr;
    d_bank_base_ = nullptr; d_bank_gate_ = nullptr;
    d_bank_up_ = nullptr; d_bank_down_ = nullptr;
    bank_bytes_ = 0; bytes_per_expert_fill_ = 0; store_ = nullptr;
}

void InGraphMoeCache::reset(cudaStream_t stream) {
    moe_cache_reset_kernel<<<1, 1, 0, stream>>>(
        d_map_, d_crf_, d_last_step_, d_owner_layer_, d_owner_expert_,
        d_in_use_, d_pinned_, d_tick_, d_borrow_begin_, d_borrow_end_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        d_num_touched_, d_touch_tick_,
        d_hit_list_, d_miss_list_, d_n_fills_, d_stats_,
        cfg_.num_layers, cfg_.num_experts, cfg_.num_slots);
    HF_CUDA_CHECK(cudaGetLastError());
}

void InGraphMoeCache::launch_assign(int layer_id, const int32_t* d_topk_ids,
                                    const float* d_topk_w, int M, int K,
                                    cudaStream_t compute_stream) {
    const uint64_t fill_bytes = (store_ != nullptr)
        ? static_cast<uint64_t>(store_->layout().layer_total_bytes(layer_id))
        : bytes_per_expert_fill_;
    moe_cache_assign_kernel<<<1, 1, 0, compute_stream>>>(
        layer_id, d_topk_ids, d_topk_w, M, K,
        d_map_, d_owner_layer_, d_owner_expert_,
        d_in_use_, d_pinned_, d_tick_, d_borrow_begin_, d_borrow_end_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        d_row_idx_, d_uniq_exp_, d_uniq_cnt_,
        d_pair_tok_, d_pair_wt_, d_pair_off_, d_pair_cnt_,
        d_touch_slot_, d_touch_le_, d_num_touched_, d_touch_tick_,
        d_hit_list_, d_miss_list_, d_fills_, d_n_fills_, d_stats_,
        cfg_.num_experts, cfg_.num_slots, fill_bytes);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaEventRecord(ev_assign_done_, compute_stream));
}

void InGraphMoeCache::launch_fill_async(cudaStream_t compute_stream, int layer_id) {
    (void)compute_stream;
    if (!store_ || !d_bank_gate_) return;
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_fill_, ev_assign_done_, 0));
    launch_moe_cache_fill_split_join(
        *store_,
        d_bank_gate_, d_bank_up_, d_bank_down_,
        d_fills_, d_n_fills_, cfg_.fill_ctas, stream_fill_,
        ev_gu_done_, ev_down_done_, layer_id);
}

void InGraphMoeCache::launch_book_async(cudaStream_t compute_stream) {
    (void)compute_stream;
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_book_, ev_assign_done_, 0));
    moe_cache_book_kernel<<<1, 1, 0, stream_book_>>>(
        d_num_touched_, d_touch_tick_, d_touch_slot_, d_touch_le_,
        d_owner_layer_, d_owner_expert_, d_in_use_,
        d_crf_, d_last_step_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        cfg_.num_experts, cfg_.crf_halflife);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaEventRecord(ev_book_done_, stream_book_));
}

void InGraphMoeCache::wait_gu_ready(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_gu_done_, 0));
}

void InGraphMoeCache::wait_down_ready(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_down_done_, 0));
}

void InGraphMoeCache::wait_book_ready(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_book_done_, 0));
}

uint8_t* InGraphMoeCache::bank_ptr(MoeTensorKind k) const {
    switch (k) {
        case MoeTensorKind::Gate: return d_bank_gate_;
        case MoeTensorKind::Up:   return d_bank_up_;
        case MoeTensorKind::Down: return d_bank_down_;
    }
    return nullptr;
}

MoeCacheStats InGraphMoeCache::read_stats_sync(cudaStream_t stream) const {
    MoeCacheStats s{};
    if (!d_stats_) return s;
    HF_CUDA_CHECK(cudaSetDevice(device_id_));
    if (stream != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(&s, d_stats_, sizeof(MoeCacheStats),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        HF_CUDA_CHECK(cudaMemcpy(&s, d_stats_, sizeof(MoeCacheStats),
                                 cudaMemcpyDeviceToHost));
    }
    return s;
}

// ---------------------------------------------------------------------------
// Task 7: selective prefill streaming with borrowed VRAM (M > 32).
// ---------------------------------------------------------------------------
void InGraphMoeCache::begin_prefill_borrow(int borrow_slots, cudaStream_t stream) {
    const int N = cfg_.num_slots;
    if (borrow_slots <= 0 || borrow_slots > N) borrow_slots = N / 3;  // sane default
    borrow_slots_ = borrow_slots;
    const int begin = N - borrow_slots;
    moe_cache_invalidate_range_kernel<<<1, 1, 0, stream>>>(
        d_map_, d_owner_layer_, d_owner_expert_, d_in_use_, d_pinned_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        d_borrow_begin_, d_borrow_end_,
        begin, N, cfg_.num_experts);
    HF_CUDA_CHECK(cudaGetLastError());
}

void InGraphMoeCache::end_prefill_borrow(cudaStream_t stream) {
    if (borrow_slots_ <= 0) return;
    const int N = cfg_.num_slots;
    const int borrow = borrow_slots_;
    const int begin = N - borrow;
    moe_cache_restore_range_kernel<<<1, 1, 0, stream>>>(
        d_in_use_, d_owner_layer_, d_owner_expert_, d_pinned_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        d_borrow_begin_, d_borrow_end_,
        begin, N, /*free_class=*/0);
    HF_CUDA_CHECK(cudaGetLastError());
    borrow_slots_ = 0;
}

void InGraphMoeCache::stream_prefill_layer(int layer_id,
        const int32_t* h_unique_experts, int n_unique,
        const PrefillWaveCallback& cb, cudaStream_t compute_stream) {
    if (!store_ || !d_bank_gate_ || n_unique <= 0 || !cb.run_wave) return;
    const int N = cfg_.num_slots;
    const int E = cfg_.num_experts;
    const int borrow = (borrow_slots_ > 0) ? borrow_slots_ : std::min(N, std::max(1, N / 3));
    if (borrow <= 0) {
        throw std::runtime_error("InGraphMoeCache::stream_prefill_layer: requires at least 1 borrowed slot");
    }
    const int head_slots = N - borrow;          // resident head region [0, head_slots)
    const int num_banks = (borrow >= 2) ? 2 : 1;
    const int ping_pong_bank_size = (borrow >= 2) ? (borrow / 2) : borrow;
    const hf::MappedExpertLayout& lay = store_->layout();
    const size_t gs = lay.gate_stride, us = lay.up_stride, ds = lay.down_stride;

    // Read this layer's d_map slice so in-place (hit) pointers can reference the
    // expert's currently-resident slot when one exists.
    std::vector<int32_t> h_map(E);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_map.data(),
        d_map_ + static_cast<size_t>(layer_id) * E,
        sizeof(int32_t) * E, cudaMemcpyDeviceToHost, compute_stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    uint8_t* d_gate = d_bank_gate_;
    uint8_t* d_up   = d_bank_up_;
    uint8_t* d_down = d_bank_down_;

    // 1. Separate unique experts into head hits (ACTUALLY resident in [0, head_slots))
    //    and cold misses (streamed through the 2 ping-pong borrowed banks).
    std::vector<int32_t> head_hits;
    std::vector<int32_t> cold_misses;
    head_hits.reserve(n_unique);
    cold_misses.reserve(n_unique);

    for (int i = 0; i < n_unique; ++i) {
        const int e = h_unique_experts[i];
        if (e >= 0 && e < E && h_map[e] >= 0 && h_map[e] < head_slots) {
            head_hits.push_back(e);
        } else if (e >= 0 && e < E) {
            cold_misses.push_back(e);
        }
    }

    // 2. Dispatch resident head hits in-place (0 H2D copies).
    for (size_t i = 0; i < head_hits.size(); i += kMoeCacheMaxUnique) {
        const int count = static_cast<int>(std::min<size_t>(head_hits.size() - i, kMoeCacheMaxUnique));
        int32_t  exp_ids[kMoeCacheMaxUnique];
        const uint8_t* g_ptrs[kMoeCacheMaxUnique];
        const uint8_t* u_ptrs[kMoeCacheMaxUnique];
        const uint8_t* d_ptrs[kMoeCacheMaxUnique];
        for (int w = 0; w < count; ++w) {
            const int e = head_hits[i + w];
            exp_ids[w] = e;
            const int slot = h_map[e];
            g_ptrs[w] = d_gate + static_cast<size_t>(slot) * gs;
            u_ptrs[w] = d_up   + static_cast<size_t>(slot) * us;
            d_ptrs[w] = d_down + static_cast<size_t>(slot) * ds;
        }
        cb.run_wave(exp_ids, g_ptrs, u_ptrs, d_ptrs, count, nullptr, compute_stream);
    }

    // 3. Dispatch cold misses using 2 ping-pong banks [head_slots, head_slots + bank_size)
    //    and [head_slots + bank_size, head_slots + 2 * bank_size).
    int wave_idx = 0;
    for (size_t i = 0; i < cold_misses.size(); ) {
        const int bank_idx = wave_idx % num_banks;
        const int bank_slot_base = head_slots + bank_idx * ping_pong_bank_size;
        const int wave_count = static_cast<int>(std::min<size_t>(
            std::min<size_t>(cold_misses.size() - i, static_cast<size_t>(ping_pong_bank_size)),
            static_cast<size_t>(kMoeCacheMaxUnique)));

        int32_t  exp_ids[kMoeCacheMaxUnique];
        const uint8_t* g_ptrs[kMoeCacheMaxUnique];
        const uint8_t* u_ptrs[kMoeCacheMaxUnique];
        const uint8_t* d_ptrs[kMoeCacheMaxUnique];

        for (int w = 0; w < wave_count; ++w) {
            const int e = cold_misses[i + w];
            const int slot = bank_slot_base + w;
            exp_ids[w] = e;
            const uint8_t* hg = store_->host_expert_ptr(layer_id, e, hf::MoeTensorKind::Gate);
            const uint8_t* hu = store_->host_expert_ptr(layer_id, e, hf::MoeTensorKind::Up);
            const uint8_t* hd = store_->host_expert_ptr(layer_id, e, hf::MoeTensorKind::Down);
            const size_t gb = lay.layer_bytes(layer_id, hf::MoeTensorKind::Gate);
            const size_t ub = lay.layer_bytes(layer_id, hf::MoeTensorKind::Up);
            const size_t db = lay.layer_bytes(layer_id, hf::MoeTensorKind::Down);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_gate + static_cast<size_t>(slot) * gs,
                                          hg, gb, cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_up + static_cast<size_t>(slot) * us,
                                          hu, ub, cudaMemcpyHostToDevice, compute_stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_down + static_cast<size_t>(slot) * ds,
                                          hd, db, cudaMemcpyHostToDevice, compute_stream));
            g_ptrs[w] = d_gate + static_cast<size_t>(slot) * gs;
            u_ptrs[w] = d_up   + static_cast<size_t>(slot) * us;
            d_ptrs[w] = d_down + static_cast<size_t>(slot) * ds;
        }

        HF_CUDA_CHECK(cudaEventRecord(ev_down_done_, compute_stream));
        cb.run_wave(exp_ids, g_ptrs, u_ptrs, d_ptrs, wave_count, ev_down_done_, compute_stream);

        i += wave_count;
        ++wave_idx;
    }
}

}  // namespace hf
