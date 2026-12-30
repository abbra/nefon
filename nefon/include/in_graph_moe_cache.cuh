// in_graph_moe_cache.cuh — In-Graph Zero-Copy MoE Cache (Task 2: CPU golden model).
//
// This header defines the data contract and the CPU reference implementation of an
// 8-class Decayed-CRF LRU policy for a zero-copy MoE expert cache. The GPU kernels
// (Task 4) must reproduce this policy bit-for-bit; the CPU class here is the golden
// oracle the GPU is validated against.
//
// Design (one global cross-layer slot pool):
//   * Every cached (layer, expert) pair maps to exactly one slot in [0, num_slots).
//   * Each slot carries a CRF (cache recency/frequency) score in [1, 256).
//   * moe_crf_to_class(crf) = clamp(floor(log2(crf)), 0, 7) gives the 8 priority
//     classes; class 0 is coldest (evicted first), class 7 is hottest (evicted last).
//   * On access, an expert's CRF is refreshed with moe_crf_update(old, dt, halflife)
//     and the expert is re-bucketed into its new class's LRU list.
//   * Misses are placed by evicting the coldest slot (lowest non-empty class, LRU
//     tail). Accessed (hit) experts are pinned: they are never chosen as victims.
//
// The header is self-contained and host-compilable: it guards the CUDA execution-space
// qualifiers so it can be included from plain .cpp translation units (CPU tests) as
// well as from .cu/.hip kernel code.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>  // half — EXL3 scale pointers in launch_moe_cache_build_exl3_ops

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "mapped_host_store.cuh"  // MappedHostExpertStore / MoeTensorKind (Task 3 fill launchers)
#include "dsv41_weights.cuh"      // Dsv41ExpertBlobLayout / dsv41_trellis_u16_per_tile (EXL3 expert-blob layout)

// ---------------------------------------------------------------------------
// Execution-space qualifier shims.
// nvcc/hipcc predefine __host__/__device__/__global__; plain host compilers do not.
// Define them as no-ops for host-only TUs so this header stays includable from .cpp.
// ---------------------------------------------------------------------------
#if !defined(__CUDACC__) && !defined(__HIPCC__)
#  ifndef __host__
#    define __host__
#  endif
#  ifndef __device__
#    define __device__
#  endif
#  ifndef __global__
#    define __global__
#  endif
#endif

namespace hf {

// Re-export the EXL3 expert-blob layout + trellis sizing the cache's per-slot VRAM
// banks are laid out with, so callers can reference them as plain hf:: members.
using dsv41::Dsv41ExpertBlobLayout;
using dsv41::dsv41_trellis_u16_per_tile;

// ---------------------------------------------------------------------------
// Tunable bounds (fixed by the plan; the GPU dispatch buffers are sized from these).
// ---------------------------------------------------------------------------
static constexpr int kMoeCacheClasses   = 8;   // Decayed-CRF LRU classes
static constexpr int kMoeCacheMaxBatchM = 32;  // max tokens per dispatch step
static constexpr int kMoeCacheMaxTopK   = 16;  // max experts routed per token (supports top-8, top-10, top-16)
static constexpr int kMoeCacheMaxUnique = 64;  // max unique experts per step
static constexpr int kMoeCacheMaxPairs  = 256; // max (token, expert) pairs per step

// ---------------------------------------------------------------------------
// Configuration.
// ---------------------------------------------------------------------------
struct MoeCacheConfig {
    int   num_layers      = 0;      // MoE layers sharing the slot pool
    int   num_experts     = 0;      // experts per layer
    int   num_slots       = 0;      // global cross-layer slot pool size
    int   fill_ctas       = 4;      // GPU fill-kernel CTA count (Task 4)
    float crf_halflife    = 256.0f; // CRF decay halflife (steps)
    bool  enable_split_join = true; // split/join dispatch path (Task 4)
};

// A single fill instruction: copy expert `expert_id` of `layer_id` into `dst_slot`.
struct MoeCacheFill {
    int32_t dst_slot;
    int32_t layer_id;
    int32_t expert_id;
    int32_t pad;
};

// Per-step dispatch lists for hits and misses. CSR-style rows record, for each unique
// expert, the (token, weight) pairs that referenced it.
struct MoeCacheDispatchList {
    int32_t num_unique = 0;
    int32_t num_pairs  = 0;
    int32_t slot_id[kMoeCacheMaxUnique]   = {0};
    int32_t expert_id[kMoeCacheMaxUnique] = {0};
    int32_t row_off[kMoeCacheMaxUnique]   = {0};
    int32_t row_cnt[kMoeCacheMaxUnique]   = {0};
    int32_t tok_row[kMoeCacheMaxPairs]    = {0};
    int32_t exp_of_row[kMoeCacheMaxPairs] = {0};
    float   row_wt[kMoeCacheMaxPairs]     = {0.0f};
};

// Aggregate counters for observability.
struct MoeCacheStats {
    uint64_t total_lookups = 0;
    uint64_t total_hits    = 0;
    uint64_t total_misses  = 0;
    uint64_t total_evictions = 0;  // victims evicted to make room for new experts
    uint64_t total_bytes_h2d = 0;  // host->device bytes moved (populated by GPU fill path)
};

// ---------------------------------------------------------------------------
// Task 7: selective prefill streaming callback.
//
// InGraphMoeCache::stream_prefill_layer invokes `run_wave` once per prefill wave.
// `expert_ids` / `gate_ptrs` / `up_ptrs` / `down_ptrs` are parallel arrays of
// length `count`. For a resident (hit) expert the pointers reference the expert's
// in-place VRAM bank slot (0 H2D — the compute reads it where it already lives);
// for a cold expert they reference a borrowed ping-pong bank slot that
// stream_prefill_layer has just filled bit-exact from the host store. `ev_wait_down`
// is the event the compute stream must wait on before consuming the down tensors;
// `compute_stream` is the stream the wave was dispatched on.
// ---------------------------------------------------------------------------
struct PrefillWaveCallback {
    std::function<void(const int32_t* expert_ids,
                       const uint8_t* const* gate_ptrs,
                       const uint8_t* const* up_ptrs,
                       const uint8_t* const* down_ptrs,
                       int count,
                       cudaEvent_t ev_wait_down,
                       cudaStream_t compute_stream)> run_wave;
};

// ---------------------------------------------------------------------------
// Task 8: In-Graph MoE Cache VRAM budget planner.
// ---------------------------------------------------------------------------
struct MoeVramPlan {
    bool use_moe_cache = false;
    size_t kv_vram_bytes = 0;
    size_t moe_cache_bytes = 0;
    int moe_cache_slots = 0;
};

inline MoeVramPlan compute_moe_cache_budget(
    size_t arena_remaining_bytes,
    size_t all_routed_experts_bytes,
    size_t bytes_per_expert_slot,
    size_t kv_min_bytes,
    size_t explicit_moe_cache_bytes = 0,
    bool force_enable = false) {
    MoeVramPlan plan{};

    if (explicit_moe_cache_bytes > 0) {
        plan.use_moe_cache = true;
        plan.moe_cache_bytes = explicit_moe_cache_bytes;
        plan.moe_cache_slots = (bytes_per_expert_slot > 0)
            ? static_cast<int>(plan.moe_cache_bytes / bytes_per_expert_slot) : 0;
        plan.kv_vram_bytes = (arena_remaining_bytes > plan.moe_cache_bytes)
            ? (arena_remaining_bytes - plan.moe_cache_bytes) : 0;
        return plan;
    }

    if (!force_enable && (all_routed_experts_bytes + kv_min_bytes <= arena_remaining_bytes)) {
        plan.use_moe_cache = false;
        plan.moe_cache_bytes = 0;
        plan.moe_cache_slots = 0;
        plan.kv_vram_bytes = (arena_remaining_bytes > all_routed_experts_bytes)
            ? (arena_remaining_bytes - all_routed_experts_bytes) : 0;
        return plan;
    }

    plan.use_moe_cache = true;
    size_t avail = (arena_remaining_bytes > kv_min_bytes)
        ? (arena_remaining_bytes - kv_min_bytes) : 0;
    plan.moe_cache_bytes = avail;
    plan.moe_cache_slots = (bytes_per_expert_slot > 0)
        ? static_cast<int>(plan.moe_cache_bytes / bytes_per_expert_slot) : 0;
    plan.kv_vram_bytes = arena_remaining_bytes - plan.moe_cache_bytes;
    return plan;
}

// ---------------------------------------------------------------------------
// Decayed-CRF math (shared by the CPU golden model and the GPU kernels).
// ---------------------------------------------------------------------------

// Refresh a CRF score after an access `dt` steps after the previous one.
// A fresh access (dt=0) keeps/grows the score; a stale one decays toward 1.
__host__ __device__ inline float moe_crf_update(float old_crf, int dt, float halflife) {
    return 1.0f + old_crf * exp2f(-static_cast<float>(dt) / halflife);
}

// Map a CRF score to one of the 8 priority classes: floor(log2(max(crf, 1))) clamped to [0,7].
__host__ __device__ inline int moe_crf_to_class(float crf) {
    const float safe = (crf < 1.0f) ? 1.0f : crf;
    int c = static_cast<int>(floorf(log2f(safe)));
    if (c < 0) c = 0;
    if (c >= kMoeCacheClasses) c = kMoeCacheClasses - 1;
    return c;
}

// ---------------------------------------------------------------------------
// CPU golden reference for the 8-class Decayed-CRF LRU policy.
// ---------------------------------------------------------------------------
class MoeCachePolicyCpu {
public:
    void init(const MoeCacheConfig& cfg) {
        cfg_ = cfg;
        const size_t total_le = static_cast<size_t>(cfg.num_layers) * cfg.num_experts;
        // (layer, expert) -> slot, -1 when not cached.
        map_.assign(total_le, -1);
        // Per-(layer, expert) CRF and last-access step (survives transient eviction).
        crf_.assign(total_le, 0.0f);
        last_step_.assign(total_le, 0);
        // Per-slot occupancy: which (layer, expert) currently owns the slot.
        owner_layer_.assign(cfg.num_slots, -1);
        owner_expert_.assign(cfg.num_slots, -1);
        // Per-slot pin flag (set for all hits AND placed misses of the current step).
        pinned_.assign(cfg.num_slots, false);
        // 8-class LRU: per class, a vector of slots in MRU->LRU order.
        lru_.assign(kMoeCacheClasses, {});
        in_use_.assign(cfg.num_slots, false);
        tick_ = 0;
        stats_ = {};
        // Slots [borrow_begin_, borrow_end_) are temporarily unavailable.
        borrow_begin_ = -1;
        borrow_end_   = -1;
    }

    // Route M tokens x K experts for `layer_id`. Fills out_hits (already-cached
    // experts), out_misses (new experts) and out_fills (one fill per miss).
    void assign_and_book(int layer_id, const int32_t* topk_ids, const float* topk_w,
                         int M, int K,
                         MoeCacheDispatchList& out_hits,
                         MoeCacheDispatchList& out_misses,
                         std::vector<MoeCacheFill>& out_fills) {
        out_hits = MoeCacheDispatchList{};
        out_misses = MoeCacheDispatchList{};
        out_fills.clear();
        // Fresh step: no slot is pinned yet.
        std::fill(pinned_.begin(), pinned_.end(), false);

        // Dedup (layer, expert) pairs across the batch, preserving first-seen order.
        // Bounded to kMoeCacheMaxUnique unique experts (matches GPU dispatch budget).
        std::vector<int32_t> uniq_keys;
        uniq_keys.reserve(static_cast<size_t>(kMoeCacheMaxUnique));
        std::vector<int32_t> row_idx(cfg_.num_experts, -1);
        std::vector<std::vector<std::pair<int32_t, float>>> rows;

        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < K; ++k) {
                int32_t e = topk_ids[static_cast<size_t>(t) * K + k];
                float w = topk_w[static_cast<size_t>(t) * K + k];
                if (e < 0 || e >= cfg_.num_experts) continue;  // bounds guard
                if (row_idx[e] < 0) {
                    if (static_cast<int>(uniq_keys.size()) >= kMoeCacheMaxUnique) continue;
                    row_idx[e] = static_cast<int32_t>(uniq_keys.size());
                    uniq_keys.push_back(e);
                    rows.emplace_back();
                }
                rows[row_idx[e]].emplace_back(t, w);
            }
        }

        stats_.total_lookups += static_cast<uint64_t>(M) * K;

        // Pass 1 (Two-phase pin protection): pre-pin EVERY hit slot in this layer
        // BEFORE allocating/evicting any miss. This prevents an earlier miss in
        // uniq_keys from evicting a hit that appears later in the same step.
        for (size_t u = 0; u < uniq_keys.size(); ++u) {
            const int32_t e = uniq_keys[u];
            const int slot = map_[static_cast<size_t>(layer_id) * cfg_.num_experts + e];
            if (slot >= 0) pinned_[slot] = true;
        }

        // Pass 2: assign hits and misses, pin every placed miss so later misses
        // in the same layer cannot clobber it, and build independent CSR dispatch
        // lists for hits and misses. (CRF refresh + LRU re-bucketing run in a
        // separate book pass after all U experts of this step are placed, matching
        // the GPU assign -> async stream_book split!)
        std::vector<std::pair<int, size_t>> touched;
        touched.reserve(uniq_keys.size());
        for (size_t u = 0; u < uniq_keys.size(); ++u) {
            const int32_t e = uniq_keys[u];
            const size_t le = static_cast<size_t>(layer_id) * cfg_.num_experts + e;
            const int slot = map_[le];
            const bool hit = (slot >= 0);

            int dst = slot;
            if (!hit) {
                dst = allocate_slot(layer_id, e);
                owner_layer_[dst] = layer_id;
                owner_expert_[dst] = e;
                in_use_[dst] = true;
                map_[le] = dst;
                pinned_[dst] = true;  // protect newly placed miss for the rest of this step

                MoeCacheFill f;
                f.dst_slot = dst;
                f.layer_id = layer_id;
                f.expert_id = e;
                f.pad = 0;
                out_fills.push_back(f);
            }

            touched.emplace_back(dst, le);

            // Choose the destination dispatch list (hits vs misses) with an
            // independent CSR pair cursor and exp_of_row[r] = u_in_list in [0..U-1].
            MoeCacheDispatchList& list = hit ? out_hits : out_misses;
            if (list.num_unique < kMoeCacheMaxUnique) {
                const int32_t u_in_list = list.num_unique;
                const int32_t off = list.num_pairs;
                int32_t cnt = 0;
                for (auto& tw : rows[u]) {
                    if (list.num_pairs >= kMoeCacheMaxPairs) break;
                    const int32_t r = list.num_pairs;
                    list.tok_row[r]    = tw.first;
                    list.exp_of_row[r] = u_in_list;
                    list.row_wt[r]     = tw.second;
                    ++list.num_pairs;
                    ++cnt;
                }
                list.slot_id[u_in_list]   = dst;
                list.expert_id[u_in_list] = e;
                list.row_off[u_in_list]   = off;
                list.row_cnt[u_in_list]   = cnt;
                ++list.num_unique;
            }

            if (hit) ++stats_.total_hits;
            else ++stats_.total_misses;
        }

        // Pass 3 (Book): update per-(layer, expert) Decayed-CRF and re-bucket each
        // touched slot to the MRU front of its new class.
        for (const auto& [dst, le] : touched) {
            const int dt = (crf_[le] > 0.0f) ? (tick_ - last_step_[le]) : 0;
            crf_[le] = moe_crf_update(crf_[le], dt, cfg_.crf_halflife);
            last_step_[le] = tick_;
            if (in_use_[dst] &&
                static_cast<size_t>(owner_layer_[dst]) * cfg_.num_experts +
                    owner_expert_[dst] == le) {
                rebucket(dst, moe_crf_to_class(crf_[le]));
            }
        }

        ++tick_;
    }

    // Temporarily release slots [slot_begin, slot_end) so they are never allocated.
    void invalidate_range(int slot_begin, int slot_end) {
        borrow_begin_ = slot_begin;
        borrow_end_ = slot_end;
        for (int s = slot_begin; s < slot_end; ++s) {
            if (s < 0 || s >= cfg_.num_slots) continue;
            if (!in_use_[s]) continue;
            // Unmap the current owner so the slot is free.
            int l = owner_layer_[s];
            int e = owner_expert_[s];
            if (l >= 0) map_[static_cast<size_t>(l) * cfg_.num_experts + e] = -1;
            // Remove from its class LRU.
            remove_from_lru(s);
            in_use_[s] = false;
            owner_layer_[s] = -1;
            owner_expert_[s] = -1;
        }
    }

    // Return a previously borrowed range to the pool (slots become allocatable again).
    void restore_range(int slot_begin, int slot_end) {
        // Nothing is mapped into the borrowed range while borrowed, so restoring just
        // clears the borrow window; the slots are already free and allocatable.
        borrow_begin_ = -1;
        borrow_end_ = -1;
        (void)slot_begin;
        (void)slot_end;
    }

    // Slot currently mapped to (layer, expert), or -1 if not cached.
    int32_t map_get(int layer_id, int expert_id) const {
        return map_[static_cast<size_t>(layer_id) * cfg_.num_experts + expert_id];
    }

    const MoeCacheStats& stats() const { return stats_; }

    // Structural invariants: every mapped expert owns exactly one in-use slot, every
    // in-use slot has exactly one owner, and each slot appears in exactly one class LRU.
    bool check_invariants() const {
        std::vector<int> slot_count(cfg_.num_slots, 0);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            for (int e = 0; e < cfg_.num_experts; ++e) {
                int s = map_[static_cast<size_t>(l) * cfg_.num_experts + e];
                if (s < 0) continue;
                if (s < 0 || s >= cfg_.num_slots) return false;
                if (!in_use_[s]) return false;
                if (owner_layer_[s] != l || owner_expert_[s] != e) return false;
                ++slot_count[s];
            }
        }
        for (int s = 0; s < cfg_.num_slots; ++s) {
            if (in_use_[s] && slot_count[s] != 1) return false;
            if (!in_use_[s] && slot_count[s] != 0) return false;
        }
        // Each in-use slot must appear in exactly one class LRU.
        std::vector<int> lru_count(cfg_.num_slots, 0);
        for (int c = 0; c < kMoeCacheClasses; ++c)
            for (int s : lru_[c]) ++lru_count[s];
        for (int s = 0; s < cfg_.num_slots; ++s) {
            if (in_use_[s] && lru_count[s] != 1) return false;
            if (!in_use_[s] && lru_count[s] != 0) return false;
        }
        return true;
    }

private:
    // Choose a slot for a new (layer, expert) miss. If a range is currently borrowed
    // (via invalidate_range), the new expert must NOT land inside it: we allocate in
    // the complement. Pin protection: a slot owned by an expert accessed this step is
    // never chosen as a victim; misses take colder slots first.
    int allocate_slot(int layer_id, int expert_id) {
        (void)layer_id;
        (void)expert_id;
        // Prefer a free (not-in-use) slot outside the borrowed range.
        for (int s = 0; s < cfg_.num_slots; ++s) {
            if (borrow_begin_ >= 0 && s >= borrow_begin_ && s < borrow_end_) continue;
            if (!in_use_[s]) return s;
        }
        // No free slot outside the borrowed range: evict the coldest non-pinned slot
        // (also outside the borrowed range). Walk classes coldest-first. Each such
        // allocation evicts exactly one victim, so count it toward total_evictions.
        ++stats_.total_evictions;
        for (int c = 0; c < kMoeCacheClasses; ++c) {
            for (auto it = lru_[c].rbegin(); it != lru_[c].rend(); ++it) {
                int victim = *it;
                if (borrow_begin_ >= 0 && victim >= borrow_begin_ && victim < borrow_end_)
                    continue;  // stay out of the borrowed range
                if (pinned_[victim]) continue;  // skip protected hits
                // Unmap the victim so the slot is truly free for the new occupant.
                int l = owner_layer_[victim];
                int e = owner_expert_[victim];
                if (l >= 0) map_[static_cast<size_t>(l) * cfg_.num_experts + e] = -1;
                remove_from_lru(victim);
                in_use_[victim] = false;
                owner_layer_[victim] = -1;
                owner_expert_[victim] = -1;
                return victim;
            }
        }
        // Fallback: every allocatable slot is pinned — reuse the coldest class tail
        // outside the borrowed range (still unmap its owner so the invariant holds).
        for (int c = 0; c < kMoeCacheClasses; ++c) {
            for (auto it = lru_[c].rbegin(); it != lru_[c].rend(); ++it) {
                int victim = *it;
                if (borrow_begin_ >= 0 && victim >= borrow_begin_ && victim < borrow_end_)
                    continue;
                int l = owner_layer_[victim];
                int e = owner_expert_[victim];
                if (l >= 0) map_[static_cast<size_t>(l) * cfg_.num_experts + e] = -1;
                remove_from_lru(victim);
                in_use_[victim] = false;
                owner_layer_[victim] = -1;
                owner_expert_[victim] = -1;
                return victim;
            }
        }
        return 0;  // last resort (should not happen when num_slots > 0)
    }

    // Move a slot to the MRU end (front) of its class LRU.
    void rebucket(int slot, int cls) {
        remove_from_lru(slot);
        lru_[cls].insert(lru_[cls].begin(), slot);  // MRU at front
    }

    void remove_from_lru(int slot) {
        for (int c = 0; c < kMoeCacheClasses; ++c) {
            auto& v = lru_[c];
            for (auto it = v.begin(); it != v.end(); ++it) {
                if (*it == slot) { v.erase(it); break; }
            }
        }
    }

    MoeCacheConfig cfg_;
    std::vector<int32_t> map_;        // (layer, expert) -> slot
    std::vector<float>   crf_;        // per-slot CRF
    std::vector<int>     last_step_;  // per-slot last-access tick
    std::vector<int>     owner_layer_;
    std::vector<int>     owner_expert_;
    std::vector<bool>    in_use_;
    std::vector<bool>    pinned_;     // slot owned by an expert accessed this step
    std::vector<std::vector<int>> lru_;  // [class] slots, MRU (front) -> LRU (back)
    int tick_ = 0;
    MoeCacheStats stats_;
    int borrow_begin_ = -1;
    int borrow_end_ = -1;
};

// ---------------------------------------------------------------------------
// Task 3: GPU streaming fill kernels.
//
// Copy routed-expert tensors from the zero-copy mapped host slab (MappedHostExpertStore)
// into device-resident VRAM banks, 100% CUDA-Graph-capturable and zero-CPU-sync. Sized
// to run alongside a live :8082 server in < 16 MiB of VRAM: the source slab is host RAM
// and only small device banks + pointer tables live on the GPU.
// ---------------------------------------------------------------------------

// Copies one tensor `kind` for every entry in d_fills[0..*d_n_fills-1] from mapped host
// memory into d_bank[dst_slot * bank_stride], using `fill_ctas` CTAs and a 4x-unrolled
// __ldcs streaming load (plain loads under HIP). d_host_layer_bases must be a device
// array of `num_layers` device pointers where entry `l` is the device-visible base of
// layer `l`'s host block for the kind being filled (store.device_layer_base(l, kind));
// expert `e` of that layer then lives at d_host_layer_bases[l] + e * host_stride.
// copy_bytes is the logical tensor size copied per expert (the kernel handles a
// non-multiple-of-16 byte tail safely). Enqueues on `stream`; returns immediately.
void launch_moe_cache_fill_tensor(
    const uint8_t* const* d_host_layer_bases,  // device array [num_layers] of device ptrs
    uint8_t* d_bank,                           // device bank to fill into
    const MoeCacheFill* d_fills,               // device array of fill instructions
    const int32_t* d_n_fills,                  // device int32 count of active fills
    size_t host_stride,                        // per-expert stride within the host slab
    size_t bank_stride,                        // per-slot stride within the device bank
    size_t copy_bytes,                         // bytes copied per expert tensor
    int fill_ctas,                             // CTA count for the fill kernel
    cudaStream_t stream);

// Split-join launcher over all three tensor kinds of `store`. On `stream_fill` it
// fills the gate and up banks, records `ev_gu_done`, then fills the down bank and
// records `ev_down_done` — so downstream compute can join on gate+up while down is
// still streaming. Per-kind strides/bytes are derived from store.layout(). Fully
// capturable into a CUDA graph (event records are graph-legal).
void launch_moe_cache_fill_split_join(
    const MappedHostExpertStore& store,
    uint8_t* d_bank_gate,
    uint8_t* d_bank_up,
    uint8_t* d_bank_down,
    const MoeCacheFill* d_fills,
    const int32_t* d_n_fills,
    int fill_ctas,
    cudaStream_t stream_fill,
    cudaEvent_t ev_gu_done,
    cudaEvent_t ev_down_done,
    int layer_id = -1);

// ---------------------------------------------------------------------------
// Task 5: Exl3FlatMoeOp build — connect a cache dispatch list to the compute op.
//
// Builds a device-resident hf::Exl3FlatMoeOp from ONE cache dispatch list (hit or
// miss). For every unique expert it points the gate/up/down trellis + suh + svh
// pointers into the three per-kind VRAM banks at the assigned slot, and records the
// CSR routing (row_off / m_cnt / tok_row / exp_of_row / row_wt). Each per-kind expert
// tensor is laid out [trellis | suh | svh] (256B-aligned), matching the fill kernel's
// per-slot copy. GPU kernel, CUDA-Graph capturable, zero CPU sync.
// ---------------------------------------------------------------------------
struct Exl3FlatMoeOp;  // full definition in kernel_contract.cuh

// Byte sub-offsets of one routed-expert tensor laid out [trellis | suh | svh], each
// 256B-aligned. `in_f`/`out_f` are the tensor's input/output feature counts (gate/up:
// hidden->inter; down: inter->hidden). Trellis holds (in/16)*(out/16) EXL3 tiles of
// dsv41_trellis_u16_per_tile(bits) uint16 each; suh/svh are one half per in/out feature.
// Works on host (test population) and device (build kernel) alike.
__host__ __device__ inline void moe_expert_sub_offsets(
    int in_f, int out_f, int bits,
    size_t& off_tr, size_t& off_suh, size_t& off_svh, size_t& total_bytes) {
    const size_t kt_in  = static_cast<size_t>(in_f) / 16;
    const size_t kt_out = static_cast<size_t>(out_f) / 16;
    const size_t u16 = (bits == 15 || bits == 25 || bits == 35)
                           ? static_cast<size_t>(8) * static_cast<size_t>(bits / 5)
                           : static_cast<size_t>(16) * static_cast<size_t>(bits);
    const size_t tr  = kt_in * kt_out * u16 * sizeof(uint16_t);  // trellis (uint16 tiles)
    const size_t suh = static_cast<size_t>(in_f)  * sizeof(uint16_t);  // half == 2 bytes
    const size_t svh = static_cast<size_t>(out_f) * sizeof(uint16_t);
    const size_t a256 = 256;
    off_tr  = 0;
    off_suh = (tr  + a256 - 1) & ~(a256 - 1);
    off_svh = (off_suh + suh + a256 - 1) & ~(a256 - 1);
    total_bytes = (off_svh + svh + a256 - 1) & ~(a256 - 1);
}

// Wire ONE cache dispatch step into two device-resident Exl3FlatMoeOps (hit + miss).
// The cache supplies the hit/miss dispatch lists; the nine per-kind pointers are the
// slot-0 tensor bases (gate/up/down x trellis/suh/svh), so slot s of a kind lives at
// base + s*<kind>_stride. GPU kernel, CUDA-Graph capturable, zero CPU sync.
class InGraphMoeCache;  // defined below; referenced here by const reference.
void launch_moe_cache_build_exl3_ops(
    const InGraphMoeCache& cache,
    int layer_id,
    const uint16_t* d_gate_tr, const half* d_gate_suh, const half* d_gate_svh,
    const uint16_t* d_up_tr,   const half* d_up_suh,   const half* d_up_svh,
    const uint16_t* d_down_tr, const half* d_down_suh, const half* d_down_svh,
    size_t gate_stride, size_t up_stride, size_t down_stride,
    int hidden, int inter,
    Exl3FlatMoeOp* d_hit_op, Exl3FlatMoeOp* d_miss_op,
    cudaStream_t stream);

// Task 8 variant for HyperFoldEngine (Qwen4): trellis tiles live in `cache` VRAM banks
// indexed by `slot_id * stride`, while small suh/svh rotation scales stay resident in
// VRAM indexed by `expert_id * hidden` / `expert_id * inter`. CUDA-Graph capturable.
void launch_moe_cache_build_exl3_ops_resident_scales(
    const InGraphMoeCache& cache,
    const half* d_layer_gate_suh, const half* d_layer_gate_svh,
    const half* d_layer_up_suh,   const half* d_layer_up_svh,
    const half* d_layer_down_suh, const half* d_layer_down_svh,
    int hidden, int inter,
    Exl3FlatMoeOp* d_hit_op, Exl3FlatMoeOp* d_miss_op,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Task 4: GPU-resident InGraphMoeCache — assign/book kernels.
//
// A device-resident cache that reproduces the MoeCachePolicyCpu golden model
// bit-for-bit. The policy state (map, per-slot CRF/owner/in-use/pin, the 8-class
// Decayed-CRF LRU, tick, stats) lives in small device arrays allocated once in
// init(); assign and book kernels mutate it on the GPU with zero CPU sync, so the
// whole dispatch is CUDA-Graph capturable. Sized for < 8 MiB VRAM: only policy
// state + tiny banks live on the GPU, expert tensors stay in the host slab.
//
// Split across streams for overlap:
//   * launch_assign    (compute_stream): dedup, hit/miss split, victim selection,
//                      d_map / d_hit_list / d_miss_list / d_fills / stats update.
//   * launch_fill_async(stream_fill, after ev_assign_done): zero-copy __ldcs fill
//                      via launch_moe_cache_fill_split_join.
//   * launch_book_async(stream_book, after ev_assign_done): 8-class CRF-LRU update.
// The wait_* helpers are GPU-side cudaStreamWaitEvent only — no CPU sync.
// ---------------------------------------------------------------------------
class InGraphMoeCache {
public:
    InGraphMoeCache() = default;
    ~InGraphMoeCache() { release(); }

    InGraphMoeCache(const InGraphMoeCache&) = delete;
    InGraphMoeCache& operator=(const InGraphMoeCache&) = delete;

    // Allocates all device policy state + events + side streams. `store` is retained
    // for the fill path (launch_fill_async); `vram_bank_base`/`bytes` back the three
    // per-kind VRAM banks sized strictly from `store.layout()` (256B-aligned).
    // Idempotent: re-init releases any prior state first.
    void init(const MoeCacheConfig& cfg,
              const MappedHostExpertStore& store,
              void* vram_bank_base, size_t vram_bank_bytes,
              int device_id = 0);
    void release();

    // Resets the policy to a cold cache (tick, stats, map, LRU) on `stream`.
    void reset(cudaStream_t stream);

    // Step A (compute_stream): GPU-side dedup, hit/miss split, victim selection,
    // d_map / dispatch-list / d_fills / stats update. Enqueues on `compute_stream`.
    void launch_assign(int layer_id, const int32_t* d_topk_ids, const float* d_topk_w,
                       int M, int K, cudaStream_t compute_stream);
    // Step B (stream_fill, after ev_assign_done): zero-copy __ldcs fill with
    // split-join events. When `layer_id >= 0` on a heterogeneous layout, uses that
    // layer's exact compact host stride and payload byte count.
    void launch_fill_async(cudaStream_t compute_stream, int layer_id = -1);
    // Step C (stream_book, after ev_assign_done): async 8-class CRF-LRU update.
    void launch_book_async(cudaStream_t compute_stream);

    // GPU-side sync helpers (cudaStreamWaitEvent only — ZERO CPU sync).
    void wait_gu_ready(cudaStream_t compute_stream);
    void wait_down_ready(cudaStream_t compute_stream);
    void wait_book_ready(cudaStream_t compute_stream);

    // --- Task 7: selective prefill streaming with borrowed VRAM (M > 32) ---
    // Reserves the tail `borrow_slots` of the slot pool as streaming banks and
    // invalidates the (layer, expert) map entries currently resident there, so the
    // decode assign path treats them as cold. Head slots [0, N-borrow) stay
    // resident. Enqueues on `stream` (no CPU sync).
    void begin_prefill_borrow(int borrow_slots, cudaStream_t stream);

    // Returns the borrowed tail slots to the free/class-0 LRU and clears the
    // borrow window so the full N_slots capacity is usable again. Enqueues on
    // `stream` (no CPU sync).
    void end_prefill_borrow(cudaStream_t stream);

    // Drives one prefill layer: head hits execute in-place (0 H2D), cold experts
    // stream bit-exact through the 2 ping-pong borrowed banks. Invokes
    // `cb.run_wave` per wave with the expert ids + per-kind pointers.
    void stream_prefill_layer(int layer_id,
                              const int32_t* h_unique_experts, int n_unique,
                              const PrefillWaveCallback& cb,
                              cudaStream_t compute_stream);

    // Accessors for downstream kernels & tests.
    const int32_t* d_map() const { return d_map_; }
    const int32_t* d_in_use() const { return d_in_use_; }
    const int32_t* d_owner_layer() const { return d_owner_layer_; }
    const int32_t* d_owner_expert() const { return d_owner_expert_; }
    const float* d_crf() const { return d_crf_; }
    const int32_t* d_last_step() const { return d_last_step_; }
    const int32_t* d_slot_class() const { return d_slot_class_; }
    const MoeCacheDispatchList* d_hit_list() const { return d_hit_list_; }
    const MoeCacheDispatchList* d_miss_list() const { return d_miss_list_; }
    const MoeCacheFill* d_fills() const { return d_fills_; }
    const int32_t* d_n_fills() const { return d_n_fills_; }
    uint8_t* bank_ptr(MoeTensorKind k) const;
    cudaEvent_t ev_assign_done() const { return ev_assign_done_; }
    cudaEvent_t ev_gu_done() const { return ev_gu_done_; }
    cudaEvent_t ev_down_done() const { return ev_down_done_; }
    cudaStream_t fill_stream() const { return stream_fill_; }
    cudaStream_t book_stream() const { return stream_book_; }

    // Blocking sync of ALL streams the cache touches (compute + fill + book).
    // Call before starting a CUDA graph capture so side streams are quiescent.
    void sync_all(cudaStream_t compute_stream) const {
        HF_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_fill_));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_book_));
    }

    // Blocking stats read (D2H + sync). ONLY for /health or tests — never on the
    // hot capture path.
    MoeCacheStats read_stats_sync(cudaStream_t stream) const;

    const MoeCacheConfig& config() const { return cfg_; }
    bool is_initialized() const { return d_map_ != nullptr; }
    bool prefill_borrow_active() const { return borrow_slots_ > 0; }
    size_t bank_bytes() const { return bank_bytes_; }
    const MappedHostExpertStore* store() const { return store_; }

private:
    // Device policy state (allocated in init, freed in release).
    int32_t* d_map_       = nullptr;  // [L * E] (layer, expert) -> slot, -1 uncached
    float*   d_crf_       = nullptr;  // [L * E] per-(layer, expert) Decayed-CRF
    int32_t* d_last_step_ = nullptr;  // [L * E] per-(layer, expert) last-access tick
    int32_t* d_owner_layer_  = nullptr;
    int32_t* d_owner_expert_ = nullptr;
    int32_t* d_in_use_    = nullptr;  // per-slot occupancy (0/1)
    int32_t* d_pinned_    = nullptr;  // per-slot pin flag (0/1)
    int32_t* d_tick_      = nullptr;  // current step counter
    int32_t* d_borrow_begin_ = nullptr;
    int32_t* d_borrow_end_   = nullptr;
    // 8-class LRU as per-class doubly-linked lists over slots.
    int32_t* d_lru_next_  = nullptr;
    int32_t* d_lru_prev_  = nullptr;
    int32_t* d_class_head_ = nullptr;  // [8] MRU head per class (-1 empty)
    int32_t* d_class_tail_ = nullptr;  // [8] LRU tail per class (-1 empty)
    int32_t* d_slot_class_ = nullptr;  // current class of each slot (-1 unlinked)
    // Dedup + 2-pass CSR scratch (sized from cfg).
    int32_t* d_row_idx_   = nullptr;  // [num_experts] expert -> unique index (-1 unseen)
    int32_t* d_uniq_exp_  = nullptr;  // [kMoeCacheMaxUnique] unique experts, first-seen
    int32_t* d_uniq_cnt_  = nullptr;  // [1] number of unique experts this step
    int32_t* d_pair_tok_  = nullptr;  // [kMoeCacheMaxPairs] flat token index
    float*   d_pair_wt_   = nullptr;  // [kMoeCacheMaxPairs] flat routing weight
    int32_t* d_pair_off_  = nullptr;  // [kMoeCacheMaxUnique] CSR offset per unique expert
    int32_t* d_pair_cnt_  = nullptr;  // [kMoeCacheMaxUnique] CSR count per unique expert
    // Touch log passed from assign -> async O(U) book kernel (0 bytes dynamic smem).
    int32_t* d_touch_slot_  = nullptr;  // [kMoeCacheMaxUnique]
    int32_t* d_touch_le_    = nullptr;  // [kMoeCacheMaxUnique]
    int32_t* d_num_touched_ = nullptr;  // [1]
    int32_t* d_touch_tick_  = nullptr;  // [1]
    // Dispatch outputs.
    MoeCacheDispatchList* d_hit_list_  = nullptr;
    MoeCacheDispatchList* d_miss_list_ = nullptr;
    MoeCacheFill* d_fills_   = nullptr;  // [kMoeCacheMaxUnique] one fill per miss
    int32_t*   d_n_fills_   = nullptr;   // [1] active fill count
    MoeCacheStats* d_stats_ = nullptr;
    // VRAM banks + fill wiring (256B-aligned per-kind partitions from store.layout()).
    void*    d_bank_base_ = nullptr;
    uint8_t* d_bank_gate_ = nullptr;
    uint8_t* d_bank_up_   = nullptr;
    uint8_t* d_bank_down_ = nullptr;
    size_t   bank_bytes_  = 0;
    size_t   bytes_per_expert_fill_ = 0;
    int      device_id_   = 0;
    const MappedHostExpertStore* store_ = nullptr;
    MoeCacheConfig cfg_;
    // Task 7: current prefill borrow window size (slots reserved as streaming
    // banks by begin_prefill_borrow; 0 when no borrow is active).
    int      borrow_slots_  = 0;
    // Streams + events.
    cudaStream_t stream_fill_ = nullptr;
    cudaStream_t stream_book_ = nullptr;
    cudaEvent_t  ev_assign_done_ = nullptr;
    cudaEvent_t  ev_gu_done_ = nullptr;
    cudaEvent_t  ev_down_done_ = nullptr;
    cudaEvent_t  ev_book_done_ = nullptr;
};

}  // namespace hf
