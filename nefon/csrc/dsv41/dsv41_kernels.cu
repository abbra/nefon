#include "dsv41_kernels.cuh"
#include "kernel_contract.cuh"

#include <cuda_fp8.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hf {
namespace dsv41 {

#ifndef HF_CUBLAS_CHECK
#define HF_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t _st = (call);                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error("cuBLAS error code " + std::to_string(int(_st))); \
        }                                                                         \
    } while (0)
#endif

// ============================================================================
// Persistent Workspace
// ============================================================================

void Dsv41GpuExpertLru::init(int dev, size_t total_bytes, size_t per_slot_bytes) {
    release(dev);
    if (per_slot_bytes == 0 || total_bytes < per_slot_bytes * 16) return;
    HF_CUDA_CHECK(cudaSetDevice(dev));
    slot_bytes = per_slot_bytes;
    capacity = static_cast<int>(total_bytes / per_slot_bytes);
    base_capacity = capacity;
    total_capacity = capacity;
    ephemeral_enabled = false;
    HF_CUDA_CHECK(cudaMalloc(&pool, static_cast<size_t>(capacity) * slot_bytes));
    slot_ptrs.resize(capacity);
    for (int s = 0; s < capacity; ++s) slot_ptrs[s] = pool + static_cast<size_t>(s) * slot_bytes;
    prev.assign(capacity, -1);
    next.assign(capacity, -1);
    slot_key.assign(capacity, 0xFFFFFFFFu);
    ready_events.assign(capacity, nullptr);
    done_events.assign(capacity, nullptr);
    for (int s = 0; s < capacity; ++s) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ready_events[s], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&done_events[s], cudaEventDisableTiming));
    }
    const char* s3_env = std::getenv("NEFON_DSV41_S3FIFO");
    const bool en_s3 = !(s3_env && s3_env[0] == '0');
    init_meta_only(capacity, en_s3);
}

int Dsv41GpuExpertLru::add_ephemeral_region(int dev, void* ptr, size_t bytes) {
    if (!ptr || slot_bytes == 0 || bytes < slot_bytes || base_capacity <= 0) return 0;
    uintptr_t a = (reinterpret_cast<uintptr_t>(ptr) + 255ULL) & ~255ULL;
    const size_t pad = static_cast<size_t>(a - reinterpret_cast<uintptr_t>(ptr));
    if (pad >= bytes) return 0;
    const size_t avail = bytes - pad;
    const int n_add = static_cast<int>(avail / slot_bytes);
    if (n_add <= 0) return 0;
    HF_CUDA_CHECK(cudaSetDevice(dev));
    const int old_tot = total_capacity;
    total_capacity += n_add;
    slot_ptrs.resize(total_capacity);
    ready_events.resize(total_capacity, nullptr);
    done_events.resize(total_capacity, nullptr);
    for (int i = 0; i < n_add; ++i) {
        slot_ptrs[old_tot + i] = reinterpret_cast<uint8_t*>(a + static_cast<size_t>(i) * slot_bytes);
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ready_events[old_tot + i], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&done_events[old_tot + i], cudaEventDisableTiming));
    }
    prev.assign(total_capacity, -1);
    next.assign(total_capacity, -1);
    slot_key.assign(total_capacity, 0xFFFFFFFFu);
    q_s.assign(total_capacity, -1);
    q_m.assign(total_capacity, -1);
    slot_freq.assign(total_capacity, 0);
    return n_add;
}

bool Dsv41GpuExpertLru::set_ephemeral_enabled(bool enable) {
    if (total_capacity <= base_capacity) return false;
    if (enable == ephemeral_enabled) return false;
    ephemeral_enabled = enable;
    const int new_cap = enable ? total_capacity : base_capacity;
    capacity = new_cap;

    // Preserve all valid resident base slots [0..base_capacity) so prefill<->decode toggles
    // NEVER wipe the hot dynamic base cache! Only evict ephemeral slots >= base_capacity.
    int max_kept = -1;
    for (int s = 0; s < total_capacity; ++s) {
        const uint32_t k = slot_key[s];
        if (k == 0xFFFFFFFFu) continue;
        if (s < base_capacity) {
            max_kept = s;
        } else {
            const int l = static_cast<int>(k >> 16);
            const int e = static_cast<int>(k & 0xFFFFu);
            if (l >= 0 && l < kMaxLayers && e >= 0 && e < kMaxExperts) {
                key_to_slot[l * kMaxExperts + e] = -1;
            }
            slot_key[s] = 0xFFFFFFFFu;
            slot_freq[s] = 0;
        }
    }

    std::fill(prev.begin(), prev.end(), -1);
    std::fill(next.begin(), next.end(), -1);
    head = tail = -1;
    s_head = s_tail = s_cnt = 0;
    m_head = m_tail = m_cnt = 0;
    s_cap = use_s3fifo ? std::min(capacity - 4, std::max(capacity >= 64 ? 16 : 8, capacity / 6)) : 0;
    m_cap = use_s3fifo ? (capacity - s_cap) : 0;
    // Maintain strict high-water invariant: every s in [0..count) is tracked in q_s/q_m (or head..tail),
    // and every s in [count..capacity) is completely empty so count++ never collides with a resident slot!
    count = max_kept + 1;

    if (use_s3fifo) {
        // First put empty holes [0..count) at front of q_s so they are reclaimed immediately on next miss
        for (int s = 0; s < count; ++s) {
            if (slot_key[s] != 0xFFFFFFFFu) continue;
            if (s_cnt < s_cap) {
                q_s[s_tail] = s; s_tail = (s_tail + 1) % capacity; ++s_cnt;
            } else {
                q_m[m_tail] = s; m_tail = (m_tail + 1) % capacity; ++m_cnt;
            }
        }
        // Then place all valid base slots into protected q_m (overflow to q_s)
        for (int s = 0; s < count; ++s) {
            if (slot_key[s] == 0xFFFFFFFFu) continue;
            if (m_cnt < m_cap) {
                q_m[m_tail] = s; m_tail = (m_tail + 1) % capacity; ++m_cnt;
                if (slot_freq[s] == 0) slot_freq[s] = 1;
            } else {
                q_s[s_tail] = s; s_tail = (s_tail + 1) % capacity; ++s_cnt;
            }
        }
    } else {
        // Valid slots near MRU head, empty holes near LRU tail so holes are evicted first
        for (int s = 0; s < count; ++s) {
            if (slot_key[s] != 0xFFFFFFFFu) continue;
            prev[s] = -1; next[s] = head;
            if (head >= 0) prev[head] = s;
            head = s;
            if (tail < 0) tail = s;
        }
        for (int s = 0; s < count; ++s) {
            if (slot_key[s] == 0xFFFFFFFFu) continue;
            prev[s] = -1; next[s] = head;
            if (head >= 0) prev[head] = s;
            head = s;
            if (tail < 0) tail = s;
        }
    }
    return true;
}

void Dsv41GpuExpertLru::init_meta_only(int cap, bool enable_s3fifo) {
    capacity = std::max(0, cap);
    prev.assign(capacity, -1);
    next.assign(capacity, -1);
    slot_key.assign(capacity, 0xFFFFFFFFu);
    key_to_slot.assign(kMaxLayers * kMaxExperts, int16_t(-1));
    count = 0;
    head = tail = -1;
    use_s3fifo = enable_s3fifo && (capacity >= 16);
    s_cap = use_s3fifo ? std::min(capacity - 4, std::max(capacity >= 64 ? 16 : 8, capacity / 6)) : 0;
    m_cap = use_s3fifo ? (capacity - s_cap) : 0;
    q_s.assign(capacity, -1);
    q_m.assign(capacity, -1);
    slot_freq.assign(capacity, 0);
    ghost_ring.assign(kGhostCap, -1);
    ghost_set.assign(kMaxLayers * kMaxExperts, 0);
    freq_table.assign(kMaxLayers * kMaxExperts, 0);
    s_head = s_tail = s_cnt = 0;
    m_head = m_tail = m_cnt = 0;
    ghost_head = ghost_cnt = 0;
    freq_bumps = 0;
}

void Dsv41GpuExpertLru::release(int dev) {
    if (pool || !ready_events.empty()) {
        cudaSetDevice(dev);
    }
    for (auto ev : ready_events) if (ev) cudaEventDestroy(ev);
    for (auto ev : done_events)  if (ev) cudaEventDestroy(ev);
    ready_events.clear();
    done_events.clear();
    if (pool) { cudaFree(pool); pool = nullptr; }
    prev.clear();
    next.clear();
    slot_key.clear();
    key_to_slot.clear();
    q_s.clear(); q_m.clear(); slot_freq.clear();
    ghost_ring.clear(); ghost_set.clear(); freq_table.clear();
    s_cap = m_cap = s_head = s_tail = s_cnt = m_head = m_tail = m_cnt = 0;
    ghost_head = ghost_cnt = 0; freq_bumps = 0;
    slot_bytes = 0;
    slot_ptrs.clear();
    base_capacity = total_capacity = capacity = count = 0;
    ephemeral_enabled = false;
    head = tail = -1;
}

void Dsv41GpuExpertLru::clear() {
    if (capacity <= 0) return;
    std::fill(prev.begin(), prev.end(), -1);
    std::fill(next.begin(), next.end(), -1);
    std::fill(slot_key.begin(), slot_key.end(), 0xFFFFFFFFu);
    std::fill(key_to_slot.begin(), key_to_slot.end(), int16_t(-1));
    count = 0;
    head = tail = -1;
    std::fill(slot_freq.begin(), slot_freq.end(), uint8_t(0));
    std::fill(ghost_ring.begin(), ghost_ring.end(), int32_t(-1));
    std::fill(ghost_set.begin(), ghost_set.end(), uint8_t(0));
    std::fill(freq_table.begin(), freq_table.end(), uint16_t(0));
    s_head = s_tail = s_cnt = 0;
    m_head = m_tail = m_cnt = 0;
    ghost_head = ghost_cnt = 0;
    freq_bumps = 0;
}

void Dsv41GpuExpertLru::move_to_front(int s) {
    if (s == head) return;
    int p = prev[s], n = next[s];
    if (p >= 0) next[p] = n;
    if (n >= 0) prev[n] = p;
    if (s == tail) tail = p;
    prev[s] = -1;
    next[s] = head;
    if (head >= 0) prev[head] = s;
    head = s;
    if (tail < 0) tail = s;
}

int Dsv41GpuExpertLru::acquire_slot(int layer_id, int expert_id) {
    if (use_s3fifo) return acquire_s3fifo_skip(layer_id, expert_id, -1, nullptr, nullptr);
    const uint32_t new_key = (static_cast<uint32_t>(layer_id) << 16) | static_cast<uint32_t>(expert_id);
    int s = -1;
    if (count < capacity) {
        s = count++;
        prev[s] = -1;
        next[s] = head;
        if (head >= 0) prev[head] = s;
        head = s;
        if (tail < 0) tail = s;
    } else {
        s = tail;
        const uint32_t old_key = slot_key[s];
        if (old_key != 0xFFFFFFFFu) {
            const int ol = static_cast<int>(old_key >> 16);
            const int oe = static_cast<int>(old_key & 0xFFFFu);
            if (ol >= 0 && ol < kMaxLayers && oe >= 0 && oe < kMaxExperts) {
                key_to_slot[ol * kMaxExperts + oe] = -1;
            }
        }
        move_to_front(s);
    }
    slot_key[s] = new_key;
    if (layer_id >= 0 && layer_id < kMaxLayers && expert_id >= 0 && expert_id < kMaxExperts) {
        key_to_slot[layer_id * kMaxExperts + expert_id] = static_cast<int16_t>(s);
    }
    return s;
}

int Dsv41GpuExpertLru::acquire_s3fifo_skip(int layer_id, int expert_id, int skip_layer, int* out_ev_layer, int* out_ev_exp) {
    if (out_ev_layer) *out_ev_layer = -1;
    if (out_ev_exp) *out_ev_exp = -1;
    if (capacity <= 0) return -1;
    const bool valid_id = (layer_id >= 0 && layer_id < kMaxLayers && expert_id >= 0 && expert_id < kMaxExperts);
    const int new_idx = valid_id ? (layer_id * kMaxExperts + expert_id) : -1;
    if (new_idx >= 0 && key_to_slot[new_idx] >= 0) {
        return touch_slot(layer_id, expert_id);
    }
    if (valid_id) bump_freq(layer_id, expert_id);

    auto push_s = [&](int sl) { q_s[s_tail] = sl; s_tail = (s_tail + 1) % capacity; ++s_cnt; };
    auto pop_s  = [&]() -> int { int sl = q_s[s_head]; s_head = (s_head + 1) % capacity; --s_cnt; return sl; };
    auto push_m = [&](int sl) { q_m[m_tail] = sl; m_tail = (m_tail + 1) % capacity; ++m_cnt; };
    auto pop_m  = [&]() -> int { int sl = q_m[m_head]; m_head = (m_head + 1) % capacity; --m_cnt; return sl; };
    auto ghost_add = [&](uint32_t key) {
        if (key == 0xFFFFFFFFu) return;
        const int ol = static_cast<int>(key >> 16);
        const int oe = static_cast<int>(key & 0xFFFFu);
        if (ol < 0 || ol >= kMaxLayers || oe < 0 || oe >= kMaxExperts) return;
        const int oidx = ol * kMaxExperts + oe;
        if (ghost_set[oidx]) return;
        if (ghost_cnt == kGhostCap) {
            const int32_t drop = ghost_ring[ghost_head];
            if (drop >= 0) ghost_set[drop] = 0;
        } else {
            ++ghost_cnt;
        }
        ghost_ring[ghost_head] = oidx;
        ghost_set[oidx] = 1;
        ghost_head = (ghost_head + 1) % kGhostCap;
    };
    auto key_freq = [&](uint32_t key) -> uint16_t {
        if (key == 0xFFFFFFFFu) return 0;
        const int ol = static_cast<int>(key >> 16);
        const int oe = static_cast<int>(key & 0xFFFFu);
        if (ol < 0 || ol >= kMaxLayers || oe < 0 || oe >= kMaxExperts) return 0;
        return freq_table[ol * kMaxExperts + oe];
    };
    auto evict_from_m = [&](int sk, uint16_t admit_f = 65535u) -> int {
        const int limit = m_cnt * 4;
        int best_v = -1;
        uint16_t best_f = 65535u;
        for (int step = 0; step < limit && m_cnt > 0; ++step) {
            const int v = pop_m();
            const uint32_t ck = slot_key[v];
            if (ck == 0xFFFFFFFFu) return v;
            if (sk >= 0 && static_cast<int>(ck >> 16) == sk) { push_m(v); continue; }
            if (slot_freq[v] > 0u) { --slot_freq[v]; push_m(v); continue; }
            const uint16_t vf = key_freq(ck);
            if (vf <= admit_f) return v;
            if (vf < best_f) { best_f = vf; best_v = v; }
            push_m(v);
        }
        if (best_v >= 0) {
            // Pull best_v if forced (only happens when caller had no S victim)
            for (int i = 0; i < m_cnt; ++i) {
                const int v = pop_m();
                if (v == best_v) return v;
                push_m(v);
            }
        }
        return -1;
    };
    auto evict_from_s = [&](int sk) -> int {
        const int limit = s_cnt;
        for (int step = 0; step < limit && s_cnt > 0; ++step) {
            const int v = pop_s();
            const uint32_t ck = slot_key[v];
            if (ck == 0xFFFFFFFFu) return v;
            if (sk >= 0 && static_cast<int>(ck >> 16) == sk) { push_s(v); continue; }
            if (slot_freq[v] > 0u) {
                slot_freq[v] = 0;
                if (m_cnt < m_cap) {
                    push_m(v);
                    continue;
                }
                // TinyLFU admission gate when M is full
                const int mf = q_m[m_head];
                if (key_freq(ck) >= key_freq(slot_key[mf])) {
                    const int mv = evict_from_m(sk);
                    if (mv >= 0) { push_m(v); return mv; }
                }
                ghost_add(ck);
                return v;
            }
            ghost_add(ck);
            return v;
        }
        return -1;
    };

    // Peek the minimum frequency among up to 8 candidates at the head of M (or 0 if M has a tombstone).
    auto m_victim_min_freq = [&](int sk) -> uint16_t {
        if (m_cnt <= 0) return 0;
        uint16_t best = 65535u;
        const int scan = std::min(m_cnt, 8);
        for (int i = 0; i < scan; ++i) {
            const int v = q_m[(m_head + i) % capacity];
            const uint32_t ck = slot_key[v];
            if (ck == 0xFFFFFFFFu) return 0;
            if (sk >= 0 && static_cast<int>(ck >> 16) == sk) continue;
            const uint16_t f = key_freq(ck);
            if (f < best) best = f;
        }
        return best;
    };

    const uint16_t cand_f = (new_idx >= 0) ? freq_table[new_idx] : 0u;
    bool want_m = false;
    if (new_idx >= 0) {
        const bool was_ghost = (ghost_set[new_idx] != 0);
        if (was_ghost) ghost_set[new_idx] = 0;
        if (was_ghost || cand_f >= 2u) {
            // TinyLFU admission: only bypass S into full M if candidate frequency >= M victim frequency.
            want_m = (m_cnt < m_cap) || (cand_f >= m_victim_min_freq(skip_layer));
        }
    }

    int s = -1;
    if (count < capacity) {
        s = count++;
    } else {
        if (want_m) {
            s = (m_cnt >= m_cap) ? evict_from_m(skip_layer, cand_f) : evict_from_s(skip_layer);
            if (s < 0) s = evict_from_s(skip_layer);
            if (s < 0) s = evict_from_m(skip_layer);
        } else {
            s = (s_cnt >= s_cap || m_cnt == 0) ? evict_from_s(skip_layer) : evict_from_m(skip_layer);
            if (s < 0) s = evict_from_m(skip_layer);
            if (s < 0) s = evict_from_s(skip_layer);
        }
        if (s < 0) {
            s = evict_from_s(-1);
            if (s < 0) s = evict_from_m(-1);
        }
        const uint32_t old_key = slot_key[s];
        if (old_key != 0xFFFFFFFFu) {
            const int ol = static_cast<int>(old_key >> 16);
            const int oe = static_cast<int>(old_key & 0xFFFFu);
            if (ol >= 0 && ol < kMaxLayers && oe >= 0 && oe < kMaxExperts) {
                key_to_slot[ol * kMaxExperts + oe] = -1;
                if (out_ev_layer) *out_ev_layer = ol;
                if (out_ev_exp) *out_ev_exp = oe;
            }
        }
    }

    const uint32_t new_key = (static_cast<uint32_t>(layer_id) << 16) | static_cast<uint32_t>(expert_id);
    slot_key[s] = new_key;
    slot_freq[s] = 0;
    if (new_idx >= 0) key_to_slot[new_idx] = static_cast<int16_t>(s);
    if ((want_m && m_cnt < m_cap) || s_cnt >= s_cap) push_m(s);
    else push_s(s);
    return s;
}

int Dsv41GpuExpertLru::acquire_slot_evict_skip(int layer_id, int expert_id, int skip_layer, int* out_ev_layer, int* out_ev_exp) {
    if (use_s3fifo) return acquire_s3fifo_skip(layer_id, expert_id, skip_layer, out_ev_layer, out_ev_exp);
    if (out_ev_layer) *out_ev_layer = -1;
    if (out_ev_exp) *out_ev_exp = -1;
    const uint32_t new_key = (static_cast<uint32_t>(layer_id) << 16) | static_cast<uint32_t>(expert_id);
    int s = -1;
    if (count < capacity) {
        s = count++;
        prev[s] = -1;
        next[s] = head;
        if (head >= 0) prev[head] = s;
        head = s;
        if (tail < 0) tail = s;
    } else {
        s = tail;
        if (skip_layer >= 0) {
            int cur = tail;
            while (cur >= 0) {
                const uint32_t ck = slot_key[cur];
                if (ck == 0xFFFFFFFFu || static_cast<int>(ck >> 16) != skip_layer) {
                    s = cur;
                    break;
                }
                cur = prev[cur];
            }
        }
        const uint32_t old_key = slot_key[s];
        if (old_key != 0xFFFFFFFFu) {
            const int ol = static_cast<int>(old_key >> 16);
            const int oe = static_cast<int>(old_key & 0xFFFFu);
            if (ol >= 0 && ol < kMaxLayers && oe >= 0 && oe < kMaxExperts) {
                key_to_slot[ol * kMaxExperts + oe] = -1;
                if (out_ev_layer) *out_ev_layer = ol;
                if (out_ev_exp) *out_ev_exp = oe;
            }
        }
        move_to_front(s);
    }
    slot_key[s] = new_key;
    if (layer_id >= 0 && layer_id < kMaxLayers && expert_id >= 0 && expert_id < kMaxExperts) {
        key_to_slot[layer_id * kMaxExperts + expert_id] = static_cast<int16_t>(s);
    }
    return s;
}

void Dsv41DeviceWorkspace::init(int dev, size_t expert_slot_bytes, int max_moe_tokens) {
    release();
    device_id = dev;
    HF_CUDA_CHECK(cudaSetDevice(dev));
    HF_CUBLAS_CHECK(cublasCreate(&cublas));
    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    if (hi_prio != lo_prio) {
        HF_CUDA_CHECK(cudaStreamCreateWithPriority(&copy_stream, cudaStreamNonBlocking, hi_prio));
        HF_CUDA_CHECK(cudaStreamCreateWithPriority(&prefetch_stream, cudaStreamNonBlocking, lo_prio));
    } else {
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&prefetch_stream, cudaStreamNonBlocking));
    }
    HF_CUBLAS_CHECK(cublasSetStream(cublas, compute_stream));
    HF_CUDA_CHECK(cudaMalloc(&exl3_scratch, exl3_scratch_bytes));
    cold_stage_slot_bytes = expert_slot_bytes;
    for (int s = 0; s < kMaxStageSlots; ++s) {
        if (expert_slot_bytes > 0) {
            HF_CUDA_CHECK(cudaMalloc(&cold_stage_slots[s], expert_slot_bytes));
        }
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&cold_stage_events[s], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&cold_done_events[s], cudaEventDisableTiming));
    }
    moe_cap_t = max_moe_tokens;
    moe_slice_t = max_moe_tokens;
    constexpr int H = 5120, inter = 2304, max_k = 8;
    HF_CUDA_CHECK(cudaMalloc(&moe_gate,    static_cast<size_t>(moe_slice_t) * inter * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&moe_up,      static_cast<size_t>(moe_slice_t) * inter * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&moe_inter_h, static_cast<size_t>(moe_slice_t) * inter * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&moe_x_exp,   static_cast<size_t>(moe_slice_t) * H * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&moe_y_exp,   static_cast<size_t>(moe_slice_t) * H * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_moe_rows,  static_cast<size_t>(moe_cap_t) * max_k * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_moe_wts,   static_cast<size_t>(moe_cap_t) * max_k * sizeof(float)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_idx,       static_cast<size_t>(moe_cap_t) * max_k * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_wts,       static_cast<size_t>(moe_cap_t) * max_k * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_rows_flat, static_cast<size_t>(moe_cap_t) * max_k * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_wts_flat,  static_cast<size_t>(moe_cap_t) * max_k * sizeof(float),   cudaHostAllocDefault));
}

void Dsv41DeviceWorkspace::init_engine(int dev, int max_moe_tokens, int slice_moe_tokens) {
    release();
    device_id = dev;
    HF_CUDA_CHECK(cudaSetDevice(dev));
    HF_CUBLAS_CHECK(cublasCreate(&cublas));
    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
    if (hi_prio != lo_prio) {
        HF_CUDA_CHECK(cudaStreamCreateWithPriority(&copy_stream, cudaStreamNonBlocking, hi_prio));
        HF_CUDA_CHECK(cudaStreamCreateWithPriority(&prefetch_stream, cudaStreamNonBlocking, lo_prio));
    } else {
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&prefetch_stream, cudaStreamNonBlocking));
    }
    HF_CUBLAS_CHECK(cublasSetStream(cublas, compute_stream));
    HF_CUDA_CHECK(cudaMalloc(&exl3_scratch, exl3_scratch_bytes));
    cold_stage_slot_bytes = 0;
    for (int s = 0; s < kMaxStageSlots; ++s) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&cold_stage_events[s], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&cold_done_events[s], cudaEventDisableTiming));
    }
    moe_cap_t = max_moe_tokens;
    moe_slice_t = std::min(max_moe_tokens, std::max(64, slice_moe_tokens));
    constexpr int H = 5120, inter = 2304, max_k = 8;
    HF_CUDA_CHECK(cudaMalloc(&moe_gate,    static_cast<size_t>(moe_slice_t) * inter * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&moe_up,      static_cast<size_t>(moe_slice_t) * inter * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&moe_inter_h, static_cast<size_t>(moe_slice_t) * inter * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&moe_x_exp,   static_cast<size_t>(moe_slice_t) * H * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&moe_y_exp,   static_cast<size_t>(moe_slice_t) * H * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_moe_rows,  static_cast<size_t>(moe_cap_t) * max_k * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_moe_wts,   static_cast<size_t>(moe_cap_t) * max_k * sizeof(float)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_idx,       static_cast<size_t>(moe_cap_t) * max_k * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_wts,       static_cast<size_t>(moe_cap_t) * max_k * sizeof(float),   cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_rows_flat, static_cast<size_t>(moe_cap_t) * max_k * sizeof(int32_t), cudaHostAllocDefault));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_wts_flat,  static_cast<size_t>(moe_cap_t) * max_k * sizeof(float),   cudaHostAllocDefault));
}

void Dsv41DeviceWorkspace::init_lru(size_t lru_bytes, size_t per_slot_bytes) {
    lru.init(device_id, lru_bytes, per_slot_bytes);
    if (lru.capacity <= 0 && per_slot_bytes > 0) {
        HF_CUDA_CHECK(cudaSetDevice(device_id));
        cold_stage_slot_bytes = per_slot_bytes;
        for (int s = 0; s < 4; ++s) {
            if (!cold_stage_slots[s]) HF_CUDA_CHECK(cudaMalloc(&cold_stage_slots[s], per_slot_bytes));
        }
    }
}

__global__ void k_dsv41_accum_pf_hist(
    const int32_t* __restrict__ topk_idx, int t0, int T, int top_k, int E,
    uint32_t* __restrict__ layer_hist
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_tok = T - t0;
    if (tid >= n_tok * top_k) return;
    const int dt = tid / top_k;
    const int k  = tid - dt * top_k;
    const int t  = t0 + dt;
    const int e  = topk_idx[static_cast<size_t>(t) * top_k + k];
    if (e >= 0 && e < E) {
        const uint32_t wt = (t >= T - 128) ? 4u : 1u;
        atomicAdd(&layer_hist[e], wt);
    }
}

void launch_dsv41_accum_pf_hist(
    const int32_t* d_topk_idx, int T, int top_k, int E,
    uint32_t* d_layer_hist, cudaStream_t stream
) {
    if (!d_topk_idx || !d_layer_hist || T <= 0 || top_k <= 0) return;
    const int t0 = (T > 512) ? (T - 512) : 0;
    const int total = (T - t0) * top_k;
    k_dsv41_accum_pf_hist<<<(total + 127) / 128, 128, 0, stream>>>(d_topk_idx, t0, T, top_k, E, d_layer_hist);
}

__global__ void k_dsv41_patch_ptrs(const uint8_t** d_ptrs, Dsv41PtrPatchBatch batch) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < batch.count; ++i) {
        d_ptrs[batch.items[i].idx] = batch.items[i].ptr;
    }
}

void Dsv41DeviceWorkspace::init_dev_moe() {
    if (d_expert_ptrs) return;
    HF_CUDA_CHECK(cudaSetDevice(device_id));
    constexpr size_t kTot = static_cast<size_t>(Dsv41GpuExpertLru::kMaxLayers) * Dsv41GpuExpertLru::kMaxExperts;
    HF_CUDA_CHECK(cudaMalloc(&d_expert_ptrs,      kTot * sizeof(const uint8_t*)));
    HF_CUDA_CHECK(cudaMalloc(&d_expert_is_static, kTot * sizeof(uint8_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_expert_hits,      kTot * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_mtp_expert_ptrs,  4ULL * Dsv41GpuExpertLru::kMaxExperts * sizeof(const uint8_t*)));
    HF_CUDA_CHECK(cudaMemset(d_expert_ptrs,      0, kTot * sizeof(const uint8_t*)));
    HF_CUDA_CHECK(cudaMemset(d_expert_is_static, 0, kTot * sizeof(uint8_t)));
    HF_CUDA_CHECK(cudaMemset(d_expert_hits,      0, kTot * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaMemset(d_mtp_expert_ptrs,  0, 4ULL * Dsv41GpuExpertLru::kMaxExperts * sizeof(const uint8_t*)));
    HF_CUDA_CHECK(cudaMalloc(&d_moe_plan, sizeof(Dsv41DevMoePlan)));
    HF_CUDA_CHECK(cudaMalloc(&d_moe_miss, sizeof(Dsv41DevMoeMiss)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_moe_miss, sizeof(Dsv41DevMoeMiss), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaMalloc(&d_pg_idx, 64 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_pg_w,   64 * sizeof(float)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_pg_idx, 64 * sizeof(int32_t), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaHostAlloc(&h_pg_w,   64 * sizeof(float),   cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaMalloc(&d_exact_prefix, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_exact_prefix, sizeof(int32_t), cudaHostAllocPortable));
    *h_exact_prefix = 999;
    last_exact_prefix = 999;
    HF_CUDA_CHECK(cudaMemcpy(d_exact_prefix, h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMalloc(&d_tail_skip, sizeof(TailSkipCfg)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_tail_skip, sizeof(TailSkipCfg), cudaHostAllocPortable));
    h_tail_skip->frac = 0.0f;
    h_tail_skip->min_keep = 4;
    if (const char* ts = std::getenv("NEFON_DSV41_MOE_TAIL_SKIP"); ts && ts[0] != '\0') {
        h_tail_skip->frac = std::clamp(static_cast<float>(std::atof(ts)), 0.0f, 0.40f);
    }
    if (const char* mk = std::getenv("NEFON_DSV41_MOE_MIN_KEEP"); mk && mk[0] >= '1' && mk[0] <= '8') {
        h_tail_skip->min_keep = std::clamp(std::atoi(mk), 1, 8);
    }
    HF_CUDA_CHECK(cudaMemcpy(d_tail_skip, h_tail_skip, sizeof(TailSkipCfg), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMalloc(&d_pf_hist, kTot * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaHostAlloc(&h_pf_hist, kTot * sizeof(uint32_t), cudaHostAllocPortable));
    HF_CUDA_CHECK(cudaMemset(d_pf_hist, 0, kTot * sizeof(uint32_t)));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_resolve,  cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_moe_done, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pf_ready, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_pg_ready, cudaEventDisableTiming));
    ptr_patches.count = 0;
    pf_pending = false;
    moe_done_recorded = false;
    dev_moe_ready = true;
}

void Dsv41DeviceWorkspace::flush_ptr_patches(cudaStream_t stream) {
    if (ptr_patches.count <= 0 || !d_expert_ptrs) { ptr_patches.count = 0; return; }
    k_dsv41_patch_ptrs<<<1, 1, 0, stream>>>(d_expert_ptrs, ptr_patches);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    ptr_patches.count = 0;
}

void Dsv41DeviceWorkspace::queue_ptr_patch(int layer_id, int expert_id, const uint8_t* ptr, cudaStream_t stream) {
    if (!d_expert_ptrs || layer_id < 0 || layer_id >= Dsv41GpuExpertLru::kMaxLayers ||
        expert_id < 0 || expert_id >= Dsv41GpuExpertLru::kMaxExperts) return;
    const int idx = layer_id * Dsv41GpuExpertLru::kMaxExperts + expert_id;
    for (int i = 0; i < ptr_patches.count; ++i) {
        if (ptr_patches.items[i].idx == idx) {
            ptr_patches.items[i].ptr = ptr;
            return;
        }
    }
    if (ptr_patches.count >= Dsv41PtrPatchBatch::kMax) flush_ptr_patches(stream);
    ptr_patches.items[ptr_patches.count++] = {idx, ptr};
}

void Dsv41DeviceWorkspace::release() {
    lru.release(device_id);
    if (d_expert_ptrs || d_moe_plan) {
        cudaSetDevice(device_id);
        if (ev_pg_ready)       { cudaEventDestroy(ev_pg_ready); ev_pg_ready = nullptr; }
        if (ev_pf_ready)       { cudaEventDestroy(ev_pf_ready); ev_pf_ready = nullptr; }
        if (ev_moe_done)       { cudaEventDestroy(ev_moe_done); ev_moe_done = nullptr; }
        if (ev_resolve)        { cudaEventDestroy(ev_resolve);  ev_resolve = nullptr; }
        if (h_pf_hist)         { cudaFreeHost(h_pf_hist);       h_pf_hist = nullptr; }
        if (d_pf_hist)         { cudaFree(d_pf_hist);           d_pf_hist = nullptr; }
        if (h_tail_skip)       { cudaFreeHost(h_tail_skip);     h_tail_skip = nullptr; }
        if (d_tail_skip)       { cudaFree(d_tail_skip);         d_tail_skip = nullptr; }
        if (h_exact_prefix)    { cudaFreeHost(h_exact_prefix);  h_exact_prefix = nullptr; }
        if (d_exact_prefix)    { cudaFree(d_exact_prefix);      d_exact_prefix = nullptr; }
        if (h_pg_w)            { cudaFreeHost(h_pg_w);          h_pg_w = nullptr; }
        if (h_pg_idx)          { cudaFreeHost(h_pg_idx);        h_pg_idx = nullptr; }
        if (d_pg_w)            { cudaFree(d_pg_w);              d_pg_w = nullptr; }
        if (d_pg_idx)          { cudaFree(d_pg_idx);            d_pg_idx = nullptr; }
        if (h_moe_miss)        { cudaFreeHost(h_moe_miss);      h_moe_miss = nullptr; }
        if (d_moe_miss)        { cudaFree(d_moe_miss);          d_moe_miss = nullptr; }
        if (d_moe_plan)        { cudaFree(d_moe_plan);          d_moe_plan = nullptr; }
        if (d_mtp_expert_ptrs) { cudaFree(d_mtp_expert_ptrs);   d_mtp_expert_ptrs = nullptr; }
        if (d_expert_hits)     { cudaFree(d_expert_hits);       d_expert_hits = nullptr; }
        if (d_expert_is_static){ cudaFree(d_expert_is_static);  d_expert_is_static = nullptr; }
        if (d_expert_ptrs)     { cudaFree(d_expert_ptrs);       d_expert_ptrs = nullptr; }
        dev_moe_ready = false;
        pf_pending = false;
        moe_done_recorded = false;
        ptr_patches.count = 0;
    }
    if (cublas || exl3_scratch || compute_stream || copy_stream || cold_stage_slots[0] || moe_gate) {
        cudaSetDevice(device_id);
    }
    if (h_moe_wts_flat)  { cudaFreeHost(h_moe_wts_flat);  h_moe_wts_flat = nullptr; }
    if (h_moe_rows_flat) { cudaFreeHost(h_moe_rows_flat); h_moe_rows_flat = nullptr; }
    if (h_moe_wts)       { cudaFreeHost(h_moe_wts);       h_moe_wts = nullptr; }
    if (h_moe_idx)       { cudaFreeHost(h_moe_idx);       h_moe_idx = nullptr; }
    if (d_moe_wts)       { cudaFree(d_moe_wts);           d_moe_wts = nullptr; }
    if (d_moe_rows)      { cudaFree(d_moe_rows);          d_moe_rows = nullptr; }
    if (moe_y_exp)       { cudaFree(moe_y_exp);           moe_y_exp = nullptr; }
    if (moe_x_exp)       { cudaFree(moe_x_exp);           moe_x_exp = nullptr; }
    if (moe_inter_h)     { cudaFree(moe_inter_h);         moe_inter_h = nullptr; }
    if (moe_up)          { cudaFree(moe_up);              moe_up = nullptr; }
    if (moe_gate)        { cudaFree(moe_gate);            moe_gate = nullptr; }
    moe_cap_t = 0;
    moe_slice_t = 0;
    for (int s = 0; s < kMaxStageSlots; ++s) {
        if (cold_done_events[s])  { cudaEventDestroy(cold_done_events[s]);  cold_done_events[s] = nullptr; }
        if (cold_stage_events[s]) { cudaEventDestroy(cold_stage_events[s]); cold_stage_events[s] = nullptr; }
        if (cold_stage_slots[s])  { cudaFree(cold_stage_slots[s]);          cold_stage_slots[s] = nullptr; }
    }
    cold_stage_slot_bytes = 0;
    if (exl3_scratch)   { cudaFree(exl3_scratch);               exl3_scratch = nullptr; }
    if (prefetch_stream){ cudaStreamDestroy(prefetch_stream);   prefetch_stream = nullptr; }
    if (copy_stream)    { cudaStreamDestroy(copy_stream);       copy_stream = nullptr; }
    if (compute_stream) { cudaStreamDestroy(compute_stream);    compute_stream = nullptr; }
    if (cublas)         { cublasDestroy(cublas);                cublas = nullptr; }
}

// ============================================================================
// Device Math Helpers (exact ref.py parity)
// ============================================================================

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float fp4_e2m1_round(float val) {
    const float a = fabsf(val);
    float q;
    if      (a <= 0.25f) q = 0.0f;
    else if (a <  0.75f) q = 0.5f;
    else if (a <= 1.25f) q = 1.0f;
    else if (a <  1.75f) q = 1.5f;
    else if (a <= 2.50f) q = 2.0f;
    else if (a <  3.50f) q = 3.0f;
    else if (a <= 5.00f) q = 4.0f;
    else                 q = 6.0f;
    return copysignf(q, val);
}

__device__ __forceinline__ uint8_t fp4_e2m1_encode(float val) {
    const uint8_t sgn = signbit(val) ? 8u : 0u;
    const float a = fabsf(val);
    uint8_t m;
    if      (a <= 0.25f) m = 0u;
    else if (a <  0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a <  1.75f) m = 3u;
    else if (a <= 2.50f) m = 4u;
    else if (a <  3.50f) m = 5u;
    else if (a <= 5.00f) m = 6u;
    else                 m = 7u;
    return static_cast<uint8_t>(sgn | m);
}

__device__ __forceinline__ float fp4_e2m1_decode(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t tbl = (mag & 4u) ? 0x0C080604u : 0x03020100u;
    const int32_t v2 = static_cast<int32_t>((tbl >> ((mag & 3u) << 3)) & 0xFFu);
    const float f = static_cast<float>(v2) * 0.5f;
    return (nib & 8u) ? -f : f;
}

__device__ __forceinline__ uint32_t fp4_nib_to_i8x2_u8(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t tbl = (mag & 4u) ? 0x0C080604u : 0x03020100u;
    const int32_t v = static_cast<int32_t>((tbl >> ((mag & 3u) << 3)) & 0xFFu);
    const int32_t sv = (nib & 8u) ? -v : v;
    return static_cast<uint32_t>(sv) & 0xFFu;
}

__device__ __forceinline__ int32_t fp4_2b_to_i8x4(uint32_t b0, uint32_t b1) {
    return static_cast<int32_t>(
        (fp4_nib_to_i8x2_u8(b0 & 0x0Fu)) |
        (fp4_nib_to_i8x2_u8(b0 >> 4) << 8) |
        (fp4_nib_to_i8x2_u8(b1 & 0x0Fu) << 16) |
        (fp4_nib_to_i8x2_u8(b1 >> 4) << 24)
    );
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

__device__ __forceinline__ int32_t dsv41_dp4a(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF), a1 = static_cast<int8_t>((a >> 8) & 0xFF),
                 a2 = static_cast<int8_t>((a >> 16) & 0xFF), a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF), b1 = static_cast<int8_t>((b >> 8) & 0xFF),
                 b2 = static_cast<int8_t>((b >> 16) & 0xFF), b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// ============================================================================
// 1. Embed Expand + Init Pre + Float/Half Conversions
// ============================================================================

__global__ void k_dsv41_embed_expand(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ tokens,
    float* __restrict__ h_out,
    float* __restrict__ pre_out,
    int T, int H, int hc
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int tok = tokens[t];
    const __nv_bfloat16* row = table + static_cast<size_t>(tok) * H;
    float* h_t = h_out + static_cast<size_t>(t) * hc * H;
    for (int i = tid; i < H; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < hc) h_t[static_cast<size_t>(s) * H + i] = v;
        }
    }
    if (pre_out != nullptr && tid < hc) {
        pre_out[static_cast<size_t>(t) * hc + tid] = (tid == 0) ? 1.0f : 0.0f;
    }
}

void launch_dsv41_embed_expand(
    const __nv_bfloat16* d_embed_table, const int32_t* d_tokens,
    float* d_h_f32, float* d_pre_f32, int T, int H, int hc, cudaStream_t stream
) {
    if (T <= 0) return;
    k_dsv41_embed_expand<<<T, 256, 0, stream>>>(d_embed_table, d_tokens, d_h_f32, d_pre_f32, T, H, hc);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_f32_to_f16(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void k_f16_to_f32(const half* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}
__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_dsv41_f32_to_f16(const float* src, half* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    k_f32_to_f16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}
void launch_dsv41_f16_to_f32(const half* src, float* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    k_f16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}
void launch_dsv41_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    k_f32_to_bf16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}
void launch_dsv41_bf16_to_f32(const __nv_bfloat16* src, float* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    k_bf16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}

// ============================================================================
// 2. Hyper-Connections (mixes + Sinkhorn, pre+RMSNorm, post)
// ============================================================================

// One CTA per token t: 24 warps? Use 8 warps (256 threads) -> passes over 24 rows in 3 rounds, OR
// 1 CTA computes rsqrt(mean(h^2)+eps) in smem, then 24 rows dot h_flat -> thread 0 runs 20 Sinkhorn iters.
__global__ void k_dsv41_hc_mix_split(
    const float* __restrict__ h,
    const float* __restrict__ fn,    // [24, hcdim]
    const float* __restrict__ scale, // [3]
    const float* __restrict__ base,  // [24]
    float rms_eps, float hc_eps, int sinkhorn_iters,
    int T, int hcdim, int hc,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5; // 8

    const float* ht = h + static_cast<size_t>(t) * hcdim;

    // 1. Compute r = rsqrt(mean(h^2) + rms_eps)
    float sq = 0.0f;
    for (int i = tid * 4; i < hcdim; i += blockDim.x * 4) {
        float4 v = *reinterpret_cast<const float4*>(ht + i);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sq = warp_sum_f32(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(hcdim) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    // 2. 24 dot products (3 rounds of 8 warps)
    const int n_mix = (2 + hc) * hc; // 24
    __shared__ float s_mix[32];
    for (int m = warp; m < n_mix; m += n_warps) {
        const float* fn_row = fn + static_cast<size_t>(m) * hcdim;
        float acc = 0.0f;
        for (int i = lane * 4; i < hcdim; i += 128) {
            float4 hv = *reinterpret_cast<const float4*>(ht + i);
            float4 fv = *reinterpret_cast<const float4*>(fn_row + i);
            acc += hv.x * fv.x + hv.y * fv.y + hv.z * fv.z + hv.w * fv.w;
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) s_mix[m] = acc * inv_rms;
    }
    __syncthreads();

    // 3. Sinkhorn-Knopp on lane 0 (hc = 4 -> 16 numbers)
    if (tid == 0) {
        const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        float* pr = pre_out + static_cast<size_t>(t) * hc;
        float* po = post_out + static_cast<size_t>(t) * hc;
        float* cb = comb_out + static_cast<size_t>(t) * hc * hc;

        for (int s = 0; s < hc; ++s) {
            float vp = s_mix[s] * sc0 + base[s];
            pr[s] = 1.0f / (1.0f + expf(-vp)) + hc_eps;
            float vo = s_mix[hc + s] * sc1 + base[hc + s];
            po[s] = 2.0f / (1.0f + expf(-vo));
        }
        float c[4][4];
        for (int r = 0; r < hc; ++r) {
            float mx = -1e30f;
            for (int k = 0; k < hc; ++k) {
                float v = s_mix[2 * hc + r * hc + k] * sc2 + base[2 * hc + r * hc + k];
                c[r][k] = v;
                mx = fmaxf(mx, v);
            }
            float sum = 0.0f;
            for (int k = 0; k < hc; ++k) {
                c[r][k] = expf(c[r][k] - mx);
                sum += c[r][k];
            }
            for (int k = 0; k < hc; ++k) {
                c[r][k] = c[r][k] / sum + hc_eps;
            }
        }
        // First col norm
        for (int k = 0; k < hc; ++k) {
            float csum = hc_eps;
            for (int r = 0; r < hc; ++r) csum += c[r][k];
            for (int r = 0; r < hc; ++r) c[r][k] /= csum;
        }
        for (int it = 0; it < sinkhorn_iters - 1; ++it) {
            for (int r = 0; r < hc; ++r) {
                float rsum = hc_eps;
                for (int k = 0; k < hc; ++k) rsum += c[r][k];
                for (int k = 0; k < hc; ++k) c[r][k] /= rsum;
            }
            for (int k = 0; k < hc; ++k) {
                float csum = hc_eps;
                for (int r = 0; r < hc; ++r) csum += c[r][k];
                for (int r = 0; r < hc; ++r) c[r][k] /= csum;
            }
        }
        for (int r = 0; r < hc; ++r) {
            for (int k = 0; k < hc; ++k) {
                cb[r * hc + k] = c[r][k];
            }
        }
    }
}

__global__ void k_dsv41_hc_mix_dots(
    const float* __restrict__ h,
    const float* __restrict__ fn,
    float rms_eps,
    int T, int hcdim,
    float* __restrict__ mix_buf // [T, 25]
) {
    const int m = blockIdx.x; // 0..23 = fn[m]@h, 24 = inv_rms
    const int t = blockIdx.y;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* ht = h + static_cast<size_t>(t) * hcdim;

    float acc = 0.0f;
    if (m == 24) {
        for (int i = tid * 4; i < hcdim; i += blockDim.x * 4) {
            float4 hv = *reinterpret_cast<const float4*>(ht + i);
            acc += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
    } else {
        const float* fn_row = fn + static_cast<size_t>(m) * hcdim;
        for (int i = tid * 4; i < hcdim; i += blockDim.x * 4) {
            float4 hv = *reinterpret_cast<const float4*>(ht + i);
            float4 fv = *reinterpret_cast<const float4*>(fn_row + i);
            acc += hv.x * fv.x + hv.y * fv.y + hv.z * fv.z + hv.w * fv.w;
        }
    }
    acc = warp_sum_f32(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        mix_buf[static_cast<size_t>(t) * 25 + m] =
            (m == 24) ? rsqrtf(tot / static_cast<float>(hcdim) + rms_eps) : tot;
    }
}

// Fast split-K T-tiled HC mix dots for T <= 8: reads fn[m, :] ONCE across all T tokens
// and saturates all 82 SMs with 25 * K_SPLIT (100 or 200) CTAs!
template <int MAX_T, int K_SPLIT>
__global__ __launch_bounds__(256)
void k_dsv41_hc_mix_dots_fast(
    const float* __restrict__ h,   // [T, hcdim]
    const float* __restrict__ fn,  // [24, hcdim]
    int T, int hcdim,
    float* __restrict__ partials   // [K_SPLIT, MAX_T, 25]
) {
    const int m = blockIdx.x;  // 0..24 (24 = rms norm sq sum)
    const int ks = blockIdx.y; // 0..K_SPLIT-1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int vec_n = hcdim >> 2; // hcdim / 4
    const int per_k = (vec_n + K_SPLIT - 1) / K_SPLIT;
    const int v0 = ks * per_k;
    const int v1 = min(vec_n, v0 + per_k);

    const float4* h4 = reinterpret_cast<const float4*>(h);
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    if (m == 24) {
        for (int i = v0 + tid; i < v1; i += 256) {
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const float4 hv = __ldg(h4 + static_cast<size_t>(t) * vec_n + i);
                    acc[t] += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                }
            }
        }
    } else {
        const float4* f4 = reinterpret_cast<const float4*>(fn + static_cast<size_t>(m) * hcdim);
        for (int i = v0 + tid; i < v1; i += 256) {
            const float4 fv = __ldg(f4 + i);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) {
                    const float4 hv = __ldg(h4 + static_cast<size_t>(t) * vec_n + i);
                    acc[t] += hv.x * fv.x + hv.y * fv.y + hv.z * fv.z + hv.w * fv.w;
                }
            }
        }
    }

    __shared__ float s_w[MAX_T][8];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float ws = warp_sum_f32(acc[t]);
            if (lane == 0) s_w[t][warp] = ws;
        }
    }
    __syncthreads();
    if (tid < T) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[tid][w];
        partials[(ks * MAX_T + tid) * 25 + m] = tot;
    }
}

// Warp-parallel 16-lane Sinkhorn (1 warp per token t, hc == 4): eliminates 640 serial FP32 divisions!
template <int MAX_T, int K_SPLIT>
__global__ __launch_bounds__(32)
void k_dsv41_hc_mix_sinkhorn_fast(
    const float* __restrict__ partials, // [K_SPLIT, MAX_T, 25]
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float rms_eps, float hc_eps, int sinkhorn_iters,
    int T, int hcdim,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= T) return;

    __shared__ float s_mix[25];
    if (lane < 25) {
        float tot = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < K_SPLIT; ++ks) tot += partials[(ks * MAX_T + t) * 25 + lane];
        s_mix[lane] = tot;
    }
    __syncwarp();

    const float inv_rms = rsqrtf(s_mix[24] / static_cast<float>(hcdim) + rms_eps);
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];

    if (lane < 4) {
        const float vp = (s_mix[lane] * inv_rms) * sc0 + base[lane];
        pre_out[static_cast<size_t>(t) * 4 + lane] = __frcp_rn(1.0f + expf(-vp)) + hc_eps;
    } else if (lane < 8) {
        const int s = lane - 4;
        const float vo = (s_mix[4 + s] * inv_rms) * sc1 + base[4 + s];
        post_out[static_cast<size_t>(t) * 4 + s] = 2.0f * __frcp_rn(1.0f + expf(-vo));
    }

    // Lanes 0..15 hold c[r][k] where r = lane >> 2, k = lane & 3
    const int r = lane >> 2;
    const int k = lane & 3;
    float v = 0.0f;
    if (lane < 16) {
        v = (s_mix[8 + lane] * inv_rms) * sc2 + base[8 + lane];
    }
    // Row softmax across lanes with same r (xor 1, xor 2)
    float rmx = v;
    rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 1));
    rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 2));
    v = (lane < 16) ? expf(v - rmx) : 0.0f;
    float rsum = v;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    if (lane < 16) v = v * __frcp_rn(rsum) + hc_eps;

    // Initial column norm (xor 4, xor 8)
    float csum = (lane < 16) ? v : 0.0f;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    if (lane < 16) v *= __frcp_rn(csum + hc_eps);

    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        float rs = (lane < 16) ? v : 0.0f;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        if (lane < 16) v *= __frcp_rn(rs + hc_eps);

        float cs = (lane < 16) ? v : 0.0f;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        if (lane < 16) v *= __frcp_rn(cs + hc_eps);
    }
    (void)r; (void)k;
    if (lane < 16) comb_out[static_cast<size_t>(t) * 16 + lane] = v;
}

// High-throughput float4 LDS.128 64x24 register-blocked FP32 HC mix dots (BT=64 tokens, 2x3 reg tile):
// Reads h[T, hcdim] ONCE and fn[24, hcdim] (1.96 MiB, L2-resident) with 24 FMAs per 5 LDS.128 instructions!
// Deterministic split-K writes to partials[(ks * T + t) * 25 + m] with zero atomics & zero memset.
__global__ __launch_bounds__(256)
void k_dsv41_hc_mix_dots_tiled(
    const float* __restrict__ h,        // [T, hcdim]
    const float* __restrict__ fn,       // [24, hcdim]
    int T, int hcdim, int k_split,
    float* __restrict__ partials        // [k_split, T, 25]
) {
    const int t0 = static_cast<int>(blockIdx.x) * 64;
    const int ks = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;        // 0..255
    const int tp = tid >> 3;            // 0..31 (token pair: 2*tp and 2*tp+1 -> 64 tokens!)
    const int mg = tid & 7;             // 0..7  (m triple: 3*mg + {0,1,2} -> 24 rows!)

    const int n_k32 = hcdim >> 5;       // hcdim / 32 (640 for 20480)
    const int kb0 = ((n_k32 * ks) / k_split) << 5;
    const int kb1 = ((n_k32 * (ks + 1)) / k_split) << 5;

    // Stride 9 float4s (36 floats = 144 B): 16B aligned for LDS.128 and odd stride -> 0 bank conflicts!
    __shared__ float4 s_h[64][9];
    __shared__ float4 s_fn[24][9];

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
    float sq0 = 0.0f, sq1 = 0.0f;

    const int hr0 = tid >> 3;           // 0..31
    const int hc4 = tid & 7;            // 0..7 (8 float4s = 32 floats)
    const int row0 = t0 + hr0;
    const int row1 = t0 + hr0 + 32;
    const bool v0 = (row0 < T);
    const bool v1 = (row1 < T);
    const int fr = tid >> 3;            // 0..31 (only 0..23 valid)
    const int fc4 = tid & 7;            // 0..7

    const float4* h4_0 = reinterpret_cast<const float4*>(h + static_cast<size_t>(v0 ? row0 : 0) * hcdim);
    const float4* h4_1 = reinterpret_cast<const float4*>(h + static_cast<size_t>(v1 ? row1 : 0) * hcdim);
    const float4* fn4  = (fr < 24) ? reinterpret_cast<const float4*>(fn + static_cast<size_t>(fr) * hcdim) : nullptr;

    for (int k = kb0; k < kb1; k += 32) {
        const int k4 = k >> 2;
        s_h[hr0][hc4]      = v0 ? __ldg(h4_0 + k4 + hc4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        s_h[hr0 + 32][hc4] = v1 ? __ldg(h4_1 + k4 + hc4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (fr < 24) {
            s_fn[fr][fc4] = __ldg(fn4 + k4 + fc4);
        }
        __syncthreads();

        const int m0 = mg * 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 hv0 = s_h[tp * 2 + 0][j];
            const float4 hv1 = s_h[tp * 2 + 1][j];
            const float4 fv0 = s_fn[m0 + 0][j];
            const float4 fv1 = s_fn[m0 + 1][j];
            const float4 fv2 = s_fn[m0 + 2][j];
            a00 = fmaf(hv0.x, fv0.x, fmaf(hv0.y, fv0.y, fmaf(hv0.z, fv0.z, fmaf(hv0.w, fv0.w, a00))));
            a01 = fmaf(hv0.x, fv1.x, fmaf(hv0.y, fv1.y, fmaf(hv0.z, fv1.z, fmaf(hv0.w, fv1.w, a01))));
            a02 = fmaf(hv0.x, fv2.x, fmaf(hv0.y, fv2.y, fmaf(hv0.z, fv2.z, fmaf(hv0.w, fv2.w, a02))));
            a10 = fmaf(hv1.x, fv0.x, fmaf(hv1.y, fv0.y, fmaf(hv1.z, fv0.z, fmaf(hv1.w, fv0.w, a10))));
            a11 = fmaf(hv1.x, fv1.x, fmaf(hv1.y, fv1.y, fmaf(hv1.z, fv1.z, fmaf(hv1.w, fv1.w, a11))));
            a12 = fmaf(hv1.x, fv2.x, fmaf(hv1.y, fv2.y, fmaf(hv1.z, fv2.z, fmaf(hv1.w, fv2.w, a12))));
            if (mg == 0) {
                sq0 = fmaf(hv0.x, hv0.x, fmaf(hv0.y, hv0.y, fmaf(hv0.z, hv0.z, fmaf(hv0.w, hv0.w, sq0))));
                sq1 = fmaf(hv1.x, hv1.x, fmaf(hv1.y, hv1.y, fmaf(hv1.z, hv1.z, fmaf(hv1.w, hv1.w, sq1))));
            }
        }
        __syncthreads();
    }

    const int m0 = mg * 3;
    const int ot0 = t0 + tp * 2;
    if (ot0 < T) {
        float* dst = partials + (static_cast<size_t>(ks) * T + ot0) * 25;
        dst[m0 + 0] = a00; dst[m0 + 1] = a01; dst[m0 + 2] = a02;
        if (mg == 0) dst[24] = sq0;
    }
    const int ot1 = ot0 + 1;
    if (ot1 < T) {
        float* dst = partials + (static_cast<size_t>(ks) * T + ot1) * 25;
        dst[m0 + 0] = a10; dst[m0 + 1] = a11; dst[m0 + 2] = a12;
        if (mg == 0) dst[24] = sq1;
    }
}

__global__ void k_dsv41_hc_mix_sinkhorn(
    const float* __restrict__ mix_buf,
    const float* __restrict__ scale,
    const float* __restrict__ base,
    float hc_eps, int sinkhorn_iters,
    int T, int hc,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int k_split = 1, int hcdim_sq = 0, float rms_eps = 0.0f
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    if (t >= T) return;
    __shared__ float s_mb[25];
    if (lane < 25) {
        float acc = 0.0f;
        for (int ks = 0; ks < k_split; ++ks) {
            acc += mix_buf[(static_cast<size_t>(ks) * T + t) * 25 + lane];
        }
        s_mb[lane] = acc;
    }
    __syncwarp();
    const float inv_rms = (hcdim_sq > 0) ? rsqrtf(s_mb[24] / static_cast<float>(hcdim_sq) + rms_eps) : s_mb[24];
    const float sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
    if (lane < 4) {
        const float vp = (s_mb[lane] * inv_rms) * sc0 + base[lane];
        pre_out[static_cast<size_t>(t) * 4 + lane] = __frcp_rn(1.0f + expf(-vp)) + hc_eps;
    } else if (lane < 8) {
        const int s = lane - 4;
        const float vo = (s_mb[4 + s] * inv_rms) * sc1 + base[4 + s];
        post_out[static_cast<size_t>(t) * 4 + s] = 2.0f * __frcp_rn(1.0f + expf(-vo));
    }
    float v = (lane < 16) ? ((s_mb[8 + lane] * inv_rms) * sc2 + base[8 + lane]) : 0.0f;
    float rmx = v;
    rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 1));
    rmx = fmaxf(rmx, __shfl_xor_sync(0xFFFFFFFFu, rmx, 2));
    v = (lane < 16) ? expf(v - rmx) : 0.0f;
    float rsum = v;
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
    rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
    if (lane < 16) v = v * __frcp_rn(rsum) + hc_eps;
    float csum = (lane < 16) ? v : 0.0f;
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
    csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
    if (lane < 16) v *= __frcp_rn(csum + hc_eps);
    for (int it = 0; it < sinkhorn_iters - 1; ++it) {
        float rs = (lane < 16) ? v : 0.0f;
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
        if (lane < 16) v *= __frcp_rn(rs + hc_eps);
        float cs = (lane < 16) ? v : 0.0f;
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
        if (lane < 16) v *= __frcp_rn(cs + hc_eps);
    }
    (void)hc;
    if (lane < 16) comb_out[static_cast<size_t>(t) * 16 + lane] = v;
}

void launch_dsv41_hc_mix_split(
    const float* d_h_f32, const float* d_fn_f32, const float* d_scale, const float* d_base,
    float rms_eps, float hc_eps, int sinkhorn_iters,
    int T, int H, int hc,
    float* d_pre, float* d_post, float* d_comb, cudaStream_t stream,
    float* d_mix_scratch
) {
    if (T <= 0) return;
    if (T <= 8 && hc == 4 && d_mix_scratch != nullptr && ((H * hc) & 3) == 0) {
        const int hcdim = H * hc;
        if (T == 1) {
            k_dsv41_hc_mix_dots_fast<1, 8><<<dim3(25, 8), 256, 0, stream>>>(d_h_f32, d_fn_f32, 1, hcdim, d_mix_scratch);
            k_dsv41_hc_mix_sinkhorn_fast<1, 8><<<1, 32, 0, stream>>>(d_mix_scratch, d_scale, d_base, rms_eps, hc_eps, sinkhorn_iters, 1, hcdim, d_pre, d_post, d_comb);
        } else if (T <= 4) {
            k_dsv41_hc_mix_dots_fast<4, 4><<<dim3(25, 4), 256, 0, stream>>>(d_h_f32, d_fn_f32, T, hcdim, d_mix_scratch);
            k_dsv41_hc_mix_sinkhorn_fast<4, 4><<<T, 32, 0, stream>>>(d_mix_scratch, d_scale, d_base, rms_eps, hc_eps, sinkhorn_iters, T, hcdim, d_pre, d_post, d_comb);
        } else {
            k_dsv41_hc_mix_dots_fast<8, 4><<<dim3(25, 4), 256, 0, stream>>>(d_h_f32, d_fn_f32, T, hcdim, d_mix_scratch);
            k_dsv41_hc_mix_sinkhorn_fast<8, 4><<<T, 32, 0, stream>>>(d_mix_scratch, d_scale, d_base, rms_eps, hc_eps, sinkhorn_iters, T, hcdim, d_pre, d_post, d_comb);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    static const bool allow_tiled_hc = !(std::getenv("NEFON_DSV41_HC_TILED") && std::getenv("NEFON_DSV41_HC_TILED")[0] == '0');
    if (allow_tiled_hc && hc == 4 && d_mix_scratch != nullptr && ((H * hc) & 31) == 0) {
        const int hcdim = H * hc;
        const int n_tblocks = (T + 63) / 64;
        // Saturate 82 SMs (target >= 328 CTAs -> 4 CTAs/SM); cap k_split so partials <= 8 MiB
        const int max_ks = std::max(1, std::min(64, (2 * 1024 * 1024) / std::max(1, T * 25)));
        const int k_split = std::clamp((328 + n_tblocks - 1) / n_tblocks, 1, max_ks);
        k_dsv41_hc_mix_dots_tiled<<<dim3(n_tblocks, k_split), 256, 0, stream>>>(
            d_h_f32, d_fn_f32, T, hcdim, k_split, d_mix_scratch);
        k_dsv41_hc_mix_sinkhorn<<<T, 32, 0, stream>>>(
            d_mix_scratch, d_scale, d_base, hc_eps, sinkhorn_iters, T, hc,
            d_pre, d_post, d_comb, k_split, hcdim, rms_eps);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    if (T <= 512 && hc == 4 && d_mix_scratch != nullptr) {
        k_dsv41_hc_mix_dots<<<dim3(25, T), 256, 0, stream>>>(
            d_h_f32, d_fn_f32, rms_eps, T, H * hc, d_mix_scratch);
        k_dsv41_hc_mix_sinkhorn<<<T, 32, 0, stream>>>(
            d_mix_scratch, d_scale, d_base, hc_eps, sinkhorn_iters, T, hc,
            d_pre, d_post, d_comb);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    k_dsv41_hc_mix_split<<<T, 256, 0, stream>>>(
        d_h_f32, d_fn_f32, d_scale, d_base, rms_eps, hc_eps, sinkhorn_iters,
        T, H * hc, hc, d_pre, d_post, d_comb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_hc_pre_rmsnorm(
    const float* __restrict__ h,
    const float* __restrict__ pre,
    const float* __restrict__ norm_w,
    float eps, int T, int H, int hc,
    float* __restrict__ x_f32,
    half* __restrict__ x_f16
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const float* pt = pre + static_cast<size_t>(t) * hc;
    const float p0 = (hc > 0) ? pt[0] : 0.0f;
    const float p1 = (hc > 1) ? pt[1] : 0.0f;
    const float p2 = (hc > 2) ? pt[2] : 0.0f;
    const float p3 = (hc > 3) ? pt[3] : 0.0f;
    const float* h0 = h + static_cast<size_t>(t) * hc * H;
    const float* h1 = h0 + H;
    const float* h2 = h1 + H;
    const float* h3 = h2 + H;

    __shared__ float s_x[5120];
    float sq = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float val = p0 * h0[i] + p1 * h1[i] + p2 * h2[i] + p3 * h3[i];
        s_x[i] = val;
        sq += val * val;
    }
    sq = warp_sum_f32(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    for (int i = tid; i < H; i += blockDim.x) {
        float y = s_x[i] * inv_rms * (norm_w ? norm_w[i] : 1.0f);
        if (x_f32) x_f32[static_cast<size_t>(t) * H + i] = y;
        if (x_f16) x_f16[static_cast<size_t>(t) * H + i] = __float2half(y);
    }
}

void launch_dsv41_hc_pre_rmsnorm(
    const float* d_h_f32, const float* d_pre, const float* d_norm_w, float eps,
    int T, int H, int hc, float* d_x_f32, half* d_x_f16, cudaStream_t stream
) {
    if (T <= 0) return;
    k_dsv41_hc_pre_rmsnorm<<<T, 256, 0, stream>>>(d_h_f32, d_pre, d_norm_w, eps, T, H, hc, d_x_f32, d_x_f16);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_hc_pre_comb_rmsnorm(
    const float* __restrict__ h,
    const float* __restrict__ pre,
    const float* __restrict__ comb,
    const float* __restrict__ norm_w,
    float eps, int T, int H, int hc,
    half* __restrict__ x_f16
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    const float* pt = pre  + static_cast<size_t>(t) * hc;
    const float* cb = comb + static_cast<size_t>(t) * hc * hc;
    float p[4] = {};
    for (int j = 0; j < hc && j < 4; ++j) {
        float acc = 0.0f;
        for (int s = 0; s < hc && s < 4; ++s) acc += pt[s] * cb[j * hc + s];
        p[j] = acc;
    }
    const float* h0 = h + static_cast<size_t>(t) * hc * H;
    const float* h1 = h0 + H;
    const float* h2 = h1 + H;
    const float* h3 = h2 + H;

    __shared__ float s_x[5120];
    float sq = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        float val = p[0] * h0[i] + ((hc > 1) ? p[1] * h1[i] : 0.0f)
                  + ((hc > 2) ? p[2] * h2[i] : 0.0f) + ((hc > 3) ? p[3] * h3[i] : 0.0f);
        s_x[i] = val;
        sq += val * val;
    }
    sq = warp_sum_f32(sq);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += s_w[w];
        s_w[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int i = tid; i < H; i += blockDim.x) {
        const float y = s_x[i] * inv_rms * (norm_w ? norm_w[i] : 1.0f);
        x_f16[static_cast<size_t>(t) * H + i] = __float2half(y);
    }
}

void launch_dsv41_hc_pre_comb_rmsnorm(
    const float* d_h_f32, const float* d_pre, const float* d_comb, const float* d_norm_w, float eps,
    int T, int H, int hc, half* d_x_f16, cudaStream_t stream
) {
    if (T <= 0 || !d_x_f16) return;
    k_dsv41_hc_pre_comb_rmsnorm<<<T, 256, 0, stream>>>(d_h_f32, d_pre, d_comb, d_norm_w, eps, T, H, hc, d_x_f16);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_hc_post(
    const float* __restrict__ y,
    const float* __restrict__ res,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    int T, int H, int hc,
    float* __restrict__ out
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;

    const float yv = y[static_cast<size_t>(t) * H + d];
    const float* po = post + static_cast<size_t>(t) * hc;
    const float* cb = comb + static_cast<size_t>(t) * hc * hc;
    const float* rt = res + static_cast<size_t>(t) * hc * H + d;
    float* ot = out + static_cast<size_t>(t) * hc * H + d;

    float r[4] = {};
    for (int j = 0; j < hc; ++j) r[j] = rt[static_cast<size_t>(j) * H];
    for (int s = 0; s < hc; ++s) {
        float acc = po[s] * yv;
        for (int j = 0; j < hc; ++j) acc += cb[j * hc + s] * r[j];
        ot[static_cast<size_t>(s) * H] = acc;
    }
}

void launch_dsv41_hc_post(
    const float* d_y_f32, const float* d_res_f32, const float* d_post, const float* d_comb,
    int T, int H, int hc, float* d_h_out_f32, cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid((H + 255) / 256, T);
    k_dsv41_hc_post<<<grid, 256, 0, stream>>>(d_y_f32, d_res_f32, d_post, d_comb, T, H, hc, d_h_out_f32);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 3. Engram F8 Dequant + Gate
// ============================================================================

__global__ void k_dsv41_engram_dequant(
    const uint8_t* __restrict__ codes,  // [T * 24 * 256]
    const uint8_t* __restrict__ scales, // [T * 24 * 8]
    half* __restrict__ out_f16,         // [T * 6144]
    int n_rows                          // T * 24
) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int col = threadIdx.x; // 0..255
    const int blk = col >> 5;    // 0..7
    const uint8_t c_u8 = codes[static_cast<size_t>(row) * 256 + col];
    const uint8_t e_u8 = scales[static_cast<size_t>(row) * 8 + blk];
    float f = 0.0f;
    // IEEE F8_E8M0FNU -> float (0xFF is NaN, otherwise 2^(e - 127))
    if (e_u8 != 0xFFu) {
        const uint32_t scale_bits = (e_u8 == 0u) ? 0x00400000u : (static_cast<uint32_t>(e_u8) << 23);
        float s = 0.0f;
        std::memcpy(&s, &scale_bits, sizeof(s));
        __nv_fp8_e4m3 fp8;
        fp8.__x = c_u8;
        f = static_cast<float>(fp8) * s;
        // Match ParallelEngramEmbedding BF16 truncation in ref.py
        f = __bfloat162float(__float2bfloat16(f));
    }
    out_f16[static_cast<size_t>(row) * 256 + col] = __float2half(f);
}

__global__ void k_dsv41_engram_gate_apply(
    float* __restrict__ h,               // [T, hc, H]
    const float* __restrict__ kv,        // [T, (hc+1)*H]
    const float* __restrict__ qk_prod,   // [hc, H]
    float eps, float inv_sqrt_d,
    int T, int H, int hc
) {
    const int t = blockIdx.y;
    const int s = blockIdx.x;
    if (t >= T || s >= hc) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    float* ht = h + (static_cast<size_t>(t) * hc + s) * H;
    const float* k_vec = kv + (static_cast<size_t>(t) * (hc + 1) + s) * H;
    const float* v_vec = kv + (static_cast<size_t>(t) * (hc + 1) + hc) * H;
    const float* w_vec = qk_prod + static_cast<size_t>(s) * H;

    float sh = 0.0f, sk = 0.0f, dot = 0.0f;
    for (int i = tid; i < H; i += blockDim.x) {
        const float hv = ht[i];
        const float kv_i = k_vec[i];
        sh += hv * hv;
        sk += kv_i * kv_i;
        dot += hv * w_vec[i] * kv_i;
    }
    sh = warp_sum_f32(sh);
    sk = warp_sum_f32(sk);
    dot = warp_sum_f32(dot);

    __shared__ float s_sh[8], s_sk[8], s_dot[8];
    if (lane == 0) {
        s_sh[warp] = sh;
        s_sk[warp] = sk;
        s_dot[warp] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        float tsh = 0.0f, tsk = 0.0f, tdot = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            tsh += s_sh[w]; tsk += s_sk[w]; tdot += s_dot[w];
        }
        const float rstd = rsqrtf(tsh / static_cast<float>(H) + eps) *
                           rsqrtf(tsk / static_cast<float>(H) + eps);
        const float dval = tdot * rstd * inv_sqrt_d;
        const float sg = copysignf(sqrtf(fmaxf(fabsf(dval), 1e-6f)), dval);
        s_sh[0] = 1.0f / (1.0f + expf(-sg));
    }
    __syncthreads();
    const float gate = s_sh[0];

    for (int i = tid; i < H; i += blockDim.x) {
        ht[i] += gate * v_vec[i];
    }
}

void launch_dsv41_engram_apply(
    cublasHandle_t cublas, const Dsv41EngramLayerWeights& ew,
    const uint8_t* d_codes, const uint8_t* d_scales,
    half* d_e_f16_scratch, float* d_kv_f32_scratch,
    float* d_h_f32, float eps, int T, int H, int hc, cudaStream_t stream
) {
    if (T <= 0 || !ew.present) return;
    k_dsv41_engram_dequant<<<T * 24, 256, 0, stream>>>(d_codes, d_scales, d_e_f16_scratch, T * 24);
    const float alpha = 1.0f, beta = 0.0f;
    // kv[T, 25600] = e[T, 6144] @ wkv[25600, 6144].T
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (hc + 1) * H, T, 6144,
        &alpha,
        ew.wkv, CUDA_R_16F, 6144,
        d_e_f16_scratch, CUDA_R_16F, 6144,
        &beta,
        d_kv_f32_scratch, CUDA_R_32F, (hc + 1) * H,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    dim3 ggrid(hc, T);
    k_dsv41_engram_gate_apply<<<ggrid, 256, 0, stream>>>(
        d_h_f32, d_kv_f32_scratch, ew.qk_prod, eps, 1.0f / std::sqrt(static_cast<float>(H)), T, H, hc);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 4. RoPE Table + Finish (Norm + RoPE + Exact FP8/FP4 Rounding)
// ============================================================================

__global__ void k_init_rope_table(
    float2* __restrict__ cos_sin, int max_seq, int half_d,
    int orig_seq, float base, float factor, float beta_fast, float beta_slow
) {
    const int pos = blockIdx.x;
    const int i = threadIdx.x;
    if (pos >= max_seq || i >= half_d) return;

    const int dim = half_d * 2;
    const double base_d = static_cast<double>(base);
    double freq = 1.0 / pow(base_d, static_cast<double>(2 * i) / static_cast<double>(dim));
    if (orig_seq > 0) {
        auto corr = [&](double rot) {
            return static_cast<double>(dim) * log(static_cast<double>(orig_seq) / (rot * 2.0 * 3.14159265358979323846))
                   / (2.0 * log(base_d));
        };
        const double low = fmax(floor(corr(static_cast<double>(beta_fast))), 0.0);
        const double high = fmin(ceil(corr(static_cast<double>(beta_slow))), static_cast<double>(half_d - 1));
        const double ramp = fmin(fmax((static_cast<double>(i) - low) / fmax(high - low, 1e-3), 0.0), 1.0);
        const double smooth = 1.0 - ramp;
        freq = (freq / static_cast<double>(factor)) * (1.0 - smooth) + freq * smooth;
    }
    reinterpret_cast<double*>(cos_sin)[i] = freq;
}

void launch_dsv41_init_rope_table(
    float2* d_cos_sin, int /*max_seq*/, int rd, int original_seq_len,
    float base_theta, float factor, float beta_fast, float beta_slow, cudaStream_t stream
) {
    // Store only rd/2 FP64 YaRN inverse frequencies (256 B for rd=64); k_dsv41_finish computes bit-exact sincos on-the-fly.
    k_init_rope_table<<<1, rd / 2, 0, stream>>>(
        d_cos_sin, 1, rd / 2, original_seq_len, base_theta, factor, beta_fast, beta_slow);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_finish(
    float* __restrict__ x,
    const float* __restrict__ w,
    float eps,
    int n_vecs, int len,
    int rd,
    const float2* __restrict__ cos_sin,
    const int32_t* __restrict__ d_pos_ids,
    int pos0, int vpp, int pos_step, bool inv_rope,
    int qmode,
    half* __restrict__ out_f16,
    uint8_t* __restrict__ out_fp4_codes,
    uint8_t* __restrict__ out_fp4_scales,
    const int32_t* __restrict__ page_table,
    int page_row0
) {
    const int v = blockIdx.x;
    if (v >= n_vecs) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    float* xv = x + static_cast<size_t>(v) * len;

    // Optional RMSNorm using shared buffer for len <= 1280 (our vectors are 128, 512, 1280, 4096)
    float inv_rms = 1.0f;
    if (w != nullptr) {
        float sq = 0.0f;
        for (int i = tid; i < len; i += blockDim.x) {
            float val = xv[i];
            sq += val * val;
        }
        sq = warp_sum_f32(sq);
        __shared__ float s_w[8];
        if (lane == 0) s_w[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int wi = 0; wi < n_warps; ++wi) tot += s_w[wi];
            s_w[0] = rsqrtf(tot / static_cast<float>(len) + eps);
        }
        __syncthreads();
        inv_rms = s_w[0];
        for (int i = tid; i < len; i += blockDim.x) {
            xv[i] = xv[i] * inv_rms * w[i];
        }
        __syncthreads();
    }

    // Optional RoPE on last rd dimensions (on-the-fly bit-exact FP64 YaRN sincos from rd/2 stored frequencies)
    if (rd > 0 && cos_sin != nullptr) {
        const int half_d = rd >> 1;
        const int idx_t = (v / vpp) * pos_step;
        const int pos = (d_pos_ids != nullptr) ? d_pos_ids[idx_t] : (pos0 + idx_t);
        const double* freqs = reinterpret_cast<const double*>(cos_sin);
        const double pos_d = static_cast<double>(pos);
        const int rope_off = len - rd;
        for (int i = tid; i < half_d; i += blockDim.x) {
            const float r = xv[rope_off + 2 * i];
            const float im = xv[rope_off + 2 * i + 1];
            double sn_d = 0.0, cs_d = 1.0;
            sincos(pos_d * freqs[i], &sn_d, &cs_d);
            const float cos_v = static_cast<float>(cs_d);
            const float sin_v = inv_rope ? -static_cast<float>(sn_d) : static_cast<float>(sn_d);
            xv[rope_off + 2 * i]     = r * cos_v - im * sin_v;
            xv[rope_off + 2 * i + 1] = r * sin_v + im * cos_v;
        }
        __syncthreads();
    }

    // Optional exact FP8/FP4 rounding
    if (qmode == static_cast<int>(Dsv41QuantMode::FP8_E4M3)) {
        // block=32 -> 1 warp per 32-element block
        for (int blk = warp; blk < (len >> 5); blk += n_warps) {
            const int idx = (blk << 5) + lane;
            const float val = xv[idx];
            const float amax = fmaxf(warp_max_f32(fabsf(val)), 1e-4f);
            const float s = exp2f(ceilf(log2f(amax / 448.0f)));
            const float clamped = fmaxf(-448.0f, fminf(448.0f, val / s));
            const __nv_fp8_e4m3 q8(clamped);
            xv[idx] = static_cast<float>(q8) * s;
        }
        __syncthreads();
    } else if (qmode == static_cast<int>(Dsv41QuantMode::FP4_E4M3)) {
        // block=16 -> 2 blocks per warp
        const size_t dst_v = page_table
            ? ((static_cast<size_t>(page_table[(page_row0 + v) >> 8]) << 8) | static_cast<size_t>((page_row0 + v) & 255))
            : static_cast<size_t>(v);
        uint8_t* cv = out_fp4_codes ? (out_fp4_codes + dst_v * (len >> 1)) : nullptr;
        uint8_t* sv = out_fp4_scales ? (out_fp4_scales + dst_v * (len >> 4)) : nullptr;
        for (int blk_pair = warp; blk_pair < (len >> 5); blk_pair += n_warps) {
            const int idx = (blk_pair << 5) + lane;
            const float val = xv[idx];
            float amax = fabsf(val);
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            amax = fmaxf(amax, 6.0f * exp2f(-9.0f));
            const __nv_fp8_e4m3 qs(amax / 6.0f);
            const float s = static_cast<float>(qs);
            const float clamped = fmaxf(-6.0f, fminf(6.0f, val / s));
            const uint8_t nib = fp4_e2m1_encode(clamped);
            xv[idx] = fp4_e2m1_decode(nib) * s;
            if (cv != nullptr) {
                const uint32_t nib_hi = __shfl_down_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1);
                if ((lane & 1) == 0) cv[idx >> 1] = static_cast<uint8_t>(nib | (nib_hi << 4));
            }
            if (sv != nullptr && (lane & 15) == 0) sv[idx >> 4] = qs.__x;
        }
        __syncthreads();
    } else if (qmode == static_cast<int>(Dsv41QuantMode::FP4_E8M0)) {
        // block=32 -> 1 warp per 32-element block
        const size_t dst_v = page_table
            ? ((static_cast<size_t>(page_table[(page_row0 + v) >> 8]) << 8) | static_cast<size_t>((page_row0 + v) & 255))
            : static_cast<size_t>(v);
        uint8_t* cv = out_fp4_codes ? (out_fp4_codes + dst_v * (len >> 1)) : nullptr;
        uint8_t* sv = out_fp4_scales ? (out_fp4_scales + dst_v * (len >> 5)) : nullptr;
        for (int blk = warp; blk < (len >> 5); blk += n_warps) {
            const int idx = (blk << 5) + lane;
            const float val = xv[idx];
            const float amax = fmaxf(warp_max_f32(fabsf(val)), 6.0f * exp2f(-126.0f));
            const int exp_i = min(127, max(-126, static_cast<int>(ceilf(log2f(amax / 6.0f)))));
            const float s = e8m0_to_f32(static_cast<uint8_t>(exp_i + 127));
            const float clamped = fmaxf(-6.0f, fminf(6.0f, val / s));
            const uint8_t nib = fp4_e2m1_encode(clamped);
            xv[idx] = fp4_e2m1_decode(nib) * s;
            if (cv != nullptr) {
                const uint32_t nib_hi = __shfl_down_sync(0xFFFFFFFFu, static_cast<uint32_t>(nib), 1);
                if ((lane & 1) == 0) cv[idx >> 1] = static_cast<uint8_t>(nib | (nib_hi << 4));
            }
            if (sv != nullptr && lane == 0) sv[blk] = static_cast<uint8_t>(exp_i + 127);
        }
        __syncthreads();
    }

    if (out_f16 != nullptr) {
        half* ov = out_f16 + static_cast<size_t>(v) * len;
        for (int i = tid; i < len; i += blockDim.x) {
            ov[i] = __float2half(xv[i]);
        }
    }
}

void launch_dsv41_finish_pos(
    float* d_x_f32, const float* d_norm_w, float eps, int n_vecs, int len,
    int rd, const float* d_cos_sin, const int32_t* d_pos_ids,
    int pos0, int vpp, int pos_step, bool inverse_rope,
    Dsv41QuantMode qmode, half* d_out_f16, cudaStream_t stream,
    uint8_t* d_out_fp4_codes, uint8_t* d_out_fp4_scales,
    const int32_t* d_page_table, int page_row0
) {
    if (n_vecs <= 0) return;
    k_dsv41_finish<<<n_vecs, 256, 0, stream>>>(
        d_x_f32, d_norm_w, eps, n_vecs, len, rd,
        reinterpret_cast<const float2*>(d_cos_sin), d_pos_ids, pos0, vpp, pos_step, inverse_rope,
        static_cast<int>(qmode), d_out_f16, d_out_fp4_codes, d_out_fp4_scales,
        d_page_table, page_row0);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsv41_finish(
    float* d_x_f32, const float* d_norm_w, float eps, int n_vecs, int len,
    int rd, const float* d_cos_sin, int pos0, int vpp, int pos_step, bool inverse_rope,
    Dsv41QuantMode qmode, half* d_out_f16, cudaStream_t stream
) {
    launch_dsv41_finish_pos(
        d_x_f32, d_norm_w, eps, n_vecs, len, rd, d_cos_sin, nullptr,
        pos0, vpp, pos_step, inverse_rope, qmode, d_out_f16, stream);
}

// ============================================================================
// 5. Compressor (Ratio 1 or Ratio 2)
// ============================================================================

__global__ void k_dsv41_compress_ratio2_pool(
    const float* __restrict__ kvc,  // [T_comp * 2, D]
    const float* __restrict__ sc,   // [T_comp * 2, D]
    float* __restrict__ out,        // [T_comp, D]
    int T_comp, int D
) {
    const int tc = blockIdx.x;
    if (tc >= T_comp) return;
    const size_t r0 = static_cast<size_t>(2 * tc) * D;
    const size_t r1 = r0 + D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float s0 = sc[r0 + d], s1 = sc[r1 + d];
        const float mx = fmaxf(s0, s1);
        const float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
        const float inv = 1.0f / (e0 + e1);
        out[static_cast<size_t>(tc) * D + d] = kvc[r0 + d] * (e0 * inv) + kvc[r1 + d] * (e1 * inv);
    }
}

void launch_dsv41_compress(
    cublasHandle_t cublas, const Dsv41CompressorWeights& cw,
    const half* d_x_f16, float* d_latent_f32,
    half* /*d_scratch_f16*/, float* d_scratch_f32,
    float eps, int T_comp, int H, int D, cudaStream_t stream
) {
    if (T_comp <= 0 || !cw.present) return;
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;
    if (cw.ratio == 1) {
        HF_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            D, T_comp, H, &alpha,
            cw.wkv, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
            &beta, d_latent_f32, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        const int T2 = T_comp * 2;
        float* kvc = d_scratch_f32;
        float* sc  = d_scratch_f32 + static_cast<size_t>(T2) * D;
        HF_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            D, T2, H, &alpha,
            cw.wkv, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
            &beta, kvc, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        HF_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            D, T2, H, &alpha,
            cw.wgate, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
            &beta, sc, CUDA_R_32F, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        k_dsv41_compress_ratio2_pool<<<T_comp, 256, 0, stream>>>(kvc, sc, d_latent_f32, T_comp, D);
    }
    launch_dsv41_finish(d_latent_f32, cw.norm, eps, T_comp, D, 0, nullptr, 0, 1, 1, false,
                        Dsv41QuantMode::NONE, nullptr, stream);
}

// ============================================================================
// 6. Native DSA Indexer + Block Candidates + Top-K Selection
// ============================================================================

__global__ void k_dsv41_indexer_score(
    const float* __restrict__ q,       // [t_blk, nh=32, hd=128]
    const float* __restrict__ w,       // [t_blk, nh=32]
    const float* __restrict__ ik,      // [clen, hd=128]
    const uint8_t* __restrict__ cand,  // nullable 1-bit-per-block [t_blk, cand_stride]
    int cand_stride, int cand_block_size,
    int t_base, int t_blk, int clen, int pos0, int ratio,
    int nh, int hd, float w_scale,
    float* __restrict__ score_out      // [t_blk, clen]
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int tb = blockIdx.y;
    if (tb >= t_blk || k >= clen) return;

    const int q_pos = pos0 + t_base + tb;
    const int q_len = (q_pos + 1) / ratio;
    if (k >= q_len) {
        score_out[static_cast<size_t>(tb) * clen + k] = -1e30f;
        return;
    }
    if (cand != nullptr) {
        const uint32_t* cwords = reinterpret_cast<const uint32_t*>(cand + static_cast<size_t>(tb) * cand_stride);
        const int blk = (cand_block_size == 8) ? (k >> 3) : (k / cand_block_size);
        if (((cwords[blk >> 5] >> (blk & 31)) & 1u) == 0u) {
            score_out[static_cast<size_t>(tb) * clen + k] = -1e30f;
            return;
        }
    }
    if (false) {
        score_out[static_cast<size_t>(tb) * clen + k] = -1e30f;
        return;
    }

    const float* ik_row = ik + static_cast<size_t>(k) * hd;
    const float* qt = q + static_cast<size_t>(tb) * nh * hd;
    const float* wt = w + static_cast<size_t>(tb) * nh;
    float sum = 0.0f;
    for (int h = 0; h < nh; ++h) {
        const float* qh = qt + static_cast<size_t>(h) * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; d += 4) {
            float4 q4 = *reinterpret_cast<const float4*>(qh + d);
            float4 k4 = *reinterpret_cast<const float4*>(ik_row + d);
            dot += q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        }
        sum += fmaxf(dot, 0.0f) * (wt[h] * w_scale);
    }
    score_out[static_cast<size_t>(tb) * clen + k] = sum;
}


// Bit-exact packed FP4_E8M0 indexer scorer using __dp4a on exact 2*q and 2*k integers.
// Reads 68 B/key instead of 512 B/key (7.53x less bandwidth); 1 CTA = 256 keys x 1 query.
__global__ void k_dsv41_indexer_score_fp4(
    const uint8_t* __restrict__ q_codes,   // [t_blk, 32, 64]
    const uint8_t* __restrict__ q_scales,  // [t_blk, 32, 4]
    const float* __restrict__ w,           // [t_blk, 32]
    const uint8_t* __restrict__ ik_codes,  // [clen, 64]
    const uint8_t* __restrict__ ik_scales, // [clen, 4]
    const uint8_t* __restrict__ cand,      // nullable 1-bit-per-block [t_blk, cand_stride]
    int cand_stride, int cand_block_size,
    int t_base, int t_blk, int clen, int pos0, int ratio,
    float w_scale,
    float* __restrict__ score_out,         // [t_blk, clen]
    const int32_t* __restrict__ page_table,
    int page_k0
) {
    const int tb = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;
    if (tb >= t_blk) return;

    __shared__ int32_t s_q[32][32];
    __shared__ float   s_qs[32][4];
    __shared__ float   s_w[32];

    const uint8_t* qc_t = q_codes  + static_cast<size_t>(tb) * 32 * 64;
    const uint8_t* qs_t = q_scales + static_cast<size_t>(tb) * 32 * 4;
    for (int idx = tid; idx < 1024; idx += 256) {
        const int h = idx >> 5;
        const int j = idx & 31;
        const uint32_t b0 = qc_t[h * 64 + j * 2 + 0];
        const uint32_t b1 = qc_t[h * 64 + j * 2 + 1];
        s_q[h][j] = fp4_2b_to_i8x4(b0, b1);
    }
    if (tid < 128) {
        s_qs[tid >> 2][tid & 3] = e8m0_to_f32(qs_t[tid]);
    }
    if (tid < 32) {
        s_w[tid] = w[static_cast<size_t>(tb) * 32 + tid] * w_scale * 0.25f;
    }
    __syncthreads();

    if (k >= clen) return;
    const int q_pos = pos0 + t_base + tb;
    const int q_len = (q_pos + 1) / ratio;
    if (k >= q_len) {
        score_out[static_cast<size_t>(tb) * clen + k] = -1e30f;
        return;
    }
    if (cand != nullptr) {
        const uint32_t* cwords = reinterpret_cast<const uint32_t*>(cand + static_cast<size_t>(tb) * cand_stride);
        const int blk = (cand_block_size == 8) ? (k >> 3) : (k / cand_block_size);
        if (((cwords[blk >> 5] >> (blk & 31)) & 1u) == 0u) {
            score_out[static_cast<size_t>(tb) * clen + k] = -1e30f;
            return;
        }
    }

    const int gk = page_k0 + k;
    const size_t pk = page_table
        ? ((static_cast<size_t>(page_table[gk >> 8]) << 8) | static_cast<size_t>(gk & 255))
        : static_cast<size_t>(k);
    const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(ik_codes + pk * 64);
    const uint32_t ks_u32 = *reinterpret_cast<const uint32_t*>(ik_scales + pk * 4);
    float k_sc[4];
    int32_t kv[4][8];
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        k_sc[blk] = e8m0_to_f32(static_cast<uint8_t>((ks_u32 >> (blk * 8)) & 0xFFu));
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t wd = kc_u32[blk * 4 + u];
            kv[blk][u * 2 + 0] = fp4_2b_to_i8x4(wd & 0xFFu, (wd >> 8) & 0xFFu);
            kv[blk][u * 2 + 1] = fp4_2b_to_i8x4((wd >> 16) & 0xFFu, (wd >> 24) & 0xFFu);
        }
    }

    float sum = 0.0f;
    for (int h = 0; h < 32; ++h) {
        float dot = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int32_t acc = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = dsv41_dp4a(s_q[h][blk * 8 + j], kv[blk][j], acc);
            }
            dot += static_cast<float>(acc) * (s_qs[h][blk] * k_sc[blk]);
        }
        sum += fmaxf(dot, 0.0f) * s_w[h];
    }
    score_out[static_cast<size_t>(tb) * clen + k] = sum;
}

// T-tiled bit-exact packed FP4_E8M0 indexer scorer: unpacks each key (68 B) ONCE and
// reuses it across up to T_TILE queries (T_TILE=4 uses 18.5 KiB smem, T_TILE=8 uses 37 KiB).
template <int T_TILE>
__global__ void k_dsv41_indexer_score_fp4_tiled(
    const uint8_t* __restrict__ q_codes,   // [t_blk, 32, 64]
    const uint8_t* __restrict__ q_scales,  // [t_blk, 32, 4]
    const float* __restrict__ w,           // [t_blk, 32]
    const uint8_t* __restrict__ ik_codes,  // [clen, 64]
    const uint8_t* __restrict__ ik_scales, // [clen, 4]
    const uint8_t* __restrict__ cand,      // nullable 1-bit-per-block [t_blk, cand_stride]
    int cand_stride, int cand_block_size,
    int t_base, int t_blk, int clen, int pos0, int ratio,
    float w_scale,
    float* __restrict__ score_out,         // [t_blk, clen]
    const int32_t* __restrict__ page_table,
    int page_k0
) {
    const int t0 = blockIdx.y * T_TILE;
    const int nt = min(T_TILE, t_blk - t0);
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;
    if (nt <= 0) return;

    __shared__ int32_t s_q[T_TILE][32][32];
    __shared__ float   s_qs[T_TILE][32][4];
    __shared__ float   s_w[T_TILE][32];

    const int total_q = nt * 1024;
    for (int idx = tid; idx < total_q; idx += 256) {
        const int ti = idx >> 10;
        const int rem = idx & 1023;
        const int h = rem >> 5;
        const int j = rem & 31;
        const uint8_t* qc_t = q_codes + static_cast<size_t>(t0 + ti) * 32 * 64;
        const uint32_t b0 = qc_t[h * 64 + j * 2 + 0];
        const uint32_t b1 = qc_t[h * 64 + j * 2 + 1];
        s_q[ti][h][j] = fp4_2b_to_i8x4(b0, b1);
    }
    const int total_qs = nt * 128;
    for (int idx = tid; idx < total_qs; idx += 256) {
        const int ti = idx >> 7;
        const int rem = idx & 127;
        s_qs[ti][rem >> 2][rem & 3] = e8m0_to_f32(q_scales[static_cast<size_t>(t0 + ti) * 128 + rem]);
    }
    const int total_w = nt * 32;
    for (int idx = tid; idx < total_w; idx += 256) {
        const int ti = idx >> 5;
        const int h = idx & 31;
        s_w[ti][h] = w[static_cast<size_t>(t0 + ti) * 32 + h] * w_scale * 0.25f;
    }
    __syncthreads();

    if (k >= clen) return;

    uint32_t active_mask = 0u;
    const int blk_id = (cand_block_size == 8) ? (k >> 3) : (k / cand_block_size);
    const int blk_word = blk_id >> 5;
    const uint32_t blk_bit = 1u << (blk_id & 31);
    #pragma unroll
    for (int ti = 0; ti < T_TILE; ++ti) {
        if (ti >= nt) break;
        const int q_pos = pos0 + t_base + t0 + ti;
        const int q_len = (q_pos + 1) / ratio;
        bool ok = (k < q_len);
        if (ok && cand != nullptr) {
            const uint32_t* cwords = reinterpret_cast<const uint32_t*>(cand + static_cast<size_t>(t0 + ti) * cand_stride);
            ok = ((cwords[blk_word] & blk_bit) != 0u);
        }
        if (ok) active_mask |= (1u << ti);
        else score_out[static_cast<size_t>(t0 + ti) * clen + k] = -1e30f;
    }
    if (active_mask == 0u) return;

    const int gk = page_k0 + k;
    const size_t pk = page_table
        ? ((static_cast<size_t>(page_table[gk >> 8]) << 8) | static_cast<size_t>(gk & 255))
        : static_cast<size_t>(k);
    const uint32_t* kc_u32 = reinterpret_cast<const uint32_t*>(ik_codes + pk * 64);
    const uint32_t ks_u32 = *reinterpret_cast<const uint32_t*>(ik_scales + pk * 4);
    float k_sc[4];
    int32_t kv[4][8];
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        k_sc[blk] = e8m0_to_f32(static_cast<uint8_t>((ks_u32 >> (blk * 8)) & 0xFFu));
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t wd = kc_u32[blk * 4 + u];
            kv[blk][u * 2 + 0] = fp4_2b_to_i8x4(wd & 0xFFu, (wd >> 8) & 0xFFu);
            kv[blk][u * 2 + 1] = fp4_2b_to_i8x4((wd >> 16) & 0xFFu, (wd >> 24) & 0xFFu);
        }
    }

    #pragma unroll
    for (int ti = 0; ti < T_TILE; ++ti) {
        if (ti >= nt) break;
        if ((active_mask & (1u << ti)) == 0u) continue;
        float sum = 0.0f;
        for (int h = 0; h < 32; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int32_t acc = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = dsv41_dp4a(s_q[ti][h][blk * 8 + j], kv[blk][j], acc);
                }
                dot += static_cast<float>(acc) * (s_qs[ti][h][blk] * k_sc[blk]);
            }
            sum += fmaxf(dot, 0.0f) * s_w[ti][h];
        }
        score_out[static_cast<size_t>(t0 + ti) * clen + k] = sum;
    }
}

void launch_dsv41_indexer_score_fp4_raw(
    const uint8_t* d_q_codes, const uint8_t* d_q_scales, const float* d_w,
    const uint8_t* d_ik_codes, const uint8_t* d_ik_scales,
    const uint8_t* d_cand_mask, int cand_stride, int cand_block_size,
    int t_base, int tb, int clen, int pos0, int ratio,
    int /*nh*/, int /*hd*/, float w_scale,
    float* d_scores_out, cudaStream_t stream,
    const int32_t* d_page_table, int page_k0
) {
    if (tb <= 0 || clen <= 0) return;
    const char* nt_env = std::getenv("NEFON_DSV41_INDEXER_NO_TILE");
    const bool allow_tile = !(nt_env && nt_env[0] == '1');
    const int gx = (clen + 255) / 256;
    if (allow_tile && tb >= 5) {
        const char* t4_env = std::getenv("NEFON_DSV41_INDEXER_TILE4");
        if (t4_env && t4_env[0] == '1') {
            k_dsv41_indexer_score_fp4_tiled<4><<<dim3(gx, (tb + 3) / 4), 256, 0, stream>>>(
                d_q_codes, d_q_scales, d_w, d_ik_codes, d_ik_scales,
                d_cand_mask, cand_stride, cand_block_size,
                t_base, tb, clen, pos0, ratio, w_scale, d_scores_out, d_page_table, page_k0);
        } else {
            k_dsv41_indexer_score_fp4_tiled<8><<<dim3(gx, (tb + 7) / 8), 256, 0, stream>>>(
                d_q_codes, d_q_scales, d_w, d_ik_codes, d_ik_scales,
                d_cand_mask, cand_stride, cand_block_size,
                t_base, tb, clen, pos0, ratio, w_scale, d_scores_out, d_page_table, page_k0);
        }
    } else if (allow_tile && tb >= 2) {
        k_dsv41_indexer_score_fp4_tiled<4><<<dim3(gx, (tb + 3) / 4), 256, 0, stream>>>(
            d_q_codes, d_q_scales, d_w, d_ik_codes, d_ik_scales,
            d_cand_mask, cand_stride, cand_block_size,
            t_base, tb, clen, pos0, ratio, w_scale, d_scores_out, d_page_table, page_k0);
    } else {
        k_dsv41_indexer_score_fp4<<<dim3(gx, tb), 256, 0, stream>>>(
            d_q_codes, d_q_scales, d_w, d_ik_codes, d_ik_scales,
            d_cand_mask, cand_stride, cand_block_size,
            t_base, tb, clen, pos0, ratio, w_scale, d_scores_out, d_page_table, page_k0);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_cand_and_topk(
    float* __restrict__ scores,    // [t_blk, clen] (clamped/modified in-place for block topk / token topk)
    int t_base, int t_blk, int clen, int pos0, int ratio,
    int index_topk,
    bool compute_cand, int cand_topk_blocks, int cand_block_size,
    uint8_t* __restrict__ cand_out, int cand_stride,
    int32_t* __restrict__ topk_idx
) {
    // 1 CTA per query tb: 256 threads cooperatively select top-K (when clen > index_topk)
    const int tb = blockIdx.x;
    if (tb >= t_blk) return;
    const int tid = threadIdx.x;
    const int q_pos = pos0 + t_base + tb;
    const int q_len = (q_pos + 1) / ratio;
    float* srow = scores + static_cast<size_t>(tb) * clen;

    if (compute_cand && cand_out != nullptr) {
        const int nb = (clen + cand_block_size - 1) / cand_block_size;
        const int last_blk = (q_len > 0) ? ((q_len - 1) / cand_block_size) : -1;
        uint32_t* crow_u32 = reinterpret_cast<uint32_t*>(cand_out + static_cast<size_t>(tb) * cand_stride);
        const int n_words = (nb + 31) >> 5;
        for (int w = tid; w < n_words; w += blockDim.x) crow_u32[w] = 0u;
        __syncthreads();
        if (nb <= cand_topk_blocks) {
            const int n_valid_b = (q_len + cand_block_size - 1) / cand_block_size;
            const int full_words = n_valid_b >> 5;
            for (int w = tid; w < full_words; w += blockDim.x) crow_u32[w] = 0xFFFFFFFFu;
            if (tid == 0 && (n_valid_b & 31) != 0) {
                crow_u32[full_words] = (1u << (n_valid_b & 31)) - 1u;
            }
        } else {
            float* bmax = scores + static_cast<size_t>(t_blk) * clen + static_cast<size_t>(tb) * nb;
            for (int b = tid; b < nb; b += blockDim.x) {
                float mx = -1e30f;
                const int k0 = b * cand_block_size;
                const int k1 = min(clen, k0 + cand_block_size);
                for (int k = k0; k < k1; ++k) mx = fmaxf(mx, srow[k]);
                if (b == last_blk) mx = 1e30f;
                bmax[b] = mx;
            }
            __syncthreads();
            __shared__ float c_val[256];
            __shared__ int   c_idx[256];
            for (int sel = 0; sel < cand_topk_blocks; ++sel) {
                float lv = -1e30f;
                int li = -1;
                for (int b = tid; b < nb; b += blockDim.x) {
                    float v = bmax[b];
                    if (v > lv) { lv = v; li = b; }
                }
                c_val[tid] = lv;
                c_idx[tid] = li;
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) {
                    if (tid < s) {
                        if (c_val[tid + s] > c_val[tid]) {
                            c_val[tid] = c_val[tid + s];
                            c_idx[tid] = c_idx[tid + s];
                        }
                    }
                    __syncthreads();
                }
                const int best_b = c_idx[0];
                if (best_b < 0 || c_val[0] <= -1e29f) break;
                if (tid == 0) {
                    bmax[best_b] = -1e30f;
                    crow_u32[best_b >> 5] |= (1u << (best_b & 31));
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }

    int32_t* out = topk_idx + static_cast<size_t>(tb) * index_topk;
    if (clen <= index_topk) {
        // Every valid compressed key fits inside index_topk -> zero sort needed!
        for (int i = tid; i < index_topk; i += blockDim.x) {
            out[i] = (i < q_len) ? i : -1;
        }
        return;
    }

    // Exact parallel top-K (512 from clen): 256 threads pick global argmax in smem or radix
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    for (int sel = 0; sel < index_topk; ++sel) {
        float lv = -1e30f;
        int li = -1;
        for (int k = tid; k < q_len; k += blockDim.x) {
            float v = srow[k];
            if (v > lv) { lv = v; li = k; }
        }
        s_val[tid] = lv;
        s_idx[tid] = li;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_val[tid + s] > s_val[tid] ||
                    (s_val[tid + s] == s_val[tid] && s_idx[tid + s] >= 0 && s_idx[tid + s] < s_idx[tid])) {
                    s_val[tid] = s_val[tid + s];
                    s_idx[tid] = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int best_k = s_idx[0];
            if (best_k >= 0 && s_val[0] > -1e29f) {
                out[sel] = best_k;
                srow[best_k] = -1e30f;
            } else {
                out[sel] = -1;
            }
        }
        __syncthreads();
    }
}


// ============================================================================
// 6b. Multi-CTA Exact Radix-Histogram Top-K (O(N) 4-pass MSB, deterministic tie-break)
// ============================================================================
static constexpr int kRadixGrid = 64;
static constexpr int kRadixScratchStride = 512; // 256 hist + 8 state + 64 eq_blk + 64 eq_off

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void k_dsv41_radix_init(
    uint32_t* __restrict__ scratch, int32_t* __restrict__ out_idx,
    int tb, int K
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= tb) return;
    uint32_t* sc = scratch + static_cast<size_t>(r) * kRadixScratchStride;
    for (int i = tid; i < kRadixScratchStride; i += 256) sc[i] = 0u;
    if (tid == 0) sc[256 + 1] = static_cast<uint32_t>(K); // rem_k
    if (out_idx != nullptr) {
        int32_t* o = out_idx + static_cast<size_t>(r) * K;
        for (int i = tid; i < K; i += 256) o[i] = -1;
    }
}

__global__ void k_dsv41_radix_hist(
    const float* __restrict__ scores, int n_elems,
    uint32_t* __restrict__ scratch, int tb, int shift, uint32_t mask
) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= tb) return;
    __shared__ uint32_t sh[256];
    sh[tid] = 0u;
    __syncthreads();

    uint32_t* sc = scratch + static_cast<size_t>(r) * kRadixScratchStride;
    const uint32_t pref = sc[256 + 0];
    const int chunk = (n_elems + kRadixGrid - 1) / kRadixGrid;
    const int c0 = g * chunk;
    const int c1 = min(n_elems, c0 + chunk);
    const float* row = scores + static_cast<size_t>(r) * n_elems;
    for (int i = c0 + tid; i < c1; i += 256) {
        const uint32_t u = float_to_ordered_u32(row[i]);
        if ((u & mask) == pref) {
            atomicAdd(&sh[(u >> shift) & 255u], 1u);
        }
    }
    __syncthreads();
    if (sh[tid] != 0u) atomicAdd(&sc[tid], sh[tid]);
}

__global__ void k_dsv41_radix_pick(uint32_t* __restrict__ scratch, int tb, int shift) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    if (r >= tb) return;
    __shared__ uint32_t sh[256];
    uint32_t* sc = scratch + static_cast<size_t>(r) * kRadixScratchStride;
    sh[tid] = sc[tid];
    sc[tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = sc[256 + 1];
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = sh[b];
            if (rem <= c) {
                sc[256 + 0] |= (static_cast<uint32_t>(b) << shift);
                sc[256 + 1] = rem;
                break;
            }
            rem -= c;
        }
    }
}

template <bool kWriteMask>
__global__ void k_dsv41_radix_gather_gt(
    const float* __restrict__ scores, int n_elems,
    uint32_t* __restrict__ scratch, int tb, int K,
    uint32_t min_valid_u,
    int32_t* __restrict__ out_idx,
    uint8_t* __restrict__ cand_out, int cand_stride
) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= tb) return;
    __shared__ uint32_t s_eq;
    if (tid == 0) s_eq = 0u;
    __syncthreads();

    uint32_t* sc = scratch + static_cast<size_t>(r) * kRadixScratchStride;
    const uint32_t thresh = sc[256 + 0];
    const int chunk = (n_elems + kRadixGrid - 1) / kRadixGrid;
    const int c0 = g * chunk;
    const int c1 = min(n_elems, c0 + chunk);
    const float* row = scores + static_cast<size_t>(r) * n_elems;
    uint32_t* crow = kWriteMask ? reinterpret_cast<uint32_t*>(cand_out + static_cast<size_t>(r) * cand_stride) : nullptr;
    int32_t* oidx = kWriteMask ? nullptr : (out_idx + static_cast<size_t>(r) * K);

    for (int i = c0 + tid; i < c1; i += 256) {
        const uint32_t u = float_to_ordered_u32(row[i]);
        if (u > min_valid_u) {
            if (u > thresh) {
                const uint32_t pos = atomicAdd(&sc[256 + 2], 1u);
                if (kWriteMask) {
                    atomicOr(&crow[i >> 5], 1u << (i & 31));
                } else if (pos < static_cast<uint32_t>(K)) {
                    oidx[pos] = i;
                }
            } else if (u == thresh) {
                atomicAdd(&s_eq, 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0) sc[264 + g] = s_eq;
}

__global__ void k_dsv41_radix_scan_eq(uint32_t* __restrict__ scratch, int tb, int K, uint32_t min_valid_u) {
    const int r = blockIdx.x;
    if (r >= tb || threadIdx.x != 0) return;
    uint32_t* sc = scratch + static_cast<size_t>(r) * kRadixScratchStride;
    const uint32_t thresh = sc[256 + 0];
    const uint32_t gt_cnt = sc[256 + 2];
    const uint32_t need = (thresh > min_valid_u && gt_cnt < static_cast<uint32_t>(K))
                          ? (static_cast<uint32_t>(K) - gt_cnt) : 0u;
    sc[256 + 3] = need;
    uint32_t acc = 0u;
    for (int g = 0; g < kRadixGrid; ++g) {
        sc[328 + g] = acc;
        acc += sc[264 + g];
    }
}

template <bool kWriteMask>
__global__ void k_dsv41_radix_gather_eq(
    const float* __restrict__ scores, int n_elems,
    uint32_t* __restrict__ scratch, int tb, int K,
    int32_t* __restrict__ out_idx,
    uint8_t* __restrict__ cand_out, int cand_stride
) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= tb) return;
    uint32_t* sc = scratch + static_cast<size_t>(r) * kRadixScratchStride;
    const uint32_t eq_need = sc[256 + 3];
    const uint32_t base_taken = sc[328 + g];
    const uint32_t blk_cnt = sc[264 + g];
    if (base_taken >= eq_need || blk_cnt == 0u) return;

    const uint32_t want_here = min(blk_cnt, eq_need - base_taken);
    const uint32_t thresh = sc[256 + 0];
    const uint32_t gt_cnt = sc[256 + 2];
    const int chunk = (n_elems + kRadixGrid - 1) / kRadixGrid;
    const int c0 = g * chunk;
    const int c1 = min(n_elems, c0 + chunk);
    const float* row = scores + static_cast<size_t>(r) * n_elems;
    uint32_t* crow = kWriteMask ? reinterpret_cast<uint32_t*>(cand_out + static_cast<size_t>(r) * cand_stride) : nullptr;
    int32_t* oidx = kWriteMask ? nullptr : (out_idx + static_cast<size_t>(r) * K);

    __shared__ uint32_t s_wcnt[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t emitted = 0u;
    for (int base = c0; base < c1 && emitted < want_here; base += 256) {
        const int i = base + tid;
        const bool hit = (i < c1) && (float_to_ordered_u32(row[i]) == thresh);
        const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, hit);
        if (lane == 0) s_wcnt[warp] = __popc(bmask);
        __syncthreads();
        uint32_t woff = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) woff += s_wcnt[w];
        if (hit) {
            const uint32_t rank = emitted + woff + static_cast<uint32_t>(__popc(bmask & ((1u << lane) - 1u)));
            if (rank < want_here) {
                if (kWriteMask) atomicOr(&crow[i >> 5], 1u << (i & 31));
                else oidx[gt_cnt + base_taken + rank] = i;
            }
        }
        uint32_t tot_tile = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_tile += s_wcnt[w];
        emitted += tot_tile;
        __syncthreads();
    }
}

__global__ void k_dsv41_compute_bmax(
    const float* __restrict__ scores, float* __restrict__ bmax,
    int t_base, int tb, int clen, int nb, int pos0, int ratio, int cand_block_size
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= tb || b >= nb) return;
    const int q_pos = pos0 + t_base + r;
    const int q_len = (q_pos + 1) / ratio;
    const int last_blk = (q_len > 0) ? ((q_len - 1) / cand_block_size) : -1;
    if (b == last_blk) {
        bmax[static_cast<size_t>(r) * nb + b] = 1e30f;
        return;
    }
    const float* row = scores + static_cast<size_t>(r) * clen;
    const int k0 = b * cand_block_size;
    const int k1 = min(clen, k0 + cand_block_size);
    float mx = -1e30f;
    for (int k = k0; k < k1; ++k) mx = fmaxf(mx, row[k]);
    bmax[static_cast<size_t>(r) * nb + b] = mx;
}

__global__ void k_dsv41_fill_all_cand(
    uint8_t* __restrict__ cand_out, int cand_stride,
    int t_base, int tb, int nb, int pos0, int ratio, int cand_block_size
) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const int n_words = (nb + 31) >> 5;
    if (r >= tb || w >= n_words) return;
    const int q_pos = pos0 + t_base + r;
    const int q_len = (q_pos + 1) / ratio;
    const int n_valid_b = (q_len + cand_block_size - 1) / cand_block_size;
    const int full_words = n_valid_b >> 5;
    uint32_t* crow = reinterpret_cast<uint32_t*>(cand_out + static_cast<size_t>(r) * cand_stride);
    if (w < full_words) crow[w] = 0xFFFFFFFFu;
    else if (w == full_words && (n_valid_b & 31) != 0) crow[w] = (1u << (n_valid_b & 31)) - 1u;
    else crow[w] = 0u;
}

__global__ void k_dsv41_zero_cand(uint8_t* __restrict__ cand_out, int cand_stride, int tb, int nb) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const int n_words = (nb + 31) >> 5;
    if (r >= tb || w >= n_words) return;
    reinterpret_cast<uint32_t*>(cand_out + static_cast<size_t>(r) * cand_stride)[w] = 0u;
}

__global__ void k_dsv41_fill_all_topk(
    int32_t* __restrict__ out_idx, int t_base, int tb, int clen, int pos0, int ratio, int index_topk
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= tb || i >= index_topk) return;
    const int q_pos = pos0 + t_base + r;
    const int q_len = min(clen, (q_pos + 1) / ratio);
    out_idx[static_cast<size_t>(r) * index_topk + i] = (i < q_len) ? i : -1;
}

template <bool kWriteMask>
static void run_radix_select(
    const float* d_vals, int n_elems, int tb, int K,
    uint32_t* d_scratch, int32_t* d_out_idx, uint8_t* d_cand_out, int cand_stride,
    cudaStream_t stream
) {
    const float mv_f = -1e29f;
    uint32_t mv_u = 0;
    std::memcpy(&mv_u, &mv_f, sizeof(mv_u));
    const uint32_t min_valid_u = (mv_u & 0x80000000u) ? ~mv_u : (mv_u | 0x80000000u);

    k_dsv41_radix_init<<<tb, 256, 0, stream>>>(d_scratch, kWriteMask ? nullptr : d_out_idx, tb, K);
    dim3 hgrid(kRadixGrid, tb);
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        k_dsv41_radix_hist<<<hgrid, 256, 0, stream>>>(d_vals, n_elems, d_scratch, tb, shift, mask);
        k_dsv41_radix_pick<<<tb, 256, 0, stream>>>(d_scratch, tb, shift);
    }
    k_dsv41_radix_gather_gt<kWriteMask><<<hgrid, 256, 0, stream>>>(
        d_vals, n_elems, d_scratch, tb, K, min_valid_u, d_out_idx, d_cand_out, cand_stride);
    k_dsv41_radix_scan_eq<<<tb, 1, 0, stream>>>(d_scratch, tb, K, min_valid_u);
    k_dsv41_radix_gather_eq<kWriteMask><<<hgrid, 256, 0, stream>>>(
        d_vals, n_elems, d_scratch, tb, K, d_out_idx, d_cand_out, cand_stride);
}

void launch_dsv41_cand_and_topk_radix(
    const float* d_scores, int t_base, int tb, int clen, int pos0, int ratio,
    int index_topk, bool compute_cand, int cand_topk_blocks, int cand_block_size,
    uint8_t* d_cand_mask, int cand_stride, int32_t* d_topk_idx,
    float* d_bmax_f32, uint32_t* d_radix_scratch, cudaStream_t stream
) {
    if (tb <= 0) return;
    if (compute_cand && d_cand_mask != nullptr) {
        const int nb = (clen + cand_block_size - 1) / cand_block_size;
        const int n_words = (nb + 31) >> 5;
        if (nb <= cand_topk_blocks) {
            k_dsv41_fill_all_cand<<<dim3((n_words + 255) / 256, tb), 256, 0, stream>>>(
                d_cand_mask, cand_stride, t_base, tb, nb, pos0, ratio, cand_block_size);
        } else {
            k_dsv41_zero_cand<<<dim3((n_words + 255) / 256, tb), 256, 0, stream>>>(
                d_cand_mask, cand_stride, tb, nb);
            k_dsv41_compute_bmax<<<dim3((nb + 255) / 256, tb), 256, 0, stream>>>(
                d_scores, d_bmax_f32, t_base, tb, clen, nb, pos0, ratio, cand_block_size);
            run_radix_select<true>(d_bmax_f32, nb, tb, cand_topk_blocks,
                                   d_radix_scratch, nullptr, d_cand_mask, cand_stride, stream);
        }
    }
    if (d_topk_idx != nullptr) {
        if (clen <= index_topk) {
            k_dsv41_fill_all_topk<<<dim3((index_topk + 255) / 256, tb), 256, 0, stream>>>(
                d_topk_idx, t_base, tb, clen, pos0, ratio, index_topk);
        } else {
            run_radix_select<false>(d_scores, clen, tb, index_topk,
                                    d_radix_scratch, d_topk_idx, nullptr, 0, stream);
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Quest block-64 / superblock-256 exact interval-arithmetic upper-bound filter
// (Regime 3: 64K-256K block-64; Regime 4: 256K-512K+ 2-level block-256 -> block-64)
// ============================================================================
template <int BLK>
__global__ void k_dsv41_update_quest_minmax_fp4(
    const uint8_t* __restrict__ ik_codes,  // [new_total_clen, 64] or paged pool
    const uint8_t* __restrict__ ik_scales, // [new_total_clen, 4]  or paged pool
    int b0, int new_total_clen,
    half* __restrict__ bmin,               // [nb, 128] or paged pool
    half* __restrict__ bmax,               // [nb, 128] or paged pool
    const int32_t* __restrict__ page_table
) {
    const int b = b0 + blockIdx.x;
    const int d = threadIdx.x; // 0..127
    const int k0 = b * BLK;
    const int k1 = min(new_total_clen, k0 + BLK);
    if (k0 >= k1 || d >= 128) return;
    const int byte_idx = d >> 1;
    const int shift = (d & 1) << 2;
    const int sc_blk = d >> 5;
    const int p = page_table ? page_table[k0 >> 8] : -1;
    const size_t pk0 = page_table ? ((static_cast<size_t>(p) << 8) | static_cast<size_t>(k0 & 255)) : static_cast<size_t>(k0);
    const int cnt = k1 - k0;
    float mn = 1e30f;
    float mx = -1e30f;
    for (int i = 0; i < cnt; ++i) {
        const size_t pk = pk0 + static_cast<size_t>(i);
        const uint8_t nib = (ik_codes[pk * 64 + byte_idx] >> shift) & 0x0Fu;
        const float s = e8m0_to_f32(ik_scales[pk * 4 + sc_blk]);
        const float v = fp4_e2m1_decode(nib) * s;
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const size_t pb = page_table
        ? ((BLK == 64) ? ((static_cast<size_t>(p) << 2) | static_cast<size_t>(b & 3)) : static_cast<size_t>(p))
        : static_cast<size_t>(b);
    bmin[pb * 128 + d] = __float2half_rd(mn);
    bmax[pb * 128 + d] = __float2half_ru(mx);
}

void launch_dsv41_update_quest_minmax(
    const uint8_t* d_ik_codes, const uint8_t* d_ik_scales,
    int old_clen, int new_total_clen,
    half* d_bmin, half* d_bmax,
    half* d_b256_min, half* d_b256_max,
    cudaStream_t stream,
    const int32_t* d_page_table
) {
    if (!d_ik_codes || !d_ik_scales || !d_bmin || !d_bmax || new_total_clen <= old_clen) return;
    const int b0 = old_clen / 64;
    const int b1 = (new_total_clen - 1) / 64;
    k_dsv41_update_quest_minmax_fp4<64><<<b1 - b0 + 1, 128, 0, stream>>>(
        d_ik_codes, d_ik_scales, b0, new_total_clen, d_bmin, d_bmax, d_page_table);
    if (d_b256_min && d_b256_max) {
        const int s0 = old_clen / 256;
        const int s1 = (new_total_clen - 1) / 256;
        k_dsv41_update_quest_minmax_fp4<256><<<s1 - s0 + 1, 128, 0, stream>>>(
            d_ik_codes, d_ik_scales, s0, new_total_clen, d_b256_min, d_b256_max, d_page_table);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_quest_upper_bound(
    const float* __restrict__ q,          // [tb, 32, 128] FP4-dequantized RoPE'd query
    const float* __restrict__ w,          // [tb, 32]
    const half* __restrict__ bmin,        // [nb, 128]
    const half* __restrict__ bmax,        // [nb, 128]
    const uint8_t* __restrict__ parent_m, // nullable 1-bit mask over superblocks (b >> 2)
    int parent_stride,
    int t_base, int tb, int nb, int blk_size, int pos0, int ratio,
    float w_scale,
    float* __restrict__ ub_out,           // [tb, nb]
    const int32_t* __restrict__ page_table,
    int page_k0
) {
    const int ti = blockIdx.y;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int tid = threadIdx.x;
    if (ti >= tb) return;

    __shared__ float s_q[32][128]; // 16 KiB
    __shared__ float s_w[32];      // 128 B
    const float* qt = q + static_cast<size_t>(ti) * 32 * 128;
    for (int i = tid; i < 32 * 128; i += blockDim.x) {
        s_q[i >> 7][i & 127] = qt[i];
    }
    if (tid < 32) {
        s_w[tid] = w[static_cast<size_t>(ti) * 32 + tid] * w_scale;
    }
    __syncthreads();

    if (b >= nb) return;
    const int q_pos = pos0 + t_base + ti;
    const int q_len = (q_pos + 1) / ratio;
    if (b * blk_size >= q_len) {
        ub_out[static_cast<size_t>(ti) * nb + b] = -1e30f;
        return;
    }
    if (parent_m != nullptr) {
        const int sb = b >> 2;
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(parent_m + static_cast<size_t>(ti) * parent_stride);
        if ((pw[sb >> 5] & (1u << (sb & 31))) == 0u) {
            ub_out[static_cast<size_t>(ti) * nb + b] = -1e30f;
            return;
        }
    }
    size_t pb = static_cast<size_t>(b);
    if (page_table != nullptr) {
        if (blk_size == 64) {
            const int gb = (page_k0 >> 6) + b;
            pb = (static_cast<size_t>(page_table[gb >> 2]) << 2) | static_cast<size_t>(gb & 3);
        } else {
            const int gb = (page_k0 >> 8) + b;
            pb = static_cast<size_t>(page_table[gb]);
        }
    }
    const half* mn_p = bmin + pb * 128;
    const half* mx_p = bmax + pb * 128;
    float sum = 0.0f;
    for (int h = 0; h < 32; ++h) {
        const float wh = s_w[h];
        if (wh <= 0.0f) continue; // relu(dot) >= 0 so negative weight contributes <= 0
        float udot = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 128; ++d) {
            const float qv = s_q[h][d];
            const float kv = __half2float(qv >= 0.0f ? mx_p[d] : mn_p[d]);
            udot += qv * kv;
        }
        if (udot > 0.0f) sum += udot * wh;
    }
    ub_out[static_cast<size_t>(ti) * nb + b] = sum;
}

__global__ void k_dsv41_quest_pin_anchors(
    uint8_t* __restrict__ mask, int mask_stride,
    int t_base, int tb, int nb, int blk_size, int pos0, int ratio,
    int n_sink, int n_recent
) {
    const int ti = blockIdx.x;
    const int tid = threadIdx.x;
    if (ti >= tb) return;
    const int q_pos = pos0 + t_base + ti;
    const int q_len = (q_pos + 1) / ratio;
    const int last_b = (q_len > 0) ? min(nb - 1, (q_len - 1) / blk_size) : -1;
    if (last_b < 0) return;
    uint32_t* mw = reinterpret_cast<uint32_t*>(mask + static_cast<size_t>(ti) * mask_stride);
    if (tid < n_sink && tid <= last_b) {
        atomicOr(&mw[tid >> 5], 1u << (tid & 31));
    }
    if (tid >= 32 && tid < 32 + n_recent) {
        const int b = last_b - (tid - 32);
        if (b >= 0) atomicOr(&mw[b >> 5], 1u << (b & 31));
    }
}

__global__ void k_dsv41_pack_topk_pairs(
    const float* __restrict__ vals, int n_cols,
    const int32_t* __restrict__ local_idx, // nullable: if null, pack [0..n_cols) directly
    int K, int global_offset,
    float* __restrict__ out_pairs // [tb, 2 * K] interleaved (val, __int_as_float(global_idx))
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* vrow = vals + static_cast<size_t>(r) * n_cols;
    float* dst = out_pairs + static_cast<size_t>(r) * (2 * K);
    for (int j = tid; j < K; j += blockDim.x) {
        int li = (local_idx != nullptr) ? local_idx[static_cast<size_t>(r) * K + j] : (j < n_cols ? j : -1);
        float sc = -1e30f;
        int32_t gi = -1;
        if (li >= 0 && li < n_cols) {
            const float v = vrow[li];
            if (v > -1e29f) {
                sc = v;
                gi = li + global_offset;
            }
        }
        dst[2 * j + 0] = sc;
        dst[2 * j + 1] = __int_as_float(gi);
    }
}

template <bool kWriteMask>
__global__ void k_dsv41_merge_tp4_topk(
    const float* __restrict__ gathered, // [4, T, 2 * K]
    int T, int K,
    int32_t* __restrict__ out_idx,
    uint8_t* __restrict__ out_mask, int cand_stride, int nb_total
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int total = 4 * K;

    if constexpr (kWriteMask) {
        const int n_words = (nb_total + 31) >> 5;
        uint32_t* mw = reinterpret_cast<uint32_t*>(out_mask + static_cast<size_t>(t) * cand_stride);
        for (int w = tid; w < n_words; w += blockDim.x) mw[w] = 0u;
    } else {
        int32_t* oi = out_idx + static_cast<size_t>(t) * K;
        for (int j = tid; j < K; j += blockDim.x) oi[j] = -1;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_rem;
    __shared__ uint32_t s_out_cnt;
    if (tid == 0) {
        s_prefix = 0u;
        s_rem = K;
        s_out_cnt = 0u;
    }
    __syncthreads();

    auto load_pair = [&](int i, uint32_t& uval, int32_t& gi) {
        const int sr = i / K;
        const int j  = i - sr * K;
        const float* p = gathered + (static_cast<size_t>(sr) * T + t) * (2 * K) + 2 * j;
        const float v = p[0];
        gi = __float_as_int(p[1]);
        uval = (gi >= 0 && v > -1e29f) ? float_to_ordered_u32(v) : 0u;
    };

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        const uint32_t pref = s_prefix;
        for (int i = tid; i < total; i += blockDim.x) {
            uint32_t u; int32_t gi;
            load_pair(i, u, gi);
            if ((u & mask) == pref) {
                atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (rem <= static_cast<int32_t>(c)) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= static_cast<int32_t>(c);
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    // Pass 1: strictly greater than thresh (valid only, u > 0)
    for (int i = tid; i < total; i += blockDim.x) {
        uint32_t u; int32_t gi;
        load_pair(i, u, gi);
        if (u > thresh && gi >= 0) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (static_cast<int>(pos) < K) {
                if constexpr (kWriteMask) {
                    if (gi < nb_total) {
                        uint32_t* mw = reinterpret_cast<uint32_t*>(out_mask + static_cast<size_t>(t) * cand_stride);
                        atomicOr(&mw[gi >> 5], 1u << (gi & 31));
                    }
                } else {
                    out_idx[static_cast<size_t>(t) * K + pos] = gi;
                }
            }
        }
    }
    __syncthreads();
    // Pass 2: equal to thresh up to K (valid only, u > 0)
    if (thresh > 0u) {
        for (int i = tid; i < total; i += blockDim.x) {
            uint32_t u; int32_t gi;
            load_pair(i, u, gi);
            if (u == thresh && gi >= 0) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (static_cast<int>(pos) < K) {
                    if constexpr (kWriteMask) {
                        if (gi < nb_total) {
                            uint32_t* mw = reinterpret_cast<uint32_t*>(out_mask + static_cast<size_t>(t) * cand_stride);
                            atomicOr(&mw[gi >> 5], 1u << (gi & 31));
                        }
                    } else {
                        out_idx[static_cast<size_t>(t) * K + pos] = gi;
                    }
                }
            }
        }
    }
}

void launch_dsv41_merge_tp4_topk(
    const float* d_gathered_pairs, int T, int K,
    int32_t* d_out_idx, uint8_t* d_out_cand_mask, int cand_stride, int nb_total,
    cudaStream_t stream
) {
    if (T <= 0 || K <= 0 || !d_gathered_pairs) return;
    if (d_out_cand_mask != nullptr) {
        k_dsv41_merge_tp4_topk<true><<<T, 256, 0, stream>>>(
            d_gathered_pairs, T, K, nullptr, d_out_cand_mask, cand_stride, nb_total);
    } else if (d_out_idx != nullptr) {
        k_dsv41_merge_tp4_topk<false><<<T, 256, 0, stream>>>(
            d_gathered_pairs, T, K, d_out_idx, nullptr, 0, 0);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_indexer_mask_tree(
    float* __restrict__ scores,         // [tb, total_clen]
    int total_clen,
    int tree_base_clen,
    const uint32_t* __restrict__ masks  // [tb]
) {
    const int row = blockIdx.x;
    const int off = threadIdx.x;
    const int k = tree_base_clen + off;
    if (k >= total_clen) return;
    const uint32_t m = masks[row];
    if (off >= 32 || ((m >> off) & 1u) == 0u) {
        scores[static_cast<size_t>(row) * total_clen + k] = -1e30f;
    }
}

void launch_dsv41_indexer_topk_pos(
    cublasHandle_t cublas, const Dsv41IndexerWeights& iw, void* exl3_scratch,
    const half* d_x_f16, const float* d_qr_f32, const float* d_ik_all_f32,
    const float2* d_rope_comp, const int32_t* d_pos_ids, int pos_id_offset,
    int rope_pos0, int causal_pos0, int ratio, int T, int total_clen,
    int /*base_clen*/, int index_topk, bool compute_cand, bool use_cand,
    int cand_topk_blocks, int cand_block_size,
    uint8_t* d_cand_mask, int cand_stride,
    int32_t* d_topk_idx, float* d_work_f32, size_t work_f32_elems,
    float* d_probe_scores_out, cudaStream_t stream,
    const uint8_t* d_ik_codes, const uint8_t* d_ik_scales,
    const half* d_ik_bmin, const half* d_ik_bmax,
    const half* d_ik_b256_min, const half* d_ik_b256_max,
    float* d_out_topk_pairs, float* d_out_cand_pairs,
    int k_global_offset, int32_t* d_tmp_cand_idx,
    const int32_t* d_page_table,
    int tree_base_clen,
    const uint32_t* d_tree_comp_mask
) {
    if (T <= 0 || !iw.present) return;
    if (total_clen == 0) {
        HF_CUDA_CHECK(cudaMemsetAsync(d_topk_idx, -1, static_cast<size_t>(T) * index_topk * sizeof(int32_t), stream));
        return;
    }
    const bool use_tree_mask = (tree_base_clen >= 0 && d_tree_comp_mask != nullptr);
    const int eff_causal_pos0 = use_tree_mask ? (total_clen * ratio + 16) : causal_pos0;

    constexpr int nh = 32, hd = 128, rd = 64;
    const bool use_fp4 = (d_ik_codes != nullptr && d_ik_scales != nullptr);
    float* d_q = d_work_f32;
    float* d_w = d_q + static_cast<size_t>(T) * nh * hd;
    half*  d_qr_f16 = reinterpret_cast<half*>(d_w + static_cast<size_t>(T) * nh);
    uint8_t* after_qr = reinterpret_cast<uint8_t*>(d_qr_f16 + ((static_cast<size_t>(T) * 1280 + 7) & ~size_t(7)));
    uint8_t* d_q_codes = nullptr;
    uint8_t* d_q_scales = nullptr;
    if (use_fp4) {
        d_q_codes = after_qr;
        d_q_scales = d_q_codes + static_cast<size_t>(T) * nh * (hd >> 1);
        after_qr = d_q_scales + static_cast<size_t>(T) * nh * (hd >> 5);
    }
    const size_t after_bytes = (static_cast<size_t>(after_qr - reinterpret_cast<uint8_t*>(d_work_f32)) + 15ULL) & ~15ULL;
    const size_t used_elems = after_bytes / sizeof(float);
    float* d_scores = d_work_f32 + used_elems;
    if (used_elems + static_cast<size_t>(total_clen) > work_f32_elems) {
        throw std::runtime_error("launch_dsv41_indexer_topk: insufficient work_f32 buffer");
    }

    launch_dsv41_f32_to_f16(d_qr_f32, d_qr_f16, static_cast<size_t>(T) * 1280, stream);
    launch_exl3_linear(d_qr_f16, exl3_scratch, iw.wq_b, d_q, nullptr, T, stream);
    launch_dsv41_finish_pos(d_q, nullptr, 0.0f, T * nh, hd, rd,
                            reinterpret_cast<const float*>(d_rope_comp),
                            d_pos_ids ? (d_pos_ids + pos_id_offset) : nullptr,
                            rope_pos0, nh, 1, false,
                            Dsv41QuantMode::FP4_E8M0, nullptr, stream,
                            d_q_codes, d_q_scales);

    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        nh, T, 5120, &alpha,
        iw.weights_proj, CUDA_R_16F, 5120, d_x_f16, CUDA_R_16F, 5120,
        &beta, d_w, CUDA_R_32F, nh,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    const float w_scale = 1.0f / (std::sqrt(static_cast<float>(hd)) * std::sqrt(static_cast<float>(nh)));
    const size_t avail_score = work_f32_elems - used_elems;
    const int nb = (total_clen + cand_block_size - 1) / cand_block_size;
    const bool need_bmax = (compute_cand && (nb > cand_topk_blocks || d_out_cand_pairs != nullptr));
    const size_t base_row = static_cast<size_t>(total_clen) + (need_bmax ? static_cast<size_t>(nb) : 0);
    const bool allow_radix = (std::getenv("NEFON_DSV41_NO_RADIX_TOPK") == nullptr);
    const bool use_radix = allow_radix && (total_clen > 2048 || (need_bmax && nb > 2048))
                        && (avail_score >= base_row + kRadixScratchStride);
    int quest_min_clen = (T <= 16) ? 49152 : 131072;
    if (const char* qmc = std::getenv("NEFON_DSV41_QUEST_MIN_CLEN"); qmc && qmc[0] >= '1' && qmc[0] <= '9') {
        quest_min_clen = std::atoi(qmc);
    }
    const bool allow_quest = use_fp4 && use_radix && !use_cand && (d_ik_bmin != nullptr) && (d_ik_bmax != nullptr) &&
                             (d_probe_scores_out == nullptr) && (total_clen >= quest_min_clen) &&
                             !(std::getenv("NEFON_DSV41_NO_ADAPT_DSA") && std::getenv("NEFON_DSV41_NO_ADAPT_DSA")[0] == '1');
    const int nb64 = (total_clen + 63) / 64;
    int quest_m64 = (total_clen >= 131072) ? (compute_cand ? 1536 : 768) : (compute_cand ? 1024 : 512);
    if (const char* qm = std::getenv("NEFON_DSV41_QUEST_MBLK"); qm && qm[0] >= '1' && qm[0] <= '9') {
        quest_m64 = std::atoi(qm);
    }
    const bool use_quest = allow_quest && (nb64 > quest_m64 + 32);
    const int nb256 = (total_clen + 255) / 256;
    const int quest_m256 = compute_cand ? 768 : 512;
    const bool use_quest2 = use_quest && (d_ik_b256_min != nullptr) && (d_ik_b256_max != nullptr) && (total_clen >= 131072) && (nb256 > quest_m256 + 16);
    const int qm64_stride = (((nb64 + 31) >> 5) * 4 + 15) & ~15;
    const int qm256_stride = (((nb256 + 31) >> 5) * 4 + 15) & ~15;
    const size_t quest_mask_elems = use_quest ? static_cast<size_t>((qm64_stride + (use_quest2 ? qm256_stride : 0)) / 4) : 0;

    const size_t row_elems = base_row + (use_radix ? static_cast<size_t>(kRadixScratchStride) : 0) + quest_mask_elems;
    if (avail_score < row_elems) {
        throw std::runtime_error("launch_dsv41_indexer_topk: insufficient score+bmax scratch");
    }
    const int max_t_chunk = std::max(1, std::min(T, static_cast<int>(avail_score / std::max<size_t>(1, row_elems))));

    for (int t0 = 0; t0 < T; t0 += max_t_chunk) {
        const int tb = std::min(max_t_chunk, T - t0);
        dim3 sgrid((total_clen + 255) / 256, tb);
        if (use_fp4) {
            const uint8_t* active_mask = use_cand ? (d_cand_mask + static_cast<size_t>(t0) * cand_stride) : nullptr;
            int active_stride = cand_stride;
            int active_bsize = cand_block_size;
            if (use_quest) {
                uint32_t* d_rscr = reinterpret_cast<uint32_t*>(
                    d_scores + static_cast<size_t>(tb) * (static_cast<size_t>(total_clen) + (need_bmax ? static_cast<size_t>(nb) : 0)));
                uint8_t* d_qm64 = reinterpret_cast<uint8_t*>(d_rscr + static_cast<size_t>(tb) * kRadixScratchStride);
                uint8_t* d_qm256 = use_quest2 ? (d_qm64 + static_cast<size_t>(tb) * qm64_stride) : nullptr;
                if (use_quest2) {
                    const int nw2 = (nb256 + 31) >> 5;
                    k_dsv41_zero_cand<<<dim3((nw2 + 255) / 256, tb), 256, 0, stream>>>(d_qm256, qm256_stride, tb, nb256);
                    k_dsv41_quest_upper_bound<<<dim3((nb256 + 255) / 256, tb), 256, 0, stream>>>(
                        d_q + static_cast<size_t>(t0) * nh * hd, d_w + static_cast<size_t>(t0) * nh,
                        d_ik_b256_min, d_ik_b256_max, nullptr, 0,
                        t0, tb, nb256, 256, causal_pos0, ratio, w_scale, d_scores, d_page_table, k_global_offset);
                    run_radix_select<true>(d_scores, nb256, tb, quest_m256, d_rscr, nullptr, d_qm256, qm256_stride, stream);
                    k_dsv41_quest_pin_anchors<<<tb, 64, 0, stream>>>(d_qm256, qm256_stride, t0, tb, nb256, 256, causal_pos0, ratio, 2, 4);
                }
                const int nw64 = (nb64 + 31) >> 5;
                k_dsv41_zero_cand<<<dim3((nw64 + 255) / 256, tb), 256, 0, stream>>>(d_qm64, qm64_stride, tb, nb64);
                k_dsv41_quest_upper_bound<<<dim3((nb64 + 255) / 256, tb), 256, 0, stream>>>(
                    d_q + static_cast<size_t>(t0) * nh * hd, d_w + static_cast<size_t>(t0) * nh,
                    d_ik_bmin, d_ik_bmax, d_qm256, qm256_stride,
                    t0, tb, nb64, 64, causal_pos0, ratio, w_scale, d_scores, d_page_table, k_global_offset);
                run_radix_select<true>(d_scores, nb64, tb, quest_m64, d_rscr, nullptr, d_qm64, qm64_stride, stream);
                k_dsv41_quest_pin_anchors<<<tb, 64, 0, stream>>>(d_qm64, qm64_stride, t0, tb, nb64, 64, causal_pos0, ratio, 4, 16);
                active_mask = d_qm64;
                active_stride = qm64_stride;
                active_bsize = 64;
            }
            launch_dsv41_indexer_score_fp4_raw(
                d_q_codes + static_cast<size_t>(t0) * nh * (hd >> 1),
                d_q_scales + static_cast<size_t>(t0) * nh * (hd >> 5),
                d_w + static_cast<size_t>(t0) * nh,
                d_ik_codes, d_ik_scales,
                active_mask, active_stride, active_bsize,
                t0, tb, total_clen, eff_causal_pos0, ratio, nh, hd, w_scale, d_scores, stream,
                d_page_table, k_global_offset);
        } else {
            k_dsv41_indexer_score<<<sgrid, 256, 0, stream>>>(
                d_q + static_cast<size_t>(t0) * nh * hd,
                d_w + static_cast<size_t>(t0) * nh,
                d_ik_all_f32,
                use_cand ? (d_cand_mask + static_cast<size_t>(t0) * cand_stride) : nullptr,
                cand_stride, cand_block_size,
                t0, tb, total_clen, eff_causal_pos0, ratio, nh, hd, w_scale, d_scores);
        }
        if (use_tree_mask && tree_base_clen < total_clen) {
            k_dsv41_indexer_mask_tree<<<tb, 32, 0, stream>>>(
                d_scores, total_clen, tree_base_clen, d_tree_comp_mask + t0);
        }
        if (d_probe_scores_out != nullptr) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_probe_scores_out + static_cast<size_t>(t0) * total_clen,
                d_scores, static_cast<size_t>(tb) * total_clen * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        if (use_radix) {
            float* d_bmax = need_bmax ? (d_scores + static_cast<size_t>(tb) * total_clen) : nullptr;
            uint32_t* d_rscr = reinterpret_cast<uint32_t*>(
                d_scores + static_cast<size_t>(tb) * (static_cast<size_t>(total_clen) + (need_bmax ? static_cast<size_t>(nb) : 0)));
            if (compute_cand && d_out_cand_pairs != nullptr && d_bmax != nullptr) {
                k_dsv41_compute_bmax<<<dim3((nb + 255) / 256, tb), 256, 0, stream>>>(
                    d_scores, d_bmax, t0, tb, total_clen, nb, causal_pos0, ratio, cand_block_size);
                const int blk_off = k_global_offset / cand_block_size;
                if (nb <= cand_topk_blocks) {
                    k_dsv41_pack_topk_pairs<<<tb, 256, 0, stream>>>(
                        d_bmax, nb, nullptr, cand_topk_blocks, blk_off,
                        d_out_cand_pairs + static_cast<size_t>(t0) * (2 * cand_topk_blocks));
                } else {
                    run_radix_select<false>(d_bmax, nb, tb, cand_topk_blocks, d_rscr, d_tmp_cand_idx, nullptr, 0, stream);
                    k_dsv41_pack_topk_pairs<<<tb, 256, 0, stream>>>(
                        d_bmax, nb, d_tmp_cand_idx, cand_topk_blocks, blk_off,
                        d_out_cand_pairs + static_cast<size_t>(t0) * (2 * cand_topk_blocks));
                }
                launch_dsv41_cand_and_topk_radix(
                    d_scores, t0, tb, total_clen, causal_pos0, ratio, index_topk,
                    /*compute_cand=*/false, cand_topk_blocks, cand_block_size,
                    nullptr, 0, d_topk_idx + static_cast<size_t>(t0) * index_topk,
                    nullptr, d_rscr, stream);
            } else {
                launch_dsv41_cand_and_topk_radix(
                    d_scores, t0, tb, total_clen, causal_pos0, ratio, index_topk,
                    compute_cand, cand_topk_blocks, cand_block_size,
                    d_cand_mask ? (d_cand_mask + static_cast<size_t>(t0) * cand_stride) : nullptr,
                    cand_stride, d_topk_idx + static_cast<size_t>(t0) * index_topk,
                    d_bmax, d_rscr, stream);
            }
            if (d_out_topk_pairs != nullptr && d_topk_idx != nullptr) {
                k_dsv41_pack_topk_pairs<<<tb, 256, 0, stream>>>(
                    d_scores, total_clen, d_topk_idx + static_cast<size_t>(t0) * index_topk,
                    index_topk, k_global_offset,
                    d_out_topk_pairs + static_cast<size_t>(t0) * (2 * index_topk));
            }
        } else {
            k_dsv41_cand_and_topk<<<tb, 256, 0, stream>>>(
                d_scores, t0, tb, total_clen, causal_pos0, ratio, index_topk,
                compute_cand, cand_topk_blocks, cand_block_size,
                d_cand_mask ? (d_cand_mask + static_cast<size_t>(t0) * cand_stride) : nullptr,
                cand_stride, d_topk_idx + static_cast<size_t>(t0) * index_topk);
            if (d_out_topk_pairs != nullptr && d_topk_idx != nullptr) {
                k_dsv41_pack_topk_pairs<<<tb, 256, 0, stream>>>(
                    d_scores, total_clen, d_topk_idx + static_cast<size_t>(t0) * index_topk,
                    index_topk, k_global_offset,
                    d_out_topk_pairs + static_cast<size_t>(t0) * (2 * index_topk));
            }
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsv41_indexer_topk(
    cublasHandle_t cublas, const Dsv41IndexerWeights& iw, void* exl3_scratch,
    const half* d_x_f16, const float* d_qr_f32, const float* d_ik_all_f32,
    const float2* d_rope_comp, int pos0, int ratio, int T, int total_clen,
    int base_clen, int index_topk, bool compute_cand, bool use_cand,
    int cand_topk_blocks, int cand_block_size,
    uint8_t* d_cand_mask, int cand_stride,
    int32_t* d_topk_idx, float* d_work_f32, size_t work_f32_elems, cudaStream_t stream
) {
    launch_dsv41_indexer_topk_pos(
        cublas, iw, exl3_scratch, d_x_f16, d_qr_f32, d_ik_all_f32, d_rope_comp,
        nullptr, 0, pos0, pos0, ratio, T, total_clen, base_clen, index_topk,
        compute_cand, use_cand, cand_topk_blocks, cand_block_size,
        d_cand_mask, cand_stride, d_topk_idx, d_work_f32, work_f32_elems, nullptr, stream);
}

// ============================================================================
// 7. MLA Sparse Attention (H=64 MQA, D=512, window<=128 + ckv topk<=512 + sink)
// ============================================================================

// One CTA per (token t, head group): Wait — H=64 heads ALL share the EXACT SAME 512-dim KV vectors!
// 1 CTA per query t (256 threads, or 8 warps x 8 heads/warp? Even better: 512 threads = 1 thread per D=512 dim!)
// Wait: with 256 threads (each thread handles 2 dims d, d+256 of D=512), 1 CTA holds Q[64,512] in registers? No: 64*2 = 128 floats!
// Better: 1 CTA per (token t, 8-head block = 8 CTAs/token -> 512 CTAs for T=64)!
// Inside 1 CTA (256 threads, 8 warps): each warp handles 1 head (8 heads/CTA)!
// Each thread in the warp handles 512/32 = 16 dims of D=512 (`d = lane*16 .. +15`) -> ONLY 16 acc floats/thread!
// KV[D=512] is loaded ONCE into shared memory (`s_kv[512] = 2 KB`) by all 256 threads!
__global__ void k_dsv41_sparse_attn(
    const float* __restrict__ q,
    const float* __restrict__ kv_win,
    const float* __restrict__ ckv,
    const float* __restrict__ sink,
    const int32_t* __restrict__ topk,
    int topk_cnt,
    int T, int H, int D,
    int pos0, int win_base, int sliding_window,
    float scale,
    float* __restrict__ out,
    bool ring_mode,
    int bidir_end,
    const int32_t* __restrict__ d_orig_pos,
    int orig_pos_offset,
    const float* __restrict__ d_kv_batch,
    int batch_pos0,
    const uint8_t* __restrict__ ckv_codes,
    const uint8_t* __restrict__ ckv_scales,
    const int32_t* __restrict__ page_table
) {
    const int t = blockIdx.y;
    const int h0 = blockIdx.x * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h0 + warp;
    if (t >= T || h >= H) return;

    const int q_pos = pos0 + t;
    const int q_orig = (d_orig_pos != nullptr) ? d_orig_pos[orig_pos_offset + t] : q_pos;
    const int w_start = (bidir_end > 0) ? win_base : max(win_base, q_pos - sliding_window + 1);
    const int w_end   = (bidir_end > 0) ? bidir_end : (q_pos + 1);
    const int n_win   = max(0, w_end - w_start);
    const int n_tot   = n_win + (topk ? topk_cnt : 0);

    float q_reg[16];
    float o_reg[16];
    const float* qh = q + (static_cast<size_t>(t) * H + h) * D;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        q_reg[c] = qh[c * 32 + lane];
        o_reg[c] = 0.0f;
    }

    float m_max = fmaxf(sink[h], -1e30f);
    float l_sum = expf(sink[h] - m_max);

    __shared__ float s_kv[512];
    const int32_t* tk_t = topk ? (topk + static_cast<size_t>(t) * topk_cnt) : nullptr;
    const int ring_mask = sliding_window - 1;

    for (int step = 0; step < n_tot; ++step) {
        const float* kv_src = nullptr;
        if (step < n_win) {
            const int gp = w_start + step;
            bool ok = true;
            if (d_orig_pos != nullptr) {
                const int k_orig = d_orig_pos[gp];
                ok = (q_orig >= k_orig) && ((q_orig - k_orig) < sliding_window);
            }
            if (ok) {
                if (d_kv_batch != nullptr && gp >= batch_pos0) {
                    kv_src = d_kv_batch + static_cast<size_t>(gp - batch_pos0) * D;
                } else {
                    const int slot = ring_mode ? (gp & ring_mask) : (gp - win_base);
                    kv_src = kv_win + static_cast<size_t>(slot) * D;
                }
            }
        }
        bool has_kv = false;
        if (step < n_win) {
            if (kv_src != nullptr) {
                for (int i = threadIdx.x; i < D; i += 256) s_kv[i] = kv_src[i];
                has_kv = true;
            }
        } else {
            const int32_t cidx = tk_t[step - n_win];
            if (cidx >= 0) {
                if (ckv_codes != nullptr) {
                    const size_t pcidx = page_table
                        ? ((static_cast<size_t>(page_table[cidx >> 8]) << 8) | static_cast<size_t>(cidx & 255))
                        : static_cast<size_t>(cidx);
                    const uint8_t* cr = ckv_codes + pcidx * (D >> 1);
                    const uint8_t* sr = ckv_scales + pcidx * (D >> 4);
                    for (int b = threadIdx.x; b < (D >> 1); b += 256) {
                        const uint8_t packed = cr[b];
                        __nv_fp8_e4m3 qs;
                        qs.__x = sr[b >> 3];
                        const float sc = static_cast<float>(qs);
                        s_kv[2 * b + 0] = fp4_e2m1_decode(packed & 0x0Fu) * sc;
                        s_kv[2 * b + 1] = fp4_e2m1_decode(packed >> 4)    * sc;
                    }
                } else {
                    const float* cp = ckv + static_cast<size_t>(cidx) * D;
                    for (int i = threadIdx.x; i < D; i += 256) s_kv[i] = cp[i];
                }
                has_kv = true;
            }
        }
        __syncthreads();

        if (has_kv) {
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) dot += q_reg[c] * s_kv[c * 32 + lane];
            dot = warp_sum_f32(dot) * scale;

            const float new_m = fmaxf(m_max, dot);
            const float alpha = expf(m_max - new_m);
            const float p = expf(dot - new_m);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                o_reg[c] = o_reg[c] * alpha + p * s_kv[c * 32 + lane];
            }
            m_max = new_m;
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l_sum;
    float* oh = out + (static_cast<size_t>(t) * H + h) * D;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        oh[c * 32 + lane] = o_reg[c] * inv_l;
    }
}

__global__ void k_dsv41_sparse_attn_splitk(
    const float* __restrict__ q,
    const float* __restrict__ kv_win,
    const float* __restrict__ ckv,
    const float* __restrict__ sink,
    const int32_t* __restrict__ topk,
    int topk_cnt,
    int T, int H, int D,
    int pos0, int win_base, int sliding_window,
    float scale,
    bool ring_mode,
    int bidir_end,
    const int32_t* __restrict__ d_orig_pos,
    int orig_pos_offset,
    const float* __restrict__ d_kv_batch,
    int batch_pos0,
    int n_splits,
    float* __restrict__ part_m, // [T, n_splits, H]
    float* __restrict__ part_l, // [T, n_splits, H]
    float* __restrict__ part_o, // [T, n_splits, H, D]
    const uint8_t* __restrict__ ckv_codes,
    const uint8_t* __restrict__ ckv_scales,
    const int32_t* __restrict__ page_table
) {
    const int t = blockIdx.y;
    const int h0 = blockIdx.x * 8;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h0 + warp;
    if (t >= T || h >= H || sp >= n_splits) return;

    const int q_pos = pos0 + t;
    const int q_orig = (d_orig_pos != nullptr) ? d_orig_pos[orig_pos_offset + t] : q_pos;
    const int w_start = (bidir_end > 0) ? win_base : max(win_base, q_pos - sliding_window + 1);
    const int w_end   = (bidir_end > 0) ? bidir_end : (q_pos + 1);
    const int n_win   = max(0, w_end - w_start);
    const int n_tot   = n_win + (topk ? topk_cnt : 0);

    float q_reg[16];
    float o_reg[16];
    const float* qh = q + (static_cast<size_t>(t) * H + h) * D;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        q_reg[c] = qh[c * 32 + lane];
        o_reg[c] = 0.0f;
    }

    float m_max = (sp == 0) ? fmaxf(sink[h], -1e30f) : -1e30f;
    float l_sum = (sp == 0) ? expf(sink[h] - m_max) : 0.0f;

    __shared__ float s_kv[512];
    const int32_t* tk_t = topk ? (topk + static_cast<size_t>(t) * topk_cnt) : nullptr;
    const int ring_mask = sliding_window - 1;

    for (int step = sp; step < n_tot; step += n_splits) {
        const float* kv_src = nullptr;
        if (step < n_win) {
            const int gp = w_start + step;
            bool ok = true;
            if (d_orig_pos != nullptr) {
                const int k_orig = d_orig_pos[gp];
                ok = (q_orig >= k_orig) && ((q_orig - k_orig) < sliding_window);
            }
            if (ok) {
                if (d_kv_batch != nullptr && gp >= batch_pos0) {
                    kv_src = d_kv_batch + static_cast<size_t>(gp - batch_pos0) * D;
                } else {
                    const int slot = ring_mode ? (gp & ring_mask) : (gp - win_base);
                    kv_src = kv_win + static_cast<size_t>(slot) * D;
                }
            }
        }
        bool has_kv = false;
        if (step < n_win) {
            if (kv_src != nullptr) {
                for (int i = threadIdx.x; i < D; i += 256) s_kv[i] = kv_src[i];
                has_kv = true;
            }
        } else {
            const int32_t cidx = tk_t[step - n_win];
            if (cidx >= 0) {
                if (ckv_codes != nullptr) {
                    const size_t pcidx = page_table
                        ? ((static_cast<size_t>(page_table[cidx >> 8]) << 8) | static_cast<size_t>(cidx & 255))
                        : static_cast<size_t>(cidx);
                    const uint8_t* cr = ckv_codes + pcidx * (D >> 1);
                    const uint8_t* sr = ckv_scales + pcidx * (D >> 4);
                    for (int b = threadIdx.x; b < (D >> 1); b += 256) {
                        const uint8_t packed = cr[b];
                        __nv_fp8_e4m3 qs;
                        qs.__x = sr[b >> 3];
                        const float sc = static_cast<float>(qs);
                        s_kv[2 * b + 0] = fp4_e2m1_decode(packed & 0x0Fu) * sc;
                        s_kv[2 * b + 1] = fp4_e2m1_decode(packed >> 4)    * sc;
                    }
                } else {
                    const float* cp = ckv + static_cast<size_t>(cidx) * D;
                    for (int i = threadIdx.x; i < D; i += 256) s_kv[i] = cp[i];
                }
                has_kv = true;
            }
        }
        __syncthreads();

        if (has_kv) {
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) dot += q_reg[c] * s_kv[c * 32 + lane];
            dot = warp_sum_f32(dot) * scale;

            const float new_m = fmaxf(m_max, dot);
            const float alpha = (l_sum > 0.0f) ? expf(m_max - new_m) : 0.0f;
            const float p = expf(dot - new_m);
            l_sum = l_sum * alpha + p;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                o_reg[c] = o_reg[c] * alpha + p * s_kv[c * 32 + lane];
            }
            m_max = new_m;
        }
        __syncthreads();
    }

    const size_t idx_sp = (static_cast<size_t>(t) * n_splits + sp) * H + h;
    if (lane == 0) {
        part_m[idx_sp] = m_max;
        part_l[idx_sp] = l_sum;
    }
    float* po = part_o + idx_sp * D;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        po[c * 32 + lane] = o_reg[c];
    }
}

__global__ void k_dsv41_sparse_attn_merge(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out,
    int T, int n_splits, int H, int D
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || h >= H || d >= D) return;

    float gm = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (static_cast<size_t>(t) * n_splits + sp) * H + h;
        if (part_l[idx] > 0.0f) gm = fmaxf(gm, part_m[idx]);
    }
    float gl = 0.0f;
    float go = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const size_t idx = (static_cast<size_t>(t) * n_splits + sp) * H + h;
        const float pl = part_l[idx];
        if (pl > 0.0f) {
            const float a = expf(part_m[idx] - gm);
            gl += pl * a;
            go += part_o[idx * D + d] * a;
        }
    }
    out[(static_cast<size_t>(t) * H + h) * D + d] = (gl > 0.0f) ? (go / gl) : 0.0f;
}


__global__ __launch_bounds__(256)
void k_dsv41_sparse_attn_wmma(
    const float* __restrict__ q,       // [T, H, D=512]
    const float* __restrict__ kv_win,  // [N_win, D=512]
    const float* __restrict__ ckv,     // [N_ckv, D=512]
    const float* __restrict__ sink,    // [H]
    const int32_t* __restrict__ topk,  // [T, topk_cnt]
    int topk_cnt,
    int T, int H, int D,
    int pos0, int win_base, int sliding_window,
    float scale,
    float* __restrict__ out,           // [T, H, D=512]
    bool ring_mode,
    int bidir_end,
    const int32_t* __restrict__ d_orig_pos,
    int orig_pos_offset,
    const float* __restrict__ d_kv_batch,
    int batch_pos0,
    const uint8_t* __restrict__ ckv_codes,
    const uint8_t* __restrict__ ckv_scales,
    const int32_t* __restrict__ page_table
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda::wmma;
    const int h0 = blockIdx.x * 16;
    const int t  = blockIdx.y;
    if (t >= T || h0 >= H) return;
    const int n_h = min(16, H - h0);

    const int tid  = threadIdx.x; // 0..255 (8 warps)
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int gid  = lane >> 2;   // 0..7
    const int tig  = lane & 3;    // 0..3

    const int q_pos  = pos0 + t;
    const int q_orig = (d_orig_pos != nullptr) ? d_orig_pos[orig_pos_offset + t] : q_pos;
    const int w_start = (bidir_end > 0) ? win_base : max(win_base, q_pos - sliding_window + 1);
    const int w_end   = (bidir_end > 0) ? bidir_end : (q_pos + 1);
    const int n_win   = max(0, w_end - w_start);
    const int n_tot   = n_win + (topk ? topk_cnt : 0);

    // Dynamic shared memory (~41 KB -> 2 CTAs/SM x 8 warps = 16 warps/SM on sm_86, 4x occupancy!):
    // s_q[16][520] half (16640B) | s_kv[16][520] half (16640B) | s_part[8][256] float (8192B) | s_p16[16][16] half (512B)
    constexpr int Q_LD = 520;
    extern __shared__ uint8_t smem_raw[];
    half*  s_q    = reinterpret_cast<half*>(smem_raw);
    half*  s_kv   = s_q + 16 * Q_LD;
    float* s_part = reinterpret_cast<float*>(s_kv + 16 * Q_LD);
    half*  s_p16  = reinterpret_cast<half*>(s_part + 8 * 256);
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ uint32_t s_valid_mask;
    __shared__ int32_t  s_cidx[16];
    __shared__ const float* s_kv_ptr[16];

    // Load Q[n_h, 512] into s_q[16, 520] as half (zero-pad rows >= n_h for H not multiple of 16, e.g. H=8 or H=24)
    const float* q_base = q + (static_cast<size_t>(t) * H + h0) * D;
    {
        const int qr = tid >> 4;         // 0..15
        const int qc = (tid & 15) * 32;  // 0..480 (32 floats = 8 float4)
        half2* qd2 = reinterpret_cast<half2*>(s_q + qr * Q_LD + qc);
        if (qr < n_h) {
            const float4* qs4 = reinterpret_cast<const float4*>(q_base + static_cast<size_t>(qr) * D + qc);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 v = qs4[c];
                qd2[c * 2 + 0] = __floats2half2_rn(v.x, v.y);
                qd2[c * 2 + 1] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            uint4* qd4 = reinterpret_cast<uint4*>(qd2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) qd4[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 16) {
        if (tid < n_h) {
            const float sv = sink[h0 + tid];
            const float mv = fmaxf(sv, -1e30f);
            s_m[tid] = mv;
            s_l[tid] = expf(sv - mv);
        } else {
            s_m[tid] = -1e30f;
            s_l[tid] = 1.0f;
        }
        s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    // Register-resident output accumulators: each warp owns 64 output cols = 8 m16n8 tiles (32 floats/thread)
    float o_acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    const int32_t* tk_t = topk ? (topk + static_cast<size_t>(t) * topk_cnt) : nullptr;
    const int ring_mask = sliding_window - 1;
    const int r_row  = tid >> 4; // 0..15
    const int r_lane = tid & 15; // 0..15 -> 32 elements (16B FP4 codes, 2B FP8 scales) per thread!
    const int k_start = warp * 64;
    const int d_start = warp * 64;

    for (int step0 = 0; step0 < n_tot; step0 += 16) {
        if (tid < 16) {
            const int step = step0 + tid;
            bool ok = false;
            int32_t cidx_val = -1;
            const float* ptr_val = nullptr;
            if (step < n_tot) {
                if (step < n_win) {
                    const int gp = w_start + step;
                    ok = true;
                    if (d_orig_pos != nullptr) {
                        const int k_orig = d_orig_pos[gp];
                        ok = (q_orig >= k_orig) && ((q_orig - k_orig) < sliding_window);
                    }
                    if (ok) {
                        if (d_kv_batch != nullptr && gp >= batch_pos0) {
                            ptr_val = d_kv_batch + static_cast<size_t>(gp - batch_pos0) * D;
                        } else {
                            const int slot = ring_mode ? (gp & ring_mask) : (gp - win_base);
                            ptr_val = kv_win + static_cast<size_t>(slot) * D;
                        }
                    }
                } else {
                    const int32_t cidx = tk_t[step - n_win];
                    if (cidx >= 0) {
                        ok = true;
                        if (ckv_codes != nullptr) cidx_val = page_table ? ((page_table[cidx >> 8] << 8) | (cidx & 255)) : cidx;
                        else ptr_val = ckv + static_cast<size_t>(cidx) * D;
                    }
                }
            }
            s_cidx[tid] = cidx_val;
            s_kv_ptr[tid] = ptr_val;
            const uint32_t vm = __ballot_sync(0xFFFFu, ok);
            if (tid == 0) s_valid_mask = vm;
        }
        __syncthreads();

        const uint32_t vmask = s_valid_mask;
        if (vmask == 0u) continue;

        // Vectorized load of 16 KV rows -> s_kv[16][520] half (16 threads/row, 32 elems/thread)
        half2* dst2 = reinterpret_cast<half2*>(s_kv + r_row * Q_LD + r_lane * 32);
        const int32_t fp4_cidx = s_cidx[r_row];
        const float* kv_ptr = s_kv_ptr[r_row];
        if (fp4_cidx >= 0) {
            const uint4 raw = *reinterpret_cast<const uint4*>(
                ckv_codes + static_cast<size_t>(fp4_cidx) * (D >> 1) + r_lane * 16);
            const uint16_t sc_pair = *reinterpret_cast<const uint16_t*>(
                ckv_scales + static_cast<size_t>(fp4_cidx) * (D >> 4) + r_lane * 2);
            __nv_fp8_e4m3 qs0, qs1;
            qs0.__x = static_cast<uint8_t>(sc_pair & 0xFFu);
            qs1.__x = static_cast<uint8_t>(sc_pair >> 8);
            const float sc0 = static_cast<float>(qs0);
            const float sc1 = static_cast<float>(qs1);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const float sc = (wi < 2) ? sc0 : sc1;
                const uint32_t w = words[wi];
                dst2[wi * 4 + 0] = __floats2half2_rn(fp4_e2m1_decode(w & 0xFu) * sc, fp4_e2m1_decode((w >> 4) & 0xFu) * sc);
                dst2[wi * 4 + 1] = __floats2half2_rn(fp4_e2m1_decode((w >> 8) & 0xFu) * sc, fp4_e2m1_decode((w >> 12) & 0xFu) * sc);
                dst2[wi * 4 + 2] = __floats2half2_rn(fp4_e2m1_decode((w >> 16) & 0xFu) * sc, fp4_e2m1_decode((w >> 20) & 0xFu) * sc);
                dst2[wi * 4 + 3] = __floats2half2_rn(fp4_e2m1_decode((w >> 24) & 0xFu) * sc, fp4_e2m1_decode((w >> 28) & 0xFu) * sc);
            }
        } else if (kv_ptr != nullptr) {
            const float4* src4 = reinterpret_cast<const float4*>(kv_ptr + r_lane * 32);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 v4 = src4[c];
                dst2[c * 2 + 0] = __floats2half2_rn(v4.x, v4.y);
                dst2[c * 2 + 1] = __floats2half2_rn(v4.z, v4.w);
            }
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(dst2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) dst4[c] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Phase 1: Q[16, 512] @ KV[16, 512]^T (each of 8 warps accumulates 64 K dims into s_part[warp])
        fragment<matrix_a, 16, 16, 16, half, row_major> a_frag;
        fragment<matrix_b, 16, 16, 16, half, col_major> b_frag;
        fragment<accumulator, 16, 16, 16, float> c_frag;
        fill_fragment(c_frag, 0.0f);
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            load_matrix_sync(a_frag, s_q + k_start + k, Q_LD);
            load_matrix_sync(b_frag, s_kv + k_start + k, Q_LD);
            mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        store_matrix_sync(s_part + warp * 256, c_frag, 16, mem_row_major);
        __syncthreads();

        // Phase 2: Online softmax for each of the n_h valid heads (1 thread per head)
        if (tid < 16) {
            if (tid < n_h) {
                float sc[16];
                float mx_tile = -1e30f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if ((vmask >> j) & 1u) {
                        const int idx = tid * 16 + j;
                        float dot = (s_part[idx] + s_part[256 + idx] + s_part[512 + idx] + s_part[768 + idx] +
                                     s_part[1024 + idx] + s_part[1280 + idx] + s_part[1536 + idx] + s_part[1792 + idx]) * scale;
                        sc[j] = dot;
                        mx_tile = fmaxf(mx_tile, dot);
                    } else {
                        sc[j] = -1e30f;
                    }
                }
                const float m_old = s_m[tid];
                const float m_new = fmaxf(m_old, mx_tile);
                const float alpha = expf(m_old - m_new);
                float sum_p = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float pv = ((vmask >> j) & 1u) ? expf(sc[j] - m_new) : 0.0f;
                    s_p16[tid * 16 + j] = __float2half(pv);
                    sum_p += pv;
                }
                s_m[tid] = m_new;
                s_l[tid] = s_l[tid] * alpha + sum_p;
                s_alpha[tid] = alpha;
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) s_p16[tid * 16 + j] = __float2half(0.0f);
                s_alpha[tid] = 1.0f;
            }
        }
        __syncthreads();

        // Phase 3: Rescale register-resident O + accumulate P[16, 16] @ V[16, 512] via mma.sync.m16n8k16
        const float a0 = s_alpha[gid];
        const float a1 = s_alpha[gid + 8];
        if (a0 != 1.0f || a1 != 1.0f) {
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
                o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
            }
        }
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p16[gid * 16 + tig * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p16[(gid + 8) * 16 + tig * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p16[gid * 16 + tig * 2 + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p16[(gid + 8) * 16 + tig * 2 + 8]);

        const int ldm_row = lane & 15;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            uint32_t pb0, pb1;
            const uint32_t smem_addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_kv[ldm_row * Q_LD + d_start + ni * 8]));
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(pb0), "=r"(pb1)
                : "r"(smem_addr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(o_acc[ni][0]), "+f"(o_acc[ni][1]), "+f"(o_acc[ni][2]), "+f"(o_acc[ni][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(pb0), "r"(pb1));
        }
        __syncthreads();
    }

    // Write normalized output [n_h, 512] directly from registers (float2 stores, zero smem round-trip!)
    float* out_base = out + (static_cast<size_t>(t) * H + h0) * D;
    const float inv_l0 = (gid < n_h) ? (1.0f / s_l[gid]) : 0.0f;
    const float inv_l1 = (gid + 8 < n_h) ? (1.0f / s_l[gid + 8]) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = d_start + ni * 8 + tig * 2;
        if (gid < n_h) {
            *reinterpret_cast<float2*>(&out_base[static_cast<size_t>(gid) * D + col]) =
                make_float2(o_acc[ni][0] * inv_l0, o_acc[ni][1] * inv_l0);
        }
        if (gid + 8 < n_h) {
            *reinterpret_cast<float2*>(&out_base[static_cast<size_t>(gid + 8) * D + col]) =
                make_float2(o_acc[ni][2] * inv_l1, o_acc[ni][3] * inv_l1);
        }
    }
#else
    (void)q; (void)kv_win; (void)ckv; (void)sink; (void)topk; (void)topk_cnt;
    (void)T; (void)H; (void)D; (void)pos0; (void)win_base; (void)sliding_window;
    (void)scale; (void)out; (void)ring_mode; (void)bidir_end; (void)d_orig_pos;
    (void)orig_pos_offset; (void)d_kv_batch; (void)batch_pos0; (void)ckv_codes; (void)ckv_scales;
#endif
}

void launch_dsv41_sparse_attn_fast(
    const float* d_q_f32, const float* d_kv_win_f32, const float* d_ckv_f32,
    const float* d_attn_sink, const int32_t* d_topk_idx, int topk_cnt,
    int T, int H, int D, int pos0, int win_base, int sliding_window,
    float scale, float* d_out_f32, bool ring_mode, int bidir_end,
    float* d_split_scratch, const int32_t* d_orig_pos, int orig_pos_offset,
    cudaStream_t stream, const float* d_kv_batch, int batch_pos0,
    const uint8_t* d_ckv_codes, const uint8_t* d_ckv_scales,
    const int32_t* d_page_table
) {
    if (T <= 0) return;
    if (d_split_scratch != nullptr && T <= 16) {
        constexpr int n_splits = 8;
        float* part_m = d_split_scratch;
        float* part_l = part_m + static_cast<size_t>(T) * n_splits * H;
        float* part_o = part_l + static_cast<size_t>(T) * n_splits * H;
        dim3 sgrid((H + 7) / 8, T, n_splits);
        k_dsv41_sparse_attn_splitk<<<sgrid, 256, 0, stream>>>(
            d_q_f32, d_kv_win_f32, d_ckv_f32, d_attn_sink, d_topk_idx, topk_cnt,
            T, H, D, pos0, win_base, sliding_window, scale, ring_mode, bidir_end,
            d_orig_pos, orig_pos_offset, d_kv_batch, batch_pos0, n_splits, part_m, part_l, part_o,
            d_ckv_codes, d_ckv_scales, d_page_table);
        dim3 mgrid((D + 255) / 256, H, T);
        k_dsv41_sparse_attn_merge<<<mgrid, 256, 0, stream>>>(
            part_m, part_l, part_o, d_out_f32, T, n_splits, H, D);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const bool allow_wmma = (std::getenv("NEFON_DSV41_NO_WMMA") == nullptr);
    if (allow_wmma && T > 16 && H >= 1 && D == 512) {
        constexpr size_t kWmmaSmem = 16 * 520 * 2 + 16 * 520 * 2 + 8 * 256 * 4 + 256 * 2; // 41984 B -> 2 CTAs/SM on sm_86
        static thread_local int carve_set_dev = -1;
        int cur_dev = 0;
        cudaGetDevice(&cur_dev);
        if (carve_set_dev != cur_dev) {
            (void)cudaFuncSetAttribute(k_dsv41_sparse_attn_wmma, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            carve_set_dev = cur_dev;
        }
        dim3 wgrid((H + 15) / 16, T);
        k_dsv41_sparse_attn_wmma<<<wgrid, 256, kWmmaSmem, stream>>>(
            d_q_f32, d_kv_win_f32, d_ckv_f32, d_attn_sink, d_topk_idx, topk_cnt,
            T, H, D, pos0, win_base, sliding_window, scale, d_out_f32, ring_mode, bidir_end,
            d_orig_pos, orig_pos_offset, d_kv_batch, batch_pos0, d_ckv_codes, d_ckv_scales, d_page_table);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    dim3 grid((H + 7) / 8, T);
    k_dsv41_sparse_attn<<<grid, 256, 0, stream>>>(
        d_q_f32, d_kv_win_f32, d_ckv_f32, d_attn_sink, d_topk_idx, topk_cnt,
        T, H, D, pos0, win_base, sliding_window, scale, d_out_f32, ring_mode, bidir_end,
        d_orig_pos, orig_pos_offset, d_kv_batch, batch_pos0, d_ckv_codes, d_ckv_scales, d_page_table);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsv41_sparse_attn_ex(
    const float* d_q_f32, const float* d_kv_win_f32, const float* d_ckv_f32,
    const float* d_attn_sink, const int32_t* d_topk_idx, int topk_cnt,
    int T, int H, int D, int pos0, int win_base, int sliding_window,
    float scale, float* d_out_f32, bool ring_mode, int bidir_end, cudaStream_t stream
) {
    launch_dsv41_sparse_attn_fast(
        d_q_f32, d_kv_win_f32, d_ckv_f32, d_attn_sink, d_topk_idx, topk_cnt,
        T, H, D, pos0, win_base, sliding_window, scale, d_out_f32,
        ring_mode, bidir_end, nullptr, nullptr, 0, stream);
}

void launch_dsv41_sparse_attn(
    const float* d_q_f32, const float* d_kv_win_f32, const float* d_ckv_f32,
    const float* d_attn_sink, const int32_t* d_topk_idx, int topk_cnt,
    int T, int H, int D, int pos0, int win_base, int sliding_window,
    float scale, float* d_out_f32, cudaStream_t stream
) {
    launch_dsv41_sparse_attn_fast(
        d_q_f32, d_kv_win_f32, d_ckv_f32, d_attn_sink, d_topk_idx, topk_cnt,
        T, H, D, pos0, win_base, sliding_window, scale, d_out_f32,
        false, -1, nullptr, nullptr, 0, stream);
}

// ============================================================================
// 8. MoE Router + Shared + Routed Batched/Pipelined Execution
// ============================================================================

__global__ void k_dsv41_moe_route(
    const half* __restrict__ scores_raw,     // [T, E] (x @ gate_w.T)
    const float* __restrict__ bias,          // [E] text router bias
    const float* __restrict__ bias_vl,       // [E] optional vision router bias
    const uint8_t* __restrict__ is_vis,      // [T] optional 1=vision token, 0=text
    float routed_scale,
    int T, int E, int top_k,
    int32_t* __restrict__ out_idx,           // [T, top_k]
    float* __restrict__ out_w                // [T, top_k]
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const half* srow = scores_raw + static_cast<size_t>(t) * E;
    const float* bptr = (bias_vl && is_vis && is_vis[t]) ? bias_vl : bias;

    // 1 CTA per token, up to 384 experts -> each thread handles up to 2 experts in registers!
    float sc[2] = {-1e30f, -1e30f};
    float bs[2] = {-1e30f, -1e30f};
    for (int j = 0; j < 2; ++j) {
        const int e = tid + j * 256;
        if (e < E) {
            const float v = __half2float(srow[e]);
            const float sp = (v > 20.0f) ? v : log1pf(expf(v));
            sc[j] = sqrtf(fmaxf(sp, 0.0f));
            bs[j] = sc[j] + bptr[e];
        }
    }

    __shared__ float s_bval[256];
    __shared__ float s_raw[256];
    __shared__ int s_idx[256];
    float w_sel[8];
    float wsum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const bool pick1 = (bs[1] > bs[0]);
        s_bval[tid] = pick1 ? bs[1] : bs[0];
        s_raw[tid]  = pick1 ? sc[1] : sc[0];
        s_idx[tid]  = pick1 ? (tid + 256) : tid;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (s_bval[tid + s] > s_bval[tid] ||
                    (s_bval[tid + s] == s_bval[tid] && s_idx[tid + s] < s_idx[tid])) {
                    s_bval[tid] = s_bval[tid + s];
                    s_raw[tid]  = s_raw[tid + s];
                    s_idx[tid]  = s_idx[tid + s];
                }
            }
            __syncthreads();
        }
        const int win_e = s_idx[0];
        if (tid == 0) {
            out_idx[static_cast<size_t>(t) * top_k + k] = win_e;
            w_sel[k] = s_raw[0];
            wsum += s_raw[0];
        }
        if (win_e == tid) bs[0] = -1e30f;
        else if (win_e == tid + 256) bs[1] = -1e30f;
        __syncthreads();
    }
    if (tid == 0) {
        const float norm = routed_scale / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_w[static_cast<size_t>(t) * top_k + k] = w_sel[k] * norm;
        }
    }
}

// Fast T-tiled 1-warp-per-expert FP16 GEMV for MoE routing (reads gate_w [E, H] ONCE across T <= 8).
template <int MAX_T>
__global__ __launch_bounds__(128)
void k_dsv41_moe_route_gemv(
    const half* __restrict__ x,      // [T, H]
    const half* __restrict__ gate_w, // [E, H]
    int T, int H, int E,
    half* __restrict__ scores        // [T, E]
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp;
    if (e >= E) return;

    const int vec_n = H >> 3; // H / 8 (uint4 = 8 halfs)
    const uint4* w8 = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(e) * H);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = lane; i < vec_n; i += 32) {
        const uint4 wv = __ldg(w8 + i);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const uint4 xv = __ldg(x8 + static_cast<size_t>(t) * vec_n + i);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 w0 = __half22float2(wh[0]), x0 = __half22float2(xh[0]);
                float2 w1 = __half22float2(wh[1]), x1 = __half22float2(xh[1]);
                float2 w2 = __half22float2(wh[2]), x2 = __half22float2(xh[2]);
                float2 w3 = __half22float2(wh[3]), x3 = __half22float2(xh[3]);
                acc[t] += w0.x * x0.x + w0.y * x0.y + w1.x * x1.x + w1.y * x1.y
                        + w2.x * x2.x + w2.y * x2.y + w3.x * x3.x + w3.y * x3.y;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float ws = warp_sum_f32(acc[t]);
            if (lane == 0) scores[static_cast<size_t>(t) * E + e] = __float2half(ws);
        }
    }
}

void launch_dsv41_moe_route(
    cublasHandle_t cublas, const half* d_x_f16, const half* d_gate_w_f16,
    const float* d_gate_bias, float routed_scale,
    int T, int H, int E, int top_k,
    int32_t* d_topk_idx, float* d_topk_w, half* d_scores_f16_scratch, cudaStream_t stream,
    const float* d_gate_bias_vl, const uint8_t* d_is_vision_tok
) {
    if (T <= 0) return;
    if (T == 1 && (H & 7) == 0) {
        const int grid = (E + 3) / 4;
        k_dsv41_moe_route_gemv<1><<<grid, 128, 0, stream>>>(d_x_f16, d_gate_w_f16, 1, H, E, d_scores_f16_scratch);
    } else {
        HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
        const float alpha_f = 1.0f, beta_f = 0.0f;
        HF_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            E, T, H, &alpha_f,
            d_gate_w_f16, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
            &beta_f, d_scores_f16_scratch, CUDA_R_16F, E,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    k_dsv41_moe_route<<<T, 256, 0, stream>>>(
        d_scores_f16_scratch, d_gate_bias, d_gate_bias_vl, d_is_vision_tok,
        routed_scale, T, E, top_k, d_topk_idx, d_topk_w);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_swiglu_clamp(
    const float* __restrict__ gate, // [M, inter]
    const float* __restrict__ up,   // [M, inter]
    float lim,
    half* __restrict__ out,         // [M, inter]
    size_t total
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = fminf(gate[i], lim);
    const float u = fmaxf(-lim, fminf(lim, up[i]));
    const float sg = g / (1.0f + expf(-g));
    out[i] = __float2half(sg * u);
}

__global__ void k_dsv41_gather_rows(
    const half* __restrict__ x_all,    // [T, H]
    const int32_t* __restrict__ rows,  // [M]
    int M, int H,
    half* __restrict__ x_exp           // [M, H]
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    x_exp[static_cast<size_t>(m) * H + d] = x_all[static_cast<size_t>(rows[m]) * H + d];
}

__global__ void k_dsv41_scatter_weighted_add(
    const float* __restrict__ y_exp,   // [M, H]
    const int32_t* __restrict__ rows,  // [M]
    const float* __restrict__ wts,     // [M]
    int M, int H,
    float* __restrict__ out_f32        // [T, H]
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    out_f32[static_cast<size_t>(rows[m]) * H + d] += wts[m] * y_exp[static_cast<size_t>(m) * H + d];
}

__global__ void k_dsv41_scatter_weighted_add_m1(
    const float* __restrict__ y_exp,
    float* __restrict__ out_row,
    float wt,
    int H
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < H) out_row[d] += wt * y_exp[d];
}

struct Dsv41M1BatchReduceArgs {
    int32_t rows[12];
    float   wts[12];
    int count;
};

__global__ void k_dsv41_batch_add_m1(
    const float* __restrict__ y_exp,
    float* __restrict__ out_f32,
    Dsv41M1BatchReduceArgs args,
    int T, int H
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    if (T == 1) {
        float acc = 0.0f;
        for (int i = 0; i < args.count; ++i) {
            acc += args.wts[i] * y_exp[static_cast<size_t>(i) * H + d];
        }
        out_f32[d] += acc;
    } else if (T <= 8) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < args.count; ++i) {
            acc[args.rows[i]] += args.wts[i] * y_exp[static_cast<size_t>(i) * H + d];
        }
        for (int t = 0; t < T; ++t) {
            if (acc[t] != 0.0f) out_f32[static_cast<size_t>(t) * H + d] += acc[t];
        }
    } else {
        for (int i = 0; i < args.count; ++i) {
            atomicAdd(&out_f32[static_cast<size_t>(args.rows[i]) * H + d],
                      args.wts[i] * y_exp[static_cast<size_t>(i) * H + d]);
        }
    }
}

void launch_dsv41_moe_forward(
    Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16, const int32_t* d_topk_idx, const float* d_topk_w,
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32, cudaStream_t stream,
    Dsv41PrefillColdHook cold_hook
) {
    if (T <= 0) return;
    if (T > ws.moe_cap_t) {
        throw std::runtime_error("launch_dsv41_moe_forward: T=" + std::to_string(T) +
                                 " exceeds ws.moe_cap_t=" + std::to_string(ws.moe_cap_t));
    }

    const size_t n_route = static_cast<size_t>(T) * top_k;
    HF_CUDA_CHECK(cudaEventRecord(ws.cold_done_events[0], stream));
    HF_CUDA_CHECK(cudaStreamWaitEvent(ws.copy_stream, ws.cold_done_events[0], 0));
    HF_CUDA_CHECK(cudaMemcpyAsync(ws.h_moe_idx, d_topk_idx, n_route * sizeof(int32_t), cudaMemcpyDeviceToHost, ws.copy_stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(ws.h_moe_wts, d_topk_w,   n_route * sizeof(float),   cudaMemcpyDeviceToHost, ws.copy_stream));

    // 1. Shared experts (batched w1+w3 for T <= 8; sliced at ws.moe_slice_t for large T)
    const int s_cap = (ws.moe_slice_t > 0) ? ws.moe_slice_t : T;
    if (T <= 8 && lw.shared_w1.bits == lw.shared_w3.bits) {
        Exl3GroupOp sop;
        sop.count = 2;
        sop.K = lw.shared_w1.in_features;
        sop.N = lw.shared_w1.out_features;
        sop.bits = lw.shared_w1.bits;
        sop.trellis[0] = lw.shared_w1.trellis; sop.suh[0] = lw.shared_w1.suh; sop.svh[0] = lw.shared_w1.svh;
        sop.x[0] = d_x_f16; sop.y_f32[0] = ws.moe_gate;
        sop.trellis[1] = lw.shared_w3.trellis; sop.suh[1] = lw.shared_w3.suh; sop.svh[1] = lw.shared_w3.svh;
        sop.x[1] = d_x_f16; sop.y_f32[1] = ws.moe_up;
        launch_exl3_group_linear(sop, ws.exl3_scratch, T, stream);
        k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(T) * inter + 255) / 256), 256, 0, stream>>>(
            ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(T) * inter);
        launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, lw.shared_w2, d_out_f32, nullptr, T, stream);
    } else {
        for (int t0 = 0; t0 < T; t0 += s_cap) {
            const int tb = std::min(s_cap, T - t0);
            const half* x_sub = d_x_f16 + static_cast<size_t>(t0) * H;
            float* o_sub      = d_out_f32 + static_cast<size_t>(t0) * H;
            launch_exl3_linear(x_sub, ws.exl3_scratch, lw.shared_w1, ws.moe_gate, nullptr, tb, stream);
            launch_exl3_linear(x_sub, ws.exl3_scratch, lw.shared_w3, ws.moe_up,   nullptr, tb, stream);
            k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(tb) * inter + 255) / 256), 256, 0, stream>>>(
                ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(tb) * inter);
            launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, lw.shared_w2, o_sub, nullptr, tb, stream);
        }
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(ws.copy_stream));

    // Bucket-sort without heap allocs
    const int E = lw.num_experts;
    std::fill_n(ws.cpu_counts, E, 0);
    for (size_t i = 0; i < n_route; ++i) {
        const int e = ws.h_moe_idx[i];
        if (e >= 0 && e < E) ++ws.cpu_counts[e];
    }
    if (lw.expert_hits.size() == static_cast<size_t>(E) &&
        (T <= 64 || std::getenv("NEFON_DSV41_PREFILL_HITS") != nullptr)) {
        for (int e = 0; e < E; ++e) {
            if (ws.cpu_counts[e] > 0) lw.expert_hits[e] += static_cast<uint32_t>(ws.cpu_counts[e]);
        }
    }
    ws.cpu_offs[0] = 0;
    for (int e = 0; e < E; ++e) ws.cpu_offs[e + 1] = ws.cpu_offs[e] + ws.cpu_counts[e];
    std::memcpy(ws.cpu_cur, ws.cpu_offs, static_cast<size_t>(E) * sizeof(int));
    bool any_multi = false;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int e = ws.h_moe_idx[static_cast<size_t>(t) * top_k + k];
            if (e >= 0 && e < E) {
                const int pos = ws.cpu_cur[e]++;
                ws.h_moe_rows_flat[pos] = t;
                ws.h_moe_wts_flat[pos]  = ws.h_moe_wts[static_cast<size_t>(t) * top_k + k];
            }
        }
    }
    for (int e = 0; e < E; ++e) {
        if (ws.cpu_counts[e] > 1) { any_multi = true; break; }
    }
    const int total_pairs = ws.cpu_offs[E];
    if (any_multi && total_pairs > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(ws.d_moe_rows, ws.h_moe_rows_flat,
                                      static_cast<size_t>(total_pairs) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(ws.d_moe_wts, ws.h_moe_wts_flat,
                                      static_cast<size_t>(total_pairs) * sizeof(float),   cudaMemcpyHostToDevice, stream));
    }

    int n_vram = 0, n_lru_hit = 0, n_cold = 0;
    int lru_hit_slots[Dsv41GpuExpertLru::kMaxExperts];
    for (int e = 0; e < E; ++e) {
        if (ws.cpu_counts[e] == 0) continue;
        if (lw.expert_vram_ptrs[e] != nullptr) {
            ws.cpu_vram_list[n_vram++] = e;
        } else {
            const int ls = ws.lru.touch_slot(lw.layer_id, e);
            if (ls >= 0) {
                ws.cpu_lru_hit_list[n_lru_hit] = e;
                ws.cpu_lru_hit_ptrs[n_lru_hit] = ws.lru.slot_ptr(ls);
                lru_hit_slots[n_lru_hit] = ls;
                ++n_lru_hit;
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ws.lru.ready_events[ls], 0));
            } else if (lw.expert_host_ptrs[e] != nullptr) {
                ws.cpu_cold_list[n_cold++] = e;
            }
        }
    }

    if (cold_hook.on_cold_ready != nullptr) {
        uint8_t skip_cold[Dsv41GpuExpertLru::kMaxExperts] = {};
        cold_hook.on_cold_ready(cold_hook.ctx, n_cold, skip_cold);
        int kept = 0;
        for (int ci = 0; ci < n_cold; ++ci) {
            if (!skip_cold[ci]) ws.cpu_cold_list[kept++] = ws.cpu_cold_list[ci];
        }
        n_cold = kept;
    }
    if (T > 32 && n_cold > 1) {
        std::sort(ws.cpu_cold_list, ws.cpu_cold_list + n_cold,
                  [&](int a, int b) { return ws.cpu_counts[a] > ws.cpu_counts[b]; });
    }

    const bool use_lru_dma = (ws.lru.capacity > 0);
    const int safe_lru_avail = std::max(0, ws.lru.capacity - n_lru_hit);
    if (T > 128 && n_vram > 1) {
        std::sort(ws.cpu_vram_list, ws.cpu_vram_list + n_vram,
                  [&](int a, int b) { return ws.cpu_counts[a] > ws.cpu_counts[b]; });
    }
    const int init_cap = (T > 128) ? 64 : 32;
    const int lru_n_init = (use_lru_dma && safe_lru_avail > 0) ? std::min(n_cold, std::min(safe_lru_avail, init_cap)) : 0;
    if (n_cold > 0) {
        if (use_lru_dma && lru_n_init > 0) {
            // Issue initial lookahead wave directly into non-colliding LRU slots
            const int n_init = lru_n_init;
            for (int ci = 0; ci < n_init; ++ci) {
                const int e = ws.cpu_cold_list[ci];
                const int slot = ws.lru.acquire_slot(lw.layer_id, e);
                ws.cpu_cold_slots[ci] = slot;
                HF_CUDA_CHECK(cudaStreamWaitEvent(ws.copy_stream, ws.lru.done_events[slot], 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.lru.slot_ptr(slot), lw.expert_host_ptrs[e],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[slot], ws.copy_stream));
            }
        } else if (!use_lru_dma) {
            const int n_stage = std::min(n_cold, Dsv41DeviceWorkspace::kMaxStageSlots);
            for (int ci = 0; ci < n_stage; ++ci) {
                const int e = ws.cpu_cold_list[ci];
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.cold_stage_slots[ci], lw.expert_host_ptrs[e],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.cold_stage_events[ci], ws.copy_stream));
            }
        }
    }

    auto run_expert_on_base = [&](int e, const uint8_t* base_ptr) {
        Exl3Linear w1, w3, w2;
        lw.expert_layout.build_views(base_ptr, w1, w3, w2);
        const int M_tot = ws.cpu_counts[e];
        const int off0 = ws.cpu_offs[e];
        if (M_tot == 1) {
            const int row0 = ws.h_moe_rows_flat[off0];
            const float wt0 = ws.h_moe_wts_flat[off0];
            const half* x_m1 = d_x_f16 + static_cast<size_t>(row0) * H;
            launch_exl3_linear(x_m1, ws.exl3_scratch, w1, ws.moe_gate, nullptr, 1, stream);
            launch_exl3_linear(x_m1, ws.exl3_scratch, w3, ws.moe_up,   nullptr, 1, stream);
            k_dsv41_swiglu_clamp<<<(inter + 255) / 256, 256, 0, stream>>>(
                ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, inter);
            launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, w2, ws.moe_y_exp, nullptr, 1, stream);
            k_dsv41_scatter_weighted_add_m1<<<(H + 255) / 256, 256, 0, stream>>>(
                ws.moe_y_exp, d_out_f32 + static_cast<size_t>(row0) * H, wt0, H);
            return;
        }
        for (int m0 = 0; m0 < M_tot; m0 += s_cap) {
            const int M = std::min(s_cap, M_tot - m0);
            const int32_t* d_rows_e = ws.d_moe_rows + off0 + m0;
            const float*   d_wts_e  = ws.d_moe_wts  + off0 + m0;
            dim3 ggrid((H + 255) / 256, M);
            k_dsv41_gather_rows<<<ggrid, 256, 0, stream>>>(d_x_f16, d_rows_e, M, H, ws.moe_x_exp);
            launch_exl3_linear(ws.moe_x_exp, ws.exl3_scratch, w1, ws.moe_gate, nullptr, M, stream);
            launch_exl3_linear(ws.moe_x_exp, ws.exl3_scratch, w3, ws.moe_up,   nullptr, M, stream);
            k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(M) * inter + 255) / 256), 256, 0, stream>>>(
                ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(M) * inter);
            launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, w2, ws.moe_y_exp, nullptr, M, stream);
            k_dsv41_scatter_weighted_add<<<ggrid, 256, 0, stream>>>(ws.moe_y_exp, d_rows_e, d_wts_e, M, H, d_out_f32);
        }
    };

    ws.stat_vram_hits += n_vram;
    ws.stat_lru_hits += n_lru_hit;
    ws.stat_cold_misses += n_cold;

    struct ResM1 { int e; const uint8_t* ptr; int row0; float wt0; };
    struct ResMK { int e; const uint8_t* ptr; int M; int off0; };
    ResM1 res_m1[Dsv41GpuExpertLru::kMaxExperts];
    ResMK res_mk[Dsv41GpuExpertLru::kMaxExperts];
    int n_res_m1 = 0, n_res_mk = 0;
    static const bool batch_any_t = !(std::getenv("NEFON_DSV41_PREFILL_NO_BATCH_RES") && std::getenv("NEFON_DSV41_PREFILL_NO_BATCH_RES")[0] == '1');
    if ((batch_any_t || T <= 128) && s_cap >= 64 &&
        lw.expert_layout.bits_w1 == lw.expert_layout.bits_w3 &&
        (lw.expert_layout.in_features & 127) == 0 && (lw.expert_layout.inter_features & 127) == 0) {
        for (int i = 0; i < n_vram; ++i) {
            const int e = ws.cpu_vram_list[i];
            const int mc = ws.cpu_counts[e];
            if (mc == 1) {
                const int off0 = ws.cpu_offs[e];
                res_m1[n_res_m1++] = {e, lw.expert_vram_ptrs[e], ws.h_moe_rows_flat[off0], ws.h_moe_wts_flat[off0]};
            } else if (mc <= 8) {
                res_mk[n_res_mk++] = {e, lw.expert_vram_ptrs[e], mc, ws.cpu_offs[e]};
            } else {
                run_expert_on_base(e, lw.expert_vram_ptrs[e]);
            }
        }
        for (int i = 0; i < n_lru_hit; ++i) {
            const int e = ws.cpu_lru_hit_list[i];
            const int mc = ws.cpu_counts[e];
            if (mc == 1) {
                const int off0 = ws.cpu_offs[e];
                res_m1[n_res_m1++] = {e, ws.cpu_lru_hit_ptrs[i], ws.h_moe_rows_flat[off0], ws.h_moe_wts_flat[off0]};
            } else if (mc <= 8) {
                res_mk[n_res_mk++] = {e, ws.cpu_lru_hit_ptrs[i], mc, ws.cpu_offs[e]};
            } else {
                run_expert_on_base(e, ws.cpu_lru_hit_ptrs[i]);
            }
        }
        // Batched execution for M >= 2 experts grouped by M_tot (T=2..8 DSpark / small-batch)
        const int mv_cap = std::min(T, 8);
        ResMK grp[Dsv41GpuExpertLru::kMaxExperts];
        for (int mv = 2; mv <= mv_cap; ++mv) {
            int n_grp = 0;
            for (int ri = 0; ri < n_res_mk; ++ri) if (res_mk[ri].M == mv) grp[n_grp++] = res_mk[ri];
            if (n_grp == 0) continue;
            const int max_e = std::min(12, s_cap / mv);
            for (int g0 = 0; g0 < n_grp; g0 += max_e) {
                const int ecnt = std::min(max_e, n_grp - g0);
                if (ecnt == 1) { run_expert_on_base(grp[g0].e, grp[g0].ptr); continue; }
                Exl3GroupOp g13, g2;
                g13.count = 2 * ecnt; g13.K = H; g13.N = inter; g13.bits = lw.expert_layout.bits_w1;
                g2.count  = ecnt;     g2.K  = inter; g2.N = H;   g2.bits  = lw.expert_layout.bits_w2;
                const int tot_rows = ecnt * mv;
                int x_off = 0;
                for (int i = 0; i < ecnt; ++i) {
                    const auto& rm = grp[g0 + i];
                    k_dsv41_gather_rows<<<dim3((H + 255) / 256, mv), 256, 0, stream>>>(
                        d_x_f16, ws.d_moe_rows + rm.off0, mv, H, ws.moe_x_exp + static_cast<size_t>(x_off) * H);
                    Exl3Linear w1, w3, w2;
                    lw.expert_layout.build_views(rm.ptr, w1, w3, w2);
                    const half* xm = ws.moe_x_exp + static_cast<size_t>(x_off) * H;
                    g13.trellis[i] = w1.trellis; g13.suh[i] = w1.suh; g13.svh[i] = w1.svh;
                    g13.x[i] = xm; g13.y_f32[i] = ws.moe_gate + static_cast<size_t>(x_off) * inter;
                    g13.trellis[ecnt + i] = w3.trellis; g13.suh[ecnt + i] = w3.suh; g13.svh[ecnt + i] = w3.svh;
                    g13.x[ecnt + i] = xm; g13.y_f32[ecnt + i] = ws.moe_up + static_cast<size_t>(x_off) * inter;
                    g2.trellis[i] = w2.trellis; g2.suh[i] = w2.suh; g2.svh[i] = w2.svh;
                    g2.x[i] = ws.moe_inter_h + static_cast<size_t>(x_off) * inter;
                    g2.y_f32[i] = ws.moe_y_exp + static_cast<size_t>(x_off) * H;
                    x_off += mv;
                }
                launch_exl3_group_linear(g13, ws.exl3_scratch, mv, stream);
                k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(tot_rows) * inter + 255) / 256), 256, 0, stream>>>(
                    ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(tot_rows) * inter);
                launch_exl3_group_linear(g2, ws.exl3_scratch, mv, stream);
                x_off = 0;
                for (int i = 0; i < ecnt; ++i) {
                    const auto& rm = grp[g0 + i];
                    k_dsv41_scatter_weighted_add<<<dim3((H + 255) / 256, mv), 256, 0, stream>>>(
                        ws.moe_y_exp + static_cast<size_t>(x_off) * H, ws.d_moe_rows + rm.off0, ws.d_moe_wts + rm.off0, mv, H, d_out_f32);
                    x_off += mv;
                }
            }
        }
        for (int b0 = 0; b0 < n_res_m1; b0 += 12) {
            const int cnt = std::min(12, n_res_m1 - b0);
            Exl3GroupOp g13, g2;
            g13.count = 2 * cnt;
            g13.K = H;
            g13.N = inter;
            g13.bits = lw.expert_layout.bits_w1;
            g2.count = cnt;
            g2.K = inter;
            g2.N = H;
            g2.bits = lw.expert_layout.bits_w2;
            Dsv41M1BatchReduceArgs rargs{};
            rargs.count = cnt;
            for (int i = 0; i < cnt; ++i) {
                const auto& rm = res_m1[b0 + i];
                Exl3Linear w1, w3, w2;
                lw.expert_layout.build_views(rm.ptr, w1, w3, w2);
                const half* xm = d_x_f16 + static_cast<size_t>(rm.row0) * H;
                g13.trellis[i] = w1.trellis; g13.suh[i] = w1.suh; g13.svh[i] = w1.svh;
                g13.x[i] = xm; g13.y_f32[i] = ws.moe_gate + static_cast<size_t>(i) * inter;
                g13.trellis[cnt + i] = w3.trellis; g13.suh[cnt + i] = w3.suh; g13.svh[cnt + i] = w3.svh;
                g13.x[cnt + i] = xm; g13.y_f32[cnt + i] = ws.moe_up + static_cast<size_t>(i) * inter;
                g2.trellis[i] = w2.trellis; g2.suh[i] = w2.suh; g2.svh[i] = w2.svh;
                g2.x[i] = ws.moe_inter_h + static_cast<size_t>(i) * inter;
                g2.y_f32[i] = ws.moe_y_exp + static_cast<size_t>(i) * H;
                rargs.rows[i] = rm.row0;
                rargs.wts[i] = rm.wt0;
            }
            launch_exl3_group_linear(g13, ws.exl3_scratch, 1, stream);
            k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(cnt) * inter + 255) / 256), 256, 0, stream>>>(
                ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(cnt) * inter);
            launch_exl3_group_linear(g2, ws.exl3_scratch, 1, stream);
            k_dsv41_batch_add_m1<<<(H + 255) / 256, 256, 0, stream>>>(ws.moe_y_exp, d_out_f32, rargs, T, H);
        }
    } else {
        for (int i = 0; i < n_vram; ++i) {
            const int e = ws.cpu_vram_list[i];
            run_expert_on_base(e, lw.expert_vram_ptrs[e]);
        }
        for (int i = 0; i < n_lru_hit; ++i) {
            run_expert_on_base(ws.cpu_lru_hit_list[i], ws.cpu_lru_hit_ptrs[i]);
        }
    }

    for (int i = 0; i < n_lru_hit; ++i) {
        HF_CUDA_CHECK(cudaEventRecord(ws.lru.done_events[lru_hit_slots[i]], stream));
    }

    if (use_lru_dma && n_cold > 0) {
        const int n_init = (lru_n_init > 0) ? lru_n_init : std::min(n_cold, std::min(ws.lru.capacity, 32));
        if (lru_n_init == 0) {
            for (int ci = 0; ci < n_init; ++ci) {
                const int e = ws.cpu_cold_list[ci];
                const int slot = ws.lru.acquire_slot(lw.layer_id, e);
                ws.cpu_cold_slots[ci] = slot;
                HF_CUDA_CHECK(cudaStreamWaitEvent(ws.copy_stream, ws.lru.done_events[slot], 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.lru.slot_ptr(slot), lw.expert_host_ptrs[e],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[slot], ws.copy_stream));
            }
        }
        for (int ci = 0; ci < n_cold; ++ci) {
            const int slot = ws.cpu_cold_slots[ci];
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ws.lru.ready_events[slot], 0));
            run_expert_on_base(ws.cpu_cold_list[ci], ws.lru.slot_ptr(slot));
            HF_CUDA_CHECK(cudaEventRecord(ws.lru.done_events[slot], stream));
            const int nxt = ci + n_init;
            if (nxt < n_cold) {
                const int ne = ws.cpu_cold_list[nxt];
                const int nslot = ws.lru.acquire_slot(lw.layer_id, ne);
                ws.cpu_cold_slots[nxt] = nslot;
                HF_CUDA_CHECK(cudaStreamWaitEvent(ws.copy_stream, ws.lru.done_events[nslot], 0));
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.lru.slot_ptr(nslot), lw.expert_host_ptrs[ne],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[nslot], ws.copy_stream));
            }
        }
    } else {
        for (int ci = 0; ci < n_cold; ++ci) {
            const int slot = ci % Dsv41DeviceWorkspace::kMaxStageSlots;
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ws.cold_stage_events[slot], 0));
            run_expert_on_base(ws.cpu_cold_list[ci], ws.cold_stage_slots[slot]);
            const int nxt = ci + Dsv41DeviceWorkspace::kMaxStageSlots;
            if (nxt < n_cold) {
                HF_CUDA_CHECK(cudaEventRecord(ws.cold_done_events[slot], stream));
                HF_CUDA_CHECK(cudaStreamWaitEvent(ws.copy_stream, ws.cold_done_events[slot], 0));
                const int ne = ws.cpu_cold_list[nxt];
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.cold_stage_slots[slot], lw.expert_host_ptrs[ne],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.cold_stage_events[slot], ws.copy_stream));
            }
        }
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================

// ============================================================================
// 8b. Zero-Sync GPU-Resident MoE Routing & Bucketing (T <= 8) + Pre-Gate DMA
// ============================================================================

struct Dsv41DevLayoutOffs {
    size_t off_w1_tr, off_w1_suh, off_w1_svh;
    size_t off_w3_tr, off_w3_suh, off_w3_svh;
    size_t off_w2_tr, off_w2_suh, off_w2_svh;
};

__global__ void k_dsv41_resolve_moe_dev(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint8_t* const* __restrict__ expert_ptrs,
    const uint8_t* __restrict__ is_static,
    uint32_t* __restrict__ expert_hits,
    const half* __restrict__ d_x_f16,
    half* __restrict__ moe_x_exp,
    float* __restrict__ moe_gate,
    float* __restrict__ moe_up,
    half* __restrict__ moe_inter_h,
    float* __restrict__ moe_y_exp,
    Dsv41DevLayoutOffs lay,
    int T, int top_k, int E, int H, int inter,
    Dsv41DevMoePlan* __restrict__ plan,
    Dsv41DevMoeMiss* __restrict__ miss,
    const int32_t* __restrict__ d_exact_prefix,
    const Dsv41DeviceWorkspace::TailSkipCfg* __restrict__ d_tail_skip,
    bool fill_flat
) {
    __shared__ int16_t s_e2u[Dsv41GpuExpertLru::kMaxExperts];
    __shared__ int32_t s_u_exp[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_u_cnt[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_u_off[Dsv41DevMoePlan::kMaxRoutes + 1];
    __shared__ int32_t s_u_cur[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_rows[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ float   s_wts[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_b_u[2][Dsv41DevMoePlan::kLegacyRoutes];
    __shared__ int32_t s_b_cnt[4];
    __shared__ int32_t s_f_u[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_f_off[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_f_m[Dsv41DevMoePlan::kMaxRoutes];
    __shared__ int32_t s_f_cnt;

    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_e2u[e] = -1;
    __syncthreads();

    if (tid == 0) {
        const float tail_frac = (d_tail_skip != nullptr && is_static != nullptr && top_k <= 16) ? d_tail_skip->frac : 0.0f;
        const int tail_min_keep = (d_tail_skip != nullptr) ? d_tail_skip->min_keep : 8;
        uint16_t keep_mask_row[32];
        float    renorm_row[32];
        const bool do_tail_skip = (tail_frac > 0.0f && T <= 32 && top_k <= 16 && tail_min_keep < top_k);
        if (do_tail_skip) {
            for (int t = 0; t < T; ++t) {
                int32_t ea[16];
                float   wa[16];
                int     ord[16];
                float sum_orig = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    ea[k] = topk_idx[t * top_k + k];
                    wa[k] = topk_w[t * top_k + k];
                    ord[k] = k;
                    if (ea[k] >= 0 && ea[k] < E) sum_orig += wa[k];
                }
                for (int i = 1; i < top_k; ++i) {
                    int key = ord[i];
                    int j = i - 1;
                    while (j >= 0 && (wa[ord[j]] < wa[key] || (wa[ord[j]] == wa[key] && ea[ord[j]] > ea[key]))) {
                        ord[j + 1] = ord[j];
                        --j;
                    }
                    ord[j + 1] = key;
                }
                const float w_thresh = tail_frac * sum_orig;
                uint16_t km = 0u;
                float sum_kept = 0.0f;
                for (int rk = 0; rk < top_k; ++rk) {
                    const int k = ord[rk];
                    const int e = ea[k];
                    if (e < 0 || e >= E) continue;
                    // TP4-consistent decision across all 4 GPUs: keep if top-min_keep, globally static in all 4 GPUs (bit 1), or w >= w_thresh.
                    const bool g_hot = ((is_static[e] & 2u) != 0u);
                    if (rk < tail_min_keep || g_hot || wa[k] >= w_thresh) {
                        km |= static_cast<uint16_t>(1u << k);
                        sum_kept += wa[k];
                    }
                }
                keep_mask_row[t] = km;
                renorm_row[t] = (sum_kept > 1e-8f) ? (sum_orig / sum_kept) : 1.0f;
            }
        }

        int n_uniq = 0;
        for (int t = 0; t < T; ++t) {
            const uint16_t km = do_tail_skip ? keep_mask_row[t] : 0xFFFFu;
            for (int k = 0; k < top_k; ++k) {
                if ((km & (1u << k)) == 0u) continue;
                const int e = topk_idx[t * top_k + k];
                if (e < 0 || e >= E) continue;
                int u = s_e2u[e];
                if (u < 0) {
                    u = n_uniq++;
                    s_e2u[e] = static_cast<int16_t>(u);
                    s_u_exp[u] = e;
                    s_u_cnt[u] = 0;
                }
                ++s_u_cnt[u];
            }
        }
        int tot_off = 0;
        for (int u = 0; u < n_uniq; ++u) {
            s_u_off[u] = tot_off;
            s_u_cur[u] = tot_off;
            tot_off += s_u_cnt[u];
        }
        s_u_off[n_uniq] = tot_off;
        for (int t = 0; t < T; ++t) {
            const uint16_t km = do_tail_skip ? keep_mask_row[t] : 0xFFFFu;
            const float rn = do_tail_skip ? renorm_row[t] : 1.0f;
            for (int k = 0; k < top_k; ++k) {
                if ((km & (1u << k)) == 0u) continue;
                const int e = topk_idx[t * top_k + k];
                if (e < 0 || e >= E) continue;
                const int u = s_e2u[e];
                const int p = s_u_cur[u]++;
                s_rows[p] = t;
                s_wts[p] = topk_w[t * top_k + k] * rn;
            }
        }

        s_b_cnt[0] = s_b_cnt[1] = s_b_cnt[2] = s_b_cnt[3] = 0;
        int f_cnt = 0;
        int f_pos = 0;
        const int exact_m = (d_exact_prefix != nullptr) ? *d_exact_prefix : T;
        int m_cnt = 0;
        int m_pos = 0;
        uint32_t vh = 0, lh = 0;
        uint32_t dirty_m = 0u;
        uint32_t g_skip = 0u;
        for (int u = 0; u < n_uniq; ++u) {
            const int e = s_u_exp[u];
            const int mc = s_u_cnt[u];
            const int uoff = s_u_off[u];
            const uint8_t* ptr = expert_ptrs[e];
            if (ptr != nullptr) {
                if (expert_hits != nullptr) {
                    uint32_t cert_mc = 0u;
                    for (int j = 0; j < mc; ++j) if (s_rows[uoff + j] < exact_m) ++cert_mc;
                    if (cert_mc > 0u) expert_hits[e] += cert_mc;
                }
                if (!is_static || (is_static[e] & 1u)) {
                    ++vh;
                } else {
                    if (miss != nullptr && lh < Dsv41DevMoeMiss::kMaxRoutes) miss->lru_hit_exp[lh] = e;
                    ++lh;
                }
                if (fill_flat) {
                    // Chunk mc > 8 into <=8-row flat_op entries so exl3_mma_flat_kernel (m16n8k16) handles T<=32 cleanly
                    for (int c0 = 0; c0 < mc; c0 += 8) {
                        const int cm = min(8, mc - c0);
                        s_f_u[f_cnt] = u;
                        s_f_off[f_cnt] = f_pos;
                        s_f_m[f_cnt] = cm;
                        for (int j = 0; j < cm; ++j) {
                            plan->flat_op.tok_row[f_pos] = s_rows[uoff + c0 + j];
                            plan->flat_op.exp_of_row[f_pos] = f_cnt;
                            plan->flat_op.row_wt[f_pos] = s_wts[uoff + c0 + j];
                            ++f_pos;
                        }
                        ++f_cnt;
                    }
                } else {
                    const int bi = (mc == 1) ? 0 : 1;
                    s_b_u[bi][s_b_cnt[bi]++] = u;
                }
            } else if (miss != nullptr) {
                const int min_row = s_rows[uoff];
                if (min_row >= exact_m && min_row < 32) {
                    dirty_m |= (1u << min_row);
                    ++g_skip;
                } else {
                    if (expert_hits != nullptr) {
                        uint32_t cert_mc = 0u;
                        for (int j = 0; j < mc; ++j) if (s_rows[uoff + j] < exact_m) ++cert_mc;
                        if (cert_mc > 0u) expert_hits[e] += cert_mc;
                    }
                    miss->miss_exp[m_cnt] = e;
                    miss->miss_off[m_cnt] = m_pos;
                    for (int j = 0; j < mc; ++j) {
                        miss->miss_rows[m_pos] = s_rows[uoff + j];
                        miss->miss_wts[m_pos]  = s_wts[uoff + j];
                        ++m_pos;
                    }
                    ++m_cnt;
                }
            }
        }
        if (dirty_m != 0u) {
            const uint32_t lsb = dirty_m & (~dirty_m + 1u);
            dirty_m |= (~(lsb - 1u)) & ((T < 32) ? ((1u << T) - 1u) : 0xFFFFFFFFu);
        }
        if (fill_flat) {
            s_f_cnt = f_cnt;
            plan->flat_op.num_exp = f_cnt;
            plan->flat_op.total_rows = f_pos;
        } else {
            s_f_cnt = 0;
            for (int bi = 0; bi < 4; ++bi) {
                const int c = s_b_cnt[bi];
                plan->n_exp[bi] = c;
                plan->op_13[bi].count = 2 * c;
                plan->op_2[bi].count  = c;
            }
        }
        if (miss != nullptr) {
            miss->miss_off[m_cnt] = m_pos;
            miss->miss_cnt = m_cnt;
            miss->n_vram_hit = vh;
            miss->n_lru_hit = lh;
            miss->dirty_mask = dirty_m;
            miss->ghost_skipped = g_skip;
        }
    }
    __syncthreads();

    // Populate Exl3FlatMoeOp expert pointers & CSR ranges in parallel (zero dummy rows, supports up to 192 chunks)
    if (fill_flat) {
        for (int fi = tid; fi < s_f_cnt; fi += blockDim.x) {
            const int u = s_f_u[fi];
            const uint8_t* ptr = expert_ptrs[s_u_exp[u]];
            plan->flat_op.w1_tr[fi]   = reinterpret_cast<const uint16_t*>(ptr + lay.off_w1_tr);
            plan->flat_op.w1_suh[fi]  = reinterpret_cast<const half*>(ptr + lay.off_w1_suh);
            plan->flat_op.w1_svh[fi]  = reinterpret_cast<const half*>(ptr + lay.off_w1_svh);
            plan->flat_op.w3_tr[fi]   = reinterpret_cast<const uint16_t*>(ptr + lay.off_w3_tr);
            plan->flat_op.w3_suh[fi]  = reinterpret_cast<const half*>(ptr + lay.off_w3_suh);
            plan->flat_op.w3_svh[fi]  = reinterpret_cast<const half*>(ptr + lay.off_w3_svh);
            plan->flat_op.w2_tr[fi]   = reinterpret_cast<const uint16_t*>(ptr + lay.off_w2_tr);
            plan->flat_op.w2_suh[fi]  = reinterpret_cast<const half*>(ptr + lay.off_w2_suh);
            plan->flat_op.w2_svh[fi]  = reinterpret_cast<const half*>(ptr + lay.off_w2_svh);
            plan->flat_op.row_off[fi] = s_f_off[fi];
            plan->flat_op.m_cnt[fi]   = s_f_m[fi];
        }
        return;
    }

    // Populate legacy Exl3DevGroupOp descriptors for 2 buckets (T=1 or opt-out NEFON_DSV41_FLAT_MOE=0, T <= 8 only)
    const int kBM[2] = {1, T};
    for (int bi = 0; bi < 2; ++bi) {
        const int cnt = s_b_cnt[bi];
        if (tid < cnt) {
            const int u = s_b_u[bi][tid];
            const int e = s_u_exp[u];
            const int mc = s_u_cnt[u];
            const int uoff = s_u_off[u];
            const uint8_t* ptr = expert_ptrs[e];
            const int M = kBM[bi];
            const half* xm = nullptr;
            if (bi == 0) {
                const int r0 = s_rows[uoff];
                plan->m1_row[tid] = r0;
                plan->m1_wt[tid]  = s_wts[uoff];
                xm = d_x_f16 + static_cast<size_t>(r0) * H;
            } else {
                const int base = tid * M;
                for (int j = 0; j < M; ++j) {
                    if (j < mc) {
                        plan->mk_rows[bi - 1][base + j] = s_rows[uoff + j];
                        plan->mk_wts[bi - 1][base + j]  = s_wts[uoff + j];
                    } else {
                        plan->mk_rows[bi - 1][base + j] = 0;
                        plan->mk_wts[bi - 1][base + j]  = 0.0f;
                    }
                }
                xm = moe_x_exp + static_cast<size_t>(base) * H;
            }
            const uint16_t* w1_tr = reinterpret_cast<const uint16_t*>(ptr + lay.off_w1_tr);
            const half*     w1_su = reinterpret_cast<const half*>(ptr + lay.off_w1_suh);
            const half*     w1_sv = reinterpret_cast<const half*>(ptr + lay.off_w1_svh);
            const uint16_t* w3_tr = reinterpret_cast<const uint16_t*>(ptr + lay.off_w3_tr);
            const half*     w3_su = reinterpret_cast<const half*>(ptr + lay.off_w3_suh);
            const half*     w3_sv = reinterpret_cast<const half*>(ptr + lay.off_w3_svh);
            const uint16_t* w2_tr = reinterpret_cast<const uint16_t*>(ptr + lay.off_w2_tr);
            const half*     w2_su = reinterpret_cast<const half*>(ptr + lay.off_w2_suh);
            const half*     w2_sv = reinterpret_cast<const half*>(ptr + lay.off_w2_svh);

            const size_t row_off = static_cast<size_t>(tid) * M;
            plan->op_13[bi].trellis[tid] = w1_tr;
            plan->op_13[bi].suh[tid]     = w1_su;
            plan->op_13[bi].svh[tid]     = w1_sv;
            plan->op_13[bi].x[tid]       = xm;
            plan->op_13[bi].y_f32[tid]   = moe_gate + row_off * inter;

            plan->op_13[bi].trellis[cnt + tid] = w3_tr;
            plan->op_13[bi].suh[cnt + tid]     = w3_su;
            plan->op_13[bi].svh[cnt + tid]     = w3_sv;
            plan->op_13[bi].x[cnt + tid]       = xm;
            plan->op_13[bi].y_f32[cnt + tid]   = moe_up + row_off * inter;

            plan->op_2[bi].trellis[tid] = w2_tr;
            plan->op_2[bi].suh[tid]     = w2_su;
            plan->op_2[bi].svh[tid]     = w2_sv;
            plan->op_2[bi].x[tid]       = moe_inter_h + row_off * inter;
            plan->op_2[bi].y_f32[tid]   = moe_y_exp + row_off * H;
        }
    }
}

__global__ void k_dsv41_swiglu_clamp_dev(
    const Dsv41DevMoePlan* __restrict__ plan, int bi, int M, int inter,
    const float* __restrict__ gate, const float* __restrict__ up, float lim, half* __restrict__ out
) {
    const int total = plan->n_exp[bi] * M * inter;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = fminf(gate[i], lim);
    const float u = fmaxf(-lim, fminf(lim, up[i]));
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void k_dsv41_gather_rows_dev(
    const Dsv41DevMoePlan* __restrict__ plan, int bi, int M, int H,
    const half* __restrict__ x_all, half* __restrict__ x_out
) {
    const int total_rows = plan->n_exp[bi] * M;
    const int r = blockIdx.y;
    const int d2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_rows || d2 * 2 >= H) return;
    const int src_r = plan->mk_rows[bi - 1][r];
    reinterpret_cast<half2*>(x_out + static_cast<size_t>(r) * H)[d2] =
        reinterpret_cast<const half2*>(x_all + static_cast<size_t>(src_r) * H)[d2];
}

__global__ void k_dsv41_batch_add_m1_dev(
    const Dsv41DevMoePlan* __restrict__ plan, int H,
    const float* __restrict__ y_exp, float* __restrict__ d_out
) {
    const int cnt = plan->n_exp[0];
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (cnt <= 0 || d >= H) return;
    for (int i = 0; i < cnt; ++i) {
        const int row = plan->m1_row[i];
        d_out[static_cast<size_t>(row) * H + d] += plan->m1_wt[i] * y_exp[static_cast<size_t>(i) * H + d];
    }
}

__global__ void k_dsv41_scatter_add_mk_dev(
    const Dsv41DevMoePlan* __restrict__ plan, int bi, int M, int H,
    const float* __restrict__ y_exp, float* __restrict__ d_out
) {
    const int total_rows = plan->n_exp[bi] * M;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (total_rows <= 0 || d >= H) return;
    const int32_t* rows = plan->mk_rows[bi - 1];
    const float*   wts  = plan->mk_wts[bi - 1];
    for (int r = 0; r < total_rows; ++r) {
        const float w = wts[r];
        if (w != 0.0f) {
            d_out[static_cast<size_t>(rows[r]) * H + d] += w * y_exp[static_cast<size_t>(r) * H + d];
        }
    }
}

void launch_dsv41_moe_pregate_issue(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    int n_routes, int max_prefetch,
    cudaStream_t compute_stream,
    float min_weight
) {
    if (!ws.dev_moe_ready || ws.lru.capacity < 64 || n_routes <= 0 || max_prefetch <= 0) return;
    cudaStream_t pfs = ws.prefetch_stream ? ws.prefetch_stream : ws.copy_stream;
    HF_CUDA_CHECK(cudaStreamSynchronize(pfs));
    int issued = 0;
    const int E = lw.num_experts;
    const int li = lw.layer_id;
    ws.pg_issued_layer = li;
    ws.pg_issued_cnt = 0;
    bool waited_moe = false;
    const int lim_n = std::min(n_routes, 64);
    for (int i = 0; i < lim_n && issued < max_prefetch; ++i) {
        const int e = ws.h_pg_idx[i];
        if (e < 0 || e >= E) continue;
        if (min_weight > 0.0f && ws.h_pg_w && ws.h_pg_w[i] < min_weight) continue;
        if (lw.expert_vram_ptrs[e] != nullptr) continue;
        if (lw.expert_host_ptrs[e] == nullptr) continue;
        if (ws.lru.peek_slot(li, e) >= 0) continue;
        // Skip duplicate in same pregate list (lru.peek_slot handles ones we already inserted above)
        int ev_l = -1, ev_e = -1;
        const int slot = ws.lru.acquire_slot_evict_skip(li, e, li, &ev_l, &ev_e);
        if (ev_l >= 0) ws.queue_ptr_patch(ev_l, ev_e, nullptr, compute_stream);
        ws.queue_ptr_patch(li, e, ws.lru.slot_ptr(slot), compute_stream);
        if (!waited_moe && ws.moe_done_recorded) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(pfs, ws.ev_moe_done, 0));
            waited_moe = true;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            ws.lru.slot_ptr(slot), lw.expert_host_ptrs[e],
            lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, pfs));
        HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[slot], pfs));
        if (ws.pg_issued_cnt < 16) ws.pg_issued_exp[ws.pg_issued_cnt++] = e;
        ++issued;
    }
    if (issued > 0) {
        HF_CUDA_CHECK(cudaEventRecord(ws.ev_pf_ready, pfs));
        ws.pf_pending = true;
        ws.stat_pg_issued += static_cast<uint64_t>(issued);
    }
}

bool dsv41_moe_dev_eligible(const Dsv41DeviceWorkspace& ws, const Dsv41DenseLayerWeights& lw, bool is_mtp, int T, int top_k) {
    const char* dm_env = std::getenv("NEFON_DSV41_DEV_MOE");
    if (dm_env && dm_env[0] == '0') return false;
    if (!ws.dev_moe_ready || T <= 0 || T > 32 || T * top_k > Dsv41DevMoePlan::kMaxRoutes) return false;
    if (lw.expert_layout.bits_w1 != lw.expert_layout.bits_w3) return false;
    if ((lw.expert_layout.in_features & 127) != 0 || (lw.expert_layout.inter_features & 127) != 0) return false;
    if (!is_mtp && ws.lru.capacity < 64 && !lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr) return false;
    return true;
}

void launch_dsv41_moe_dev_shared(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16,
    int T, int inter, float swiglu_limit,
    float* d_out_f32,
    cudaStream_t stream
) {
    bool fused_swiglu = false;
    if (lw.shared_w1.bits == lw.shared_w3.bits &&
        (lw.shared_w1.bits == 3 || lw.shared_w1.bits == 4 || lw.shared_w1.bits == 5 || lw.shared_w1.bits == 6) &&
        (lw.shared_w1.out_features & 127) == 0 && (lw.shared_w3.out_features & 127) == 0) {
        Exl3MultiProj6 mp{};
        mp.count = 2;
        mp.w[0] = &lw.shared_w1; mp.y_f32[0] = ws.moe_gate;
        mp.w[1] = &lw.shared_w3; mp.y_f32[1] = ws.moe_up;
        if (T <= 8 && lw.shared_w1.out_features == inter && lw.shared_w3.out_features == inter) {
            mp.fuse_silu_mul_out = ws.moe_inter_h;
            mp.fuse_silu_clamp   = swiglu_limit;
            fused_swiglu = true;
        }
        launch_exl3_multi_linear_kbit(d_x_f16, ws.exl3_scratch, mp, T, lw.shared_w1.bits, stream);
    } else if (lw.shared_w1.bits == lw.shared_w3.bits) {
        Exl3GroupOp sop;
        sop.count = 2; sop.K = lw.shared_w1.in_features; sop.N = lw.shared_w1.out_features; sop.bits = lw.shared_w1.bits;
        sop.trellis[0] = lw.shared_w1.trellis; sop.suh[0] = lw.shared_w1.suh; sop.svh[0] = lw.shared_w1.svh;
        sop.x[0] = d_x_f16; sop.y_f32[0] = ws.moe_gate;
        sop.trellis[1] = lw.shared_w3.trellis; sop.suh[1] = lw.shared_w3.suh; sop.svh[1] = lw.shared_w3.svh;
        sop.x[1] = d_x_f16; sop.y_f32[1] = ws.moe_up;
        launch_exl3_group_linear(sop, ws.exl3_scratch, T, stream);
    } else {
        launch_exl3_linear(d_x_f16, ws.exl3_scratch, lw.shared_w1, ws.moe_gate, nullptr, T, stream);
        launch_exl3_linear(d_x_f16, ws.exl3_scratch, lw.shared_w3, ws.moe_up,   nullptr, T, stream);
    }
    if (!fused_swiglu) {
        k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(T) * inter + 255) / 256), 256, 0, stream>>>(
            ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(T) * inter);
    }
    launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, lw.shared_w2, d_out_f32, nullptr, T, stream);
}

void launch_dsv41_moe_dev_resolve(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    bool is_mtp, int mtp_idx,
    const half* d_x_f16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    int T, int H, int inter, int top_k,
    cudaStream_t stream
) {
    const int E = lw.num_experts;
    const bool has_any_routed = !lw.expert_vram_ptrs.empty() &&
        (is_mtp ? (lw.expert_vram_ptrs[0] != nullptr)
                : (lw.expert_vram_ptrs[0] != nullptr || (!lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr)));
    if (!has_any_routed) return;
    const Dsv41DevLayoutOffs lay = {
        lw.expert_layout.off_w1_tr, lw.expert_layout.off_w1_suh, lw.expert_layout.off_w1_svh,
        lw.expert_layout.off_w3_tr, lw.expert_layout.off_w3_suh, lw.expert_layout.off_w3_svh,
        lw.expert_layout.off_w2_tr, lw.expert_layout.off_w2_suh, lw.expert_layout.off_w2_svh
    };
    const uint8_t* const* d_ptrs = is_mtp
        ? (ws.d_mtp_expert_ptrs + static_cast<size_t>(mtp_idx) * Dsv41GpuExpertLru::kMaxExperts)
        : (ws.d_expert_ptrs + static_cast<size_t>(lw.layer_id) * Dsv41GpuExpertLru::kMaxExperts);
    const uint8_t* d_stat = is_mtp ? nullptr
        : (ws.d_expert_is_static + static_cast<size_t>(lw.layer_id) * Dsv41GpuExpertLru::kMaxExperts);
    uint32_t* d_hits = is_mtp ? nullptr
        : (ws.d_expert_hits + static_cast<size_t>(lw.layer_id) * Dsv41GpuExpertLru::kMaxExperts);
    k_dsv41_resolve_moe_dev<<<1, 128, 0, stream>>>(
        d_topk_idx, d_topk_w, d_ptrs, d_stat, d_hits, d_x_f16,
        ws.moe_x_exp, ws.moe_gate, ws.moe_up, ws.moe_inter_h, ws.moe_y_exp,
        lay, T, top_k, E, H, inter, ws.d_moe_plan, is_mtp ? nullptr : ws.d_moe_miss,
        is_mtp ? nullptr : ws.d_exact_prefix, is_mtp ? nullptr : ws.d_tail_skip,
        (T >= 2) && (T > 8 || !(std::getenv("NEFON_DSV41_FLAT_MOE") && std::getenv("NEFON_DSV41_FLAT_MOE")[0] == '0')));
}

void launch_dsv41_moe_dev_shared_and_resolve(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    bool is_mtp, int mtp_idx,
    const half* d_x_f16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32,
    cudaStream_t stream
) {
    launch_dsv41_moe_dev_shared(ws, lw, d_x_f16, T, inter, swiglu_limit, d_out_f32, stream);
    launch_dsv41_moe_dev_resolve(ws, lw, is_mtp, mtp_idx, d_x_f16, d_topk_idx, d_topk_w, T, H, inter, top_k, stream);
}

void launch_dsv41_moe_dev_buckets(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    bool is_mtp,
    const half* d_x_f16,
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32,
    cudaStream_t stream
) {
    const bool has_any_routed = !lw.expert_vram_ptrs.empty() &&
        (is_mtp ? (lw.expert_vram_ptrs[0] != nullptr)
                : (lw.expert_vram_ptrs[0] != nullptr || (!lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr)));
    if (!has_any_routed) return;
    const int n_rt = T * top_k;
    const int b1 = lw.expert_layout.bits_w1;
    const int b2 = lw.expert_layout.bits_w2;
    const char* fm_env = std::getenv("NEFON_DSV41_FLAT_MOE");
    const bool use_flat = (T >= 2) && (T > 8 || !(fm_env && fm_env[0] == '0'));
    if (use_flat) {
        const int max_e = std::min(Exl3FlatMoeOp::kMaxExp, n_rt);
        const int max_r = std::min(Exl3FlatMoeOp::kMaxRows, n_rt);
        launch_exl3_flat_moe_dev(&ws.d_moe_plan->flat_op, d_x_f16, d_out_f32, ws.exl3_scratch,
                                 max_e, max_r, T, H, inter, b1, b2, swiglu_limit, stream);
        return;
    }
    {
        const int max_e = std::min(48, n_rt);
        launch_exl3_group_linear_dev(&ws.d_moe_plan->op_13[0], ws.exl3_scratch, 2 * max_e, H, inter, b1, 1, stream);
        k_dsv41_swiglu_clamp_dev<<<(max_e * inter + 255) / 256, 256, 0, stream>>>(
            ws.d_moe_plan, 0, 1, inter, ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h);
        launch_exl3_group_linear_dev(&ws.d_moe_plan->op_2[0], ws.exl3_scratch, max_e, inter, H, b2, 1, stream);
        k_dsv41_batch_add_m1_dev<<<(H + 255) / 256, 256, 0, stream>>>(ws.d_moe_plan, H, ws.moe_y_exp, d_out_f32);
    }
    if (T >= 2) {
        const int M = T;
        const int max_e = std::max(1, std::min(24, n_rt / 2));
        const int max_rows = max_e * M;
        k_dsv41_gather_rows_dev<<<dim3((H / 2 + 255) / 256, max_rows), 256, 0, stream>>>(
            ws.d_moe_plan, 1, M, H, d_x_f16, ws.moe_x_exp);
        launch_exl3_group_linear_dev(&ws.d_moe_plan->op_13[1], ws.exl3_scratch, 2 * max_e, H, inter, b1, M, stream);
        k_dsv41_swiglu_clamp_dev<<<(max_rows * inter + 255) / 256, 256, 0, stream>>>(
            ws.d_moe_plan, 1, M, inter, ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h);
        launch_exl3_group_linear_dev(&ws.d_moe_plan->op_2[1], ws.exl3_scratch, max_e, inter, H, b2, M, stream);
        k_dsv41_scatter_add_mk_dev<<<(H + 255) / 256, 256, 0, stream>>>(
            ws.d_moe_plan, 1, M, H, ws.moe_y_exp, d_out_f32);
    }
}

void launch_dsv41_moe_dev_drain_cold(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    const half* d_x_f16,
    int H, int inter, float swiglu_limit,
    float* d_out_f32,
    cudaStream_t stream,
    const uint8_t* cpu_skip_mask,
    bool copy_stream_synced
) {
    const int b1 = lw.expert_layout.bits_w1;
    if (!copy_stream_synced) {
        HF_CUDA_CHECK(cudaStreamSynchronize(ws.copy_stream));
    }
    ws.stat_vram_hits += ws.h_moe_miss->n_vram_hit;
    ws.stat_lru_hits  += ws.h_moe_miss->n_lru_hit;
    ws.stat_ghost_skipped += static_cast<uint64_t>(ws.h_moe_miss->ghost_skipped);
    ws.step_dirty_mask    |= ws.h_moe_miss->dirty_mask;
    const int n_lh = std::min<int>(static_cast<int>(ws.h_moe_miss->n_lru_hit), Dsv41DevMoeMiss::kMaxRoutes);
    for (int i = 0; i < n_lh; ++i) {
        const int he = ws.h_moe_miss->lru_hit_exp[i];
        ws.lru.touch_slot(lw.layer_id, he);
        if (ws.pg_issued_layer == lw.layer_id) {
            for (int j = 0; j < ws.pg_issued_cnt; ++j) {
                if (ws.pg_issued_exp[j] == he) { ++ws.stat_pg_hits; ws.pg_issued_exp[j] = -1; break; }
            }
        }
    }
    ws.pg_issued_layer = -1;
    const int n_miss = ws.h_moe_miss->miss_cnt;
    int gpu_ci[Dsv41DevMoeMiss::kMaxRoutes];
    int n_gpu = 0;
    for (int ci = 0; ci < n_miss; ++ci) {
        if (cpu_skip_mask && cpu_skip_mask[ci]) continue;
        gpu_ci[n_gpu++] = ci;
    }
    ws.stat_cold_misses += static_cast<uint64_t>(n_gpu);
    if (n_gpu > 0) {
        const int tot_m = ws.h_moe_miss->miss_off[n_miss];
        bool any_multi = false;
        for (int gi = 0; gi < n_gpu; ++gi) {
            const int ci = gpu_ci[gi];
            if (ws.h_moe_miss->miss_off[ci + 1] - ws.h_moe_miss->miss_off[ci] > 1) { any_multi = true; break; }
        }
        if (any_multi && tot_m > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(ws.d_moe_rows, ws.h_moe_miss->miss_rows, static_cast<size_t>(tot_m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(ws.d_moe_wts,  ws.h_moe_miss->miss_wts,  static_cast<size_t>(tot_m) * sizeof(float),   cudaMemcpyHostToDevice, stream));
        }
        const int li = lw.layer_id;
        const int n_init = std::min(n_gpu, 32);
        int c_slots[Dsv41DevMoeMiss::kMaxRoutes];
        for (int gi = 0; gi < n_init; ++gi) {
            const int e = ws.h_moe_miss->miss_exp[gpu_ci[gi]];
            if (lw.expert_host_ptrs[e] == nullptr) { c_slots[gi] = -1; continue; }
            int ev_l = -1, ev_e = -1;
            const int slot = ws.lru.acquire_slot_evict_skip(li, e, li, &ev_l, &ev_e);
            c_slots[gi] = slot;
            if (ev_l >= 0) ws.queue_ptr_patch(ev_l, ev_e, nullptr, stream);
            ws.queue_ptr_patch(li, e, ws.lru.slot_ptr(slot), stream);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                ws.lru.slot_ptr(slot), lw.expert_host_ptrs[e],
                lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
            HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[slot], ws.copy_stream));
        }
        for (int gi = 0; gi < n_gpu; ++gi) {
            const int slot = c_slots[gi];
            if (slot < 0) continue;
            const int ci = gpu_ci[gi];
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ws.lru.ready_events[slot], 0));
            const int off0 = ws.h_moe_miss->miss_off[ci];
            const int mc = ws.h_moe_miss->miss_off[ci + 1] - off0;
            Exl3Linear w1, w3, w2;
            lw.expert_layout.build_views(ws.lru.slot_ptr(slot), w1, w3, w2);
            const half* xm = (mc == 1) ? (d_x_f16 + static_cast<size_t>(ws.h_moe_miss->miss_rows[off0]) * H) : ws.moe_x_exp;
            if (mc > 1) {
                k_dsv41_gather_rows<<<dim3((H + 255) / 256, mc), 256, 0, stream>>>(
                    d_x_f16, ws.d_moe_rows + off0, mc, H, ws.moe_x_exp);
            }
            static const bool cold_fused_swiglu = !(std::getenv("NEFON_DSV41_COLD_FUSED_SWIGLU") && std::getenv("NEFON_DSV41_COLD_FUSED_SWIGLU")[0] == '0');
            if (cold_fused_swiglu && mc <= 8 && (inter & 127) == 0 && (H & 127) == 0 &&
                w1.bits == w3.bits && (b1 == 3 || b1 == 4 || b1 == 5 || b1 == 6)) {
                Exl3MultiProj6 mp{};
                mp.count = 2;
                mp.w[0] = &w1; mp.y_f32[0] = ws.moe_gate;
                mp.w[1] = &w3; mp.y_f32[1] = ws.moe_up;
                mp.fuse_silu_mul_out = ws.moe_inter_h;
                mp.fuse_silu_clamp   = swiglu_limit;
                launch_exl3_multi_linear_kbit(xm, ws.exl3_scratch, mp, mc, b1, stream);
            } else {
                Exl3GroupOp g13;
                g13.count = 2; g13.K = H; g13.N = inter; g13.bits = b1;
                g13.trellis[0] = w1.trellis; g13.suh[0] = w1.suh; g13.svh[0] = w1.svh; g13.x[0] = xm; g13.y_f32[0] = ws.moe_gate;
                g13.trellis[1] = w3.trellis; g13.suh[1] = w3.suh; g13.svh[1] = w3.svh; g13.x[1] = xm; g13.y_f32[1] = ws.moe_up;
                launch_exl3_group_linear(g13, ws.exl3_scratch, mc, stream);
                k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(mc) * inter + 255) / 256), 256, 0, stream>>>(
                    ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(mc) * inter);
            }
            launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, w2, ws.moe_y_exp, nullptr, mc, stream);
            if (mc == 1) {
                k_dsv41_scatter_weighted_add_m1<<<(H + 255) / 256, 256, 0, stream>>>(
                    ws.moe_y_exp, d_out_f32 + static_cast<size_t>(ws.h_moe_miss->miss_rows[off0]) * H,
                    ws.h_moe_miss->miss_wts[off0], H);
            } else {
                k_dsv41_scatter_weighted_add<<<dim3((H + 255) / 256, mc), 256, 0, stream>>>(
                    ws.moe_y_exp, ws.d_moe_rows + off0, ws.d_moe_wts + off0, mc, H, d_out_f32);
            }
            const int nxt = gi + n_init;
            if (nxt < n_gpu) {
                const int ne = ws.h_moe_miss->miss_exp[gpu_ci[nxt]];
                if (lw.expert_host_ptrs[ne] == nullptr) { c_slots[nxt] = -1; continue; }
                int ev_l = -1, ev_e = -1;
                const int nslot = ws.lru.acquire_slot_evict_skip(li, ne, li, &ev_l, &ev_e);
                c_slots[nxt] = nslot;
                if (ev_l >= 0) ws.queue_ptr_patch(ev_l, ev_e, nullptr, stream);
                ws.queue_ptr_patch(li, ne, ws.lru.slot_ptr(nslot), stream);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.lru.slot_ptr(nslot), lw.expert_host_ptrs[ne],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[nslot], ws.copy_stream));
            }
        }
    }
    HF_CUDA_CHECK(cudaEventRecord(ws.ev_moe_done, stream));
    ws.moe_done_recorded = true;
}

void launch_dsv41_moe_forward_dev(
    Dsv41DeviceWorkspace& ws,
    const Dsv41DenseLayerWeights& lw,
    bool is_mtp, int mtp_idx,
    const half* d_x_f16,
    const int32_t* d_topk_idx,
    const float* d_topk_w,
    int T, int H, int inter, int top_k, float swiglu_limit,
    float* d_out_f32,
    cudaStream_t stream
) {
    if (T <= 0) return;
    if (!dsv41_moe_dev_eligible(ws, lw, is_mtp, T, top_k)) {
        launch_dsv41_moe_forward(ws, lw, d_x_f16, d_topk_idx, d_topk_w, T, H, inter, top_k, swiglu_limit, d_out_f32, stream);
        return;
    }
    const int E = lw.num_experts;
    const bool has_any_routed = !lw.expert_vram_ptrs.empty() &&
        (is_mtp ? (lw.expert_vram_ptrs[0] != nullptr)
                : (lw.expert_vram_ptrs[0] != nullptr || (!lw.expert_host_ptrs.empty() && lw.expert_host_ptrs[0] != nullptr)));
    if (!is_mtp) {
        if (ws.pf_pending) {
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ws.ev_pf_ready, 0));
            ws.pf_pending = false;
        }
        ws.flush_ptr_patches(stream);
    }

    // 1. Shared experts (grouped w1+w3)
    if (lw.shared_w1.bits == lw.shared_w3.bits) {
        Exl3GroupOp sop;
        sop.count = 2; sop.K = lw.shared_w1.in_features; sop.N = lw.shared_w1.out_features; sop.bits = lw.shared_w1.bits;
        sop.trellis[0] = lw.shared_w1.trellis; sop.suh[0] = lw.shared_w1.suh; sop.svh[0] = lw.shared_w1.svh;
        sop.x[0] = d_x_f16; sop.y_f32[0] = ws.moe_gate;
        sop.trellis[1] = lw.shared_w3.trellis; sop.suh[1] = lw.shared_w3.suh; sop.svh[1] = lw.shared_w3.svh;
        sop.x[1] = d_x_f16; sop.y_f32[1] = ws.moe_up;
        launch_exl3_group_linear(sop, ws.exl3_scratch, T, stream);
    } else {
        launch_exl3_linear(d_x_f16, ws.exl3_scratch, lw.shared_w1, ws.moe_gate, nullptr, T, stream);
        launch_exl3_linear(d_x_f16, ws.exl3_scratch, lw.shared_w3, ws.moe_up,   nullptr, T, stream);
    }
    k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(T) * inter + 255) / 256), 256, 0, stream>>>(
        ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(T) * inter);
    launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, lw.shared_w2, d_out_f32, nullptr, T, stream);

    if (!has_any_routed) {
        if (!is_mtp) {
            HF_CUDA_CHECK(cudaEventRecord(ws.ev_moe_done, stream));
            ws.moe_done_recorded = true;
        }
        return;
    }

    // 2. Resolve routing & partition into M=1/2/4/8 buckets + miss list strictly on GPU
    const Dsv41DevLayoutOffs lay = {
        lw.expert_layout.off_w1_tr, lw.expert_layout.off_w1_suh, lw.expert_layout.off_w1_svh,
        lw.expert_layout.off_w3_tr, lw.expert_layout.off_w3_suh, lw.expert_layout.off_w3_svh,
        lw.expert_layout.off_w2_tr, lw.expert_layout.off_w2_suh, lw.expert_layout.off_w2_svh
    };
    const uint8_t* const* d_ptrs = is_mtp
        ? (ws.d_mtp_expert_ptrs + static_cast<size_t>(mtp_idx) * Dsv41GpuExpertLru::kMaxExperts)
        : (ws.d_expert_ptrs + static_cast<size_t>(lw.layer_id) * Dsv41GpuExpertLru::kMaxExperts);
    const uint8_t* d_stat = is_mtp ? nullptr
        : (ws.d_expert_is_static + static_cast<size_t>(lw.layer_id) * Dsv41GpuExpertLru::kMaxExperts);
    uint32_t* d_hits = is_mtp ? nullptr
        : (ws.d_expert_hits + static_cast<size_t>(lw.layer_id) * Dsv41GpuExpertLru::kMaxExperts);

    k_dsv41_resolve_moe_dev<<<1, 128, 0, stream>>>(
        d_topk_idx, d_topk_w, d_ptrs, d_stat, d_hits, d_x_f16,
        ws.moe_x_exp, ws.moe_gate, ws.moe_up, ws.moe_inter_h, ws.moe_y_exp,
        lay, T, top_k, E, H, inter, ws.d_moe_plan, is_mtp ? nullptr : ws.d_moe_miss,
        is_mtp ? nullptr : ws.d_exact_prefix, is_mtp ? nullptr : ws.d_tail_skip,
        (T >= 2) && (T > 8 || !(std::getenv("NEFON_DSV41_FLAT_MOE") && std::getenv("NEFON_DSV41_FLAT_MOE")[0] == '0')));

    if (!is_mtp) {
        HF_CUDA_CHECK(cudaEventRecord(ws.ev_resolve, stream));
        HF_CUDA_CHECK(cudaStreamWaitEvent(ws.copy_stream, ws.ev_resolve, 0));
        HF_CUDA_CHECK(cudaMemcpyAsync(ws.h_moe_miss, ws.d_moe_miss, sizeof(Dsv41DevMoeMiss), cudaMemcpyDeviceToHost, ws.copy_stream));
    }

    // 3. Immediately launch ALL resident buckets (M=1, 2, 4, 8) without waiting for host!
    const int b1 = lw.expert_layout.bits_w1;
    launch_dsv41_moe_dev_buckets(ws, lw, is_mtp, d_x_f16, T, H, inter, top_k, swiglu_limit, d_out_f32, stream);

    if (is_mtp) {
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return; // ZERO host sync!
    }

    // 4. Sync tiny miss packet (already landed while GPU executed Shared + resident buckets!)
    HF_CUDA_CHECK(cudaStreamSynchronize(ws.copy_stream));
    ws.stat_vram_hits     += ws.h_moe_miss->n_vram_hit;
    ws.stat_lru_hits      += ws.h_moe_miss->n_lru_hit;
    ws.stat_ghost_skipped += static_cast<uint64_t>(ws.h_moe_miss->ghost_skipped);
    ws.step_dirty_mask    |= ws.h_moe_miss->dirty_mask;
    const int n_lh = std::min<int>(static_cast<int>(ws.h_moe_miss->n_lru_hit), Dsv41DevMoeMiss::kMaxRoutes);
    for (int i = 0; i < n_lh; ++i) {
        const int he = ws.h_moe_miss->lru_hit_exp[i];
        ws.lru.touch_slot(lw.layer_id, he);
        if (ws.pg_issued_layer == lw.layer_id) {
            for (int j = 0; j < ws.pg_issued_cnt; ++j) {
                if (ws.pg_issued_exp[j] == he) { ++ws.stat_pg_hits; ws.pg_issued_exp[j] = -1; break; }
            }
        }
    }
    ws.pg_issued_layer = -1;
    const int n_miss = ws.h_moe_miss->miss_cnt;
    ws.stat_cold_misses += static_cast<uint64_t>(n_miss);

    if (n_miss > 0) {
        const int tot_m = ws.h_moe_miss->miss_off[n_miss];
        bool any_multi = false;
        for (int ci = 0; ci < n_miss; ++ci) {
            if (ws.h_moe_miss->miss_off[ci + 1] - ws.h_moe_miss->miss_off[ci] > 1) { any_multi = true; break; }
        }
        if (any_multi && tot_m > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(ws.d_moe_rows, ws.h_moe_miss->miss_rows, static_cast<size_t>(tot_m) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(ws.d_moe_wts,  ws.h_moe_miss->miss_wts,  static_cast<size_t>(tot_m) * sizeof(float),   cudaMemcpyHostToDevice, stream));
        }
        const int li = lw.layer_id;
        // Skip layer li when evicting so we never overwrite a slot that li's resident buckets are reading!
        const int n_init = std::min(n_miss, 32);
        int c_slots[Dsv41DevMoeMiss::kMaxRoutes];
        for (int ci = 0; ci < n_init; ++ci) {
            const int e = ws.h_moe_miss->miss_exp[ci];
            if (lw.expert_host_ptrs[e] == nullptr) { c_slots[ci] = -1; continue; }
            int ev_l = -1, ev_e = -1;
            const int slot = ws.lru.acquire_slot_evict_skip(li, e, li, &ev_l, &ev_e);
            c_slots[ci] = slot;
            if (ev_l >= 0) ws.queue_ptr_patch(ev_l, ev_e, nullptr, stream);
            ws.queue_ptr_patch(li, e, ws.lru.slot_ptr(slot), stream);
            HF_CUDA_CHECK(cudaMemcpyAsync(
                ws.lru.slot_ptr(slot), lw.expert_host_ptrs[e],
                lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
            HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[slot], ws.copy_stream));
        }
        for (int ci = 0; ci < n_miss; ++ci) {
            const int slot = c_slots[ci];
            if (slot < 0) continue;
            HF_CUDA_CHECK(cudaStreamWaitEvent(stream, ws.lru.ready_events[slot], 0));
            const int off0 = ws.h_moe_miss->miss_off[ci];
            const int mc = ws.h_moe_miss->miss_off[ci + 1] - off0;
            Exl3Linear w1, w3, w2;
            lw.expert_layout.build_views(ws.lru.slot_ptr(slot), w1, w3, w2);
            const half* xm = nullptr;
            if (mc == 1) {
                xm = d_x_f16 + static_cast<size_t>(ws.h_moe_miss->miss_rows[off0]) * H;
            } else {
                k_dsv41_gather_rows<<<dim3((H + 255) / 256, mc), 256, 0, stream>>>(
                    d_x_f16, ws.d_moe_rows + off0, mc, H, ws.moe_x_exp);
                xm = ws.moe_x_exp;
            }
            static const bool cold_fused_swiglu = !(std::getenv("NEFON_DSV41_COLD_FUSED_SWIGLU") && std::getenv("NEFON_DSV41_COLD_FUSED_SWIGLU")[0] == '0');
            if (cold_fused_swiglu && mc <= 8 && (inter & 127) == 0 && (H & 127) == 0 &&
                w1.bits == w3.bits && (b1 == 3 || b1 == 4 || b1 == 5 || b1 == 6)) {
                Exl3MultiProj6 mp{};
                mp.count = 2;
                mp.w[0] = &w1; mp.y_f32[0] = ws.moe_gate;
                mp.w[1] = &w3; mp.y_f32[1] = ws.moe_up;
                mp.fuse_silu_mul_out = ws.moe_inter_h;
                mp.fuse_silu_clamp   = swiglu_limit;
                launch_exl3_multi_linear_kbit(xm, ws.exl3_scratch, mp, mc, b1, stream);
            } else {
                Exl3GroupOp g13;
                g13.count = 2; g13.K = H; g13.N = inter; g13.bits = b1;
                g13.trellis[0] = w1.trellis; g13.suh[0] = w1.suh; g13.svh[0] = w1.svh; g13.x[0] = xm; g13.y_f32[0] = ws.moe_gate;
                g13.trellis[1] = w3.trellis; g13.suh[1] = w3.suh; g13.svh[1] = w3.svh; g13.x[1] = xm; g13.y_f32[1] = ws.moe_up;
                launch_exl3_group_linear(g13, ws.exl3_scratch, mc, stream);
                k_dsv41_swiglu_clamp<<<static_cast<unsigned>((static_cast<size_t>(mc) * inter + 255) / 256), 256, 0, stream>>>(
                    ws.moe_gate, ws.moe_up, swiglu_limit, ws.moe_inter_h, static_cast<size_t>(mc) * inter);
            }
            launch_exl3_linear(ws.moe_inter_h, ws.exl3_scratch, w2, ws.moe_y_exp, nullptr, mc, stream);
            if (mc == 1) {
                k_dsv41_scatter_weighted_add_m1<<<(H + 255) / 256, 256, 0, stream>>>(
                    ws.moe_y_exp, d_out_f32 + static_cast<size_t>(ws.h_moe_miss->miss_rows[off0]) * H,
                    ws.h_moe_miss->miss_wts[off0], H);
            } else {
                k_dsv41_scatter_weighted_add<<<dim3((H + 255) / 256, mc), 256, 0, stream>>>(
                    ws.moe_y_exp, ws.d_moe_rows + off0, ws.d_moe_wts + off0, mc, H, d_out_f32);
            }
            const int nxt = ci + n_init;
            if (nxt < n_miss) {
                const int ne = ws.h_moe_miss->miss_exp[nxt];
                if (lw.expert_host_ptrs[ne] == nullptr) { c_slots[nxt] = -1; continue; }
                int ev_l = -1, ev_e = -1;
                const int nslot = ws.lru.acquire_slot_evict_skip(li, ne, li, &ev_l, &ev_e);
                c_slots[nxt] = nslot;
                if (ev_l >= 0) ws.queue_ptr_patch(ev_l, ev_e, nullptr, stream);
                ws.queue_ptr_patch(li, ne, ws.lru.slot_ptr(nslot), stream);
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    ws.lru.slot_ptr(nslot), lw.expert_host_ptrs[ne],
                    lw.expert_layout.total_bytes, cudaMemcpyHostToDevice, ws.copy_stream));
                HF_CUDA_CHECK(cudaEventRecord(ws.lru.ready_events[nslot], ws.copy_stream));
            }
        }
    }
    HF_CUDA_CHECK(cudaEventRecord(ws.ev_moe_done, stream));
    ws.moe_done_recorded = true;
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 9. Engine Helpers: HC Mean Tap, Ring KV Write/Gather, Odd/Even Compressor, DSpark Markov+Conf
// ============================================================================

__global__ void k_dsv41_hc_mean(const float* __restrict__ h, float* __restrict__ out, int out_stride, int T, int H, int hc) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float* ht = h + static_cast<size_t>(t) * hc * H + d;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += ht[static_cast<size_t>(s) * H];
    out[static_cast<size_t>(t) * out_stride + d] = acc / static_cast<float>(hc);
}

void launch_dsv41_hc_mean(
    const float* d_h_f32, float* d_out_f32, int out_stride, int T, int H, int hc, cudaStream_t stream
) {
    if (T <= 0) return;
    dim3 grid((H + 255) / 256, T);
    k_dsv41_hc_mean<<<grid, 256, 0, stream>>>(d_h_f32, d_out_f32, out_stride, T, H, hc);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_write_ring(
    const float* __restrict__ kv, float* __restrict__ ring, int pos0,
    const int32_t* __restrict__ d_pos_ids, int T, int D, int win_cap
) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    const int gp = d_pos_ids ? d_pos_ids[t] : (pos0 + t);
    const int slot = gp & (win_cap - 1);
    ring[static_cast<size_t>(slot) * D + d] = kv[static_cast<size_t>(t) * D + d];
}

void launch_dsv41_write_ring(
    const float* d_kv_f32, float* d_ring_f32, int pos0, int T, int D, int win_cap,
    cudaStream_t stream, const int32_t* d_pos_ids
) {
    if (T <= 0) return;
    dim3 grid((D + 255) / 256, T);
    k_dsv41_write_ring<<<grid, 256, 0, stream>>>(d_kv_f32, d_ring_f32, pos0, d_pos_ids, T, D, win_cap);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_gather_ring(const float* __restrict__ ring, float* __restrict__ out, int start_pos, int n_rows, int D, int win_cap) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows || d >= D) return;
    const int slot = (start_pos + r) & (win_cap - 1);
    out[static_cast<size_t>(r) * D + d] = ring[static_cast<size_t>(slot) * D + d];
}

void launch_dsv41_gather_ring(
    const float* d_ring_f32, float* d_out_f32, int start_pos, int n_rows, int D, int win_cap, cudaStream_t stream
) {
    if (n_rows <= 0) return;
    dim3 grid((D + 255) / 256, n_rows);
    k_dsv41_gather_ring<<<grid, 256, 0, stream>>>(d_ring_f32, d_out_f32, start_pos, n_rows, D, win_cap);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_pool_saved_pair(
    const float* __restrict__ k0, const float* __restrict__ s0,
    const float* __restrict__ k1, const float* __restrict__ s1,
    float* __restrict__ out, int D
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float a0 = s0[d], a1 = s1[d];
    const float mx = fmaxf(a0, a1);
    const float e0 = expf(a0 - mx), e1 = expf(a1 - mx);
    const float inv = 1.0f / (e0 + e1);
    out[d] = k0[d] * (e0 * inv) + k1[d] * (e1 * inv);
}

void launch_dsv41_compress_step_ratio2(
    cublasHandle_t cublas, const Dsv41CompressorWeights& cw, const half* d_x_f16,
    float* d_half_kvc, float* d_half_sc, bool& has_half,
    int /*pos0*/, int T, int H, int D, float eps,
    float* d_latent_out_f32, float* d_scratch_f32, int& out_new_pairs, cudaStream_t stream
) {
    out_new_pairs = 0;
    if (T <= 0 || !cw.present) return;
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;
    float* kvc = d_scratch_f32;
    float* sc  = d_scratch_f32 + static_cast<size_t>(T) * D;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        D, T, H, &alpha,
        cw.wkv, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
        &beta, kvc, CUDA_R_32F, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        D, T, H, &alpha,
        cw.wgate, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
        &beta, sc, CUDA_R_32F, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    int idx = 0;
    if (has_half) {
        k_dsv41_pool_saved_pair<<<(D + 255) / 256, 256, 0, stream>>>(
            d_half_kvc, d_half_sc, kvc, sc, d_latent_out_f32, D);
        out_new_pairs = 1;
        idx = 1;
        has_half = false;
    }
    const int rem = T - idx;
    const int n_full = rem / 2;
    if (n_full > 0) {
        k_dsv41_compress_ratio2_pool<<<n_full, 256, 0, stream>>>(
            kvc + static_cast<size_t>(idx) * D, sc + static_cast<size_t>(idx) * D,
            d_latent_out_f32 + static_cast<size_t>(out_new_pairs) * D, n_full, D);
        out_new_pairs += n_full;
        idx += n_full * 2;
    }
    if (idx < T) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_half_kvc, kvc + static_cast<size_t>(idx) * D, D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_half_sc,  sc  + static_cast<size_t>(idx) * D, D * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        has_half = true;
    }
    if (out_new_pairs > 0) {
        launch_dsv41_finish(d_latent_out_f32, cw.norm, eps, out_new_pairs, D, 0, nullptr, 0, 1, 1, false,
                            Dsv41QuantMode::NONE, nullptr, stream);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_dsv41_compress_tree_ratio2(
    cublasHandle_t cublas, const Dsv41CompressorWeights& cw, const half* d_x_f16,
    const float* d_half_kvc, const float* d_half_sc, bool has_half,
    const int* h_odd_rows, const int* h_parent_rows, int n_pairs,
    int T, int H, int D, float eps, float* d_latent_out_f32, float* d_scratch_f32, cudaStream_t stream
) {
    if (n_pairs <= 0 || T <= 0 || !cw.present) return;
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha = 1.0f, beta = 0.0f;
    float* kvc = d_scratch_f32;
    float* sc  = d_scratch_f32 + static_cast<size_t>(T) * D;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        D, T, H, &alpha,
        cw.wkv, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
        &beta, kvc, CUDA_R_32F, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        D, T, H, &alpha,
        cw.wgate, CUDA_R_16F, H, d_x_f16, CUDA_R_16F, H,
        &beta, sc, CUDA_R_32F, D,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    for (int p = 0; p < n_pairs; ++p) {
        const int odd_r = h_odd_rows[p];
        const int par_r = h_parent_rows[p];
        const float* k0 = (par_r < 0 && has_half) ? d_half_kvc : (kvc + static_cast<size_t>(par_r) * D);
        const float* s0 = (par_r < 0 && has_half) ? d_half_sc  : (sc  + static_cast<size_t>(par_r) * D);
        k_dsv41_pool_saved_pair<<<(D + 255) / 256, 256, 0, stream>>>(
            k0, s0, kvc + static_cast<size_t>(odd_r) * D, sc + static_cast<size_t>(odd_r) * D,
            d_latent_out_f32 + static_cast<size_t>(p) * D, D);
    }
    launch_dsv41_finish(d_latent_out_f32, cw.norm, eps, n_pairs, D, 0, nullptr, 0, 1, 1, false,
                        Dsv41QuantMode::NONE, nullptr, stream);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_gather_bf16_row_to_f16(const __nv_bfloat16* __restrict__ src, int row, half* __restrict__ dst, int rank) {
    const int i = threadIdx.x;
    if (i < rank) dst[i] = __float2half(__bfloat162float(src[static_cast<size_t>(row) * rank + i]));
}

__global__ void k_dsv41_dspark_conf_dot(
    const float* __restrict__ xh_row,
    const __nv_bfloat16* __restrict__ mw1,
    const half* __restrict__ conf_proj,
    int prev_tok, int hidden_size, int rank,
    float* __restrict__ conf_out
) {
    const int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        sum += xh_row[i] * __half2float(conf_proj[i]);
    }
    const __nv_bfloat16* mrow = mw1 + static_cast<size_t>(prev_tok) * rank;
    for (int i = tid; i < rank; i += blockDim.x) {
        sum += __bfloat162float(mrow[i]) * __half2float(conf_proj[hidden_size + i]);
    }
    sum = warp_sum_f32(sum);
    __shared__ float ws[8];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) ws[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ws[w];
        *conf_out = 1.0f / (1.0f + expf(-tot));
    }
}

__global__ void k_dsv41_add_and_argmax(
    const float* __restrict__ base_logits,
    float* __restrict__ work_logits,
    int vocab_size,
    int32_t* __restrict__ tok_out
) {
    const int tid = threadIdx.x;
    float lv = -1e30f;
    int li = 0;
    for (int v = tid; v < vocab_size; v += blockDim.x) {
        const float val = base_logits[v] + work_logits[v];
        work_logits[v] = val;
        if (val > lv) { lv = val; li = v; }
    }
    __shared__ float s_v[256];
    __shared__ int   s_i[256];
    s_v[tid] = lv;
    s_i[tid] = li;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_v[tid + s] > s_v[tid] || (s_v[tid + s] == s_v[tid] && s_i[tid + s] < s_i[tid])) {
                s_v[tid] = s_v[tid + s];
                s_i[tid] = s_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *tok_out = s_i[0];
}

void launch_dsv41_dspark_markov_conf(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_markov_w1,
    const half* d_markov_w2,
    const half* d_conf_proj,
    const float* d_xh_row_f32,
    const float* d_logits_f32,
    float* d_logits_scratch,
    half* d_m1_f16,
    float* d_conf_out,
    int32_t* d_tok_out,
    int32_t prev_tok,
    int vocab_size, int hidden_size, int rank,
    cudaStream_t stream
) {
    HF_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    k_dsv41_gather_bf16_row_to_f16<<<1, rank, 0, stream>>>(d_markov_w1, prev_tok, d_m1_f16, rank);
    k_dsv41_dspark_conf_dot<<<1, 256, 0, stream>>>(
        d_xh_row_f32, d_markov_w1, d_conf_proj, prev_tok, hidden_size, rank, d_conf_out);
    const float alpha = 1.0f, beta = 0.0f;
    // markov_w2 is [vocab, rank] row-major -> col-major (rank x vocab): C = w2^T * m1 -> [vocab, 1]
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        vocab_size, 1, rank, &alpha,
        d_markov_w2, CUDA_R_16F, rank,
        d_m1_f16, CUDA_R_16F, rank,
        &beta, d_logits_scratch, CUDA_R_32F, vocab_size,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    k_dsv41_add_and_argmax<<<1, 256, 0, stream>>>(d_logits_f32, d_logits_scratch, vocab_size, d_tok_out);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}


// ============================================================================
// Ragged Batched Speculative Decode Kernels (M_tot <= 32, B <= 16, Paged FP4 KV)
// ============================================================================

__global__ void k_dsv41_ragged_write_ring(
    const float* __restrict__ kv,
    const Dsv41RaggedMeta* __restrict__ meta,
    int li, int M, int D, int win_cap
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    const int b = meta->row_slot[m];
    const int slot = meta->row_pos[m] & (win_cap - 1);
    float* ring = meta->slot_ring_kv[li][b];
    ring[static_cast<size_t>(slot) * D + d] = kv[static_cast<size_t>(m) * D + d];
}

void launch_dsv41_ragged_write_ring(
    const float* d_kv_f32, const Dsv41RaggedMeta* d_meta,
    int li, int M, int D, int sliding_window, cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid((D + 255) / 256, M);
    k_dsv41_ragged_write_ring<<<grid, 256, 0, stream>>>(d_kv_f32, d_meta, li, M, D, sliding_window);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_ragged_write_dspark_ring(
    const float* __restrict__ kv,
    const Dsv41RaggedMeta* __restrict__ meta,
    const int32_t* __restrict__ keep_n,
    int mb, int M, int D, int win_cap
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    const int b = meta->row_slot[m];
    if (meta->row_local_t[m] >= keep_n[b]) return;
    const int slot = meta->row_pos[m] & (win_cap - 1);
    float* ring = meta->slot_dspark_ring[mb][b];
    ring[static_cast<size_t>(slot) * D + d] = kv[static_cast<size_t>(m) * D + d];
}

void launch_dsv41_ragged_write_dspark_ring(
    const float* d_kv_f32, const Dsv41RaggedMeta* d_meta, const int32_t* d_keep_n,
    int mb, int M, int D, int sliding_window, cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid((D + 255) / 256, M);
    k_dsv41_ragged_write_dspark_ring<<<grid, 256, 0, stream>>>(d_kv_f32, d_meta, d_keep_n, mb, M, D, sliding_window);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_ragged_ring_backup(
    const Dsv41RaggedMeta* __restrict__ meta, int M
) {
    const int m = blockIdx.x;
    const int li = blockIdx.y;
    const int d4 = threadIdx.x;
    if (m >= M) return;
    const int b = meta->row_slot[m];
    const int lt = meta->row_local_t[m];
    const int slot = meta->row_pos[m] & 127;
    const float* src = meta->slot_ring_kv[li][b] + static_cast<size_t>(slot) * 512;
    float*       dst = meta->slot_bak_ring[li][b] + static_cast<size_t>(lt) * 512;
    reinterpret_cast<float4*>(dst)[d4] = reinterpret_cast<const float4*>(src)[d4];
}

void launch_dsv41_ragged_ring_backup(
    const Dsv41RaggedMeta* d_meta, int M, int nl, cudaStream_t stream
) {
    if (M <= 0 || nl <= 0) return;
    k_dsv41_ragged_ring_backup<<<dim3(M, nl), 128, 0, stream>>>(d_meta, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_ragged_ring_restore(
    const Dsv41RaggedMeta* __restrict__ meta,
    const int32_t* __restrict__ keep_n,
    int M
) {
    const int m = blockIdx.x;
    const int li = blockIdx.y;
    const int d4 = threadIdx.x;
    if (m >= M) return;
    const int b = meta->row_slot[m];
    const int lt = meta->row_local_t[m];
    if (lt < keep_n[b]) return;
    const int slot = meta->row_pos[m] & 127;
    const float* src = meta->slot_bak_ring[li][b] + static_cast<size_t>(lt) * 512;
    float*       dst = meta->slot_ring_kv[li][b] + static_cast<size_t>(slot) * 512;
    reinterpret_cast<float4*>(dst)[d4] = reinterpret_cast<const float4*>(src)[d4];
}

void launch_dsv41_ragged_ring_restore(
    const Dsv41RaggedMeta* d_meta, const int32_t* d_keep_n, int M, int nl, cudaStream_t stream
) {
    if (M <= 0 || nl <= 0) return;
    k_dsv41_ragged_ring_restore<<<dim3(M, nl), 128, 0, stream>>>(d_meta, d_keep_n, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_ragged_sparse_attn_splitk(
    const float* __restrict__ q,
    const float* __restrict__ d_kv_batch,
    const float* __restrict__ sink,
    const int32_t* __restrict__ topk,
    int topk_stride,
    const Dsv41RaggedMeta* __restrict__ meta,
    int li, int kv_src,
    int M, int H, int D,
    int sliding_window,
    float scale,
    int n_splits,
    float* __restrict__ part_m, // [M, n_splits, H]
    float* __restrict__ part_l, // [M, n_splits, H]
    float* __restrict__ part_o  // [M, n_splits, H, D]
) {
    const int m = blockIdx.y;
    const int h0 = blockIdx.x * 8;
    const int sp = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = h0 + warp;
    if (m >= M || h >= H || sp >= n_splits) return;

    const int b = meta->row_slot[m];
    const int q_pos = meta->row_pos[m];
    const int lt = meta->row_local_t[m];
    const int pos0_b = meta->slot_pos0[b];
    const int off_b = meta->slot_off[b];
    const int tk_b = (kv_src >= 0 && topk != nullptr) ? meta->slot_topk_cnt[kv_src][b] : 0;

    const float* ring_b = meta->slot_ring_kv[li][b];
    const int32_t* page_table = (kv_src >= 0) ? meta->slot_page_table[kv_src][b] : nullptr;
    const uint8_t* ckv_codes  = (kv_src >= 0) ? meta->slot_ckv_codes[kv_src][b]  : nullptr;
    const uint8_t* ckv_scales = (kv_src >= 0) ? meta->slot_ckv_scales[kv_src][b] : nullptr;

    const uint32_t vmask = meta->row_vis_mask[m];
    const int w_start = max(0, q_pos - sliding_window + 1);
    const int n_hist  = (vmask != 0u) ? max(0, pos0_b - w_start) : 0;
    const int n_tree  = (vmask != 0u) ? __popc(vmask) : 0;
    const int w_end   = q_pos + 1;
    const int n_win   = (vmask != 0u) ? (n_hist + n_tree) : max(0, w_end - w_start);
    const int n_tot   = n_win + tk_b;

    float q_reg[16];
    float o_reg[16];
    const float* qh = q + (static_cast<size_t>(m) * H + h) * D;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        q_reg[c] = qh[c * 32 + lane];
        o_reg[c] = 0.0f;
    }

    float m_max = (sp == 0) ? fmaxf(sink[h], -1e30f) : -1e30f;
    float l_sum = (sp == 0) ? expf(sink[h] - m_max) : 0.0f;

    __shared__ float s_kv[512];
    const int32_t* tk_m = (tk_b > 0)
        ? (topk + static_cast<size_t>(off_b) * topk_stride + static_cast<size_t>(lt) * tk_b)
        : nullptr;
    const int ring_mask = sliding_window - 1;

    for (int step = sp; step < n_tot; step += n_splits) {
        bool has_kv = false;
        if (step < n_win) {
            const float* kv_src_ptr = nullptr;
            if (vmask != 0u) {
                if (step < n_hist) {
                    const int gp = w_start + step;
                    kv_src_ptr = ring_b + static_cast<size_t>(gp & ring_mask) * D;
                } else {
                    int rem = step - n_hist;
                    uint32_t bits = vmask;
                    int j = 0;
                    while (bits != 0u) {
                        j = __ffs(bits) - 1;
                        if (rem == 0) break;
                        bits &= (bits - 1u);
                        --rem;
                    }
                    kv_src_ptr = d_kv_batch + static_cast<size_t>(off_b + j) * D;
                }
            } else {
                const int gp = w_start + step;
                kv_src_ptr = (gp >= pos0_b)
                    ? (d_kv_batch + static_cast<size_t>(off_b + (gp - pos0_b)) * D)
                    : (ring_b + static_cast<size_t>(gp & ring_mask) * D);
            }
            for (int i = threadIdx.x; i < D; i += 256) s_kv[i] = kv_src_ptr[i];
            has_kv = true;
        } else {
            const int32_t cidx = tk_m[step - n_win];
            if (cidx >= 0 && ckv_codes != nullptr) {
                const size_t pcidx = page_table
                    ? ((static_cast<size_t>(page_table[cidx >> 8]) << 8) | static_cast<size_t>(cidx & 255))
                    : static_cast<size_t>(cidx);
                const uint8_t* cr = ckv_codes + pcidx * (D >> 1);
                const uint8_t* sr = ckv_scales + pcidx * (D >> 4);
                for (int bi = threadIdx.x; bi < (D >> 1); bi += 256) {
                    const uint8_t packed = cr[bi];
                    __nv_fp8_e4m3 qs;
                    qs.__x = sr[bi >> 3];
                    const float sc = static_cast<float>(qs);
                    s_kv[2 * bi + 0] = fp4_e2m1_decode(packed & 0x0Fu) * sc;
                    s_kv[2 * bi + 1] = fp4_e2m1_decode(packed >> 4)    * sc;
                }
                has_kv = true;
            }
        }
        __syncthreads();
        if (has_kv) {
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                dot += q_reg[c] * s_kv[c * 32 + lane];
            }
            dot = warp_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_max, dot);
            const float alpha = (m_max > -1e29f) ? expf(m_max - m_new) : 0.0f;
            const float beta  = expf(dot - m_new);
            l_sum = l_sum * alpha + beta;
            m_max = m_new;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                o_reg[c] = o_reg[c] * alpha + beta * s_kv[c * 32 + lane];
            }
        }
        __syncthreads();
    }

    const size_t idx_sp = (static_cast<size_t>(m) * n_splits + sp) * H + h;
    if (lane == 0) {
        part_m[idx_sp] = m_max;
        part_l[idx_sp] = l_sum;
    }
    float* oh = part_o + idx_sp * D;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        oh[c * 32 + lane] = o_reg[c];
    }
}

void launch_dsv41_ragged_sparse_attn_splitk(
    const float* d_q_f32, const float* d_kv_batch, const float* d_attn_sink,
    const int32_t* d_topk_idx, int topk_stride,
    const Dsv41RaggedMeta* d_meta, int li, int kv_src,
    int M, int H, int D, int sliding_window, float scale,
    float* d_out_f32, float* d_split_scratch, cudaStream_t stream
) {
    if (M <= 0) return;
    const int n_splits = 8;
    const size_t sp_ml = static_cast<size_t>(M) * n_splits * H;
    float* part_m = d_split_scratch;
    float* part_l = part_m + sp_ml;
    float* part_o = part_l + sp_ml;
    dim3 sgrid((H + 7) / 8, M, n_splits);
    k_dsv41_ragged_sparse_attn_splitk<<<sgrid, 256, 0, stream>>>(
        d_q_f32, d_kv_batch, d_attn_sink, d_topk_idx, topk_stride,
        d_meta, li, kv_src, M, H, D, sliding_window, scale,
        n_splits, part_m, part_l, part_o);
    dim3 mgrid((D + 255) / 256, H, M);
    k_dsv41_sparse_attn_merge<<<mgrid, 256, 0, stream>>>(
        part_m, part_l, part_o, d_out_f32, M, n_splits, H, D);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_tree_commit_ring(
    const float* __restrict__ d_tree_kv_save,
    const Dsv41RaggedMeta* __restrict__ d_meta,
    const int32_t* __restrict__ d_win_rows,
    int keep_n, int pos0, int nl, int max_nodes, int D, int ring_mask
) {
    const int k = blockIdx.x;
    const int li = blockIdx.y;
    if (k >= keep_n || li >= nl) return;
    const int src_row = d_win_rows[k];
    const float* src = d_tree_kv_save + (static_cast<size_t>(li) * max_nodes + src_row) * D;
    float* dst = d_meta->slot_ring_kv[li][0] + static_cast<size_t>((pos0 + k) & ring_mask) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[d];
}

void launch_dsv41_tree_commit_ring(
    const float* d_tree_kv_save, const Dsv41RaggedMeta* d_meta,
    const int32_t* d_win_rows, int keep_n, int pos0, int nl, int max_nodes, int D, int sliding_window,
    cudaStream_t stream
) {
    if (keep_n <= 0 || nl <= 0) return;
    k_dsv41_tree_commit_ring<<<dim3(keep_n, nl), 256, 0, stream>>>(
        d_tree_kv_save, d_meta, d_win_rows, keep_n, pos0, nl, max_nodes, D, sliding_window - 1);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_tree_gather_f16(
    const half* __restrict__ src, half* __restrict__ dst,
    const int32_t* __restrict__ rows, int keep_n, int cols
) {
    const int k = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= keep_n || c >= cols) return;
    dst[static_cast<size_t>(k) * cols + c] = src[static_cast<size_t>(rows[k]) * cols + c];
}

void launch_dsv41_tree_gather_f16(
    const half* d_src, half* d_dst, const int32_t* d_win_rows, int keep_n, int cols, cudaStream_t stream
) {
    if (keep_n <= 0 || cols <= 0) return;
    k_dsv41_tree_gather_f16<<<dim3((cols + 255) / 256, keep_n), 256, 0, stream>>>(d_src, d_dst, d_win_rows, keep_n, cols);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ void k_dsv41_tree_gather_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    const int32_t* __restrict__ rows, int keep_n, int cols
) {
    const int k = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= keep_n || c >= cols) return;
    dst[static_cast<size_t>(k) * cols + c] = src[static_cast<size_t>(rows[k]) * cols + c];
}

void launch_dsv41_tree_gather_f32(
    const float* d_src, float* d_dst, const int32_t* d_win_rows, int keep_n, int cols, cudaStream_t stream
) {
    if (keep_n <= 0 || cols <= 0) return;
    k_dsv41_tree_gather_f32<<<dim3((cols + 255) / 256, keep_n), 256, 0, stream>>>(d_src, d_dst, d_win_rows, keep_n, cols);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace dsv41
} // namespace hf
