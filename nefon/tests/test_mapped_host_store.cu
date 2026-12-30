// Unit tests for MappedHostExpertStore: the zero-copy, HugePage-backed host RAM
// store that holds oversized sparse-MoE expert weights (gate / up / down) so the
// GPU can read them over PCIe without a CPU bounce-copy.
//
// What these tests pin (Task 1 of the In-Graph MoE Cache plan):
//   1. MappedExpertLayout::make() produces 256-byte-aligned per-tensor strides and
//      a correct total slab size.
//   2. Zero-copy path: after init() with zero-copy allowed, the store reports
//      zero_copy_mapped()==true and a kernel reading through device_expert_ptr()
//      sees the exact bytes written through host_expert_ptr() (bit-exact round-trip).
//   3. Fallback path: when zero-copy is disabled, zero_copy_mapped()==false,
//      device_expert_ptr() returns nullptr, but host_expert_ptr() stays valid for
//      every (layer, expert, tensor-kind) triple.
//   4. Bounds & lifecycle: out-of-range layer / expert / kind yield nullptr, and
//      release() is idempotent and leaves the store unusable-but-not-crashing.
//
// Needs a CUDA device. VRAM budget < 8 MiB (one 4 KiB device buffer + a few pointers).
//
// Exit code: 0 = all checks passed, 1 = at least one failed.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "mapped_host_store.cuh"

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("  FAIL: %s\n", what);
        ++g_failures;
    }
}

#define HF_CHECK(call)                                                            \
    do {                                                                          \
        cudaError_t _e = (call);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::printf("  FAIL: %s -> %s\n", #call, cudaGetErrorString(_e));     \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

// --- 1. Layout math -----------------------------------------------------------
void test_layout_make() {
    std::printf("test_layout_make\n");
    hf::MappedExpertLayout L = hf::MappedExpertLayout::make(4, 16, 1000, 2000, 3000);
    check(L.num_layers == 4, "num_layers == 4");
    check(L.num_experts == 16, "num_experts == 16");
    check(L.gate_bytes == 1000 && L.up_bytes == 2000 && L.down_bytes == 3000,
          "per-tensor byte counts preserved");
    check(L.gate_stride == 1024, "gate_stride aligned up to 1024");
    check(L.up_stride == 2048, "up_stride aligned up to 2048");
    check(L.down_stride == 3072, "down_stride aligned up to 3072");
    check(L.gate_stride % 256 == 0 && L.up_stride % 256 == 0 && L.down_stride % 256 == 0,
          "all strides 256-byte aligned");
    check(L.gate_stride >= L.gate_bytes && L.up_stride >= L.up_bytes &&
              L.down_stride >= L.down_bytes,
          "strides >= byte counts");
    check(L.total_slab_bytes() == 4u * 16u * (1024 + 2048 + 3072),
          "total_slab_bytes == L * E * (gate+up+down) strides");
}

// --- 2. Zero-copy round-trip --------------------------------------------------
void test_zero_copy_roundtrip() {
    std::printf("test_zero_copy_roundtrip\n");
    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout L = hf::MappedExpertLayout::make(2, 8, 4096, 4096, 4096);
    bool zero_copy = store.init(0, L);
    check(zero_copy, "init() reports zero-copy active");
    check(store.zero_copy_mapped(), "zero_copy_mapped() == true");
    check(store.initialized(), "initialized() == true");
    check(store.device_expert_ptr(1, 3, hf::MoeTensorKind::Gate) != nullptr,
          "device_expert_ptr non-null under zero-copy");
    check(store.device_layer_base(1, hf::MoeTensorKind::Up) != nullptr,
          "device_layer_base non-null under zero-copy");

    // Write a deterministic pattern through the host pointer.
    const size_t bytes = 4096;
    uint8_t* hp = store.host_expert_ptr(1, 3, hf::MoeTensorKind::Gate);
    check(hp != nullptr, "host_expert_ptr non-null");
    for (size_t i = 0; i < bytes; ++i) hp[i] = static_cast<uint8_t>(i * 7 + 1);

    // Read it back on the GPU through the zero-copy device pointer via host wrapper.
    uint8_t* d_buf = nullptr;
    HF_CHECK(cudaMalloc(&d_buf, bytes));
    const uint8_t* d_src = store.device_expert_ptr(1, 3, hf::MoeTensorKind::Gate);
    hf::launch_mapped_probe_copy(d_src, d_buf, bytes);
    HF_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> out(bytes);
    HF_CHECK(cudaMemcpy(out.data(), d_buf, bytes, cudaMemcpyDeviceToHost));
    bool exact = true;
    for (size_t i = 0; i < bytes; ++i) {
        if (out[i] != static_cast<uint8_t>(i * 7 + 1)) { exact = false; break; }
    }
    check(exact, "kernel-read bytes bit-exact match host-written pattern");

    HF_CHECK(cudaFree(d_buf));
    store.release();
}

// --- 3. Fallback (zero-copy disabled) ----------------------------------------
void test_fallback_host_ptrs_valid() {
    std::printf("test_fallback_host_ptrs_valid\n");
    hf::MappedHostExpertStore store;
    hf::MappedHostStoreOptions opts;
    opts.allow_zero_copy = false;
    bool zero_copy = store.init(0, hf::MappedExpertLayout::make(2, 4, 1024, 1024, 1024), opts);
    check(!zero_copy, "init() reports zero-copy inactive when disabled");
    check(!store.zero_copy_mapped(), "zero_copy_mapped() == false in fallback");
    check(store.initialized(), "store still initialized in fallback");
    check(store.device_expert_ptr(0, 0, hf::MoeTensorKind::Gate) == nullptr,
          "device_expert_ptr null in fallback");

    // Host pointers must stay valid for every (layer, expert, kind).
    const int L = 2, E = 4;
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) {
            for (int k = 0; k < 3; ++k) {
                uint8_t* hp = store.host_expert_ptr(l, e, static_cast<hf::MoeTensorKind>(k));
                check(hp != nullptr, "host_expert_ptr valid in fallback");
                if (hp) hp[0] = static_cast<uint8_t>(l * 10 + e + k);
            }
        }
    }
    store.release();
}

// --- 4. Bounds & lifecycle ----------------------------------------------------
void test_bounds_and_release() {
    std::printf("test_bounds_and_release\n");
    hf::MappedHostExpertStore store;
    store.init(0, hf::MappedExpertLayout::make(2, 4, 512, 512, 512));

    check(store.host_expert_ptr(-1, 0, hf::MoeTensorKind::Gate) == nullptr,
          "negative layer -> nullptr");
    check(store.host_expert_ptr(2, 0, hf::MoeTensorKind::Gate) == nullptr,
          "layer >= num_layers -> nullptr");
    check(store.device_expert_ptr(2, 0, hf::MoeTensorKind::Gate) == nullptr,
          "device_expert_ptr(layer >= num_layers) -> nullptr");
    check(store.device_layer_base(2, hf::MoeTensorKind::Gate) == nullptr,
          "device_layer_base(layer >= num_layers) -> nullptr");
    check(store.host_expert_ptr(0, 99, hf::MoeTensorKind::Gate) == nullptr,
          "expert >= num_experts -> nullptr");
    check(store.host_expert_ptr(0, 0, static_cast<hf::MoeTensorKind>(7)) == nullptr,
          "invalid tensor kind -> nullptr");
    check(store.host_expert_ptr(0, 0, hf::MoeTensorKind::Gate) != nullptr,
          "valid triple -> non-null");

    store.release();
    check(!store.initialized(), "initialized() == false after release");
    check(store.host_expert_ptr(0, 0, hf::MoeTensorKind::Gate) == nullptr,
          "host_expert_ptr null after release");
    store.release();  // idempotent: must not crash
    check(true, "second release() is idempotent");
}

// --- 5. Heterogeneous per-layer sizes & compact slab --------------------------
void test_heterogeneous_layout() {
    std::printf("test_heterogeneous_layout\n");
    const std::vector<size_t> gb = { 512, 2048, 768 };
    const std::vector<size_t> ub = { 512, 2048, 768 };
    const std::vector<size_t> db = { 1024, 512, 1536 };
    const auto lay = hf::MappedExpertLayout::make_heterogeneous(/*E=*/4, gb, ub, db);
    check(lay.is_heterogeneous(), "heterogeneous flag set");
    check(lay.num_layers == 3 && lay.num_experts == 4, "L=3, E=4");
    check(lay.gate_stride == 2048 && lay.up_stride == 2048 && lay.down_stride == 1536,
          "bank strides match max across layers");
    const size_t uniform_max = size_t(3) * 4 * (lay.gate_stride + lay.up_stride + lay.down_stride);
    check(lay.total_slab_bytes() < uniform_max,
          "heterogeneous slab strictly smaller than uniform max-stride slab");

    hf::MappedHostExpertStore store;
    const bool zc = store.init(0, lay);
    check(zc && store.zero_copy_mapped(), "heterogeneous zero-copy mapped");
    if (zc) {
        // Verify device_layer_base(l, kind) == device_expert_ptr(l, 0, kind) for every layer & kind!
        for (int l = 0; l < 3; ++l) {
            for (int k = 0; k < 3; ++k) {
                const auto kind = static_cast<hf::MoeTensorKind>(k);
                const uint8_t* base = store.device_layer_base(l, kind);
                const uint8_t* e0   = store.device_expert_ptr(l, 0, kind);
                check(base != nullptr && base == e0,
                      "device_layer_base matches device_expert_ptr(l, 0, kind)");
                // Write unique byte pattern into expert 3 and verify GPU read via device_layer_base + 3*stride
                const size_t nbytes = lay.layer_bytes(l, kind);
                const size_t stride = lay.layer_stride(l, kind);
                uint8_t* hp = store.host_expert_ptr(l, 3, kind);
                const uint8_t pat = static_cast<uint8_t>(0x30 + l * 10 + k);
                std::memset(hp, pat, nbytes);
                uint8_t* d_tmp = nullptr;
                cudaMalloc(&d_tmp, nbytes);
                hf::launch_mapped_probe_copy(base + 3 * stride, d_tmp, nbytes, nullptr);
                cudaDeviceSynchronize();
                std::vector<uint8_t> hb(nbytes, 0);
                cudaMemcpy(hb.data(), d_tmp, nbytes, cudaMemcpyDeviceToHost);
                cudaFree(d_tmp);
                bool ok = true;
                for (size_t i = 0; i < nbytes; ++i) {
                    if (hb[i] != pat) { ok = false; break; }
                }
                check(ok, "GPU read via device_layer_base + 3*layer_stride matches host data");
            }
        }
    }
    store.release();
}

}  // namespace

int main() {
    test_layout_make();
    test_zero_copy_roundtrip();
    test_fallback_host_ptrs_valid();
    test_bounds_and_release();
    test_heterogeneous_layout();

    if (g_failures == 0) {
        std::printf("mapped_host_store: ALL CHECKS PASSED\n");
        return 0;
    }
    std::printf("mapped_host_store: %d check(s) FAILED\n", g_failures);
    return 1;
}
