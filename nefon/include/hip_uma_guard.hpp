#pragma once
// AMD UMA / iGPU (gfx1103 780M, gfx1150 Strix Point 890M/880M, gfx1151 Strix Halo)
// guardrails: MADV_NOHUGEPAGE for KFD userptr / hipHostRegister stability and
// <= 1.0s prefill chunk guards to prevent Linux amdgpu MES queue-eviction resets.
// Adapted from Strata's include/strata/hip_uma_guard.hpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hf::hip_uma {

enum class AmdGen : uint8_t {
    Unknown = 0,
    Rdna2   = 2,  // gfx103x
    Rdna3   = 3,  // gfx110x
    Rdna35  = 35, // gfx115x (Strix Point / Strix Halo / Krackan)
    Rdna4   = 4,  // gfx120x
};

inline bool arch_is_prefix(const char* arch, const char* prefix) noexcept {
    if (!arch || !prefix) return false;
    return std::strncmp(arch, prefix, std::strlen(prefix)) == 0;
}

inline bool arch_is_exact(const char* arch, const char* name) noexcept {
    if (!arch || !name) return false;
    const size_t n = std::strlen(name);
    return std::strncmp(arch, name, n) == 0 && (arch[n] == '\0' || arch[n] == ':');
}

inline AmdGen classify_amd_gen(const char* gcn_arch) noexcept {
    if (!gcn_arch || !*gcn_arch) return AmdGen::Unknown;
    if (arch_is_prefix(gcn_arch, "gfx120")) return AmdGen::Rdna4;
    if (arch_is_prefix(gcn_arch, "gfx115")) return AmdGen::Rdna35;
    if (arch_is_prefix(gcn_arch, "gfx110")) return AmdGen::Rdna3;
    if (arch_is_prefix(gcn_arch, "gfx103")) return AmdGen::Rdna2;
    return AmdGen::Unknown;
}

inline bool is_known_amd_igpu_arch(const char* gcn_arch) noexcept {
    return arch_is_exact(gcn_arch, "gfx1103") ||
           arch_is_exact(gcn_arch, "gfx1150") ||
           arch_is_exact(gcn_arch, "gfx1151") ||
           arch_is_exact(gcn_arch, "gfx1152") ||
           arch_is_exact(gcn_arch, "gfx1035") ||
           arch_is_exact(gcn_arch, "gfx1036");
}

// Disable Transparent Huge Pages on Linux KFD userptr / hipHostRegister buffers
// to prevent amdgpu MES queue-eviction resets on gfx1103 / gfx1150.
inline void advise_no_thp_linux(void* ptr, size_t bytes) noexcept {
#if !defined(_WIN32) && defined(MADV_NOHUGEPAGE)
    if (!ptr || bytes == 0) return;
    const long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = p & ~static_cast<uintptr_t>(pg - 1);
    const size_t len = bytes + static_cast<size_t>(p - aligned);
    (void)madvise(reinterpret_cast<void*>(aligned), len, MADV_NOHUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

struct DispatchGuard {
    int max_prefill_chunk = 2048;
    int visit_flush_stride = 48;
    int lazy_photon_max_triggers = 4;
    int lazy_photon_max_tiles_per_burst = 6;
    int default_dfly2_draft_k = 5;
};

inline DispatchGuard compute_dispatch_guard(const char* gcn_arch, int cu_count, bool integrated) noexcept {
    DispatchGuard g{};
    const AmdGen gen = classify_amd_gen(gcn_arch);
    const int cus = cu_count > 0 ? cu_count : 12;

    if (gen == AmdGen::Rdna2) {
        g.max_prefill_chunk = 1024;
        g.visit_flush_stride = 16;
        if (integrated) {
            g.lazy_photon_max_triggers = 2;
            g.lazy_photon_max_tiles_per_burst = 2;
            g.default_dfly2_draft_k = 2;
        }
    } else if (integrated || is_known_amd_igpu_arch(gcn_arch)) {
        if (arch_is_exact(gcn_arch, "gfx1151")) {
            g.max_prefill_chunk = 2048;
            g.visit_flush_stride = 24;
            g.lazy_photon_max_triggers = 3;
            g.lazy_photon_max_tiles_per_burst = 4;
            g.default_dfly2_draft_k = 3;
        } else if (arch_is_exact(gcn_arch, "gfx1150")) {
            // Strix Point 880M/890M (12-16 CUs): 1024-tok chunks double MoE expert reuse
            // (~32 tok/expert, saturating both 16-tok WMMA tiles) while staying well under MES timeout.
            // Cap synchronous decode-time LazyPHOTON bursts (2 x 2 tiles = 256 tok instead of 4 x 6 = 1536 tok)
            // and default DFly2 draft_k=2 (M=3 verify instead of M=6 -> ~2x fewer MoE experts per verify step).
            g.max_prefill_chunk = 1024;
            g.visit_flush_stride = 12;
            g.lazy_photon_max_triggers = 2;
            g.lazy_photon_max_tiles_per_burst = 2;
            g.default_dfly2_draft_k = 2;
        } else if (arch_is_exact(gcn_arch, "gfx1103") || cus <= 12) {
            g.max_prefill_chunk = 512;
            g.visit_flush_stride = 8;
            g.lazy_photon_max_triggers = 2;
            g.lazy_photon_max_tiles_per_burst = 2;
            g.default_dfly2_draft_k = 2;
        } else {
            g.max_prefill_chunk = 512;
            g.visit_flush_stride = 12;
            g.lazy_photon_max_triggers = 2;
            g.lazy_photon_max_tiles_per_burst = 2;
            g.default_dfly2_draft_k = 2;
        }
    } else {
        g.max_prefill_chunk = (cus <= 36) ? 2048 : 4096;
        g.visit_flush_stride = (cus <= 36) ? 24 : 48;
    }
    return g;
}

} // namespace hf::hip_uma
