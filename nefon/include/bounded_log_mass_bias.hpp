#pragma once
// Clean-room bounded log-mass attention logit bias helper for compressed / merged KV slots.
// Prevents high-mass compressed blocks from drowning out exact (mass = 1) refreshed tokens
// while preserving proportional softmax weight: bias = min(alpha * ln(mass), max_bias).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace hf {

inline float compute_bounded_log_mass_bias(float mass, float alpha, float max_bias) {
    if (mass <= 1.0f || alpha <= 0.0f || max_bias <= 0.0f) return 0.0f;
    return std::min(alpha * std::log(mass), max_bias);
}

inline bool env_flag_enabled_default_on(const char* name) {
    const char* s = std::getenv(name);
    if (!s) return true;
    return std::strcmp(s, "0") != 0 && std::strcmp(s, "false") != 0 && std::strcmp(s, "off") != 0;
}

inline float env_float_or(const char* name, float def_val) {
    const char* s = std::getenv(name);
    return s ? static_cast<float>(std::atof(s)) : def_val;
}

// Inkling-2: bounded log-mass bias for C=4 (or higher) compressed global KV slots.
// At C=4, ln(4)=1.3863 is already below the 1.50 cap so alpha=1.0 preserves exact
// 4-token softmax mass while capping larger compression ratios (C>=8) at 1.50.
// Runtime opt-out: NEFON_INK2_LOG_MASS_BIAS=0 (reverts to raw logf(mass)).
inline float inkling2_log_mass_bias(float mass) {
    if (mass <= 1.0f) return 0.0f;
    if (!env_flag_enabled_default_on("NEFON_INK2_LOG_MASS_BIAS")) {
        return std::log(mass);
    }
    const float alpha = env_float_or("NEFON_INK2_LOG_MASS_ALPHA", 1.0f);
    const float cap   = env_float_or("NEFON_INK2_LOG_MASS_MAX",   1.50f);
    return compute_bounded_log_mass_bias(mass, alpha, cap);
}

// Muse-Glimmer: bounded log-mass bias for C=8..32 compressed PHOTON NoPE global KV slots.
// Runtime opt-out: NEFON_MUSE_LOG_MASS_BIAS=0 (disables bias -> 0.0f).
inline float muse_glimmer_log_mass_bias(float mass) {
    if (mass <= 1.0f) return 0.0f;
    if (!env_flag_enabled_default_on("NEFON_MUSE_LOG_MASS_BIAS")) {
        return 0.0f;
    }
    const float alpha = env_float_or("NEFON_MUSE_LOG_MASS_ALPHA", 0.45f);
    const float cap   = env_float_or("NEFON_MUSE_LOG_MASS_MAX",   1.25f);
    return compute_bounded_log_mass_bias(mass, alpha, cap);
}

// Qwen4 QSA: calibrated trust-margin adjustment for C=8 compressed QSA blocks.
// QSA subtracts `eff_comp_bias` from compressed blocks; subtracting a small bounded log-mass credit
// keeps the net trust penalty positive while preventing compressed summary blocks from vanishing.
// Runtime opt-out: NEFON_QSA_LOG_MASS_BIAS=0 (reverts to unmodified eff_comp_bias).
inline float qsa_adjust_comp_bias(float base_comp_bias, float mass = 8.0f) {
    if (base_comp_bias <= 0.0f || mass <= 1.0f) return base_comp_bias;
    if (!env_flag_enabled_default_on("NEFON_QSA_LOG_MASS_BIAS")) {
        return base_comp_bias;
    }
    const float alpha = env_float_or("NEFON_QSA_LOG_MASS_ALPHA", 0.25f);
    const float cap   = env_float_or("NEFON_QSA_LOG_MASS_MAX",   0.55f);
    const float credit = compute_bounded_log_mass_bias(mass, alpha, cap);
    return std::max(0.25f, base_comp_bias - credit);
}

} // namespace hf
