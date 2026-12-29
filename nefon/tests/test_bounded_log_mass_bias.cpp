// CPU tests for clean-room bounded log-mass attention logit bias helper (bounded_log_mass_bias.hpp).

#include <cmath>
#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
static inline int setenv(const char* name, const char* value, int /*overwrite*/) {
    return _putenv_s(name, value ? value : "");
}
static inline int unsetenv(const char* name) {
    return _putenv_s(name, "");
}
#endif

#include "bounded_log_mass_bias.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", name);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", name);
    }
}

} // namespace

int main() {
    std::printf("=== Bounded Log-Mass Attention Bias Tests ===\n");

    // 1. Exact tokens (mass <= 1) always get 0.0f bias
    check(hf::compute_bounded_log_mass_bias(1.0f, 0.75f, 1.50f) == 0.0f, "mass=1 produces exact 0.0f");
    check(hf::compute_bounded_log_mass_bias(0.5f, 0.75f, 1.50f) == 0.0f, "mass<1 produces exact 0.0f");

    // 2. Monotonic growth up to cap, then strictly bounded
    const float b4  = hf::compute_bounded_log_mass_bias(4.0f,  0.45f, 1.25f);
    const float b16 = hf::compute_bounded_log_mass_bias(16.0f, 0.45f, 1.25f);
    const float b32 = hf::compute_bounded_log_mass_bias(32.0f, 0.45f, 1.25f);
    const float b1k = hf::compute_bounded_log_mass_bias(1024.0f, 0.45f, 1.25f);
    check(b4 > 0.0f && b16 > b4 && b32 >= b16, "monotonically non-decreasing with compression mass");
    check(b16 <= 1.25f && b32 <= 1.25f && b1k == 1.25f, "strictly capped at max_bias=1.25f even at mass=1024");

    // 3. Engine defaults & opt-out toggles
    unsetenv("NEFON_INK2_LOG_MASS_BIAS");
    unsetenv("NEFON_MUSE_LOG_MASS_BIAS");
    unsetenv("NEFON_QSA_LOG_MASS_BIAS");

    const float ink_c4  = hf::inkling2_log_mass_bias(4.0f);
    const float ink_c32 = hf::inkling2_log_mass_bias(32.0f);
    check(std::fabs(ink_c4 - std::log(4.0f)) < 1e-5f && ink_c32 == 1.50f,
          "Inkling-2 preserves exact ln(4) at C=4 and caps C=32 at 1.50f");
    setenv("NEFON_INK2_LOG_MASS_BIAS", "0", 1);
    check(std::fabs(hf::inkling2_log_mass_bias(32.0f) - std::log(32.0f)) < 1e-5f,
          "NEFON_INK2_LOG_MASS_BIAS=0 reverts to unbounded ln(mass)");

    const float mg_on = hf::muse_glimmer_log_mass_bias(32.0f);
    check(mg_on > 0.5f && mg_on <= 1.25f, "Muse-Glimmer C=32 bias is positive and capped <= 1.25f");
    setenv("NEFON_MUSE_LOG_MASS_BIAS", "0", 1);
    check(hf::muse_glimmer_log_mass_bias(32.0f) == 0.0f, "NEFON_MUSE_LOG_MASS_BIAS=0 disables bias");

    const float qsa_on = hf::qsa_adjust_comp_bias(2.25f, 8.0f);
    check(qsa_on >= 1.5f && qsa_on < 2.25f, "Qwen4 QSA preserves strong positive trust penalty while crediting log-mass");
    setenv("NEFON_QSA_LOG_MASS_BIAS", "0", 1);
    check(hf::qsa_adjust_comp_bias(2.25f, 8.0f) == 2.25f, "NEFON_QSA_LOG_MASS_BIAS=0 restores exact 2.25f");

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
