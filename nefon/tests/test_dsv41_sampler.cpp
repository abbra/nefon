#include "dsv41_engine.hpp"
#include <cstdio>
#include <vector>

static int g_fail = 0;
static void check(bool c, const char* msg) {
    if (c) std::printf("[PASS] %s\n", msg);
    else { std::printf("[FAIL] %s\n", msg); ++g_fail; }
}

int main() {
    using hf::dsv41::Dsv41Engine;
    std::vector<float> logits(100, -10.0f);
    logits[7] = 10.0f;   // dominant
    logits[13] = 8.5f;   // strong runner-up: exp(-1.5/0.55) ~ 0.065 of top
    logits[42] = 6.0f;   // weak tail: exp(-4.0/0.55) ~ 0.0007 of top

    uint64_t rng = 0x123456789ABCDEF0ULL;
    // 1. Greedy always returns 7
    bool all7 = true;
    for (int i = 0; i < 100; ++i) {
        if (Dsv41Engine::sample_logits(logits.data(), 100, 0.0f, 0.95f, 40, rng, 0.05f) != 7) all7 = false;
    }
    check(all7, "sample_logits greedy T=0 always picks argmax");

    // 2. With min_p = 0.05 and T = 0.55, token 42 (~0.0007 < 0.05) is NEVER sampled, while 7 and 13 ARE sampled
    int c7 = 0, c13 = 0, c_other = 0;
    for (int i = 0; i < 2000; ++i) {
        int t = Dsv41Engine::sample_logits(logits.data(), 100, 0.55f, 1.0f, 50, rng, 0.05f);
        if (t == 7) ++c7;
        else if (t == 13) ++c13;
        else ++c_other;
    }
    check(c7 > 1500 && c13 > 50 && c_other == 0, "min_p=0.05 keeps strong runner-up and completely blocks weak tail");

    // 3. High min_p = 0.20 drops even token 13 (~0.065 < 0.20)
    int c13_hi = 0;
    for (int i = 0; i < 1000; ++i) {
        int t = Dsv41Engine::sample_logits(logits.data(), 100, 0.55f, 1.0f, 50, rng, 0.20f);
        if (t != 7) ++c13_hi;
    }
    check(c13_hi == 0, "min_p=0.20 truncates runner-up below threshold");
    return g_fail ? 1 : 0;
}
