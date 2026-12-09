// Unit test: blake3_128_chain, the rolling 2,048-token prefix hash shared by every
// PrefixRing producer (plain prefill, PHOTON front anchor, PHOTON tail) and by
// lookup_longest_prefix. CPU only: no CUDA device, no model weights.
//
// What is pinned, and why:
//   - golden vectors: the hash format is a de-facto interface between the code that
//     captures and the code that looks up. A silent change would not break any build;
//     it would only make every restore miss.
//   - chain composition: the engine rebuilds a chain from token 0 when it continues
//     from a restored offset, so "rebuild, then extend" must equal "walk from zero".
//   - prefix property: a changed token must invalidate its own block and every later
//     block, and nothing before it.
//
// Exit code: 0 = all checks passed, 1 = at least one failed.
// `--dump` prints the golden vectors (used to regenerate the constants below).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

#include "prefix_ring_cache.cuh"

using hf::Hash128;
using hf::blake3_128_chain;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

constexpr int BLOCK = hf::PrefixRingCache::BLOCK_TOKENS; // 2,048

// splitmix64: deterministic on every platform, unlike std::mt19937_64 seeding rules.
std::vector<int64_t> make_tokens(int n, uint64_t seed) {
    std::vector<int64_t> t(static_cast<size_t>(n));
    uint64_t x = seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
    for (int i = 0; i < n; ++i) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        t[static_cast<size_t>(i)] = static_cast<int64_t>(z % 200000); // in-vocab ids
    }
    return t;
}

// The chain exactly as every producer and the lookup build it: block k hashes
// block k-1's hash plus tokens [k*2048 .. k*2048+2048).
std::vector<Hash128> chain_all(const std::vector<int64_t>& toks, int n_blocks) {
    std::vector<Hash128> out;
    Hash128 h{};
    for (int b = 0; b < n_blocks; ++b) {
        h = blake3_128_chain(h, toks.data() + static_cast<size_t>(b) * BLOCK, BLOCK);
        out.push_back(h);
    }
    return out;
}

bool same(const Hash128& a, const Hash128& b) { return a.hi == b.hi && a.lo == b.lo; }

struct Golden { int seed; int blocks; uint64_t hi; uint64_t lo; };

// Regenerate with: test_prefix_hash_chain --dump
const Golden kGolden[] = {
    {1, 1, 0xFC77F545DECCD894ULL, 0x5D69F0D3BB51C4B2ULL},
    {1, 2, 0x6350D197EFDD9430ULL, 0x9EEC1BCF5D29FD88ULL},
    {1, 4, 0x094B5EBBA3EC9D5CULL, 0xCF6B86170D8C7F48ULL},
    {2, 3, 0x7B1EC0F3490ED2C4ULL, 0xCECFCD8789CD2A4AULL},
};

} // namespace

int main(int argc, char** argv) {
    const bool dump = (argc > 1 && std::string_view(argv[1]) == "--dump");
    if (dump) {
        for (const Golden& g : kGolden) {
            const auto h = chain_all(make_tokens(g.blocks * BLOCK, static_cast<uint64_t>(g.seed)), g.blocks).back();
            std::printf("    {%d, %d, 0x%016llXULL, 0x%016llXULL},\n", g.seed, g.blocks,
                        static_cast<unsigned long long>(h.hi), static_cast<unsigned long long>(h.lo));
        }
        return 0;
    }

    std::printf("== prefix hash chain (block = %d tokens) ==\n", BLOCK);

    // 1. Golden vectors.
    bool golden_ok = true;
    for (const Golden& g : kGolden) {
        const auto toks = make_tokens(g.blocks * BLOCK, static_cast<uint64_t>(g.seed));
        const Hash128 h = chain_all(toks, g.blocks).back();
        if (h.hi != g.hi || h.lo != g.lo) {
            golden_ok = false;
            std::printf("    seed=%d blocks=%d: got 0x%016llX/0x%016llX want 0x%016llX/0x%016llX\n",
                        g.seed, g.blocks, static_cast<unsigned long long>(h.hi), static_cast<unsigned long long>(h.lo),
                        static_cast<unsigned long long>(g.hi), static_cast<unsigned long long>(g.lo));
        }
    }
    check(golden_ok, "golden vectors: hash format did not change");

    // 2. Determinism.
    {
        const auto a = chain_all(make_tokens(3 * BLOCK, 7), 3);
        const auto b = chain_all(make_tokens(3 * BLOCK, 7), 3);
        check(same(a[0], b[0]) && same(a[1], b[1]) && same(a[2], b[2]), "same tokens -> same chain");
    }

    // 3. Composition: a chain rebuilt from token 0 up to a restored offset and then
    //    extended (engine.cu Stage 0 after a restore, and the PHOTON tail loop) is the
    //    chain the lookup walks from zero.
    {
        const auto toks = make_tokens(4 * BLOCK, 11);
        const auto full = chain_all(toks, 4);

        Hash128 rebuilt{};
        for (int b = 0; b < 2; ++b) rebuilt = blake3_128_chain(rebuilt, toks.data() + b * BLOCK, BLOCK);
        const Hash128 extended = blake3_128_chain(rebuilt, toks.data() + 2 * BLOCK, BLOCK);
        const Hash128 extended2 = blake3_128_chain(extended, toks.data() + 3 * BLOCK, BLOCK);
        check(same(rebuilt, full[1]) && same(extended, full[2]) && same(extended2, full[3]),
              "rebuild-to-offset then extend == walk from zero");
    }

    // 4. Prefix property.
    {
        const auto base = make_tokens(4 * BLOCK, 23);
        auto mutated = base;
        mutated[static_cast<size_t>(2 * BLOCK + 700)] += 1; // inside block 2
        const auto hb = chain_all(base, 4);
        const auto hm = chain_all(mutated, 4);
        check(same(hb[0], hm[0]) && same(hb[1], hm[1]), "token change in block 2 leaves blocks 0..1 unchanged");
        check(!same(hb[2], hm[2]) && !same(hb[3], hm[3]), "token change in block 2 invalidates blocks 2..3");

        auto first = base;
        first[0] += 1;
        const auto hf = chain_all(first, 4);
        check(!same(hb[0], hf[0]) && !same(hb[3], hf[3]), "token change in block 0 invalidates every block");
    }

    // 5. Diffusion over one-bit token changes: 256 mutations, no repeat and none equal
    //    to the base hash.
    {
        const auto base = make_tokens(BLOCK, 99);
        const Hash128 h0 = chain_all(base, 1)[0];
        std::set<std::pair<uint64_t, uint64_t>> seen;
        bool collides = false;
        for (int i = 0; i < 256; ++i) {
            auto m = base;
            m[static_cast<size_t>(i * 8)] += 1;
            const Hash128 h = chain_all(m, 1)[0];
            if (same(h, h0)) collides = true;
            if (!seen.insert({h.hi, h.lo}).second) collides = true;
        }
        check(!collides, "256 single-token mutations -> 256 distinct non-base hashes");
    }

    // 6. The token count is part of the input: a block hash is not a prefix hash of a
    //    shorter or longer run of the same tokens.
    {
        const auto toks = make_tokens(BLOCK + 8, 5);
        const Hash128 h = blake3_128_chain(Hash128{}, toks.data(), BLOCK);
        const Hash128 h_short = blake3_128_chain(Hash128{}, toks.data(), BLOCK - 1);
        const Hash128 h_long = blake3_128_chain(Hash128{}, toks.data(), BLOCK + 8);
        check(!same(h, h_short) && !same(h, h_long) && !same(h_short, h_long), "count is hashed (2047 / 2048 / 2056 differ)");
    }

    std::printf("== prefix hash chain: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
