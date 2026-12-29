#pragma once

#include <cstdint>
#include <vector>

namespace nefon {

// Returns the built-in corpus frequency-sorted top-32K FR-Spec token ID table for
// Muse-Glimmer-1.5-30B (vocab_size == 202048), or an empty vector for other vocabs.
std::vector<int32_t> muse_glimmer_default_frspec_d2t(int vocab_size);

} // namespace nefon
