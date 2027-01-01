#pragma once

#include <cstdint>

namespace mi::moss_dit {

// Guarded Pascal attention protects the noisy part of the trajectory. W4A4 projections amplify
// small attention differences even late in denoising, so only use DP4A near the clean endpoint.
// Use the actual model timestep (1000 * sigma, or the data-space step code), not the step index.
inline constexpr int dp4a_guard_timestep(bool int4) { return int4 ? 100 : 850; }

inline constexpr std::uint64_t kDp4aGuardNumericsVersion = 1;

// Per request, across passes. Count completed DiT forwards, not solver steps or reference prefill.
struct Dp4aGuardStats {
  std::uint64_t exact_calls = 0;
  std::uint64_t dp4a_calls = 0;
};

}  // namespace mi::moss_dit
