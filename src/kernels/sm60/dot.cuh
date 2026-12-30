#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace mi::kernels::sm60 {

// Signed packs of four bytes. GP100 (sm_60) lacks DP4A but shares the Pascal compilation target.
__device__ __forceinline__ int dot4(int a, int b, int acc) {
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, acc);
#else
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    acc += static_cast<std::int8_t>(static_cast<unsigned>(a) >> i) *
           static_cast<std::int8_t>(static_cast<unsigned>(b) >> i);
  }
  return acc;
#endif
}

__device__ __forceinline__ int dot16(int4 a, int4 b, int acc) {
  acc = dot4(a.x, b.x, acc);
  acc = dot4(a.y, b.y, acc);
  acc = dot4(a.z, b.z, acc);
  return dot4(a.w, b.w, acc);
}

}  // namespace mi::kernels::sm60
