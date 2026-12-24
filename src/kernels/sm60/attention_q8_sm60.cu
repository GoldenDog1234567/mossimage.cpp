// Pascal DiT attention. Quantize only Q and centered K; keep the original strided BF16 V and accumulate in FP32.
// sm_61/62 have DP4A but no tensor cores, and scalar FP16 arithmetic is much slower here than FP32.
#include "kernels/attention_q8/q8_kernels.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cfloat>

#include "core/cuda_check.h"
#include "kernels/sm60/dot.cuh"

namespace mi::attention_q8::detail {
namespace {

using bf16 = __nv_bfloat16;
constexpr int kWarps = 8;  // pre-pass
constexpr int kThreads = 128, kLanes = 2, kGroups = kThreads / kLanes, kRows = 2;
constexpr int kQueries = kRows * kGroups, kKeys = 32, kChunk = 8;
constexpr int kPacks = kHeadDim / 16, kVectors = kHeadDim / 4;
static_assert(kHeadDim == 128 && kKeys % kChunk == 0);

template <class T>
struct Rows {
  T* data;
  std::int64_t row_stride, head_stride;

  __device__ T* at(int row, int head) const { return data + row * row_stride + head * head_stride; }
};

struct Packed {
  int4* codes;  // [token, head, 8] packs of 16 signed bytes
  float* scales;
};

// Each warp reads a full head in consecutive 8-byte loads. Widen the four BF16s without rounding.
__device__ __forceinline__ float4 load4(const bf16* src) {
  const uint2 p = *reinterpret_cast<const uint2*>(src);
  return make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
                     __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u));
}

__device__ __forceinline__ void multiply(float4& x, float scale) {
  x.x *= scale;
  x.y *= scale;
  x.z *= scale;
  x.w *= scale;
}

__device__ __forceinline__ void accumulate(float4& x, float4 v, float weight) {
  x.x = fmaf(v.x, weight, x.x);
  x.y = fmaf(v.y, weight, x.y);
  x.z = fmaf(v.z, weight, x.z);
  x.w = fmaf(v.w, weight, x.w);
}

// Subtracting one vector from all keys of a sequence shifts each query's logits by a constant. Compute that
// vector separately for each KV head and sequence, in a fixed order independent of the other sequences' lengths.
__global__ void key_mean(Rows<const bf16> k, const int* cu, float4* means) {
  __shared__ float4 partial[kWarps][kVectors];
  const int seq = blockIdx.y, head = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int start = cu[seq], end = cu[seq + 1];
  float4 sum{};
  for (int i = start + warp; i < end; i += kWarps) accumulate(sum, load4(k.at(i, head) + 4 * lane), 1.f);
  partial[warp][lane] = sum;
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int i = 1; i < kWarps; ++i) accumulate(sum, partial[i][lane], 1.f);
    multiply(sum, 1.f / static_cast<float>(max(1, end - start)));
    means[(static_cast<std::int64_t>(seq) * gridDim.x + head) * kVectors + lane] = sum;
  }
}

// One warp per row. Separate scales preserve the dynamic range of individual image and text tokens.
__global__ void quantize(Rows<const bf16> src, const int* cu, const float4* means, Packed dst) {
  const int seq = blockIdx.z, head = blockIdx.y, lane = threadIdx.x % 32;
  const int idx = blockIdx.x * kWarps + threadIdx.x / 32;
  const int start = cu[seq];
  if (idx >= cu[seq + 1] - start) return;
  const int row = start + idx;
  float4 x = load4(src.at(row, head) + 4 * lane);
  if (means != nullptr) {
    const float4 m = means[(static_cast<std::int64_t>(seq) * gridDim.y + head) * kVectors + lane];
    x.x -= m.x;
    x.y -= m.y;
    x.z -= m.z;
    x.w -= m.w;
  }
  float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
  for (int d = 16; d > 0; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  const float scale = amax == 0.f ? 1.f : fmaxf(amax / 127.f, FLT_MIN);
  const float inv = 1.f / scale;
  const auto code = [&](float f) { return static_cast<signed char>(max(-127, min(127, __float2int_rn(f * inv)))); };
  const int i = row * gridDim.y + head;
  if (lane == 0) dst.scales[i] = scale;
  reinterpret_cast<char4*>(dst.codes)[i * kVectors + lane] = make_char4(code(x.x), code(x.y), code(x.z), code(x.w));
}

// A lane pair owns two query rows. Each lane keeps half the Q codes and half the output channels in registers.
// The pair shares INT32 dots with a single shuffle (128 * 127^2 fits exactly in both int32 and float).
__global__ void dp4a_attention(Packed q, Packed k, Rows<const bf16> v, Rows<bf16> out, const int* cu_q, const int* cu_k,
                               int heads, int kv_heads, float scale) {
  __shared__ int4 keys[kKeys][kPacks];
  __shared__ float4 values[kKeys][kVectors];
  __shared__ float k_scale[kKeys];
  const int seq = blockIdx.z, head = blockIdx.y, kv_head = head / (heads / kv_heads);
  const int q_start = cu_q[seq], k_start = cu_k[seq];
  const int q_len = cu_q[seq + 1] - q_start, k_len = cu_k[seq + 1] - k_start;
  const int first = blockIdx.x * kQueries, tid = threadIdx.x, lane = tid % kLanes, group = tid / kLanes;
  if (first >= q_len) return;
  int4 query[kRows][kPacks / kLanes];
  float4 acc[kRows][kVectors / kLanes]{};
  float q_scale[kRows], maximum[kRows], sum[kRows]{};
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    // Keep full warps participating in the shuffles; mask the excess queries at the store.
    const int row = q_start + min(first + group + r * kGroups, q_len - 1);
    const int i = row * heads + head;
#pragma unroll
    for (int c = 0; c < kPacks / kLanes; ++c) query[r][c] = q.codes[i * kPacks + lane + c * kLanes];
    q_scale[r] = q.scales[i] * scale;
    maximum[r] = -CUDART_INF_F;
  }

  for (int j0 = 0; j0 < k_len;) {
    const int count = min(kKeys, k_len - j0);
    // Duplicate the last valid row in a partial tile. Its padding has zero probability below, and never reads
    // uninitialized V or the next sequence. No K/V access at all when the sequence has no keys.
#pragma unroll
    for (int i = tid; i < kKeys * kPacks; i += kThreads) {
      const int j = i / kPacks, row = k_start + j0 + min(j, count - 1);
      keys[j][i % kPacks] = k.codes[(row * kv_heads + kv_head) * kPacks + i % kPacks];
    }
    if (tid < kKeys) k_scale[tid] = k.scales[(k_start + j0 + min(tid, count - 1)) * kv_heads + kv_head];
#pragma unroll
    for (int i = tid; i < kKeys * kVectors; i += kThreads) {
      const int j = i / kVectors, row = k_start + j0 + min(j, count - 1);
      values[j][i % kVectors] = load4(v.at(row, kv_head) + (i % kVectors) * 4);
    }
    __syncthreads();

    // Online softmax in groups of eight keys. Rescale the running numerator and denominator just once per group.
#pragma unroll 1
    for (int off = 0; off < count; off += kChunk) {
      float weights[kChunk][kRows], next[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) next[r] = maximum[r];
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        const int key = off + j;
        int dot[kRows]{};
#pragma unroll
        for (int c = 0; c < kPacks / kLanes; ++c) {
          const int4 pack = keys[key][lane + c * kLanes];
#pragma unroll
          for (int r = 0; r < kRows; ++r) dot[r] = kernels::sm60::dot16(query[r][c], pack, dot[r]);
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], 1);
          const float score = static_cast<float>(dot[r]) * k_scale[key] * q_scale[r];
          weights[j][r] = key < count ? score : -CUDART_INF_F;
          next[r] = fmaxf(next[r], weights[j][r]);
        }
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const float alpha = __expf(maximum[r] - next[r]);
        maximum[r] = next[r];
        float partial = 0.f;
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          weights[j][r] = __expf(weights[j][r] - next[r]);
          partial += weights[j][r];
        }
        sum[r] = fmaf(sum[r], alpha, partial);
#pragma unroll
        for (int c = 0; c < kVectors / kLanes; ++c) multiply(acc[r][c], alpha);
      }
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
#pragma unroll
        for (int c = 0; c < kVectors / kLanes; ++c) {
          const float4 val = values[off + j][lane + c * kLanes];
#pragma unroll
          for (int r = 0; r < kRows; ++r) accumulate(acc[r][c], val, weights[j][r]);
        }
      }
    }
    __syncthreads();
    j0 += count;
  }

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int row = first + group + r * kGroups;
    if (row >= q_len) continue;
    const float inv = sum[r] == 0.f ? 0.f : 1.f / sum[r];
#pragma unroll
    for (int c = 0; c < kVectors / kLanes; ++c) {
      float4 z = acc[r][c];
      multiply(z, inv);
      bf16* dst = out.at(q_start + row, head) + (lane + c * kLanes) * 4;
      dst[0] = __float2bfloat16_rn(z.x);
      dst[1] = __float2bfloat16_rn(z.y);
      dst[2] = __float2bfloat16_rn(z.z);
      dst[3] = __float2bfloat16_rn(z.w);
    }
  }
}

}  // namespace

void run_dp4a(const PrepParams& p, void* out, std::int64_t out_row, std::int64_t out_head, float scale,
              cudaStream_t stream, cudaEvent_t prepass_done) {
  const Rows<const bf16> q{static_cast<const bf16*>(p.q), p.q_row, p.q_head};
  const Rows<const bf16> k{static_cast<const bf16*>(p.k), p.k_row, p.k_head};
  const Rows<const bf16> v{static_cast<const bf16*>(p.v), p.v_row, p.v_head};
  const Rows<bf16> o{static_cast<bf16*>(out), out_row, out_head};
  const Packed qi{reinterpret_cast<int4*>(p.q_i8), p.q_scale}, ki{reinterpret_cast<int4*>(p.k_i8), p.k_scale};
  auto* means = reinterpret_cast<float4*>(p.k_mean);
  const int blocks = 1 + (p.max_seqlen - 1) / kWarps;
  key_mean<<<dim3(p.kv_heads, p.batch), kWarps * 32, 0, stream>>>(k, p.cu_k, means);
  MI_CUDA_CHECK_LAUNCH();
  quantize<<<dim3(blocks, p.heads, p.batch), kWarps * 32, 0, stream>>>(q, p.cu_q, nullptr, qi);
  MI_CUDA_CHECK_LAUNCH();
  quantize<<<dim3(blocks, p.kv_heads, p.batch), kWarps * 32, 0, stream>>>(k, p.cu_k, means, ki);
  MI_CUDA_CHECK_LAUNCH();
  if (prepass_done != nullptr) MI_CUDA_CHECK(cudaEventRecord(prepass_done, stream));
  const dim3 grid(1 + (p.max_seqlen - 1) / kQueries, p.heads, p.batch);
  dp4a_attention<<<grid, kThreads, 0, stream>>>(qi, ki, v, o, p.cu_q, p.cu_k, p.heads, p.kv_heads, scale);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::attention_q8::detail
