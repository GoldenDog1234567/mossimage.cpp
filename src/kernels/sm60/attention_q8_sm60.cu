// Pascal DiT attention. Quantize only Q and centered K; keep the original strided BF16 V and accumulate in FP32.
// sm_61/62 have DP4A but no tensor cores, and scalar FP16 arithmetic is much slower here than FP32.
#include "kernels/attention_q8/q8_kernels.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include "core/cuda_check.h"
#include "kernels/sm60/dot.cuh"

namespace mi::attention_q8::detail {
namespace {

using bf16 = __nv_bfloat16;
constexpr int kWarps = 8;  // pre-pass
constexpr int kThreads = 128, kLanes = 2, kQueries = kThreads / kLanes, kKeys = 16, kChunk = 8;
constexpr int kVectors = kHeadDim / 4, kCols = kVectors / kLanes;
static_assert(kHeadDim == 128 && kKeys % kChunk == 0);

template <class T>
struct Rows {
  T* data;
  std::int64_t row_stride, head_stride;

  __device__ T* at(int row, int head) const { return data + row * row_stride + head * head_stride; }
};

struct Packed {
  int2* codes;  // [token, head, 32]: four signed high bytes and their four signed residuals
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

__device__ __forceinline__ float max_abs(float4 x) {
  return fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
}

// A power-of-two scale preserves the BF16 significand whenever the value fits the fixed-point grid.
// Round amax/127 up to the next power of two, keeping even a zero row's reciprocal finite. Leaving the
// half-step above 127 unused prevents a positive residual carry from wrapping the high byte to -128.
template <int Lanes>
__device__ __forceinline__ float row_scale(float amax) {
#pragma unroll
  for (int d = Lanes / 2; d > 0; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  const unsigned bits = __float_as_uint(amax * (1.f / 127.f));
  return __uint_as_float(max(0x00800000u, (bits + 0x007fffffu) & 0x7f800000u));
}

// x / scale ~= hi + lo / 256. Bias before extracting the high byte so the low byte can be signed:
// hi = (n + 128) >> 8, lo = (n + 128) % 256 - 128, with n rounded just once.
__device__ __forceinline__ int2 pack4(float4 x, float inv) {
  const auto code = [inv](float f) { return __float2int_rn(f * inv * 256.f) + 128; };
  const unsigned ab = __byte_perm(code(x.x), code(x.y), 0x5410);
  const unsigned cd = __byte_perm(code(x.z), code(x.w), 0x5410);
  return make_int2(__byte_perm(ab, cd, 0x7531), __byte_perm(ab, cd, 0x6420) ^ 0x80808080u);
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
    // Snap the shared center to a binary grid too: arbitrary low bits in the mean would otherwise
    // introduce rounding error even for keys exactly representable on their row's grid.
    const float step = row_scale<32>(max_abs(sum));
    const auto center = [step](float x) { return rintf(x / step) * step; };
    sum = make_float4(center(sum.x), center(sum.y), center(sum.z), center(sum.w));
    means[(static_cast<std::int64_t>(seq) * gridDim.x + head) * kVectors + lane] = sum;
  }
}

// One warp per key. Separate scales preserve the dynamic range of individual image and text tokens.
__global__ void quantize_keys(Rows<const bf16> src, const int* cu, const float4* means, Packed dst) {
  const int seq = blockIdx.z, head = blockIdx.y, lane = threadIdx.x % 32;
  const int idx = blockIdx.x * kWarps + threadIdx.x / 32;
  const int start = cu[seq];
  if (idx >= cu[seq + 1] - start) return;
  const int row = start + idx;
  float4 x = load4(src.at(row, head) + 4 * lane);
  const float4 m = means[(static_cast<std::int64_t>(seq) * gridDim.y + head) * kVectors + lane];
  x.x -= m.x;
  x.y -= m.y;
  x.z -= m.z;
  x.w -= m.w;
  const float scale = row_scale<32>(max_abs(x));
  const int i = row * gridDim.y + head;
  if (lane == 0) dst.scales[i] = scale;
  dst.codes[i * kVectors + lane] = pack4(x, 1.f / scale);
}

// Each lane owns half a query. Even the two cross terms together fit exactly in int32 and float
// (2 * 64 * 128^2). Only convert after the integer reductions; do not drop the residual-residual term.
__device__ __forceinline__ float dot(const int2* query, const int2* key, int lane) {
  int hi = 0, cross = 0, lo = 0;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    const int2 a = query[c], b = key[lane + c * kLanes];
    hi = kernels::sm60::dot4(a.x, b.x, hi);
    cross = kernels::sm60::dot4(a.y, b.x, cross);
    cross = kernels::sm60::dot4(a.x, b.y, cross);
    lo = kernels::sm60::dot4(a.y, b.y, lo);
  }
  const float part = static_cast<float>(hi) + (static_cast<float>(cross) + static_cast<float>(lo) / 256.f) / 256.f;
  return part + __shfl_xor_sync(0xffffffffu, part, 1);
}

__global__ void dp4a_attention(Rows<const bf16> q, Packed k, Rows<const bf16> v, Rows<bf16> out, const int* cu_q,
                               const int* cu_k, int heads, int kv_heads, float scale) {
  __shared__ int2 keys[kKeys][kVectors];
  __shared__ float4 values[kKeys][kVectors];
  __shared__ float k_scale[kKeys];
  const int seq = blockIdx.z, head = blockIdx.y, kv_head = head / (heads / kv_heads);
  const int q_start = cu_q[seq], k_start = cu_k[seq];
  const int q_len = cu_q[seq + 1] - q_start, k_len = cu_k[seq + 1] - k_start;
  const int first = blockIdx.x * kQueries, tid = threadIdx.x, lane = tid % kLanes, group = tid / kLanes;
  if (first >= q_len) return;
  // Q is consumed once. Pack it here instead of allocating a second full set of codes in the arena.
  // Keep the whole warp active in the last tile and mask the excess rows at the store.
  const int row = q_start + min(first + group, q_len - 1);
  float4 x[kCols];
  float amax = 0.f;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    x[c] = load4(q.at(row, head) + (lane + c * kLanes) * 4);
    amax = fmaxf(amax, max_abs(x[c]));
  }
  const float s = row_scale<kLanes>(amax), q_scale = s * scale;
  int2 query[kCols];
#pragma unroll
  for (int c = 0; c < kCols; ++c) query[c] = pack4(x[c], 1.f / s);
  float4 acc[kCols]{};
  float maximum = -CUDART_INF_F, sum = 0.f;

  for (int j0 = 0; j0 < k_len;) {
    const int count = min(kKeys, k_len - j0);
    // Duplicate the last valid row in a partial tile. Its padding has zero probability below, and never reads
    // uninitialized V or the next sequence. No K/V access at all when the sequence has no keys.
    if (tid < kKeys) k_scale[tid] = k.scales[(k_start + j0 + min(tid, count - 1)) * kv_heads + kv_head];
#pragma unroll
    for (int i = tid; i < kKeys * kVectors; i += kThreads) {
      const int j = i / kVectors, kr = k_start + j0 + min(j, count - 1);
      keys[j][i % kVectors] = k.codes[(kr * kv_heads + kv_head) * kVectors + i % kVectors];
      values[j][i % kVectors] = load4(v.at(kr, kv_head) + (i % kVectors) * 4);
    }
    __syncthreads();

    // Online softmax in groups of eight keys. Rescale the running numerator and denominator just once per group.
#pragma unroll 1
    for (int off = 0; off < count; off += kChunk) {
      float weights[kChunk], next = maximum;
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        const int key = off + j;
        const float score = dot(query, keys[key], lane) * k_scale[key] * q_scale;
        weights[j] = key < count ? score : -CUDART_INF_F;
        next = fmaxf(next, weights[j]);
      }
      const float alpha = __expf(maximum - next);
      maximum = next;
      float partial = 0.f;
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
        weights[j] = __expf(weights[j] - next);
        partial += weights[j];
      }
      sum = fmaf(sum, alpha, partial);
#pragma unroll
      for (int c = 0; c < kCols; ++c) multiply(acc[c], alpha);
#pragma unroll
      for (int j = 0; j < kChunk; ++j) {
#pragma unroll
        for (int c = 0; c < kCols; ++c) accumulate(acc[c], values[off + j][lane + c * kLanes], weights[j]);
      }
    }
    __syncthreads();
    j0 += count;
  }

  if (first + group >= q_len) return;
  const float inv = sum == 0.f ? 0.f : 1.f / sum;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    float4 z = acc[c];
    multiply(z, inv);
    bf16* dst = out.at(row, head) + (lane + c * kLanes) * 4;
    dst[0] = __float2bfloat16_rn(z.x);
    dst[1] = __float2bfloat16_rn(z.y);
    dst[2] = __float2bfloat16_rn(z.z);
    dst[3] = __float2bfloat16_rn(z.w);
  }
}

}  // namespace

void run_dp4a(const PrepParams& p, void* out, std::int64_t out_row, std::int64_t out_head, float scale,
              cudaStream_t stream, cudaEvent_t prepass_done) {
  const Rows<const bf16> q{static_cast<const bf16*>(p.q), p.q_row, p.q_head};
  const Rows<const bf16> k{static_cast<const bf16*>(p.k), p.k_row, p.k_head};
  const Rows<const bf16> v{static_cast<const bf16*>(p.v), p.v_row, p.v_head};
  const Rows<bf16> o{static_cast<bf16*>(out), out_row, out_head};
  const Packed ki{reinterpret_cast<int2*>(p.k_i8), p.k_scale};
  auto* means = reinterpret_cast<float4*>(p.k_mean);
  const int blocks = 1 + (p.max_seqlen - 1) / kWarps;
  key_mean<<<dim3(p.kv_heads, p.batch), kWarps * 32, 0, stream>>>(k, p.cu_k, means);
  MI_CUDA_CHECK_LAUNCH();
  quantize_keys<<<dim3(blocks, p.kv_heads, p.batch), kWarps * 32, 0, stream>>>(k, p.cu_k, means, ki);
  MI_CUDA_CHECK_LAUNCH();
  if (prepass_done != nullptr) MI_CUDA_CHECK(cudaEventRecord(prepass_done, stream));
  const dim3 grid(1 + (p.max_seqlen - 1) / kQueries, p.heads, p.batch);
  dp4a_attention<<<grid, kThreads, 0, stream>>>(q, ki, v, o, p.cu_q, p.cu_k, p.heads, p.kv_heads, scale);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::attention_q8::detail
