#include "kernels/sm60/sm60.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include "core/cuda_check.h"

namespace mi::kernels::sm60 {
namespace {

using bf16 = __nv_bfloat16;
constexpr int kWarps = 8, kRowsPerWarp = 2, kQueries = kWarps * kRowsPerWarp, kKeys = 8;

struct Rows {
  bf16* data;
  std::int64_t row_stride, head_stride;

  __device__ bf16* at(int row, int head) const {
    return data + row * row_stride + head * head_stride;
  }
};

// DiT and SnapRef: each lane owns four of the original warp's partial dot products,
// at offsets 0, 8, 16 and 24. For long sequences reuse each K/V tile across 48 queries
// instead of 32: three queries per group still fit in registers on Pascal.
constexpr int kDitThreads = 128, kLanes = 8, kGroups = kDitThreads / kLanes;
constexpr int kDitKeys = 16;

__device__ __forceinline__ float4 load_columns(const bf16* p) {
  return make_float4(__bfloat162float(p[0]), __bfloat162float(p[32]), __bfloat162float(p[64]), __bfloat162float(p[96]));
}

__device__ __forceinline__ float dot(float4 a, float4 b) {
  float s = fmaf(a.x, b.x, 0.f);
  s = fmaf(a.y, b.y, s);
  s = fmaf(a.z, b.z, s);
  return fmaf(a.w, b.w, s);
}

template <int QueriesPerGroup>
__global__ void dit_attention(Rows q, Rows k, Rows v, Rows out, const int* cu_q, const int* cu_k,
                              int heads_per_kv, int total_q, float scale, float* lse) {
  __shared__ float4 keys[kDitKeys][32], values[kDitKeys][32];
  const int seq = blockIdx.z, head = blockIdx.y, tid = threadIdx.x;
  const int q_start = cu_q[seq], k_start = cu_k[seq];
  const int q_len = cu_q[seq + 1] - q_start, k_len = cu_k[seq + 1] - k_start;
  const int first = static_cast<int>(blockIdx.x) * (QueriesPerGroup * kGroups);
  if (first >= q_len) return;
  const int kv_head = head / heads_per_kv, lane = tid % kLanes, group = tid / kLanes;
  float4 query[QueriesPerGroup][4], acc[QueriesPerGroup][4]{};
  float maximum[QueriesPerGroup], sum[QueriesPerGroup]{};
  // Keep the entire warp active for the shuffles, including a partial last query tile.
#pragma unroll
  for (int r = 0; r < QueriesPerGroup; ++r) {
    maximum[r] = -CUDART_INF_F;
    const int row = first + min(group + r * kGroups, q_len - first - 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) query[r][i] = load_columns(q.at(q_start + row, head) + lane + i * kLanes);
  }
  constexpr int kWarpsPerTile = kDitThreads / 32;
  static_assert(kDitKeys % kWarpsPerTile == 0);
  const int warp = tid / 32, col = tid % 32;
  const bf16* kp = k_len ? k.at(k_start, kv_head) + col : nullptr;
  const bf16* vp = k_len ? v.at(k_start, kv_head) + col : nullptr;
  for (int j0 = 0; j0 < k_len;) {
    const int count = min(kDitKeys, k_len - j0);
    // Each warp stages one K/V row per iteration. Only the first count rows are consumed.
#pragma unroll
    for (int i = 0; i < kDitKeys; i += kWarpsPerTile) {
      const int j = warp + i, row = j0 + min(j, count - 1);
      keys[j][col] = load_columns(kp + row * k.row_stride);
      values[j][col] = load_columns(vp + row * v.row_stride);
    }
    __syncthreads();
#pragma unroll 2
    for (int j = 0; j < count; ++j) {
      float4 key[4], value[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        key[i] = keys[j][lane + i * kLanes];
        value[i] = values[j][lane + i * kLanes];
      }
      float score[QueriesPerGroup];
#pragma unroll
      for (int r = 0; r < QueriesPerGroup; ++r) {
        // Same reduction tree as the warp-wide dot: 16 and 8 locally, then 4, 2, 1 across lanes.
        score[r] = (dot(query[r][0], key[0]) + dot(query[r][2], key[2])) +
                   (dot(query[r][1], key[1]) + dot(query[r][3], key[3]));
      }
#pragma unroll
      for (int d = kLanes / 2; d > 0; d /= 2) {
#pragma unroll
        for (int r = 0; r < QueriesPerGroup; ++r) score[r] += __shfl_xor_sync(0xffffffffu, score[r], d);
      }
#pragma unroll
      for (int r = 0; r < QueriesPerGroup; ++r) {
        const float s = score[r] * scale;
        const float next_max = fmaxf(maximum[r], s);
        const float old = __expf(maximum[r] - next_max), weight = __expf(s - next_max);
        maximum[r] = next_max;
        sum[r] = fmaf(sum[r], old, weight);
        // Match the warp kernel's rounding: round V * weight before the fused multiply-add.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          auto& a = acc[r][i];
          a.x = fmaf(a.x, old, __fmul_rn(value[i].x, weight));
          a.y = fmaf(a.y, old, __fmul_rn(value[i].y, weight));
          a.z = fmaf(a.z, old, __fmul_rn(value[i].z, weight));
          a.w = fmaf(a.w, old, __fmul_rn(value[i].w, weight));
        }
      }
    }
    __syncthreads();
    j0 += count;
  }
#pragma unroll
  for (int r = 0; r < QueriesPerGroup; ++r) {
    const int offset = group + r * kGroups;
    if (offset >= q_len - first) continue;
    const int row = q_start + first + offset;
    const float inv = sum[r] == 0.f ? 0.f : 1.f / sum[r];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      bf16* dst = out.at(row, head) + lane + i * kLanes;
      dst[0] = __float2bfloat16_rn(acc[r][i].x * inv);
      dst[32] = __float2bfloat16_rn(acc[r][i].y * inv);
      dst[64] = __float2bfloat16_rn(acc[r][i].z * inv);
      dst[96] = __float2bfloat16_rn(acc[r][i].w * inv);
    }
    if (lane == 0) lse[static_cast<std::int64_t>(head) * total_q + row] =
        sum[r] == 0.f ? CUDART_INF_F : maximum[r] + logf(sum[r]);
  }
}

// K and V are shared by all query warps in a block. Keep queries, the running softmax and the output
// in registers, widening BF16 to FP32 without a conversion buffer or a quadratic score matrix.
template <int Dim, bool Causal>
__global__ void attention_kernel(Rows q, Rows k, Rows v, Rows out, const int* cu_q, const int* cu_k,
                                 int heads_per_kv, int total_q, float scale, float* lse) {
  constexpr int kValues = Dim / 32;
  __shared__ float keys[kKeys][Dim], values[kKeys][Dim];
  const int seq = static_cast<int>(blockIdx.z), head = static_cast<int>(blockIdx.y);
  const int kv_head = head / heads_per_kv;
  const int q_start = cu_q[seq], k_start = cu_k[seq];
  const int q_len = cu_q[seq + 1] - q_start, k_len = cu_k[seq + 1] - k_start;
  const int first = static_cast<int>(blockIdx.x) * kQueries;
  if (first >= q_len) return;
  const int tile_end = first + min(kQueries, q_len - first);
  const int last_key = Causal ? k_len - (q_len - tile_end) : k_len;
  const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
  const int row0 = first + warp * kRowsPerWarp;
  float query[kRowsPerWarp][kValues], acc[kRowsPerWarp][kValues]{};
  float maximum[kRowsPerWarp], sum[kRowsPerWarp]{};
  int key_end[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const int row = row0 + r;
    maximum[r] = -CUDART_INF_F;
    key_end[r] = Causal ? k_len - (q_len - row - 1) : k_len;
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      query[r][i] = row < q_len ? __bfloat162float(q.at(q_start + row, head)[lane + i * 32]) : 0.f;
    }
  }
  for (int j0 = 0; j0 < last_key;) {
    const int count = min(kKeys, last_key - j0);
    for (int idx = tid; idx < count * Dim; idx += kWarps * 32) {
      const int j = idx / Dim, d = idx % Dim;
      keys[j][d] = __bfloat162float(k.at(k_start + j0 + j, kv_head)[d]);
      values[j][d] = __bfloat162float(v.at(k_start + j0 + j, kv_head)[d]);
    }
    __syncthreads();
    for (int j = 0; j < count; ++j) {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (row0 + r >= q_len || j0 + j >= key_end[r]) continue;
        float score = 0.f;
#pragma unroll
        for (int i = 0; i < kValues; ++i) score = fmaf(query[r][i], keys[j][lane + i * 32], score);
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) score += __shfl_down_sync(0xffffffffu, score, offset);
        score = __shfl_sync(0xffffffffu, score, 0) * scale;
        const float next_max = fmaxf(maximum[r], score);
        const float old = __expf(maximum[r] - next_max);
        const float weight = __expf(score - next_max);
        sum[r] = sum[r] * old + weight;
#pragma unroll
        for (int i = 0; i < kValues; ++i) acc[r][i] = acc[r][i] * old + values[j][lane + i * 32] * weight;
        maximum[r] = next_max;
      }
    }
    __syncthreads();
    j0 += count;
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (row0 + r >= q_len) continue;
    const int row = q_start + row0 + r;
    const float inv = sum[r] == 0.f ? 0.f : 1.f / sum[r];
#pragma unroll
    for (int i = 0; i < kValues; ++i) out.at(row, head)[lane + i * 32] = __float2bfloat16_rn(acc[r][i] * inv);
    if (lane == 0) lse[static_cast<std::int64_t>(head) * total_q + row] =
        sum[r] == 0.f ? CUDART_INF_F : maximum[r] + logf(sum[r]);
  }
}

}  // namespace

void flash_fwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out, const Tensor& cu_q,
               const Tensor& cu_k, int max_seqlen, bool causal, float scale, float* lse, cudaStream_t stream) {
  const auto rows = [](const Tensor& t) { return Rows{t.ptr<bf16>(), t.stride[0], t.stride[1]}; };
  const bool dit = !causal && max_seqlen > kQueries;
  const int per_group = max_seqlen >= 512 ? 3 : 2;
  const int queries = dit ? per_group * kGroups : kQueries;
  const dim3 grid(1u + static_cast<unsigned>(max_seqlen - 1) / queries, static_cast<unsigned>(q.dim(1)),
                  static_cast<unsigned>(cu_q.dim(0) - 1));
  const auto kernel = dit ? (per_group == 3 ? dit_attention<3> : dit_attention<2>)
                          : (causal ? attention_kernel<256, true> : attention_kernel<128, false>);
  const int threads = dit ? kDitThreads : kWarps * 32;
  kernel<<<grid, threads, 0, stream>>>(rows(q), rows(k), rows(v), rows(out), cu_q.ptr<int>(), cu_k.ptr<int>(),
                                      static_cast<int>(q.dim(1) / k.dim(1)), static_cast<int>(q.dim(0)), scale, lse);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::sm60
