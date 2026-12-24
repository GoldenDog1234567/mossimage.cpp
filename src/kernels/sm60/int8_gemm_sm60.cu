#include "kernels/sm60/sm60.h"

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#include "kernels/quant/int8_gemm_impl.cuh"
#include "kernels/sm60/dot.cuh"

namespace mi::kernels::sm60 {
namespace {

namespace qd = quant::detail;
using bf16 = __nv_bfloat16;
enum class Epilogue { kPlain, kResidual, kSitu };

// The sm_80 SiTU tables are in a different CUDA module. Tabulate the same rounded factors
// on Pascal (256 KiB per device), including every non-finite BF16 bit pattern.
constexpr int kBf16Values = 1 << 16;
__device__ std::uint16_t g_situ_hidden[kBf16Values], g_situ_gate[kBf16Values];

__global__ void fill_situ_tables() {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const float x = __uint_as_float(static_cast<std::uint32_t>(i) << 16);
  g_situ_hidden[i] = __bfloat16_as_ushort(__float2bfloat16_rn(qd::situ_hidden_factor(x)));
  g_situ_gate[i] = __bfloat16_as_ushort(__float2bfloat16_rn(qd::situ_gate_factor(x)));
}

void ensure_situ_tables(cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  static std::atomic<bool> ready[kMaxDevices]{};
  static std::mutex mutex;
  int dev = 0;
  MI_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= kMaxDevices) throw std::runtime_error("mi::kernels::sm60: device ordinal out of range");
  if (ready[dev].load(std::memory_order_acquire)) return;

  // As in quant::detail::situ_factor_tables, a captured fill belongs to the graph;
  // only publish a fill that has actually completed, so other streams can read it.
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  MI_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  const auto fill = [&] {
    fill_situ_tables<<<kBf16Values / 256, 256, 0, stream>>>();
    MI_CUDA_CHECK_LAUNCH();
  };
  if (capture != cudaStreamCaptureStatusNone) {
    fill();
    return;
  }
  const std::lock_guard<std::mutex> lock(mutex);
  if (ready[dev].load(std::memory_order_relaxed)) return;
  fill();
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  ready[dev].store(true, std::memory_order_release);
}

constexpr int kCols = 64, kThreads = 128;
constexpr int kRowThreads = 8, kColThreads = 16;
constexpr int kThreadCols = kCols / kColThreads;
constexpr int kPackBytes = sizeof(int4);
// Map consecutive blocks to a short band of output columns, sharing the input rows in L2.
constexpr int kColumnTiles = 8;

template <int Packs>
__device__ __forceinline__ int shared_row(int row, int pack) {
  // Eight 16-byte writes fill one 128-byte shared-memory transaction. XOR the low row bits so
  // that the lanes scattering different K packs within a transaction write distinct banks.
  return row ^ (pack * (8 / Packs));
}

// Both operands can use the same permutation along K: collect even and odd nibbles separately instead of
// interleaving the bytes again. In the fast path each signed nibble occupies the high half of a signed byte,
// so DP4A computes 256 times the dot product. The launch limits K to keep even (-8)*(-8) in int32 range.
// For arbitrary K sign-extend in parallel: bias each nibble to [0,15], add 120 (no carries), flip the sign bit.
template <bool Shifted>
__device__ __forceinline__ int4 expand(uint2 p) {
  if constexpr (Shifted) {
    constexpr unsigned mask = 0xf0f0f0f0u;
    return make_int4((p.x << 4) & mask, p.x & mask, (p.y << 4) & mask, p.y & mask);
  } else {
    const auto extend = [](unsigned v) { return (((v & 0x0f0f0f0fu) ^ 0x08080808u) + 0x78787878u) ^ 0x80808080u; };
    return make_int4(extend(p.x), extend(p.x >> 4), extend(p.y), extend(p.y >> 4));
  }
}

template <bool FullK, int Packs, int Lines, class Byte>
__device__ __forceinline__ void stage(int4 (&tile)[Packs][Lines], int line, int pack, const Byte* src, int index,
                                       int count) {
  if constexpr (std::is_same_v<Byte, std::uint8_t>) {
    const uint4 v = FullK || index < count ? reinterpret_cast<const uint4*>(src)[index] : uint4{};
    tile[2 * pack][line] = expand<FullK>(make_uint2(v.x, v.y));
    tile[2 * pack + 1][line] = expand<FullK>(make_uint2(v.z, v.w));
  } else {
    tile[pack][line] = FullK || index < count ? reinterpret_cast<const int4*>(src)[index] : int4{};
  }
}

template <int Rows, int Packs, Epilogue E, bool FullK, class Operands>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
// The scalar dot products have more live temporaries; a minimum residency target spills them to local memory.
__global__ __launch_bounds__(kThreads)
#else
// The 64- and 96-row tiles already use 16 and 20 KiB of shared memory. Allow enough registers
// for two packs of independent DP4As without spilling operands to local memory.
__global__ __launch_bounds__(kThreads, Rows == 96 ? 3 : Rows == 64 ? 4 : 8)
#endif
void int_gemm_kernel(Operands p, const bf16* bias, const bf16* gate, bf16* out, std::int64_t ldo) {
  constexpr bool kPacked = std::is_same_v<Operands, quant4::Int4Operands>;
  constexpr int kPerByte = kPacked ? 2 : 1, kLoadPacks = Packs / kPerByte;
  constexpr int kShift = kPacked && FullK ? 8 : 0;
  constexpr bool kSitu = E == Epilogue::kSitu;
  constexpr int kOutCols = kSitu ? kCols / 2 : kCols;
  constexpr int kThreadRows = Rows / kRowThreads;
  // Each global load is a 16-byte run along K. Transpose the packs in shared memory so that lanes
  // computing different columns read adjacent weight packs, while lanes sharing a row broadcast X.
  __shared__ int4 xs[Packs][Rows], ws[Packs][kCols];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kBand = FullK ? kColumnTiles : 1;
  const int row0 = static_cast<int>(blockIdx.x / kBand) * Rows;
  const int col0 = static_cast<int>(blockIdx.y * kBand + blockIdx.x % kBand) * kOutCols;
  const int row_lane = tid / kColThreads, col_lane = tid % kColThreads;
  const int weight_cols = static_cast<int>(p.n);
  const int out_cols = kSitu ? weight_cols / 2 : weight_cols;
  if (col0 >= out_cols) return;
  const int packs = static_cast<int>(p.k / (kPerByte * kPackBytes));
  int sums[kThreadRows][kThreadCols]{};

  // Make the number of loads per thread compile-time constant. The row addresses do not depend
  // on K. Clamp edge rows/columns (their outputs are discarded), zero only the partial K tile.
  constexpr int kLoadRows = kThreads / kLoadPacks;
  static_assert((Rows < kLoadRows || Rows % kLoadRows == 0) && kOutCols % kLoadRows == 0);
  const int load_row = tid / kLoadPacks, load_pack = tid % kLoadPacks;
  const int line = shared_row<kLoadPacks>(load_row, load_pack);
  const int last_row = static_cast<int>(p.m) - 1;
#pragma unroll 1
  for (int start = 0; start < packs; start += kLoadPacks) {
    const int index = start + load_pack;
#pragma unroll
    for (int i = 0; i < Rows; i += kLoadRows) {
      if constexpr (Rows < kLoadRows) {
        if (load_row >= Rows) continue;
      }
      const int row = min(row0 + load_row + i, last_row);
      stage<FullK>(xs, line + i, load_pack, p.x_q + row * p.ldx, index, packs);
    }
#pragma unroll
    for (int i = 0; i < kCols; i += kLoadRows) {
      const int col = min(col0 + load_row + i % kOutCols, out_cols - 1);
      const int weight_row = col + (kSitu && i >= kOutCols ? out_cols : 0);
      stage<FullK>(ws, line + i, load_pack, p.w + weight_row * (p.k / kPerByte), index, packs);
    }
    __syncthreads();
    // All row and column steps are multiples of eight, so the XOR affects only the base index.
#if __CUDA_ARCH__ >= 610
    constexpr int kUnroll = Rows >= 64 ? 2 : 1;
#else
    constexpr int kUnroll = 1;
#endif
#pragma unroll kUnroll
    for (int pack = 0; pack < Packs; ++pack) {
      const int wi = shared_row<kLoadPacks>(col_lane, pack / kPerByte);
      const int xi = shared_row<kLoadPacks>(row_lane, pack / kPerByte);
      int4 w[kThreadCols];
#pragma unroll
      for (int c = 0; c < kThreadCols; ++c) w[c] = ws[pack][wi + c * kColThreads];
#pragma unroll
      for (int r = 0; r < kThreadRows; ++r) {
        const int4 x = xs[pack][xi + r * kRowThreads];
#pragma unroll
        for (int c = 0; c < kThreadCols; ++c) sums[r][c] = dot16(x, w[c], sums[r][c]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kThreadRows; ++r) {
    const int row = row0 + row_lane + r * kRowThreads;
    if (row >= p.m) continue;
    const float x_scale = p.x_scale[row];
#pragma unroll
    for (int c = 0; c < kOutCols / kColThreads; ++c) {
      const int col = col0 + col_lane + c * kColThreads;
      if (col >= out_cols) continue;
      bf16& dst = out[row * ldo + col];
      float value = qd::dequant(__int2float_rn(sums[r][c] >> kShift), x_scale, p.w_scale[col],
                                bias ? __bfloat162float(bias[col]) : 0.f);
      if constexpr (kSitu) {
        constexpr int kGateOffset = kThreadCols / 2;
        const float h = qd::rbf(value);
        const float g = qd::rbf(qd::dequant(__int2float_rn(sums[r][c + kGateOffset] >> kShift), x_scale,
                                           p.w_scale[col + out_cols], 0.f));
        value = qd::mul(qd::bf16_entry(g_situ_hidden, qd::bf16_index(h)), qd::bf16_entry(g_situ_gate, qd::bf16_index(g)));
      } else if constexpr (E == Epilogue::kResidual) {
        value = qd::add(__bfloat162float(dst), qd::rbf(qd::mul(qd::rbf(value), __bfloat162float(gate[col]))));
      }
      dst = __float2bfloat16_rn(value);
    }
  }
}

template <int Rows, int Packs, Epilogue E, class Operands>
void launch_tile(const Operands& p, const bf16* bias, const bf16* gate, bf16* out, std::int64_t ldo,
                 cudaStream_t stream) {
  constexpr int kColumns = E == Epilogue::kSitu ? kCols / 2 : kCols;
  const auto cols = E == Epilogue::kSitu ? p.n / 2 : p.n;
  const auto tiles_m = static_cast<unsigned>((p.m + Rows - 1) / Rows);
  const auto tiles_n = static_cast<unsigned>((cols + kColumns - 1) / kColumns);
  if constexpr (Rows == 96) {
    // The large DiT projections have complete 128-byte K tiles. Hoist the tail
    // check out of the inner loop while still clamping partial rows and columns.
    if (p.k % (Packs * kPackBytes) == 0 && p.k <= quant::kMaxInt8GemmK) {
      const dim3 grid(tiles_m * kColumnTiles, (tiles_n + kColumnTiles - 1) / kColumnTiles);
      int_gemm_kernel<Rows, Packs, E, true><<<grid, kThreads, 0, stream>>>(p, bias, gate, out, ldo);
      return;
    }
  }
  int_gemm_kernel<Rows, Packs, E, false><<<dim3(tiles_m, tiles_n), kThreads, 0, stream>>>(p, bias, gate, out, ldo);
}

template <Epilogue E>
void launch(const quant::Int8Operands& p, const bf16* bias, const bf16* gate, bf16* out, std::int64_t ldo,
             cudaStream_t stream) {
  // Short prompts need less row padding; large model linears can use a taller tile to reuse weights.
  if (p.m <= 8) {
    launch_tile<8, 4, E>(p, bias, gate, out, ldo, stream);
  } else if (p.m >= 128 && p.n >= 1024) {
    // At 4096+ rows, the banded full-K kernel saves more than the extra padding
    // (at most 64 rows). Shorter sequences still prefer the tile with less padding.
    const auto padded = [&](int rows) { return (p.m + rows - 1) / rows * rows; };
    if ((p.m >= 4096 && p.k % (8 * kPackBytes) == 0) || padded(96) <= padded(64)) {
      launch_tile<96, 8, E>(p, bias, gate, out, ldo, stream);
    } else {
      launch_tile<64, 8, E>(p, bias, gate, out, ldo, stream);
    }
  } else {
    launch_tile<32, 8, E>(p, bias, gate, out, ldo, stream);
  }
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace

// These are reached after the public quant entry points validate the same shapes and alignment as the other kernels.
void int8_gemm(const quant::Int8Operands& op, const bf16* bias, bf16* out, std::int64_t ldo, cudaStream_t stream) {
  launch<Epilogue::kPlain>(op, bias, nullptr, out, ldo, stream);
}

void int8_gemm_gated_residual(const quant::Int8Operands& op, const bf16* bias, const bf16* gate,
                              bf16* residual, std::int64_t ldr, cudaStream_t stream) {
  launch<Epilogue::kResidual>(op, bias, gate, residual, ldr, stream);
}

void int8_gemm_situ_glu(const quant::Int8Operands& op, bf16* out, std::int64_t ldo, cudaStream_t stream) {
  ensure_situ_tables(stream);
  launch<Epilogue::kSitu>(op, nullptr, nullptr, out, ldo, stream);
}

void int4_gemm(const quant4::Int4Operands& op, const bf16* bias, bf16* out, std::int64_t ldo, cudaStream_t stream) {
  launch_tile<96, 8, Epilogue::kPlain>(op, bias, nullptr, out, ldo, stream);
  MI_CUDA_CHECK_LAUNCH();
}

void int4_gemm_gated_residual(const quant4::Int4Operands& op, const bf16* bias, const bf16* gate,
                              bf16* residual, std::int64_t ldr, cudaStream_t stream) {
  launch_tile<96, 8, Epilogue::kResidual>(op, bias, gate, residual, ldr, stream);
  MI_CUDA_CHECK_LAUNCH();
}

void int4_gemm_situ_glu(const quant4::Int4Operands& op, bf16* out, std::int64_t ldo, cudaStream_t stream) {
  ensure_situ_tables(stream);
  launch_tile<96, 8, Epilogue::kSitu>(op, nullptr, nullptr, out, ldo, stream);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::sm60
