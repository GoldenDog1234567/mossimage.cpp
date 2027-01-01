#include "models/moss_dit/snapref.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/cuda_check.h"
#include "kernels/sm75/sm75.h"
#include "models/moss_dit/dit_kernels.h"
#include "util/json.h"
#include "weights/quant/quant_codec.h"

namespace mi::moss_dit {
namespace {

using bf16 = __nv_bfloat16;
using runtime::align_up;
using weights::DType;
constexpr int kThreads = 256;
constexpr const char* kSites[] = {"q", "k", "v", "o", "ffn_up_gate", "ffn_down"};
constexpr int kInputs[] = {kDim, kDim, kDim, kDim, kDim, kFfnDim};
constexpr int kOutputs[] = {kDim, kDim, kDim, kDim, 2 * kFfnDim, kDim};

bool reads_site(int site, bool prefill) {
  return prefill || site == static_cast<int>(SnapSite::kQ) || site == static_cast<int>(SnapSite::kO);
}

std::size_t bank_bytes(int rank, bool prefill) {
  std::size_t n = 0;
  for (int site = 0; site < static_cast<int>(SnapSite::kCount); ++site) {
    if (reads_site(site, prefill)) {
      n += align_up(rank * kInputs[site] * sizeof(bf16)) + align_up(rank * kOutputs[site] * sizeof(bf16));
    }
  }
  return n;
}

__global__ void restore(const void* source, const float* scales, std::uint16_t* out, int stride, int cols,
                        std::int64_t n, DType dtype, bool fp16) {
  const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto row = i / cols, src = row * stride + i % cols;
  float v;
  if (dtype == DType::kF8E4M3) {
    const unsigned code = static_cast<const std::uint8_t*>(source)[src];
    const int exponent = (code >> 3) & 15, mantissa = code & 7;
    v = exponent == 0 ? mantissa * 0x1p-9f : __uint_as_float(((exponent + 120) << 23) | (mantissa << 20));
    if ((code & 127) == 127) v = __uint_as_float(0x7fc00000);  // the E4M3FN NaN code
    v = (code & 128 ? -v : v) * scales[row];
  } else if (dtype == DType::kF32) {
    v = static_cast<const float*>(source)[src];
  } else if (dtype == DType::kF16) {
    v = __half2float(static_cast<const __half*>(source)[src]);
  } else {
    v = __bfloat162float(static_cast<const bf16*>(source)[src]);
  }
  const bf16 b = __float2bfloat16_rn(v);
  out[i] = fp16 ? __half_as_ushort(__float2half_rn(__bfloat162float(b))) : __bfloat16_as_ushort(b);
}

__global__ void add_delta(bf16* out, const bf16* base, const bf16* delta, int width, std::int64_t ld_out,
                          std::int64_t ld_base, std::int64_t n, float scale) {
  const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto r = i / width, c = i % width;
  const float d = __bfloat162float(__float2bfloat16_rn(__bfloat162float(delta[i]) * scale));
  out[r * ld_out + c] = __float2bfloat16_rn(__bfloat162float(base[r * ld_base + c]) + d);
}

__global__ void add_read(bf16* attn, bf16* read, const float* lam, float strength, float row_scale, std::int64_t n) {
  const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int head = static_cast<int>(i % kDim) / kHeadDim;
  const float gain = __bfloat162float(__float2bfloat16_rn(strength * lam[head]));
  const float term = __bfloat162float(__float2bfloat16_rn(__bfloat162float(read[i]) * gain));
  const float scaled = __bfloat162float(__float2bfloat16_rn(term * row_scale));
  attn[i] = __float2bfloat16_rn(__bfloat162float(attn[i]) + scaled);
  read[i] = __float2bfloat16_rn(scaled);
}

SnapRef::Rotation key_rotation(int len) {
  SnapRef::Rotation r{};
  for (int p = 0; p < 16; ++p) {
    const double phase = len * std::pow(10000.0, -static_cast<double>(p) / 16);
    r.cos[p] = static_cast<float>(std::cos(phase));
    r.sin[p] = static_cast<float>(std::sin(phase));
  }
  return r;
}

// Without scratch, rotate the interleaved keys in place once. With two CFG positions, leave the original
// keys untouched and emit one contiguous layer at a time, always rounding from the same f=0 input.
__global__ void rotate(bf16* kv, bf16* scratch, std::int64_t n, SnapRef::Rotation rotation) {
  const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto token = i / (kHeads * 64);
  const int h = i / 64 % kHeads, p = i % 64;
  const auto col = h * kHeadDim + p;
  bf16* src = kv + token * 2 * kDim + col;
  bf16* dst = scratch != nullptr ? scratch + token * kDim + col : src;
  if (p >= 16 && p < 32) {
    const float a = __bfloat162float(src[0]), b = __bfloat162float(src[64]);
    const int j = p - 16;
    const float c = rotation.cos[j], s = rotation.sin[j];
    dst[0] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)));
    dst[64] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c)));
  } else if (scratch != nullptr) {
    dst[0] = src[0];
    dst[64] = src[64];
  }
}

}  // namespace

SnapAdapter::SnapAdapter(const std::filesystem::path& path, std::string_view mode, std::size_t refs, bool prefer_multi)
    : file_(path), mapped_(path) {
  const auto fmt = file_.metadata().find("snapref");
  if (fmt == file_.metadata().end()) throw weights::FormatError(path, "", "missing SnapRef Moss metadata");
  const auto header = json::parse(fmt->second, {.max_values = 4096});
  const bool style = header.find("arm") != nullptr && header.at("arm").as_string() == "v4_style";
  mode_ = mode == "auto" ? style ? "style" : "character" : std::string(mode);
  if (prefer_multi && mode_ == "character" && refs >= 2 && header.find("multi")) mode_ = "multi";
  if ((mode_ == "style" && !style) || (mode_ == "multi" && (refs < 2 || header.find("multi") == nullptr)) ||
      (mode_ != "style" && mode_ != "character" && mode_ != "multi")) {
    throw weights::FormatError(path, "", "SnapRef mode needs a compatible bank; multi needs at least two references");
  }
  const bool multi = mode_ == "multi", character = mode_ == "character" && style;
  const auto& meta = multi ? header.at("multi") : header;
  const auto& format = meta.at("format").as_string();
  if ((format != "snapref-moss/1" && format != "snapref-moss-train/1") || meta.at("wiring").as_string() != "TA" ||
      meta.at("layers").as_int() != kLayers || meta.at("heads").as_int() != kHeads || meta.at("dim").as_int() != kDim) {
    throw weights::FormatError(path, "", "expected a SnapRef Moss TA adapter for the 42-layer MOSS DiT");
  }
  const auto stored = meta.at("rank").as_int();
  const auto rank = character ? meta.at("character_rank").as_int() : stored;
  const auto alpha = meta.at("alpha").as_double();
  if (rank <= 0 || stored < rank || stored > 512 || !(alpha > 0) || alpha > 1e4 ||
      (character && (rank == stored || alpha != static_cast<double>(stored)))) {
    throw weights::FormatError(path, "", "invalid SnapRef rank or alpha");
  }
  if (const auto* step = meta.find("ref_rope_step")) {
    const auto value = step->as_int();
    if (value != 0 && value != 1) throw weights::FormatError(path, "", "unsupported SnapRef reference RoPE step");
    rope_step_ = static_cast<int>(value);
  }
  rank_ = static_cast<int>(rank);
  scale_ = character ? 1.0f : static_cast<float>(alpha / static_cast<double>(stored));
  const std::string prefix = multi ? "multi." : "";
  const auto get = [&](const std::string& name, const std::vector<std::int64_t>& shape) -> const weights::TensorInfo* {
    const auto* t = file_.find(name);
    if (t == nullptr || t->shape != shape) throw weights::FormatError(path, name, "missing or invalid SnapRef tensor");
    return t;
  };
  const auto vector = [&](const std::string& name, const std::vector<std::int64_t>& shape) {
    const auto* t = get(name, shape);
    std::vector<float> result(static_cast<std::size_t>(t->numel()));
    if (t->dtype == DType::kF32) std::memcpy(result.data(), mapped_.data() + t->offset, t->nbytes);
    else if (t->dtype == DType::kBF16) {
      for (std::size_t i = 0; i < result.size(); ++i) {
        std::uint16_t raw;
        std::memcpy(&raw, mapped_.data() + t->offset + 2 * i, 2);
        result[i] = quant::bf16_to_float(raw);
      }
    } else throw weights::FormatError(path, name, "SnapRef vector must be F32 or BF16");
    for (float v : result) if (!std::isfinite(v)) throw weights::FormatError(path, name, "non-finite SnapRef value");
    return result;
  };
  lam_ = vector(character ? "character.lam" : prefix + "lam", {kLayers, kHeads});
  if (file_.find(prefix + "role") != nullptr) {
    const auto role = vector(prefix + "role", {kDim});
    role_.resize(kDim);
    std::transform(role.begin(), role.end(), role_.begin(), quant::float_to_bf16);
  }
  for (bool prefill : {true, false}) {
    auto& bank = prefill ? read_ : draw_;
    for (int layer = 0; layer < kLayers; ++layer) {
      for (int site = 0; site < static_cast<int>(SnapSite::kCount); ++site) {
        if (!reads_site(site, prefill)) continue;
        const auto key = prefix + (prefill ? "read.layers." : "draw.layers.") + std::to_string(layer) + "." + kSites[site];
        for (int b = 0; b < 2; ++b) {
          auto& matrix = bank[layer][site][b];
          const std::string name = key + (b ? ".B" : ".A");
          matrix.tensor = b ? get(name, {kOutputs[site], stored}) : get(name, {stored, kInputs[site]});
          const auto dt = matrix.tensor->dtype;
          if (dt == DType::kF8E4M3) {
            matrix.scales = get(name + "_scale", {matrix.tensor->shape[0], 1});
            if (matrix.scales->dtype != DType::kF32) throw weights::FormatError(path, name, "SnapRef scales must be F32");
          } else if (dt != DType::kF32 && dt != DType::kF16 && dt != DType::kBF16) {
            throw weights::FormatError(path, name, "unsupported SnapRef matrix dtype");
          }
          const auto bytes = align_up(matrix.tensor->nbytes) + (matrix.scales != nullptr ? matrix.scales->nbytes : 0);
          staging_bytes_ = std::max(staging_bytes_, bytes);
        }
      }
    }
  }
}

std::size_t SnapAdapter::draw_bytes() const { return kLayers * bank_bytes(rank_, false); }
std::size_t SnapAdapter::read_bytes() const { return bank_bytes(rank_, true); }

std::size_t SnapRef::cache_bytes(std::int64_t tokens, bool negative) {
  const auto kv = MossDit::reference_cache_bytes(tokens);
  return kv + (negative ? kv / (2 * kLayers) : 0);
}

Tensor SnapAdapter::upload_lam(runtime::DeviceArena& arena, cudaStream_t stream) const {
  const Tensor t = arena.alloc_tensor(mi::DType::kF32, {kLayers, kHeads});
  MI_CUDA_CHECK(cudaMemcpyAsync(t.data, lam_.data(), t.nbytes(), cudaMemcpyHostToDevice, stream));
  return t;
}

Tensor SnapAdapter::upload_role(runtime::DeviceArena& arena, cudaStream_t stream) const {
  if (role_.empty()) return {};
  const Tensor t = arena.alloc_tensor(mi::DType::kBF16, {1, kDim});
  MI_CUDA_CHECK(cudaMemcpyAsync(t.data, role_.data(), t.nbytes(), cudaMemcpyHostToDevice, stream));
  return t;
}

SnapLayer SnapAdapter::upload(int layer, bool prefill, void* buffer, void* staging, cudaStream_t stream) const {
  mapped_.check_unchanged(file_.file_size());
  const bool fp16 = kernels::sm75::fp16_weights();
  const auto type = fp16 ? mi::DType::kF16 : mi::DType::kBF16;
  auto* dst = static_cast<std::byte*>(buffer) + (prefill ? 0 : layer * bank_bytes(rank_, false));
  SnapLayer out{};
  const Layer& source = (prefill ? read_ : draw_)[layer];
  for (int site = 0; site < static_cast<int>(SnapSite::kCount); ++site) {
    if (!reads_site(site, prefill)) continue;
    for (int b = 0; b < 2; ++b) {
      const auto& matrix = source[site][b];
      const auto& t = *matrix.tensor;
      Tensor& v = b ? out[site].b : out[site].a;
      v = b ? Tensor::view(dst, type, Device::kCUDA, {kOutputs[site], rank_})
            : Tensor::view(dst, type, Device::kCUDA, {rank_, kInputs[site]});
      MI_CUDA_CHECK(cudaMemcpyAsync(staging, mapped_.data() + t.offset, t.nbytes, cudaMemcpyHostToDevice, stream));
      float* scales = nullptr;
      if (matrix.scales != nullptr) {
        scales = reinterpret_cast<float*>(static_cast<std::byte*>(staging) + align_up(t.nbytes));
        MI_CUDA_CHECK(cudaMemcpyAsync(scales, mapped_.data() + matrix.scales->offset, matrix.scales->nbytes,
                                     cudaMemcpyHostToDevice, stream));
      }
      restore<<<static_cast<unsigned>((v.numel() + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
          staging, scales, v.ptr<std::uint16_t>(), static_cast<int>(t.shape[1]), static_cast<int>(v.dim(1)),
          v.numel(), t.dtype, fp16);
      MI_CUDA_CHECK_LAUNCH();
      dst += align_up(v.nbytes());
    }
  }
  return out;
}

SnapWork::SnapWork(runtime::DeviceArena& a, std::int64_t n, int rank, bool prefill)
    : scales(a.alloc_tensor(mi::DType::kF32, {n})),
      intermediate(a.alloc_tensor(mi::DType::kBF16, {n, rank})),
      extra(prefill ? Tensor{} : a.alloc_tensor(mi::DType::kBF16, {n, kDim})),
      cu_q(prefill ? Tensor{} : a.alloc_tensor(mi::DType::kI32, {2})) {
  // Base projections consume the codes before the adapter writes delta. On draw the adapted query is also
  // finished before the next base projection (O); only its reference read in `extra` must survive that GEMM.
  static_assert(kFfnDim + kFfnDim / 2 <= 2 * kDim * sizeof(bf16));
  const Tensor scratch = a.alloc_tensor(mi::DType::kBF16, {2 * n, prefill ? kFfnDim : kDim});
  codes = Tensor::view(scratch.data, mi::DType::kI8, Device::kCUDA, {n, kFfnDim + kFfnDim / 2});
  delta = prefill ? scratch.reshaped({n, 2 * kFfnDim}) : scratch.slice0(0, n);
  if (!prefill) query = scratch.slice0(n, 2 * n);
}

std::size_t SnapWork::bytes(std::int64_t tokens, int rank, bool prefill) {
  const auto n = static_cast<std::size_t>(tokens);
  const auto bf = [&](std::size_t c) { return align_up(n * c * sizeof(bf16)); };
  return bf(rank) + bf(prefill ? 2 * kFfnDim : 2 * kDim) + align_up(n * sizeof(float)) +
         (prefill ? 0 : bf(kDim) + align_up(2 * sizeof(int)));
}

void SnapRef::prepare(runtime::DeviceArena& arena, const RefKv& keys_values, int pos, int neg, bool rotate_negative,
                      const std::atomic<bool>* cancel, cudaStream_t stream) {
  cache = keys_values;
  positive_rotation = key_rotation(pos);
  if (rotate_negative) {
    negative_rotation = key_rotation(neg);
    key_scratch = arena.alloc_tensor(mi::DType::kBF16, {cache.tokens(), kDim});
  } else {
    key_scratch = {};
    const auto n = kLayers * cache.tokens() * kHeads * 64;
    rotate<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        cache.kv.ptr<bf16>(), nullptr, n, positive_rotation);
    MI_CUDA_CHECK_LAUNCH();
  }
  void* draw_buffer = arena.alloc_stack(adapter.draw_bytes());
  cu_k = arena.alloc_tensor(mi::DType::kI32, {2});
  lam = adapter.upload_lam(arena, stream);
  runtime::StackScope scratch(arena);
  void* staging = arena.alloc_stack(align_up(adapter.staging_bytes()));
  const std::int32_t cu[] = {0, static_cast<std::int32_t>(cache.tokens())};
  write_params(cu_k.data, cu, sizeof(cu), stream);
  for (int bi = 0; bi < kLayers; ++bi) {
    if (cancel != nullptr && cancel->load()) throw Cancelled();
    draw[bi] = adapter.upload(bi, false, draw_buffer, staging, stream);
  }
}

Tensor SnapRef::keys(const Tensor& layer_kv, bool negative, cudaStream_t stream) const {
  if (key_scratch.data == nullptr) return layer_kv;
  const auto n = cache.tokens() * kHeads * 64;
  rotate<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      layer_kv.ptr<bf16>(), key_scratch.ptr<bf16>(), n, negative ? negative_rotation : positive_rotation);
  MI_CUDA_CHECK_LAUNCH();
  return key_scratch;
}

void snap_add_projection(const Tensor& out, const Tensor& base, const Tensor& delta, float scale, cudaStream_t stream) {
  const auto n = out.numel();
  add_delta<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      out.ptr<bf16>(), base.ptr<bf16>(), delta.ptr<bf16>(), static_cast<int>(out.dim(1)), out.stride[0], base.stride[0], n, scale);
  MI_CUDA_CHECK_LAUNCH();
}

void snap_accumulate_read(const Tensor& attn, const Tensor& read, const Tensor& lam, float strength, float row_scale,
                          cudaStream_t stream) {
  const auto n = read.numel();
  add_read<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      attn.ptr<bf16>(), read.ptr<bf16>(), lam.ptr<float>(), strength, row_scale, n);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::moss_dit
