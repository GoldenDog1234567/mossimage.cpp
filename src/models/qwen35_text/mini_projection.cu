#include "models/qwen35_text/mini_projection.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <span>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "core/cuda_check.h"
#include "weights/file_reader.h"
#include "weights/gguf.h"
#include "weights/quant/quant_codec.h"
#include "weights/safetensors.h"

namespace mi::qwen35_text {
namespace {

using bf16 = __nv_bfloat16;
constexpr int kThreads = 256;
constexpr std::size_t kStagingElements = 1u << 20;

__global__ void expand_weights(float* dst, const std::uint16_t* src, std::size_t size, bool fp16) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    dst[i] = fp16 ? __half2float(__ushort_as_half(src[i])) : __bfloat162float(__ushort_as_bfloat16(src[i]));
  }
}

__global__ void capture_tap(float* features, const bf16* hidden, const float* params, int width, int hidden_size,
                            int first_col, std::int64_t size) {
  const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const int c = first_col + static_cast<int>(i % hidden_size);
  features[i / hidden_size * width + c] = (__bfloat162float(hidden[i]) - params[c]) / params[width + c];
}

__global__ void finish_projection(const float* projected, const float* params, bool has_sink,
                                  bf16* out, unsigned* invalid, std::int64_t size) {
  const auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  constexpr int n = MiniProjection::kOutput;
  const int col = static_cast<int>(i % n);
  // Upstream rounds the projected body through FP16 before returning the original dtype.
  if (has_sink && i < n) {
    out[i] = __float2bfloat16_rn(params[2 * n + col]);
  } else {
    const float value = __fadd_rn(__fmul_rn(projected[i - (has_sink ? n : 0)], params[n + col]), params[col]);
    out[i] = __float2bfloat16_rn(__half2float(__float2half_rn(value)));
  }
  if (!isfinite(__bfloat162float(out[i]))) atomicOr(invalid, 1u);
}

}  // namespace

MiniProjection::MiniProjection(const std::filesystem::path& path, const weights::QwenTextShape& student)
    : hidden_(student.hidden), slots_(static_cast<std::size_t>(student.layers + 1), -1) {
  const weights::SafetensorsFile file(path);
  const weights::FileReader reader(path);
  const auto fmt = file.metadata().find("format");
  if (fmt != file.metadata().end() && !fmt->second.empty() && fmt->second != "potatoforge_moss_encoder_projection_v1") {
    throw weights::FormatError(path, "", "unsupported Mini Encoder projection format");
  }
  const auto tap_meta = file.metadata().find("taps");
  std::string_view taps = tap_meta == file.metadata().end() || tap_meta->second.empty() ? "-1" : tap_meta->second;
  int count = 0;
  while (!taps.empty()) {
    const auto comma = taps.find(',');
    auto part = taps.substr(0, comma);
    const auto begin = part.find_first_not_of(' ');
    if (begin != std::string_view::npos) {
      part = part.substr(begin, part.find_last_not_of(' ') - begin + 1);
      int tap;
      const auto parsed = std::from_chars(part.data(), part.data() + part.size(), tap);
      if (parsed.ec != std::errc{} || parsed.ptr != part.data() + part.size()) {
        throw weights::FormatError(path, "", "invalid Mini Encoder tap index");
      }
      if (tap < 0) tap += student.layers + 1;
      if (tap < 0 || tap > student.layers || slots_[static_cast<std::size_t>(tap)] != -1) {
        throw weights::FormatError(path, "", "duplicate or out-of-range Mini Encoder tap");
      }
      slots_[static_cast<std::size_t>(tap)] = count++;
    }
    taps = comma == std::string_view::npos ? std::string_view{} : taps.substr(comma + 1);
  }
  if (count == 0) throw weights::FormatError(path, "", "missing Mini Encoder taps");
  width_ = count * hidden_;
  const auto read = [&](const char* name, const std::vector<std::int64_t>& shape, bool positive, std::vector<float>& dest) {
    const auto* t = file.find(name);
    if (t == nullptr || t->shape != shape || (t->dtype != weights::DType::kF16 && t->dtype != weights::DType::kBF16 &&
                                             t->dtype != weights::DType::kF32)) {
      throw weights::FormatError(path, name, "wrong Mini Encoder projection shape or dtype");
    }
    const auto start = dest.size();
    dest.resize(start + static_cast<std::size_t>(t->numel()));
    float* out = dest.data() + start;
    if (t->dtype == weights::DType::kF32) {
      reader.read_at(t->offset, out, t->nbytes);
    } else {
      std::vector<std::uint16_t> encoded(static_cast<std::size_t>(t->numel()));
      reader.read_at(t->offset, encoded.data(), t->nbytes);
      const auto convert = t->dtype == weights::DType::kF16 ? weights::half_to_float : quant::bf16_to_float;
      std::transform(encoded.begin(), encoded.end(), out, convert);
    }
    for (const float v : std::span(out, static_cast<std::size_t>(t->numel()))) {
      if (!std::isfinite(v) || (positive && v <= 0.0f)) {
        throw weights::FormatError(path, name, "projection tensor contains a non-finite value or non-positive deviation");
      }
    }
  };
  read("mean_in", {width_}, false, params_);
  read("std_in", {width_}, true, params_);
  read("mean_out", {kOutput}, false, params_);
  read("std_out", {kOutput}, true, params_);
  if (file.find("sink") != nullptr) read("sink", {kOutput}, false, params_);
  const auto* weight = file.find("weight");
  if (weight == nullptr || weight->shape != std::vector<std::int64_t>{width_, kOutput} ||
      (weight->dtype != weights::DType::kF16 && weight->dtype != weights::DType::kBF16 && weight->dtype != weights::DType::kF32)) {
    throw weights::FormatError(path, "weight", "wrong Mini Encoder projection shape or dtype");
  }
  weight_type_ = weight->dtype;
  weight_.resize(weight->nbytes);
  reader.read_at(weight->offset, weight_.data(), weight_.size());
  const auto size = weights::dtype_size(weight_type_);
  const auto convert = weight_type_ == weights::DType::kF16 ? weights::half_to_float : quant::bf16_to_float;
  for (std::size_t offset = 0; offset < weight_.size(); offset += size) {
    float v;
    if (size == sizeof(v)) {
      std::memcpy(&v, weight_.data() + offset, sizeof(v));
    } else {
      std::uint16_t encoded;
      std::memcpy(&encoded, weight_.data() + offset, sizeof(encoded));
      v = convert(encoded);
    }
    if (!std::isfinite(v)) throw weights::FormatError(path, "weight", "non-finite Mini Encoder projection weight");
  }
}

std::size_t MiniProjection::persistent_bytes() const {
  return runtime::align_up(params_.size() * sizeof(float)) +
         runtime::align_up(static_cast<std::size_t>(width_) * kOutput * sizeof(float));
}

std::size_t MiniProjection::capture_bytes(std::int64_t tokens, bool resident) const {
  return (resident ? 0 : runtime::align_up(params_.size() * sizeof(float))) +
         runtime::align_up(static_cast<std::size_t>(tokens * width_) * sizeof(float));
}

std::size_t MiniProjection::finish_bytes(std::int64_t max_length, bool resident) const {
  using runtime::align_up;
  return (resident ? 0 : align_up(static_cast<std::size_t>(width_) * kOutput * sizeof(float))) +
         align_up(static_cast<std::size_t>(max_length * kOutput) * sizeof(float)) +
         std::max(align_up(sizeof(unsigned)),
                  resident || weight_type_ == weights::DType::kF32 ? 0 : align_up(kStagingElements * sizeof(std::uint16_t)));
}

std::size_t MiniProjection::host_bytes() const { return weight_.size() + params_.size() * sizeof(float); }

MiniProjection::Weights MiniProjection::preload(runtime::DeviceArena& arena, cudaStream_t stream) const {
  // This transient expansion buffer is released before encode() allocates its GEMM workspace.
  static_assert(kStagingElements * sizeof(std::uint16_t) <= kernels::Gemm::kWorkspaceBytes);
  Weights w{arena.alloc_persistent_tensor(DType::kF32, {static_cast<std::int64_t>(params_.size())}),
            arena.alloc_persistent_tensor(DType::kF32, {width_, kOutput})};
  MI_CUDA_CHECK(cudaMemcpyAsync(w.params.data, params_.data(), w.params.nbytes(), cudaMemcpyHostToDevice, stream));
  upload_matrix(w.matrix, arena, stream);
  return w;
}

MiniProjection::Work MiniProjection::begin(runtime::DeviceArena& arena, std::int64_t tokens, const Weights& resident,
                                           cudaStream_t stream) const {
  Work work{arena.alloc_tensor(DType::kF32, {tokens, width_}), resident};
  if (work.weights.params.data == nullptr) {
    Tensor& p = work.weights.params;
    p = arena.alloc_tensor(DType::kF32, {static_cast<std::int64_t>(params_.size())});
    MI_CUDA_CHECK(cudaMemcpyAsync(p.data, params_.data(), p.nbytes(), cudaMemcpyHostToDevice, stream));
  }
  return work;
}

void MiniProjection::capture(const Work& work, int state, const Tensor& hidden, cudaStream_t stream) const {
  const int slot = slots_[static_cast<std::size_t>(state)];
  if (slot < 0) return;
  const auto n = hidden.numel();
  capture_tap<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      work.features.ptr<float>(), hidden.ptr<bf16>(), work.weights.params.ptr<float>(), width_, hidden_, slot * hidden_, n);
  MI_CUDA_CHECK_LAUNCH();
}

void MiniProjection::upload_matrix(const Tensor& w, runtime::DeviceArena& arena, cudaStream_t stream) const {
  if (weight_type_ == weights::DType::kF32) {
    MI_CUDA_CHECK(cudaMemcpyAsync(w.data, weight_.data(), w.nbytes(), cudaMemcpyHostToDevice, stream));
  } else {
    runtime::StackScope staging_scope(arena);
    auto* staging = static_cast<std::uint16_t*>(arena.alloc_stack(kStagingElements * sizeof(std::uint16_t)));
    const auto size = static_cast<std::size_t>(w.numel());
    for (std::size_t offset = 0; offset < size; offset += kStagingElements) {
      const auto count = std::min(kStagingElements, size - offset);
      MI_CUDA_CHECK(cudaMemcpyAsync(staging, weight_.data() + offset * sizeof(std::uint16_t),
                                   count * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
      expand_weights<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
          w.ptr<float>() + offset, staging, count, weight_type_ == weights::DType::kF16);
      MI_CUDA_CHECK_LAUNCH();
    }
  }
}

void MiniProjection::finish(const Work& work, std::span<const std::int64_t> offsets, std::int64_t max_length,
                            const Tensor& out, runtime::DeviceArena& arena,
                            kernels::Gemm& gemm, void* workspace, unsigned& invalid_host, cudaStream_t stream) const {
  const bool has_sink = params_.size() > static_cast<std::size_t>(2 * width_ + 2 * kOutput);
  const int skip = has_sink ? 1 : 0;
  const auto projection = arena.alloc_tensor(DType::kF32, {max_length, kOutput});
  Tensor w = work.weights.matrix;
  if (w.data == nullptr) {
    w = arena.alloc_tensor(DType::kF32, {width_, kOutput});
    upload_matrix(w, arena, stream);
  }
  auto* invalid = static_cast<unsigned*>(arena.alloc_stack(sizeof(unsigned)));
  MI_CUDA_CHECK(cudaMemsetAsync(invalid, 0, sizeof(unsigned), stream));
  // Match a standalone encode's GEMM shape when another sequence in the batch hits the embedding cache.
  for (std::size_t row = 1; row < offsets.size(); ++row) {
    const auto begin = offsets[row - 1], end = offsets[row];
    const auto body = end - begin - skip;
    if (body > 0) {
      gemm.matmul_f32(projection.slice0(0, body), work.features.slice0(begin + skip, end), w, workspace,
                      kernels::Gemm::kWorkspaceBytes, stream);
    }
    const auto dst = out.slice0(begin, end);
    const auto n = dst.numel();
    finish_projection<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        projection.ptr<float>(), work.weights.params.ptr<float>() + 2 * width_, has_sink, dst.ptr<bf16>(), invalid, n);
    MI_CUDA_CHECK_LAUNCH();
  }
  MI_CUDA_CHECK(cudaMemcpyAsync(&invalid_host, invalid, sizeof(invalid_host), cudaMemcpyDeviceToHost, stream));
}

}  // namespace mi::qwen35_text
