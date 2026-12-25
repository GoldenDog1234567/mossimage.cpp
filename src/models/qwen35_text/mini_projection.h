#pragma once

#include <filesystem>
#include <span>
#include <vector>

#include "core/tensor.h"
#include "kernels/basic/gemm.h"
#include "runtime/device_arena.h"
#include "weights/safetensors.h"
#include "weights/supported_model.h"

namespace mi::qwen35_text {

class MiniProjection {
 public:
  MiniProjection(const std::filesystem::path& path, const weights::QwenTextShape& student);

  std::size_t capture_bytes(std::int64_t tokens, bool resident) const;
  std::size_t finish_bytes(std::int64_t max_length, bool resident) const;
  std::size_t persistent_bytes() const;
  std::size_t host_bytes() const;
  static constexpr int kOutput = 4096;
  struct Weights {
    Tensor params, matrix;
  };
  struct Work {
    Tensor features;
    Weights weights;
  };
  Weights preload(runtime::DeviceArena& arena, cudaStream_t stream) const;
  Work begin(runtime::DeviceArena& arena, std::int64_t tokens, const Weights& resident, cudaStream_t stream) const;
  // State 0 is the embedding; state n is after block n, with the final state after final RMSNorm.
  void capture(const Work& work, int state, const Tensor& hidden, cudaStream_t stream) const;
  void finish(const Work& work, std::span<const std::int64_t> offsets, std::int64_t max_length,
              const Tensor& out, runtime::DeviceArena& arena,
              kernels::Gemm& gemm, void* workspace, unsigned& invalid_host, cudaStream_t stream) const;

 private:
  void upload_matrix(const Tensor& w, runtime::DeviceArena& arena, cudaStream_t stream) const;
  int hidden_, width_;
  std::vector<int> slots_;
  weights::DType weight_type_{};
  std::vector<std::byte> weight_;
  std::vector<float> params_;  // mean_in, std_in, mean_out, std_out, optionally sink
};

}  // namespace mi::qwen35_text
