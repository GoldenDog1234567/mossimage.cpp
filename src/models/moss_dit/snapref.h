#pragma once

#include <array>
#include <filesystem>
#include <string_view>
#include <vector>

#include "models/moss_dit/moss_dit.h"
#include "weights/file_reader.h"
#include "weights/safetensors.h"

namespace mi::moss_dit {

// SnapRef Moss TA, in projection order. Each bank keeps its own low-rank increments.
enum class SnapSite { kQ, kK, kV, kO, kUp, kDown, kCount };
struct SnapDelta { Tensor a, b; };
using SnapLayer = std::array<SnapDelta, static_cast<int>(SnapSite::kCount)>;

class SnapAdapter {
 public:
  SnapAdapter(const std::filesystem::path& path, std::string_view mode, std::size_t refs, bool prefer_multi = false);
  int rank() const { return rank_; }
  int rope_step() const { return rope_step_; }
  float scale() const { return scale_; }
  std::string_view mode() const { return mode_; }
  std::size_t draw_bytes() const;
  std::size_t read_bytes() const;
  std::size_t staging_bytes() const { return staging_bytes_; }
  Tensor upload_lam(runtime::DeviceArena& arena, cudaStream_t stream) const;
  Tensor upload_role(runtime::DeviceArena& arena, cudaStream_t stream) const;
  SnapLayer upload(int layer, bool prefill, void* buffer, void* staging, cudaStream_t stream) const;

 private:
  struct Matrix { const weights::TensorInfo* tensor = nullptr; const weights::TensorInfo* scales = nullptr; };
  using Layer = std::array<std::array<Matrix, 2>, static_cast<int>(SnapSite::kCount)>;
  weights::SafetensorsFile file_;
  weights::MappedFile mapped_;
  std::array<Layer, kLayers> read_{}, draw_{};
  std::vector<std::uint16_t> role_;
  std::vector<float> lam_;
  std::string mode_;
  int rank_ = 0, rope_step_ = 0;
  float scale_ = 0;
  std::size_t staging_bytes_ = 0;
};

struct SnapRef {
  struct Rotation { float cos[16], sin[16]; };
  explicit SnapRef(const SnapAdapter& source) : adapter(source) {}
  // A second, independently normalized style read shares the first reader's block workspace.
  const SnapRef* style = nullptr;
  int work_rank() const { return style && style->adapter.rank() > adapter.rank() ? style->adapter.rank() : adapter.rank(); }
  static std::size_t cache_bytes(std::int64_t tokens, bool negative);
  void prepare(runtime::DeviceArena& arena, const RefKv& keys_values, int positive_length, int negative_length,
               bool rotate_negative, const std::atomic<bool>* cancel, cudaStream_t stream);
  // The returned keys are consumed on this stream before the next CFG row or layer reuses the buffer.
  Tensor keys(const Tensor& layer_kv, bool negative, cudaStream_t stream) const;
  const SnapAdapter& adapter;
  RefKv cache;
  Tensor key_scratch, lam, cu_k;
  Rotation positive_rotation{}, negative_rotation{};
  std::array<SnapLayer, kLayers> draw;
  float strength = 1.0f, fidelity = 1.0f;
};

struct SnapWork {
  Tensor codes, scales, intermediate, delta, query, extra, cu_q;
  SnapWork(runtime::DeviceArena& arena, std::int64_t tokens, int rank, bool prefill);
  static std::size_t bytes(std::int64_t tokens, int rank, bool prefill);
};

void snap_add_projection(const Tensor& out, const Tensor& base, const Tensor& delta, float scale, cudaStream_t stream);
void snap_accumulate_read(const Tensor& attn, const Tensor& read, const Tensor& lam, float strength, float row_scale,
                          cudaStream_t stream);

void run_snapref_block(const BlockTensors& block, const FusedBlockBuffers& buffers, const BlockRun& run,
                       const QuantBlockBuffers& quant, const QkvGemm& gemm, const SnapLayer& layer, const SnapWork& work,
                       float delta_scale, const SnapRef* refs, int bi, std::int64_t image_tokens, bool negative,
                       AttentionMode attention, cudaStream_t stream);

}  // namespace mi::moss_dit
