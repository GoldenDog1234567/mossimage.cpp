#pragma once

#include <cuda_runtime.h>

#include "core/tensor.h"
#include "kernels/quant/quant.h"
#include "kernels/quant4/quant4.h"

namespace mi::kernels::sm60 {

bool pascal();

void flash_fwd(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out, const Tensor& cu_q,
               const Tensor& cu_k, int max_seqlen, bool causal, float scale, float* lse, cudaStream_t stream);

void int8_gemm(const quant::Int8Operands& op, const __nv_bfloat16* bias, __nv_bfloat16* out, std::int64_t ldo,
               cudaStream_t stream);
void int8_gemm_gated_residual(const quant::Int8Operands& op, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                              __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream);
void int8_gemm_situ_glu(const quant::Int8Operands& op, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream);

void int4_gemm(const quant4::Int4Operands& op, const __nv_bfloat16* bias, __nv_bfloat16* out, std::int64_t ldo,
               cudaStream_t stream);
void int4_gemm_gated_residual(const quant4::Int4Operands& op, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                              __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream);
void int4_gemm_situ_glu(const quant4::Int4Operands& op, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream);

}  // namespace mi::kernels::sm60
