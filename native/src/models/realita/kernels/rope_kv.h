#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace tela::models::realita::kernels {

void qkv_qknorm_split(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, float eps,
                      int rows, int heads, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                      cudaStream_t stream);

void apply_rope_2x2(const __nv_bfloat16* x_in, const __nv_bfloat16* rope, int rows, int heads, __nv_bfloat16* x_out,
                    cudaStream_t stream);

void bf16_to_f32_add_bias(const __nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, float* out,
                          cudaStream_t stream);

}
