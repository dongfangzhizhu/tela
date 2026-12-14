#include "models/realita/kernels/rope_kv.h"

#include "core/check.h"
#include "core/math.h"
#include "models/realita/config.h"

#include <cuda_fp8.h>

#include <cstddef>
#include <stdexcept>

namespace tela::models::realita::kernels {
namespace {

constexpr int k_warp = 32;
constexpr int k_warps_per_block = 8;
constexpr int k_block = k_warp * k_warps_per_block;
constexpr int k_rope_pairs = 48;
static_assert(k_head_dim == 128);
static_assert(k_head_dim % k_warp == 0);

__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__global__ void __launch_bounds__(k_block)
qkv_qknorm_split_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm,
                        const __nv_bfloat16* __restrict__ k_norm, float eps, int rows, int heads,
                        __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                        __nv_bfloat16* __restrict__ v_out) {
  const int warp_id = int(blockIdx.x) * k_warps_per_block + int(threadIdx.x) / k_warp;
  const int lane = int(threadIdx.x) & (k_warp - 1);
  const int total_heads = rows * heads;
  if (warp_id >= total_heads) return;

  const int row = warp_id / heads;
  const int head = warp_id % heads;
  const std::size_t width = std::size_t(heads) * k_head_dim;
  const std::size_t qkv_base = std::size_t(row) * 3 * width + std::size_t(head) * k_head_dim;
  const std::size_t out_base = std::size_t(row) * width + std::size_t(head) * k_head_dim;

  const __nv_bfloat16* q_src = qkv + qkv_base;
  const __nv_bfloat16* k_src = qkv + qkv_base + width;
  const __nv_bfloat16* v_src = qkv + qkv_base + 2 * width;

  float qv[4];
  float kv[4];
  float q_sq = 0.0f;
  float k_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float qf = __bfloat162float(q_src[d]);
    const float kf = __bfloat162float(k_src[d]);
    qv[i] = qf;
    kv[i] = kf;
    q_sq = fmaf(qf, qf, q_sq);
    k_sq = fmaf(kf, kf, k_sq);
    v_out[out_base + d] = v_src[d];
  }

  const float q_inv = rsqrtf(warp_sum(q_sq) * (1.0f / float(k_head_dim)) + eps);
  const float k_inv = rsqrtf(warp_sum(k_sq) * (1.0f / float(k_head_dim)) + eps);

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float qw = __bfloat162float(q_norm[d]);
    const float kw = __bfloat162float(k_norm[d]);
    q_out[out_base + d] = __float2bfloat16(qv[i] * q_inv * qw);
    k_out[out_base + d] = __float2bfloat16(kv[i] * k_inv * kw);
  }
}

__global__ void __launch_bounds__(k_block)
apply_rope_2x2_kernel(const __nv_bfloat16* __restrict__ x_in, const __nv_bfloat16* __restrict__ rope, int rows,
                      int heads, __nv_bfloat16* __restrict__ x_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  constexpr int k_half_head = k_head_dim / 2;
  const std::size_t total_pairs = std::size_t(rows) * heads * k_half_head;
  if (idx >= total_pairs) return;

  const int pair = int(idx % k_half_head);
  const std::size_t rh = idx / k_half_head;
  const int row = int(rh / heads);
  const std::size_t head_base = rh * k_head_dim;

  if (pair >= k_rope_pairs) {
    const std::size_t pass_base = head_base + std::size_t(k_rope_pairs * 2) + std::size_t(pair - k_rope_pairs) * 2;
    x_out[pass_base] = x_in[pass_base];
    x_out[pass_base + 1] = x_in[pass_base + 1];
    return;
  }

  const std::size_t i0 = head_base + std::size_t(pair);
  const std::size_t i1 = head_base + std::size_t(pair + k_rope_pairs);
  const __nv_bfloat16* m = rope + (std::size_t(row) * k_rope_pairs + pair) * 4;
  const float x0 = __bfloat162float(x_in[i0]);
  const float x1 = __bfloat162float(x_in[i1]);
  const float m0 = __bfloat162float(m[0]);
  const float m1 = __bfloat162float(m[1]);
  const float m2 = __bfloat162float(m[2]);
  const float m3 = __bfloat162float(m[3]);
  x_out[i0] = __float2bfloat16(fmaf(x0, m0, x1 * m1));
  x_out[i1] = __float2bfloat16(fmaf(x0, m2, x1 * m3));
}

__global__ void __launch_bounds__(k_block)
bf16_to_f32_add_bias_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int rows,
                            int cols, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const float v = __bfloat162float(x[idx]);
  out[idx] = bias ? (v + __bfloat162float(bias[idx % cols])) : v;
}

__device__ __forceinline__ float warp_max(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__global__ void __launch_bounds__(k_block)
quantize_kv_fp8_kernel(const __nv_bfloat16* __restrict__ src, int rows, int heads, std::uint8_t* __restrict__ dst_fp8,
                       float* __restrict__ dst_scales) {
  const int warp_id = int(blockIdx.x) * k_warps_per_block + int(threadIdx.x) / k_warp;
  const int lane = int(threadIdx.x) & (k_warp - 1);
  if (warp_id >= rows * heads) return;

  const std::size_t base = std::size_t(warp_id) * k_head_dim;
  float vals[4];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = __bfloat162float(src[base + lane * 4 + i]);
    vals[i] = v;
    local_max = fmaxf(local_max, fabsf(v));
  }
  const float max_abs = warp_max(local_max);
  const float scale = (max_abs > 0.0f) ? (max_abs * (1.0f / 448.0f)) : 1.0f;
  const float inv = (max_abs > 0.0f) ? (448.0f / max_abs) : 0.0f;
  if (lane == 0) dst_scales[warp_id] = scale;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_fp8_e4m3 q(vals[i] * inv);
    dst_fp8[base + lane * 4 + i] = static_cast<std::uint8_t>(q.__x);
  }
}

__global__ void __launch_bounds__(k_block)
dequantize_kv_fp8_kernel(const std::uint8_t* __restrict__ src_fp8, const float* __restrict__ src_scales, int rows,
                         int heads, __nv_bfloat16* __restrict__ dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * heads * k_head_dim;
  if (idx >= total) return;
  const std::size_t rh = idx / k_head_dim;
  __nv_fp8_e4m3 q;
  q.__x = src_fp8[idx];
  dst[idx] = __float2bfloat16(float(q) * src_scales[rh]);
}

}

void qkv_qknorm_split(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm, float eps,
                      int rows, int heads, __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                      cudaStream_t stream) {
  if (!qkv || !q_norm || !k_norm || !q_out || !k_out || !v_out || rows <= 0 || heads <= 0) {
    throw std::runtime_error("realita: invalid arguments to qkv_qknorm_split");
  }
  const int total_warps = rows * heads;
  const int grid = blocks_for(total_warps, k_warps_per_block);
  qkv_qknorm_split_kernel<<<grid, k_block, 0, stream>>>(qkv, q_norm, k_norm, eps, rows, heads, q_out, k_out, v_out);
  CUDA_CHECK(cudaGetLastError());
}

void apply_rope_2x2(const __nv_bfloat16* x_in, const __nv_bfloat16* rope, int rows, int heads, __nv_bfloat16* x_out,
                    cudaStream_t stream) {
  if (!x_in || !rope || !x_out || rows <= 0 || heads <= 0) {
    throw std::runtime_error("realita: invalid arguments to apply_rope_2x2");
  }
  const std::size_t total_pairs = std::size_t(rows) * heads * (k_head_dim / 2);
  apply_rope_2x2_kernel<<<blocks_for(total_pairs, k_block), k_block, 0, stream>>>(x_in, rope, rows, heads, x_out);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32_add_bias(const __nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, float* out,
                          cudaStream_t stream) {
  if (!x || !out || rows <= 0 || cols <= 0) {
    throw std::runtime_error("realita: invalid arguments to bf16_to_f32_add_bias");
  }
  const std::size_t total = std::size_t(rows) * cols;
  bf16_to_f32_add_bias_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, bias, rows, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

void quantize_kv_fp8(const __nv_bfloat16* src, int rows, int heads, std::uint8_t* dst_fp8, float* dst_scales,
                     cudaStream_t stream) {
  if (!src || !dst_fp8 || !dst_scales || rows <= 0 || heads <= 0) {
    throw std::runtime_error("realita: invalid arguments to quantize_kv_fp8");
  }
  const int grid = blocks_for(rows * heads, k_warps_per_block);
  quantize_kv_fp8_kernel<<<grid, k_block, 0, stream>>>(src, rows, heads, dst_fp8, dst_scales);
  CUDA_CHECK(cudaGetLastError());
}

void dequantize_kv_fp8(const std::uint8_t* src_fp8, const float* src_scales, int rows, int heads, __nv_bfloat16* dst,
                       cudaStream_t stream) {
  if (!src_fp8 || !src_scales || !dst || rows <= 0 || heads <= 0) {
    throw std::runtime_error("realita: invalid arguments to dequantize_kv_fp8");
  }
  const std::size_t total = std::size_t(rows) * heads * k_head_dim;
  dequantize_kv_fp8_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src_fp8, src_scales, rows, heads, dst);
  CUDA_CHECK(cudaGetLastError());
}

}
