#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/realita/kernels/rope_kv.h"
#include "models/realita/kv_cache.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::realita;

float det_val(std::uint64_t seed) {
  seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
  const int v = static_cast<int>((seed >> 33) & 0x7fffU) - 16384;
  return float(v) / 16384.0f;
}

void test_qkv_split_and_rope_oracle(cudaStream_t stream) {
  constexpr int k_rows = 19;
  constexpr int k_heads = 4;
  constexpr int k_dim = k_head_dim;
  constexpr int k_width = k_heads * k_dim;
  constexpr float k_eps = 1e-5f;

  std::vector<__nv_bfloat16> h_qkv(std::size_t(k_rows) * 3 * k_width);
  std::vector<__nv_bfloat16> h_qn(k_dim), h_kn(k_dim);
  for (std::size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = __float2bfloat16(det_val(i + 1));
  for (int d = 0; d < k_dim; ++d) {
    h_qn[d] = __float2bfloat16(1.0f + 0.1f * det_val(d + 100));
    h_kn[d] = __float2bfloat16(1.0f + 0.1f * det_val(d + 300));
  }

  std::vector<double> h_pos(std::size_t(k_rows) * 3);
  for (int r = 0; r < k_rows; ++r) {
    h_pos[std::size_t(r) * 3 + 0] = 30000.0 + double(r) * 1.5;
    h_pos[std::size_t(r) * 3 + 1] = -8.0 + double(r % 5) * 4.0;
    h_pos[std::size_t(r) * 3 + 2] = -6.0 + double(r % 7) * 2.0;
  }
  std::vector<float> h_inv_freq(16);
  for (int i = 0; i < 16; ++i) {
    h_inv_freq[i] = std::pow(10000.0f, -float(2 * i) / 32.0f);
  }

  Arena d_qkv, d_qn, d_kn, d_q, d_k, d_v, d_pos, d_inv, d_rope, d_k_rot;
  d_qkv.resize(h_qkv.size() * 2);
  d_qn.resize(h_qn.size() * 2);
  d_kn.resize(h_kn.size() * 2);
  d_q.resize(std::size_t(k_rows) * k_width * 2);
  d_k.resize(std::size_t(k_rows) * k_width * 2);
  d_v.resize(std::size_t(k_rows) * k_width * 2);
  d_k_rot.resize(std::size_t(k_rows) * k_width * 2);
  d_pos.resize(h_pos.size() * sizeof(double));
  d_inv.resize(h_inv_freq.size() * sizeof(float));
  d_rope.resize(std::size_t(k_rows) * 48 * 4 * 2);

  CUDA_CHECK(cudaMemcpyAsync(d_qkv.at(0), h_qkv.data(), d_qkv.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_qn.at(0), h_qn.data(), d_qn.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_kn.at(0), h_kn.data(), d_kn.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_pos.at(0), h_pos.data(), d_pos.capacity(), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_inv.at(0), h_inv_freq.data(), d_inv.capacity(), cudaMemcpyHostToDevice, stream));

  kernels::qkv_qknorm_split(reinterpret_cast<const __nv_bfloat16*>(d_qkv.at(0)),
                            reinterpret_cast<const __nv_bfloat16*>(d_qn.at(0)),
                            reinterpret_cast<const __nv_bfloat16*>(d_kn.at(0)), k_eps, k_rows, k_heads,
                            reinterpret_cast<__nv_bfloat16*>(d_q.at(0)),
                            reinterpret_cast<__nv_bfloat16*>(d_k.at(0)),
                            reinterpret_cast<__nv_bfloat16*>(d_v.at(0)), stream);

  embed::build_rope(reinterpret_cast<const double*>(d_pos.at(0)), k_rows,
                    reinterpret_cast<const float*>(d_inv.at(0)),
                    reinterpret_cast<__nv_bfloat16*>(d_rope.at(0)), stream);

  kernels::apply_rope_2x2(reinterpret_cast<const __nv_bfloat16*>(d_k.at(0)),
                          reinterpret_cast<const __nv_bfloat16*>(d_rope.at(0)), k_rows, k_heads,
                          reinterpret_cast<__nv_bfloat16*>(d_k_rot.at(0)), stream);

  std::vector<__nv_bfloat16> out_q(std::size_t(k_rows) * k_width);
  std::vector<__nv_bfloat16> out_k(std::size_t(k_rows) * k_width);
  std::vector<__nv_bfloat16> out_v(std::size_t(k_rows) * k_width);
  std::vector<__nv_bfloat16> out_k_rot(std::size_t(k_rows) * k_width);
  std::vector<__nv_bfloat16> h_rope(std::size_t(k_rows) * 48 * 4);
  CUDA_CHECK(cudaMemcpyAsync(out_q.data(), d_q.at(0), d_q.capacity(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(out_k.data(), d_k.at(0), d_k.capacity(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(out_v.data(), d_v.at(0), d_v.capacity(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(out_k_rot.data(), d_k_rot.at(0), d_k_rot.capacity(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_rope.data(), d_rope.at(0), d_rope.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  float max_q_err = 0.0f;
  float max_k_err = 0.0f;
  float max_rot_err = 0.0f;
  for (int r = 0; r < k_rows; ++r) {
    for (int h = 0; h < k_heads; ++h) {
      const std::size_t base_qkv = std::size_t(r) * 3 * k_width + std::size_t(h) * k_dim;
      const std::size_t base_out = std::size_t(r) * k_width + std::size_t(h) * k_dim;
      double q_sq = 0.0, k_sq = 0.0;
      for (int d = 0; d < k_dim; ++d) {
        const float qf = __bfloat162float(h_qkv[base_qkv + d]);
        const float kf = __bfloat162float(h_qkv[base_qkv + k_width + d]);
        q_sq += double(qf) * double(qf);
        k_sq += double(kf) * double(kf);
        require(__bfloat162float(out_v[base_out + d]) == __bfloat162float(h_qkv[base_qkv + 2 * k_width + d]),
                "V copied bit-exact");
      }
      const float q_inv = 1.0f / std::sqrt(float(q_sq / k_dim) + k_eps);
      const float k_inv = 1.0f / std::sqrt(float(k_sq / k_dim) + k_eps);
      for (int d = 0; d < k_dim; ++d) {
        const float ref_q = __bfloat162float(h_qkv[base_qkv + d]) * q_inv * __bfloat162float(h_qn[d]);
        const float ref_k = __bfloat162float(h_qkv[base_qkv + k_width + d]) * k_inv * __bfloat162float(h_kn[d]);
        max_q_err = std::max(max_q_err, std::fabs(__bfloat162float(out_q[base_out + d]) - ref_q));
        max_k_err = std::max(max_k_err, std::fabs(__bfloat162float(out_k[base_out + d]) - ref_k));
      }
      for (int p = 0; p < 48; ++p) {
        const float x0 = __bfloat162float(out_k[base_out + 2 * p]);
        const float x1 = __bfloat162float(out_k[base_out + 2 * p + 1]);
        const std::size_t mbase = (std::size_t(r) * 48 + p) * 4;
        const float y0 = x0 * __bfloat162float(h_rope[mbase + 0]) + x1 * __bfloat162float(h_rope[mbase + 1]);
        const float y1 = x0 * __bfloat162float(h_rope[mbase + 2]) + x1 * __bfloat162float(h_rope[mbase + 3]);
        max_rot_err = std::max(max_rot_err, std::fabs(__bfloat162float(out_k_rot[base_out + 2 * p]) - y0));
        max_rot_err = std::max(max_rot_err, std::fabs(__bfloat162float(out_k_rot[base_out + 2 * p + 1]) - y1));
      }
      for (int d = 96; d < k_dim; ++d) {
        require(__bfloat162float(out_k_rot[base_out + d]) == __bfloat162float(out_k[base_out + d]),
                "tail dims [96..127] untouched by RoPE");
      }
    }
  }
  require(max_q_err < 0.02f, "Q RMSNorm matches FP32 oracle");
  require(max_k_err < 0.02f, "K RMSNorm matches FP32 oracle");
  require(max_rot_err < 0.02f, "RoPE 2x2 matches FP32 oracle");
}

void test_kv_cache_and_rectangular_attn(cudaStream_t stream) {
  const gpu::Facts facts = gpu::read(0);
  constexpr int k_heads = 4;
  constexpr int k_dim = k_head_dim;
  constexpr int k_width = k_heads * k_dim;

  const int num_frames = 17 * 3 + 5;
  StreamingPlanInput in;
  in.text_token_tags = {std::vector<int>(8, k_text_tag), std::vector<int>(4, k_text_tag)};
  in.references = {{8, 8, 1}};
  in.num_latent_frames = video_latent_num_frames(num_frames);
  in.latent_height = 8;
  in.latent_width = 8;
  in.num_audio_latents = audio_latent_num_frames(num_frames);
  in.segment_starts = {0};

  const StreamingPlan plan = StreamingPlan::build(in);
  KVCache cache(plan, 1, k_heads, k_dim, 0);

  auto make_buf = [&](int rows, std::uint64_t seed_base, std::vector<__nv_bfloat16>& h_out) {
    h_out.resize(std::size_t(rows) * k_width);
    for (std::size_t i = 0; i < h_out.size(); ++i) h_out[i] = __float2bfloat16(0.5f * det_val(seed_base + i));
    Arena d;
    d.resize(h_out.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d.at(0), h_out.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
    return d;
  };

  std::vector<__nv_bfloat16> h_gk, h_gv, h_rk, h_rv, h_q, h_ck, h_cv;
  Arena d_gk = make_buf(8, 1000, h_gk);
  Arena d_gv = make_buf(8, 2000, h_gv);
  Arena d_rk = make_buf(16, 3000, h_rk);
  Arena d_rv = make_buf(16, 4000, h_rv);

  cache.prepare(k_global_key, {}, true);
  (void)cache.get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_gk.at(0)),
                             reinterpret_cast<const __nv_bfloat16*>(d_gv.at(0)), 8, stream);

  cache.prepare(k_reference_key, std::vector<CacheKey>{k_global_key}, true);
  (void)cache.get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_rk.at(0)),
                             reinterpret_cast<const __nv_bfloat16*>(d_rv.at(0)), 16, stream);
  cache.finalize_condition();

  const int q_rows = plan.chunk_row_slice(0).count();
  Arena d_q = make_buf(q_rows, 5000, h_q);
  Arena d_ck = make_buf(q_rows, 6000, h_ck);
  Arena d_cv = make_buf(q_rows, 7000, h_cv);

  const auto clean_prefix = plan.clean_prefix_keys(0);
  cache.prepare(chunk_key(0), clean_prefix, true);
  const JoinedKvView joined = cache.get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_ck.at(0)),
                                                   reinterpret_cast<const __nv_bfloat16*>(d_cv.at(0)), q_rows, stream);
  const int kv_rows = 8 + 16 + q_rows;
  require(joined.start_row == 24 && joined.end_row == kv_rows, "joined KV rows = 8 + 16 + q_rows");

  const attn::Path path = attn::Path::mma_int8_f16;
  const std::size_t ws_bytes = attn::workspace_bytes(path, q_rows, k_heads, kv_rows);
  Arena d_ws, d_out;
  d_ws.resize(ws_bytes);
  d_out.resize(std::size_t(q_rows) * k_width * 2);

  attn::Args args;
  args.q = reinterpret_cast<const __nv_bfloat16*>(d_q.at(0));
  args.k = joined.key;
  args.v = joined.value;
  args.rows = q_rows;
  args.kv_rows = kv_rows;
  args.heads = k_heads;
  args.device = gpu::device(facts);
  args.path = path;
  args.workspace = d_ws.at(0);
  args.workspace_bytes = ws_bytes;
  args.out = reinterpret_cast<__nv_bfloat16*>(d_out.at(0));

  attn::Plan aplan;
  aplan.keys = attn::Keys::all;
  aplan.rows.active_rows = q_rows;

  attn::attend(args, aplan, stream);

  std::vector<__nv_bfloat16> h_out(std::size_t(q_rows) * k_width);
  CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out.at(0), d_out.capacity(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  std::vector<__nv_bfloat16> full_k;
  full_k.insert(full_k.end(), h_gk.begin(), h_gk.end());
  full_k.insert(full_k.end(), h_rk.begin(), h_rk.end());
  full_k.insert(full_k.end(), h_ck.begin(), h_ck.end());
  std::vector<__nv_bfloat16> full_v;
  full_v.insert(full_v.end(), h_gv.begin(), h_gv.end());
  full_v.insert(full_v.end(), h_rv.begin(), h_rv.end());
  full_v.insert(full_v.end(), h_cv.begin(), h_cv.end());

  const float scale = 1.0f / std::sqrt(float(k_dim));
  float max_err = 0.0f;
  for (int r : {0, q_rows / 2, q_rows - 1}) {
    for (int h = 0; h < k_heads; ++h) {
      std::vector<float> logits(kv_rows);
      float m = -1e30f;
      for (int c = 0; c < kv_rows; ++c) {
        float dot = 0.0f;
        for (int d = 0; d < k_dim; ++d) {
          dot += __bfloat162float(h_q[std::size_t(r) * k_width + h * k_dim + d]) *
                 __bfloat162float(full_k[std::size_t(c) * k_width + h * k_dim + d]);
        }
        logits[c] = dot * scale;
        m = std::max(m, logits[c]);
      }
      float sum = 0.0f;
      for (int c = 0; c < kv_rows; ++c) {
        logits[c] = std::exp(logits[c] - m);
        sum += logits[c];
      }
      for (int d = 0; d < k_dim; ++d) {
        float acc = 0.0f;
        for (int c = 0; c < kv_rows; ++c) {
          acc += (logits[c] / sum) * __bfloat162float(full_v[std::size_t(c) * k_width + h * k_dim + d]);
        }
        const float got = __bfloat162float(h_out[std::size_t(r) * k_width + h * k_dim + d]);
        max_err = std::max(max_err, std::fabs(got - acc));
      }
    }
  }
  require(max_err < 0.03f, "rectangular (q_rows, kv_rows) attn::attend matches FP32 oracle");
}

void test_fp8_kv_cache(cudaStream_t stream) {
  constexpr int k_heads = 4;
  constexpr int k_dim = k_head_dim;
  constexpr int k_width = k_heads * k_dim;
  const int num_frames = 17 * 3 + 5;
  StreamingPlanInput in;
  in.text_token_tags = {std::vector<int>(8, k_text_tag), std::vector<int>(4, k_text_tag)};
  in.references = {{8, 8, 1}};
  in.num_latent_frames = video_latent_num_frames(num_frames);
  in.latent_height = 8;
  in.latent_width = 8;
  in.num_audio_latents = audio_latent_num_frames(num_frames);
  in.segment_starts = {0};

  const StreamingPlan plan = StreamingPlan::build(in);
  KVCache cache_bf16(plan, 1, k_heads, k_dim, 0, KvDtype::bf16);
  KVCache cache_fp8(plan, 1, k_heads, k_dim, 0, KvDtype::fp8_e4m3);

  auto make_buf = [&](int rows, std::uint64_t seed) {
    std::vector<__nv_bfloat16> h(std::size_t(rows) * k_width);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] = __float2bfloat16(0.5f * det_val(seed + i));
    Arena d;
    d.resize(h.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
    return d;
  };

  Arena d_gk = make_buf(8, 1100);
  Arena d_gv = make_buf(8, 2200);
  Arena d_rk = make_buf(16, 3300);
  Arena d_rv = make_buf(16, 4400);

  for (KVCache* c : {&cache_bf16, &cache_fp8}) {
    c->prepare(k_global_key, {}, true);
    (void)c->get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_gk.at(0)),
                            reinterpret_cast<const __nv_bfloat16*>(d_gv.at(0)), 8, stream);
    c->prepare(k_reference_key, std::vector<CacheKey>{k_global_key}, true);
    (void)c->get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_rk.at(0)),
                            reinterpret_cast<const __nv_bfloat16*>(d_rv.at(0)), 16, stream);
    c->finalize_condition();
  }

  const int q_rows = plan.chunk_row_slice(0).count();
  Arena d_ck = make_buf(q_rows, 5500);
  Arena d_cv = make_buf(q_rows, 6600);
  const auto prefix = plan.clean_prefix_keys(0);

  cache_bf16.prepare(chunk_key(0), prefix, true);
  const JoinedKvView j_bf16 = cache_bf16.get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_ck.at(0)),
                                                        reinterpret_cast<const __nv_bfloat16*>(d_cv.at(0)), q_rows,
                                                        stream);
  cache_fp8.prepare(chunk_key(0), prefix, true);
  const JoinedKvView j_fp8 = cache_fp8.get_and_update(0, reinterpret_cast<const __nv_bfloat16*>(d_ck.at(0)),
                                                      reinterpret_cast<const __nv_bfloat16*>(d_cv.at(0)), q_rows,
                                                      stream);

  require(j_bf16.end_row == j_fp8.end_row, "matching joined row count");
  require(cache_fp8.allocated_bytes() < cache_bf16.allocated_bytes(), "FP8 KV cache uses less VRAM than BF16");

  std::vector<__nv_bfloat16> h_bf16(std::size_t(j_bf16.end_row) * k_width);
  std::vector<__nv_bfloat16> h_fp8(std::size_t(j_fp8.end_row) * k_width);
  CUDA_CHECK(cudaMemcpyAsync(h_bf16.data(), j_bf16.key, h_bf16.size() * 2, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_fp8.data(), j_fp8.key, h_fp8.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  float max_err = 0.0f;
  for (std::size_t i = 0; i < h_bf16.size(); ++i) {
    max_err = std::max(max_err, std::fabs(__bfloat162float(h_bf16[i]) - __bfloat162float(h_fp8[i])));
  }
  require(max_err < 0.04f, "FP8 E4M3 dequantized KV matches BF16 within tolerance");
}

}

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
  gpu::Stream stream = gpu::Stream::create(true, true);
  test_qkv_split_and_rope_oracle(stream);
  test_kv_cache_and_rectangular_attn(stream);
  test_fp8_kv_cache(stream);
  return 0;
}
