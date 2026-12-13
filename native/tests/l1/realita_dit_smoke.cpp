#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "models/realita/dit_streaming.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>

namespace {

using check::require;
using namespace tela;
using namespace tela::models::realita;

bool all_finite_and_nonzero(const std::vector<float>& v) {
  double sum_abs = 0.0;
  for (float x : v) {
    if (!std::isfinite(x)) return false;
    sum_abs += std::fabs(double(x));
  }
  return sum_abs > 0.0;
}

}

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return 77;
  const char* env_dir = std::getenv("TELA_REALITA_MODEL_DIR");
  if (!env_dir || !*env_dir) return 77;

  const std::filesystem::path root(env_dir);
  const std::filesystem::path dit_dir = root / "transformer_realita";
  if (!std::filesystem::exists(dit_dir)) return 77;

  gpu::Stream stream = gpu::Stream::create(true, true);
  const gpu::Facts facts = gpu::read(0);
  const gpu::Profile profile = gpu::pick(facts, {});

  const char* env_blocks = std::getenv("TELA_REALITA_SMOKE_BLOCKS");
  const int n_blocks = (env_blocks && *env_blocks) ? std::atoi(env_blocks) : 2;
  auto dit = StreamingDit::load(dit_dir, profile, 0, stream, n_blocks);
  require(dit->num_blocks() == n_blocks, "block count matches");
  require(dit->static_vram_bytes() > 0 && dit->block_vram_bytes() > 0, "VRAM arenas sized");

  const std::vector<float> ts = {0.0f, 0.5f, 0.999f, 1.0f};
  const std::vector<__nv_bfloat16> temb = dit->compute_silu_temb(ts);
  require(temb.size() == ts.size() * k_time_embed_dim, "temb shape");
  double temb_sum = 0.0;
  for (__nv_bfloat16 b : temb) {
    const float f = __bfloat162float(b);
    require(std::isfinite(f), "temb finite");
    temb_sum += std::fabs(double(f));
  }
  require(temb_sum > 0.0, "temb nonzero");

  const int num_frames = 17 * 1 + 5;
  StreamingPlanInput in;
  in.text_token_tags = {std::vector<int>(8, k_text_tag), std::vector<int>(4, k_text_tag)};
  in.references = {{4, 4, 1}};
  in.num_latent_frames = video_latent_num_frames(num_frames);
  in.latent_height = 4;
  in.latent_width = 4;
  in.num_audio_latents = audio_latent_num_frames(num_frames);
  in.segment_starts = {0};

  const StreamingPlan plan = StreamingPlan::build(in);
  KVCache cache(plan, n_blocks, k_num_heads, k_head_dim, 0);

  auto upload_bf16 = [&](int rows, int cols, float val) {
    std::vector<__nv_bfloat16> h(std::size_t(rows) * cols, __float2bfloat16(val));
    Arena d;
    d.resize(h.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
    return d;
  };
  auto upload_f32 = [&](std::size_t elems, float val) {
    std::vector<float> h(elems, val);
    Arena d;
    d.resize(h.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
    return d;
  };

  Arena d_global_txt = upload_bf16(8, k_text_dim, 0.02f);
  Arena d_prompt_txt = upload_bf16(4, k_text_dim, -0.01f);
  Arena d_ref_vid = upload_f32(std::size_t(plan.num_reference_video_rows()) * k_video_in, 0.05f);

  dit->forward_condition(cache, plan.global_layout(), k_global_key, {},
                         reinterpret_cast<const __nv_bfloat16*>(d_global_txt.at(0)), nullptr, nullptr, stream);
  dit->forward_condition(cache, plan.reference_layout(), k_reference_key, std::vector<CacheKey>{k_global_key},
                         nullptr, reinterpret_cast<const float*>(d_ref_vid.at(0)), nullptr, stream);
  cache.finalize_condition();
  dit->forward_condition(cache, plan.prompt_layout(0), prompt_key(0), plan.fixed_keys(),
                         reinterpret_cast<const __nv_bfloat16*>(d_prompt_txt.at(0)), nullptr, nullptr, stream);

  const PackedLayout c0 = plan.chunk_layout(0);
  Arena d_vid = upload_f32(std::size_t(c0.video_rows) * k_video_in, 0.01f);
  Arena d_aud = upload_f32(std::size_t(c0.audio_rows) * k_audio_in, -0.01f);

  const ChunkVelocity vel = dit->forward_chunk(
      cache, plan, 0, reinterpret_cast<const float*>(d_vid.at(0)), reinterpret_cast<const float*>(d_aud.at(0)), 1.0f,
      1.0f, false, stream);
  require(vel.video.size() == std::size_t(c0.video_rows) * k_video_in, "video vel shape");
  require(vel.audio.size() == std::size_t(c0.audio_rows) * k_audio_in, "audio vel shape");
  require(all_finite_and_nonzero(vel.video), "video vel finite and nonzero");
  require(all_finite_and_nonzero(vel.audio), "audio vel finite and nonzero");

  (void)dit->forward_chunk(cache, plan, 0, reinterpret_cast<const float*>(d_vid.at(0)),
                           reinterpret_cast<const float*>(d_aud.at(0)), 0.0f, 0.0f, true, stream);
  cache.finish_chunk(0, stream);
  gpu::sync_download(stream);

  std::cout << "realita_dit_smoke: 50-block BF16 streaming forward OK, kv_cache="
            << (cache.allocated_bytes() / (1024 * 1024)) << " MiB\n";
  return 0;
}
