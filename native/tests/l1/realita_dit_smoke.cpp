#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "models/h3/audio_vae.h"
#include "models/h3/video_vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/realita/dit_quantize.h"
#include "models/realita/dit_streaming.h"
#include "models/realita/streaming_vae.h"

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

int main() try {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return 77;
  const char* env_dir = std::getenv("TELA_REALITA_MODEL_DIR");
  if (!env_dir || !*env_dir) return 77;

  const std::filesystem::path root(env_dir);
  const std::filesystem::path dit_dir = root / "transformer_realita";
  if (!std::filesystem::exists(dit_dir)) return 77;

  const auto probed = engine::probe_model(dit_dir);
  require(probed.has_value() && std::string_view(probed->spec.family) == "realita",
          "engine::probe_model detects transformer_realita as realita");

  const std::filesystem::path vae_dir = root / "vae";
  if (std::filesystem::exists(vae_dir)) {
    auto vae_enc = vae::Encoder::load(vae_dir);
    require(vae_enc->scratch_bytes(1, 544, 960) > 0, "real Video VAE encoder loaded");
    auto vae_dec = vae::Decoder::load(vae_dir);
    require(vae_dec->scratch_bytes(7, 34, 60) > 0, "real Video VAE decoder loaded");
  }

  const std::filesystem::path audio_vae_path = root / "audio_vae" / "diffusion_pytorch_model.safetensors";
  if (std::filesystem::exists(audio_vae_path)) {
    auto aud_dec = audio_vae::DecoderHostModel::load(audio_vae_path);
    const int ctx_lat = audio_decoder_context_latents(*aud_dec);
    require(ctx_lat >= 30 && ctx_lat <= 45, "real Audio VAE decoder loaded with weight_norm folding");
    auto aud_enc = audio_vae::HostModel::load(audio_vae_path);
    require(aud_enc->weight_bytes > 0, "real Audio VAE encoder loaded with weight_norm folding");
  }

  const std::filesystem::path te_dir = root / "text_encoder";
  const std::filesystem::path tok_dir = root / "tokenizer";
  if (std::filesystem::exists(te_dir) && std::filesystem::exists(tok_dir)) {
    text_encoder::OpenOptions te_opts;
    te_opts.precision = text_encoder::WeightPrecision::bf16;
    te_opts.load_vision = true;
    auto te = text_encoder::open(te_dir, tok_dir, te_opts);
    require(text_encoder::config(*te).hidden == k_text_dim, "real Qwen3-VL text_encoder opened");
    text_encoder::release_vram(*te);
  }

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

  const std::filesystem::path tmp_q =
      std::filesystem::temp_directory_path() / "tela_realita_1block_int4.safetensors";
  export_int4(dit_dir, tmp_q, stream, nullptr, nullptr, 1);
  const auto q_probed = engine::probe_model(tmp_q);
  require(q_probed.has_value() && std::string_view(q_probed->spec.family) == "realita",
          "quantized realita checkpoint probed as realita");
  auto q_dit = StreamingDit::load(tmp_q, profile, 0, stream, 1);
  require(q_dit->is_quantized() && q_dit->num_blocks() == 1 && q_dit->resident_vram_bytes() > 0,
          "quantized StreamingDit loaded 100% resident in VRAM");
  KVCache q_cache(plan, 1, k_num_heads, k_head_dim, 0, KvDtype::fp8_e4m3);
  q_dit->forward_condition(q_cache, plan.global_layout(), k_global_key, {},
                           reinterpret_cast<const __nv_bfloat16*>(d_global_txt.at(0)), nullptr, nullptr, stream);
  q_dit->forward_condition(q_cache, plan.reference_layout(), k_reference_key, std::vector<CacheKey>{k_global_key},
                           nullptr, reinterpret_cast<const float*>(d_ref_vid.at(0)), nullptr, stream);
  q_cache.finalize_condition();
  q_dit->forward_condition(q_cache, plan.prompt_layout(0), prompt_key(0), plan.fixed_keys(),
                           reinterpret_cast<const __nv_bfloat16*>(d_prompt_txt.at(0)), nullptr, nullptr, stream);
  const ChunkVelocity q_vel = q_dit->forward_chunk(
      q_cache, plan, 0, reinterpret_cast<const float*>(d_vid.at(0)), reinterpret_cast<const float*>(d_aud.at(0)), 1.0f,
      1.0f, false, stream);
  require(all_finite_and_nonzero(q_vel.video) && all_finite_and_nonzero(q_vel.audio),
          "quantized W4A8 + FP8 KV forward finite and nonzero");
  q_dit->release_vram();
  std::error_code ec;
  std::filesystem::remove(tmp_q, ec);

  std::cout << "realita_dit_smoke: BF16 + W4A8-resident + FP8-KV OK, kv_cache="
            << (cache.allocated_bytes() / (1024 * 1024)) << " MiB\n";
  return 0;
} catch (const std::exception& e) {
  std::cout << "realita_dit_smoke ERROR: " << e.what() << std::endl;
  return 1;
}
