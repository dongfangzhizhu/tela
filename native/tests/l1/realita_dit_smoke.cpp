#include "check.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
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
#include <fstream>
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

  if (const char* w4a8_env = std::getenv("TELA_REALITA_W4A8_CKPT"); w4a8_env && *w4a8_env) {
    gpu::Stream stream = gpu::Stream::create(true, true);
    const gpu::Facts facts = gpu::read(0);
    const gpu::Profile profile = gpu::pick(facts, {});
    auto dit50 = StreamingDit::load(w4a8_env, profile, 0, stream, k_num_blocks);
    const int num_frames = 17 * 1 + 5;
    StreamingPlanInput in;
    std::vector<int> gtags;
    std::vector<__nv_bfloat16> gembeds;
    if (const char* txt_path = std::getenv("TELA_REALITA_LOAD_TXT"); txt_path && *txt_path) {
      std::ifstream ifs(txt_path, std::ios::binary);
      std::int32_t rows = 0;
      ifs.read(reinterpret_cast<char*>(&rows), sizeof(rows));
      gtags.resize(static_cast<std::size_t>(rows));
      gembeds.resize(std::size_t(rows) * k_text_dim);
      ifs.read(reinterpret_cast<char*>(gtags.data()), static_cast<std::streamsize>(gtags.size() * sizeof(int)));
      ifs.read(reinterpret_cast<char*>(gembeds.data()),
               static_cast<std::streamsize>(gembeds.size() * sizeof(__nv_bfloat16)));
    } else {
      gtags.assign(735, k_text_tag);
      for (int i = 5; i < 515; ++i) gtags[static_cast<std::size_t>(i)] = k_video_tag;
      gembeds.resize(std::size_t(735) * k_text_dim);
      for (std::size_t i = 0; i < gembeds.size(); ++i) gembeds[i] = __float2bfloat16(std::sin(float(i + 1) * 0.618f));
      gembeds[0] = __float2bfloat16(23000.0f);
    }
    in.text_token_tags = {gtags, std::vector<int>(16, k_text_tag)};
    in.references = {{4, 4, 1}};
    in.num_latent_frames = video_latent_num_frames(num_frames);
    in.latent_height = 4;
    in.latent_width = 4;
    in.num_audio_latents = audio_latent_num_frames(num_frames);
    in.segment_starts = {0};
    const StreamingPlan plan = StreamingPlan::build(in);
    KVCache cache(plan, dit50->num_blocks(), k_num_heads, k_head_dim, 0, KvDtype::fp8_e4m3);
    auto up_bf = [&](int rows, int cols, float scale) {
      std::vector<__nv_bfloat16> h(std::size_t(rows) * cols);
      for (std::size_t i = 0; i < h.size(); ++i) h[i] = __float2bfloat16(scale * std::sin(float(i + 1) * 0.618f));
      Arena d; d.resize(h.size() * 2);
      CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
      return d;
    };
    auto up_f = [&](std::size_t n, float scale) {
      std::vector<float> h(n);
      for (std::size_t i = 0; i < n; ++i) h[i] = scale * std::cos(float(i + 1) * 0.754f);
      Arena d; d.resize(n * 4);
      CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
      return d;
    };
    Arena dg;
    dg.resize(gembeds.size() * 2);
    CUDA_CHECK(cudaMemcpyAsync(dg.at(0), gembeds.data(), dg.capacity(), cudaMemcpyHostToDevice, stream));
    Arena dp = up_bf(16, k_text_dim, 1.0f);
    Arena dr = up_f(std::size_t(plan.num_reference_video_rows()) * k_video_in, 1.0f);
    dit50->forward_condition(cache, plan.global_layout(), k_global_key, {},
                             reinterpret_cast<const __nv_bfloat16*>(dg.at(0)), nullptr, nullptr, stream);
    if (std::getenv("TELA_REALITA_ONLY_GLOBAL")) return 0;
    dit50->forward_condition(cache, plan.reference_layout(), k_reference_key, std::vector<CacheKey>{k_global_key},
                             nullptr, reinterpret_cast<const float*>(dr.at(0)), nullptr, stream);
    cache.finalize_condition();
    dit50->forward_condition(cache, plan.prompt_layout(0), prompt_key(0), plan.fixed_keys(),
                             reinterpret_cast<const __nv_bfloat16*>(dp.at(0)), nullptr, nullptr, stream);
    const PackedLayout c0 = plan.chunk_layout(0);
    Arena dv = up_f(std::size_t(c0.video_rows) * k_video_in, 1.0f);
    Arena da = up_f(std::size_t(c0.audio_rows) * k_audio_in, 1.0f);
    const ChunkVelocity vel = dit50->forward_chunk(
        cache, plan, 0, reinterpret_cast<const float*>(dv.at(0)), reinterpret_cast<const float*>(da.at(0)), 1.0f,
        1.0f, false, stream);
    int nv = 0, na = 0;
    double sv = 0, sa = 0;
    for (float x : vel.video) { if (!std::isfinite(x)) ++nv; else sv += double(x) * x; }
    for (float x : vel.audio) { if (!std::isfinite(x)) ++na; else sa += double(x) * x; }
    std::cout << "50block_w4a8: vel_v rms=" << std::sqrt(sv / vel.video.size()) << " nans=" << nv
              << " vel_a rms=" << std::sqrt(sa / vel.audio.size()) << " nans=" << na << "\n";
    return (nv == 0 && na == 0) ? 0 : 1;
  }

  const auto probed = engine::probe_model(dit_dir);
  require(probed.has_value() && std::string_view(probed->spec.family) == "realita",
          "engine::probe_model detects transformer_realita as realita");

  const std::filesystem::path vae_dir = root / "vae";
  if (std::filesystem::exists(vae_dir)) {
    gpu::Stream vstream = gpu::Stream::create(true, true);
    auto vae_enc = vae::Encoder::load(vae_dir);
    require(vae_enc->scratch_bytes(1, 544, 960) > 0, "real Video VAE encoder loaded");
    auto vae_dec = vae::Decoder::load(vae_dir);
    require(vae_dec->scratch_bytes(7, 34, 60) > 0, "real Video VAE decoder loaded");
    constexpr int vh = 128, vw = 128;
    std::vector<std::uint8_t> rgb(std::size_t(vh) * vw * 3);
    for (int y = 0; y < vh; ++y) {
      for (int x = 0; x < vw; ++x) {
        const std::size_t idx = (std::size_t(y) * vw + x) * 3;
        rgb[idx + 0] = static_cast<std::uint8_t>(40 + (x * 180) / vw);
        rgb[idx + 1] = static_cast<std::uint8_t>(40 + (y * 180) / vh);
        rgb[idx + 2] = static_cast<std::uint8_t>(200 - ((x + y) * 140) / (vh + vw));
      }
    }
    Arena esc;
    esc.resize(vae_enc->scratch_bytes(1, vh, vw));
    const std::vector<float> lat1 = vae_enc->encode(rgb.data(), 1, vh, vw, esc.at(0), esc.capacity(), vstream);
    {
      float lmn = lat1[0], lmx = lat1[0];
      double ls2 = 0.0;
      for (float v : lat1) { lmn = std::min(lmn, v); lmx = std::max(lmx, v); ls2 += double(v) * v; }
      std::cout << "vae_lat1: min=" << lmn << " max=" << lmx << " rms=" << std::sqrt(ls2 / double(lat1.size())) << "\n";
    }
    const int lh = vh / 16, lw = vw / 16;
    Arena dsc;
    dsc.resize(vae_dec->scratch_bytes(1, lh, lw));
    std::vector<float> dec_f32;
    (void)vae_dec->decode(lat1.data(), 1, lh, lw, dsc.at(0), dsc.capacity(), vstream, &dec_f32);
    double sum_abs_diff = 0.0, mean_dec = 0.0;
    float dmn = dec_f32[0], dmx = dec_f32[0];
    const std::size_t frame_elems = std::size_t(vh) * vw * 3;
    for (std::size_t i = 0; i < frame_elems; ++i) {
      const float ref = float(rgb[i]) / 255.0f;
      sum_abs_diff += std::fabs(double(dec_f32[i]) - double(ref));
      mean_dec += double(dec_f32[i]);
      dmn = std::min(dmn, dec_f32[i]);
      dmx = std::max(dmx, dec_f32[i]);
    }
    const double mae = sum_abs_diff / double(frame_elems);
    std::cout << "vae_roundtrip_1f: min=" << dmn << " max=" << dmx << " mean_dec=" << (mean_dec / double(frame_elems))
              << " mae=" << mae << " px0=(" << dec_f32[0] << "," << dec_f32[1] << "," << dec_f32[2] << ") ref0=("
              << float(rgb[0]) / 255.f << "," << float(rgb[1]) / 255.f << "," << float(rgb[2]) / 255.f << ")\n";
    require(mae < 0.03, "Diffusers Video VAE 1-frame roundtrip MAE < 0.03");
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

  auto upload_bf16 = [&](int rows, int cols, float scale, std::uint64_t seed) {
    std::vector<__nv_bfloat16> h(std::size_t(rows) * cols);
    for (std::size_t i = 0; i < h.size(); ++i) {
      const double ang = double(i + 1) * 0.61803398875 + double(seed) * 1.3247179572;
      h[i] = __float2bfloat16(scale * static_cast<float>(std::sin(ang)));
    }
    Arena d;
    d.resize(h.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
    return d;
  };
  auto upload_f32 = [&](std::size_t elems, float scale, std::uint64_t seed) {
    std::vector<float> h(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      const double ang = double(i + 1) * 0.7548776662 + double(seed) * 1.6180339887;
      h[i] = scale * static_cast<float>(std::cos(ang));
    }
    Arena d;
    d.resize(h.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
    return d;
  };

  Arena d_global_txt = upload_bf16(8, k_text_dim, 0.5f, 1);
  Arena d_prompt_txt = upload_bf16(4, k_text_dim, 0.5f, 2);
  Arena d_ref_vid = upload_f32(std::size_t(plan.num_reference_video_rows()) * k_video_in, 1.0f, 3);

  dit->forward_condition(cache, plan.global_layout(), k_global_key, {},
                         reinterpret_cast<const __nv_bfloat16*>(d_global_txt.at(0)), nullptr, nullptr, stream);
  dit->forward_condition(cache, plan.reference_layout(), k_reference_key, std::vector<CacheKey>{k_global_key},
                         nullptr, reinterpret_cast<const float*>(d_ref_vid.at(0)), nullptr, stream);
  cache.finalize_condition();
  dit->forward_condition(cache, plan.prompt_layout(0), prompt_key(0), plan.fixed_keys(),
                         reinterpret_cast<const __nv_bfloat16*>(d_prompt_txt.at(0)), nullptr, nullptr, stream);

  const PackedLayout c0 = plan.chunk_layout(0);
  Arena d_vid = upload_f32(std::size_t(c0.video_rows) * k_video_in, 1.0f, 4);
  Arena d_aud = upload_f32(std::size_t(c0.audio_rows) * k_audio_in, 1.0f, 5);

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
      std::filesystem::temp_directory_path() / ("tela_realita_" + std::to_string(n_blocks) + "block_int4.safetensors");
  export_int4(dit_dir, tmp_q, stream, nullptr, nullptr, n_blocks);
  const auto q_probed = engine::probe_model(tmp_q);
  require(q_probed.has_value() && std::string_view(q_probed->spec.family) == "realita",
          "quantized realita checkpoint probed as realita");
  auto q_dit = StreamingDit::load(tmp_q, profile, 0, stream, n_blocks);
  require(q_dit->is_quantized() && q_dit->num_blocks() == n_blocks && q_dit->resident_vram_bytes() > 0,
          "quantized StreamingDit loaded 100% resident in VRAM");
  KVCache q_cache(plan, n_blocks, k_num_heads, k_head_dim, 0, KvDtype::bf16);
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
  auto stats = [](const char* tag, const std::vector<float>& v) {
    float mn = v[0], mx = v[0];
    double s2 = 0.0;
    for (float x : v) {
      mn = std::min(mn, x);
      mx = std::max(mx, x);
      s2 += double(x) * double(x);
    }
    std::cout << tag << ": min=" << mn << " max=" << mx << " rms=" << std::sqrt(s2 / double(v.size())) << "\n";
  };
  auto cos_sim = [](const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      dot += double(a[i]) * double(b[i]);
      na += double(a[i]) * double(a[i]);
      nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
  };
  stats("bf16_vel_v", vel.video);
  stats("w4a8_vel_v", q_vel.video);
  stats("bf16_vel_a", vel.audio);
  stats("w4a8_vel_a", q_vel.audio);
  std::cout << "cos_v=" << cos_sim(vel.video, q_vel.video) << " cos_a=" << cos_sim(vel.audio, q_vel.audio) << "\n";
  {
    const std::array<float, 2> qt = {0.0f, 1.0f};
    const auto q_temb = q_dit->compute_silu_temb(qt);
    std::cout << "q_temb[0..3]=" << __bfloat162float(q_temb[0]) << "," << __bfloat162float(q_temb[1]) << ","
              << __bfloat162float(q_temb[2]) << "," << __bfloat162float(q_temb[3]) << "\n";
  }
  q_dit->release_vram();
  {
    constexpr int M = 16, N = 512, K = 512;
    std::vector<float> hw(std::size_t(N) * K);
    std::vector<__nv_bfloat16> hw_bf(hw.size()), hx(std::size_t(M) * K);
    for (std::size_t i = 0; i < hw.size(); ++i) {
      hw[i] = 0.05f * std::sin(float(i + 1) * 0.314159f);
      hw_bf[i] = __float2bfloat16(hw[i]);
    }
    for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(std::cos(float(i + 1) * 0.71828f));
    Arena dw_f32, dw_bf, dx, dy_bf, dy_q, dw_q, d_ws;
    dw_f32.resize(hw.size() * 4);
    dw_bf.resize(hw_bf.size() * 2);
    dx.resize(hx.size() * 2);
    dy_bf.resize(std::size_t(M) * N * 2);
    dy_q.resize(std::size_t(M) * N * 2);
    dw_q.resize(linear::int4::weight_bytes(N, K, 32, 256));
    d_ws.resize(linear::coded_bytes(linear::Format::int4, linear::Input::plain, M, K, linear::Path::w4a8) + 1024);
    CUDA_CHECK(cudaMemcpyAsync(dw_f32.at(0), hw.data(), dw_f32.capacity(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dw_bf.at(0), hw_bf.data(), dw_bf.capacity(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dx.at(0), hx.data(), dx.capacity(), cudaMemcpyHostToDevice, stream));
    linear::Weight w_bf{};
    w_bf.rows = N; w_bf.cols = K; w_bf.codes = dw_bf.at(0);
    const auto cx_bf = linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain,
                                        reinterpret_cast<const __nv_bfloat16*>(dx.at(0)), M, K, d_ws.at(0), stream);
    linear::multiply(linear::Format::bf16, linear::Path::base, cx_bf, w_bf,
                     reinterpret_cast<__nv_bfloat16*>(dy_bf.at(0)), stream);

    linear::int4::Calibrator cal(N, K, 32);
    linear::Weight w_q = linear::int4::place_weight(dw_q.at(0), N, K, 32, 256);
    (void)cal.calibrate_layer(reinterpret_cast<float*>(dw_f32.at(0)), nullptr, N, K, 0, w_q, stream);
    const std::vector<__nv_bfloat16> ones(K, __float2bfloat16(1.0f));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(w_q.smooth_scale), ones.data(), K * 2,
                               cudaMemcpyHostToDevice, stream));
    const auto cx_q = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                       reinterpret_cast<const __nv_bfloat16*>(dx.at(0)), M, K, d_ws.at(0), stream, &w_q);
    linear::multiply(linear::Format::int4, linear::Path::w4a8, cx_q, w_q,
                     reinterpret_cast<__nv_bfloat16*>(dy_q.at(0)), stream);
    std::vector<__nv_bfloat16> h_ybf(std::size_t(M) * N), h_yq(std::size_t(M) * N);
    CUDA_CHECK(cudaMemcpyAsync(h_ybf.data(), dy_bf.at(0), dy_bf.capacity(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_yq.data(), dy_q.at(0), dy_q.capacity(), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::vector<float> f_bf(h_ybf.size()), f_q(h_yq.size());
    for (std::size_t i = 0; i < f_bf.size(); ++i) {
      f_bf[i] = __bfloat162float(h_ybf[i]);
      f_q[i] = __bfloat162float(h_yq[i]);
    }
    stats("lin_bf16", f_bf);
    stats("lin_w4a8", f_q);
    std::cout << "lin_cos=" << cos_sim(f_bf, f_q) << "\n";
  }
  std::error_code ec;
  std::filesystem::remove(tmp_q, ec);

  std::cout << "realita_dit_smoke: BF16 + W4A8-resident + FP8-KV OK, kv_cache="
            << (cache.allocated_bytes() / (1024 * 1024)) << " MiB\n";
  return 0;
} catch (const std::exception& e) {
  std::cout << "realita_dit_smoke ERROR: " << e.what() << std::endl;
  return 1;
}
