#include "models/realita/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "engine/media.h"
#include "models/common/tokenizer.h"
#include "models/h3/audio_vae.h"
#include "models/h3/video_vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/realita/dit_quantize.h"
#include "models/realita/dit_streaming.h"
#include "models/realita/kv_cache.h"
#include "models/realita/options.h"
#include "models/realita/scheduler.h"
#include "models/realita/streaming_plan.h"
#include "models/realita/streaming_vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::realita {
namespace {

namespace fs = std::filesystem;

constexpr int k_default_height = 544;
constexpr int k_default_width = 960;
constexpr int k_default_frames = k_frames_per_chunk + k_latents_per_chunk;

fs::path resolve_sibling_asset(const fs::path& explicit_path, const fs::path& ckpt_dir, const char* subdir,
                               const char* fallback_file = nullptr) {
  if (!explicit_path.empty()) return explicit_path;
  for (const fs::path& base : {ckpt_dir, ckpt_dir.parent_path()}) {
    const fs::path cand = base / subdir;
    if (fs::exists(cand)) {
      if (fallback_file && fs::exists(cand / fallback_file)) return cand / fallback_file;
      return cand;
    }
  }
  return {};
}

fs::path root_from_checkpoint(const fs::path& ckpt) {
  return fs::is_regular_file(ckpt) ? ckpt.parent_path() : ckpt;
}

void patchify_video_latent(std::span<const float> latent, int t, int lh, int lw, std::vector<float>& rows_out) {
  const int gh = lh / k_patch_h;
  const int gw = lw / k_patch_w;
  const std::size_t num_rows = std::size_t(t) * gh * gw;
  rows_out.resize(num_rows * k_video_in);
  for (int f = 0; f < t; ++f) {
    for (int py = 0; py < gh; ++py) {
      for (int px = 0; px < gw; ++px) {
        const std::size_t row = (std::size_t(f) * gh + py) * gw + px;
        float* dst = rows_out.data() + row * k_video_in;
        for (int c = 0; c < k_video_latent_channels; ++c) {
          for (int dy = 0; dy < k_patch_h; ++dy) {
            for (int dx = 0; dx < k_patch_w; ++dx) {
              const std::size_t src =
                  ((std::size_t(c) * t + f) * lh + (py * k_patch_h + dy)) * lw + (px * k_patch_w + dx);
              dst[c * 4 + dy * 2 + dx] = latent[src];
            }
          }
        }
      }
    }
  }
}

std::vector<float> sample_gaussian(std::size_t count, std::mt19937_64& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) out[i] = dist(rng);
  return out;
}

std::vector<std::uint8_t> resize_rgb_bilinear(const std::uint8_t* src, int src_h, int src_w, int dst_h, int dst_w) {
  std::vector<std::uint8_t> out(std::size_t(dst_h) * dst_w * 3);
  if (src_h == dst_h && src_w == dst_w) {
    std::copy_n(src, out.size(), out.data());
    return out;
  }
  const float scale_y = float(src_h) / float(dst_h);
  const float scale_x = float(src_w) / float(dst_w);
  for (int y = 0; y < dst_h; ++y) {
    const float fy = std::clamp((float(y) + 0.5f) * scale_y - 0.5f, 0.0f, float(src_h - 1));
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = std::min(y0 + 1, src_h - 1);
    const float wy = fy - float(y0);
    for (int x = 0; x < dst_w; ++x) {
      const float fx = std::clamp((float(x) + 0.5f) * scale_x - 0.5f, 0.0f, float(src_w - 1));
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = std::min(x0 + 1, src_w - 1);
      const float wx = fx - float(x0);
      for (int c = 0; c < 3; ++c) {
        const float v00 = float(src[(std::size_t(y0) * src_w + x0) * 3 + c]);
        const float v01 = float(src[(std::size_t(y0) * src_w + x1) * 3 + c]);
        const float v10 = float(src[(std::size_t(y1) * src_w + x0) * 3 + c]);
        const float v11 = float(src[(std::size_t(y1) * src_w + x1) * 3 + c]);
        const float v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) + (v10 * (1.0f - wx) + v11 * wx) * wy;
        out[(std::size_t(y) * dst_w + x) * 3 + c] = static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0f, 255.0f)));
      }
    }
  }
  return out;
}

class StreamPipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override { return spec_; }
  engine::RenderMeta meta() const override {
    return {.family = "realita", .model = "sensenova-realita", .quant = quant_};
  }

  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream, tela_progress_fn,
                 void*) override {
    validate(opts);
    const Safetensors st(opts.checkpoint);
    const auto probed = probe_model_spec(st);
    if (!probed) {
      throw parse::ValidationError("realita: checkpoint does not match SenseNova-Realita format");
    }
    spec_ = *probed;
    opts_ = parse(opts);
    profile_ = profile;
    device_ = profile.facts.cc > 0 ? 0 : -1;
    checkpoint_ = opts.checkpoint;

    const auto roots = parse::model_search_roots();
    if (!opts_.vae.empty()) opts_.vae = parse::resolve_model(opts_.vae, "vae", roots, "vae", false, true);
    if (!opts_.audio_vae.empty())
      opts_.audio_vae = parse::resolve_model(opts_.audio_vae, "audio_vae", roots, "audio_vae", false, true);
    if (!opts_.text_encoder.empty())
      opts_.text_encoder = parse::resolve_model(opts_.text_encoder, "text_encoders", roots, "text_encoder", false, true);

    const fs::path root = root_from_checkpoint(checkpoint_);
    vae_path_ = resolve_sibling_asset(opts_.vae, root, "vae");
    audio_vae_path_ = resolve_sibling_asset(opts_.audio_vae, root, "audio_vae", "diffusion_pytorch_model.safetensors");
    text_encoder_path_ = resolve_sibling_asset(opts_.text_encoder, root, "text_encoder");
    tokenizer_path_ = resolve_sibling_asset(opts.tokenizer, root, "tokenizer");
    if (tokenizer_path_.empty()) tokenizer_path_ = text_encoder_path_;

    dit_ = StreamingDit::load(checkpoint_, profile_, device_, stream);
    quant_ = dit_->is_quantized() ? "int4" : "bf16";
    configured_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    if (!configured_ || !dit_) throw std::runtime_error("realita: pipeline not configured");
    if (vae_path_.empty() || audio_vae_path_.empty() || text_encoder_path_.empty()) {
      throw parse::ValidationError(
          "realita: missing required sibling/explicit assets (vae, audio_vae, text_encoder)");
    }

    const auto t_start = std::chrono::steady_clock::now();
    const engine::MediaInputView ref_media = engine::require_media_input(in, "realita");

    Manifest manifest;
    if (!opts_.manifest.empty()) {
      manifest = load_manifest_file(opts_.manifest);
    } else {
      manifest.task = opts_.task;
      manifest.global_prompt = (in.prompt && *in.prompt) ? std::string(in.prompt) : std::string("A person speaking.");
      if (!opts_.segments_json.empty()) {
        manifest.segments = parse_segments_json(opts_.segments_json);
      } else {
        manifest.segments.push_back({manifest.global_prompt, 0});
      }
    }

    const int width = (in.width > 0) ? in.width : (manifest.width > 0 ? manifest.width : k_default_width);
    const int height = (in.height > 0) ? in.height : (manifest.height > 0 ? manifest.height : k_default_height);
    const int num_frames =
        (in.frames > 0) ? in.frames : (manifest.num_frames > 0 ? manifest.num_frames : k_default_frames);
    if ((width % 32) != 0 || (height % 32) != 0) {
      throw parse::ValidationError("realita: width and height must be multiples of 32");
    }
    const int num_latent_frames = video_latent_num_frames(num_frames);
    const int num_audio_latents = audio_latent_num_frames(num_frames);
    const int lh = height / 16;
    const int lw = width / 16;

    const std::vector<std::uint8_t> ref_rgb = resize_rgb_bilinear(ref_media.rgb, ref_media.height, ref_media.width,
                                                                  height, width);

    const auto t_enc0 = std::chrono::steady_clock::now();
    engine::emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, 1, 0, 0, width, height, num_frames);

    std::vector<std::vector<__nv_bfloat16>> text_embeds;
    std::vector<std::vector<int>> text_tags;
    engine::Pcm opt_audio;
    const bool have_in_audio = (in.audio && in.audio_samples > 0) ||
                               (in.audio_ref_count > 0 && in.audio_refs && in.audio_refs[0].pcm);
    if (!opts_.audio.empty() && !have_in_audio) opt_audio = engine::read_pcm(opts_.audio);
    const bool use_opt_audio = opt_audio.samples.size() >= 2 && opt_audio.count > 0;
    const float* ref_audio_pcm = nullptr;
    int ref_audio_samples = 0, ref_audio_channels = 0, ref_audio_rate = 0;
    if (in.audio_ref_count > 0 && in.audio_refs && in.audio_refs[0].pcm) {
      ref_audio_pcm = in.audio_refs[0].pcm;
      ref_audio_samples = in.audio_refs[0].samples;
      ref_audio_channels = in.audio_refs[0].channels;
      ref_audio_rate = in.audio_refs[0].rate;
    } else if (in.audio && in.audio_samples > 0) {
      ref_audio_pcm = in.audio;
      ref_audio_samples = in.audio_samples;
      ref_audio_channels = in.audio_channels;
      ref_audio_rate = in.audio_rate;
    } else if (use_opt_audio) {
      ref_audio_pcm = opt_audio.samples.data();
      ref_audio_samples = opt_audio.count;
      ref_audio_channels = 2;
      ref_audio_rate = opt_audio.rate;
    }
    const bool has_ref_audio = (manifest.task == TaskKind::refa2va) && ref_audio_pcm && ref_audio_samples > 0;
    {
      text_encoder::OpenOptions te_opts;
      te_opts.precision = text_encoder::WeightPrecision::bf16;
      te_opts.load_vision = true;
      auto enc = text_encoder::open(text_encoder_path_, tokenizer_path_, te_opts);
      const text_encoder::Tokenizer& tok = text_encoder::tokenizer(*enc);
      const text_encoder::Config& tcfg = text_encoder::config(*enc);

      const int gh = (height / tcfg.patch_size) / tcfg.spatial_merge;
      const int gw = (width / tcfg.patch_size) / tcfg.spatial_merge;
      const int vision_tokens = std::max(1, gh * gw);

      std::vector<std::int32_t> global_ids;
      std::vector<int> global_tag_vec;
      auto emit_text = [&](std::string_view s) {
        const auto ids = tok.encode(s);
        global_ids.insert(global_ids.end(), ids.begin(), ids.end());
        global_tag_vec.insert(global_tag_vec.end(), ids.size(), k_text_tag);
      };

      emit_text("<Picture 1>: ");
      const int vis_begin = static_cast<int>(global_ids.size());
      global_ids.push_back(tok.special_id("<|vision_start|>"));
      global_ids.insert(global_ids.end(), static_cast<std::size_t>(vision_tokens), tok.special_id("<|image_pad|>"));
      global_ids.push_back(tok.special_id("<|vision_end|>"));
      global_tag_vec.insert(global_tag_vec.end(), static_cast<std::size_t>(vision_tokens + 2), k_video_tag);
      const int vis_end = static_cast<int>(global_ids.size());

      if (has_ref_audio) emit_text("<Audio 1>: ");
      emit_text(manifest.global_prompt);

      text_encoder::Picture pic{ref_rgb.data(), height, width, {}, 1};
      text_encoder::Grid grid{gh * tcfg.spatial_merge, gw * tcfg.spatial_merge};
      std::pair<int, int> span{vis_begin + 1, vis_end - 1};
      const int g_rows = static_cast<int>(global_ids.size());
      std::vector<float> g_pos(std::size_t(3) * g_rows, 0.0f);
      auto pos_at = [&](int axis, int r) -> float& { return g_pos[std::size_t(axis) * g_rows + r]; };
      for (int r = 0; r < span.first; ++r) pos_at(0, r) = pos_at(1, r) = pos_at(2, r) = float(r);
      const float p0 = float(span.first);
      for (int r = 0; r < gh; ++r) {
        for (int c = 0; c < gw; ++c) {
          const int idx = span.first + r * gw + c;
          pos_at(0, idx) = p0;
          pos_at(1, idx) = p0 + float(r);
          pos_at(2, idx) = p0 + float(c);
        }
      }
      const float p_after = p0 + float(std::max({1, gh, gw}));
      for (int r = span.second; r < g_rows; ++r) {
        const float p = p_after + float(r - span.second);
        pos_at(0, r) = pos_at(1, r) = pos_at(2, r) = p;
      }
      text_encoder::TokenBatch gbatch;
      gbatch.ids = global_ids;
      gbatch.positions = g_pos;
      gbatch.pictures = std::span<const text_encoder::Picture>(&pic, 1);
      gbatch.grids = std::span<const text_encoder::Grid>(&grid, 1);
      gbatch.vision_spans = std::span<const std::pair<int, int>>(&span, 1);
      gbatch.apply_final_norm = false;
      gbatch.layer_limit = 50;

      text_embeds.push_back(text_encoder::encode(*enc, gbatch, stream));
      text_tags.push_back(std::move(global_tag_vec));

      for (const MotionSegment& seg : manifest.segments) {
        const std::vector<std::int32_t> seg_ids = tok.encode(seg.prompt);
        text_encoder::TokenBatch pbatch;
        pbatch.ids = seg_ids;
        pbatch.apply_final_norm = false;
        pbatch.layer_limit = 50;
        text_embeds.push_back(text_encoder::encode(*enc, pbatch, stream));
        text_tags.emplace_back(seg_ids.size(), k_text_tag);
      }
      text_encoder::release_vram(*enc);
    }

    std::vector<float> ref_video_rows;
    {
      auto vae_enc = vae::Encoder::load(vae_path_);
      const std::size_t sc_bytes = vae_enc->scratch_bytes(1, height, width);
      Arena sc;
      sc.resize(sc_bytes);
      const std::vector<float> ref_lat =
          vae_enc->encode(ref_rgb.data(), 1, height, width, sc.at(0), sc.capacity(), stream);
      patchify_video_latent(ref_lat, 1, lh, lw, ref_video_rows);
    }

    std::vector<float> ref_audio_rows;
    int num_ref_audio_latents = 0;
    std::unique_ptr<audio_vae::HostModel> audio_enc_model;
    std::unique_ptr<CausalAudioEncoder> causal_audio_enc;
    std::vector<float> driving_pcm;

    if (has_ref_audio || manifest.task == TaskKind::refa2v) {
      audio_enc_model = audio_vae::HostModel::load(audio_vae_path_);
    }
    if (has_ref_audio) {
      const audio_vae::Wave wave = audio_vae::resample(ref_audio_pcm, ref_audio_samples,
                                                       ref_audio_channels > 0 ? ref_audio_channels : 2,
                                                       ref_audio_rate > 0 ? ref_audio_rate : audio_vae::k_sample_rate);
      const audio_vae::Crop crop = audio_vae::reference_crop(wave.count);
      if (crop.steps > 0) {
        Arena sc;
        sc.resize(audio_vae::scratch_bytes(*audio_enc_model, crop.steps));
        const std::vector<float> lat = audio_vae::encode(*audio_enc_model, wave, crop, sc.at(0), stream);
        num_ref_audio_latents = crop.steps;
        ref_audio_rows.resize(lat.size());
        pack_audio_latents(lat, num_ref_audio_latents, k_audio_latent_channels, ref_audio_rows);
      }
    }
    if (manifest.task == TaskKind::refa2v) {
      const bool from_in = in.audio && in.audio_samples > 0;
      const float* drive_pcm = from_in ? in.audio : (use_opt_audio ? opt_audio.samples.data() : nullptr);
      const int drive_samples = from_in ? in.audio_samples : (use_opt_audio ? opt_audio.count : 0);
      const int drive_channels = from_in ? (in.audio_channels > 0 ? in.audio_channels : 2) : 2;
      const int drive_rate = from_in ? (in.audio_rate > 0 ? in.audio_rate : audio_vae::k_sample_rate)
                                     : (use_opt_audio && opt_audio.rate > 0 ? opt_audio.rate : audio_vae::k_sample_rate);
      if (!drive_pcm || drive_samples <= 0) {
        throw parse::ValidationError("realita: RefA2V task requires driving audio input");
      }
      const audio_vae::Wave wave = audio_vae::resample(drive_pcm, drive_samples, drive_channels, drive_rate);
      driving_pcm = wave.samples;
      causal_audio_enc = std::make_unique<CausalAudioEncoder>(
          driving_pcm, wave.count, audio_vae::k_sample_rate, audio_vae::k_step_samples, k_audio_latent_channels,
          [&](std::span<const float> win_pcm, int win_samples) -> std::vector<float> {
            audio_vae::Wave sub{win_samples, std::vector<float>(win_pcm.begin(), win_pcm.end())};
            audio_vae::Crop crop{0, win_samples / audio_vae::k_step_samples};
            Arena sc;
            sc.resize(audio_vae::scratch_bytes(*audio_enc_model, crop.steps));
            return audio_vae::encode(*audio_enc_model, sub, crop, sc.at(0), stream);
          });
    }
    const double encode_ms = engine::elapsed_ms(t_enc0);

    const auto t_sample0 = std::chrono::steady_clock::now();
    StreamingPlanInput pin;
    pin.text_token_tags = text_tags;
    pin.references = {{lh, lw, 1}};
    pin.num_reference_audio_latents = num_ref_audio_latents;
    pin.num_latent_frames = num_latent_frames;
    pin.latent_height = lh;
    pin.latent_width = lw;
    pin.num_audio_latents = num_audio_latents;
    pin.policy = opts_.policy;
    for (const MotionSegment& seg : manifest.segments) pin.segment_starts.push_back(seg.start_chunk);

    const StreamingPlan plan = StreamingPlan::build(pin);
    const KvDtype kv_dtype = profile_.facts.has_fp8 ? KvDtype::fp8_e4m3 : KvDtype::bf16;
    KVCache cache(plan, dit_->num_blocks(), k_num_heads, k_head_dim, device_, kv_dtype);
    RenoiseScheduler sched(opts_.video_shift, opts_.audio_shift);
    sched.set_timesteps(opts_.steps);

    std::mt19937_64 rng(in.seed != 0 ? in.seed : 42ULL);
    {
      const std::vector<float> ref_noise = sample_gaussian(ref_video_rows.size(), rng);
      for (std::size_t i = 0; i < ref_video_rows.size(); ++i) {
        ref_video_rows[i] = k_ref_noise_aug * ref_video_rows[i] + (1.0f - k_ref_noise_aug) * ref_noise[i];
      }
    }

    auto upload_bf16 = [&](const std::vector<__nv_bfloat16>& h) {
      Arena d;
      d.resize(h.size() * sizeof(__nv_bfloat16));
      CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
      return d;
    };
    auto upload_f32 = [&](const std::vector<float>& h) {
      Arena d;
      if (!h.empty()) {
        d.resize(h.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpyAsync(d.at(0), h.data(), d.capacity(), cudaMemcpyHostToDevice, stream));
      }
      return d;
    };

    Arena d_global_txt = upload_bf16(text_embeds[0]);
    Arena d_ref_vid = upload_f32(ref_video_rows);
    Arena d_ref_aud = upload_f32(ref_audio_rows);

    dit_->forward_condition(cache, plan.global_layout(), k_global_key, {},
                            reinterpret_cast<const __nv_bfloat16*>(d_global_txt.at(0)), nullptr, nullptr, stream);
    dit_->forward_condition(cache, plan.reference_layout(), k_reference_key, std::vector<CacheKey>{k_global_key},
                            nullptr, reinterpret_cast<const float*>(d_ref_vid.at(0)),
                            d_ref_aud.capacity() ? reinterpret_cast<const float*>(d_ref_aud.at(0)) : nullptr, stream);
    cache.finalize_condition();

    std::vector<std::vector<float>> chunk_video_latents;
    std::vector<std::vector<float>> chunk_audio_latents;
    chunk_video_latents.reserve(static_cast<std::size_t>(plan.num_chunks()));
    chunk_audio_latents.reserve(static_cast<std::size_t>(plan.num_chunks()));

    int active_segment = -1;
    const bool use_clean_audio = (manifest.task == TaskKind::refa2v);

    for (int c = 0; c < plan.num_chunks(); ++c) {
      const int seg = plan.segment_index(c);
      if (seg != active_segment) {
        Arena d_prompt = upload_bf16(text_embeds[static_cast<std::size_t>(seg + 1)]);
        dit_->forward_condition(cache, plan.prompt_layout(seg), prompt_key(seg), plan.fixed_keys(),
                                reinterpret_cast<const __nv_bfloat16*>(d_prompt.at(0)), nullptr, nullptr, stream);
        active_segment = seg;
      }

      const auto [v_slice, a_slice] = plan.chunk_slices(c);
      const std::size_t v_elems = std::size_t(v_slice.count()) * k_video_in;
      const std::size_t a_elems = std::size_t(k_audio_channels) * a_slice.count() * k_audio_in;
      std::vector<float> video_state = sample_gaussian(v_elems, rng);
      std::vector<float> audio_state =
          causal_audio_enc ? causal_audio_enc->encode_until(a_slice.stop) : sample_gaussian(a_elems, rng);
      const std::vector<float> locked_audio = use_clean_audio ? audio_state : std::vector<float>{};

      Arena d_vid, d_aud;
      d_vid.resize(v_elems * sizeof(float));
      d_aud.resize(a_elems * sizeof(float));

      for (int s = 0; s < opts_.steps; ++s) {
        engine::emit_progress(fn, ctx, TELA_STAGE_SAMPLE_START, c * opts_.steps + s + 1, plan.num_chunks() * opts_.steps,
                              0, dit_->num_blocks(), width, height, num_frames);
        SigmaPair sigma = sched.sigma_at(s);
        SigmaPair next_sigma = sched.sigma_at(s + 1);
        if (use_clean_audio) {
          sigma.audio = 0.0f;
          next_sigma.audio = 0.0f;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_vid.at(0), video_state.data(), d_vid.capacity(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_aud.at(0), audio_state.data(), d_aud.capacity(), cudaMemcpyHostToDevice, stream));
        const ChunkVelocity vel =
            dit_->forward_chunk(cache, plan, c, reinterpret_cast<const float*>(d_vid.at(0)),
                                reinterpret_cast<const float*>(d_aud.at(0)), sigma.video, sigma.audio, false, stream);
        const std::vector<float> n_vid = sample_gaussian(v_elems, rng);
        const std::vector<float> n_aud = sample_gaussian(a_elems, rng);
        RenoiseScheduler::step_and_renoise_f32(video_state, vel.video, n_vid, sigma.video, next_sigma.video,
                                               video_state);
        if (use_clean_audio) {
          audio_state = locked_audio;
        } else {
          RenoiseScheduler::step_and_renoise_f32(audio_state, vel.audio, n_aud, sigma.audio, next_sigma.audio,
                                                 audio_state);
        }
      }

      CUDA_CHECK(cudaMemcpyAsync(d_vid.at(0), video_state.data(), d_vid.capacity(), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_aud.at(0), audio_state.data(), d_aud.capacity(), cudaMemcpyHostToDevice, stream));
      (void)dit_->forward_chunk(cache, plan, c, reinterpret_cast<const float*>(d_vid.at(0)),
                                reinterpret_cast<const float*>(d_aud.at(0)), 0.0f, 0.0f, true, stream);
      cache.finish_chunk(c, stream);

      chunk_video_latents.push_back(std::move(video_state));
      chunk_audio_latents.push_back(std::move(audio_state));
    }
    const double sample_ms = engine::elapsed_ms(t_sample0);

    const auto t_dec0 = std::chrono::steady_clock::now();
    engine::emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 0, 1, 0, 0, width, height, num_frames);

    engine::RenderResult result;
    result.width = width;
    result.height = height;
    result.fps = float(k_fps);
    result.audio_rate = audio_vae::k_sample_rate;

    {
      auto vae_dec = vae::Decoder::load(vae_path_);
      Arena sc;
      sc.resize(vae_dec->scratch_bytes(k_video_window_latents, lh, lw));
      StreamingVideoDecoder vdec(
          num_latent_frames, lh, lw, num_frames,
          [&](std::span<const float> lat_7f, int cur_lh, int cur_lw) -> std::vector<float> {
            std::vector<float> frames_f32;
            (void)vae_dec->decode(lat_7f.data(), k_video_window_latents, cur_lh, cur_lw, sc.at(0), sc.capacity(),
                                  stream, &frames_f32);
            return frames_f32;
          });
      for (const auto& chunk : chunk_video_latents) {
        for (const VideoFrameChunk& f : vdec.push(chunk)) {
          result.frames.insert(result.frames.end(), f.rgb.begin(), f.rgb.end());
          result.frame_count += f.num_frames;
        }
      }
      const VideoFrameChunk tail = vdec.finish();
      result.frames.insert(result.frames.end(), tail.rgb.begin(), tail.rgb.end());
      result.frame_count += tail.num_frames;
    }

    {
      auto aud_dec_model = audio_vae::DecoderHostModel::load(audio_vae_path_);
      const int ctx_lat = audio_decoder_context_latents(*aud_dec_model);
      StreamingAudioDecoder adec(
          num_audio_latents, ctx_lat, audio_vae::k_step_samples, k_audio_latent_channels,
          [&](std::span<const float> lat_2ct, int steps) -> std::vector<float> {
            Arena sc;
            sc.resize(audio_vae::decode_scratch_bytes(*aud_dec_model, steps));
            return audio_vae::decode(*aud_dec_model, lat_2ct.data(), steps, sc.at(0), stream);
          });
      std::vector<float> left_pcm;
      std::vector<float> right_pcm;
      auto append_pcm = [&](const AudioPcmChunk& ch) {
        left_pcm.insert(left_pcm.end(), ch.stereo_pcm.begin(), ch.stereo_pcm.begin() + ch.num_samples);
        right_pcm.insert(right_pcm.end(), ch.stereo_pcm.begin() + ch.num_samples, ch.stereo_pcm.end());
      };
      for (const auto& chunk : chunk_audio_latents) {
        for (const AudioPcmChunk& ac : adec.push(chunk)) append_pcm(ac);
      }
      append_pcm(adec.finish());
      result.audio.resize(left_pcm.size() * 2);
      for (std::size_t i = 0; i < left_pcm.size(); ++i) {
        result.audio[i * 2 + 0] = left_pcm[i];
        result.audio[i * 2 + 1] = right_pcm[i];
      }
    }

    result.encode_ms = encode_ms;
    result.sample_ms = sample_ms;
    result.decode_ms = engine::elapsed_ms(t_dec0);
    (void)t_start;
    return result;
  }

  void free_vram(cudaStream_t) override {
    if (dit_) dit_->release_vram();
  }
  void release_vram(cudaStream_t) noexcept override {
    if (dit_) dit_->release_vram();
  }

 private:
  engine::ModelSpec spec_{};
  Options opts_{};
  gpu::Profile profile_{};
  fs::path checkpoint_;
  fs::path vae_path_;
  fs::path audio_vae_path_;
  fs::path text_encoder_path_;
  fs::path tokenizer_path_;
  std::unique_ptr<StreamingDit> dit_;
  std::string quant_ = "bf16";
  int device_ = -1;
  bool configured_ = false;
};

std::unique_ptr<engine::Pipeline> make() {
  return std::make_unique<StreamPipeline>();
}

}

engine::Family family() {
  return {
      .name = "realita",
      .probe = probe_model_spec,
      .options = option_defs,
      .validate = validate,
      .find_default_ckpt = nullptr,
      .create = make,
      .quantize = quantize_checkpoint,
      .resolve_alias = nullptr,
  };
}

}
