#include "check.h"

#include "models/realita/kv_cache.h"
#include "models/realita/scheduler.h"
#include "models/realita/streaming_plan.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

using check::require;
using namespace tela::models::realita;

bool approx(double a, double b, double tol = 1e-6) {
  return std::fabs(a - b) <= tol;
}

template <typename Fn>
void require_throws(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, msg);
}

void test_frame_and_chunk_specs() {
  require(video_latent_num_frames(5) == 2, "5f -> 2 latents");
  require(video_latent_num_frames(22) == 7, "22f -> 7 latents");
  require(video_latent_num_frames(175) == 52, "175f (10 chunks) -> 52 latents");
  require_throws([] { (void)video_latent_num_frames(24); }, "24f is not 17*n+5");
  require_throws([] { (void)video_latent_num_frames(4); }, "4f < 5");

  require(audio_latent_num_frames(24) == 40, "24f @ 24fps = 40 audio latents");
  require(audio_latent_num_frames(175) == 292, "175f -> 292 audio latents");

  const std::vector<double> tgrid = temporal_position_grid(7, 0.0);
  require(tgrid.size() == 7, "tgrid len");
  require(approx(tgrid[0], 0.0), "t0");
  require(approx(tgrid[1], 5.0 / 3.0), "t1 = 5/3");
  require(approx(tgrid[2], 5.0 / 3.0 + 20.0 / 3.0), "t2 = 25/3");
  require(approx(tgrid[5], 85.0 / 3.0), "t5 = 85/3 (chunk boundary)");

  AttentionPolicy pol;
  const auto specs = build_chunk_specs(52, 292, pol);
  require(specs.size() == 11, "52 latents -> 11 chunks (10*5 + 2)");
  require(specs[0].frame_start == 0 && specs[0].frame_end == 5, "chunk 0 frames");
  require(specs[0].audio_start == 0 && specs[0].audio_end == 29, "chunk 0 audio ceil(85/3)=29");
  require(specs.back().frame_start == 50 && specs.back().frame_end == 52, "last chunk frames");
  require(specs.back().audio_end == 292, "last chunk covers all audio");
}

void test_streaming_plan_and_rope_clamping() {
  const int num_frames = 17 * 15 + 5;
  const int num_lat = video_latent_num_frames(num_frames);
  const int num_aud = audio_latent_num_frames(num_frames);

  StreamingPlanInput in;
  in.text_token_tags = {
      std::vector<int>(16, k_text_tag),
      std::vector<int>(8, k_text_tag),
      std::vector<int>(10, k_text_tag),
      std::vector<int>(6, k_text_tag),
  };
  in.references = {{34, 60, 1}};
  in.num_reference_audio_latents = 12;
  in.num_latent_frames = num_lat;
  in.latent_height = 34;
  in.latent_width = 60;
  in.num_audio_latents = num_aud;
  in.segment_starts = {0, 4, 10};

  const StreamingPlan plan = StreamingPlan::build(in);
  require(plan.num_chunks() == 16, "15*5+2 = 77 latents -> 16 chunks");
  require(plan.rows_per_frame() == 17 * 30, "rows_per_frame = 510");
  require(plan.segment_index(0) == 0 && plan.segment_index(3) == 0, "seg 0");
  require(plan.segment_index(4) == 1 && plan.segment_index(9) == 1, "seg 1");
  require(plan.segment_index(10) == 2 && plan.segment_index(15) == 2, "seg 2");

  require((plan.segment_sink_indices(0) == std::vector<int>{0}), "seg 0 sink = {0}");
  require((plan.segment_sink_indices(1) == std::vector<int>{3}), "seg 1 sink = {3}");
  require((plan.segment_sink_indices(2) == std::vector<int>{9}), "seg 2 sink = {9}");

  const auto clean0 = plan.clean_prefix_keys(0);
  require((clean0 == std::vector<CacheKey>{k_global_key, k_reference_key}), "clean prefix c0");
  const auto noisy0 = plan.noisy_prefix_keys(0);
  require((noisy0 == std::vector<CacheKey>{k_global_key, k_reference_key, prompt_key(0)}), "noisy prefix c0");

  const auto clean4 = plan.clean_prefix_keys(4);
  require((clean4 == std::vector<CacheKey>{k_global_key, k_reference_key, chunk_key(3)}),
          "segment switch clean prefix uses sink chunk 3 only");
  const auto noisy4 = plan.noisy_prefix_keys(4);
  require((noisy4 == std::vector<CacheKey>{k_global_key, k_reference_key, prompt_key(1), chunk_key(3)}),
          "segment switch noisy prefix includes prompt 1 + sink 3");

  const auto clean8 = plan.clean_prefix_keys(8);
  for (const CacheKey& k : clean8) {
    require(k.kind != CacheKeyKind::prompt, "clean prefix must never contain prompt_key");
  }
  require((clean8 == std::vector<CacheKey>{
               k_global_key, k_reference_key, audio_chunk_key(2), chunk_key(3), audio_chunk_key(4),
               audio_chunk_key(5), audio_chunk_key(6), chunk_key(7)}),
          "chunk 8 clean prefix has sink 3 + latest 7 + audio history 2,4,5,6");

  const auto pos_sink_at_12 = plan.chunk_position_ids(9, 12, false);
  const auto pos_c0 = plan.entry_position_ids(chunk_key(0));
  require(approx(pos_sink_at_12.front().t, pos_c0.front().t), "seg 2 sink chunk 9 shifted to media_origin");

  StreamingPlanInput long_in = in;
  long_in.text_token_tags = {std::vector<int>(16, k_text_tag), std::vector<int>(8, k_text_tag)};
  long_in.segment_starts = {0};
  const StreamingPlan single_seg = StreamingPlan::build(long_in);
  const auto pos_c10_at_10 = single_seg.chunk_position_ids(10, 10, false);
  const auto pos_c7_base = single_seg.entry_position_ids(chunk_key(7));
  require(approx(pos_c10_at_10.front().t, pos_c7_base.front().t),
          "chunk 10 clamped to media_rope_max_chunk_offset=7 slot");

  const auto pos_c0_at_10 = single_seg.chunk_position_ids(0, 10, false);
  require(approx(pos_c0_at_10.front().t, pos_c0.front().t), "sink chunk 0 stays anchored at media_origin");

  StreamingPlanInput bad = long_in;
  bad.policy.media_rope_max_chunk_offset = 6;
  require_throws([&] { (void)StreamingPlan::build(bad); }, "max_chunk_offset < max_sinks + audio_latest - 1");
}

void test_scheduler_and_refa2v() {
  RenoiseScheduler sched(5.0f, 3.0f);
  sched.set_timesteps(4);
  require(sched.num_steps() == 4, "4 steps");
  require(approx(sched.sigma_at(0).video, 1.0), "step 0 video sigma=1");
  require(approx(sched.sigma_at(0).audio, 1.0), "step 0 audio sigma=1");
  require(approx(sched.sigma_at(1).video, 5.0 * 0.75 / (1.0 + 4.0 * 0.75)), "step 1 shifted video sigma");
  require(approx(sched.sigma_at(1).audio, 3.0 * 0.75 / (1.0 + 2.0 * 0.75)), "step 1 shifted audio sigma");
  require(approx(sched.sigma_at(4).video, 0.0), "final sigma=0");
  require(approx(sched.sigma_at(4).audio, 0.0), "final audio sigma=0");

  std::vector<float> state = {1.0f, -2.0f, 0.5f};
  std::vector<float> vel = {0.5f, -1.0f, 0.25f};
  std::vector<float> noise = {2.0f, 3.0f, -1.0f};
  std::vector<float> out(3);
  RenoiseScheduler::step_and_renoise_f32(state, vel, noise, 0.8f, 0.5f, out);
  for (std::size_t i = 0; i < 3; ++i) {
    const float clean = state[i] - 0.8f * vel[i];
    const float expected = 0.5f * clean + 0.5f * noise[i];
    require(approx(out[i], expected, 1e-5), "step_and_renoise math");
  }
}

void test_kv_cache_lifecycle() {
  const int num_frames = 17 * 11 + 5;
  StreamingPlanInput in;
  in.text_token_tags = {
      std::vector<int>(12, k_text_tag),
      std::vector<int>(6, k_text_tag),
      std::vector<int>(6, k_text_tag),
  };
  in.references = {{16, 16, 1}};
  in.num_latent_frames = video_latent_num_frames(num_frames);
  in.latent_height = 16;
  in.latent_width = 16;
  in.num_audio_latents = audio_latent_num_frames(num_frames);
  in.segment_starts = {0, 4};

  const StreamingPlan plan = StreamingPlan::build(in);
  KVCache cache(plan, 2, 4, 32, -1);

  cache.prepare(k_global_key, {}, true);
  cache.begin_condition();
  cache.commit_metadata_only(12);
  cache.prepare(k_reference_key, std::vector<CacheKey>{k_global_key}, true);
  cache.commit_metadata_only(64);
  cache.finalize_condition();
  require(cache.contains(k_global_key) && cache.contains(k_reference_key), "fixed conditions retained");

  require_throws([&] {
    const std::vector<CacheKey> dup = {k_global_key, k_global_key};
    cache.prepare(prompt_key(0), dup, true);
  }, "reject duplicate prefix");

  cache.prepare(prompt_key(0), plan.fixed_keys(), true);
  cache.commit_metadata_only(6);
  require(cache.contains(prompt_key(0)), "prompt 0 persisted");

  require_throws([&] {
    const std::vector<CacheKey> bad = {k_global_key, prompt_key(0)};
    cache.prepare(prompt_key(1), bad, true);
  }, "motion prompt cannot attend another motion prompt");

  for (int c = 0; c < plan.num_chunks(); ++c) {
    const int seg = plan.segment_index(c);
    if (c == plan.segment_starts()[static_cast<std::size_t>(seg)] && seg > 0) {
      cache.prepare(prompt_key(seg), plan.fixed_keys(), true);
      cache.commit_metadata_only(6);
      require(!cache.contains(prompt_key(seg - 1)) && cache.contains(prompt_key(seg)), "prompt replaced on switch");
    }

    const auto noisy_prefix = plan.noisy_prefix_keys(c);
    cache.prepare(chunk_key(c), noisy_prefix, false);
    cache.begin_chunk(c);

    const auto clean_prefix = plan.clean_prefix_keys(c);
    cache.prepare(chunk_key(c), clean_prefix, true);
    const RowSpan rows = plan.chunk_row_slice(c);
    cache.commit_metadata_only(rows.count());
    cache.finish_chunk(c);

    if (c == 2) {
      require(cache.contains(chunk_key(0)), "sink 0 kept");
      require(!cache.contains(chunk_key(1)) && cache.contains(audio_chunk_key(1)),
              "chunk 1 demoted to audio_chunk after chunk 2");
      require(cache.slot_rows(audio_chunk_key(1)) == plan.chunk_audio_row_slice(1).count(),
              "demoted audio_chunk row count matches audio slice");
    }
    if (c == 9) {
      require(!cache.contains(audio_chunk_key(1)) && !cache.contains(audio_chunk_key(2)),
              "expired audio chunks evicted");
    }
  }
}

void test_row_timesteps() {
  PackedLayout layout;
  layout.sequence_length = 6;
  layout.video_rows = 3;
  layout.audio_rows = 2;
  layout.text_rows = 1;
  layout.num_condition_video_rows = 1;
  layout.num_condition_audio_rows = 1;
  const RowTimesteps rt = build_row_timesteps(layout, 0.7f, 0.4f, 0.999f, 1.0f);
  require(rt.unique_values.size() == 4, "4 distinct timesteps");
  require(approx(rt.unique_values[rt.inverse_indices[0]], 0.999f), "cond video row 0");
  require(approx(rt.unique_values[rt.inverse_indices[1]], 0.7f), "target video row 1");
  require(approx(rt.unique_values[rt.inverse_indices[3]], 1.0f), "cond audio row 3");
  require(approx(rt.unique_values[rt.inverse_indices[4]], 0.4f), "target audio row 4");
  require(approx(rt.unique_values[rt.inverse_indices[5]], 0.7f), "text row defaults to video_timestep");
}

}

int main() {
  test_frame_and_chunk_specs();
  test_streaming_plan_and_rope_clamping();
  test_scheduler_and_refa2v();
  test_kv_cache_lifecycle();
  test_row_timesteps();
  return 0;
}
