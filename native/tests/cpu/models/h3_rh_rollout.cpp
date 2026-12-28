#include "common/test_support.h"
#include "models/common/sampler.h"
#include "models/h3/rh_rollout.h"
#include "models/h3/pipeline/internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace tela;

namespace {

bool approx(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

std::vector<float> reference_limiter(const std::vector<float>& stereo, float target, int window) {
  const int n = int(stereo.size() / 2);
  const int half = window / 2;
  std::vector<float> req(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const float env = std::max(std::fabs(stereo[std::size_t(2 * i)]), std::fabs(stereo[std::size_t(2 * i + 1)]));
    req[std::size_t(i)] = std::min(target / std::max(env, 1e-9f), 1.f);
  }
  std::vector<float> hold(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    float m = 1e30f;
    for (int j = std::max(0, i - half); j <= std::min(n - 1, i + half); ++j) m = std::min(m, req[std::size_t(j)]);
    hold[std::size_t(i)] = m;
  }
  std::vector<float> out(static_cast<std::size_t>(2 * n));
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
    int count = 0;
    for (int j = std::max(0, i - half); j <= std::min(n - 1, i + half); ++j) acc += hold[std::size_t(j)], ++count;
    const float gain = float(acc / double(count));
    out[std::size_t(2 * i)] = stereo[std::size_t(2 * i)] * gain;
    out[std::size_t(2 * i + 1)] = stereo[std::size_t(2 * i + 1)] * gain;
  }
  return out;
}

}  // namespace

int main() {
  return check::run("h3_rh_rollout", [] {
    // Window geometry (omni_ref.h3_window_spec).
    {
      const model::RhWindowSpec w0 = model::rh_window_spec(37);
      check::require(w0.total_frames == 124 && w0.emit_frames == 102 && w0.w0_emit_frames == 119 &&
                         w0.audio_frames == 207,
                     "rh_window_spec(37): total=124 emit=102 w0=119 audio=207");
      const model::RhWindowSpec w1 = model::rh_window_spec(42);
      check::require(w1.total_frames == 141 && w1.emit_frames == 119 && w1.w0_emit_frames == 136 &&
                         w1.audio_frames == 235,
                     "rh_window_spec(42): total=141 emit=119 w0=136 audio=235");
      check::require(w1.w0_emit_frames == w1.total_frames - 5 && w0.w0_emit_frames == w0.total_frames - 5,
                     "w0 emits total - 5 frames");
      bool threw = false;
      try {
        (void)model::rh_window_spec(38);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      check::require(threw, "rh_window_spec rejects (T - 2) % 5 != 0");
    }
    // RRH shifted knots: video-shifted RH KNOTS tables, and shift_sigma maps them onto the audio schedule.
    {
      struct Case {
        int steps;
        std::vector<double> base;
      };
      const Case cases[] = {{4, {1.0, 0.5, 0.15, 0.05, 0.0}},
                            {6, {1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0}},
                            {8, {1.0, 0.85, 0.7, 0.5, 0.35, 0.2, 0.1, 0.04, 0.0}}};
      for (const Case& c : cases) {
        const std::vector<float> v = model::rh_shifted_knots(c.steps, 12.f);
        const std::vector<float> a = model::rh_shifted_knots(c.steps, 3.f);
        check::require(int(v.size()) == c.steps + 1 && v.back() == 0.f, "shifted knots length steps + 1 and 0 tail");
        for (int i = 0; i < c.steps; ++i) {
          const double k = c.base[std::size_t(i)];
          const double ev = 12.0 * k / (1.0 + 11.0 * k);
          const double ea = 3.0 * k / (1.0 + 2.0 * k);
          check::require(approx(v[std::size_t(i)], float(ev)) && approx(a[std::size_t(i)], float(ea)),
                         "rh_shifted_knots matches shifted_sigmas(shift, KNOTS_*)");
          if (k > 0.0 && k < 1.0)
            check::require(v[std::size_t(i)] > a[std::size_t(i)],
                           "video-shifted sigma is above the audio-shifted sigma for the same base knot");
          if (i > 0 && c.base[std::size_t(i)] > 0.0) {
            const float mapped = model::shift_sigma(v[std::size_t(i)], 12.f, 3.f);
            check::require(approx(mapped, a[std::size_t(i)], 1e-4f),
                           "shift_sigma(video-shifted knot, 12, 3) equals the audio-shifted knot");
          }
        }
      }
      bool threw = false;
      try {
        (void)model::rh_shifted_knots(5, 12.f);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      check::require(threw, "rh_shifted_knots rejects unsupported step counts");
    }
    // Mild-step tables (TWO_PASS_TIERS and the one-pass 4-step default).
    {
      const model::RhMildPlan one = model::rh_mild_plan(false, 4, 0);
      check::require(one.stage1 == std::vector<std::uint8_t>({0, 1, 1, 0}) && one.stage2.empty(),
                     "one-pass 4-step mild = {0,1,1,0}");
      const model::RhMildPlan t22 = model::rh_mild_plan(true, 2, 2);
      check::require(t22.stage1 == std::vector<std::uint8_t>({0, 1}) &&
                         t22.stage2 == std::vector<std::uint8_t>({1, 0}),
                     "2+2 mild = p1{0,1} p2{1,0}");
      const model::RhMildPlan t33 = model::rh_mild_plan(true, 3, 3);
      check::require(t33.stage1 == std::vector<std::uint8_t>({0, 1, 1}) &&
                         t33.stage2 == std::vector<std::uint8_t>({1, 0, 0}),
                     "3+3 mild = p1{0,1,1} p2{1,0,0}");
      const model::RhMildPlan t44 = model::rh_mild_plan(true, 4, 4);
      check::require(t44.stage1 == std::vector<std::uint8_t>({0, 1, 1, 1}) &&
                         t44.stage2 == std::vector<std::uint8_t>({1, 1, 0, 0}),
                     "4+4 mild = p1{0,1,1,1} p2{1,1,0,0}");
    }
    // History extraction: tail frames per channel / per lane, audio unscaled into RH space.
    {
      std::vector<float> video(2 * 10);
      for (int c = 0; c < 2; ++c)
        for (int t = 0; t < 10; ++t) video[std::size_t(c * 10 + t)] = float(c * 100 + t);
      const std::vector<float> hv = model::rh_extract_history_video(video, 2, 10, 1, 1, 3);
      check::require(hv == std::vector<float>({7.f, 8.f, 9.f, 107.f, 108.f, 109.f}),
                     "history video keeps the last frames per channel");
      check::require(model::rh_extract_history_video(video, 2, 10, 1, 1, 11).empty(), "history video rejects frames > t");

      std::vector<float> audio(2 * 5);
      for (int lane = 0; lane < 2; ++lane)
        for (int f = 0; f < 5; ++f) audio[std::size_t(lane * 5 + f)] = float((lane + 1) * 10 + f) * 4.f;
      const std::vector<float> ha = model::rh_extract_history_audio(audio, 5, 4.f, 2);
      check::require(ha == std::vector<float>({13.f, 14.f, 23.f, 24.f}),
                     "history audio keeps the last frames per lane divided by audio_scale");
      check::require(model::rh_extract_history_audio(audio, 0, 4.f, 2).empty(), "history audio rejects audio_t = 0");
    }
    // Bilinear resize with align_corners=False.
    {
      std::vector<float> src(2 * 2 * 2 * 2);
      for (int i = 0; i < 4; ++i) {
        src[std::size_t(i * 4 + 0)] = 0.f;
        src[std::size_t(i * 4 + 1)] = 10.f;
        src[std::size_t(i * 4 + 2)] = 20.f;
        src[std::size_t(i * 4 + 3)] = 30.f;
      }
      const std::vector<float> dst = model::rh_resize_history_video(src, 2, 2, 2, 2, 1, 1);
      check::require(dst.size() == 4 && approx(dst[0], 15.f) && approx(dst[3], 15.f),
                     "2x2 -> 1x1 bilinear averages the corners");
      const std::vector<float> same = model::rh_resize_history_video(src, 2, 2, 2, 2, 2, 2);
      check::require(same == src, "same-size resize is the identity");
    }
    // 5-frame seam cross-fade (prev weights 1.0, 0.8, ..., curr weights 0.0, 0.2, ...).
    {
      std::vector<float> prev(5 * 3, 100.f);
      std::vector<std::uint8_t> cur(5 * 3, 0);
      for (int f = 0; f < 5; ++f)
        for (int i = 0; i < 3; ++i) cur[std::size_t(f * 3 + i)] = std::uint8_t(f * 10);
      model::rh_tail_blend(cur.data(), prev.data(), 5, 3);
      for (int f = 0; f < 5; ++f) {
        const double w_prev = 1.0 - 0.2 * f, w_curr = 0.2 * f;
        const int expect = int(std::nearbyint(100.0 * w_prev + double(f * 10) * w_curr));
        check::require(int(cur[std::size_t(f * 3)]) == expect, "tail blend weights ramp from prev to curr");
      }
    }
    // Lookahead limiter matches the brute-force reference and caps a hot signal.
    {
      std::vector<float> wave(2 * 300);
      for (int i = 0; i < 300; ++i) {
        const float env = (i % 37 == 0) ? 2.5f : ((i > 120 && i < 180) ? 0.2f : 1.1f);
        wave[std::size_t(2 * i)] = env * ((i % 3) - 1);
        wave[std::size_t(2 * i + 1)] = -env;
      }
      for (int window : {3, 5, 17, 1023}) {
        const std::vector<float> got = model::rh_lookahead_limiter(wave, 0.891f, window);
        const std::vector<float> ref = reference_limiter(wave, 0.891f, window);
        check::require(got.size() == ref.size(), "limiter preserves size");
        for (std::size_t i = 0; i < got.size(); ++i)
          check::require(approx(got[i], ref[std::size_t(i)], 1e-4f), "limiter matches the centered min/hold reference");
      }
      std::vector<float> constant(2 * 256);
      for (int i = 0; i < 256; ++i) constant[std::size_t(2 * i)] = 2.f, constant[std::size_t(2 * i + 1)] = -1.5f;
      const std::vector<float> limited = model::rh_lookahead_limiter(constant, 0.891f, 1023);
      check::require(approx(limited[std::size_t(2 * 100)], 0.891f, 1e-4f) && approx(limited[std::size_t(2 * 100 + 1)], -0.66825f, 1e-4f),
                     "constant hot signal is scaled to the target envelope");
    }
    // Window audio slicing offsets.
    {
      const model::RhAudioSlice s0 = model::rh_audio_slice(0, 119, 0, 200000, 24, 32000);
      check::require(s0.offset == 0 && s0.count == 158667, "w0 slice starts at 0 with round(119/24*32000) samples");
      const model::RhAudioSlice s1 = model::rh_audio_slice(119, 119, 17, 200000, 24, 32000);
      check::require(s1.offset == 22667 && s1.count == 158666, "continuation slice offsets by the decode-cut region");
    }
    // apply_rh_history: partial masks, clean history rows, RH history payload.
    {
      model::Request r;
      r.video_t = 37, r.video_h = 2, r.video_w = 2;
      r.audio_t = 40;
      r.audio_scale = 4.f;
      r.shift_video = 12.f, r.shift_audio = 3.f;
      const int channels = model::latent_channels, lanes = model::audio_in * model::audio_streams;
      r.clean_video.assign(std::size_t(channels) * 37 * 4, 3.5f);
      r.clean_audio.assign(std::size_t(lanes) * 40, 7.f);
      r.diff_diffusion = true;
      model::RhHistory hist{};
      hist.video.resize(std::size_t(channels) * 7 * 4);
      for (std::size_t i = 0; i < hist.video.size(); ++i) hist.video[i] = float(i % 97) * 0.25f;
      hist.audio.resize(std::size_t(lanes) * 37);
      for (std::size_t i = 0; i < hist.audio.size(); ++i) hist.audio[i] = float(i % 53) * 0.125f;
      const std::vector<std::uint8_t> mild = {0, 1, 1, 0};
      models::h3::apply_rh_history(r, models::h3::RhStageHistory{hist.video, hist.audio}, mild, 1234);

      check::require(r.rh_history.active && r.rh_history.video_frames == 7 && r.rh_history.audio_frames == 37 &&
                         r.rh_history.seed == 1234 && r.rh_history.mild_steps == mild && !r.rh_history.video.empty() &&
                         !r.rh_history.audio.empty() && r.rh_history.mild_for_step(1) && !r.rh_history.mild_for_step(0) &&
                         !r.rh_history.mild_for_step(4),
                     "apply_rh_history populates the RH history payload");
      check::require(!r.diff_diffusion, "apply_rh_history disables diff-diffusion masking");
      check::require(r.mask_video.size() == r.clean_video.size() && r.mask_audio.size() == r.clean_audio.size(),
                     "history masks cover the full latent state");
      const std::size_t hw = 4;
      for (int c = 0; c < channels; ++c) {
        for (int t = 0; t < 37; ++t) {
          const std::size_t off = (std::size_t(c) * 37 + std::size_t(t)) * hw;
          for (std::size_t i = 0; i < hw; ++i) {
            if (t < 7) {
              check::require(r.mask_video[off + i] == 0.f, "video history frames are masked out");
              check::require(r.clean_video[off + i] == hist.video[(std::size_t(c) * 7 + std::size_t(t)) * hw + i],
                             "video history frames copy the compact history into clean_video");
            } else {
              check::require(r.mask_video[off + i] == 1.f && r.clean_video[off + i] == 3.5f,
                             "non-history video frames keep their mask and clean values");
            }
          }
        }
      }
      for (int lane = 0; lane < lanes; ++lane) {
        for (int f = 0; f < 40; ++f) {
          const std::size_t i = std::size_t(lane) * 40 + std::size_t(f);
          if (f < 37) {
            check::require(r.mask_audio[i] == 0.f, "audio history frames are masked out");
            check::require(approx(r.clean_audio[i], hist.audio[std::size_t(lane) * 37 + std::size_t(f)] * 4.f),
                           "audio history clean rows are scaled by audio_scale");
          } else {
            check::require(r.mask_audio[i] == 1.f && r.clean_audio[i] == 7.f,
                           "non-history audio frames keep their mask and clean values");
          }
        }
      }
      // Shape mismatches are rejected.
      const std::vector<std::uint8_t> empty_mild;
      bool threw = false;
      try {
        models::h3::apply_rh_history(r, models::h3::RhStageHistory{{1.f}, hist.audio}, empty_mild, 1);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      check::require(threw, "apply_rh_history rejects a wrong video history shape");
    }
  });
}
