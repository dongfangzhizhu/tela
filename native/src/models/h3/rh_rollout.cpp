#include "models/h3/rh_rollout.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>

namespace tela::model {

RhWindowSpec rh_window_spec(int latent_frames) {
  const int lt = latent_frames;
  if (lt < 17 || (lt - 2) % 5 != 0)
    throw std::invalid_argument("rh_window_spec: invalid latent_frames=" + std::to_string(lt) +
                                "; expected >= 17 with (T - 2) % 5 == 0");
  RhWindowSpec spec;
  spec.latent_frames = lt;
  spec.total_frames = ((lt - 2) / 5) * 17 + 5;
  spec.emit_frames = ((lt - 7) / 5) * 17;
  spec.w0_emit_frames = spec.total_frames - 5;
  spec.audio_frames = int(std::lrint(double(spec.total_frames) / 24.0 * 40.0));
  return spec;
}

std::vector<float> rh_shifted_knots(int steps, float shift) {
  const auto table = [&]() -> const int* {
    static constexpr int k4[] = {1000, 500, 150, 50, 0};
    static constexpr int k6[] = {1000, 750, 500, 250, 100, 40, 0};
    static constexpr int k8[] = {1000, 850, 700, 500, 350, 200, 100, 40, 0};
    switch (steps) {
      case 4: return k4;
      case 6: return k6;
      case 8: return k8;
      default: return nullptr;
    }
  }();
  if (table == nullptr) throw std::invalid_argument("rh_shifted_knots: steps must be 4, 6 or 8");
  if (!(shift > 0.f) || !std::isfinite(shift)) throw std::invalid_argument("rh_shifted_knots: shift must be positive");
  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const double k = double(table[i]) / 1000.0;
    out.push_back(shift == 1.f ? float(k) : float(double(shift) * k / (1.0 + (double(shift) - 1.0) * k)));
  }
  out.push_back(0.f);
  return out;
}

RhMildPlan rh_mild_plan(bool two_stage, int stage1_steps, int stage2_steps) {
  RhMildPlan out;
  out.two_stage = two_stage;
  const int n1 = std::max(1, stage1_steps);
  out.stage1.assign(std::size_t(n1), 0);
  if (!two_stage) {
    if (n1 == 4) {
      out.stage1[1] = 1;
      out.stage1[2] = 1;
    } else {
      for (int i = 1; i <= n1 - 2; ++i) out.stage1[std::size_t(i)] = 1;
    }
    return out;
  }
  const int n2 = std::max(1, stage2_steps);
  out.stage2.assign(std::size_t(n2), 0);
  if (n1 == 2 && n2 == 2) {
    out.stage1[1] = 1;
    out.stage2[0] = 1;
  } else if (n1 == 3 && n2 == 3) {
    out.stage1[1] = out.stage1[2] = 1;
    out.stage2[0] = 1;
  } else if (n1 == 4 && n2 == 4) {
    out.stage1[1] = out.stage1[2] = out.stage1[3] = 1;
    out.stage2[0] = out.stage2[1] = 1;
  } else {
    for (int i = 1; i <= n1 - 2; ++i) out.stage1[std::size_t(i)] = 1;
    for (int i = 0; i <= n2 - 2; ++i) out.stage2[std::size_t(i)] = 1;
  }
  return out;
}

std::vector<float> rh_extract_history_audio(std::span<const float> audio_state, int audio_t, float audio_scale,
                                            int frames) {
  if (audio_t <= 0 || frames <= 0 || frames > audio_t) return {};
  const int lanes = int(audio_state.size() / std::size_t(audio_t));
  const float inv = (audio_scale != 1.f && audio_scale != 0.f) ? 1.f / audio_scale : 1.f;
  std::vector<float> out(std::size_t(lanes) * std::size_t(frames));
  for (int lane = 0; lane < lanes; ++lane) {
    const float* src = audio_state.data() + std::size_t(lane) * std::size_t(audio_t) + std::size_t(audio_t - frames);
    float* dst = out.data() + std::size_t(lane) * std::size_t(frames);
    for (int f = 0; f < frames; ++f) dst[f] = src[f] * inv;
  }
  return out;
}

std::vector<float> rh_extract_history_video(std::span<const float> video, int channels, int t, int h, int w,
                                            int frames) {
  const std::size_t expect = std::size_t(channels) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  if (t <= 0 || frames <= 0 || frames > t || video.size() != expect) return {};
  const std::size_t hw = std::size_t(h) * std::size_t(w);
  std::vector<float> out(std::size_t(channels) * std::size_t(frames) * hw);
  for (int c = 0; c < channels; ++c)
    for (int f = 0; f < frames; ++f) {
      const float* src = video.data() + (std::size_t(c) * std::size_t(t) + std::size_t(t - frames + f)) * hw;
      std::memcpy(out.data() + (std::size_t(c) * std::size_t(frames) + std::size_t(f)) * hw, src,
                  hw * sizeof(float));
    }
  return out;
}

std::vector<float> rh_resize_history_video(std::span<const float> src, int channels, int frames, int src_h, int src_w,
                                           int dst_h, int dst_w) {
  const std::size_t expect =
      std::size_t(channels) * std::size_t(frames) * std::size_t(src_h) * std::size_t(src_w);
  if (src.size() != expect || dst_h <= 0 || dst_w <= 0) return {};
  if (src_h == dst_h && src_w == dst_w) return std::vector<float>(src.begin(), src.end());
  std::vector<int> y0(static_cast<std::size_t>(dst_h)), y1(static_cast<std::size_t>(dst_h));
  std::vector<float> wy(static_cast<std::size_t>(dst_h));
  std::vector<int> x0(static_cast<std::size_t>(dst_w)), x1(static_cast<std::size_t>(dst_w));
  std::vector<float> wx(static_cast<std::size_t>(dst_w));
  const double sy = double(src_h) / double(dst_h), sx = double(src_w) / double(dst_w);
  for (int y = 0; y < dst_h; ++y) {
    const double r = std::clamp((double(y) + 0.5) * sy - 0.5, 0.0, double(src_h - 1));
    const int base = int(std::floor(r));
    y0[std::size_t(y)] = base;
    y1[std::size_t(y)] = std::min(base + 1, src_h - 1);
    wy[std::size_t(y)] = float(r - double(base));
  }
  for (int x = 0; x < dst_w; ++x) {
    const double r = std::clamp((double(x) + 0.5) * sx - 0.5, 0.0, double(src_w - 1));
    const int base = int(std::floor(r));
    x0[std::size_t(x)] = base;
    x1[std::size_t(x)] = std::min(base + 1, src_w - 1);
    wx[std::size_t(x)] = float(r - double(base));
  }
  const std::size_t shw = std::size_t(src_h) * std::size_t(src_w), dhw = std::size_t(dst_h) * std::size_t(dst_w);
  std::vector<float> out(std::size_t(channels) * std::size_t(frames) * dhw);
  for (int cf = 0; cf < channels * frames; ++cf) {
    const float* in = src.data() + std::size_t(cf) * shw;
    float* o = out.data() + std::size_t(cf) * dhw;
    for (int y = 0; y < dst_h; ++y) {
      const float* r0 = in + std::size_t(y0[std::size_t(y)]) * std::size_t(src_w);
      const float* r1 = in + std::size_t(y1[std::size_t(y)]) * std::size_t(src_w);
      const float fy = wy[std::size_t(y)];
      for (int x = 0; x < dst_w; ++x) {
        const float fx = wx[std::size_t(x)];
        const int xa = x0[std::size_t(x)], xb = x1[std::size_t(x)];
        const float top = r0[xa] + (r0[xb] - r0[xa]) * fx;
        const float bot = r1[xa] + (r1[xb] - r1[xa]) * fx;
        o[std::size_t(y) * std::size_t(dst_w) + std::size_t(x)] = top + (bot - top) * fy;
      }
    }
  }
  return out;
}

void rh_tail_blend(std::uint8_t* cur, const float* prev_tail, int frames, int bytes_per_frame) {
  const int n = std::min(frames, k_rh_tail_frames);
  for (int f = 0; f < n; ++f) {
    const float w_prev = 1.f - 0.2f * float(f), w_curr = 0.2f * float(f);
    const float* prev = prev_tail + std::size_t(f) * std::size_t(bytes_per_frame);
    std::uint8_t* c = cur + std::size_t(f) * std::size_t(bytes_per_frame);
    for (int i = 0; i < bytes_per_frame; ++i) {
      // Both `prev_tail` and `cur` are 0..255 pixel values in RH's `prev_tail_roll`/`seg_rgb` blend.
      const float blended = prev[i] * w_prev + float(c[i]) * w_curr;
      const float rounded = std::nearbyint(blended);
      c[i] = static_cast<std::uint8_t>(std::clamp(rounded, 0.f, 255.f));
    }
  }
}

std::vector<float> rh_lookahead_limiter(std::span<const float> stereo, float target, int window) {
  const std::size_t samples = stereo.size() / 2;
  std::vector<float> out(stereo.begin(), stereo.end());
  if (samples == 0 || window < 1) return out;
  const int half = window / 2;
  std::vector<float> req(samples);
  for (std::size_t s = 0; s < samples; ++s) {
    const float env = std::max(std::fabs(stereo[2 * s]), std::fabs(stereo[2 * s + 1]));
    const float r = target / std::max(env, 1e-9f);
    req[s] = std::min(r, 1.f);
  }
  // Centered sliding minimum over [i - half, i + half] of req (PyTorch max_pool1d on -req, padding = half).
  std::vector<float> hold(samples);
  std::deque<std::size_t> dq;
  std::size_t next = 0;
  const std::size_t n = samples;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t hi = std::min(n - 1, i + std::size_t(half));
    while (next <= hi) {
      while (!dq.empty() && req[dq.back()] >= req[next]) dq.pop_back();
      dq.push_back(next);
      ++next;
    }
    const std::size_t lo = i > std::size_t(half) ? i - std::size_t(half) : 0;
    while (!dq.empty() && dq.front() < lo) dq.pop_front();
    hold[i] = req[dq.front()];
  }
  // Centered box average over the same window with count_include_pad=False.
  std::vector<double> prefix(n + 1, 0.0);
  for (std::size_t i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + double(hold[i]);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t lo = i > std::size_t(half) ? i - std::size_t(half) : 0;
    const std::size_t hi = std::min(n - 1, i + std::size_t(half));
    const float gain = float((prefix[hi + 1] - prefix[lo]) / double(hi - lo + 1));
    out[2 * i] = stereo[2 * i] * gain;
    out[2 * i + 1] = stereo[2 * i + 1] * gain;
  }
  return out;
}

RhAudioSlice rh_audio_slice(int position_frames, int emit_frames, int cut_frames, int available_samples, int fps,
                            int rate) {
  const auto sample_at = [&](int frames) {
    return std::ptrdiff_t(std::llrint(double(frames) * double(rate) / double(fps)));
  };
  const std::ptrdiff_t start = sample_at(position_frames);
  const std::ptrdiff_t end = sample_at(position_frames + emit_frames);
  RhAudioSlice out;
  out.count = std::max<std::ptrdiff_t>(0, end - start);
  out.offset = cut_frames > 0 ? std::max<std::ptrdiff_t>(0, start - sample_at(position_frames - cut_frames)) : 0;
  if (available_samples > 0 && out.offset + out.count > std::ptrdiff_t(available_samples) && out.offset >= std::ptrdiff_t(available_samples)) {
    out.offset = available_samples;
    out.count = 0;
  }
  return out;
}

}  // namespace tela::model
