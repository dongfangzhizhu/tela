#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::model {

// Pure host helpers for RH-H3-Infinite's multi-window rollout (`two_pass.py::render_one_pass_rollout`):
// window geometry, seam sigmas, history extraction/resampling, 5-frame tail cross-fade, lookahead audio limiter and
// window audio slicing. Kept free of GPU/pipeline state so they can be unit-tested on the CPU.

struct RhWindowSpec {
  int latent_frames = 0;
  int audio_frames = 0;
  int total_frames = 0;
  int emit_frames = 0;
  int w0_emit_frames = 0;
};
inline constexpr int k_rh_history_video_frames = 7;
inline constexpr int k_rh_history_audio_frames = 37;
inline constexpr int k_rh_decode_cut = 17;
inline constexpr float k_rh_audio_target = 0.891f;
inline constexpr int k_rh_tail_frames = 5;

RhWindowSpec rh_window_spec(int latent_frames);

// RH `shifted_sigmas(shift, KNOTS_<steps>STEP)`: base knots (per mille) mapped through the flow-matching shift,
// with the trailing 0.  steps must be 4, 6 or 8 (the RH KNOTS_4STEP / KNOTS_6STEP / KNOTS_8STEP tables).
std::vector<float> rh_shifted_knots(int steps, float shift);

struct RhMildPlan {
  bool two_stage = false;
  std::vector<std::uint8_t> stage1;
  std::vector<std::uint8_t> stage2;
};
// RH `TWO_PASS_TIERS` mild-step tables (`2+2`, `3+3`, `4+4`) and the one-pass 4-step default `(1, 2)`.
RhMildPlan rh_mild_plan(bool two_stage, int stage1_steps, int stage2_steps);

// tela audio state is stored as [lane][audio_t] lanes = audio_in * audio_streams and scaled by `audio_scale`
// (clean space = audio_scale * RH audio latent). Extracts the last `frames` frames per lane in RH space.
std::vector<float> rh_extract_history_audio(std::span<const float> audio_state, int audio_t, float audio_scale,
                                            int frames);
// Extracts the last `frames` latent frames of a tela video latent [channels][t][h][w] into compact
// [channels][frames][h][w].
std::vector<float> rh_extract_history_video(std::span<const float> video, int channels, int t, int h, int w,
                                            int frames);
// Bilinear resize (align_corners=False semantics of F.interpolate) of compact [C][frames][src_h][src_w].
std::vector<float> rh_resize_history_video(std::span<const float> src, int channels, int frames, int src_h, int src_w,
                                           int dst_h, int dst_w);

// RH 5-frame seam cross-fade: prev weights (1.0, 0.8, 0.6, 0.4, 0.2), curr weights (0.0, 0.2, 0.4, 0.6, 0.8).
void rh_tail_blend(std::uint8_t* cur, const float* prev_tail, int frames, int bytes_per_frame);

// RH `lookahead_audio_limiter`: max-channel envelope, lookahead hold, box-smoothed gain (window = 1023).
std::vector<float> rh_lookahead_limiter(std::span<const float> stereo, float target = k_rh_audio_target,
                                        int window = 1023);

struct RhAudioSlice {
  std::ptrdiff_t offset = 0;
  std::ptrdiff_t count = 0;
};
// RH `slice_window_audio` offsets for one window: samples covering [position_frames, position_frames + emit_frames),
// measured from the decoded window buffer that starts `cut_frames` earlier.
RhAudioSlice rh_audio_slice(int position_frames, int emit_frames, int cut_frames, int available_samples, int fps = 24,
                            int rate = 32000);

}  // namespace tela::model
