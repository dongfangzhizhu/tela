#pragma once

#include "models/realita/config.h"

#include <span>
#include <vector>

namespace tela::models::realita {

struct SigmaPair {
  float video = 0.0f;
  float audio = 0.0f;
};

float shift_sigma(float sigma, float shift);

class RenoiseScheduler {
 public:
  explicit RenoiseScheduler(float video_shift = k_default_video_shift, float audio_shift = k_default_audio_shift);

  void set_timesteps(int num_model_evals);
  int num_steps() const noexcept { return static_cast<int>(video_sigmas_.size()) - 1; }
  SigmaPair sigma_at(int index) const;
  const std::vector<float>& video_sigmas() const noexcept { return video_sigmas_; }
  const std::vector<float>& audio_sigmas() const noexcept { return audio_sigmas_; }

  static void step_to_clean_f32(std::span<const float> state, std::span<const float> velocity, float sigma,
                                std::span<float> clean_out);
  static void renoise_mix_f32(std::span<const float> clean, std::span<const float> noise, float target_sigma,
                              std::span<float> state_out);
  static void step_and_renoise_f32(std::span<const float> state, std::span<const float> velocity,
                                   std::span<const float> noise, float sigma, float target_sigma,
                                   std::span<float> state_out);

 private:
  float video_shift_ = k_default_video_shift;
  float audio_shift_ = k_default_audio_shift;
  std::vector<float> video_sigmas_;
  std::vector<float> audio_sigmas_;
};

}
