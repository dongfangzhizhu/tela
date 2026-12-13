#include "models/realita/scheduler.h"

#include <stdexcept>
#include <string>

namespace tela::models::realita {

float shift_sigma(float sigma, float shift) {
  if (shift <= 0.0f) {
    throw std::runtime_error("realita: shift must be positive");
  }
  return shift * sigma / (1.0f + (shift - 1.0f) * sigma);
}

RenoiseScheduler::RenoiseScheduler(float video_shift, float audio_shift)
    : video_shift_(video_shift), audio_shift_(audio_shift) {
  if (video_shift_ <= 0.0f || audio_shift_ <= 0.0f) {
    throw std::runtime_error("realita: video_shift and audio_shift must be positive");
  }
}

void RenoiseScheduler::set_timesteps(int num_model_evals) {
  if (num_model_evals < 1) {
    throw std::runtime_error("realita: num_model_evals must be positive");
  }
  video_sigmas_.resize(static_cast<std::size_t>(num_model_evals + 1));
  audio_sigmas_.resize(static_cast<std::size_t>(num_model_evals + 1));
  for (int i = 0; i <= num_model_evals; ++i) {
    const float base = (i == num_model_evals) ? 0.0f : (1.0f - float(i) / float(num_model_evals));
    video_sigmas_[static_cast<std::size_t>(i)] = shift_sigma(base, video_shift_);
    audio_sigmas_[static_cast<std::size_t>(i)] = shift_sigma(base, audio_shift_);
  }
}

SigmaPair RenoiseScheduler::sigma_at(int index) const {
  if (index < 0 || index >= static_cast<int>(video_sigmas_.size())) {
    throw std::runtime_error("realita: sigma index out of range: " + std::to_string(index));
  }
  return {video_sigmas_[static_cast<std::size_t>(index)], audio_sigmas_[static_cast<std::size_t>(index)]};
}

void RenoiseScheduler::step_to_clean_f32(std::span<const float> state, std::span<const float> velocity, float sigma,
                                         std::span<float> clean_out) {
  if (state.size() != velocity.size() || state.size() != clean_out.size()) {
    throw std::runtime_error("realita: mismatched buffer sizes in step_to_clean");
  }
  const float delta = -sigma;
  for (std::size_t i = 0; i < state.size(); ++i) {
    clean_out[i] = state[i] + delta * velocity[i];
  }
}

void RenoiseScheduler::renoise_mix_f32(std::span<const float> clean, std::span<const float> noise, float target_sigma,
                                       std::span<float> state_out) {
  if (clean.size() != noise.size() || clean.size() != state_out.size()) {
    throw std::runtime_error("realita: mismatched buffer sizes in renoise_mix");
  }
  const float keep = 1.0f - target_sigma;
  for (std::size_t i = 0; i < clean.size(); ++i) {
    state_out[i] = keep * clean[i] + target_sigma * noise[i];
  }
}

void RenoiseScheduler::step_and_renoise_f32(std::span<const float> state, std::span<const float> velocity,
                                            std::span<const float> noise, float sigma, float target_sigma,
                                            std::span<float> state_out) {
  if (state.size() != velocity.size() || state.size() != noise.size() || state.size() != state_out.size()) {
    throw std::runtime_error("realita: mismatched buffer sizes in step_and_renoise");
  }
  const float delta = -sigma;
  const float keep = 1.0f - target_sigma;
  for (std::size_t i = 0; i < state.size(); ++i) {
    const float clean = state[i] + delta * velocity[i];
    state_out[i] = keep * clean + target_sigma * noise[i];
  }
}

}
