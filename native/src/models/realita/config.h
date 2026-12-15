#pragma once

#include <array>
#include <cstdint>

namespace tela::models::realita {

inline constexpr int k_video_tag = 0;
inline constexpr int k_text_tag = 1;
inline constexpr int k_audio_tag = 2;
inline constexpr int k_modalities = 3;

inline constexpr int k_fps = 24;
inline constexpr int k_frames_per_chunk = 17;
inline constexpr int k_latents_per_chunk = 5;
inline constexpr int k_tail_frames = 5;
inline constexpr int k_audio_latents_per_sec = 40;
inline constexpr int k_audio_channels = 2;
inline constexpr int k_video_latent_channels = 24;
inline constexpr int k_audio_latent_channels = 32;
inline constexpr int k_patch_t = 1;
inline constexpr int k_patch_h = 2;
inline constexpr int k_patch_w = 2;
inline constexpr int k_video_in = k_video_latent_channels * k_patch_t * k_patch_h * k_patch_w;
inline constexpr int k_audio_in = k_audio_latent_channels;

inline constexpr double k_rope_frame_rescale = 5.0 / 3.0;
inline constexpr std::array<int, 5> k_rope_frames_per_latent = {1, 4, 4, 4, 4};
inline constexpr double k_rope_spatial_scale = 32.0;
inline constexpr int k_rope_freqs = 16;
inline constexpr float k_rope_theta = 10000.0f;

inline constexpr float k_ref_noise_aug = 0.999f;
inline constexpr float k_ref_audio_timestep = 1.0f;
inline constexpr float k_default_video_shift = 5.0f;
inline constexpr float k_default_audio_shift = 3.0f;
inline constexpr int k_default_num_model_evals = 4;

inline constexpr int k_num_blocks = 50;
inline constexpr int k_num_refiner_blocks = 2;
inline constexpr int k_hidden = 5376;
inline constexpr int k_num_heads = 56;
inline constexpr int k_head_dim = 128;
inline constexpr int k_attn_dim = k_num_heads * k_head_dim;
inline constexpr int k_ffn = 14336;
inline constexpr int k_text_dim = 5120;
inline constexpr int k_freq_dim = 256;
inline constexpr int k_time_embed_hidden = 5376;
inline constexpr int k_time_embed_dim = 2688;
inline constexpr int k_curve_dim = 16;
inline constexpr int k_curve_rows = 1025;
inline constexpr float k_norm_eps = 1e-5f;

enum class TaskKind : std::uint8_t {
  ref2va,
  refa2v,
  refa2va,
};

struct AttentionPolicy {
  int chunk_size = k_latents_per_chunk;
  int sink_chunk_num = 1;
  int latest_chunk_num = 2;
  int audio_latest_chunk_num = 7;
  bool sink_text_condition = true;
  bool sink_ref_condition = true;
  int motion_prompt_origin = 20480;
  int media_origin = 30000;
  int media_rope_max_chunk_offset = 7;
};

}
