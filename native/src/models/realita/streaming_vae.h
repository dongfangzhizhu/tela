#pragma once

#include "models/h3/audio_vae.h"
#include "models/realita/config.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace tela::models::realita {

inline constexpr int k_video_window_latents = 7;
inline constexpr int k_video_stride_latents = 5;
inline constexpr int k_video_primary_frames = 17;
inline constexpr int k_video_overlap_frames = 5;
inline constexpr int k_video_clip_frames = k_video_primary_frames + k_video_overlap_frames;
inline constexpr int k_causal_audio_max_window_seconds = 15;

struct AudioPcmChunk {
  int start_sample = 0;
  int num_samples = 0;
  std::vector<float> stereo_pcm;
};

struct VideoFrameChunk {
  int num_frames = 0;
  int height = 0;
  int width = 0;
  std::vector<std::uint8_t> rgb;
};

int audio_decoder_context_latents(const audio_vae::DecoderLayout& layout);
int default_audio_decoder_context_latents() noexcept;

void unpatchify_video_rows(std::span<const float> rows, int num_latent_frames, int latent_height, int latent_width,
                           std::span<float> latent_out);

void unpack_audio_rows(std::span<const float> rows, int num_audio_latents, int channels, std::span<float> latent_out);

void pack_audio_latents(std::span<const float> latent, int num_audio_latents, int channels, std::span<float> rows_out);

// PCM layout: interleaved [t*2+ch] -> planar [ch*frames+t] for StreamingAudioDecoder.
std::vector<float> stereo_interleaved_to_planar(std::span<const float> interleaved);

class StreamingVideoDecoder {
 public:
  using ClipDecodeFn = std::function<std::vector<float>(std::span<const float> latent_7f, int latent_h, int latent_w)>;

  StreamingVideoDecoder(int num_latent_frames, int latent_height, int latent_width, int num_frames,
                        ClipDecodeFn decode_clip);

  int height() const noexcept { return height_; }
  int width() const noexcept { return width_; }
  int received_latents() const noexcept { return received_latents_; }
  int emitted_frames() const noexcept { return emitted_frames_; }
  int buffered_latents() const noexcept { return buffered_latents_; }

  std::vector<VideoFrameChunk> push(std::span<const float> video_rows);
  VideoFrameChunk finish();

 private:
  static std::vector<std::uint8_t> quantize_rgb8(std::span<const float> frames_f32);

  int num_latent_frames_ = 0;
  int latent_height_ = 0;
  int latent_width_ = 0;
  int height_ = 0;
  int width_ = 0;
  int num_frames_ = 0;
  int rows_per_frame_ = 0;
  int received_latents_ = 0;
  int buffered_latents_ = 0;
  int emitted_frames_ = 0;
  bool finished_ = false;
  std::vector<float> row_buffer_;
  std::vector<float> pending_overlap_;
  ClipDecodeFn decode_clip_;
};

class StreamingAudioDecoder {
 public:
  using DecodeFn = std::function<std::vector<float>(std::span<const float> latent_2ct, int num_latents)>;

  StreamingAudioDecoder(int num_audio_latents, int context_latents, int hop_length, int channels, DecodeFn decode_fn);

  int received_latents() const noexcept { return received_; }
  int emitted_latents() const noexcept { return emitted_; }
  int buffered_latents() const noexcept { return received_ - buffer_start_; }
  int context_latents() const noexcept { return context_latents_; }

  std::vector<AudioPcmChunk> push(std::span<const float> audio_rows);
  AudioPcmChunk finish();

 private:
  AudioPcmChunk decode_until(int end_latent);

  int num_audio_latents_ = 0;
  int context_latents_ = 0;
  int hop_length_ = audio_vae::k_step_samples;
  int channels_ = k_audio_latent_channels;
  int buffer_start_ = 0;
  int received_ = 0;
  int emitted_ = 0;
  bool finished_ = false;
  std::vector<float> latent_buf_;
  DecodeFn decode_fn_;
};

class CausalAudioEncoder {
 public:
  using EncodeFn = std::function<std::vector<float>(std::span<const float> stereo_pcm, int num_samples)>;

  CausalAudioEncoder(std::span<const float> stereo_pcm, int total_samples, int sample_rate, int hop_length,
                     int channels, EncodeFn encode_fn);

  int committed_latents() const noexcept { return committed_latents_; }
  int max_window_latents() const noexcept { return max_window_latents_; }

  std::vector<float> encode_until(int audio_end);

 private:
  std::span<const float> waveform_;
  int total_samples_ = 0;
  int sample_rate_ = audio_vae::k_sample_rate;
  int hop_length_ = audio_vae::k_step_samples;
  int channels_ = k_audio_latent_channels;
  int max_window_latents_ = 0;
  int committed_latents_ = 0;
  EncodeFn encode_fn_;
};

}
