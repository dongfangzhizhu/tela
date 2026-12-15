#include "models/realita/streaming_vae.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::models::realita {
namespace {

constexpr int k_video_spatial_ratio = 16;
constexpr int k_rgb_channels = 3;
constexpr int k_video_row_cols = k_video_latent_channels * k_patch_t * k_patch_h * k_patch_w;

double conv_radius(int kernel_size, int dilation, double step) noexcept {
  return double(kernel_size - 1) * double(dilation) * step * 0.5;
}

double aa_activation_radius(int up_filter_taps, int down_filter_taps, int ratio, double step) noexcept {
  return double(up_filter_taps - 1) * step * 0.5 + double(down_filter_taps - 1) * step / double(ratio) * 0.5;
}

}

int audio_decoder_context_latents(const audio_vae::DecoderLayout& layout) {
  constexpr int k_aa_ratio = 2;
  constexpr int k_aa_filter_taps = 12;
  constexpr int k_conv_post_taps = 7;
  constexpr int k_dilations[3] = {1, 3, 5};

  double radius = conv_radius(layout.conv_pre.taps, 1, 1.0);
  double step = 1.0;
  for (int s = 0; s < 7; ++s) {
    const audio_vae::UpStage& st = layout.stages[s];
    if (st.stride <= 0) continue;
    radius += conv_radius(st.up.taps, 1, step);
    step /= double(st.stride);
    double stage_radius = 0.0;
    for (int b = 0; b < 3; ++b) {
      const audio_vae::AmpBlock& blk = st.resblocks[b];
      double block_radius = 0.0;
      for (int c = 0; c < 3; ++c) {
        block_radius += aa_activation_radius(k_aa_filter_taps, k_aa_filter_taps, k_aa_ratio, step);
        block_radius += conv_radius(blk.convs1[c].taps, k_dilations[c], step);
        block_radius += aa_activation_radius(k_aa_filter_taps, k_aa_filter_taps, k_aa_ratio, step);
        block_radius += conv_radius(blk.convs2[c].taps, 1, step);
      }
      stage_radius = std::max(stage_radius, block_radius);
    }
    radius += stage_radius;
  }
  radius += aa_activation_radius(k_aa_filter_taps, k_aa_filter_taps, k_aa_ratio, step);
  radius += conv_radius(k_conv_post_taps, 1, step);
  return static_cast<int>(std::ceil(radius)) + 1;
}

int default_audio_decoder_context_latents() noexcept {
  return audio_decoder_context_latents(audio_vae::measure_decoder_layout());
}

void unpatchify_video_rows(std::span<const float> rows, int num_latent_frames, int latent_height, int latent_width,
                           std::span<float> latent_out) {
  if (num_latent_frames < 1 || latent_height < k_patch_h || latent_width < k_patch_w ||
      (latent_height % k_patch_h) != 0 || (latent_width % k_patch_w) != 0) {
    throw std::runtime_error("realita: invalid unpatchify video dimensions");
  }
  const int gh = latent_height / k_patch_h;
  const int gw = latent_width / k_patch_w;
  const std::size_t expected_rows = std::size_t(num_latent_frames) * gh * gw;
  const std::size_t expected_out =
      std::size_t(k_video_latent_channels) * num_latent_frames * latent_height * latent_width;
  if (rows.size() != expected_rows * k_video_row_cols || latent_out.size() != expected_out) {
    throw std::runtime_error("realita: mismatched buffer sizes in unpatchify_video_rows");
  }
  for (int f = 0; f < num_latent_frames; ++f) {
    for (int py = 0; py < gh; ++py) {
      for (int px = 0; px < gw; ++px) {
        const std::size_t row_idx = (std::size_t(f) * gh + py) * gw + px;
        const float* src = rows.data() + row_idx * k_video_row_cols;
        for (int c = 0; c < k_video_latent_channels; ++c) {
          for (int dy = 0; dy < k_patch_h; ++dy) {
            for (int dx = 0; dx < k_patch_w; ++dx) {
              const std::size_t dst_idx =
                  ((std::size_t(c) * num_latent_frames + f) * latent_height + (py * k_patch_h + dy)) * latent_width +
                  (px * k_patch_w + dx);
              latent_out[dst_idx] = src[c * 4 + dy * 2 + dx];
            }
          }
        }
      }
    }
  }
}

void unpack_audio_rows(std::span<const float> rows, int num_audio_latents, int channels, std::span<float> latent_out) {
  if (num_audio_latents < 1 || channels < 1) {
    throw std::runtime_error("realita: invalid audio unpack dimensions");
  }
  const std::size_t expected = std::size_t(k_audio_channels) * num_audio_latents * channels;
  if (rows.size() != expected || latent_out.size() != expected) {
    throw std::runtime_error("realita: mismatched buffer sizes in unpack_audio_rows");
  }
  // Audio layout: rows are [stream][time][channel], VAE is [channel][stream][time].
  for (int s = 0; s < k_audio_channels; ++s) {
    for (int t = 0; t < num_audio_latents; ++t) {
      const float* src = rows.data() + (std::size_t(s) * num_audio_latents + t) * channels;
      for (int c = 0; c < channels; ++c) {
        latent_out[(std::size_t(c) * k_audio_channels + s) * num_audio_latents + t] = src[c];
      }
    }
  }
}

void pack_audio_latents(std::span<const float> latent, int num_audio_latents, int channels, std::span<float> rows_out) {
  if (num_audio_latents < 1 || channels < 1) {
    throw std::runtime_error("realita: invalid audio pack dimensions");
  }
  const std::size_t expected = std::size_t(k_audio_channels) * num_audio_latents * channels;
  if (latent.size() != expected || rows_out.size() != expected) {
    throw std::runtime_error("realita: mismatched buffer sizes in pack_audio_latents");
  }
  // Audio layout: audio_vae::encode returns [channel][stream][time].
  for (int s = 0; s < k_audio_channels; ++s) {
    for (int t = 0; t < num_audio_latents; ++t) {
      float* dst = rows_out.data() + (std::size_t(s) * num_audio_latents + t) * channels;
      for (int c = 0; c < channels; ++c) {
        dst[c] = latent[(std::size_t(c) * k_audio_channels + s) * num_audio_latents + t];
      }
    }
  }
}

std::vector<float> stereo_interleaved_to_planar(std::span<const float> interleaved) {
  if ((interleaved.size() % std::size_t(k_audio_channels)) != 0) {
    throw std::runtime_error("realita: stereo PCM must contain complete frame pairs");
  }
  const std::size_t frames = interleaved.size() / std::size_t(k_audio_channels);
  std::vector<float> planar(interleaved.size());
  for (std::size_t i = 0; i < frames; ++i) {
    planar[i] = interleaved[i * std::size_t(k_audio_channels)];
    planar[frames + i] = interleaved[i * std::size_t(k_audio_channels) + 1];
  }
  return planar;
}

StreamingVideoDecoder::StreamingVideoDecoder(int num_latent_frames, int latent_height, int latent_width, int num_frames,
                                             ClipDecodeFn decode_clip)
    : num_latent_frames_(num_latent_frames),
      latent_height_(latent_height),
      latent_width_(latent_width),
      height_(latent_height * k_video_spatial_ratio),
      width_(latent_width * k_video_spatial_ratio),
      num_frames_(num_frames),
      rows_per_frame_((latent_height / k_patch_h) * (latent_width / k_patch_w)),
      decode_clip_(std::move(decode_clip)) {
  if (num_latent_frames_ < k_video_window_latents) {
    throw std::runtime_error("realita: streaming video decode requires at least 7 latents");
  }
  if (latent_height_ < k_patch_h || latent_width_ < k_patch_w || (latent_height_ % k_patch_h) != 0 ||
      (latent_width_ % k_patch_w) != 0 || !decode_clip_) {
    throw std::runtime_error("realita: invalid StreamingVideoDecoder configuration");
  }
}

std::vector<std::uint8_t> StreamingVideoDecoder::quantize_rgb8(std::span<const float> frames_f32) {
  std::vector<std::uint8_t> out(frames_f32.size());
  for (std::size_t i = 0; i < frames_f32.size(); ++i) {
    const float clamped = std::clamp(frames_f32[i], 0.0f, 1.0f);
    out[i] = static_cast<std::uint8_t>(std::lround(clamped * 255.0f));
  }
  return out;
}

std::vector<VideoFrameChunk> StreamingVideoDecoder::push(std::span<const float> video_rows) {
  if (finished_) {
    throw std::runtime_error("realita: cannot push after video decode finished");
  }
  const std::size_t frame_row_elems = std::size_t(rows_per_frame_) * k_video_row_cols;
  if (video_rows.empty() || (video_rows.size() % frame_row_elems) != 0) {
    throw std::runtime_error("realita: video rows do not contain complete latent frames");
  }
  const int new_latents = static_cast<int>(video_rows.size() / frame_row_elems);
  if (received_latents_ + new_latents > num_latent_frames_) {
    throw std::runtime_error("realita: received too many video latents");
  }

  row_buffer_.insert(row_buffer_.end(), video_rows.begin(), video_rows.end());
  received_latents_ += new_latents;
  buffered_latents_ += new_latents;

  std::vector<VideoFrameChunk> outputs;
  const std::size_t window_elems = std::size_t(k_video_window_latents) * frame_row_elems;
  const std::size_t stride_elems = std::size_t(k_video_stride_latents) * frame_row_elems;
  const std::size_t frame_pixels = std::size_t(height_) * width_ * k_rgb_channels;
  std::vector<float> window_latent(
      std::size_t(k_video_latent_channels) * k_video_window_latents * latent_height_ * latent_width_);

  while (buffered_latents_ >= k_video_window_latents) {
    unpatchify_video_rows(std::span<const float>(row_buffer_.data(), window_elems), k_video_window_latents,
                          latent_height_, latent_width_, window_latent);
    std::vector<float> decoded = decode_clip_(window_latent, latent_height_, latent_width_);
    if (decoded.size() != std::size_t(k_video_clip_frames) * frame_pixels) {
      throw std::runtime_error("realita: 7-latent H3 clip decode must return 22 frames (17 primary + 5 tail)");
    }

    const std::size_t primary_elems = std::size_t(k_video_primary_frames) * frame_pixels;
    const std::size_t tail_elems = std::size_t(k_video_overlap_frames) * frame_pixels;

    if (!pending_overlap_.empty()) {
      for (int e = 0; e < k_video_overlap_frames; ++e) {
        const float wb = float(e) / float(k_video_overlap_frames);
        const float wa = 1.0f - wb;
        const std::size_t off = std::size_t(e) * frame_pixels;
        for (std::size_t p = 0; p < frame_pixels; ++p) {
          decoded[off + p] = pending_overlap_[off + p] * wa + decoded[off + p] * wb;
        }
      }
    }

    outputs.push_back({
        .num_frames = k_video_primary_frames,
        .height = height_,
        .width = width_,
        .rgb = quantize_rgb8(std::span<const float>(decoded.data(), primary_elems)),
    });
    pending_overlap_.assign(decoded.begin() + static_cast<std::ptrdiff_t>(primary_elems),
                            decoded.begin() + static_cast<std::ptrdiff_t>(primary_elems + tail_elems));
    row_buffer_.erase(row_buffer_.begin(), row_buffer_.begin() + static_cast<std::ptrdiff_t>(stride_elems));
    buffered_latents_ -= k_video_stride_latents;
    emitted_frames_ += k_video_primary_frames;
  }
  return outputs;
}

VideoFrameChunk StreamingVideoDecoder::finish() {
  if (finished_ || received_latents_ != num_latent_frames_ || buffered_latents_ != 2 || pending_overlap_.empty()) {
    throw std::runtime_error("realita: video decoder ended in an invalid state");
  }
  finished_ = true;
  VideoFrameChunk tail{
      .num_frames = k_video_overlap_frames,
      .height = height_,
      .width = width_,
      .rgb = quantize_rgb8(pending_overlap_),
  };
  pending_overlap_.clear();
  emitted_frames_ += k_video_overlap_frames;
  if (emitted_frames_ != num_frames_) {
    throw std::runtime_error("realita: emitted " + std::to_string(emitted_frames_) + " frames, expected " +
                             std::to_string(num_frames_));
  }
  return tail;
}

StreamingAudioDecoder::StreamingAudioDecoder(int num_audio_latents, int context_latents, int hop_length, int channels,
                                             DecodeFn decode_fn)
    : num_audio_latents_(num_audio_latents),
      context_latents_(context_latents),
      hop_length_(hop_length),
      channels_(channels),
      decode_fn_(std::move(decode_fn)) {
  if (num_audio_latents_ < 1 || context_latents_ < 1 || hop_length_ < 1 || channels_ < 1 || !decode_fn_) {
    throw std::runtime_error("realita: invalid StreamingAudioDecoder configuration");
  }
}

AudioPcmChunk StreamingAudioDecoder::decode_until(int end_latent) {
  if (end_latent <= emitted_ || end_latent > received_) {
    throw std::runtime_error("realita: invalid audio emission range");
  }
  const int cur_latents = received_ - buffer_start_;
  const std::vector<float> audio = decode_fn_(latent_buf_, cur_latents);
  const int expected_samples = cur_latents * hop_length_;
  if (audio.size() != std::size_t(k_audio_channels) * expected_samples) {
    throw std::runtime_error("realita: audio VAE decode length mismatch");
  }

  const int local_start = (emitted_ - buffer_start_) * hop_length_;
  const int local_end = (end_latent - buffer_start_) * hop_length_;
  const int out_samples = local_end - local_start;
  const int start_sample = emitted_ * hop_length_;

  std::vector<float> out(std::size_t(k_audio_channels) * out_samples);
  for (int ch = 0; ch < k_audio_channels; ++ch) {
    const float* src = audio.data() + std::size_t(ch) * expected_samples + local_start;
    float* dst = out.data() + std::size_t(ch) * out_samples;
    std::copy_n(src, out_samples, dst);
  }

  emitted_ = end_latent;
  const int keep_start = std::max(0, emitted_ - context_latents_);
  const int drop = keep_start - buffer_start_;
  if (drop > 0) {
    const int new_len = cur_latents - drop;
    std::vector<float> trimmed(std::size_t(k_audio_channels) * channels_ * new_len);
    for (int sc = 0; sc < k_audio_channels * channels_; ++sc) {
      const float* src = latent_buf_.data() + std::size_t(sc) * cur_latents + drop;
      float* dst = trimmed.data() + std::size_t(sc) * new_len;
      std::copy_n(src, new_len, dst);
    }
    latent_buf_ = std::move(trimmed);
    buffer_start_ = keep_start;
  }

  return {start_sample, out_samples, std::move(out)};
}

std::vector<AudioPcmChunk> StreamingAudioDecoder::push(std::span<const float> audio_rows) {
  if (finished_) {
    throw std::runtime_error("realita: cannot push after audio decode finished");
  }
  const std::size_t unit = std::size_t(k_audio_channels) * channels_;
  if (audio_rows.empty() || (audio_rows.size() % unit) != 0) {
    throw std::runtime_error("realita: audio rows must be [2*T, C]");
  }
  const int length = static_cast<int>(audio_rows.size() / unit);
  if (length < 1 || received_ + length > num_audio_latents_) {
    throw std::runtime_error("realita: invalid audio chunk length");
  }

  std::vector<float> chunk_latents(audio_rows.size());
  unpack_audio_rows(audio_rows, length, channels_, chunk_latents);

  const int old_len = received_ - buffer_start_;
  const int new_len = old_len + length;
  std::vector<float> merged(std::size_t(k_audio_channels) * channels_ * new_len);
  for (int sc = 0; sc < k_audio_channels * channels_; ++sc) {
    float* dst = merged.data() + std::size_t(sc) * new_len;
    if (old_len > 0) {
      std::copy_n(latent_buf_.data() + std::size_t(sc) * old_len, old_len, dst);
    }
    std::copy_n(chunk_latents.data() + std::size_t(sc) * length, length, dst + old_len);
  }
  latent_buf_ = std::move(merged);
  received_ += length;

  const int stable_end = std::max(0, received_ - context_latents_);
  if (stable_end <= emitted_) return {};
  return {decode_until(stable_end)};
}

AudioPcmChunk StreamingAudioDecoder::finish() {
  if (finished_ || received_ != num_audio_latents_) {
    throw std::runtime_error("realita: audio decoder did not receive the expected latents");
  }
  finished_ = true;
  AudioPcmChunk chunk = decode_until(num_audio_latents_);
  latent_buf_.clear();
  return chunk;
}

CausalAudioEncoder::CausalAudioEncoder(std::span<const float> stereo_pcm, int total_samples, int sample_rate,
                                       int hop_length, int channels, EncodeFn encode_fn)
    : waveform_(stereo_pcm),
      total_samples_(total_samples),
      sample_rate_(sample_rate),
      hop_length_(hop_length),
      channels_(channels),
      encode_fn_(std::move(encode_fn)) {
  if (sample_rate_ <= 0 || hop_length_ <= 0 || channels_ <= 0 || total_samples_ <= 0 || !encode_fn_ ||
      waveform_.size() != std::size_t(k_audio_channels) * total_samples_) {
    throw std::runtime_error("realita: invalid CausalAudioEncoder configuration");
  }
  max_window_latents_ = k_causal_audio_max_window_seconds * sample_rate_ / hop_length_;
}

std::vector<float> CausalAudioEncoder::encode_until(int audio_end) {
  if (audio_end <= committed_latents_) {
    throw std::runtime_error("realita: audio prefix must advance");
  }
  if (audio_end - committed_latents_ > max_window_latents_) {
    throw std::runtime_error("realita: audio increment exceeds causal encoder window");
  }
  const int window_start = std::max(0, audio_end - max_window_latents_);
  const int sample_start = window_start * hop_length_;
  const int sample_end = audio_end * hop_length_;
  if (sample_end > total_samples_) {
    throw std::runtime_error("realita: audio prefix exceeds normalized waveform");
  }

  const int win_samples = sample_end - sample_start;
  std::vector<float> win_pcm(std::size_t(k_audio_channels) * win_samples);
  for (int ch = 0; ch < k_audio_channels; ++ch) {
    std::copy_n(waveform_.data() + std::size_t(ch) * total_samples_ + sample_start, win_samples,
                win_pcm.data() + std::size_t(ch) * win_samples);
  }

  const int expected = audio_end - window_start;
  const std::vector<float> latents = encode_fn_(win_pcm, win_samples);
  const std::size_t stride = std::size_t(k_audio_channels) * channels_;
  if (latents.size() < stride * expected || (latents.size() % stride) != 0) {
    throw std::runtime_error("realita: audio VAE returned too few latent frames");
  }
  const int total_out_t = static_cast<int>(latents.size() / stride);

  const int chunk_start = committed_latents_ - window_start;
  const int delta = audio_end - committed_latents_;
  std::vector<float> slice_lat(stride * delta);
  for (int sc = 0; sc < k_audio_channels * channels_; ++sc) {
    std::copy_n(latents.data() + std::size_t(sc) * total_out_t + chunk_start, delta,
                slice_lat.data() + std::size_t(sc) * delta);
  }

  std::vector<float> rows(stride * delta);
  pack_audio_latents(slice_lat, delta, channels_, rows);
  committed_latents_ = audio_end;
  return rows;
}

}
