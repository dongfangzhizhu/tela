#include "check.h"

#include "models/realita/streaming_plan.h"
#include "models/realita/streaming_vae.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

using check::require;
using namespace tela::models::realita;

void test_streaming_video_decoder() {
  constexpr int k_lh = 4;
  constexpr int k_lw = 4;
  constexpr int k_num_frames = 17 * 3 + 5;
  const int nlf = video_latent_num_frames(k_num_frames);
  require(nlf == 17, "3 chunks + 2 tail = 17 latents");

  const int rows_per_frame = (k_lh / 2) * (k_lw / 2);
  constexpr int k_row_cols = k_video_latent_channels * 4;
  int decode_calls = 0;

  StreamingVideoDecoder dec(nlf, k_lh, k_lw, k_num_frames,
                            [&](std::span<const float> lat_7f, int lh, int lw) -> std::vector<float> {
                              ++decode_calls;
                              const float marker = lat_7f[0];
                              const std::size_t frame_px = std::size_t(lh * 16) * (lw * 16) * 3;
                              std::vector<float> clip(std::size_t(k_video_clip_frames) * frame_px, 0.0f);
                              for (int f = 0; f < k_video_clip_frames; ++f) {
                                const float val = (f < k_video_primary_frames) ? marker : (marker + 0.2f);
                                std::fill_n(clip.data() + std::size_t(f) * frame_px, frame_px, val);
                              }
                              return clip;
                            });

  auto make_chunk = [&](int latents, float val) {
    return std::vector<float>(std::size_t(latents) * rows_per_frame * k_row_cols, val);
  };

  auto out0 = dec.push(make_chunk(5, 0.2f));
  require(out0.empty() && dec.buffered_latents() == 5, "first 5 latents buffered until 7");

  auto out1 = dec.push(make_chunk(5, 0.6f));
  require(out1.size() == 1 && out1[0].num_frames == 17, "chunk 1 emits first 17 frames");
  require(dec.buffered_latents() == 5, "10 - 5 = 5 latents buffered");
  require(out1[0].rgb[0] == 51, "unblended first window pixel = round(0.2 * 255) = 51");

  auto out2 = dec.push(make_chunk(5, 0.8f));
  require(out2.size() == 1 && out2[0].num_frames == 17, "chunk 2 emits second 17 frames");
  const std::size_t frame_px = std::size_t(dec.height()) * dec.width() * 3;
  require(out2[0].rgb[0] == 102, "overlap frame 0 uses 100% prev tail (0.2+0.2=0.4 -> 102)");
  const int f2_expected = static_cast<int>(std::lround((0.4f * 0.6f + 0.6f * 0.4f) * 255.0f));
  require(out2[0].rgb[2 * frame_px] == f2_expected, "overlap frame 2 blends 60% prev tail + 40% cur");

  auto out3 = dec.push(make_chunk(2, 0.9f));
  require(out3.size() == 1 && out3[0].num_frames == 17, "final 2 latents complete 3rd window");
  require(dec.buffered_latents() == 2, "2 latents remain for finish()");

  auto tail = dec.finish();
  require(tail.num_frames == 5, "finish() emits 5 tail frames");
  require(dec.emitted_frames() == k_num_frames && decode_calls == 3, "exact total frames and window calls");
}

void test_streaming_audio_decoder() {
  const int default_ctx = default_audio_decoder_context_latents();
  require(default_ctx >= 30 && default_ctx <= 45, "default audio context latents matches 7-stage H3 Audio VAE");

  constexpr int k_total = 30;
  constexpr int k_ctx = 4;
  constexpr int k_hop = 8;
  constexpr int k_ch = 2;

  StreamingAudioDecoder dec(
      k_total, k_ctx, k_hop, k_ch,
      [&](std::span<const float> lat_2ct, int num_lat) -> std::vector<float> {
        std::vector<float> pcm(std::size_t(2) * num_lat * k_hop, 0.0f);
        for (int s = 0; s < 2; ++s) {
          for (int t = 0; t < num_lat; ++t) {
            // audio_vae::decode consumes [channel][stream][time] latents.
            const float v = lat_2ct[(std::size_t(0) * 2 + s) * num_lat + t];
            for (int h = 0; h < k_hop; ++h) {
              pcm[std::size_t(s) * (num_lat * k_hop) + t * k_hop + h] = v;
            }
          }
        }
        return pcm;
      });

  std::vector<float> collected_l;
  int next_start = 0;
  for (int base = 0; base < k_total; base += 5) {
    std::vector<float> rows(std::size_t(2) * 5 * k_ch);
    for (int s = 0; s < 2; ++s) {
      for (int t = 0; t < 5; ++t) {
        rows[(std::size_t(s) * 5 + t) * k_ch + 0] = float(base + t + 1);
        rows[(std::size_t(s) * 5 + t) * k_ch + 1] = -float(base + t + 1);
      }
    }
    for (const AudioPcmChunk& ch : dec.push(rows)) {
      require(ch.start_sample == next_start, "contiguous audio start_sample");
      next_start += ch.num_samples;
      collected_l.insert(collected_l.end(), ch.stereo_pcm.begin(), ch.stereo_pcm.begin() + ch.num_samples);
    }
    require(dec.buffered_latents() <= 2 * k_ctx + 5, "audio latent buffer stays O(1) bounded");
  }
  const AudioPcmChunk tail = dec.finish();
  require(tail.start_sample == next_start, "tail contiguous");
  collected_l.insert(collected_l.end(), tail.stereo_pcm.begin(), tail.stereo_pcm.begin() + tail.num_samples);
  require(static_cast<int>(collected_l.size()) == k_total * k_hop, "exact total PCM samples");
  for (int t = 0; t < k_total; ++t) {
    require(collected_l[std::size_t(t) * k_hop] == float(t + 1), "sample matches latent index");
  }
}

void test_causal_audio_encoder() {
  constexpr int k_sr = 32000;
  constexpr int k_hop = 800;
  constexpr int k_ch = 3;
  constexpr int k_total_lat = 720;
  constexpr int k_total_samples = k_total_lat * k_hop;

  std::vector<float> pcm(std::size_t(2) * k_total_samples);
  for (int s = 0; s < 2; ++s) {
    for (int t = 0; t < k_total_lat; ++t) {
      pcm[std::size_t(s) * k_total_samples + t * k_hop] = float(t + 1) * (s == 0 ? 1.0f : -1.0f);
    }
  }

  int max_seen_samples = 0;
  CausalAudioEncoder enc(pcm, k_total_samples, k_sr, k_hop, k_ch,
                         [&](std::span<const float> win_pcm, int win_samples) -> std::vector<float> {
                           max_seen_samples = std::max(max_seen_samples, win_samples);
                           const int win_lat = win_samples / k_hop;
                           std::vector<float> lat(std::size_t(2) * k_ch * win_lat, 0.0f);
                           for (int c = 0; c < k_ch; ++c) {
                             for (int s = 0; s < 2; ++s) {
                               for (int t = 0; t < win_lat; ++t) {
                                 lat[(std::size_t(c) * 2 + s) * win_lat + t] =
                                     win_pcm[std::size_t(s) * win_samples + t * k_hop] + float(c) * 1000.0f;
                               }
                             }
                           }
                           return lat;
                         });

  require(enc.max_window_latents() == 600, "15s * 40Hz = 600 latents");
  for (int end = 120; end <= k_total_lat; end += 120) {
    const std::vector<float> rows = enc.encode_until(end);
    require(rows.size() == std::size_t(2) * 120 * k_ch, "delta rows size");
    for (int s = 0; s < 2; ++s) {
      for (int t = 0; t < 120; ++t) {
        const float want = float(end - 120 + t + 1) * (s == 0 ? 1.0f : -1.0f);
        for (int c = 0; c < k_ch; ++c) {
          require(rows[(std::size_t(s) * 120 + t) * k_ch + c] == want + float(c) * 1000.0f,
                  "audio rows are [stream][time][channel]");
        }
      }
    }
  }
  require(max_seen_samples == 600 * k_hop, "causal encoder never exceeds 15s window");
}

void test_audio_row_layout_roundtrip() {
  constexpr int k_steps = 5;
  constexpr int k_ch = 3;
  std::vector<float> latent(std::size_t(2) * k_ch * k_steps);
  for (int c = 0; c < k_ch; ++c)
    for (int s = 0; s < 2; ++s)
      for (int t = 0; t < k_steps; ++t)
        latent[(std::size_t(c) * 2 + s) * k_steps + t] = float(c * 100 + s * 10 + t);

  std::vector<float> rows(latent.size());
  pack_audio_latents(latent, k_steps, k_ch, rows);
  for (int s = 0; s < 2; ++s)
    for (int t = 0; t < k_steps; ++t)
      for (int c = 0; c < k_ch; ++c)
        require(rows[(std::size_t(s) * k_steps + t) * k_ch + c] ==
                    latent[(std::size_t(c) * 2 + s) * k_steps + t],
                "pack_audio_latents maps [channel][stream][time] to [stream][time][channel]");

  std::vector<float> back(latent.size());
  unpack_audio_rows(rows, k_steps, k_ch, back);
  for (std::size_t i = 0; i < latent.size(); ++i) {
    require(back[i] == latent[i], "unpack_audio_rows inverse of pack_audio_latents");
  }
}

void test_interleaved_to_planar() {
  const std::vector<float> interleaved = {1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f};
  const std::vector<float> planar = stereo_interleaved_to_planar(interleaved);
  const std::vector<float> want = {1.0f, 2.0f, 3.0f, -1.0f, -2.0f, -3.0f};
  require(planar == want, "interleaved stereo PCM converts to planar channels");
}

}

int main() {
  test_streaming_video_decoder();
  test_streaming_audio_decoder();
  test_causal_audio_encoder();
  test_audio_row_layout_roundtrip();
  test_interleaved_to_planar();
  return 0;
}
