#pragma once

#include "models/realita/config.h"

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tela::models::realita {

enum class CacheKeyKind : std::uint8_t {
  global,
  reference,
  prompt,
  chunk,
  audio_chunk,
  noisy,
};

struct CacheKey {
  CacheKeyKind kind = CacheKeyKind::global;
  int index = -1;

  bool operator==(const CacheKey&) const noexcept = default;
  bool operator<(const CacheKey& o) const noexcept {
    if (kind != o.kind) return kind < o.kind;
    return index < o.index;
  }
};

struct CacheKeyHash {
  std::size_t operator()(const CacheKey& k) const noexcept {
    return (std::size_t(static_cast<std::uint8_t>(k.kind)) << 32) ^
           std::size_t(static_cast<std::uint32_t>(k.index));
  }
};

inline constexpr CacheKey k_global_key{CacheKeyKind::global, -1};
inline constexpr CacheKey k_reference_key{CacheKeyKind::reference, -1};
inline constexpr CacheKey prompt_key(int index) noexcept { return {CacheKeyKind::prompt, index}; }
inline constexpr CacheKey chunk_key(int index) noexcept { return {CacheKeyKind::chunk, index}; }
inline constexpr CacheKey audio_chunk_key(int index) noexcept { return {CacheKeyKind::audio_chunk, index}; }
inline constexpr CacheKey noisy_key(int index) noexcept { return {CacheKeyKind::noisy, index}; }

struct Pos3 {
  double t = 0.0;
  double h = 0.0;
  double w = 0.0;
};

struct RowSpan {
  int start = 0;
  int stop = 0;
  int count() const noexcept { return stop - start; }
};

struct ChunkSpec {
  int frame_start = 0;
  int frame_end = 0;
  int audio_start = 0;
  int audio_end = 0;
};

struct ImageReferenceGeometry {
  int latent_height = 0;
  int latent_width = 0;
  int num_latent_frames = 1;

  int num_video_rows(int patch_t = k_patch_t, int patch_h = k_patch_h, int patch_w = k_patch_w) const noexcept {
    return (num_latent_frames / patch_t) * (latent_height / patch_h) * (latent_width / patch_w);
  }
};

struct PackedLayout {
  int sequence_length = 0;
  std::vector<Pos3> position_ids;
  std::vector<int> token_tags;
  int video_rows = 0;
  int audio_rows = 0;
  int text_rows = 0;
  int num_condition_video_rows = 0;
  int num_condition_audio_rows = 0;
};

struct RowTimesteps {
  std::vector<float> unique_values;
  std::vector<int> inverse_indices;
};

int video_latent_num_frames(int num_frames);
int audio_latent_num_frames(int num_frames);

std::vector<double> spatial_position_grid(int dim, int patch, double sqrt_area);
std::vector<double> temporal_position_grid(int num_latent_frames, double origin);
std::pair<std::vector<std::array<double, 2>>, std::vector<double>> frame_position_grid(
    int latent_height, int latent_width, int patch_h = k_patch_h, int patch_w = k_patch_w);

std::vector<ChunkSpec> build_chunk_specs(int num_latent_frames, int num_audio_latents, const AttentionPolicy& policy);

RowTimesteps build_row_timesteps(const PackedLayout& layout, float video_timestep, float audio_timestep,
                                 float condition_video_timestep = k_ref_noise_aug,
                                 float condition_audio_timestep = k_ref_audio_timestep);

struct StreamingPlanInput {
  std::vector<std::vector<int>> text_token_tags;
  std::vector<ImageReferenceGeometry> references;
  int num_reference_audio_latents = 0;
  int num_latent_frames = 0;
  int latent_height = 0;
  int latent_width = 0;
  int num_audio_latents = 0;
  std::vector<int> segment_starts;
  AttentionPolicy policy;
  int patch_t = k_patch_t;
  int patch_h = k_patch_h;
  int patch_w = k_patch_w;
};

class StreamingPlan {
 public:
  static StreamingPlan build(const StreamingPlanInput& in);

  int rows_per_frame() const noexcept { return (latent_height_ / patch_h_) * (latent_width_ / patch_w_); }
  int num_chunks() const noexcept { return static_cast<int>(chunk_specs_.size()); }
  int num_segments() const noexcept { return static_cast<int>(segment_starts_.size()); }
  int num_latent_frames() const noexcept { return num_latent_frames_; }
  int latent_height() const noexcept { return latent_height_; }
  int latent_width() const noexcept { return latent_width_; }
  int num_audio_latents() const noexcept { return num_audio_latents_; }
  int num_reference_video_rows() const noexcept { return num_reference_video_rows_; }
  int num_reference_audio_rows() const noexcept { return num_reference_audio_rows_; }
  const AttentionPolicy& policy() const noexcept { return policy_; }
  const std::vector<ChunkSpec>& chunk_specs() const noexcept { return chunk_specs_; }
  const std::vector<int>& segment_starts() const noexcept { return segment_starts_; }

  int segment_index(int chunk_index) const;
  std::pair<RowSpan, RowSpan> chunk_slices(int chunk_index) const;
  RowSpan chunk_row_slice(int chunk_index) const;
  RowSpan chunk_audio_row_slice(int chunk_index) const;

  std::span<const Pos3> entry_position_ids(CacheKey key) const;
  std::vector<Pos3> chunk_position_ids(int chunk, int current, bool audio_only = false) const;
  std::vector<Pos3> prefix_position_ids(std::span<const CacheKey> keys, int current) const;
  std::vector<Pos3> condition_prefix_position_ids(std::span<const CacheKey> keys) const;

  PackedLayout global_layout() const;
  PackedLayout reference_layout() const;
  PackedLayout prompt_layout(int prompt_index) const;
  PackedLayout chunk_layout(int chunk_index) const;

  std::vector<CacheKey> fixed_keys() const;
  std::vector<int> segment_sink_indices(int segment) const;
  std::vector<int> clean_history_indices(int chunk) const;
  std::vector<int> recent_audio_indices(int chunk) const;
  std::vector<int> cached_history_indices(int next_chunk) const;
  std::vector<CacheKey> clean_prefix_keys(int chunk) const;
  std::vector<CacheKey> noisy_prefix_keys(int chunk) const;

 private:
  struct RopeWindow {
    std::vector<int> sinks;
    int origin = 0;
    int current_local = 0;
  };

  RopeWindow rope_window(int current) const;
  std::vector<CacheKey> history_keys(int chunk, int segment) const;
  PackedLayout make_layout(std::vector<Pos3> positions, std::vector<int> tags, int video_rows, int audio_rows,
                           int condition_video_rows = 0, int condition_audio_rows = 0) const;

  std::vector<Pos3> global_position_ids_;
  std::vector<int> global_token_tags_;
  std::vector<Pos3> reference_position_ids_;
  std::vector<int> reference_token_tags_;
  int num_reference_video_rows_ = 0;
  int num_reference_audio_rows_ = 0;
  std::vector<std::vector<Pos3>> prompt_position_ids_;
  std::vector<std::vector<int>> prompt_token_tags_;
  std::vector<Pos3> target_position_ids_;
  std::vector<int> target_token_tags_;
  std::vector<ChunkSpec> chunk_specs_;
  std::vector<int> segment_starts_;
  int num_latent_frames_ = 0;
  int latent_height_ = 0;
  int latent_width_ = 0;
  int num_audio_latents_ = 0;
  AttentionPolicy policy_;
  int patch_t_ = k_patch_t;
  int patch_h_ = k_patch_h;
  int patch_w_ = k_patch_w;
};

}
