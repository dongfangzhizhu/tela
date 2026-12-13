#include "models/realita/streaming_plan.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>

namespace tela::models::realita {
namespace {

int ceil_boundary(double value) noexcept {
  const double nearest = std::round(value);
  if (std::fabs(value - nearest) <= 1e-9) return static_cast<int>(nearest);
  return static_cast<int>(std::ceil(value));
}

bool contains_int(std::span<const int> values, int target) noexcept {
  return std::find(values.begin(), values.end(), target) != values.end();
}

}

int video_latent_num_frames(int num_frames) {
  if (num_frames < k_latents_per_chunk || num_frames % k_frames_per_chunk != k_latents_per_chunk) {
    throw std::runtime_error("realita: num_frames must have form 17*n+5, got " + std::to_string(num_frames));
  }
  return (num_frames - k_latents_per_chunk) / k_frames_per_chunk * k_latents_per_chunk + 2;
}

int audio_latent_num_frames(int num_frames) {
  if (num_frames <= 0) {
    throw std::runtime_error("realita: num_frames must be positive");
  }
  return static_cast<int>(std::llround(double(num_frames) / double(k_fps) * double(k_audio_latents_per_sec)));
}

std::vector<double> spatial_position_grid(int dim, int patch, double sqrt_area) {
  if (dim <= 0 || patch <= 0 || dim % patch != 0 || sqrt_area <= 0.0) {
    throw std::runtime_error("realita: invalid spatial grid parameters");
  }
  const int count = dim / patch;
  const double ratio = double(dim) / sqrt_area;
  const double left = (1.0 - ratio) / 2.0;
  const double step = ratio / double(count);
  std::vector<double> grid(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    grid[static_cast<std::size_t>(i)] = (left + step * double(i)) * k_rope_spatial_scale;
  }
  return grid;
}

std::vector<double> temporal_position_grid(int num_latent_frames, double origin) {
  if (num_latent_frames < 1) {
    throw std::runtime_error("realita: num_latent_frames must be positive");
  }
  std::vector<double> grid(static_cast<std::size_t>(num_latent_frames), origin);
  double accum = 0.0;
  for (int i = 1; i < num_latent_frames; ++i) {
    const int prev_span = k_rope_frames_per_latent[static_cast<std::size_t>((i - 1) % 5)];
    accum += k_rope_frame_rescale * double(prev_span);
    grid[static_cast<std::size_t>(i)] = origin + accum;
  }
  return grid;
}

std::pair<std::vector<std::array<double, 2>>, std::vector<double>> frame_position_grid(
    int latent_height, int latent_width, int patch_h, int patch_w) {
  const double sqrt_area = std::sqrt(double(latent_height) * double(latent_width));
  const std::vector<double> h_grid = spatial_position_grid(latent_height, patch_h, sqrt_area);
  const std::vector<double> w_grid = spatial_position_grid(latent_width, patch_w, sqrt_area);
  std::vector<std::array<double, 2>> spatial;
  spatial.reserve(h_grid.size() * w_grid.size());
  for (double h : h_grid) {
    for (double w : w_grid) {
      spatial.push_back({h, w});
    }
  }
  return {std::move(spatial), w_grid};
}

std::vector<ChunkSpec> build_chunk_specs(int num_latent_frames, int num_audio_latents, const AttentionPolicy& policy) {
  if (num_latent_frames < 1 || num_audio_latents < 1 || policy.chunk_size < 1) {
    throw std::runtime_error("realita: invalid chunk spec parameters");
  }
  const std::vector<double> relative_times = temporal_position_grid(num_latent_frames, 0.0);
  std::vector<ChunkSpec> specs;
  int frame_start = 0;
  int audio_start = 0;
  while (frame_start < num_latent_frames) {
    const int frame_end = std::min(frame_start + policy.chunk_size, num_latent_frames);
    const int audio_end = (frame_end == num_latent_frames)
                              ? num_audio_latents
                              : std::min(ceil_boundary(relative_times[static_cast<std::size_t>(frame_end)]),
                                         num_audio_latents);
    if (audio_end < audio_start) {
      throw std::runtime_error("realita: audio chunk boundaries must be monotonic");
    }
    specs.push_back({frame_start, frame_end, audio_start, audio_end});
    frame_start = frame_end;
    audio_start = audio_end;
  }
  if (audio_start != num_audio_latents) {
    throw std::runtime_error("realita: streaming chunks did not cover all audio latents");
  }
  return specs;
}

RowTimesteps build_row_timesteps(const PackedLayout& layout, float video_timestep, float audio_timestep,
                                 float condition_video_timestep, float condition_audio_timestep) {
  std::vector<float> rows(static_cast<std::size_t>(layout.sequence_length), video_timestep);
  const int cond_v = std::min(layout.num_condition_video_rows, layout.video_rows);
  for (int i = 0; i < cond_v; ++i) {
    rows[static_cast<std::size_t>(i)] = condition_video_timestep;
  }
  const int cond_a = std::min(layout.num_condition_audio_rows, layout.audio_rows);
  for (int i = 0; i < cond_a; ++i) {
    rows[static_cast<std::size_t>(layout.video_rows + i)] = condition_audio_timestep;
  }
  for (int i = cond_a; i < layout.audio_rows; ++i) {
    rows[static_cast<std::size_t>(layout.video_rows + i)] = audio_timestep;
  }
  std::vector<float> uniq = rows;
  std::sort(uniq.begin(), uniq.end());
  uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
  std::vector<int> inv(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto it = std::lower_bound(uniq.begin(), uniq.end(), rows[i]);
    inv[i] = static_cast<int>(it - uniq.begin());
  }
  return {std::move(uniq), std::move(inv)};
}

StreamingPlan StreamingPlan::build(const StreamingPlanInput& in) {
  if (in.text_token_tags.size() < 2 || in.text_token_tags.size() != in.segment_starts.size() + 1) {
    throw std::runtime_error("realita: global tags and one tag block per prompt are required");
  }
  if (in.references.empty() || in.num_reference_audio_latents < 0) {
    throw std::runtime_error("realita: valid image and audio reference geometry is required");
  }
  if (in.patch_t != 1 || in.patch_h < 1 || in.patch_w < 1 || in.num_latent_frames < 1 ||
      in.num_audio_latents < 1 || (in.latent_height % in.patch_h) != 0 || (in.latent_width % in.patch_w) != 0) {
    throw std::runtime_error("realita: invalid streaming geometry");
  }
  for (const auto& tags : in.text_token_tags) {
    if (tags.empty()) throw std::runtime_error("realita: empty text token tags");
  }
  if (in.segment_starts.empty() || in.segment_starts[0] != 0) {
    throw std::runtime_error("realita: segment starts must start at 0");
  }
  for (std::size_t i = 1; i < in.segment_starts.size(); ++i) {
    if (in.segment_starts[i] <= in.segment_starts[i - 1]) {
      throw std::runtime_error("realita: segment starts must be strictly increasing");
    }
  }

  StreamingPlan plan;
  plan.policy_ = in.policy;
  plan.patch_t_ = in.patch_t;
  plan.patch_h_ = in.patch_h;
  plan.patch_w_ = in.patch_w;
  plan.num_latent_frames_ = in.num_latent_frames;
  plan.latent_height_ = in.latent_height;
  plan.latent_width_ = in.latent_width;
  plan.num_audio_latents_ = in.num_audio_latents;
  plan.segment_starts_ = in.segment_starts;
  plan.chunk_specs_ = build_chunk_specs(in.num_latent_frames, in.num_audio_latents, in.policy);

  if (in.segment_starts.back() >= plan.num_chunks()) {
    throw std::runtime_error("realita: motion segment starts outside target");
  }
  for (std::size_t i = 1; i < in.segment_starts.size(); ++i) {
    if (in.segment_starts[i] < in.policy.sink_chunk_num) {
      throw std::runtime_error("realita: each prompt switch must fit the sink window");
    }
  }

  const auto [frame_grid, width_grid] = frame_position_grid(in.latent_height, in.latent_width, in.patch_h, in.patch_w);
  const int global_count = static_cast<int>(in.text_token_tags[0].size());
  plan.global_token_tags_ = in.text_token_tags[0];
  plan.global_position_ids_.resize(static_cast<std::size_t>(global_count));
  for (int i = 0; i < global_count; ++i) {
    plan.global_position_ids_[static_cast<std::size_t>(i)] = {double(i), 0.0, 0.0};
  }

  int video_rows = 0;
  for (std::size_t idx = 0; idx < in.references.size(); ++idx) {
    const auto& ref = in.references[idx];
    const auto [spatial, ref_w] = frame_position_grid(ref.latent_height, ref.latent_width, in.patch_h, in.patch_w);
    const int rows = ref.num_video_rows(in.patch_t, in.patch_h, in.patch_w);
    const double t_val = double(global_count) + double(idx);
    for (int f = 0; f < ref.num_latent_frames / in.patch_t; ++f) {
      for (const auto& hw : spatial) {
        plan.reference_position_ids_.push_back({t_val, hw[0], hw[1]});
        plan.reference_token_tags_.push_back(k_video_tag);
      }
    }
    video_rows += rows;
  }
  plan.num_reference_video_rows_ = video_rows;

  const int audio_rows = in.num_reference_audio_latents * k_audio_channels;
  plan.num_reference_audio_rows_ = audio_rows;
  if (audio_rows > 0) {
    const double w_ends[2] = {width_grid.front(), width_grid.back()};
    const double base_t = double(global_count) + double(in.references.size());
    for (int ch = 0; ch < k_audio_channels; ++ch) {
      for (int i = 0; i < in.num_reference_audio_latents; ++i) {
        plan.reference_position_ids_.push_back({base_t + double(i), 0.0, w_ends[ch]});
        plan.reference_token_tags_.push_back(k_audio_tag);
      }
    }
  }

  const int ref_end = global_count + static_cast<int>(in.references.size()) + in.num_reference_audio_latents;
  int max_prompt_len = 0;
  for (std::size_t i = 1; i < in.text_token_tags.size(); ++i) {
    max_prompt_len = std::max(max_prompt_len, static_cast<int>(in.text_token_tags[i].size()));
  }
  if (in.policy.motion_prompt_origin < ref_end ||
      in.policy.media_origin < in.policy.motion_prompt_origin + max_prompt_len) {
    throw std::runtime_error("realita: RoPE origins overlap preceding conditions");
  }

  plan.prompt_position_ids_.reserve(in.text_token_tags.size() - 1);
  plan.prompt_token_tags_.reserve(in.text_token_tags.size() - 1);
  for (std::size_t s = 1; s < in.text_token_tags.size(); ++s) {
    const int len = static_cast<int>(in.text_token_tags[s].size());
    std::vector<Pos3> pos(static_cast<std::size_t>(len));
    for (int i = 0; i < len; ++i) {
      pos[static_cast<std::size_t>(i)] = {double(in.policy.motion_prompt_origin + i), 0.0, 0.0};
    }
    plan.prompt_position_ids_.push_back(std::move(pos));
    plan.prompt_token_tags_.push_back(in.text_token_tags[s]);
  }

  const std::vector<double> frame_times = temporal_position_grid(in.num_latent_frames, double(in.policy.media_origin));
  const double w_ends[2] = {width_grid.front(), width_grid.back()};
  for (const ChunkSpec& spec : plan.chunk_specs_) {
    for (int f = spec.frame_start; f < spec.frame_end; ++f) {
      const double t_val = frame_times[static_cast<std::size_t>(f)];
      for (const auto& hw : frame_grid) {
        plan.target_position_ids_.push_back({t_val, hw[0], hw[1]});
        plan.target_token_tags_.push_back(k_video_tag);
      }
    }
    for (int ch = 0; ch < k_audio_channels; ++ch) {
      for (int a = spec.audio_start; a < spec.audio_end; ++a) {
        plan.target_position_ids_.push_back({double(in.policy.media_origin + a), 0.0, w_ends[ch]});
        plan.target_token_tags_.push_back(k_audio_tag);
      }
    }
  }

  int max_sinks = 0;
  for (int seg = 0; seg < plan.num_segments(); ++seg) {
    max_sinks = std::max(max_sinks, static_cast<int>(plan.segment_sink_indices(seg).size()));
  }
  const int required = max_sinks + in.policy.audio_latest_chunk_num - 1;
  if (in.policy.media_rope_max_chunk_offset < required) {
    throw std::runtime_error("realita: media_rope_max_chunk_offset=" +
                             std::to_string(in.policy.media_rope_max_chunk_offset) +
                             " must be at least " + std::to_string(required));
  }
  return plan;
}

int StreamingPlan::segment_index(int chunk_index) const {
  if (chunk_index < 0 || chunk_index >= num_chunks()) {
    throw std::runtime_error("realita: invalid chunk index " + std::to_string(chunk_index));
  }
  const auto it = std::upper_bound(segment_starts_.begin(), segment_starts_.end(), chunk_index);
  return static_cast<int>(it - segment_starts_.begin()) - 1;
}

std::pair<RowSpan, RowSpan> StreamingPlan::chunk_slices(int chunk_index) const {
  if (chunk_index < 0 || chunk_index >= num_chunks()) {
    throw std::runtime_error("realita: invalid chunk index " + std::to_string(chunk_index));
  }
  const ChunkSpec& spec = chunk_specs_[static_cast<std::size_t>(chunk_index)];
  const int rpf = rows_per_frame();
  return {{spec.frame_start * rpf, spec.frame_end * rpf}, {spec.audio_start, spec.audio_end}};
}

RowSpan StreamingPlan::chunk_row_slice(int chunk_index) const {
  const auto [video, audio] = chunk_slices(chunk_index);
  return {video.start + k_audio_channels * audio.start, video.stop + k_audio_channels * audio.stop};
}

RowSpan StreamingPlan::chunk_audio_row_slice(int chunk_index) const {
  const auto [video, audio] = chunk_slices(chunk_index);
  const int video_rows = video.count();
  const int audio_rows = k_audio_channels * audio.count();
  return {video_rows, video_rows + audio_rows};
}

std::span<const Pos3> StreamingPlan::entry_position_ids(CacheKey key) const {
  switch (key.kind) {
    case CacheKeyKind::global:
      if (key.index == -1) return global_position_ids_;
      break;
    case CacheKeyKind::reference:
      if (key.index == -1) return reference_position_ids_;
      break;
    case CacheKeyKind::prompt:
      if (key.index >= 0 && key.index < num_segments()) {
        return prompt_position_ids_[static_cast<std::size_t>(key.index)];
      }
      break;
    case CacheKeyKind::chunk:
    case CacheKeyKind::audio_chunk:
      if (key.index >= 0 && key.index < num_chunks()) {
        const RowSpan rows = chunk_row_slice(key.index);
        std::span<const Pos3> full(target_position_ids_.data() + rows.start, static_cast<std::size_t>(rows.count()));
        if (key.kind == CacheKeyKind::audio_chunk) {
          const RowSpan arows = chunk_audio_row_slice(key.index);
          return full.subspan(static_cast<std::size_t>(arows.start), static_cast<std::size_t>(arows.count()));
        }
        return full;
      }
      break;
    case CacheKeyKind::noisy:
      break;
  }
  throw std::runtime_error("realita: unknown cache entry");
}

std::vector<int> StreamingPlan::segment_sink_indices(int segment) const {
  if (segment < 0 || segment >= num_segments()) {
    throw std::runtime_error("realita: invalid segment " + std::to_string(segment));
  }
  const int count = policy_.sink_chunk_num;
  const int start = segment_starts_[static_cast<std::size_t>(segment)];
  std::vector<int> out;
  if (segment == 0) {
    const int end = (num_segments() > 1) ? segment_starts_[1] : num_chunks();
    const int n = std::min(count, end);
    for (int i = 0; i < n; ++i) out.push_back(i);
  } else {
    for (int i = start - count; i < start; ++i) out.push_back(i);
  }
  return out;
}

StreamingPlan::RopeWindow StreamingPlan::rope_window(int current) const {
  const int seg = segment_index(current);
  std::vector<int> sinks = segment_sink_indices(seg);
  const int seg_start = segment_starts_[static_cast<std::size_t>(seg)];
  const int origin = sinks.empty() ? seg_start : sinks.front();
  return {std::move(sinks), origin, current - origin};
}

std::vector<Pos3> StreamingPlan::chunk_position_ids(int chunk, int current, bool audio_only) const {
  if (chunk < 0 || chunk > current || current >= num_chunks()) {
    throw std::runtime_error("realita: invalid rolling chunks");
  }
  const CacheKey key = audio_only ? audio_chunk_key(chunk) : chunk_key(chunk);
  const std::span<const Pos3> base = entry_position_ids(key);
  const RopeWindow win = rope_window(current);
  const double source_origin = entry_position_ids(chunk_key(win.origin)).front().t;
  const double target_origin = entry_position_ids(chunk_key(0)).front().t;
  const double segment_shift = target_origin - source_origin;

  double shift = 0.0;
  if (contains_int(win.sinks, chunk) || win.current_local <= policy_.media_rope_max_chunk_offset) {
    shift = segment_shift;
  } else {
    const int max_slot_chunk = win.origin + policy_.media_rope_max_chunk_offset;
    const double max_time = entry_position_ids(chunk_key(max_slot_chunk)).front().t + segment_shift;
    const double current_time = entry_position_ids(chunk_key(current)).front().t;
    shift = max_time - current_time;
  }

  std::vector<Pos3> out(base.begin(), base.end());
  if (shift != 0.0) {
    for (Pos3& p : out) p.t += shift;
  }
  return out;
}

std::vector<Pos3> StreamingPlan::prefix_position_ids(std::span<const CacheKey> keys, int current) const {
  std::vector<Pos3> out;
  for (const CacheKey& key : keys) {
    if (key.kind == CacheKeyKind::chunk || key.kind == CacheKeyKind::audio_chunk) {
      const std::vector<Pos3> pos = chunk_position_ids(key.index, current, key.kind == CacheKeyKind::audio_chunk);
      out.insert(out.end(), pos.begin(), pos.end());
    } else {
      const std::span<const Pos3> pos = entry_position_ids(key);
      out.insert(out.end(), pos.begin(), pos.end());
    }
  }
  return out;
}

std::vector<Pos3> StreamingPlan::condition_prefix_position_ids(std::span<const CacheKey> keys) const {
  std::vector<Pos3> out;
  for (const CacheKey& key : keys) {
    const std::span<const Pos3> pos = entry_position_ids(key);
    out.insert(out.end(), pos.begin(), pos.end());
  }
  return out;
}

PackedLayout StreamingPlan::make_layout(std::vector<Pos3> positions, std::vector<int> tags, int video_rows,
                                        int audio_rows, int condition_video_rows, int condition_audio_rows) const {
  const int count = static_cast<int>(positions.size());
  return {
      .sequence_length = count,
      .position_ids = std::move(positions),
      .token_tags = std::move(tags),
      .video_rows = video_rows,
      .audio_rows = audio_rows,
      .text_rows = count - video_rows - audio_rows,
      .num_condition_video_rows = condition_video_rows,
      .num_condition_audio_rows = condition_audio_rows,
  };
}

PackedLayout StreamingPlan::global_layout() const {
  return make_layout(global_position_ids_, global_token_tags_, 0, 0);
}

PackedLayout StreamingPlan::reference_layout() const {
  return make_layout(reference_position_ids_, reference_token_tags_, num_reference_video_rows_,
                     num_reference_audio_rows_, num_reference_video_rows_, num_reference_audio_rows_);
}

PackedLayout StreamingPlan::prompt_layout(int prompt_index) const {
  if (prompt_index < 0 || prompt_index >= num_segments()) {
    throw std::runtime_error("realita: invalid prompt index");
  }
  return make_layout(prompt_position_ids_[static_cast<std::size_t>(prompt_index)],
                     prompt_token_tags_[static_cast<std::size_t>(prompt_index)], 0, 0);
}

PackedLayout StreamingPlan::chunk_layout(int chunk_index) const {
  std::vector<Pos3> pos = chunk_position_ids(chunk_index, chunk_index, false);
  const auto [video, audio] = chunk_slices(chunk_index);
  const RowSpan rows = chunk_row_slice(chunk_index);
  std::vector<int> tags(target_token_tags_.begin() + rows.start, target_token_tags_.begin() + rows.stop);
  return make_layout(std::move(pos), std::move(tags), video.count(), k_audio_channels * audio.count());
}

std::vector<CacheKey> StreamingPlan::fixed_keys() const {
  std::vector<CacheKey> keys;
  if (policy_.sink_text_condition) keys.push_back(k_global_key);
  if (policy_.sink_ref_condition) keys.push_back(k_reference_key);
  return keys;
}

std::vector<int> StreamingPlan::clean_history_indices(int chunk) const {
  const int seg = segment_index(chunk);
  std::set<int> history;
  for (int idx : segment_sink_indices(seg)) {
    if (idx < chunk) history.insert(idx);
  }
  const int start = std::max(0, chunk - policy_.latest_chunk_num + 1);
  for (int i = start; i < chunk; ++i) history.insert(i);
  return {history.begin(), history.end()};
}

std::vector<int> StreamingPlan::recent_audio_indices(int chunk) const {
  const int start = std::max(0, chunk - policy_.audio_latest_chunk_num + 1);
  std::vector<int> out;
  for (int i = start; i < chunk; ++i) out.push_back(i);
  return out;
}

std::vector<CacheKey> StreamingPlan::history_keys(int chunk, int segment) const {
  std::vector<CacheKey> out;
  if (chunk == segment_starts_[static_cast<std::size_t>(segment)]) {
    for (int idx : segment_sink_indices(segment)) {
      if (idx < chunk) out.push_back(chunk_key(idx));
    }
    return out;
  }
  const std::vector<int> full_vec = clean_history_indices(chunk);
  const std::set<int> full(full_vec.begin(), full_vec.end());
  std::set<int> combined = full;
  for (int idx : recent_audio_indices(chunk)) combined.insert(idx);
  for (int idx : combined) {
    out.push_back(full.count(idx) ? chunk_key(idx) : audio_chunk_key(idx));
  }
  return out;
}

std::vector<int> StreamingPlan::cached_history_indices(int next_chunk) const {
  const std::vector<int> clean = clean_history_indices(next_chunk);
  std::set<int> history(clean.begin(), clean.end());
  const int seg = segment_index(next_chunk);
  if (seg + 1 < num_segments()) {
    for (int idx : segment_sink_indices(seg + 1)) {
      if (idx < next_chunk) history.insert(idx);
    }
  }
  return {history.begin(), history.end()};
}

std::vector<CacheKey> StreamingPlan::clean_prefix_keys(int chunk) const {
  std::vector<CacheKey> keys = fixed_keys();
  const std::vector<CacheKey> hist = history_keys(chunk, segment_index(chunk));
  keys.insert(keys.end(), hist.begin(), hist.end());
  return keys;
}

std::vector<CacheKey> StreamingPlan::noisy_prefix_keys(int chunk) const {
  const int seg = segment_index(chunk);
  std::vector<CacheKey> keys = fixed_keys();
  keys.push_back(prompt_key(seg));
  const std::vector<CacheKey> hist = history_keys(chunk, seg);
  keys.insert(keys.end(), hist.begin(), hist.end());
  return keys;
}

}
