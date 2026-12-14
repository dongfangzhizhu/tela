#pragma once

#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/realita/config.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::realita {

struct MotionSegment {
  std::string prompt;
  int start_chunk = 0;
};

struct Manifest {
  TaskKind task = TaskKind::ref2va;
  std::string global_prompt;
  std::vector<MotionSegment> segments;
  int num_frames = 0;
  int height = 0;
  int width = 0;
  std::filesystem::path ref_image;
  std::filesystem::path ref_audio;
  std::filesystem::path driving_audio;
};

struct Options {
  TaskKind task = TaskKind::ref2va;
  std::filesystem::path manifest;
  std::string segments_json;
  std::filesystem::path audio;
  std::filesystem::path vae;
  std::filesystem::path audio_vae;
  std::filesystem::path text_encoder;
  float video_shift = k_default_video_shift;
  float audio_shift = k_default_audio_shift;
  int steps = k_default_num_model_evals;
  AttentionPolicy policy;
};

std::span<const engine::OptionDef> option_defs() noexcept;
std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st);

TaskKind parse_task(std::string_view text);
const char* task_name(TaskKind task) noexcept;

std::vector<MotionSegment> parse_segments_json(std::string_view json_text);
Manifest parse_manifest_json(std::string_view json_text);
Manifest load_manifest_file(const std::filesystem::path& path);

Options parse(const engine::Options& base);
void validate(const engine::Options& base);

}
