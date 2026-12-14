#include "models/realita/options.h"

#include "core/parse.h"
#include "models/realita/streaming_plan.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace tela::models::realita {
namespace {

using parse::ascii_lower;
using parse::number;

[[noreturn]] void bad_opt(const std::string& msg) {
  throw parse::ValidationError(msg, "realita");
}

bool has_h3_dit_tensors(const Safetensors& st) noexcept {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model.", "transformer."}) {
    const std::string p(pfx);
    if ((st.has(p + "proj_in.weight") || st.has(p + "x_embedder.weight")) &&
        (st.has(p + "blocks.0.attn.to_qkv.weight") || st.has(p + "transformer_blocks.0.attn.to_qkv.weight") ||
         st.has(p + "blocks.0.attn.to_q.weight") || st.has(p + "transformer_blocks.0.attn.to_q.weight") ||
         st.has(p + "transformer_blocks.0.qkv.qweight"))) {
      return true;
    }
  }
  return false;
}

bool has_marker(const Safetensors& st) noexcept {
  const auto& meta = st.metadata();
  if (const auto it = meta.find("tela_family"); it != meta.end() && ascii_lower(it->second) == "realita") {
    return true;
  }
  if (const auto it = meta.find("model_family"); it != meta.end() && ascii_lower(it->second) == "realita") {
    return true;
  }
  const std::string file_name = ascii_lower(st.path().filename().string());
  const std::string parent_name = ascii_lower(st.path().parent_path().filename().string());
  return file_name.find("realita") != std::string::npos || parent_name.find("realita") != std::string::npos;
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  static constexpr engine::OptionDef k_defs[] = {
      {"vae", engine::OptionKind::model_asset, engine::HttpPolicy::bare_model_id, engine::OptionRole::none, "vae"},
      {"audio-vae", engine::OptionKind::model_asset, engine::HttpPolicy::bare_model_id, engine::OptionRole::none,
       "audio_vae"},
      {"realita-task", engine::OptionKind::text, engine::HttpPolicy::allow},
      {"realita-manifest", engine::OptionKind::host_path, engine::HttpPolicy::deny},
      {"realita-segments", engine::OptionKind::text, engine::HttpPolicy::allow},
      {"audio", engine::OptionKind::media_input, engine::HttpPolicy::upload_only},
      {"realita-video-shift", engine::OptionKind::number, engine::HttpPolicy::allow},
      {"realita-audio-shift", engine::OptionKind::number, engine::HttpPolicy::allow},
      {"realita-steps", engine::OptionKind::integer, engine::HttpPolicy::allow},
      {"realita-sink-chunks", engine::OptionKind::integer, engine::HttpPolicy::allow},
      {"realita-latest-chunks", engine::OptionKind::integer, engine::HttpPolicy::allow},
      {"realita-audio-chunks", engine::OptionKind::integer, engine::HttpPolicy::allow},
      {"realita-max-rope-offset", engine::OptionKind::integer, engine::HttpPolicy::allow},
  };
  return k_defs;
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  if (!has_marker(st) || !has_h3_dit_tensors(st)) return std::nullopt;
  engine::ModelSpec spec{};
  spec.family = "realita";
  spec.total_blocks = k_num_blocks;
  spec.spatial_multiple = 32;
  spec.latent_channels = k_video_latent_channels;
  spec.default_fps = float(k_fps);
  spec.supports_video = true;
  spec.supports_audio = true;
  spec.requires_prompt = true;
  spec.is_upscaler = false;
  spec.supports_image = true;
  spec.supports_controlnet = false;
  spec.supports_dials = false;
  spec.supports_prompt_refs = true;
  spec.min_vram_bytes = std::size_t(16) << 30;
  return spec;
}

TaskKind parse_task(std::string_view text) {
  const std::string low = ascii_lower(text);
  if (low == "ref2va") return TaskKind::ref2va;
  if (low == "refa2v") return TaskKind::refa2v;
  if (low == "refa2va") return TaskKind::refa2va;
  bad_opt("realita: unknown task '" + std::string(text) + "' (expected ref2va, refa2v, or refa2va)");
}

const char* task_name(TaskKind task) noexcept {
  switch (task) {
    case TaskKind::ref2va: return "ref2va";
    case TaskKind::refa2v: return "refa2v";
    case TaskKind::refa2va: return "refa2va";
  }
  return "ref2va";
}

namespace {

std::vector<MotionSegment> parse_segments_array(const nlohmann::json& segs, const char* where) {
  if (!segs.is_array() || segs.empty()) bad_opt(std::string("realita: ") + where + " must be a non-empty array");
  std::vector<MotionSegment> out;
  int cursor = 0;
  for (const auto& item : segs) {
    MotionSegment seg;
    if (item.is_string()) {
      seg.prompt = item.get<std::string>();
      seg.start_chunk = cursor;
      cursor += 1;
    } else if (item.is_object() && item.contains("prompt")) {
      seg.prompt = item.at("prompt").get<std::string>();
      if (item.contains("start_chunk")) {
        seg.start_chunk = item.at("start_chunk").get<int>();
      } else {
        seg.start_chunk = cursor;
        const int chunks = item.value("num_chunks", 1);
        if (chunks < 1) bad_opt("realita: segment num_chunks must be >= 1");
        cursor += chunks;
      }
    } else {
      bad_opt(std::string("realita: each ") + where + " entry must be a prompt string or an object with 'prompt'");
    }
    if (seg.prompt.empty()) bad_opt("realita: segment prompt cannot be empty");
    out.push_back(std::move(seg));
  }
  if (out.front().start_chunk != 0) bad_opt("realita: first segment must start at chunk 0");
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (out[i].start_chunk <= out[i - 1].start_chunk) {
      bad_opt("realita: segment start_chunk values must be strictly increasing");
    }
  }
  return out;
}

}

Manifest parse_manifest_json(std::string_view json_text) {
  nlohmann::json doc;
  try {
    doc = nlohmann::json::parse(json_text.begin(), json_text.end());
  } catch (const std::exception& e) {
    bad_opt(std::string("realita: invalid manifest JSON: ") + e.what());
  }
  if (!doc.is_object()) bad_opt("realita: manifest root must be a JSON object");

  Manifest out;
  if (doc.contains("task")) out.task = parse_task(doc.at("task").get<std::string>());
  if (doc.contains("global_prompt")) {
    out.global_prompt = doc.at("global_prompt").get<std::string>();
  } else if (doc.contains("prompt")) {
    out.global_prompt = doc.at("prompt").get<std::string>();
  }
  if (out.global_prompt.empty()) bad_opt("realita: manifest requires non-empty global_prompt or prompt");

  if (doc.contains("num_frames")) out.num_frames = doc.at("num_frames").get<int>();
  if (doc.contains("height")) out.height = doc.at("height").get<int>();
  if (doc.contains("width")) out.width = doc.at("width").get<int>();
  if (doc.contains("ref_image")) out.ref_image = doc.at("ref_image").get<std::string>();
  if (doc.contains("ref_audio")) out.ref_audio = doc.at("ref_audio").get<std::string>();
  if (doc.contains("driving_audio")) out.driving_audio = doc.at("driving_audio").get<std::string>();

  if (doc.contains("segments")) {
    out.segments = parse_segments_array(doc.at("segments"), "manifest segments");
  } else {
    out.segments.push_back({out.global_prompt, 0});
  }

  if (out.num_frames > 0) (void)video_latent_num_frames(out.num_frames);
  return out;
}

std::vector<MotionSegment> parse_segments_json(std::string_view json_text) {
  nlohmann::json doc;
  try {
    doc = nlohmann::json::parse(json_text.begin(), json_text.end());
  } catch (const std::exception& e) {
    bad_opt(std::string("realita: invalid segments JSON: ") + e.what());
  }
  return parse_segments_array(doc, "segments");
}

Manifest load_manifest_file(const std::filesystem::path& path) {
  std::ifstream ifs(path);
  if (!ifs) bad_opt("realita: failed to open manifest: " + path.string());
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parse_manifest_json(oss.str());
}

Options parse(const engine::Options& base) {
  Options out;
  out.text_encoder = base.text_encoder;
  for (const std::string& item : base.extra) {
    const std::size_t eq = item.find('=');
    if (eq == std::string::npos) continue;
    const std::string_view k(item.data(), eq);
    const std::string_view v(item.data() + eq + 1, item.size() - eq - 1);
    if (k == "vae") out.vae = std::string(v);
    else if (k == "audio-vae") out.audio_vae = std::string(v);
    else if (k == "realita-task") out.task = parse_task(v);
    else if (k == "realita-manifest") out.manifest = std::string(v);
    else if (k == "realita-segments") out.segments_json = std::string(v);
    else if (k == "audio") {
      const std::string trimmed(parse::trim(v));
      const std::string low = ascii_lower(trimmed);
      if (low == "off" || low == "none") out.audio.clear();
      else out.audio = trimmed;
    }
    else if (k == "realita-video-shift") out.video_shift = number<float>(k, v, v);
    else if (k == "realita-audio-shift") out.audio_shift = number<float>(k, v, v);
    else if (k == "realita-steps") out.steps = number<int>(k, v, v);
    else if (k == "realita-sink-chunks") out.policy.sink_chunk_num = number<int>(k, v, v);
    else if (k == "realita-latest-chunks") out.policy.latest_chunk_num = number<int>(k, v, v);
    else if (k == "realita-audio-chunks") out.policy.audio_latest_chunk_num = number<int>(k, v, v);
    else if (k == "realita-max-rope-offset") out.policy.media_rope_max_chunk_offset = number<int>(k, v, v);
  }
  return out;
}

void validate(const engine::Options& base) {
  const Options opts = parse(base);
  if (opts.video_shift <= 0.0f || opts.audio_shift <= 0.0f) {
    bad_opt("realita: video_shift and audio_shift must be positive");
  }
  if (opts.steps < 1) {
    bad_opt("realita: realita-steps must be >= 1");
  }
  if (opts.policy.sink_chunk_num < 0 || opts.policy.latest_chunk_num < 1 || opts.policy.audio_latest_chunk_num < 1) {
    bad_opt("realita: invalid chunk window counts");
  }
  const int required = opts.policy.sink_chunk_num + opts.policy.audio_latest_chunk_num - 1;
  if (opts.policy.media_rope_max_chunk_offset < required) {
    bad_opt("realita: realita-max-rope-offset (" + std::to_string(opts.policy.media_rope_max_chunk_offset) +
            ") must be at least sink_chunk_num + audio_latest_chunk_num - 1 (" + std::to_string(required) + ")");
  }
  if (!opts.manifest.empty() && !opts.segments_json.empty()) {
    bad_opt("realita: realita-manifest and realita-segments are mutually exclusive");
  }
  if (!opts.manifest.empty()) {
    (void)load_manifest_file(opts.manifest);
  } else if (!opts.segments_json.empty()) {
    (void)parse_segments_json(opts.segments_json);
  }
}

}
