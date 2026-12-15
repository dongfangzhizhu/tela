#include "check.h"

#include "core/parse.h"
#include "engine/pipeline.h"
#include "models/realita/dit_quantize.h"
#include "models/realita/options.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
using namespace tela::models::realita;

void write_minimal_safetensors(const fs::path& path, const std::string& family_meta) {
  fs::create_directories(path.parent_path());
  nlohmann::json header;
  if (!family_meta.empty()) {
    header["__metadata__"] = {{"tela_family", family_meta}};
  }
  header["proj_in.weight"] = {{"dtype", "BF16"}, {"shape", {4, 4}}, {"data_offsets", {0, 32}}};
  header["blocks.0.attn.to_qkv.weight"] = {{"dtype", "BF16"}, {"shape", {4, 4}}, {"data_offsets", {32, 64}}};
  const std::string hdr = header.dump();
  const std::uint64_t hdr_len = hdr.size();

  std::ofstream ofs(path, std::ios::binary);
  require(ofs.good(), "create synthetic safetensors");
  ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
  ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  const std::vector<char> zeros(64, 0);
  ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
}

void test_manifest_parsing() {
  const std::string json = R"({
    "task": "RefA2V",
    "global_prompt": "A presenter speaks clearly to the camera.",
    "num_frames": 90,
    "height": 544,
    "width": 960,
    "ref_image": "portrait.png",
    "driving_audio": "speech.wav",
    "segments": [
      {"prompt": "Smiling warmly.", "num_chunks": 2},
      {"prompt": "Nodding thoughtfully.", "num_chunks": 3}
    ]
  })";
  const Manifest m = parse_manifest_json(json);
  require(m.task == TaskKind::refa2v, "task parsed case-insensitively");
  require(m.num_frames == 90 && m.height == 544 && m.width == 960, "dimensions parsed");
  require(m.segments.size() == 2, "2 segments");
  require(m.segments[0].start_chunk == 0 && m.segments[1].start_chunk == 2, "segment chunk starts");

  bool threw = false;
  try {
    (void)parse_manifest_json(R"({"global_prompt": "x", "num_frames": 24})");
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "invalid num_frames (not 17*n+5) rejected");
}

void test_options_and_validation() {
  tela::engine::Options base;
  base.extra.push_back("realita-task=refa2va");
  base.extra.push_back("realita-video-shift=5.0");
  base.extra.push_back("realita-audio-shift=3.0");
  base.extra.push_back("realita-steps=4");
  base.extra.push_back("realita-sink-chunks=1");
  base.extra.push_back("realita-audio-chunks=7");
  base.extra.push_back("realita-max-rope-offset=7");

  const Options parsed = parse(base);
  require(parsed.task == TaskKind::refa2va && parsed.steps == 4, "options parsed");
  validate(base);

  tela::engine::Options bad = base;
  bad.extra.push_back("realita-max-rope-offset=5");
  bool threw = false;
  try {
    validate(bad);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "invalid max-rope-offset rejected");
}

void test_segments_and_audio_options() {
  const auto segs = parse_segments_json(
      R"(["Wave hello.", {"prompt": "Nod slowly.", "num_chunks": 2}, {"prompt": "Turn left.", "start_chunk": 5}])");
  require(segs.size() == 3, "3 segments parsed");
  require(segs[0].prompt == "Wave hello." && segs[0].start_chunk == 0, "string segment starts at 0");
  require(segs[1].prompt == "Nod slowly." && segs[1].start_chunk == 1, "object segment advances by num_chunks");
  require(segs[2].prompt == "Turn left." && segs[2].start_chunk == 5, "explicit start_chunk parsed");

  for (const char* bad : {"[]", R"([{"prompt": "x", "start_chunk": 1}])",
                          R"([{"prompt": "a", "start_chunk": 0}, {"prompt": "b", "start_chunk": 0}])",
                          R"([{"num_chunks": 1}])"}) {
    bool threw = false;
    try {
      (void)parse_segments_json(bad);
    } catch (const std::exception&) {
      threw = true;
    }
    require(threw, "invalid segments rejected");
  }

  tela::engine::Options base;
  base.extra.push_back("realita-task=ref2va");
  base.extra.push_back("realita-segments=[{\"prompt\":\"Smile\",\"num_chunks\":2}]");
  base.extra.push_back("audio=voice.wav");
  const Options parsed = parse(base);
  require(!parsed.segments_json.empty(), "realita-segments parsed");
  require(parsed.audio == fs::path("voice.wav"), "audio option parsed");
  validate(base);

  tela::engine::Options off = base;
  off.extra.push_back("audio=off");
  require(parse(off).audio.empty(), "audio=off clears audio");

  tela::engine::Options both = base;
  both.extra.push_back("realita-manifest=manifest.json");
  bool threw = false;
  try {
    validate(both);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "manifest and segments are mutually exclusive");
}

void test_probe_and_registry() {
  const auto fams = tela::engine::families();
  int realita_idx = -1;
  int h3_idx = -1;
  for (int i = 0; i < static_cast<int>(fams.size()); ++i) {
    if (std::string_view(fams[i].name) == "realita") realita_idx = i;
    if (std::string_view(fams[i].name) == "h3") h3_idx = i;
  }
  require(realita_idx >= 0 && h3_idx >= 0 && h3_idx < realita_idx,
          "h3 registered first so plain checkpoints keep their fallback family");

  const fs::path tmp = fs::temp_directory_path() / "tela_realita_probe_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);

  const fs::path plain_h3 = tmp / "plain_h3" / "model.safetensors";
  const fs::path meta_realita = tmp / "meta_tagged" / "model.safetensors";
  const fs::path path_realita = tmp / "transformer_realita" / "model.safetensors";
  write_minimal_safetensors(plain_h3, "");
  write_minimal_safetensors(meta_realita, "realita");
  write_minimal_safetensors(path_realita, "");

  {
    const tela::Safetensors st_plain(plain_h3);
    require(!probe_model_spec(st_plain).has_value(), "plain H3 checkpoint is NOT claimed by realita");

    const tela::Safetensors st_meta(meta_realita);
    const auto spec_meta = probe_model_spec(st_meta);
    require(spec_meta.has_value() && std::string_view(spec_meta->family) == "realita",
            "metadata-tagged Realita checkpoint probed as realita");
    require(spec_meta->total_blocks == 50 && spec_meta->latent_channels == 24 && spec_meta->supports_audio,
            "Realita ModelSpec fields match");

    const tela::Safetensors st_path(path_realita);
    const auto spec_path = probe_model_spec(st_path);
    require(spec_path.has_value() && std::string_view(spec_path->family) == "realita",
            "transformer_realita path probed as realita");
  }

  fs::remove_all(tmp, ec);
}

void test_curve_svd() {
  constexpr int k_rows = 65;
  constexpr int k_cols = 32;
  constexpr int k_rank = 4;
  std::vector<float> mat(std::size_t(k_rows) * k_cols);
  for (int r = 0; r < k_rows; ++r) {
    const double t = double(r) / double(k_rows - 1);
    for (int c = 0; c < k_cols; ++c) {
      mat[std::size_t(r) * k_cols + c] =
          static_cast<float>(std::sin(3.0 * t + 0.1 * c) + 0.5 * std::cos(7.0 * t - 0.2 * c));
    }
  }
  const CurveSvd svd = compute_curve_svd(mat, k_rows, k_cols, k_rank);
  require(svd.rel_error < 1e-4, "rank-4 SVD accurately captures smooth trig curve");
  const std::vector<float> ts = {0.0f, 0.5f, 1.0f};
  const std::vector<float> sampled = sample_curve_table(svd.curve_table, k_rows, k_rank, ts);
  require(sampled.size() == ts.size() * k_rank, "sampled curve shape");
}

}

int main() {
  test_manifest_parsing();
  test_options_and_validation();
  test_segments_and_audio_options();
  test_probe_and_registry();
  test_curve_svd();
  return 0;
}
