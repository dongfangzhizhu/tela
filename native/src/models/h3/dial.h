#pragma once

#include "core/parse.h"

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::model::dial {

struct Spec {
  std::filesystem::path path;
  double strength = 1.0;
  bool hold = false;
  bool clear = false;

  bool operator==(const Spec&) const = default;
};

struct Data {
  std::vector<float> shift;
  std::vector<float> condition_bias;
};

struct Result {
  std::vector<float> shift;
  std::vector<float> condition_bias;
  std::string bias_key;
};

Spec parse_spec(std::string_view raw, std::string_view key = "dial");
std::filesystem::path resolve_path(const std::filesystem::path& spec, std::span<const parse::ModelRoot> roots,
                                   bool emit_log = true);
Data load(const std::filesystem::path& path);
Result build(std::span<const Spec> specs, std::span<const parse::ModelRoot> roots, bool emit_log = true);

}  // namespace tela::model::dial
