#include "models/h3/dial.h"

#include "core/safetensors.h"
#include "models/h3/config.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::model::dial {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::number;
using parse::split;
using parse::trim;

constexpr std::size_t k_dim = hidden;

bool is_off(std::string_view text) {
  const std::string low = ascii_lower(trim(text));
  return low.empty() || low == "off" || low == "none" || low == "0" || low == "false";
}

bool is_hold(std::string_view text) {
  const std::string low = ascii_lower(trim(text));
  return low == "hold" || low == "on" || low == "true" || low == "1";
}

std::vector<std::string_view> tensor_aliases(std::string_view full, std::string_view short_name) {
  return {full, short_name};
}

const std::string& find_tensor(const Safetensors& file, std::span<const std::string_view> names) {
  for (const std::string& name : file.names())
    for (const std::string_view want : names)
      if (name == want) return name;
  for (const std::string& name : file.names())
    for (const std::string_view want : names)
      if (name.ends_with(want) || name.ends_with(want.substr(want.find_last_of('.') + 1))) return name;
  throw std::runtime_error("dial: file '" + file.path().string() + "' has none of the expected tensors");
}

bool is_vector_shape(const std::vector<std::int64_t>& shape) {
  if (shape.size() == 1) return shape[0] == std::int64_t(k_dim);
  if (shape.size() != 2) return false;
  return (shape[0] == 1 && shape[1] == std::int64_t(k_dim)) || (shape[0] == std::int64_t(k_dim) && shape[1] == 1);
}

std::vector<float> read_vector(const Safetensors& file, const std::string& name) {
  const TensorView& view = file.at(name);
  if (view.dtype != Dtype::bf16)
    throw std::runtime_error("dial: tensor '" + name + "' must be BF16, got " + dtype_name(view.dtype));
  if (!is_vector_shape(view.shape))
    throw std::runtime_error("dial: tensor '" + name + "' has shape " + format_shape(view.shape) + ", expected [" +
                             std::to_string(k_dim) + "]");
  std::vector<float> out(k_dim, 0.f);
  read_into(file, name, out.data(), k_dim);
  if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("dial: tensor '" + name + "' has a non-finite value");
  return out;
}

void check_family(const Safetensors& file) {
  const auto& meta = file.metadata();
  auto it = meta.find("model_family");
  if (it == meta.end()) it = meta.find("__metadata__.model_family");
  if (it == meta.end()) return;
  const std::string family = ascii_lower(trim(it->second));
  if (family == "minimax h3" || family == "minimax-h3") return;
  throw std::runtime_error("dial: file '" + file.path().string() + "' declares model_family '" + it->second +
                           "'; only MiniMax H3 dials are supported");
}

std::vector<double> project_out(std::vector<double> v, const std::vector<std::vector<double>>& basis) {
  for (const std::vector<double>& axis : basis) {
    double dot = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) dot += v[i] * axis[i];
    for (std::size_t i = 0; i < v.size(); ++i) v[i] -= dot * axis[i];
  }
  return v;
}

std::vector<std::vector<double>> hold_basis(const std::vector<Spec>& specs, const std::vector<Data>& loaded) {
  std::vector<std::vector<double>> basis;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (!specs[i].hold) continue;
    std::vector<double> v(k_dim, 0.0);
    for (std::size_t j = 0; j < k_dim; ++j) v[j] = double(loaded[i].shift[j]);
    v = project_out(std::move(v), basis);
    double norm = 0.0;
    for (double x : v) norm += x * x;
    if (!(norm > 1e-24)) throw std::runtime_error("dial: held direction " + specs[i].path.string() + " is dependent");
    const double inv = 1.0 / std::sqrt(norm);
    for (double& x : v) x *= inv;
    basis.push_back(std::move(v));
  }
  return basis;
}

std::string make_bias_key(const std::vector<Spec>& specs, const std::vector<Data>& loaded) {
  std::string key;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (loaded[i].condition_bias.empty()) continue;
    key += parse::utf8_from_path(specs[i].path) + ";" + std::to_string(specs[i].strength) + ";" +
           (specs[i].hold ? "hold" : "free") + "|";
  }
  return key;
}

}  // namespace

Spec parse_spec(std::string_view raw, std::string_view key) {
  const std::string_view text = trim(raw);
  if (is_off(text)) return {.clear = true};

  const std::size_t slash = text.find_last_of("/\\");
  const std::size_t name_start = slash == std::string_view::npos ? 0 : slash + 1;
  const std::size_t colon = text.find(':', name_start);
  const std::string_view path_text = colon == std::string_view::npos ? text : text.substr(0, colon);
  if (path_text.empty()) fail(key, raw, "wanted <name|path>[:strength[:hold]]");
  Spec spec{.path = parse::path_from_utf8(path_text)};

  if (colon != std::string_view::npos) {
    const std::vector<std::string_view> tail = split(text.substr(colon + 1), ':');
    if (tail.empty() || tail.size() > 2) fail(key, raw, "wanted <name|path>[:strength[:hold]]");
    if (!tail[0].empty()) spec.strength = number<double>(key, raw, tail[0]);
    if (!std::isfinite(spec.strength)) fail(key, raw, "strength must be finite");
    if (tail.size() == 2 && !tail[1].empty()) {
      if (!is_hold(tail[1])) fail(key, raw, "the third field must be hold");
      spec.hold = true;
    }
  }
  return spec;
}

std::filesystem::path resolve_path(const std::filesystem::path& spec, std::span<const parse::ModelRoot> roots,
                                   bool emit_log) {
  namespace fs = std::filesystem;
  if (spec.empty()) return {};
  if (!parse::is_bare_filename(spec)) {
    if (emit_log) log("model", "dial=" + parse::utf8_from_path(spec) + " [path]");
    return spec;
  }
  std::string tried;
  for (const parse::ModelRoot& root : roots) {
    for (const char* folder : {"dials", "loras/dials"}) {
      fs::path with_suffix = spec;
      with_suffix += ".safetensors";
      for (const fs::path& name : {spec, with_suffix}) {
        const fs::path candidate = root.dir / parse::path_from_utf8(folder) / name;
        std::error_code ec;
        if (fs::is_regular_file(candidate, ec) && !ec) {
          if (emit_log) log("model", "dial=" + parse::utf8_from_path(candidate) + " [" + root.source + "]");
          return candidate;
        }
        if (!tried.empty()) tried += ", ";
        tried += parse::utf8_from_path(candidate) + " [" + root.source + "]";
      }
    }
  }
  throw std::runtime_error("dial '" + parse::utf8_from_path(spec) + "' not found (searched: " + tried +
                           "; set TELA_MODELS or pass --models)");
}

Data load(const std::filesystem::path& path) {
  const Safetensors file(path);
  check_family(file);
  const std::string shift_name = find_tensor(file, tensor_aliases("diffusion_model.token_refiner.dials_shift",
                                                                  "token_refiner.dials_shift"));
  Data out;
  out.shift = read_vector(file, shift_name);

  bool has_bias = false;
  for (const std::string& name : file.names()) {
    if (name.ends_with("condition_proj.diff_b") || name == "diff_b") { has_bias = true; break; }
  }
  if (has_bias) {
    const std::string bias_name = find_tensor(file, tensor_aliases("diffusion_model.condition_proj.diff_b",
                                                                   "condition_proj.diff_b"));
    out.condition_bias = read_vector(file, bias_name);
  }
  return out;
}

Result build(std::span<const Spec> specs, std::span<const parse::ModelRoot> roots, bool emit_log) {
  Result out;
  if (specs.empty()) return out;

  std::vector<Spec> resolved(specs.begin(), specs.end());
  std::vector<Data> loaded;
  loaded.reserve(resolved.size());
  for (Spec& spec : resolved) {
    spec.path = resolve_path(spec.path, roots, emit_log);
    loaded.push_back(load(spec.path));
  }

  const std::vector<std::vector<double>> basis = hold_basis(resolved, loaded);
  std::vector<double> shift(k_dim, 0.0), bias(k_dim, 0.0);
  bool has_bias = false;
  for (std::size_t i = 0; i < resolved.size(); ++i) {
    const double strength = resolved[i].strength;
    if (strength == 0.0) continue;
    std::vector<double> contribution(k_dim, 0.0);
    for (std::size_t j = 0; j < k_dim; ++j) contribution[j] = strength * double(loaded[i].shift[j]);
    if (!resolved[i].hold) contribution = project_out(std::move(contribution), basis);
    for (std::size_t j = 0; j < k_dim; ++j) shift[j] += contribution[j];
    if (!loaded[i].condition_bias.empty()) {
      has_bias = true;
      for (std::size_t j = 0; j < k_dim; ++j) bias[j] += strength * double(loaded[i].condition_bias[j]);
    }
  }
  out.shift.resize(k_dim);
  for (std::size_t i = 0; i < k_dim; ++i) out.shift[i] = float(shift[i]);
  if (has_bias) {
    out.condition_bias.resize(k_dim);
    for (std::size_t i = 0; i < k_dim; ++i) out.condition_bias[i] = float(bias[i]);
    out.bias_key = make_bias_key(resolved, loaded);
  }
  return out;
}

}  // namespace tela::model::dial
