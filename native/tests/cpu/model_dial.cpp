#include "check.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/h3/config.h"
#include "models/h3/dial.h"
#include "models/h3/options.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;

namespace {

using Spec = model::dial::Spec;

void write_dial(const fs::path& path, const std::vector<float>& shift, std::string family = "MiniMax H3",
                const std::vector<float>* bias = nullptr, Dtype dtype = Dtype::bf16) {
  fs::create_directories(path.parent_path());
  std::vector<__nv_bfloat16> bf(shift.size());
  std::vector<float> f32(shift.begin(), shift.end());
  for (std::size_t i = 0; i < bf.size(); ++i) bf[i] = __float2bfloat16_rn(shift[i]);

  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.push_back({"diffusion_model.token_refiner.dials_shift",
                     {.dtype = dtype,
                      .shape = {std::int64_t(shift.size())},
                      .data = dtype == Dtype::bf16 ? reinterpret_cast<const std::byte*>(bf.data())
                                                   : reinterpret_cast<const std::byte*>(f32.data()),
                      .bytes = dtype == Dtype::bf16 ? bf.size() * sizeof(__nv_bfloat16) : f32.size() * sizeof(float)}});
  if (bias) {
    std::vector<__nv_bfloat16> bfbias(bias->size());
    for (std::size_t i = 0; i < bfbias.size(); ++i) bfbias[i] = __float2bfloat16_rn((*bias)[i]);
    tensors.push_back({"diffusion_model.condition_proj.diff_b",
                       {.dtype = Dtype::bf16,
                        .shape = {std::int64_t(bias->size())},
                        .data = reinterpret_cast<const std::byte*>(bfbias.data()),
                        .bytes = bfbias.size() * sizeof(__nv_bfloat16)}});
    const std::pair<std::string, std::string> meta[] = {{"model_family", family}};
    write_safetensors(path, tensors, meta);
    return;
  }
  const std::pair<std::string, std::string> meta[] = {{"model_family", family}};
  write_safetensors(path, tensors, meta);
}

std::vector<float> ramp(float start, float step) {
  std::vector<float> v(model::hidden, 0.f);
  for (int i = 0; i < model::hidden; ++i) v[std::size_t(i)] = start + step * float(i);
  return v;
}

void test_parse() {
  const Spec win = model::dial::parse_spec("C:\\models\\dials\\motion.safetensors:1.25:hold", "dial");
  require(win.path == fs::path("C:\\models\\dials\\motion.safetensors") && win.strength == 1.25 && win.hold,
          "dial spec parses Windows paths and :strength:hold");
  const Spec bare = model::dial::parse_spec("motion:-2", "dial");
  require(bare.path == fs::path("motion") && bare.strength == -2.0, "bare dial name with negative strength");
  require(model::dial::parse_spec("none", "dial").clear && model::dial::parse_spec("off", "dial").clear,
          "dial none/off clears");
  require(!check::error_of([&] { (void)model::dial::parse_spec("motion:1:maybe", "dial"); }).empty(),
          "unknown dial hold token is rejected");
  require(!check::error_of([&] { (void)model::dial::parse_spec("motion:nan", "dial"); }).empty(),
          "non-finite dial strength is rejected");
}

void test_resolve_and_validate(const fs::path& dir) {
  const fs::path primary = dir / "dials";
  const fs::path fallback = dir / "loras" / "dials";
  write_dial(primary / "primary.safetensors", ramp(0.f, 0.01f));
  write_dial(fallback / "fallback.safetensors", ramp(0.1f, 0.01f));
  const parse::ModelRoot root{dir, "test"};
  require(model::dial::resolve_path("primary", std::span(&root, 1), false) == primary / "primary.safetensors",
          "bare dial resolves under dials/");
  require(model::dial::resolve_path("fallback", std::span(&root, 1), false) == fallback / "fallback.safetensors",
          "bare dial falls back to loras/dials/");
  const fs::path explicit_path = dir / "custom.safetensors";
  require(model::dial::resolve_path(explicit_path, std::span(&root, 1), false) == explicit_path,
          "explicit dial path bypasses root search");

  const auto loaded = model::dial::load(primary / "primary.safetensors");
  require(loaded.shift.size() == std::size_t(model::hidden), "dial loads hidden-size vector");
  require(std::abs(loaded.shift[7] - __bfloat162float(__float2bfloat16_rn(0.07f))) < 1e-9f,
          "dial BF16 values decode exactly");

  const fs::path wrong_family = dir / "wrong_family.safetensors";
  write_dial(wrong_family, ramp(0.f, 0.01f), "MOSS-Image");
  require(check::error_of([&] { (void)model::dial::load(wrong_family); }).find("model_family") != std::string::npos,
          "non-H3 dial family guard");

  const fs::path wrong_dtype = dir / "wrong_dtype.safetensors";
  write_dial(wrong_dtype, ramp(0.f, 0.01f), "MiniMax H3", nullptr, Dtype::f32);
  require(check::error_of([&] { (void)model::dial::load(wrong_dtype); }).find("BF16") != std::string::npos,
          "dial dtype guard");
}

void test_accumulation(const fs::path& dir) {
  const std::vector<float> a = ramp(0.f, 0.001f), b = ramp(0.5f, 0.002f);
  const fs::path pa = dir / "a.safetensors", pb = dir / "b.safetensors";
  write_dial(pa, a);
  write_dial(pb, b);
  const parse::ModelRoot root{dir, "test"};

  const std::vector<Spec> specs{{.path = pa, .strength = 1.5}, {.path = pb, .strength = -0.5}};
  const auto out = model::dial::build(specs, std::span(&root, 1), false);
  require(out.shift.size() == std::size_t(model::hidden), "combined dial has hidden-size shift");
  require(std::abs(out.shift[100] - (1.5f * __bfloat162float(__float2bfloat16_rn(a[100])) -
                                     0.5f * __bfloat162float(__float2bfloat16_rn(b[100])))) < 1e-5f,
          "dial strengths accumulate in double precision");
  require(out.condition_bias.empty() && out.bias_key.empty(), "shift-only dials do not force a weight reload");
}

void test_hold(const fs::path& dir) {
  std::vector<float> a(model::hidden, 0.f), b(model::hidden, 0.f);
  a[0] = 1.f;
  b[0] = 0.6f;
  b[1] = 0.8f;
  const fs::path pa = dir / "hold_a.safetensors", pb = dir / "hold_b.safetensors";
  write_dial(pa, a);
  write_dial(pb, b);
  const parse::ModelRoot root{dir, "test"};

  const std::vector<Spec> specs{{.path = pa, .strength = 1.0}, {.path = pb, .strength = 1.0, .hold = true}};
  const auto out = model::dial::build(specs, std::span(&root, 1), false);
  const double b0 = __bfloat162float(__float2bfloat16_rn(0.6f));
  const double b1 = __bfloat162float(__float2bfloat16_rn(0.8f));
  const double norm = b0 * b0 + b1 * b1;
  const double expected0 = 1.0 - b0 * b0 / norm + b0;
  const double expected1 = -b0 * b1 / norm + b1;
  require(std::abs(double(out.shift[0]) - expected0) < 1e-5 &&
              std::abs(double(out.shift[1]) - expected1) < 1e-5,
          "held dial keeps its direction and removes it from other dials");
}

void test_condition_bias(const fs::path& dir) {
  const std::vector<float> shift = ramp(0.f, 0.001f), bias = ramp(0.25f, 0.002f);
  const fs::path path = dir / "with_bias.safetensors";
  write_dial(path, shift, "MiniMax H3", &bias);
  const parse::ModelRoot root{dir, "test"};
  const std::vector<Spec> specs{{.path = path, .strength = -2.0}};
  const auto out = model::dial::build(specs, std::span(&root, 1), false);
  require(out.condition_bias.size() == std::size_t(model::hidden), "diff_b loads as a hidden-size vector");
  require(std::abs(out.condition_bias[10] + 2.f * __bfloat162float(__float2bfloat16_rn(bias[10]))) < 1e-5f,
          "diff_b accumulates with dial strength");
  require(!out.bias_key.empty(), "diff_b dial produces a reload key");
}

void test_options() {
  const std::span<const engine::OptionDef> defs = model::option_defs();
  const auto it = std::find_if(defs.begin(), defs.end(), [](const engine::OptionDef& d) { return d.key == "dial"; });
  require(it != defs.end() && it->kind == engine::OptionKind::model_asset &&
              it->http == engine::HttpPolicy::bare_model_id && it->repeatable && it->allow_colon_suffix &&
              std::string_view(it->model_subdir) == "dials",
          "dial is repeatable bare_model_id with colon suffix and dials/ subdir");

  const std::string_view append_pairs[] = {"dial=motion:1.5:hold", "dial=other:-0.5"};
  const model::Options one = model::parse(append_pairs);
  require(one.dials.size() == 2, "repeatable --dial appends specs (size=" +
                                     std::to_string(one.dials.size()) + ")");
  if (one.dials.size() == 2) {
    require(one.dials[0].strength == 1.5 && one.dials[0].hold && one.dials[1].strength == -0.5,
            "repeatable --dial appends specs (s0=" + std::to_string(one.dials[0].strength) +
                ", hold0=" + std::to_string(one.dials[0].hold) + ", s1=" +
                std::to_string(one.dials[1].strength) + ")");
  }
  const std::string_view clear_pairs[] = {"dial=motion:1.0", "dial=none"};
  const model::Options cleared = model::parse(clear_pairs);
  require(cleared.dials.empty(), "--dial none clears accumulated dials");
}

}  // namespace

int main() {
  return check::run("model_dial", [] {
    test_parse();
    check::ScratchDir scratch("model_dial");
    test_resolve_and_validate(scratch.dir);
    test_accumulation(scratch.dir);
    test_hold(scratch.dir);
    test_condition_bias(scratch.dir);
    test_options();
  });
}
