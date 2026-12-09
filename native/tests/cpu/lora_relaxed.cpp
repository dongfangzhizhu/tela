#include "check.h"
#include "lora_fixture.h"

#include "core/math.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

using namespace h3;
using namespace lora_fixture;
namespace fs = std::filesystem;

std::string capture_stderr(const std::function<void()>& call) {
  const fs::path file = check::scratch("lora_relaxed.stderr");
#ifdef _WIN32
  auto fd_dup = _dup;
  auto fd_dup2 = _dup2;
  auto fd_close = _close;
  auto fd_fileno = _fileno;
#else
  auto fd_dup = ::dup;
  auto fd_dup2 = ::dup2;
  auto fd_close = ::close;
  auto fd_fileno = ::fileno;
#endif
  std::fflush(stderr);
  const int saved = fd_dup(2);
  std::FILE* out = std::fopen(file.string().c_str(), "w");
  fd_dup2(fd_fileno(out), 2);
  try {
    call();
  } catch (...) {
    fd_dup2(saved, 2), fd_close(saved), std::fclose(out);
    throw;
  }
  fd_dup2(saved, 2), fd_close(saved), std::fclose(out);
  std::string text;
  {
    std::ifstream in(file);
    text.assign((std::istreambuf_iterator<char>(in)), {});
  }
  fs::remove(file);
  return text;
}

std::string err_of_open(const fs::path& path, const std::vector<lora::Linear>& linears) {
  return check::error_of([&] {
    const std::vector<lora::File> files = {{path, 1.f, lora::Apply::fold}};
    (void)lora::open(files, linears, model::lora_policy());
  });
}

lora::Stack open_fold(const fs::path& path, const std::vector<lora::Linear>& linears, float strength = 1.f) {
  const std::vector<lora::File> files = {{path, strength, lora::Apply::fold}};
  return lora::open(files, linears, model::lora_policy());
}

void test_peft_default_infix(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path path = dir / "peft_default.safetensors";
  std::vector<TensorBuf> bufs;
  add_f16_halves(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_A.default.weight", r, 7168, 1.f, 1.f);
  add_f16_halves(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_B.default.weight", 5376, r, 1.5f, -2.5f);
  add_alpha_f32(bufs, "diffusion_model.blocks.0.attn.out_proj.alpha", 4.f);
  add_bf16(bufs, "transformer_blocks.5.attn.to_q.lora_A.default.weight", r, 5376);
  add_bf16(bufs, "transformer_blocks.5.attn.to_q.lora_B.default.weight", 21504, r);
  write_tensors(path, bufs);

  const lora::Stack stack = open_fold(path, linears, 0.5f);
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
              expected_pair_bytes(5376, 7168, r),
          "PEFT .lora_A.default.weight must load the out_proj factors");
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.5.attn.qkv_proj") ==
              expected_pair_bytes(21504, 5376, r),
          "PEFT infix must compose with the transformer_blocks alias");

  const auto out_f = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj");
  require(out_f.size() == 1, "PEFT out_proj must yield one factor group");
  require(std::fabs(out_f[0].scale - (0.5f * 4.f / float(r))) < 1e-6f, "PEFT .alpha must scale as strength*alpha/rank");
  require(std::fabs(__bfloat162float(out_f[0].b[0]) - 1.5f) < 1e-3f &&
              std::fabs(__bfloat162float(out_f[0].b.back()) - (-2.5f)) < 1e-3f,
          "PEFT lora_B rows must be read from the .default adapter, unswapped");
  require(std::fabs(__bfloat162float(out_f[0].a[0]) - 1.f) < 1e-3f, "PEFT lora_A values must survive the load");
}

void test_peft_named_adapter(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 16;
  const fs::path path = dir / "peft_task.safetensors";
  std::vector<TensorBuf> bufs;
  add_f16_halves(bufs, "blocks.3.mlp.fc1.lora_A.task.weight", r, 5376, 0.25f, 0.5f);
  add_f16_halves(bufs, "blocks.3.mlp.fc1.lora_B.task.weight", 28672, r, 1.25f, -3.5f);
  add_alpha_f32(bufs, "blocks.3.mlp.fc1.alpha", 16.f);
  write_tensors(path, bufs);

  const lora::Stack stack = open_fold(path, linears);
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.3.mlp.fc1") ==
              expected_pair_bytes(28672, 5376, r),
          "a named PEFT adapter must load like .default");
  const auto fc1 = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.3.mlp.fc1");
  require(fc1.size() == 1 && std::fabs(fc1[0].scale - 1.f) < 1e-6f, "alpha == rank must give unit scale");
  require(std::fabs(__bfloat162float(fc1[0].a[0]) - 0.25f) < 1e-3f &&
              std::fabs(__bfloat162float(fc1[0].a.back()) - 0.5f) < 1e-3f,
          "named PEFT lora_A must keep its rows");
  require(std::fabs(__bfloat162float(fc1[0].b[0]) - 1.25f) < 1e-3f &&
              std::fabs(__bfloat162float(fc1[0].b.back()) - (-3.5f)) < 1e-3f,
          "a bare blocks.N.mlp.fc1 key must not swap the SwiGLU halves");
}

void test_peft_adapter_must_pair(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  const fs::path path = dir / "peft_unpaired.safetensors";
  std::vector<TensorBuf> bufs;
  add_bf16(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_A.default.weight", 8, 7168);
  write_tensors(path, bufs);
  const std::string err = err_of_open(path, linears);
  require(err.find(".lora_B.default.weight") != std::string::npos,
          "a .default lora_A must require the matching .default lora_B, got: " + err);
  require(err.find(".lora_B.weight") == std::string::npos,
          "a .default lora_A must not fall back to the bare lora_B, got: " + err);
}

void test_skip_unmapped_warns(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path path = dir / "mixed_modules.safetensors";
  std::vector<TensorBuf> bufs;
  add_bf16(bufs, "diffusion_model.audio_patch_proj.lora_A.default.weight", r, 64);
  add_bf16(bufs, "diffusion_model.audio_patch_proj.lora_B.default.weight", 64, r);
  add_bf16(bufs, "diffusion_model.video_patch_proj.lora_A.default.weight", r, 64);
  add_bf16(bufs, "diffusion_model.video_patch_proj.lora_B.default.weight", 64, r);
  add_bf16(bufs, "diffusion_model.final_layer.video_out.lora_A.default.weight", r, 64);
  add_bf16(bufs, "diffusion_model.final_layer.video_out.lora_B.default.weight", 64, r);
  add_bf16(bufs, "diffusion_model.blocks.0.adaln_proj.linear.lora_A.default.weight", r, 64);
  add_bf16(bufs, "diffusion_model.blocks.0.adaln_proj.linear.lora_B.default.weight", 64, r);
  add_bf16(bufs, "diffusion_model.blocks.0.mlp.fc1.lora_A.default.weight", r, 5376);
  add_bf16(bufs, "diffusion_model.blocks.0.mlp.fc1.lora_B.default.weight", 28672, r);
  add_bf16(bufs, "diffusion_model.blocks.0.mlp.fc2.lora_A.default.weight", r, 14336);
  add_bf16(bufs, "diffusion_model.blocks.0.mlp.fc2.lora_B.default.weight", 5376, r);
  write_tensors(path, bufs);

  lora::Stack stack{};
  const std::string log = capture_stderr([&] { stack = open_fold(path, linears); });
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.mlp.fc1") ==
              expected_pair_bytes(28672, 5376, r),
          "supported DiT linears must load alongside unsupported modules");
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.mlp.fc2") ==
              expected_pair_bytes(5376, 14336, r),
          "every supported linear of a partially mapped LoRA must load");
  for (std::string_view key : {"diffusion_model.audio_patch_proj", "diffusion_model.video_patch_proj",
                               "diffusion_model.final_layer.video_out",
                               "diffusion_model.blocks.0.adaln_proj.linear"})
    require(lora::factor_bytes(stack, lora::Apply::fold, key) == 0, "unmapped module must not claim factors: " +
                                                                       std::string(key));
  require(log.find("tela: warning:") != std::string::npos, "partial LoRA must warn, got: " + log);
  require(log.find("skipped 8 adapter tensor(s)") != std::string::npos,
          "the warning must count every skipped tensor, got: " + log);
  require(log.find(path.string()) != std::string::npos, "the warning must name the file, got: " + log);
  require(log.find("audio_patch_proj") != std::string::npos, "the warning must name the first skipped key, got: " + log);
}

void test_zero_mapped_fails(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path path = dir / "wrong_arch.safetensors";
  std::vector<TensorBuf> bufs;
  add_bf16(bufs, "diffusion_model.audio_patch_proj.lora_A.default.weight", r, 64);
  add_bf16(bufs, "diffusion_model.audio_patch_proj.lora_B.default.weight", 64, r);
  add_bf16(bufs, "diffusion_model.final_layer.video_out.lora_A.default.weight", r, 64);
  add_bf16(bufs, "diffusion_model.final_layer.video_out.lora_B.default.weight", 64, r);
  write_tensors(path, bufs);

  std::string err;
  const std::string log = capture_stderr([&] { err = err_of_open(path, linears); });
  require(err.find("none of the 4 adapter tensors") != std::string::npos,
          "a LoRA with zero mapped tensors must still throw, got: " + err);
  require(err.find("targets a different architecture") != std::string::npos,
          "the zero-mapped error must explain the mismatch, got: " + err);
  require(log.empty(), "a rejected LoRA must not also emit a skip warning, got: " + log);
}

void test_clean_file_is_silent(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path path = dir / "clean.safetensors";
  std::vector<TensorBuf> bufs;
  add_bf16(bufs, "lora_unet_blocks_7_attn_out_proj.lora_down.weight", r, 7168);
  add_bf16(bufs, "lora_unet_blocks_7_attn_out_proj.lora_up.weight", 5376, r);
  write_tensors(path, bufs);

  lora::Stack stack{};
  const std::string log = capture_stderr([&] { stack = open_fold(path, linears); });
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.7.attn.out_proj") ==
              expected_pair_bytes(5376, 7168, r),
          "a fully mapped Kohya file must load");
  require(log.empty(), "a fully mapped LoRA must not warn, got: " + log);
}

void test_single_skip_names_first_key(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path path = dir / "one_extra.safetensors";
  std::vector<TensorBuf> bufs;
  add_bf16(bufs, "lora_unet_blocks_7_attn_out_proj.lora_down.weight", r, 7168);
  add_bf16(bufs, "lora_unet_blocks_7_attn_out_proj.lora_up.weight", 5376, r);
  add_bf16(bufs, "lora_unet_audio_patch_proj.lora_down.weight", r, 64);
  add_bf16(bufs, "lora_unet_audio_patch_proj.lora_up.weight", 64, r);
  write_tensors(path, bufs);

  lora::Stack stack{};
  const std::string log = capture_stderr([&] { stack = open_fold(path, linears); });
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.7.attn.out_proj") ==
              expected_pair_bytes(5376, 7168, r),
          "one unsupported module must not sink a valid Kohya file");
  require(log.find("skipped 2 adapter tensor(s)") != std::string::npos,
          "lora_down and lora_up of one module count as two skipped tensors, got: " + log);
  require(log.find("first: lora_unet_audio_patch_proj") != std::string::npos,
          "the warning must name the first skipped key, got: " + log);
}

void test_kohya_and_peft_stack(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path kohya = dir / "stack_kohya.safetensors";
  const fs::path peft = dir / "stack_peft.safetensors";
  {
    std::vector<TensorBuf> bufs;
    add_bf16(bufs, "lora_unet_blocks_0_attn_out_proj.lora_down.weight", r, 7168);
    add_bf16(bufs, "lora_unet_blocks_0_attn_out_proj.lora_up.weight", 5376, r);
    write_tensors(kohya, bufs);
  }
  {
    std::vector<TensorBuf> bufs;
    add_bf16(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_A.default.weight", r, 7168);
    add_bf16(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_B.default.weight", 5376, r);
    write_tensors(peft, bufs);
  }
  const std::vector<lora::File> files = {{kohya, 1.f, lora::Apply::fold}, {peft, 0.5f, lora::Apply::fold}};
  const lora::Stack stack = lora::open(files, linears, model::lora_policy());
  require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
              2 * expected_pair_bytes(5376, 7168, r),
          "a Kohya file and a PEFT file must both contribute to the same linear");
  const auto factors = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj");
  require(factors.size() == 2, "both stack entries must survive");
  require(std::fabs(factors[0].scale - 1.f) < 1e-6f && std::fabs(factors[1].scale - 0.5f) < 1e-6f,
          "each stack entry must keep its own strength");
}

void test_peft_alpha_pairs_with_infix(const fs::path& dir, const std::vector<lora::Linear>& linears) {
  using check::require;
  constexpr std::int64_t r = 8;
  const fs::path good = dir / "peft_alpha_ok.safetensors";
  {
    std::vector<TensorBuf> bufs;
    add_bf16(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_A.default.weight", r, 7168);
    add_bf16(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_B.default.weight", 5376, r);
    add_alpha_f32(bufs, "diffusion_model.blocks.0.attn.out_proj.alpha", 8.f);
    write_tensors(good, bufs);
    const lora::Stack stack = open_fold(good, linears);
    const auto factors = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj");
    require(factors.size() == 1 && std::fabs(factors[0].scale - 1.f) < 1e-6f,
            ".alpha must resolve against a PEFT-infix lora_A");
  }
  const fs::path bad = dir / "peft_alpha_orphan.safetensors";
  {
    std::vector<TensorBuf> bufs;
    add_bf16(bufs, "diffusion_model.blocks.0.attn.out_proj.lora_B.default.weight", 5376, r);
    add_alpha_f32(bufs, "diffusion_model.blocks.0.attn.out_proj.alpha", 8.f);
    write_tensors(bad, bufs);
    const std::string err = err_of_open(bad, linears);
    require(err.find("has no lora_A or lora_down") != std::string::npos,
            "an .alpha with no PEFT lora_A must throw, got: " + err);
  }
}

}

int main() {
  return check::run("lora_relaxed", [] {
    const check::ScratchDir tmp("lora_relaxed");
    const std::vector<lora::Linear> linears = model::linears();
    test_peft_default_infix(tmp.dir, linears);
    test_peft_named_adapter(tmp.dir, linears);
    test_peft_adapter_must_pair(tmp.dir, linears);
    test_skip_unmapped_warns(tmp.dir, linears);
    test_zero_mapped_fails(tmp.dir, linears);
    test_clean_file_is_silent(tmp.dir, linears);
    test_single_skip_names_first_key(tmp.dir, linears);
    test_kohya_and_peft_stack(tmp.dir, linears);
    test_peft_alpha_pairs_with_infix(tmp.dir, linears);
  });
}
