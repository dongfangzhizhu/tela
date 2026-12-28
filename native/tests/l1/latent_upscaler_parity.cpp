#include "common/test_support.h"

#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/h3/config.h"
#include "models/h3/latent_upscaler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::require;
using namespace tela;

void verify_checkpoint(const fs::path& ckpt, cudaStream_t stream) {
  const auto cfg = model::LatentUpscaler::probe(ckpt);
  if (cfg.lbh2d) {
    require(cfg.in_channels == 24 && cfg.channels == 640 && cfg.embed_dim == 128 && cfg.embed_freq == 16 &&
                cfg.tier_dim == 32 && cfg.temporal_kernel == 5 && cfg.in_blocks.size() == 12 &&
                cfg.out_blocks.size() == 12,
            "LBH-2D checkpoint dims");
  } else {
    require(cfg.in_channels == 24 && cfg.channels == 512 && cfg.emb_channels == 64 && cfg.temporal_kernel == 5,
            "real checkpoint dims");
  }

  constexpr int k_t = 22, k_h1 = 24, k_w1 = 14, k_h2 = 48, k_w2 = 28;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> z_in(std::size_t(24) * k_t * k_h1 * k_w1);
  for (float& v : z_in) v = nd(rng);

  model::UpscaleExecOpts res16{};
  res16.force_resident = true;
  res16.force_slab = 16;
  const auto out_res16 = model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, res16, stream);

  model::UpscaleExecOpts str16{};
  str16.force_resident = false;
  str16.force_slab = 16;
  str16.force_host_tier = os::HostTier::disk;
  const auto out_str16 = model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, str16, stream);
  require(out_res16 == out_str16, "real checkpoint resident SLAB=16 vs streamed SLAB=16 0 ULP");

  model::UpscaleExecOpts res4{};
  res4.force_resident = true;
  res4.force_slab = 4;
  const auto out_res4 = model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, res4, stream);

  model::UpscaleExecOpts str4{};
  str4.force_resident = false;
  str4.force_slab = 4;
  str4.force_host_tier = os::HostTier::disk;
  const auto out_str4 = model::LatentUpscaler::upscale(ckpt, z_in, k_t, k_h1, k_w1, k_h2, k_w2, str4, stream);
  require(out_res4 == out_str4, "real checkpoint resident SLAB=4 vs streamed SLAB=4 0 ULP");

  double max_abs = 0.0, mse = 0.0, ref_max = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < out_res16.size(); ++i) {
    const double a = out_res16[i], b = out_str4[i];
    require(std::isfinite(a) && std::isfinite(b), "real checkpoint finite output");
    max_abs = std::max(max_abs, std::abs(a - b));
    mse += (a - b) * (a - b);
    ref_max = std::max(ref_max, std::abs(a));
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  mse /= double(out_res16.size());
  const double psnr = (mse > 0.0) ? (20.0 * std::log10(std::max(ref_max, 1e-6)) - 10.0 * std::log10(mse)) : 999.0;
  const double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-30));
  require(psnr >= 50.0 && cos_sim >= 0.99995, "real checkpoint SLAB=16 vs SLAB=4 parity");
  std::printf("PASS real checkpoint %s (%zu floats, SLAB16 vs SLAB4 psnr=%.2f dB cos=%.6f max=%.5f)\n",
              ckpt.filename().string().c_str(), out_res16.size(), psnr, cos_sim, max_abs);
}

std::vector<float> read_ref_bin(const fs::path& p, std::size_t count) {
  std::FILE* f = std::fopen(p.string().c_str(), "rb");
  require(f != nullptr, "open LBH-2D reference bin");
  std::vector<float> v(count);
  const std::size_t got = std::fread(v.data(), sizeof(float), count, f);
  std::fclose(f);
  require(got == count, "read LBH-2D reference bin size");
  return v;
}

void verify_lbh2d_reference(const fs::path& ckpt, cudaStream_t stream) {
  const char* in_env = std::getenv("TELA_LBH2D_REF_IN");
  const char* out_env = std::getenv("TELA_LBH2D_REF_OUT");
  if (!in_env || !*in_env || !out_env || !*out_env) return;
  constexpr int k_t = 3, k_h1 = 4, k_w1 = 6, k_h2 = 6, k_w2 = 9;
  const std::size_t in_n = std::size_t(24) * k_t * k_h1 * k_w1;
  const std::size_t out_n = std::size_t(24) * k_t * k_h2 * k_w2;
  const auto ref_in = read_ref_bin(in_env, in_n);
  const auto ref_out = read_ref_bin(out_env, out_n);
  model::UpscaleExecOpts o{};
  o.force_resident = true;
  o.force_slab = 16;
  const auto out = model::LatentUpscaler::upscale(ckpt, ref_in, k_t, k_h1, k_w1, k_h2, k_w2, o, stream);
  require(out.size() == out_n, "LBH-2D reference output size");
  double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_abs = 0.0, ref_max = 0.0;
  for (std::size_t i = 0; i < out_n; ++i) {
    require(std::isfinite(out[i]), "LBH-2D reference finite output");
    const double a = out[i], b = ref_out[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    diff2 += (a - b) * (a - b);
    max_abs = std::max(max_abs, std::abs(a - b));
    ref_max = std::max(ref_max, std::abs(b));
  }
  const double rel_l2 = std::sqrt(diff2 / std::max(nb, 1e-30));
  const double cos_sim = dot / std::sqrt(std::max(na * nb, 1e-30));
  std::printf("PASS LBH-2D PyTorch reference parity (rel_l2=%.5f cos=%.6f max_abs=%.5f ref_max=%.4f)\n", rel_l2, cos_sim,
              max_abs, ref_max);
  require(cos_sim >= 0.999 && rel_l2 <= 0.05, "LBH-2D PyTorch reference parity");
}

std::vector<fs::path> discover_checkpoints() {
  std::vector<fs::path> out;
  std::set<fs::path> seen;
  auto try_add = [&](const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) return;
    if (p.extension() != ".safetensors") return;
    const fs::path canon = fs::weakly_canonical(p, ec);
    if (!seen.insert(ec ? p : canon).second) return;
    try {
      (void)model::LatentUpscaler::probe(p);
      out.push_back(p);
    } catch (...) {
    }
  };
  if (const char* env = std::getenv("H3_LATENT_UPSCALER_TEST_CKPT"); env && *env) try_add(parse::path_from_utf8(env));
  for (const parse::ModelRoot& root : parse::model_search_roots()) {
    if (root.dir.empty()) continue;
    const fs::path dir = root.dir / "latent_upscale_models";
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) continue;
    for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
      if (ec) break;
      try_add(entry.path());
    }
  }
  return out;
}

}

int main() {
  const std::vector<fs::path> candidates = discover_checkpoints();
  if (candidates.empty()) return 77;
  gpu::Stream stream = gpu::Stream::create(true);
  for (const fs::path& p : candidates) {
    const auto cfg = model::LatentUpscaler::probe(p);
    verify_checkpoint(p, stream);
    if (cfg.lbh2d) verify_lbh2d_reference(p, stream);
  }
  return 0;
}
