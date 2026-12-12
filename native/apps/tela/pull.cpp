#include "pull.h"

#include "cli.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli::pull {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_default_endpoint = "https://huggingface.co";
constexpr std::string_view k_tela_repo = "sfumato-ai/tela-models";
constexpr std::string_view k_minimax_license = "MiniMax Model License";
constexpr std::string_view k_apache_license = "Apache-2.0";

std::string normalize_quant(std::string_view key, std::string_view val) {
  const std::string low = parse::ascii_lower(parse::trim(val));
  if (low == "nvfp4" || low == "w4a8" || low == "int4" || low == "int8") {
    return low == "int4" ? std::string("w4a8") : low;
  }
  throw std::runtime_error(std::format("pull: unsupported --quant {}='{}' (wanted nvfp4, w4a8, or int8)", key, val));
}

int probe_gpu_cc(int device) noexcept {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return 89;
  }
  return prop.major * 10 + prop.minor;
}

std::string text_encoder_file(std::string_view quant) {
  if (quant == "nvfp4") return "qwen3vl_32b_minimax_h3_nvfp4.safetensors";
  if (quant == "int8") return "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
  return "qwen3vl_32b_minimax_h3_int4.safetensors";
}

std::string dit_ckpt_file(std::string_view stem, std::string_view quant) {
  if (quant == "nvfp4") return std::string(stem) + "_nvfp4.safetensors";
  if (quant == "int8") return std::string(stem) + "_int8_convrot.safetensors";
  return std::string(stem) + "_int4.safetensors";
}

void append_base_video_stack(std::vector<Asset>& out, std::string_view text_quant) {
  const std::string text_file = text_encoder_file(text_quant);
  out.push_back({"text", std::string(k_tela_repo), "text_encoders/" + text_file, "text_encoders", text_file, {},
                 std::string(k_apache_license)});
  out.push_back({"video-vae-enc", std::string(k_tela_repo), "vae/minimax_h3_video_vae_fp16.safetensors", "vae",
                 "minimax_h3_video_vae_fp16.safetensors", {}, std::string(k_minimax_license)});
  out.push_back({"video-vae-dec", std::string(k_tela_repo), "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae",
                 "minimax_h3_video_vae_int8_convrot.safetensors", {}, std::string(k_minimax_license)});
  out.push_back({"audio-vae", std::string(k_tela_repo), "vae/minimax_h3_audio_vae_fp32.safetensors", "vae",
                 "minimax_h3_audio_vae_fp32.safetensors", {}, std::string(k_minimax_license)});
}

std::string resolve_endpoint(const PullOptions& opts) {
  if (!opts.endpoint.empty()) return opts.endpoint;
  if (const char* env = std::getenv("HF_ENDPOINT"); env && *env) return std::string(env);
  return std::string(k_default_endpoint);
}

std::string asset_url(std::string_view endpoint, const Asset& a) {
  std::string base(endpoint);
  while (!base.empty() && base.back() == '/') base.pop_back();
  return base + "/" + a.repo + "/resolve/main/" + a.remote_path;
}

}

std::string select_default_quant(int cc) noexcept {
  return cc >= 120 ? "nvfp4" : "w4a8";
}

std::vector<std::string_view> recipe_names() noexcept {
  return {"ref2va", "fl2va", "viggle-remake", "image", "pi-h3"};
}

std::vector<Asset> resolve_recipe(std::string_view recipe, std::string_view dit_quant, std::string_view text_quant) {
  const std::string r = parse::ascii_lower(parse::trim(recipe));
  const std::string dq = normalize_quant("dit", dit_quant);
  const std::string tq = normalize_quant("text", text_quant);
  std::vector<Asset> out;
  if (r == "ref2va") {
    append_base_video_stack(out, tq);
    const std::string ckpt = dit_ckpt_file("minimax_h3_ref2va", dq);
    out.push_back({"dit", std::string(k_tela_repo), "diffusion_models/" + ckpt, "diffusion_models", ckpt, {},
                   std::string(k_minimax_license)});
    out.push_back({"lora", std::string(k_tela_repo), "loras/pika_h3_6step_lora.safetensors", "loras",
                   "pika_h3_6step_lora.safetensors", {}, std::string(k_minimax_license)});
  } else if (r == "fl2va") {
    append_base_video_stack(out, tq);
    const std::string ckpt = dit_ckpt_file("minimax_h3_fl2va", dq);
    out.push_back({"dit", std::string(k_tela_repo), "diffusion_models/" + ckpt, "diffusion_models", ckpt, {},
                   std::string(k_minimax_license)});
    out.push_back({"lora", std::string(k_tela_repo), "loras/lightx2v_h3_turbo_lora.safetensors", "loras",
                   "lightx2v_h3_turbo_lora.safetensors", {}, std::string(k_apache_license)});
  } else if (r == "viggle-remake") {
    append_base_video_stack(out, tq);
    const std::string ckpt = dit_ckpt_file("viggle_remake_swap", dq);
    out.push_back({"dit", std::string(k_tela_repo), "diffusion_models/" + ckpt, "diffusion_models", ckpt, {},
                   std::string(k_minimax_license)});
  } else if (r == "image") {
    const std::string text_file = text_encoder_file(tq);
    out.push_back({"text", std::string(k_tela_repo), "text_encoders/" + text_file, "text_encoders", text_file, {},
                   std::string(k_apache_license)});
    out.push_back({"image-vae", std::string(k_tela_repo), "vae/minimax_h3_image_vae_fp16.safetensors", "vae",
                   "minimax_h3_image_vae_fp16.safetensors", {}, std::string(k_minimax_license)});
    const std::string ckpt = dit_ckpt_file("minimax_h3_image", dq);
    out.push_back({"dit", std::string(k_tela_repo), "diffusion_models/" + ckpt, "diffusion_models", ckpt, {},
                   std::string(k_minimax_license)});
  } else if (r == "pi-h3") {
    append_base_video_stack(out, tq);
    const std::string ckpt = dit_ckpt_file("minimax_h3_fl2va_pruned", "int8");
    out.push_back({"dit", std::string(k_tela_repo), "diffusion_models/" + ckpt, "diffusion_models", ckpt, {},
                   std::string(k_minimax_license)});
    out.push_back({"dwd-adapter", std::string(k_tela_repo),
                   "diffusion_models/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", "diffusion_models",
                   "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", {}, std::string(k_minimax_license)});
  } else {
    throw std::runtime_error("pull: unknown recipe '" + std::string(recipe) +
                             "' (wanted ref2va, fl2va, viggle-remake, image, or pi-h3)");
  }
  return out;
}

std::string sha256_hex(std::span<const std::uint8_t> data) {
  tela::Sha256 ctx;
  ctx.update(data.data(), data.size());
  return ctx.hex();
}

std::string sha256_file_hex(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot open " + parse::utf8_from_path(path) + " for SHA-256");
  tela::Sha256 ctx;
  std::array<std::uint8_t, 64 * 1024> chunk{};
  while (in) {
    in.read(reinterpret_cast<char*>(chunk.data()), std::streamsize(chunk.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) ctx.update(chunk.data(), std::size_t(got));
  }
  return ctx.hex();
}

PullOptions parse_args(const std::vector<std::string>& args) {
  PullOptions opts;
  for (std::size_t i = 0; i < args.size();) {
    const std::string& raw = args[i];
    if (!raw.starts_with("--")) {
      if (!opts.recipe.empty()) usage("pull: unexpected positional argument '" + raw + "'");
      opts.recipe = raw;
      ++i;
      continue;
    }
    const std::size_t eq_pos = raw.find('=');
    const std::string key =
        parse::ascii_lower(eq_pos == std::string::npos ? raw.substr(2) : raw.substr(2, eq_pos - 2));
    auto need = [&]() -> std::string {
      if (eq_pos != std::string::npos) return raw.substr(eq_pos + 1);
      if (i + 1 >= args.size()) usage("pull: --" + key + " requires a value");
      return args[++i];
    };
    if (key == "models") {
      opts.models_dir = parse::path_from_utf8(need());
    } else if (key == "endpoint") {
      opts.endpoint = need();
    } else if (key == "device") {
      opts.device = parse_flag_int<int>(key, need());
    } else if (key == "dry-run") {
      opts.dry_run = eq_pos != std::string::npos ? parse::toggle(key, raw.substr(eq_pos + 1)) : true;
    } else if (key == "offline") {
      opts.offline = eq_pos != std::string::npos ? parse::toggle(key, raw.substr(eq_pos + 1)) : true;
    } else if (key == "list") {
      opts.list_only = true;
    } else if (key == "quant" || key == "format") {
      const std::string val = need();
      const auto [part, q, has_eq] = parse::split_pair(val, true);
      if (!has_eq) {
        opts.dit_quant = normalize_quant("dit", val);
      } else if (part == "dit") {
        opts.dit_quant = normalize_quant("dit", q);
      } else if (part == "text") {
        opts.text_quant = normalize_quant("text", q);
      } else {
        throw std::runtime_error("pull: --quant supports dit=... or text=..., got '" + val + "'");
      }
    } else {
      usage("pull: unknown option '--" + key + "'");
    }
    ++i;
  }
  return opts;
}

int execute(const PullOptions& opts, int cc_override) {
  if (opts.list_only) {
    for (std::string_view name : recipe_names()) std::printf("%.*s\n", int(name.size()), name.data());
    return 0;
  }
  if (opts.recipe.empty()) usage("pull: missing <recipe> (try --list or `tela pull ref2va`)");

  const int cc = cc_override > 0 ? cc_override : probe_gpu_cc(opts.device);
  const std::string def_q = select_default_quant(cc);
  const std::string dq = opts.dit_quant.empty() ? def_q : opts.dit_quant;
  const std::string tq = opts.text_quant.empty() ? def_q : opts.text_quant;
  const std::vector<Asset> assets = resolve_recipe(opts.recipe, dq, tq);

  const fs::path root = parse::resolve_models_dir(opts.models_dir);
  const std::string endpoint = resolve_endpoint(opts);

  std::printf("tela pull %s (sm_%d -> dit=%s, text=%s, root=%s)\n", opts.recipe.c_str(), cc, dq.c_str(), tq.c_str(),
              parse::utf8_from_path(root).c_str());
  for (const Asset& a : assets) {
    const fs::path dst = root / a.subdir / a.filename;
    const bool present = fs::is_regular_file(dst);
    std::printf("  [%-13s] %-52s (%s) %s\n", a.role.c_str(), a.filename.c_str(), a.license.c_str(),
                present ? "[present]" : "[missing]");
  }
  if (opts.dry_run) return 0;

  for (const Asset& a : assets) {
    const fs::path dst = root / a.subdir / a.filename;
    if (fs::is_regular_file(dst)) {
      if (!a.sha256.empty()) {
        const std::string got = sha256_file_hex(dst);
        if (got != a.sha256)
          throw std::runtime_error("pull: SHA-256 mismatch for existing " + a.filename + " (got " + got + ")");
      }
      continue;
    }
    if (opts.offline) {
      throw std::runtime_error("pull: --offline set and missing asset: " + parse::utf8_from_path(dst));
    }
    fs::create_directories(dst.parent_path());
    fs::path part = dst;
    part.concat(".part");
    const std::string url = asset_url(endpoint, a);
    const std::vector<std::string> cmd = {
        "curl", "-fL", "--retry", "3", "-C", "-", "-o", parse::utf8_from_path(part), url};
    os::Process proc(cmd, false, true, true);
    const std::vector<std::uint8_t> raw = proc.read_all();
    const std::string out(raw.begin(), raw.end());
    const int rc = proc.finish();
    if (rc != 0)
      throw std::runtime_error("pull: download failed for " + url + " (exit " + std::to_string(rc) + "): " + out);
    if (!a.sha256.empty()) {
      const std::string got = sha256_file_hex(part);
      if (got != a.sha256) {
        std::error_code ec;
        fs::remove(part, ec);
        throw std::runtime_error("pull: SHA-256 mismatch for " + a.filename + " (expected " + a.sha256 + ", got " +
                                 got + ")");
      }
    }
    os::atomic_replace(part, dst);
  }
  return 0;
}

int run(const std::vector<std::string>& args) {
  return execute(parse_args(args));
}

}
