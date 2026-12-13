#include "pull.h"

#include "cli.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace tela::cli::pull {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_default_endpoint = "https://huggingface.co";
constexpr std::string_view k_comfy_h3 = "Comfy-Org/MiniMax-H3";
constexpr std::string_view k_comfy_h3_img = "Comfy-Org/MiniMax-H3-Image";
constexpr std::string_view k_h3_int4 = "sfumato-ai/MiniMax-H3-INT4";
constexpr std::string_view k_h3_nvfp4 = "sfumato-ai/MiniMax-H3-NVFP4";
constexpr std::string_view k_anyflow2 = "sfumato-ai/AnyFlow2-H3-safetensors";
constexpr std::string_view k_ostris_vae = "ostris/ostris_h3_image_vae";
constexpr std::string_view k_viggle_int8 = "Viggle/Viggle-Remake";
constexpr std::string_view k_viggle_int4 = "sfumato-ai/Viggle-Remake-INT4";
constexpr std::string_view k_viggle_nvfp4 = "sfumato-ai/Viggle-Remake-NVFP4";
constexpr std::string_view k_pih3 = "Lakonik/pi-H3";

std::string normalize_quant(std::string_view q) {
  const std::string low = parse::ascii_lower(q);
  if (low == "nvfp4" || low == "w4a8" || low == "int4" || low == "int8") return low;
  throw std::runtime_error("pull: unsupported quant '" + std::string(q) + "' (expected nvfp4, w4a8, int4, or int8)");
}

int probe_gpu_cc(int device) {
  if (device < 0) throw std::runtime_error("pull: --device must be 0 or more");
  int count = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&count);
  if (cnt_err != cudaSuccess) {
    (void)cudaGetLastError();
    return 89;
  }
  if (device >= count)
    throw std::runtime_error("pull: --device " + std::to_string(device) + " out of range (found " +
                             std::to_string(count) + " CUDA device(s))");
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error("pull: failed to query CUDA device " + std::to_string(device));
  }
  return prop.major * 10 + prop.minor;
}

Asset make_text_encoder(std::string_view tq) {
  if (tq == "nvfp4") {
    return {"text_encoder", std::string(k_comfy_h3), "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "Apache-2.0", {}};
  }
  if (tq == "w4a8" || tq == "int4") {
    return {"text_encoder", std::string(k_h3_int4), "text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors",
            "text_encoders", "qwen3vl_32b_minimax_h3_int4.safetensors", "Apache-2.0", {}};
  }
  return {"text_encoder", std::string(k_comfy_h3), "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
          "text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "Apache-2.0", {}};
}

Asset make_dit(std::string_view variant, std::string_view dq) {
  if (variant == "viggle-remake") {
    if (dq == "nvfp4")
      return {"dit", std::string(k_viggle_nvfp4), "dit/viggle-remake-swap-nvfp4.safetensors", "diffusion_models",
              "viggle-remake-swap-nvfp4.safetensors", "Viggle", {}};
    if (dq == "w4a8" || dq == "int4")
      return {"dit", std::string(k_viggle_int4), "dit/viggle-remake-swap-int4.safetensors", "diffusion_models",
              "viggle-remake-swap-int4.safetensors", "Viggle", {}};
    return {"dit", std::string(k_viggle_int8), "int8/viggle_remake_swap_pruned_int8_convrot.safetensors",
            "diffusion_models", "viggle_remake_swap_pruned_int8_convrot.safetensors", "Viggle", {}};
  }
  if (dq == "nvfp4") {
    const std::string fname = "minimax-h3-" + std::string(variant) + "-nvfp4.safetensors";
    return {"dit", std::string(k_h3_nvfp4), "dit/" + fname, "diffusion_models", fname, "MiniMax-H3", {}};
  }
  if (dq == "w4a8" || dq == "int4") {
    const std::string fname = "minimax-h3-" + std::string(variant) + "-int4.safetensors";
    return {"dit", std::string(k_h3_int4), "dit/" + fname, "diffusion_models", fname, "MiniMax-H3", {}};
  }
  const std::string repo = (variant == "image") ? std::string(k_comfy_h3_img) : std::string(k_comfy_h3);
  const std::string fname = "minimax_h3_" + std::string(variant) + "_pruned_int8_convrot.safetensors";
  return {"dit", repo, "diffusion_models/" + fname, "diffusion_models", fname, "MiniMax-H3", {}};
}

bool is_hex64(std::string_view s) noexcept {
  if (s.size() != 64) return false;
  for (unsigned char c : s)
    if (!std::isxdigit(c)) return false;
  return true;
}

void refuse_symlink(const fs::path& p) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(p, ec);
  if (!ec && fs::is_symlink(st))
    throw std::runtime_error("pull: refusing symlink path: " + parse::utf8_from_path(p));
}

std::string fetch_remote_sha256(const std::string& url) {
  const std::vector<std::string> cmd = {
      "curl", "-fsSLI", "--proto", "=https", "--proto-redir", "=https", "-g", "--", url};
  os::Process proc(cmd, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int rc = proc.finish();
  if (rc != 0)
    throw std::runtime_error("pull: failed to query remote SHA-256 headers for " + url + " (exit " +
                             std::to_string(rc) + ")");
  const std::string headers(raw.begin(), raw.end());
  const std::string digest = parse_hf_etag_sha256(headers);
  if (digest.empty())
    throw std::runtime_error("pull: missing SHA-256 digest (X-Linked-Etag) for " + url + "; refusing unverified download");
  return digest;
}

void print_pull_help() {
  std::printf(
      "usage: tela pull <recipe> [--quant dit=<nvfp4|w4a8|int4|int8>] [--quant text=<nvfp4|w4a8|int4|int8>]\n"
      "                 [--models <dir>] [--device <n>] [--endpoint <https://...>] [--dry-run] [--offline]\n"
      "       tela pull --list\n"
      "recipes: ref2va, fl2va, viggle-remake, image, pi-h3\n");
}

}

std::vector<std::string_view> recipe_names() {
  return {"ref2va", "fl2va", "viggle-remake", "image", "pi-h3"};
}

std::string select_default_quant(int cc) {
  if (cc >= 120) return "nvfp4";
  if (cc >= 86) return "w4a8";
  return "int8";
}

std::string validate_endpoint(std::string_view raw) {
  const std::string_view trimmed = parse::trim(raw);
  if (trimmed.empty()) return std::string(k_default_endpoint);
  if (trimmed.front() == '-')
    throw std::runtime_error("pull: --endpoint must be an https:// URL, not a flag");
  for (unsigned char ch : trimmed) {
    if (ch <= 0x20 || ch == 0x7F)
      throw std::runtime_error("pull: --endpoint must not contain whitespace or control characters");
  }
  const std::string low = parse::ascii_lower(trimmed);
  if (!low.starts_with("https://") || trimmed.size() <= 8)
    throw std::runtime_error("pull: --endpoint must start with https:// (got '" + std::string(trimmed) + "')");
  std::string out(trimmed);
  while (out.size() > 8 && out.back() == '/') out.pop_back();
  return out;
}

std::string resolve_endpoint(const PullOptions& opts) {
  if (!opts.endpoint.empty()) return validate_endpoint(opts.endpoint);
  if (const std::string env = os::env_var("HF_ENDPOINT"); !env.empty()) return validate_endpoint(env);
  return std::string(k_default_endpoint);
}

std::string asset_url(std::string_view endpoint, const Asset& asset) {
  std::string ep = validate_endpoint(endpoint);
  return ep + "/" + asset.repo + "/resolve/main/" + asset.remote_path;
}

std::string parse_hf_etag_sha256(std::string_view headers) {
  std::string found;
  std::size_t pos = 0;
  while (pos < headers.size()) {
    const std::size_t nl = headers.find('\n', pos);
    const std::string_view line = parse::trim(headers.substr(pos, nl == std::string_view::npos ? nl : nl - pos));
    pos = (nl == std::string_view::npos) ? headers.size() : nl + 1;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    const std::string key = parse::ascii_lower(parse::trim(line.substr(0, colon)));
    if (key != "x-linked-etag" && key != "etag") continue;
    std::string_view val = parse::trim(line.substr(colon + 1));
    if (val.starts_with("W/") || val.starts_with("w/")) val.remove_prefix(2);
    if (val.size() >= 2 && val.front() == '"' && val.back() == '"') val = val.substr(1, val.size() - 2);
    if (is_hex64(val)) found = parse::ascii_lower(val);
  }
  return found;
}

std::vector<Asset> resolve_recipe(std::string_view recipe, std::string_view dit_quant, std::string_view text_quant) {
  const std::string r = parse::ascii_lower(recipe);
  const std::string dq = normalize_quant(dit_quant);
  const std::string tq = normalize_quant(text_quant);
  const Asset video_vae_int8 = {"video_vae", std::string(k_comfy_h3), "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                                "vae", "minimax_h3_video_vae_int8_convrot.safetensors", "MiniMax-H3", {}};
  const Asset audio_vae = {"audio_vae", std::string(k_comfy_h3), "vae/minimax_h3_audio_vae_fp32.safetensors",
                           "vae", "minimax_h3_audio_vae_fp32.safetensors", "MIT", {}};
  const Asset image_vae = {"image_vae", std::string(k_ostris_vae), "ostris_h3_image_vae_fp16.safetensors",
                           "vae", "ostris_h3_image_vae_fp16.safetensors", "Apache-2.0", {}};

  if (r == "ref2va") {
    return {
        make_dit("ref2va", dq),
        make_text_encoder(tq),
        video_vae_int8,
        audio_vae,
        {"lora", std::string(k_anyflow2), "anyflow2_h3_ref2va_33b_4step_bf16.safetensors", "loras",
         "anyflow2_h3_ref2va_33b_4step_bf16.safetensors", "Apache-2.0", {}},
    };
  }
  if (r == "fl2va") {
    return {
        make_dit("fl2va", dq),
        make_text_encoder(tq),
        video_vae_int8,
        audio_vae,
        {"lora", std::string(k_comfy_h3), "loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
         "loras", "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", "Apache-2.0", {}},
    };
  }
  if (r == "viggle-remake") {
    return {make_dit("viggle-remake", dq), make_text_encoder(tq), video_vae_int8, audio_vae};
  }
  if (r == "image") {
    return {make_dit("image", dq), make_text_encoder(tq), image_vae};
  }
  if (r == "pi-h3") {
    return {
        make_dit("fl2va", dq),
        make_text_encoder(tq),
        audio_vae,
        {"dwd_adapter", std::string(k_pih3), "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", "loras",
         "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors", "Apache-2.0", {}},
    };
  }
  throw std::runtime_error("pull: unknown recipe '" + std::string(recipe) +
                           "' (expected ref2va, fl2va, viggle-remake, image, or pi-h3)");
}

std::string sha256_file_hex(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("pull: cannot open " + parse::utf8_from_path(path));
  Sha256 h;
  std::array<char, 65536> buf{};
  while (in.read(buf.data(), std::streamsize(buf.size())) || in.gcount() > 0)
    h.update(buf.data(), std::size_t(in.gcount()));
  if (in.bad()) throw std::runtime_error("pull: I/O error reading " + parse::utf8_from_path(path));
  return h.hex();
}

PullOptions parse_args(const std::vector<std::string>& args) {
  PullOptions opts;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a == "-h" || a == "--help") {
      opts.help_only = true;
      continue;
    }
    if (!a.starts_with("--")) {
      if (!opts.recipe.empty()) usage("pull: unexpected extra argument '" + a + "'");
      opts.recipe = a;
      continue;
    }
    std::string raw = a.substr(2);
    std::optional<std::string> eq;
    if (const std::size_t p = raw.find('='); p != std::string::npos) {
      eq = raw.substr(p + 1);
      raw.resize(p);
    }
    auto need = [&]() -> std::string {
      if (eq) return *eq;
      if (i + 1 >= args.size()) usage("pull: missing value for --" + raw);
      return args[++i];
    };
    auto flag_val = [&]() -> bool {
      if (!eq) return true;
      return parse::toggle(raw, *eq);
    };
    if (raw == "dry-run") {
      opts.dry_run = flag_val();
    } else if (raw == "offline") {
      opts.offline = flag_val();
    } else if (raw == "list") {
      opts.list_only = flag_val();
    } else if (raw == "models") {
      opts.models_dir = parse::path_from_utf8(need());
    } else if (raw == "endpoint") {
      opts.endpoint = validate_endpoint(need());
    } else if (raw == "device") {
      opts.device = parse_flag_int<int>("device", need());
      if (opts.device < 0) usage("pull: --device must be 0 or more");
    } else if (raw == "quant") {
      const std::string v = need();
      const std::size_t p = v.find('=');
      if (p == std::string::npos || p == 0 || p + 1 == v.size())
        usage("pull: --quant must be <dit|text>=<nvfp4|w4a8|int4|int8>");
      const std::string part = parse::ascii_lower(v.substr(0, p));
      const std::string q = normalize_quant(v.substr(p + 1));
      if (part == "dit") opts.dit_quant = q;
      else if (part == "text") opts.text_quant = q;
      else usage("pull: --quant part must be 'dit' or 'text', got '" + part + "'");
    } else {
      usage("pull: unknown flag --" + raw);
    }
  }
  return opts;
}

int execute(const PullOptions& opts, int cc_override) {
  if (opts.help_only) {
    print_pull_help();
    return 0;
  }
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

  const fs::path root = parse::writable_models_dir(opts.models_dir);
  if (root.empty())
    throw std::runtime_error("pull: cannot determine writable models directory (pass --models <dir> or set TELA_MODELS)");
  const std::string endpoint = resolve_endpoint(opts);

  std::printf("tela pull %s (sm_%d -> dit=%s, text=%s, root=%s)\n", opts.recipe.c_str(), cc, dq.c_str(), tq.c_str(),
              parse::utf8_from_path(root).c_str());
  for (const Asset& a : assets) {
    const fs::path dst = root / a.subdir / a.filename;
    refuse_symlink(dst);
    std::error_code ec;
    const bool present = fs::is_regular_file(dst, ec) && !ec;
    std::printf("  [%-13s] %-54s (%s) %s\n", a.role.c_str(), a.filename.c_str(), a.license.c_str(),
                present ? "[present]" : "[missing]");
  }
  if (opts.dry_run) return 0;

  for (const Asset& a : assets) {
    const fs::path dst = root / a.subdir / a.filename;
    refuse_symlink(dst);
    std::error_code ec;
    if (fs::is_regular_file(dst, ec) && !ec) {
      if (!a.sha256.empty()) {
        const std::string got = sha256_file_hex(dst);
        if (got != a.sha256)
          throw std::runtime_error("pull: SHA-256 mismatch for existing " + a.filename + " (got " + got + ")");
      }
      continue;
    }
    if (opts.offline)
      throw std::runtime_error("pull: --offline set and missing asset: " + parse::utf8_from_path(dst));

    fs::create_directories(dst.parent_path());
    fs::path part = dst;
    part.concat(".part");
    refuse_symlink(part);

    const std::string url = asset_url(endpoint, a);
    const std::string expected_sha = a.sha256.empty() ? fetch_remote_sha256(url) : a.sha256;
    const auto run_curl = [&](bool resume) -> int {
      std::vector<std::string> cmd = {"curl", "-fL", "--retry", "3", "--proto", "=https", "--proto-redir", "=https",
                                      "-g"};
      if (resume) cmd.insert(cmd.end(), {"-C", "-"});
      cmd.insert(cmd.end(), {"-o", parse::utf8_from_path(part), "--", url});
      os::Process proc(cmd, false, false, false);
      return proc.finish();
    };
    const bool had_part = fs::is_regular_file(part, ec) && !ec;
    int rc = run_curl(had_part);
    if (rc != 0 && had_part) {
      fs::remove(part, ec);
      rc = run_curl(false);
    }
    if (rc != 0)
      throw std::runtime_error("pull: download failed for " + url + " (exit " + std::to_string(rc) +
                               "; ensure curl is installed and network is reachable)");
    const std::string got = sha256_file_hex(part);
    if (got != expected_sha) {
      fs::remove(part, ec);
      throw std::runtime_error("pull: SHA-256 mismatch for " + a.filename + " (expected " + expected_sha + ", got " +
                               got + ")");
    }
    os::atomic_replace(part, dst);
  }
  return 0;
}

int run(const std::vector<std::string>& args) {
  return execute(parse_args(args));
}

}
