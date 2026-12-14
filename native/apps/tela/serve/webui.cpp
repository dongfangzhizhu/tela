#include "serve/internal.h"

#include "core/os.h"
#include "core/parse.h"
#include "engine/pipeline.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace tela::cli {

namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_asset_bytes_max = 8u << 20;
constexpr std::string_view k_ui_prefix = "/ui/";
constexpr std::string_view k_config_path = "/ui/api/config";

struct AssetType {
  std::string_view ext;
  std::string_view content_type;
};

constexpr AssetType k_asset_types[] = {
    {".html", "text/html; charset=utf-8"}, {".css", "text/css; charset=utf-8"},
    {".js", "text/javascript; charset=utf-8"}, {".json", "application/json; charset=utf-8"},
    {".svg", "image/svg+xml"}, {".png", "image/png"}, {".webp", "image/webp"},
    {".ico", "image/x-icon"}, {".woff2", "font/woff2"},
};

std::string_view content_type_for(const fs::path& path) {
  const std::string ext = ascii_lower(path.extension().string());
  for (const AssetType& type : k_asset_types)
    if (ext == type.ext) return type.content_type;
  return "application/octet-stream";
}

bool is_regular(const fs::path& path) {
  std::error_code ec;
  return fs::is_regular_file(path, ec) && !ec;
}

bool is_traversing(std::string_view rel) {
  return rel.empty() || rel.front() == '/' || rel.front() == '\\' || rel.find("..") != std::string_view::npos ||
         rel.find('\\') != std::string_view::npos || rel.find(':') != std::string_view::npos;
}

bool inside_root(const fs::path& root, const fs::path& file) {
  std::error_code ec;
  const std::string canon_root = fs::weakly_canonical(root, ec).generic_string();
  if (ec) return false;
  const std::string canon_file = fs::weakly_canonical(file, ec).generic_string();
  if (ec) return false;
  return canon_file.size() > canon_root.size() && canon_file.compare(0, canon_root.size() + 1, canon_root + "/") == 0;
}

std::optional<std::string> read_asset(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  if (size <= 0 || static_cast<std::uintmax_t>(size) > k_asset_bytes_max) return std::nullopt;
  in.seekg(0, std::ios::beg);
  std::string data(static_cast<std::size_t>(size), '\0');
  if (!in.read(data.data(), size)) return std::nullopt;
  return data;
}

std::vector<fs::path> candidate_dirs(const fs::path& explicit_dir) {
  if (!explicit_dir.empty()) return {explicit_dir};
  std::vector<fs::path> out;
  if (const fs::path exe = os::executable_dir(); !exe.empty()) {
    out.push_back(exe / "webui");
    out.push_back(exe / ".." / "share" / "tela" / "webui");
  }
  std::error_code ec;
  if (const fs::path cwd = fs::current_path(ec); !ec) {
    out.push_back(cwd / "webui");
    out.push_back(cwd / "apps" / "tela" / "ui");
    out.push_back(cwd / "native" / "apps" / "tela" / "ui");
  }
  return out;
}

std::string asset_name(std::string_view url_path) {
  if (url_path == "/" || url_path == "/index.html") return "index.html";
  if (!url_path.starts_with(k_ui_prefix)) return {};
  return std::string(url_path.substr(k_ui_prefix.size()));
}

nlohmann::json capabilities(const serve_detail::ServerCore& core) {
  const bool gazer = engine::codec_gazer_available();
  const std::string& lora = core.backend.codec_lora_loaded;
  std::string family;
  if (core.backend.resolve_spec) {
    if (const auto sp = core.backend.resolve_spec(core.current_default_model()); sp && sp->family) family = sp->family;
  }
  const bool realita = family == "realita";
  return {{"version", TELA_VERSION},
          {"abi_version", tela_abi_version()},
          {"gpu", core.backend.gpu_name},
          {"model", core.current_default_model()},
          {"family", family},
          {"preload_codecs", core.backend.preload_codecs},
          {"max_body_mb", core.backend.max_body_mb},
          {"api_key_required", !core.backend.api_key.empty()},
          {"codec", {{"gazer", gazer},
                     {"lora_loaded", lora},
                     {"lora_files", core.backend.codec_lora_files},
                     {"available", gazer && !lora.empty()},
                     {"default_drop", 0.70}}},
          {"realita", {{"available", realita},
                       {"tasks", nlohmann::json::array({"ref2va", "refa2v", "refa2va"})},
                       {"default_task", "ref2va"}}}};
}

}

std::filesystem::path serve_detail::resolve_asset_root(const std::filesystem::path& explicit_dir) {
  for (const fs::path& dir : candidate_dirs(explicit_dir))
    if (is_regular(dir / "index.html")) return dir;
  if (!explicit_dir.empty())
    throw std::runtime_error("serve: --webui-dir " + explicit_dir.string() + " does not contain index.html");
  return {};
}

std::optional<serve_detail::StaticAsset> serve_detail::find_asset(const std::filesystem::path& root,
                                                                 std::string_view url_path) {
  if (root.empty()) return std::nullopt;
  const std::string rel = asset_name(url_path);
  if (is_traversing(rel)) return std::nullopt;
  const fs::path file = root / rel;
  if (!is_regular(file) || !inside_root(root, file)) return std::nullopt;
  return StaticAsset{file, content_type_for(file)};
}

std::string serve_detail::startup_ref_lora(std::span<const std::string> options) {
  std::string name;
  for (const std::string& option : options) {
    const auto [key, value, has_eq] = parse::split_pair(option, true);
    if (!has_eq || ascii_lower(key) != "lora") continue;
    const std::size_t kind = value.find_last_of(':');
    if (kind == std::string_view::npos || ascii_lower(value.substr(kind + 1)) != "ref") continue;
    const std::string_view head = value.substr(0, kind);
    const std::size_t strength = head.find_last_of(':');
    const std::string_view file = strength == std::string_view::npos ? head : head.substr(0, strength);
    const std::size_t sep = file.find_last_of("/\\");
    name = std::string(sep == std::string_view::npos ? file : file.substr(sep + 1));
  }
  return name;
}

std::vector<std::string> serve_detail::discover_codec_loras(std::span<const parse::ModelRoot> roots) {
  std::vector<std::string> names;
  for (const parse::ModelRoot& root : roots) {
    std::error_code ec;
    const fs::path dir = root.dir / "loras";
    if (!fs::is_directory(dir, ec) || ec) continue;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      const std::string name = entry.path().filename().string();
      if (ascii_lower(entry.path().extension().string()) != ".safetensors") continue;
      if (ascii_lower(name).find("codecopsd") == std::string::npos) continue;
      names.push_back(name);
    }
  }
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  return names;
}

bool serve_detail::ServerCore::handle_page(const httplib::Request& req, httplib::Response& res) {
  if (webui_dir.empty()) return false;
  if (req.path == k_config_path) {
    res.set_header("Cache-Control", "no-store");
    send_json(res, 200, capabilities(*this));
    return true;
  }
  const std::optional<StaticAsset> asset = find_asset(webui_dir, req.path);
  if (!asset) return false;
  const std::optional<std::string> body = read_asset(asset->path);
  if (!body) {
    send_json(res, 500, openai_error(500, "webui asset unreadable: " + asset->path.filename().string()));
    return true;
  }
  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Content-Type-Options", "nosniff");
  res.set_content(*body, std::string(asset->content_type));
  return true;
}

}
