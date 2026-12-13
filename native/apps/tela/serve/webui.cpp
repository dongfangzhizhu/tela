#include "serve/internal.h"

#include "core/os.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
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

struct AssetType {
  std::string_view ext;
  std::string_view content_type;
};

constexpr AssetType k_asset_types[] = {
    {".html", "text/html; charset=utf-8"},
    {".css", "text/css; charset=utf-8"},
    {".js", "text/javascript; charset=utf-8"},
    {".json", "application/json; charset=utf-8"},
    {".svg", "image/svg+xml"},
    {".png", "image/png"},
    {".webp", "image/webp"},
    {".ico", "image/x-icon"},
    {".woff2", "font/woff2"},
};

std::string_view content_type_for(const fs::path& path) {
  const std::string ext = ascii_lower(parse::utf8_from_path(path.extension()));
  for (const AssetType& type : k_asset_types)
    if (ext == type.ext) return type.content_type;
  return "application/octet-stream";
}

bool is_regular_non_symlink(const fs::path& path) {
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(path, ec);
  return !ec && fs::is_regular_file(st) && !fs::is_symlink(st);
}

bool is_traversing(std::string_view rel) {
  if (rel.empty() || rel.front() == '/' || rel.front() == '\\') return true;
  if (rel.find("..") != std::string_view::npos || rel.find('\\') != std::string_view::npos ||
      rel.find(':') != std::string_view::npos)
    return true;
  for (unsigned char ch : rel)
    if (ch < 0x20 || ch == 0x7F) return true;
  return false;
}

bool inside_root(const fs::path& root, const fs::path& file) {
  std::error_code ec;
  std::string canon_root = parse::utf8_from_path(fs::weakly_canonical(root, ec));
  if (ec || canon_root.empty()) return false;
  std::string canon_file = parse::utf8_from_path(fs::weakly_canonical(file, ec));
  if (ec || canon_file.size() <= canon_root.size()) return false;
  std::replace(canon_root.begin(), canon_root.end(), '\\', '/');
  std::replace(canon_file.begin(), canon_file.end(), '\\', '/');
  const std::string prefix = canon_root.back() == '/' ? canon_root : (canon_root + "/");
  return canon_file.size() > prefix.size() && canon_file.compare(0, prefix.size(), prefix) == 0;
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
  if (const fs::path cwd = fs::current_path(ec); !ec && !cwd.empty()) {
    out.push_back(cwd / "webui");
  }
  return out;
}

std::string asset_rel_path(std::string_view url_path) {
  if (url_path == "/" || url_path == "/index.html") return "index.html";
  if (url_path == "/favicon.svg" || url_path == "/favicon.ico") return std::string(url_path.substr(1));
  if (!url_path.starts_with(k_ui_prefix)) return {};
  return std::string(url_path.substr(k_ui_prefix.size()));
}

}

std::filesystem::path serve_detail::resolve_webui_dir(const std::filesystem::path& explicit_dir, bool disabled) {
  if (disabled) return {};
  for (const fs::path& dir : candidate_dirs(explicit_dir)) {
    if (is_regular_non_symlink(dir / "index.html")) return dir;
  }
  if (!explicit_dir.empty()) {
    throw std::runtime_error("serve: --webui-dir " + parse::utf8_from_path(explicit_dir) +
                             " does not contain a regular index.html");
  }
  return {};
}

std::optional<serve_detail::StaticAsset> serve_detail::find_webui_asset(const std::filesystem::path& root,
                                                                        std::string_view url_path) {
  if (root.empty()) return std::nullopt;
  const std::string rel = asset_rel_path(url_path);
  if (is_traversing(rel)) return std::nullopt;
  const fs::path file = root / parse::path_from_utf8(rel);
  if (!is_regular_non_symlink(file) || !inside_root(root, file)) return std::nullopt;
  return StaticAsset{file, content_type_for(file)};
}

bool serve_detail::ServerCore::handle_webui(const httplib::Request& req, httplib::Response& res) {
  if (webui_dir.empty()) return false;
  const std::optional<StaticAsset> asset = find_webui_asset(webui_dir, req.path);
  if (!asset) return false;
  const std::optional<std::string> body = read_asset(asset->path);
  if (!body) {
    send_json(res, 500, openai_error(500, "webui asset unreadable: " + parse::utf8_from_path(asset->path.filename())));
    return true;
  }
  res.status = 200;
  res.set_header("Cache-Control", "no-cache");
  res.set_header("X-Content-Type-Options", "nosniff");
  res.set_content(*body, std::string(asset->content_type));
  return true;
}

}
