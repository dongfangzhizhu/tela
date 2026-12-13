#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli::pull {

struct Asset {
  std::string role;
  std::string repo;
  std::string remote_path;
  std::string subdir;
  std::string filename;
  std::string license;
  std::string sha256;
};

struct PullOptions {
  std::string recipe;
  std::string dit_quant;
  std::string text_quant;
  std::filesystem::path models_dir;
  std::string endpoint;
  int device = 0;
  bool dry_run = false;
  bool offline = false;
  bool list_only = false;
  bool help_only = false;
};

std::vector<std::string_view> recipe_names();
std::string select_default_quant(int compute_capability);
std::vector<Asset> resolve_recipe(std::string_view recipe, std::string_view dit_quant, std::string_view text_quant);
std::string validate_endpoint(std::string_view raw);
std::string resolve_endpoint(const PullOptions& opts);
std::string asset_url(std::string_view endpoint, const Asset& asset);
std::string parse_hf_etag_sha256(std::string_view headers);
std::string sha256_file_hex(const std::filesystem::path& path);
PullOptions parse_args(const std::vector<std::string>& args);
int execute(const PullOptions& opts, int cc_override = 0);
int run(const std::vector<std::string>& args);

}
