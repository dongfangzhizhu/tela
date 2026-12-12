#include "check.h"
#include "pull.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace tela;
using namespace tela::cli;

int main() {
  return check::run("cli_pull", [] {
    check::require(pull::select_default_quant(75) == "w4a8", "sm_75 selects w4a8");
    check::require(pull::select_default_quant(86) == "w4a8", "sm_86 selects w4a8");
    check::require(pull::select_default_quant(89) == "w4a8", "sm_89 selects w4a8");
    check::require(pull::select_default_quant(120) == "nvfp4", "sm_120 selects nvfp4");
    check::require(pull::select_default_quant(121) == "nvfp4", "sm_121 selects nvfp4");

    const auto names = pull::recipe_names();
    check::require(names.size() == 5, "5 built-in pull recipes");
    for (std::string_view r : names) {
      const auto assets = pull::resolve_recipe(r, "w4a8", "w4a8");
      check::require(assets.size() >= 3, "recipe resolves non-empty asset list");
    }
    const auto bw = pull::resolve_recipe("ref2va", "nvfp4", "nvfp4");
    bool has_nvfp4_dit = false, has_nvfp4_text = false;
    for (const pull::Asset& a : bw) {
      if (a.role == "dit" && a.filename.find("nvfp4") != std::string::npos) has_nvfp4_dit = true;
      if (a.role == "text" && a.filename.find("nvfp4") != std::string::npos) has_nvfp4_text = true;
    }
    check::require(has_nvfp4_dit && has_nvfp4_text, "nvfp4 quant selects nvfp4 DiT and text encoder");
    check::require(!check::error_of([] { (void)pull::resolve_recipe("nonexistent", "w4a8", "w4a8"); }).empty(),
                   "unknown recipe throws");

    const std::string empty_sha = pull::sha256_hex({});
    check::require(empty_sha == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                   "SHA-256 empty vector matches NIST");
    const std::uint8_t abc[3] = {'a', 'b', 'c'};
    check::require(pull::sha256_hex(abc) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                   "SHA-256 'abc' vector matches NIST");

    const check::ScratchDir td("cli_pull_test");
    const std::filesystem::path f = td.dir / "abc.bin";
    {
      std::ofstream out(f, std::ios::binary);
      out.write("abc", 3);
    }
    check::require(pull::sha256_file_hex(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                   "sha256_file_hex matches NIST 'abc'");

    const pull::PullOptions parsed =
        pull::parse_args({"ref2va", "--models", td.dir.string(), "--quant", "dit=int8", "--quant", "text=nvfp4",
                          "--dry-run", "--offline"});
    check::require(parsed.recipe == "ref2va" && parsed.dit_quant == "int8" && parsed.text_quant == "nvfp4" &&
                       parsed.dry_run && parsed.offline,
                   "parse_args parses recipe, --models, --quant overrides, --dry-run, and --offline");
    check::require(pull::execute(parsed, 89) == 0, "--dry-run exits 0 without network");

    pull::PullOptions off_missing = parsed;
    off_missing.dry_run = false;
    check::require(!check::error_of([&] { (void)pull::execute(off_missing, 89); }).empty(),
                   "--offline fails fast when assets are missing");

    const auto img_assets = pull::resolve_recipe("image", "w4a8", "w4a8");
    for (const pull::Asset& a : img_assets) {
      const std::filesystem::path p = td.dir / a.subdir / a.filename;
      std::filesystem::create_directories(p.parent_path());
      std::ofstream(p, std::ios::binary) << "stub";
    }
    pull::PullOptions off_ok;
    off_ok.recipe = "image";
    off_ok.models_dir = td.dir;
    off_ok.offline = true;
    check::require(pull::execute(off_ok, 89) == 0, "--offline succeeds when all recipe assets exist locally");
  });
}
