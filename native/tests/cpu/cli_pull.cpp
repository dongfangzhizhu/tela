#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "pull.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace pull = tela::cli::pull;
using check::require;

int main() {
  return check::run("cli_pull", [] {
    require(pull::select_default_quant(120) == "nvfp4", "sm_120 selects nvfp4");
    require(pull::select_default_quant(121) == "nvfp4", "sm_121 selects nvfp4");
    require(pull::select_default_quant(89) == "w4a8", "sm_89 selects w4a8");
    require(pull::select_default_quant(86) == "w4a8", "sm_86 selects w4a8");
    require(pull::select_default_quant(80) == "int8", "sm_80 selects int8");

    const auto r_nv = pull::resolve_recipe("ref2va", "nvfp4", "nvfp4");
    require(r_nv.size() == 5 && r_nv[0].repo == "sfumato-ai/MiniMax-H3-NVFP4" &&
                r_nv[0].remote_path == "dit/minimax-h3-ref2va-nvfp4.safetensors" &&
                r_nv[1].repo == "Comfy-Org/MiniMax-H3" &&
                r_nv[1].filename == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" &&
                r_nv[4].repo == "sfumato-ai/AnyFlow2-H3-safetensors",
            "ref2va nvfp4 resolves exact HuggingFace repos and filenames");

    const auto r_pi = pull::resolve_recipe("pi-h3", "w4a8", "int8");
    require(r_pi.size() == 4 && r_pi[0].filename == "minimax-h3-fl2va-int4.safetensors" &&
                r_pi[3].repo == "Lakonik/pi-H3",
            "pi-h3 respects --quant dit and omits Video VAE");

    const auto r_img = pull::resolve_recipe("image", "int8", "int8");
    require(r_img.size() == 3 && r_img[0].repo == "Comfy-Org/MiniMax-H3-Image" &&
                r_img[2].repo == "ostris/ostris_h3_image_vae",
            "image recipe resolves H3-Image and Ostris 2D VAE");

    require(!check::error_of([] { (void)pull::resolve_recipe("nonexistent", "int8", "int8"); }).empty(),
            "unknown recipe rejected");

    require(pull::validate_endpoint("https://hf-mirror.com/") == "https://hf-mirror.com",
            "https endpoint accepted and trailing slash stripped");
    for (const char* bad : {"http://example.com", "file:///etc/passwd", "--config=evil", "https://a b.com"}) {
      require(!check::error_of([&] { (void)pull::validate_endpoint(bad); }).empty(),
              std::string("unsafe endpoint rejected: ") + bad);
    }

    const std::string hdr =
        "HTTP/2 302\r\n"
        "X-Linked-Etag: \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"\r\n";
    require(pull::parse_hf_etag_sha256(hdr) == "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "parse_hf_etag_sha256 extracts 64-hex digest from X-Linked-Etag");
    require(pull::parse_hf_etag_sha256("ETag: \"short\"\r\n").empty(),
            "parse_hf_etag_sha256 ignores non-64-hex etags");

    const std::string abc_hash = tela::Sha256::hex_of("abc", 3);
    require(abc_hash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256('abc') matches");

    const auto opts = pull::parse_args(
        {"ref2va", "--quant", "dit=w4a8", "--quant", "text=int8", "--dry-run", "--device", "0"});
    require(opts.recipe == "ref2va" && opts.dit_quant == "w4a8" && opts.text_quant == "int8" && opts.dry_run,
            "parse_args parses recipe and flags");
    require(pull::parse_args({"--help"}).help_only, "--help sets help_only");
    require(!pull::parse_args({"--list=false"}).list_only, "--list=false clears list_only");
    require(!check::error_of([] { (void)pull::parse_args({"ref2va", "--device", "-1"}); }).empty(),
            "negative --device rejected");
    require(pull::execute(pull::parse_args({"--help"}), 89) == 0, "--help executes cleanly");
    require(pull::execute(pull::parse_args({"--list"}), 89) == 0, "--list executes cleanly");

    const check::ScratchDir td("cli_pull_test");
    const std::string td_utf8 = tela::parse::utf8_from_path(td.dir);
    require(pull::execute(pull::parse_args({"image", "--dry-run", "--models", td_utf8}), 89) == 0,
            "--dry-run succeeds without downloading");
    require(!check::error_of([&] {
              (void)pull::execute(pull::parse_args({"image", "--offline", "--models", td_utf8}), 89);
            }).empty(),
            "--offline fails when assets are missing");

    for (const auto& a : pull::resolve_recipe("image", "w4a8", "w4a8")) {
      const fs::path dst = td.dir / a.subdir / a.filename;
      fs::create_directories(dst.parent_path());
      std::ofstream out(dst, std::ios::binary);
      out << "abc";
    }
    require(pull::sha256_file_hex(td.dir / "vae" / "ostris_h3_image_vae_fp16.safetensors") == abc_hash,
            "sha256_file_hex matches file contents");
    require(pull::execute(pull::parse_args({"image", "--offline", "--models", td_utf8}), 89) == 0,
            "--offline succeeds when all assets are present");
  });
}
