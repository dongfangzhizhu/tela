#include "serve.h"
#include "serve/internal.h"
#include "check.h"

#include <httplib.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace cli = tela::cli;

namespace {

void write_text(const fs::path& path, std::string_view text) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  check::require(static_cast<bool>(out), "cannot write " + path.string());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  check::require(static_cast<bool>(out), "write failed for " + path.string());
}

void test_webui_args_and_discovery() {
  const check::ScratchDir td("serve_webui_args");
  const fs::path ui_dir = td.dir / "webui";
  check::require(!check::error_of([&] { (void)cli::serve_detail::resolve_webui_dir(ui_dir, false); }).empty(),
                 "explicit --webui-dir without index.html must fail");
  check::require(cli::serve_detail::resolve_webui_dir(ui_dir, true).empty(),
                 "disabled webui returns empty path");

  write_text(ui_dir / "index.html", "<!doctype html><title>custom</title>");
  check::require(cli::serve_detail::resolve_webui_dir(ui_dir, false) == ui_dir,
                 "explicit --webui-dir with index.html resolves cleanly");

  const cli::ServeConfig cfg_dir = cli::parse_serve_args({"--webui-dir", ui_dir.string()});
  check::require(!cfg_dir.webui_disabled && cfg_dir.webui_dir == ui_dir, "--webui-dir parses directory");
  const cli::ServeConfig cfg_off = cli::parse_serve_args({"--webui-dir", "off"});
  check::require(cfg_off.webui_disabled && cfg_off.webui_dir.empty(), "--webui-dir off disables static UI");
}

void test_webui_http_serving_and_security() {
  const check::ScratchDir td("serve_webui_http");
  const fs::path ui_dir = td.dir / "webui";
  write_text(ui_dir / "index.html", "<!doctype html><h1>v1</h1>");
  write_text(ui_dir / "app.js", "console.log('ok');");
  write_text(td.dir / "secret.txt", "do-not-leak");

  cli::RenderBackend backend;
  backend.models_dir = td.dir;
  backend.default_model = "h3-test";
  backend.api_key = "webui-secret";
  backend.webui_dir = ui_dir;
  backend.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{16000, 24000}; };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  server.set_ready(true);
  httplib::Client http("127.0.0.1", server.port());

  const auto root = http.Get("/");
  check::require(root && root->status == 200 && root->body == "<!doctype html><h1>v1</h1>" &&
                     root->get_header_value("Content-Type") == "text/html; charset=utf-8" &&
                     root->get_header_value("X-Content-Type-Options") == "nosniff" &&
                     root->get_header_value("Cache-Control") == "no-cache",
                 "GET / serves index.html with safe headers");

  const auto idx = http.Get("/index.html");
  check::require(idx && idx->status == 200 && idx->body == "<!doctype html><h1>v1</h1>",
                 "GET /index.html serves index.html");

  write_text(ui_dir / "index.html", "<!doctype html><h1>drop-in-v2</h1>");
  const auto swapped = http.Get("/");
  check::require(swapped && swapped->status == 200 && swapped->body == "<!doctype html><h1>drop-in-v2</h1>",
                 "replacing webui/index.html takes effect immediately without restart");

  const auto js = http.Get("/ui/app.js");
  check::require(js && js->status == 200 && js->body == "console.log('ok');" &&
                     js->get_header_value("Content-Type") == "text/javascript; charset=utf-8",
                 "GET /ui/app.js serves companion JS asset");

  const auto post_root = http.Post("/", "{}", "application/json");
  check::require(post_root && post_root->status == 405 && post_root->get_header_value("Allow") == "GET",
                 "POST / returns 405 with Allow: GET");

  for (const char* bad : {"/ui/../secret.txt", "/ui/..\\secret.txt", "/ui/C:/secret.txt", "/ui/missing.js"}) {
    const auto r = http.Get(bad);
    check::require(r && r->status == 404, std::string("traversal or missing asset returns 404: ") + bad);
  }

  const auto unauth_models = http.Get("/v1/models");
  check::require(unauth_models && unauth_models->status == 401,
                 "/v1/models still requires Bearer API key when static webui is enabled");

  const httplib::Headers auth = {{"Authorization", "Bearer webui-secret"}};
  const auto auth_models = http.Get("/v1/models", auth);
  check::require(auth_models && auth_models->status == 200,
                 "/v1/models succeeds with valid Bearer API key");

  server.stop();
}

void test_shipped_index_html_contract() {
  const fs::path here = fs::path(__FILE__).parent_path();
  const fs::path shipped = here / ".." / ".." / ".." / "webui" / "index.html";
  check::require(fs::is_regular_file(shipped), "shipped webui/index.html exists at repo root");
  std::ifstream in(shipped, std::ios::binary);
  const std::string html((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  check::require(html.find("<html lang=\"en\">") != std::string::npos, "shipped webui/index.html defaults to English");
  check::require(html.find("navigator.language") != std::string::npos && html.find("startsWith(\"zh\")") != std::string::npos,
                 "shipped webui/index.html auto-detects Chinese locale");
  check::require(html.find("/v1/images/generations") != std::string::npos &&
                     html.find("/v1/images/edits") != std::string::npos &&
                     html.find("/v1/videos") != std::string::npos,
                 "shipped webui/index.html targets direct /v1/* endpoints");
}

}

int main() {
  return check::run("serve_webui", [] {
    test_webui_args_and_discovery();
    test_webui_http_serving_and_security();
    test_shipped_index_html_contract();
  });
}
