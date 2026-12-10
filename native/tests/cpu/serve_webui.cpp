#include "check.h"
#include "core/os.h"
#include "render_spec.h"
#include "serve.h"
#include "serve/internal.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace h3;
using check::require;

struct TempDir {
  fs::path dir;
  explicit TempDir(const std::string& tag)
      : dir(fs::temp_directory_path() /
            (tag + "_" + std::to_string(h3::os::process_id()) + "_" + std::to_string(h3::cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_text(const fs::path& path, std::string_view text) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::FILE* fp = h3::os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed for " + path.string());
  const bool ok = text.empty() || std::fwrite(text.data(), 1, text.size(), fp) == text.size();
  require(ok && std::fclose(fp) == 0, "write failed for " + path.string());
}

fs::path make_webui_root(const fs::path& parent, std::string_view marker) {
  const fs::path root = parent / "webui";
  write_text(root / "index.html", std::string("<html><body>") + std::string(marker) + "</body></html>");
  write_text(root / "app.css", "body{color:#fff}");
  write_text(root / "assets" / "app.js", "console.log('tela')");
  return root;
}

cli::RenderBackend backend_with(const fs::path& work_dir, const fs::path& webui_dir) {
  cli::RenderBackend backend;
  backend.work_dir = work_dir;
  backend.webui_dir = webui_dir;
  return backend;
}

void test_resolve_webui_dir() {
  TempDir tmp("tela_webui_resolve");
  const fs::path root = make_webui_root(tmp.dir, "resolve");

  require(cli::serve_detail::resolve_asset_root(root) == root, "explicit --webui-dir resolves");
  const std::string err = check::error_of([&] { (void)cli::serve_detail::resolve_asset_root(tmp.dir / "missing"); });
  require(err.find("does not contain index.html") != std::string::npos,
          "explicit dir without index.html is rejected: " + err);
}

void test_startup_ref_lora() {
  const auto ref_lora = [](std::initializer_list<const char*> options) {
    std::vector<std::string> owned;
    for (const char* option : options) owned.emplace_back(option);
    return cli::serve_detail::startup_ref_lora(owned);
  };

  require(ref_lora({"lora=codecopsd_minimax_h3_ref2va.safetensors:1.0:ref"}) ==
              "codecopsd_minimax_h3_ref2va.safetensors",
          ":ref LoRA name is reported");
  require(ref_lora({"lora=/models/loras/codec.safetensors:0.8:REF"}) == "codec.safetensors",
          "ref kind is case-insensitive and directories are stripped");
  require(ref_lora({"lora=style.safetensors:1.0:fold"}).empty(), "fold LoRAs are not codec LoRAs");
  require(ref_lora({"lora=none", "quant=dit=int8"}).empty(), "no lora option yields empty");
  require(ref_lora({"quant=dit=int8", "lora=a.safetensors:1.0:ref", "steps=8"}) == "a.safetensors",
          "lora is found among other options");
}

void test_find_webui_asset() {
  TempDir tmp("tela_webui_asset");
  const fs::path root = make_webui_root(tmp.dir, "asset");
  write_text(tmp.dir / "secret.txt", "do-not-serve");

  const auto index = cli::serve_detail::find_asset(root, "/");
  require(index && index->content_type.starts_with("text/html"), "/ resolves index.html as text/html");
  const auto css = cli::serve_detail::find_asset(root, "/ui/app.css");
  require(css && css->content_type.starts_with("text/css"), "/ui/app.css resolves as text/css");
  const auto nested = cli::serve_detail::find_asset(root, "/ui/assets/app.js");
  require(nested && nested->content_type.starts_with("text/javascript"), "nested assets resolve");

  require(!cli::serve_detail::find_asset(root, "/ui/../secret.txt"), ".. traversal is rejected");
  require(!cli::serve_detail::find_asset(root, "/ui/assets/../../secret.txt"), "nested traversal is rejected");
  require(!cli::serve_detail::find_asset(root, "/secret.txt"), "paths outside /ui are not served");
  require(!cli::serve_detail::find_asset(root, "/ui/missing.css"), "missing assets fall through");
  require(!cli::serve_detail::find_asset({}, "/"), "empty root disables static serving");
}

void test_live_http_webui() {
  TempDir tmp("tela_webui_http");
  const fs::path root = make_webui_root(tmp.dir, "tela-webui-marker");
  write_text(tmp.dir / "secret.txt", "do-not-serve");

  cli::RenderBackend backend = backend_with(tmp.dir / "work", root);
  backend.default_model = "tela";
  backend.api_key = "sk-test";
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  const auto index = cli_http.Get("/");
  require(index && index->status == 200, "GET / serves the webui without an API key");
  require(index->body.find("tela-webui-marker") != std::string::npos, "GET / returns index.html");
  require(index->get_header_value("Content-Type").starts_with("text/html"), "GET / is text/html");
  require(index->get_header_value("X-Content-Type-Options") == "nosniff", "static responses are nosniff");

  const auto css = cli_http.Get("/ui/app.css");
  require(css && css->status == 200 && css->get_header_value("Content-Type").starts_with("text/css"),
          "GET /ui/app.css serves the stylesheet");

  const auto traversal = cli_http.Get("/ui/../secret.txt");
  require(traversal && traversal->status == 404, "traversal returns 404");
  require(traversal->body.find("do-not-serve") == std::string::npos, "traversal never leaks file contents");
  require(nlohmann::json::parse(traversal->body).at("error").at("code") == "not_found",
          "traversal keeps the OpenAI error envelope");

  const auto config = cli_http.Get("/ui/api/config");
  require(config && config->status == 200, "GET /ui/api/config is reachable without a key");
  const nlohmann::json cfg = nlohmann::json::parse(config->body);
  require(cfg.at("version").is_string() && cfg.at("api_key_required") == true, "config reports version and auth mode");
  require(cfg.at("codec").at("available").is_boolean(), "config reports codec availability");
  require(cfg.at("codec").at("available") == false, "codec is unavailable without a :ref LoRA");
  require(cfg.at("codec").at("default_drop").get<double>() > 0.0, "config reports the default drop ratio");

  const auto health = cli_http.Get("/health");
  require(health && health->status == 200, "GET /health behavior is unchanged");

  const auto unauthorized = cli_http.Get("/v1/models");
  require(unauthorized && unauthorized->status == 401, "/v1/* still requires the API key");

  const auto authorized = cli_http.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer sk-test"}});
  require(authorized && authorized->status == 200, "/v1/* still works with the API key");

  server.stop();
}

void test_webui_disabled_keeps_old_behavior() {
  TempDir tmp("tela_webui_off");
  cli::RenderBackend backend = backend_with(tmp.dir / "work", {});
  backend.default_model = "tela";
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client cli_http("127.0.0.1", server.port());

  const auto root = cli_http.Get("/");
  require(root && root->status == 404, "GET / stays 404 when the webui is disabled");
  require(nlohmann::json::parse(root->body).at("error").at("code") == "not_found", "404 keeps the error envelope");
  const auto config = cli_http.Get("/ui/api/config");
  require(config && config->status == 404, "/ui/api/config is absent when the webui is disabled");

  server.stop();
}

void test_serve_flags() {
  const cli::ServeConfig defaults = cli::parse_serve_args({});
  require(defaults.serve_webui, "webui is enabled by default");
  require(defaults.webui_dir.empty(), "default webui dir is auto-discovered");

  const cli::ServeConfig off = cli::parse_serve_args({"--no-webui"});
  require(!off.serve_webui, "--no-webui disables the webui");

  const cli::ServeConfig explicit_dir = cli::parse_serve_args({"--webui-dir", "/opt/tela/webui", "--port", "9000"});
  require(explicit_dir.webui_dir == fs::path("/opt/tela/webui"), "--webui-dir is parsed");
  require(explicit_dir.port == 9000, "--webui-dir does not swallow later flags");
}

}

void test_negative_prompt_aliases() {
  for (const char* key : {"prompt-neg", "negative-prompt", "neg-prompt", "negative_prompt"}) {
    cli::RenderSpec spec;
    cli::apply_spec_field(spec, key, "blurry, watermark", cli::SpecPolicy::http_upload);
    require(spec.prompt_neg == "blurry, watermark", "negative prompt alias is accepted: " + std::string(key));
  }
  cli::RenderSpec spec;
  const nlohmann::json body = {{"prompt", "a cat"}, {"negative_prompt", "watermark"}};
  cli::parse_spec_json(body, spec, cli::SpecPolicy::http_upload, nullptr, nullptr, false);
  require(spec.prompt_neg == "watermark", "negative_prompt in JSON body maps to prompt_neg");
}

void test_video_jobs_are_owner_isolated() {
  require(cli::serve_detail::normalize_client_id("  abc-123_XYZ  ") == "abc-123_XYZ",
          "client id is trimmed and keeps safe characters");
  require(cli::serve_detail::normalize_client_id("bad@id").empty(), "client id rejects unsafe characters");
  require(cli::serve_detail::normalize_client_id(std::string(cli::serve_detail::k_max_client_id_bytes + 1, 'a')).empty(),
          "client id is bounded");

  TempDir tmp("tela_job_owner");
  cli::RenderBackend backend = backend_with(tmp.dir / "work", {});
  backend.default_model = "tela";
  backend.cors_origin = "*";
  backend.render = [](const cli::RenderSpec& spec, const cli::ProgressFn&) {
    require(!spec.out.empty(), "render backend received an output path");
    std::FILE* fp = h3::os::open_file_write(fs::path(spec.out));
    require(fp != nullptr, "open_file_write failed for " + spec.out);
    const char payload[] = "tela-test-mp4";
    const bool wrote = std::fwrite(payload, 1, sizeof(payload) - 1, fp) == sizeof(payload) - 1;
    const bool closed = std::fclose(fp) == 0;
    require(wrote && closed, "fake video write failed for " + spec.out);
    cli::RenderResult rr;
    rr.out = spec.out;
    rr.frames = spec.frames;
    rr.width = 512;
    rr.height = 512;
    return rr;
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client http("127.0.0.1", server.port());

  const std::string client_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
  const std::string client_b = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
  const httplib::Headers headers_a = {{std::string(cli::serve_detail::k_client_id_header), client_a}};
  const httplib::Headers headers_b = {{std::string(cli::serve_detail::k_client_id_header), client_b}};
  const std::string body = R"({"prompt":"a cat","size":"512x512","frames":5})";

  const auto post_a = http.Post("/v1/videos", headers_a, body, "application/json");
  require(post_a && post_a->status == 202, "client A creates a video job");
  const auto post_b = http.Post("/v1/videos", headers_b, body, "application/json");
  require(post_b && post_b->status == 202, "client B creates a video job");
  const std::string id_a = nlohmann::json::parse(post_a->body).at("id").get<std::string>();
  const std::string id_b = nlohmann::json::parse(post_b->body).at("id").get<std::string>();

  auto wait_done = [&](const std::string& id, const httplib::Headers& headers) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto got = http.Get("/v1/videos/" + id, headers);
      if (got && got->status == 200) {
        const auto job = nlohmann::json::parse(got->body);
        if (job.at("status") == "completed") return job;
      }
      std::this_thread::yield();
    }
    require(false, "video job completed: " + id);
    return nlohmann::json{};
  };
  (void)wait_done(id_a, headers_a);
  (void)wait_done(id_b, headers_b);

  const auto list_a = http.Get("/v1/videos?limit=20", headers_a);
  require(list_a && list_a->status == 200, "client A lists jobs");
  const auto data_a = nlohmann::json::parse(list_a->body).at("data");
  require(data_a.size() == 1 && data_a.at(0).at("id") == id_a, "client A sees only its own job");

  const auto list_b = http.Get("/v1/videos?limit=20", headers_b);
  require(list_b && list_b->status == 200, "client B lists jobs");
  const auto data_b = nlohmann::json::parse(list_b->body).at("data");
  require(data_b.size() == 1 && data_b.at(0).at("id") == id_b, "client B sees only its own job");

  const auto list_anon = http.Get("/v1/videos?limit=20");
  require(list_anon && list_anon->status == 200, "anonymous client lists jobs");
  require(nlohmann::json::parse(list_anon->body).at("data").empty(), "anonymous client sees no UI jobs");

  const auto cross_get = http.Get("/v1/videos/" + id_a, headers_b);
  require(cross_get && cross_get->status == 404, "client B cannot inspect client A's job");
  const auto cross_content = http.Get("/v1/videos/" + id_a + "/content", headers_b);
  require(cross_content && cross_content->status == 404, "client B cannot download client A's video");
  const auto anon_content = http.Get("/v1/videos/" + id_a + "/content");
  require(anon_content && anon_content->status == 404, "anonymous client cannot download client A's video");

  const auto own_content = http.Get("/v1/videos/" + id_a + "/content", headers_a);
  require(own_content && own_content->status == 200, "client A downloads its own video");
  const auto query_content = http.Get("/v1/videos/" + id_a + "/content?client=" + client_a);
  require(query_content && query_content->status == 200, "media links carry the same client id in the query string");

  const auto preflight =
      http.Options("/v1/videos", {{"Origin", "http://example.test"}, {"Access-Control-Request-Headers", "x-tela-client-id"}});
  require(preflight && preflight->status == 204, "client id header is allowed in CORS preflight");
  require(preflight->get_header_value("Access-Control-Allow-Headers").find(std::string(cli::serve_detail::k_client_id_header)) !=
              std::string::npos,
          "CORS allows the client id header");

  const auto cross_delete = http.Delete("/v1/videos/" + id_a, headers_b);
  require(cross_delete && cross_delete->status == 404, "client B cannot delete client A's job");
  const auto still_there = http.Get("/v1/videos/" + id_a, headers_a);
  require(still_there && still_there->status == 200, "cross-client delete did not remove client A's job");

  const auto own_delete = http.Delete("/v1/videos/" + id_a, headers_a);
  require(own_delete && own_delete->status == 200, "client A deletes its own job");
  const auto list_after = http.Get("/v1/videos?limit=20", headers_a);
  require(list_after && list_after->status == 200, "client A lists jobs after deletion");
  require(nlohmann::json::parse(list_after->body).at("data").empty(), "deleted job disappears from client A's list");
  const auto b_after = http.Get("/v1/videos?limit=20", headers_b);
  require(b_after && b_after->status == 200, "client B still lists jobs");
  require(nlohmann::json::parse(b_after->body).at("data").size() == 1, "client B's job is unaffected");

  server.stop();
}

int main() {
  return check::run("serve_webui", [] {
    test_resolve_webui_dir();
    test_startup_ref_lora();
    test_find_webui_asset();
    test_live_http_webui();
    test_webui_disabled_keeps_old_behavior();
    test_serve_flags();
    test_negative_prompt_aliases();
    test_video_jobs_are_owner_isolated();
  });
}
