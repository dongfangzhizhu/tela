#include "models/realita/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "models/realita/kv_cache.h"
#include "models/realita/options.h"
#include "models/realita/scheduler.h"
#include "models/realita/streaming_plan.h"
#include "models/realita/streaming_vae.h"

#include <stdexcept>
#include <string>

namespace tela::models::realita {
namespace {

class StreamPipeline final : public engine::Pipeline {
 public:
  engine::ModelSpec spec() const override { return spec_; }
  engine::RenderMeta meta() const override {
    return {.family = "realita", .model = "sensenova-realita", .quant = quant_};
  }

  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t, tela_progress_fn,
                 void*) override {
    validate(opts);
    const Safetensors st(opts.checkpoint);
    const auto probed = probe_model_spec(st);
    if (!probed) {
      throw parse::ValidationError("realita: checkpoint does not match SenseNova-Realita format");
    }
    spec_ = *probed;
    opts_ = parse(opts);
    checkpoint_ = opts.checkpoint;
    device_ = profile.facts.cc > 0 ? 0 : -1;
    quant_ = "bf16";
    configured_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t, tela_progress_fn, void*) override {
    if (!configured_) throw std::runtime_error("realita: pipeline not configured");
    if (in.frames > 0) (void)video_latent_num_frames(in.frames);
    throw std::runtime_error(
        "realita: end-to-end streaming DiT forward requires SenseNova-Realita weights and BF16 reference parity "
        "(Phase 4); planning, KV cache, RoPE kernels, and streaming VAE codecs are ready");
  }

  void free_vram(cudaStream_t) override {}
  void release_vram(cudaStream_t) noexcept override {}

 private:
  engine::ModelSpec spec_{};
  Options opts_{};
  std::filesystem::path checkpoint_;
  std::string quant_ = "bf16";
  int device_ = -1;
  bool configured_ = false;
};

std::unique_ptr<engine::Pipeline> make() {
  return std::make_unique<StreamPipeline>();
}

}

engine::Family family() {
  return {
      .name = "realita",
      .probe = probe_model_spec,
      .options = option_defs,
      .validate = validate,
      .find_default_ckpt = nullptr,
      .create = make,
      .quantize = nullptr,
      .resolve_alias = nullptr,
  };
}

}
