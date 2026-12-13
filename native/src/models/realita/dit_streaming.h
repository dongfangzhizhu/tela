#pragma once

#include "core/arena.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"
#include "models/realita/config.h"
#include "models/realita/kv_cache.h"
#include "models/realita/streaming_plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tela::models::realita {

struct ChunkVelocity {
  std::vector<float> video;
  std::vector<float> audio;
};

class StreamingDit {
 public:
  static std::unique_ptr<StreamingDit> load(const std::filesystem::path& checkpoint, const gpu::Profile& profile,
                                            int device, cudaStream_t stream, int max_blocks = k_num_blocks);
  ~StreamingDit();
  StreamingDit(const StreamingDit&) = delete;
  StreamingDit& operator=(const StreamingDit&) = delete;

  int num_blocks() const noexcept { return num_blocks_; }
  bool is_quantized() const noexcept { return is_quantized_; }
  std::size_t static_vram_bytes() const noexcept { return static_arena_.capacity(); }
  std::size_t block_vram_bytes() const noexcept { return block_arena_.capacity(); }
  std::size_t resident_vram_bytes() const noexcept { return resident_arena_.capacity(); }

  std::vector<__nv_bfloat16> compute_silu_temb(std::span<const float> timesteps) const;

  void forward_condition(KVCache& cache, const PackedLayout& layout, CacheKey entry_key,
                         std::span<const CacheKey> prefix_keys, const __nv_bfloat16* text_embeds,
                         const float* cond_video, const float* cond_audio, cudaStream_t stream);

  ChunkVelocity forward_chunk(KVCache& cache, const StreamingPlan& plan, int chunk_index, const float* video_state,
                              const float* audio_state, float video_sigma, float audio_sigma, bool clean,
                              cudaStream_t stream);

  void release_vram() noexcept;

 private:
  struct StaticWeights {
    const __nv_bfloat16* proj_in_w = nullptr;
    const float* proj_in_b = nullptr;
    const __nv_bfloat16* audio_proj_in_w = nullptr;
    const float* audio_proj_in_b = nullptr;
    const __nv_bfloat16* context_w = nullptr;
    const __nv_bfloat16* context_b = nullptr;
    const __nv_bfloat16* refiner_final_norm = nullptr;
    const __nv_bfloat16* norm_out_norm = nullptr;
    const __nv_bfloat16* norm_out_w = nullptr;
    const __nv_bfloat16* norm_out_b = nullptr;
    const __nv_bfloat16* proj_out_w = nullptr;
    const float* proj_out_b = nullptr;
    const __nv_bfloat16* audio_proj_out_w = nullptr;
    const float* audio_proj_out_b = nullptr;
    const float* inv_freq = nullptr;
  };

  struct BlockPointers {
    linear::Weight qkv{};
    linear::Weight out{};
    linear::Weight fc1{};
    linear::Weight fc2{};
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
    const __nv_bfloat16* adaln_w = nullptr;
    const __nv_bfloat16* adaln_b = nullptr;
  };

  struct RefinerPointers {
    linear::Weight qkv{};
    linear::Weight out{};
    linear::Weight fc1{};
    linear::Weight fc2{};
    const __nv_bfloat16* norm1_w = nullptr;
    const __nv_bfloat16* norm2_w = nullptr;
    const __nv_bfloat16* q_norm_w = nullptr;
    const __nv_bfloat16* k_norm_w = nullptr;
  };

  StreamingDit(std::unique_ptr<Safetensors> st, std::string prefix, const gpu::Profile& profile, int device,
               int num_blocks, bool is_quantized);

  void load_static_weights(cudaStream_t stream);
  void load_quantized_resident(cudaStream_t stream);
  BlockPointers stage_block(int block_idx, cudaStream_t stream);
  RefinerPointers stage_refiner_block(int block_idx, cudaStream_t stream);
  void run_token_refiner(const __nv_bfloat16* raw_text, int rows, __nv_bfloat16* out_text, cudaStream_t stream);
  void run_transformer_blocks(KVCache& cache, __nv_bfloat16* h, int seq_len, int kv_len,
                              const __nv_bfloat16* key_rope, const __nv_bfloat16* query_rope,
                              const __nv_bfloat16* d_silu_temb, int num_timesteps, const std::int32_t* d_adaln_idx,
                              cudaStream_t stream);

  std::unique_ptr<Safetensors> st_;
  std::string prefix_;
  gpu::Profile profile_;
  int device_ = 0;
  int num_blocks_ = k_num_blocks;
  bool is_quantized_ = false;
  int temb_dim_ = k_time_embed_dim;
  int group_size_ = 64;
  int lora_rank_ = 32;

  std::vector<float> time_w1_;
  std::vector<float> time_b1_;
  std::vector<float> time_w2_;
  std::vector<float> time_b2_;
  std::vector<float> curve_table_;

  Arena static_arena_;
  Arena block_arena_;
  Arena resident_arena_;
  Arena scratch_arena_;
  StaticWeights w_{};
  std::vector<RefinerPointers> resident_refiners_;
  std::vector<BlockPointers> resident_blocks_;
  std::unique_ptr<Pinned> pinned_stage_;
};

}
