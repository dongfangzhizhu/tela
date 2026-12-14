#include "models/realita/dit_streaming.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/h3/kernels/dit_embed.h"
#include "models/realita/dit_quantize.h"
#include "models/realita/kernels/rope_kv.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/mlp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tela::models::realita {
namespace {

constexpr int k_adaln_outputs = k_modalities * 6 * k_hidden;
constexpr int k_head_adaln_outputs = 2 * k_hidden;
constexpr int k_rope_pairs = 48;

std::string detect_prefix(const Safetensors& st, bool& is_quantized) {
  is_quantized = st.has("curve_table") && st.has("transformer_blocks.0.qkv.qweight");
  if (is_quantized) return "";
  for (const char* pfx : {"", "transformer.", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "proj_in.weight") && st.has(p + "transformer_blocks.0.attn.to_q.weight")) {
      return p;
    }
  }
  throw std::runtime_error("realita: checkpoint missing expected MiniMaxH3 transformer keys");
}

std::vector<float> read_f32_tensor(const Safetensors& st, const std::string& name, std::size_t expected_elems) {
  const TensorView& tv = st.at(name);
  std::size_t elems = 1;
  for (std::int64_t d : tv.shape) elems *= static_cast<std::size_t>(d);
  if (elems != expected_elems) {
    throw std::runtime_error("realita: unexpected element count for " + name);
  }
  std::vector<float> out(elems);
  if (tv.dtype == Dtype::f32) {
    std::memcpy(out.data(), tv.data, elems * sizeof(float));
  } else if (tv.dtype == Dtype::bf16) {
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(tv.data);
    for (std::size_t i = 0; i < elems; ++i) out[i] = __bfloat162float(src[i]);
  } else {
    throw std::runtime_error("realita: unsupported float dtype for " + name);
  }
  return out;
}

std::vector<__nv_bfloat16> read_bf16_tensor(const Safetensors& st, const std::string& name,
                                            std::size_t expected_elems) {
  const TensorView& tv = st.at(name);
  std::size_t elems = 1;
  for (std::int64_t d : tv.shape) elems *= static_cast<std::size_t>(d);
  if (elems != expected_elems) {
    throw std::runtime_error("realita: unexpected element count for " + name);
  }
  std::vector<__nv_bfloat16> out(elems);
  if (tv.dtype == Dtype::bf16) {
    std::memcpy(out.data(), tv.data, elems * sizeof(__nv_bfloat16));
  } else if (tv.dtype == Dtype::f32) {
    const auto* src = reinterpret_cast<const float*>(tv.data);
    for (std::size_t i = 0; i < elems; ++i) out[i] = __float2bfloat16(src[i]);
  } else {
    throw std::runtime_error("realita: unsupported bf16 dtype for " + name);
  }
  return out;
}

void copy_bf16_tensor_to_gpu(const Safetensors& st, const std::string& name, std::size_t elems,
                             __nv_bfloat16* dst, Pinned& pinned_stage, cudaStream_t stream,
                             bool swap_halves = false) {
  const TensorView& tv = st.at(name);
  const std::size_t bytes = elems * sizeof(__nv_bfloat16);
  if (bytes > pinned_stage.size()) {
    throw std::runtime_error("realita: tensor exceeds pinned staging buffer: " + name);
  }
  if (tv.dtype == Dtype::bf16) {
    if (tv.bytes != bytes) throw std::runtime_error("realita: byte size mismatch for " + name);
    const ByteSource src = st.slice(tv);
    src.file->read_cached(src.offset_bytes, pinned_stage.data(), bytes);
  } else {
    const std::vector<__nv_bfloat16> conv = read_bf16_tensor(st, name, elems);
    std::memcpy(pinned_stage.data(), conv.data(), bytes);
  }
  if (swap_halves) {
    auto* bf = reinterpret_cast<__nv_bfloat16*>(pinned_stage.data());
    const std::size_t half = elems / 2;
    std::swap_ranges(bf, bf + half, bf + half);
  }
  CUDA_CHECK(cudaMemcpyAsync(dst, pinned_stage.data(), bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
}

linear::Weight make_bf16_weight(const __nv_bfloat16* w, int out_rows, int in_cols,
                                  const __nv_bfloat16* bias = nullptr) noexcept {
  linear::Weight lw{};
  lw.rows = out_rows;
  lw.cols = in_cols;
  lw.codes = const_cast<__nv_bfloat16*>(w);
  lw.bias = bias;
  return lw;
}

nn::Linear make_bf16_linear(const __nv_bfloat16* w, int out_rows, int in_cols,
                            const __nv_bfloat16* bias = nullptr) noexcept {
  return {.w = make_bf16_weight(w, out_rows, in_cols, bias),
          .format = linear::Format::bf16,
          .path = linear::Path::base,
          .branch = {},
          .chunk_rows = 0};
}

nn::Linear make_layer_linear(const linear::Weight& lw, bool is_quantized) noexcept {
  return {.w = lw,
          .format = is_quantized ? linear::Format::int4 : linear::Format::bf16,
          .path = is_quantized ? linear::Path::w4a8 : linear::Path::base,
          .branch = {},
          .chunk_rows = 0};
}

float silu_f32(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

}

StreamingDit::StreamingDit(std::unique_ptr<Safetensors> st, std::string prefix, const gpu::Profile& profile,
                           int device, int num_blocks, bool is_quantized)
    : st_(std::move(st)),
      prefix_(std::move(prefix)),
      profile_(profile),
      device_(device),
      num_blocks_(num_blocks),
      is_quantized_(is_quantized) {}

StreamingDit::~StreamingDit() { release_vram(); }

void StreamingDit::release_vram() noexcept {
  gpu::NothrowDeviceGuard guard(device_);
  static_arena_.release();
  block_arena_.release();
  resident_arena_.release();
  scratch_arena_.release();
  resident_refiners_.clear();
  resident_blocks_.clear();
  w_ = {};
}

std::unique_ptr<StreamingDit> StreamingDit::load(const std::filesystem::path& checkpoint, const gpu::Profile& profile,
                                                 int device, cudaStream_t stream, int max_blocks) {
  if (max_blocks < 1 || max_blocks > k_num_blocks) {
    throw std::runtime_error("realita: max_blocks must be in [1, 50]");
  }
  const std::filesystem::path resolved = Safetensors::resolve_checkpoint_path(checkpoint);
  auto st = std::make_unique<Safetensors>(resolved);
  bool is_quantized = false;
  std::string prefix = detect_prefix(*st, is_quantized);
  int eff_blocks = max_blocks;
  if (is_quantized) {
    if (const auto it = st->metadata().find("tela_blocks"); it != st->metadata().end()) {
      eff_blocks = std::min(eff_blocks, std::stoi(it->second));
    }
  }
  std::unique_ptr<StreamingDit> dit(
      new StreamingDit(std::move(st), std::move(prefix), profile, device, eff_blocks, is_quantized));
  if (is_quantized) {
    dit->load_quantized_resident(stream);
  } else {
    dit->load_static_weights(stream);
  }
  return dit;
}

void StreamingDit::load_static_weights(cudaStream_t stream) {
  gpu::DeviceGuard guard(device_);
  const std::string& p = prefix_;

  time_w1_ = read_f32_tensor(*st_, p + "time_embedder.linear_1.weight",
                             std::size_t(k_time_embed_hidden) * k_freq_dim);
  time_b1_ = read_f32_tensor(*st_, p + "time_embedder.linear_1.bias", k_time_embed_hidden);
  time_w2_ = read_f32_tensor(*st_, p + "time_embedder.linear_2.weight",
                             std::size_t(k_time_embed_dim) * k_time_embed_hidden);
  time_b2_ = read_f32_tensor(*st_, p + "time_embedder.linear_2.bias", k_time_embed_dim);

  auto carve_static = [&](Bump& b) {
    w_.proj_in_w = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_video_in, 256);
    w_.proj_in_b = b.alloc<float>(k_hidden, 256);
    w_.audio_proj_in_w = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_audio_in, 256);
    w_.audio_proj_in_b = b.alloc<float>(k_hidden, 256);
    w_.context_w = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_text_dim, 256);
    w_.context_b = b.alloc<__nv_bfloat16>(k_hidden, 256);
    w_.refiner_final_norm = b.alloc<__nv_bfloat16>(k_hidden, 256);
    w_.norm_out_norm = b.alloc<__nv_bfloat16>(k_hidden, 256);
    w_.norm_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_head_adaln_outputs) * k_time_embed_dim, 256);
    w_.norm_out_b = b.alloc<__nv_bfloat16>(k_head_adaln_outputs, 256);
    w_.proj_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_video_in) * k_hidden, 256);
    w_.proj_out_b = b.alloc<float>(k_video_in, 256);
    w_.audio_proj_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_audio_in) * k_hidden, 256);
    w_.audio_proj_out_b = b.alloc<float>(k_audio_in, 256);
    w_.inv_freq = b.alloc<float>(k_rope_freqs, 256);
  };

  Bump measure = Bump::measure();
  carve_static(measure);
  static_arena_.resize(measure.bytes());
  Bump live = Bump::over(static_arena_.at(0), static_arena_.capacity());
  carve_static(live);

  auto upload_bf16 = [&](const std::string& name, std::size_t n, const __nv_bfloat16* dst) {
    const std::vector<__nv_bfloat16> h = read_bf16_tensor(*st_, p + name, n);
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__nv_bfloat16*>(dst), h.data(), n * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
  };
  auto upload_f32 = [&](const std::string& name, std::size_t n, const float* dst) {
    const std::vector<float> h = read_f32_tensor(*st_, p + name, n);
    CUDA_CHECK(cudaMemcpyAsync(const_cast<float*>(dst), h.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  };

  upload_bf16("proj_in.weight", std::size_t(k_hidden) * k_video_in, w_.proj_in_w);
  upload_f32("proj_in.bias", k_hidden, w_.proj_in_b);
  upload_bf16("audio_proj_in.weight", std::size_t(k_hidden) * k_audio_in, w_.audio_proj_in_w);
  upload_f32("audio_proj_in.bias", k_hidden, w_.audio_proj_in_b);
  upload_bf16("context_embedder.weight", std::size_t(k_hidden) * k_text_dim, w_.context_w);
  upload_bf16("context_embedder.bias", k_hidden, w_.context_b);
  upload_bf16("token_refiner.final_norm.weight", k_hidden, w_.refiner_final_norm);
  upload_bf16("norm_out.norm.weight", k_hidden, w_.norm_out_norm);
  upload_bf16("norm_out.linear.weight", std::size_t(k_head_adaln_outputs) * k_time_embed_dim, w_.norm_out_w);
  upload_bf16("norm_out.linear.bias", k_head_adaln_outputs, w_.norm_out_b);
  upload_bf16("proj_out.weight", std::size_t(k_video_in) * k_hidden, w_.proj_out_w);
  upload_f32("proj_out.bias", k_video_in, w_.proj_out_b);
  upload_bf16("audio_proj_out.weight", std::size_t(k_audio_in) * k_hidden, w_.audio_proj_out_w);
  upload_f32("audio_proj_out.bias", k_audio_in, w_.audio_proj_out_b);

  std::vector<float> inv_freq(k_rope_freqs);
  for (int i = 0; i < k_rope_freqs; ++i) {
    inv_freq[static_cast<std::size_t>(i)] =
        1.0f / std::pow(k_rope_theta, float(2 * i) / float(2 * k_rope_freqs));
  }
  CUDA_CHECK(cudaMemcpyAsync(const_cast<float*>(w_.inv_freq), inv_freq.data(), inv_freq.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));

  Bump blk_m = Bump::measure();
  (void)blk_m.alloc<__nv_bfloat16>(std::size_t(3) * k_attn_dim * k_hidden, 256);
  (void)blk_m.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_attn_dim, 256);
  (void)blk_m.alloc<__nv_bfloat16>(std::size_t(2) * k_ffn * k_hidden, 256);
  (void)blk_m.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_ffn, 256);
  (void)blk_m.alloc<__nv_bfloat16>(k_hidden, 256);
  (void)blk_m.alloc<__nv_bfloat16>(k_hidden, 256);
  (void)blk_m.alloc<__nv_bfloat16>(k_head_dim, 256);
  (void)blk_m.alloc<__nv_bfloat16>(k_head_dim, 256);
  (void)blk_m.alloc<__nv_bfloat16>(std::size_t(k_adaln_outputs) * k_time_embed_dim, 256);
  (void)blk_m.alloc<__nv_bfloat16>(k_adaln_outputs, 256);
  block_arena_.resize(blk_m.bytes());
  const std::size_t max_tensor_bytes =
      std::max(std::size_t(2) * k_ffn * k_hidden, std::size_t(k_adaln_outputs) * k_time_embed_dim) *
      sizeof(__nv_bfloat16);
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t headroom = os::host_pin_headroom_bytes();
  const std::size_t avail = std::min(mem.available_bytes, mem.commit_available_bytes);
  if (avail >= max_tensor_bytes + headroom) {
    pinned_stage_ = std::make_unique<Pinned>(max_tensor_bytes, headroom);
  } else {
    pinned_stage_ = Pinned::unpinned(max_tensor_bytes);
  }
  st_->advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
  gpu::sync_setup(stream);
}

void StreamingDit::load_quantized_resident(cudaStream_t stream) {
  gpu::DeviceGuard guard(device_);
  const auto& meta = st_->metadata();
  if (const auto it = meta.find("tela_curve_dim"); it != meta.end()) temb_dim_ = std::stoi(it->second);
  else temb_dim_ = k_curve_dim;
  if (const auto it = meta.find("tela_group_size"); it != meta.end()) group_size_ = std::stoi(it->second);
  if (const auto it = meta.find("tela_rank"); it != meta.end()) lora_rank_ = std::stoi(it->second);

  curve_table_ = read_f32_tensor(*st_, "curve_table", std::size_t(k_curve_rows) * temb_dim_);

  auto carve_int4 = [&](Bump& b, int rows, int cols) {
    linear::Weight lw{};
    lw.rows = rows;
    lw.cols = cols;
    lw.group_size = group_size_;
    lw.rank = lora_rank_;
    lw.codes = b.alloc<std::uint8_t>(std::size_t(rows) * (cols / 2), 256);
    lw.w_scale = b.alloc<__half>(std::size_t(cols / group_size_) * rows, 256);
    lw.lora_up = b.alloc<__nv_bfloat16>(std::size_t(rows) * lora_rank_, 256);
    lw.lora_down = b.alloc<__nv_bfloat16>(std::size_t(lora_rank_) * cols, 256);
    lw.smooth_scale = b.alloc<__nv_bfloat16>(cols, 256);
    return lw;
  };

  auto carve_all = [&](Bump& b, bool record) {
    w_.proj_in_w = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_video_in, 256);
    w_.proj_in_b = b.alloc<float>(k_hidden, 256);
    w_.audio_proj_in_w = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_audio_in, 256);
    w_.audio_proj_in_b = b.alloc<float>(k_hidden, 256);
    w_.context_w = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_text_dim, 256);
    w_.context_b = b.alloc<__nv_bfloat16>(k_hidden, 256);
    w_.refiner_final_norm = b.alloc<__nv_bfloat16>(k_hidden, 256);
    w_.norm_out_norm = b.alloc<__nv_bfloat16>(k_hidden, 256);
    w_.norm_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_head_adaln_outputs) * temb_dim_, 256);
    w_.norm_out_b = b.alloc<__nv_bfloat16>(k_head_adaln_outputs, 256);
    w_.proj_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_video_in) * k_hidden, 256);
    w_.proj_out_b = b.alloc<float>(k_video_in, 256);
    w_.audio_proj_out_w = b.alloc<__nv_bfloat16>(std::size_t(k_audio_in) * k_hidden, 256);
    w_.audio_proj_out_b = b.alloc<float>(k_audio_in, 256);
    w_.inv_freq = b.alloc<float>(k_rope_freqs, 256);

    if (record) {
      resident_refiners_.resize(k_num_refiner_blocks);
      resident_blocks_.resize(static_cast<std::size_t>(num_blocks_));
    }
    for (int i = 0; i < k_num_refiner_blocks; ++i) {
      RefinerPointers rp{};
      rp.norm1_w = b.alloc<__nv_bfloat16>(k_hidden, 256);
      rp.norm2_w = b.alloc<__nv_bfloat16>(k_hidden, 256);
      rp.q_norm_w = b.alloc<__nv_bfloat16>(k_head_dim, 256);
      rp.k_norm_w = b.alloc<__nv_bfloat16>(k_head_dim, 256);
      rp.qkv = carve_int4(b, 3 * k_attn_dim, k_hidden);
      rp.out = carve_int4(b, k_hidden, k_attn_dim);
      rp.fc1 = carve_int4(b, 2 * k_ffn, k_hidden);
      rp.fc2 = carve_int4(b, k_hidden, k_ffn);
      if (record) resident_refiners_[static_cast<std::size_t>(i)] = rp;
    }
    for (int i = 0; i < num_blocks_; ++i) {
      BlockPointers bp{};
      bp.norm1_w = b.alloc<__nv_bfloat16>(k_hidden, 256);
      bp.norm2_w = b.alloc<__nv_bfloat16>(k_hidden, 256);
      bp.q_norm_w = b.alloc<__nv_bfloat16>(k_head_dim, 256);
      bp.k_norm_w = b.alloc<__nv_bfloat16>(k_head_dim, 256);
      bp.adaln_w = b.alloc<__nv_bfloat16>(std::size_t(k_adaln_outputs) * temb_dim_, 256);
      bp.adaln_b = b.alloc<__nv_bfloat16>(k_adaln_outputs, 256);
      bp.qkv = carve_int4(b, 3 * k_attn_dim, k_hidden);
      bp.out = carve_int4(b, k_hidden, k_attn_dim);
      bp.fc1 = carve_int4(b, 2 * k_ffn, k_hidden);
      bp.fc2 = carve_int4(b, k_hidden, k_ffn);
      if (record) resident_blocks_[static_cast<std::size_t>(i)] = bp;
    }
  };

  Bump m = Bump::measure();
  carve_all(m, false);
  resident_arena_.resize(m.bytes());
  Bump live = Bump::over(resident_arena_.at(0), resident_arena_.capacity());
  carve_all(live, true);

  const std::size_t max_piece = std::size_t(2) * k_ffn * (k_hidden / 2);
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t headroom = os::host_pin_headroom_bytes();
  const std::size_t avail = std::min(mem.available_bytes, mem.commit_available_bytes);
  std::unique_ptr<Pinned> pin = (avail >= max_piece + headroom) ? std::make_unique<Pinned>(max_piece, headroom)
                                                                : Pinned::unpinned(max_piece);

  auto upload_raw = [&](const std::string& name, const void* dst_dev) {
    const TensorView& tv = st_->at(name);
    const ByteSource src = st_->slice(tv);
    src.file->read_cached(src.offset_bytes, pin->data(), tv.bytes);
    CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(dst_dev), pin->data(), tv.bytes, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
  };
  auto upload_int4 = [&](const std::string& stem, const linear::Weight& lw) {
    upload_raw(stem + ".qweight", lw.codes);
    upload_raw(stem + ".w_scale", lw.w_scale);
    upload_raw(stem + ".lora_up", lw.lora_up);
    upload_raw(stem + ".lora_down", lw.lora_down);
    upload_raw(stem + ".smooth", lw.smooth_scale);
  };

  upload_raw("proj_in.weight", w_.proj_in_w);
  upload_raw("proj_in.bias", w_.proj_in_b);
  upload_raw("audio_proj_in.weight", w_.audio_proj_in_w);
  upload_raw("audio_proj_in.bias", w_.audio_proj_in_b);
  upload_raw("context_embedder.weight", w_.context_w);
  upload_raw("context_embedder.bias", w_.context_b);
  upload_raw("token_refiner.final_norm.weight", w_.refiner_final_norm);
  upload_raw("norm_out.norm.weight", w_.norm_out_norm);
  upload_raw("norm_out.adaln_folded", w_.norm_out_w);
  upload_raw("norm_out.linear.bias", w_.norm_out_b);
  upload_raw("proj_out.weight", w_.proj_out_w);
  upload_raw("proj_out.bias", w_.proj_out_b);
  upload_raw("audio_proj_out.weight", w_.audio_proj_out_w);
  upload_raw("audio_proj_out.bias", w_.audio_proj_out_b);

  std::vector<float> inv_freq(k_rope_freqs);
  for (int i = 0; i < k_rope_freqs; ++i) {
    inv_freq[static_cast<std::size_t>(i)] =
        1.0f / std::pow(k_rope_theta, float(2 * i) / float(2 * k_rope_freqs));
  }
  CUDA_CHECK(cudaMemcpyAsync(const_cast<float*>(w_.inv_freq), inv_freq.data(), inv_freq.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));

  for (int i = 0; i < k_num_refiner_blocks; ++i) {
    const std::string at = "token_refiner.refiner_blocks." + std::to_string(i);
    const RefinerPointers& rp = resident_refiners_[static_cast<std::size_t>(i)];
    upload_raw(at + ".norm1.weight", rp.norm1_w);
    upload_raw(at + ".norm2.weight", rp.norm2_w);
    upload_raw(at + ".attn.norm_q.weight", rp.q_norm_w);
    upload_raw(at + ".attn.norm_k.weight", rp.k_norm_w);
    upload_int4(at + ".qkv", rp.qkv);
    upload_int4(at + ".out", rp.out);
    upload_int4(at + ".fc1", rp.fc1);
    upload_int4(at + ".fc2", rp.fc2);
  }
  for (int i = 0; i < num_blocks_; ++i) {
    const std::string at = "transformer_blocks." + std::to_string(i);
    const BlockPointers& bp = resident_blocks_[static_cast<std::size_t>(i)];
    upload_raw(at + ".norm1.weight", bp.norm1_w);
    upload_raw(at + ".norm2.weight", bp.norm2_w);
    upload_raw(at + ".attn.norm_q.weight", bp.q_norm_w);
    upload_raw(at + ".attn.norm_k.weight", bp.k_norm_w);
    upload_raw(at + ".adaln_folded", bp.adaln_w);
    upload_raw(at + ".adaln_proj.linear.bias", bp.adaln_b);
    upload_int4(at + ".qkv", bp.qkv);
    upload_int4(at + ".out", bp.out);
    upload_int4(at + ".fc1", bp.fc1);
    upload_int4(at + ".fc2", bp.fc2);
  }

  st_->advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
  st_.reset();
  gpu::sync_setup(stream);
}

std::vector<__nv_bfloat16> StreamingDit::compute_silu_temb(std::span<const float> timesteps) const {
  if (is_quantized_) {
    const std::vector<float> sampled = sample_curve_table(curve_table_, k_curve_rows, temb_dim_, timesteps);
    std::vector<__nv_bfloat16> out(sampled.size());
    for (std::size_t i = 0; i < sampled.size(); ++i) out[i] = __float2bfloat16(sampled[i]);
    return out;
  }
  const int n = static_cast<int>(timesteps.size());
  std::vector<__nv_bfloat16> out(std::size_t(n) * k_time_embed_dim);
  constexpr int half = k_freq_dim / 2;
  std::vector<float> freqs(half);
  const double log_max = std::log(10000.0);
  for (int i = 0; i < half; ++i) {
    freqs[static_cast<std::size_t>(i)] = static_cast<float>(std::exp(-log_max * double(i) / double(half)));
  }

  std::vector<float> sin_emb(k_freq_dim);
  std::vector<float> h1(k_time_embed_hidden);
  for (int t_idx = 0; t_idx < n; ++t_idx) {
    const float t_scaled = timesteps[static_cast<std::size_t>(t_idx)];
    for (int i = 0; i < half; ++i) {
      const float ang = t_scaled * freqs[static_cast<std::size_t>(i)];
      sin_emb[static_cast<std::size_t>(i)] = std::cos(ang);
      sin_emb[static_cast<std::size_t>(half + i)] = std::sin(ang);
    }
    for (int r = 0; r < k_time_embed_hidden; ++r) {
      float acc = time_b1_[static_cast<std::size_t>(r)];
      const float* row = time_w1_.data() + std::size_t(r) * k_freq_dim;
      for (int c = 0; c < k_freq_dim; ++c) acc += row[c] * sin_emb[static_cast<std::size_t>(c)];
      h1[static_cast<std::size_t>(r)] = silu_f32(acc);
    }
    for (int r = 0; r < k_time_embed_dim; ++r) {
      float acc = time_b2_[static_cast<std::size_t>(r)];
      const float* row = time_w2_.data() + std::size_t(r) * k_time_embed_hidden;
      for (int c = 0; c < k_time_embed_hidden; ++c) acc += row[c] * h1[static_cast<std::size_t>(c)];
      out[std::size_t(t_idx) * k_time_embed_dim + r] = __float2bfloat16(silu_f32(acc));
    }
  }
  return out;
}

StreamingDit::BlockPointers StreamingDit::stage_block(int block_idx, cudaStream_t stream) {
  if (is_quantized_) return resident_blocks_[static_cast<std::size_t>(block_idx)];
  Bump b = Bump::over(block_arena_.at(0), block_arena_.capacity());
  __nv_bfloat16* qkv = b.alloc<__nv_bfloat16>(std::size_t(3) * k_attn_dim * k_hidden, 256);
  __nv_bfloat16* out = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_attn_dim, 256);
  __nv_bfloat16* fc1 = b.alloc<__nv_bfloat16>(std::size_t(2) * k_ffn * k_hidden, 256);
  __nv_bfloat16* fc2 = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_ffn, 256);
  __nv_bfloat16* norm1 = b.alloc<__nv_bfloat16>(k_hidden, 256);
  __nv_bfloat16* norm2 = b.alloc<__nv_bfloat16>(k_hidden, 256);
  __nv_bfloat16* qn = b.alloc<__nv_bfloat16>(k_head_dim, 256);
  __nv_bfloat16* kn = b.alloc<__nv_bfloat16>(k_head_dim, 256);
  __nv_bfloat16* adaln_w = b.alloc<__nv_bfloat16>(std::size_t(k_adaln_outputs) * k_time_embed_dim, 256);
  __nv_bfloat16* adaln_b = b.alloc<__nv_bfloat16>(k_adaln_outputs, 256);

  const std::string at = prefix_ + "transformer_blocks." + std::to_string(block_idx) + ".";
  const std::size_t q_elems = std::size_t(k_attn_dim) * k_hidden;
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_q.weight", q_elems, qkv, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_k.weight", q_elems, qkv + q_elems, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_v.weight", q_elems, qkv + 2 * q_elems, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_out.0.weight", std::size_t(k_hidden) * k_attn_dim, out, *pinned_stage_,
                          stream);
  copy_bf16_tensor_to_gpu(*st_, at + "ff.net.0.proj.weight", std::size_t(2) * k_ffn * k_hidden, fc1, *pinned_stage_,
                          stream, true);
  copy_bf16_tensor_to_gpu(*st_, at + "ff.net.2.weight", std::size_t(k_hidden) * k_ffn, fc2, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "norm1.weight", k_hidden, norm1, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "norm2.weight", k_hidden, norm2, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.norm_q.weight", k_head_dim, qn, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.norm_k.weight", k_head_dim, kn, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "adaln_proj.linear.weight", std::size_t(k_adaln_outputs) * k_time_embed_dim,
                          adaln_w, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "adaln_proj.linear.bias", k_adaln_outputs, adaln_b, *pinned_stage_, stream);

  return {make_bf16_weight(qkv, 3 * k_attn_dim, k_hidden),
          make_bf16_weight(out, k_hidden, k_attn_dim),
          make_bf16_weight(fc1, 2 * k_ffn, k_hidden),
          make_bf16_weight(fc2, k_hidden, k_ffn),
          norm1,
          norm2,
          qn,
          kn,
          adaln_w,
          adaln_b};
}

StreamingDit::RefinerPointers StreamingDit::stage_refiner_block(int block_idx, cudaStream_t stream) {
  if (is_quantized_) return resident_refiners_[static_cast<std::size_t>(block_idx)];
  Bump b = Bump::over(block_arena_.at(0), block_arena_.capacity());
  __nv_bfloat16* qkv = b.alloc<__nv_bfloat16>(std::size_t(3) * k_attn_dim * k_hidden, 256);
  __nv_bfloat16* out = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_attn_dim, 256);
  __nv_bfloat16* fc1 = b.alloc<__nv_bfloat16>(std::size_t(2) * k_ffn * k_hidden, 256);
  __nv_bfloat16* fc2 = b.alloc<__nv_bfloat16>(std::size_t(k_hidden) * k_ffn, 256);
  __nv_bfloat16* norm1 = b.alloc<__nv_bfloat16>(k_hidden, 256);
  __nv_bfloat16* norm2 = b.alloc<__nv_bfloat16>(k_hidden, 256);
  __nv_bfloat16* qn = b.alloc<__nv_bfloat16>(k_head_dim, 256);
  __nv_bfloat16* kn = b.alloc<__nv_bfloat16>(k_head_dim, 256);

  const std::string at = prefix_ + "token_refiner.refiner_blocks." + std::to_string(block_idx) + ".";
  const std::size_t q_elems = std::size_t(k_attn_dim) * k_hidden;
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_q.weight", q_elems, qkv, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_k.weight", q_elems, qkv + q_elems, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_v.weight", q_elems, qkv + 2 * q_elems, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.to_out.0.weight", std::size_t(k_hidden) * k_attn_dim, out, *pinned_stage_,
                          stream);
  copy_bf16_tensor_to_gpu(*st_, at + "ff.net.0.proj.weight", std::size_t(2) * k_ffn * k_hidden, fc1, *pinned_stage_,
                          stream, true);
  copy_bf16_tensor_to_gpu(*st_, at + "ff.net.2.weight", std::size_t(k_hidden) * k_ffn, fc2, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "norm1.weight", k_hidden, norm1, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "norm2.weight", k_hidden, norm2, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.norm_q.weight", k_head_dim, qn, *pinned_stage_, stream);
  copy_bf16_tensor_to_gpu(*st_, at + "attn.norm_k.weight", k_head_dim, kn, *pinned_stage_, stream);

  return {make_bf16_weight(qkv, 3 * k_attn_dim, k_hidden),
          make_bf16_weight(out, k_hidden, k_attn_dim),
          make_bf16_weight(fc1, 2 * k_ffn, k_hidden),
          make_bf16_weight(fc2, k_hidden, k_ffn),
          norm1,
          norm2,
          qn,
          kn};
}

void StreamingDit::run_token_refiner(const __nv_bfloat16* raw_text, int rows, __nv_bfloat16* out_text,
                                     cudaStream_t stream) {
  const attn::Path attn_path = profile_.precision.dense;
  const std::size_t attn_ws_bytes = attn::workspace_bytes(attn_path, rows, k_num_heads, rows);

  auto measure_or_run = [&](nn::Ctx& c, bool run) {
    auto ctx_lin = make_bf16_linear(w_.context_w, k_hidden, k_text_dim, w_.context_b);
    if (run) ctx_lin.forward(c, {raw_text, rows, k_text_dim}, {out_text, rows, k_hidden});
    else ctx_lin.forward(c, {nullptr, rows, k_text_dim}, {nullptr, rows, k_hidden});

    auto normed = c.alloc<__nv_bfloat16>(rows, k_hidden);
    auto qkv = c.alloc<__nv_bfloat16>(rows, 3 * k_attn_dim);
    auto q = c.alloc<__nv_bfloat16>(rows, k_attn_dim);
    auto k = c.alloc<__nv_bfloat16>(rows, k_attn_dim);
    auto v = c.alloc<__nv_bfloat16>(rows, k_attn_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(rows, k_attn_dim);
    auto proj_out = c.alloc<__nv_bfloat16>(rows, k_hidden);
    auto ws = c.alloc_ws(attn_ws_bytes);

    for (int bi = 0; bi < k_num_refiner_blocks; ++bi) {
      RefinerPointers rp{};
      if (run) {
        rp = stage_refiner_block(bi, stream);
      } else {
        rp.qkv = make_bf16_weight(nullptr, 3 * k_attn_dim, k_hidden);
        rp.out = make_bf16_weight(nullptr, k_hidden, k_attn_dim);
        rp.fc1 = make_bf16_weight(nullptr, 2 * k_ffn, k_hidden);
        rp.fc2 = make_bf16_weight(nullptr, k_hidden, k_ffn);
        rp.qkv.rank = lora_rank_;
        rp.out.rank = lora_rank_;
        rp.fc1.rank = lora_rank_;
        rp.fc2.rank = lora_rank_;
        rp.qkv.group_size = group_size_;
        rp.out.group_size = group_size_;
        rp.fc1.group_size = group_size_;
        rp.fc2.group_size = group_size_;
        rp.fc2.lora_down = is_quantized_ ? reinterpret_cast<const __nv_bfloat16*>(256) : nullptr;
      }
      auto qkv_lin = make_layer_linear(rp.qkv, is_quantized_);
      auto out_lin = make_layer_linear(rp.out, is_quantized_);
      nn::Mlp mlp{make_layer_linear(rp.fc1, is_quantized_), make_layer_linear(rp.fc2, is_quantized_),
                  nn::Activation::swiglu, 4096, 0, false};

      if (run) norm::rms_norm(out_text, rp.norm1_w, rows, k_hidden, k_norm_eps, normed.data, stream);
      {
        auto s = c.scope();
        qkv_lin.forward(c, normed, qkv);
      }
      if (run) {
        kernels::qkv_qknorm_split(qkv.data, rp.q_norm_w, rp.k_norm_w, k_norm_eps, rows, k_num_heads, q.data, k.data,
                                  v.data, stream);
        attn::Args args;
        args.q = q.data;
        args.k = k.data;
        args.v = v.data;
        args.rows = rows;
        args.kv_rows = rows;
        args.heads = k_num_heads;
        args.device = gpu::device(profile_.facts);
        args.path = attn_path;
        args.workspace = ws.data;
        args.workspace_bytes = ws.bytes;
        args.out = attn_out.data;
        attn::Plan aplan;
        aplan.keys = attn::Keys::all;
        aplan.rows.active_rows = rows;
        attn::attend(args, aplan, stream);
      }
      {
        auto s = c.scope();
        out_lin.forward(c, attn_out, proj_out);
      }
      if (run) norm::add_inplace(out_text, proj_out.data, std::size_t(rows) * k_hidden, stream);

      if (run) norm::rms_norm(out_text, rp.norm2_w, rows, k_hidden, k_norm_eps, normed.data, stream);
      {
        auto s = c.scope();
        mlp.forward(c, normed, proj_out);
      }
      if (run) norm::add_inplace(out_text, proj_out.data, std::size_t(rows) * k_hidden, stream);
    }
    if (run) norm::rms_norm(out_text, w_.refiner_final_norm, rows, k_hidden, k_norm_eps, out_text, stream);
  };

  nn::Ctx m = nn::Ctx::measure();
  measure_or_run(m, false);
  Arena ref_ws;
  ref_ws.resize(m.total_bytes());
  nn::Ctx live = nn::Ctx::over(ref_ws.at(0), ref_ws.capacity(), stream);
  measure_or_run(live, true);
}

void StreamingDit::run_transformer_blocks(KVCache& cache, __nv_bfloat16* h, int seq_len, int kv_len,
                                          const __nv_bfloat16* key_rope, const __nv_bfloat16* query_rope,
                                          const __nv_bfloat16* d_silu_temb, int num_timesteps,
                                          const std::int32_t* d_adaln_idx, cudaStream_t stream) {
  const attn::Path attn_path = profile_.precision.dense;
  const std::size_t attn_ws_bytes = attn::workspace_bytes(attn_path, seq_len, k_num_heads, kv_len);

  auto measure_or_run = [&](nn::Ctx& c, bool run) {
    auto adaln_bf16 = c.alloc<__nv_bfloat16>(num_timesteps, k_adaln_outputs);
    auto adaln_f32 = c.alloc<float>(num_timesteps, k_adaln_outputs);
    auto normed = c.alloc<__nv_bfloat16>(seq_len, k_hidden);
    auto qkv = c.alloc<__nv_bfloat16>(seq_len, 3 * k_attn_dim);
    auto q = c.alloc<__nv_bfloat16>(seq_len, k_attn_dim);
    auto k_cur = c.alloc<__nv_bfloat16>(seq_len, k_attn_dim);
    auto v_cur = c.alloc<__nv_bfloat16>(seq_len, k_attn_dim);
    auto k_rot = c.alloc<__nv_bfloat16>(kv_len, k_attn_dim);
    auto attn_out = c.alloc<__nv_bfloat16>(seq_len, k_attn_dim);
    auto y = c.alloc<__nv_bfloat16>(seq_len, k_hidden);
    auto ws = c.alloc_ws(attn_ws_bytes);

    constexpr int k_stride = 6 * k_hidden;
    const int n_blocks = run ? num_blocks_ : 1;
    for (int bi = 0; bi < n_blocks; ++bi) {
      BlockPointers bp{};
      if (run) {
        bp = stage_block(bi, stream);
      } else {
        bp.qkv = make_bf16_weight(nullptr, 3 * k_attn_dim, k_hidden);
        bp.out = make_bf16_weight(nullptr, k_hidden, k_attn_dim);
        bp.fc1 = make_bf16_weight(nullptr, 2 * k_ffn, k_hidden);
        bp.fc2 = make_bf16_weight(nullptr, k_hidden, k_ffn);
        bp.qkv.rank = lora_rank_;
        bp.out.rank = lora_rank_;
        bp.fc1.rank = lora_rank_;
        bp.fc2.rank = lora_rank_;
        bp.qkv.group_size = group_size_;
        bp.out.group_size = group_size_;
        bp.fc1.group_size = group_size_;
        bp.fc2.group_size = group_size_;
        bp.fc2.lora_down = is_quantized_ ? reinterpret_cast<const __nv_bfloat16*>(256) : nullptr;
      }

      auto adaln_lin = make_bf16_linear(bp.adaln_w, k_adaln_outputs, temb_dim_);
      auto qkv_lin = make_layer_linear(bp.qkv, is_quantized_);
      auto out_lin = make_layer_linear(bp.out, is_quantized_);
      nn::Mlp mlp{make_layer_linear(bp.fc1, is_quantized_), make_layer_linear(bp.fc2, is_quantized_),
                  nn::Activation::swiglu, 4096, 0, false};

      {
        auto s = c.scope();
        adaln_lin.forward(c, {d_silu_temb, num_timesteps, temb_dim_}, adaln_bf16);
      }
      if (run) {
        kernels::bf16_to_f32_add_bias(adaln_bf16.data, bp.adaln_b, num_timesteps, k_adaln_outputs, adaln_f32.data,
                                      stream);
        norm::modulate_rows(h, bp.norm1_w, k_norm_eps, adaln_f32.data, adaln_f32.data + k_hidden, k_stride,
                            d_adaln_idx, seq_len, k_hidden, normed.data, stream);
      }
      {
        auto s = c.scope();
        qkv_lin.forward(c, normed, qkv);
      }
      if (run) {
        kernels::qkv_qknorm_split(qkv.data, bp.q_norm_w, bp.k_norm_w, k_norm_eps, seq_len, k_num_heads, q.data,
                                  k_cur.data, v_cur.data, stream);
        kernels::apply_rope_2x2(q.data, query_rope, seq_len, k_num_heads, q.data, stream);
        const JoinedKvView joined = cache.get_and_update(bi, k_cur.data, v_cur.data, seq_len, stream);
        kernels::apply_rope_2x2(joined.key, key_rope, joined.end_row, k_num_heads, k_rot.data, stream);

        attn::Args args;
        args.q = q.data;
        args.k = k_rot.data;
        args.v = joined.value;
        args.rows = seq_len;
        args.kv_rows = joined.end_row;
        args.heads = k_num_heads;
        args.device = gpu::device(profile_.facts);
        args.path = attn_path;
        args.workspace = ws.data;
        args.workspace_bytes = ws.bytes;
        args.out = attn_out.data;
        attn::Plan aplan;
        aplan.keys = attn::Keys::all;
        aplan.rows.active_rows = seq_len;
        attn::attend(args, aplan, stream);
      }
      {
        auto s = c.scope();
        out_lin.forward(c, attn_out, y);
      }
      if (run) {
        norm::gate_rows(h, y.data, adaln_f32.data + 2 * k_hidden, k_stride, d_adaln_idx, seq_len, k_hidden, stream);
        norm::modulate_rows(h, bp.norm2_w, k_norm_eps, adaln_f32.data + 3 * k_hidden, adaln_f32.data + 4 * k_hidden,
                            k_stride, d_adaln_idx, seq_len, k_hidden, normed.data, stream);
      }
      {
        auto s = c.scope();
        mlp.forward(c, normed, y);
      }
      if (run) {
        norm::gate_rows(h, y.data, adaln_f32.data + 5 * k_hidden, k_stride, d_adaln_idx, seq_len, k_hidden, stream);
      }
    }
  };

  nn::Ctx m = nn::Ctx::measure();
  measure_or_run(m, false);
  if (scratch_arena_.capacity() < m.total_bytes()) scratch_arena_.resize(m.total_bytes());
  nn::Ctx live = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
  measure_or_run(live, true);
}

void StreamingDit::forward_condition(KVCache& cache, const PackedLayout& layout, CacheKey entry_key,
                                     std::span<const CacheKey> prefix_keys, const __nv_bfloat16* text_embeds,
                                     const float* cond_video, const float* cond_audio, cudaStream_t stream) {
  gpu::DeviceGuard guard(device_);
  const RowTimesteps rt = build_row_timesteps(layout, 1.0f, 1.0f, k_ref_noise_aug, k_ref_audio_timestep);
  cache.prepare(entry_key, prefix_keys, true);
  cache.begin_condition();

  const std::vector<Pos3> prefix_pos = cache.condition_prefix_position_ids();
  std::vector<double> key_pos;
  key_pos.reserve((prefix_pos.size() + layout.position_ids.size()) * 3);
  for (const Pos3& p : prefix_pos) {
    key_pos.push_back(p.t);
    key_pos.push_back(p.h);
    key_pos.push_back(p.w);
  }
  for (const Pos3& p : layout.position_ids) {
    key_pos.push_back(p.t);
    key_pos.push_back(p.h);
    key_pos.push_back(p.w);
  }
  const int seq_len = layout.sequence_length;
  const int kv_len = static_cast<int>(prefix_pos.size()) + seq_len;

  std::vector<std::int32_t> adaln_idx(static_cast<std::size_t>(seq_len));
  for (int i = 0; i < seq_len; ++i) {
    adaln_idx[static_cast<std::size_t>(i)] =
        rt.inverse_indices[static_cast<std::size_t>(i)] * k_modalities +
        layout.token_tags[static_cast<std::size_t>(i)];
  }
  const std::vector<__nv_bfloat16> silu_temb = compute_silu_temb(rt.unique_values);

  Arena io_arena;
  auto carve_io = [&](Bump& b) {
    auto* h = b.alloc<__nv_bfloat16>(std::size_t(seq_len) * k_hidden, 256);
    auto* d_pos = b.alloc<double>(std::size_t(kv_len) * 3, 256);
    auto* d_rope = b.alloc<__nv_bfloat16>(std::size_t(kv_len) * k_rope_pairs * 4, 256);
    auto* d_temb = b.alloc<__nv_bfloat16>(silu_temb.size(), 256);
    auto* d_idx = b.alloc<std::int32_t>(seq_len, 256);
    return std::tuple{h, d_pos, d_rope, d_temb, d_idx};
  };
  Bump m = Bump::measure();
  (void)carve_io(m);
  io_arena.resize(m.bytes());
  Bump live = Bump::over(io_arena.at(0), io_arena.capacity());
  auto [d_h, d_pos, d_rope, d_temb, d_idx] = carve_io(live);

  CUDA_CHECK(cudaMemsetAsync(d_h, 0, std::size_t(seq_len) * k_hidden * sizeof(__nv_bfloat16), stream));
  if (layout.video_rows > 0) {
    if (!cond_video) throw std::runtime_error("realita: condition video states missing");
    embed::project(cond_video, layout.video_rows, k_video_in, w_.proj_in_w, w_.proj_in_b, d_h, stream);
  }
  if (layout.audio_rows > 0) {
    if (!cond_audio) throw std::runtime_error("realita: condition audio states missing");
    embed::project(cond_audio, layout.audio_rows, k_audio_in, w_.audio_proj_in_w, w_.audio_proj_in_b,
                   d_h + std::size_t(layout.video_rows) * k_hidden, stream);
  }
  if (layout.text_rows > 0) {
    if (!text_embeds) throw std::runtime_error("realita: condition text embeds missing");
    run_token_refiner(text_embeds, layout.text_rows,
                      d_h + std::size_t(layout.video_rows + layout.audio_rows) * k_hidden, stream);
  }

  CUDA_CHECK(cudaMemcpyAsync(d_pos, key_pos.data(), key_pos.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_temb, silu_temb.data(), silu_temb.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_idx, adaln_idx.data(), adaln_idx.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  embed::build_rope(d_pos, kv_len, w_.inv_freq, d_rope, stream);

  const __nv_bfloat16* query_rope = d_rope + std::size_t(kv_len - seq_len) * k_rope_pairs * 4;
  run_transformer_blocks(cache, d_h, seq_len, kv_len, d_rope, query_rope, d_temb,
                         static_cast<int>(rt.unique_values.size()), d_idx, stream);
}

ChunkVelocity StreamingDit::forward_chunk(KVCache& cache, const StreamingPlan& plan, int chunk_index,
                                          const float* video_state, const float* audio_state, float video_sigma,
                                          float audio_sigma, bool clean, cudaStream_t stream) {
  gpu::DeviceGuard guard(device_);
  const PackedLayout layout = plan.chunk_layout(chunk_index);
  const float video_t = clean ? 1.0f : (1.0f - video_sigma);
  const float audio_t = clean ? 1.0f : (1.0f - audio_sigma);
  const RowTimesteps rt = build_row_timesteps(layout, video_t, audio_t);

  const CacheKey entry_key = clean ? chunk_key(chunk_index) : noisy_key(chunk_index);
  const std::vector<CacheKey> prefix_keys =
      clean ? plan.clean_prefix_keys(chunk_index) : plan.noisy_prefix_keys(chunk_index);
  cache.prepare(entry_key, prefix_keys, clean);
  cache.begin_chunk(chunk_index);

  const std::vector<Pos3> prefix_pos = cache.prefix_position_ids(chunk_index);
  std::vector<double> key_pos;
  key_pos.reserve((prefix_pos.size() + layout.position_ids.size()) * 3);
  for (const Pos3& p : prefix_pos) {
    key_pos.push_back(p.t);
    key_pos.push_back(p.h);
    key_pos.push_back(p.w);
  }
  for (const Pos3& p : layout.position_ids) {
    key_pos.push_back(p.t);
    key_pos.push_back(p.h);
    key_pos.push_back(p.w);
  }

  const int seq_len = layout.sequence_length;
  const int kv_len = static_cast<int>(prefix_pos.size()) + seq_len;
  const int num_t = static_cast<int>(rt.unique_values.size());

  std::vector<std::int32_t> adaln_idx(static_cast<std::size_t>(seq_len));
  std::vector<std::int32_t> row_t(static_cast<std::size_t>(seq_len));
  for (int i = 0; i < seq_len; ++i) {
    row_t[static_cast<std::size_t>(i)] = rt.inverse_indices[static_cast<std::size_t>(i)];
    adaln_idx[static_cast<std::size_t>(i)] =
        rt.inverse_indices[static_cast<std::size_t>(i)] * k_modalities +
        layout.token_tags[static_cast<std::size_t>(i)];
  }
  const std::vector<__nv_bfloat16> silu_temb = compute_silu_temb(rt.unique_values);

  Arena io_arena;
  auto carve_io = [&](Bump& b) {
    auto* h = b.alloc<__nv_bfloat16>(std::size_t(seq_len) * k_hidden, 256);
    auto* d_pos = b.alloc<double>(std::size_t(kv_len) * 3, 256);
    auto* d_rope = b.alloc<__nv_bfloat16>(std::size_t(kv_len) * k_rope_pairs * 4, 256);
    auto* d_temb = b.alloc<__nv_bfloat16>(silu_temb.size(), 256);
    auto* d_idx = b.alloc<std::int32_t>(seq_len, 256);
    auto* d_rt = b.alloc<std::int32_t>(seq_len, 256);
    auto* d_head_bf16 = b.alloc<__nv_bfloat16>(std::size_t(num_t) * k_head_adaln_outputs, 256);
    auto* d_head_f32 = b.alloc<float>(std::size_t(num_t) * k_head_adaln_outputs, 256);
    auto* d_v_out = b.alloc<float>(std::size_t(layout.video_rows) * k_video_in, 256);
    auto* d_a_out = b.alloc<float>(std::size_t(layout.audio_rows) * k_audio_in, 256);
    return std::tuple{h, d_pos, d_rope, d_temb, d_idx, d_rt, d_head_bf16, d_head_f32, d_v_out, d_a_out};
  };
  Bump m = Bump::measure();
  (void)carve_io(m);
  io_arena.resize(m.bytes());
  Bump live = Bump::over(io_arena.at(0), io_arena.capacity());
  auto [d_h, d_pos, d_rope, d_temb, d_idx, d_rt, d_head_bf16, d_head_f32, d_v_out, d_a_out] = carve_io(live);

  embed::project(video_state, layout.video_rows, k_video_in, w_.proj_in_w, w_.proj_in_b, d_h, stream);
  embed::project(audio_state, layout.audio_rows, k_audio_in, w_.audio_proj_in_w, w_.audio_proj_in_b,
                 d_h + std::size_t(layout.video_rows) * k_hidden, stream);

  CUDA_CHECK(cudaMemcpyAsync(d_pos, key_pos.data(), key_pos.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_temb, silu_temb.data(), silu_temb.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_idx, adaln_idx.data(), adaln_idx.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_rt, row_t.data(), row_t.size() * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  embed::build_rope(d_pos, kv_len, w_.inv_freq, d_rope, stream);

  const __nv_bfloat16* query_rope = d_rope + std::size_t(kv_len - seq_len) * k_rope_pairs * 4;
  run_transformer_blocks(cache, d_h, seq_len, kv_len, d_rope, query_rope, d_temb, num_t, d_idx, stream);

  ChunkVelocity vel;
  if (clean) return vel;

  {
    auto head_lin = make_bf16_linear(w_.norm_out_w, k_head_adaln_outputs, temb_dim_);
    nn::Ctx hc = nn::Ctx::over(scratch_arena_.at(0), scratch_arena_.capacity(), stream);
    head_lin.forward(hc, {d_temb, num_t, temb_dim_}, {d_head_bf16, num_t, k_head_adaln_outputs});
    kernels::bf16_to_f32_add_bias(d_head_bf16, w_.norm_out_b, num_t, k_head_adaln_outputs, d_head_f32, stream);
  }

  embed::run_head(d_h, layout.video_rows, w_.norm_out_norm, k_norm_eps, d_head_f32, d_head_f32 + k_hidden,
                  w_.proj_out_w, w_.proj_out_b, k_video_in, d_v_out, stream, d_rt);
  embed::run_head(d_h + std::size_t(layout.video_rows) * k_hidden, layout.audio_rows, w_.norm_out_norm, k_norm_eps,
                  d_head_f32, d_head_f32 + k_hidden, w_.audio_proj_out_w, w_.audio_proj_out_b, k_audio_in, d_a_out,
                  stream, d_rt + layout.video_rows);

  vel.video.resize(std::size_t(layout.video_rows) * k_video_in);
  vel.audio.resize(std::size_t(layout.audio_rows) * k_audio_in);
  CUDA_CHECK(cudaMemcpyAsync(vel.video.data(), d_v_out, vel.video.size() * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(vel.audio.data(), d_a_out, vel.audio.size() * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);

  for (float& v : vel.video) v = -v;
  for (float& a : vel.audio) a = -a;
  return vel;
}

}
