#include "models/realita/dit_quantize.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::realita {
namespace {

constexpr int k_adaln_outputs = k_modalities * 6 * k_hidden;
constexpr int k_head_adaln_outputs = 2 * k_hidden;

std::string find_prefix(const Safetensors& st) {
  for (const char* pfx : {"", "transformer.", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "proj_in.weight") && st.has(p + "transformer_blocks.0.attn.to_q.weight")) return p;
  }
  throw std::runtime_error("realita quantize: checkpoint missing Diffusers MiniMaxH3 BF16 transformer keys");
}

float silu_scalar(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

std::vector<float> load_f32(const Safetensors& st, const std::string& name, std::size_t elems) {
  std::vector<float> out(elems);
  read_into(st, name, out.data(), elems);
  return out;
}

std::vector<__nv_bfloat16> load_bf16(const Safetensors& st, const std::string& name, std::size_t elems) {
  std::vector<__nv_bfloat16> out(elems);
  read_into(st, name, out.data(), elems);
  return out;
}

void read_raw_f32(const Safetensors& st, const std::string& name, std::size_t elems, float* dst, Pinned& pin) {
  const TensorView& tv = st.at(name);
  if (tv.dtype == Dtype::bf16) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    const ByteSource src = st.slice(tv);
    src.file->read_cached(src.offset_bytes, pin.data(), bytes);
    const auto* bf = reinterpret_cast<const __nv_bfloat16*>(pin.data());
    for (std::size_t i = 0; i < elems; ++i) dst[i] = __bfloat162float(bf[i]);
    return;
  }
  read_into(st, name, dst, elems);
}

std::vector<__nv_bfloat16> fold_adaln_host(const Safetensors& st, const std::string& name, int rows, int cols,
                                           std::span<const float> basis_v, int rank, Pinned& pin) {
  const TensorView& tv = st.at(name);
  const std::size_t elems = std::size_t(rows) * cols;
  const std::size_t bytes = elems * sizeof(__nv_bfloat16);
  std::vector<__nv_bfloat16> out(std::size_t(rows) * rank);

  if (tv.dtype == Dtype::bf16 && bytes <= pin.size()) {
    const ByteSource src = st.slice(tv);
    src.file->read_cached(src.offset_bytes, pin.data(), bytes);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(pin.data());
    for (int r = 0; r < rows; ++r) {
      const __nv_bfloat16* wrow = w + std::size_t(r) * cols;
      for (int k = 0; k < rank; ++k) {
        double acc = 0.0;
        const float* vcol = basis_v.data() + std::size_t(k) * cols;
        for (int c = 0; c < cols; ++c) acc += double(__bfloat162float(wrow[c])) * double(vcol[c]);
        out[std::size_t(r) * rank + k] = __float2bfloat16(static_cast<float>(acc));
      }
    }
    return out;
  }

  const std::vector<float> wf = load_f32(st, name, elems);
  for (int r = 0; r < rows; ++r) {
    const float* wrow = wf.data() + std::size_t(r) * cols;
    for (int k = 0; k < rank; ++k) {
      double acc = 0.0;
      const float* vcol = basis_v.data() + std::size_t(k) * cols;
      for (int c = 0; c < cols; ++c) acc += double(wrow[c]) * double(vcol[c]);
      out[std::size_t(r) * rank + k] = __float2bfloat16(static_cast<float>(acc));
    }
  }
  return out;
}

void push_int4_specs(std::vector<TensorSpec>& specs, const std::string& stem, int rows, int cols, int group_size,
                     int rank) {
  specs.push_back({stem + ".qweight", "U8", {rows, cols / 2}, std::uint64_t(rows) * (cols / 2)});
  specs.push_back({stem + ".w_scale", "F16", {cols / group_size, rows},
                   std::uint64_t(cols / group_size) * rows * sizeof(__half)});
  specs.push_back({stem + ".lora_up", "BF16", {rows, rank}, std::uint64_t(rows) * rank * sizeof(__nv_bfloat16)});
  specs.push_back({stem + ".lora_down", "BF16", {rank, cols}, std::uint64_t(rank) * cols * sizeof(__nv_bfloat16)});
  specs.push_back({stem + ".smooth", "BF16", {cols}, std::uint64_t(cols) * sizeof(__nv_bfloat16)});
}

}

CurveSvd compute_curve_svd(std::span<const float> matrix_rows_x_cols, int rows, int cols, int rank) {
  if (rows < 1 || cols < 1 || rank < 1 || rank > std::min(rows, cols) ||
      matrix_rows_x_cols.size() != std::size_t(rows) * cols) {
    throw std::runtime_error("realita: invalid dimensions for compute_curve_svd");
  }

  std::vector<double> residual(matrix_rows_x_cols.size());
  double orig_norm_sq = 0.0;
  for (std::size_t i = 0; i < matrix_rows_x_cols.size(); ++i) {
    residual[i] = double(matrix_rows_x_cols[i]);
    orig_norm_sq += residual[i] * residual[i];
  }

  CurveSvd out;
  out.curve_table.assign(std::size_t(rows) * rank, 0.0f);
  out.basis_v.assign(std::size_t(rank) * cols, 0.0f);

  std::vector<std::vector<double>> prev_u;
  std::vector<std::vector<double>> prev_v;
  prev_u.reserve(static_cast<std::size_t>(rank));
  prev_v.reserve(static_cast<std::size_t>(rank));

  std::vector<double> u(static_cast<std::size_t>(rows));
  std::vector<double> v(static_cast<std::size_t>(cols));

  for (int k = 0; k < rank; ++k) {
    for (int r = 0; r < rows; ++r) u[static_cast<std::size_t>(r)] = std::cos(double((r + 1) * (k + 1)));
    for (const auto& pu : prev_u) {
      double dot = 0.0;
      for (int r = 0; r < rows; ++r) dot += u[static_cast<std::size_t>(r)] * pu[static_cast<std::size_t>(r)];
      for (int r = 0; r < rows; ++r) u[static_cast<std::size_t>(r)] -= dot * pu[static_cast<std::size_t>(r)];
    }
    double un = 0.0;
    for (double x : u) un += x * x;
    un = std::sqrt(std::max(un, 1e-30));
    for (double& x : u) x /= un;

    double sigma = 0.0;
    for (int iter = 0; iter < 32; ++iter) {
      std::fill(v.begin(), v.end(), 0.0);
      for (int r = 0; r < rows; ++r) {
        const double ur = u[static_cast<std::size_t>(r)];
        const double* row = residual.data() + std::size_t(r) * cols;
        for (int c = 0; c < cols; ++c) v[static_cast<std::size_t>(c)] += ur * row[c];
      }
      for (const auto& pv : prev_v) {
        double dot = 0.0;
        for (int c = 0; c < cols; ++c) dot += v[static_cast<std::size_t>(c)] * pv[static_cast<std::size_t>(c)];
        for (int c = 0; c < cols; ++c) v[static_cast<std::size_t>(c)] -= dot * pv[static_cast<std::size_t>(c)];
      }
      double vn = 0.0;
      for (double x : v) vn += x * x;
      vn = std::sqrt(std::max(vn, 1e-30));
      for (double& x : v) x /= vn;

      std::fill(u.begin(), u.end(), 0.0);
      for (int r = 0; r < rows; ++r) {
        const double* row = residual.data() + std::size_t(r) * cols;
        double acc = 0.0;
        for (int c = 0; c < cols; ++c) acc += row[c] * v[static_cast<std::size_t>(c)];
        u[static_cast<std::size_t>(r)] = acc;
      }
      for (const auto& pu : prev_u) {
        double dot = 0.0;
        for (int r = 0; r < rows; ++r) dot += u[static_cast<std::size_t>(r)] * pu[static_cast<std::size_t>(r)];
        for (int r = 0; r < rows; ++r) u[static_cast<std::size_t>(r)] -= dot * pu[static_cast<std::size_t>(r)];
      }
      un = 0.0;
      for (double x : u) un += x * x;
      sigma = std::sqrt(std::max(un, 0.0));
      if (sigma > 1e-30) {
        for (double& x : u) x /= sigma;
      }
    }

    for (int r = 0; r < rows; ++r) {
      const double us = u[static_cast<std::size_t>(r)] * sigma;
      out.curve_table[std::size_t(r) * rank + k] = static_cast<float>(us);
      double* row = residual.data() + std::size_t(r) * cols;
      for (int c = 0; c < cols; ++c) row[c] -= us * v[static_cast<std::size_t>(c)];
    }
    for (int c = 0; c < cols; ++c) {
      out.basis_v[std::size_t(k) * cols + c] = static_cast<float>(v[static_cast<std::size_t>(c)]);
    }
    prev_u.push_back(u);
    prev_v.push_back(v);
  }

  double res_norm_sq = 0.0;
  for (double x : residual) res_norm_sq += x * x;
  out.rel_error = std::sqrt(res_norm_sq / std::max(orig_norm_sq, 1e-30));
  return out;
}

std::vector<float> sample_curve_table(std::span<const float> curve_table, int curve_rows, int curve_dim,
                                      std::span<const float> timesteps) {
  std::vector<float> out(timesteps.size() * static_cast<std::size_t>(curve_dim));
  for (std::size_t i = 0; i < timesteps.size(); ++i) {
    const float pos = std::clamp(timesteps[i], 0.0f, 1.0f) * float(curve_rows - 1);
    const int lo = std::min(static_cast<int>(std::floor(pos)), curve_rows - 2);
    const float w = pos - float(lo);
    const float* r0 = curve_table.data() + std::size_t(lo) * curve_dim;
    const float* r1 = curve_table.data() + std::size_t(lo + 1) * curve_dim;
    float* dst = out.data() + i * static_cast<std::size_t>(curve_dim);
    for (int d = 0; d < curve_dim; ++d) dst[d] = r0[d] + w * (r1[d] - r0[d]);
  }
  return out;
}

void export_int4(const std::filesystem::path& checkpoint, const std::filesystem::path& out_path, cudaStream_t stream,
                 tela_progress_fn, void*, int max_blocks) {
  if (max_blocks < 1 || max_blocks > k_num_blocks) {
    throw std::runtime_error("realita quantize: max_blocks must be in [1, 50]");
  }
  const std::filesystem::path resolved = Safetensors::resolve_checkpoint_path(checkpoint);
  const Safetensors st(resolved);
  const std::string p = find_prefix(st);

  const std::vector<float> tw1 = load_f32(st, p + "time_embedder.linear_1.weight",
                                          std::size_t(k_time_embed_hidden) * k_freq_dim);
  const std::vector<float> tb1 = load_f32(st, p + "time_embedder.linear_1.bias", k_time_embed_hidden);
  const std::vector<float> tw2 = load_f32(st, p + "time_embedder.linear_2.weight",
                                          std::size_t(k_time_embed_dim) * k_time_embed_hidden);
  const std::vector<float> tb2 = load_f32(st, p + "time_embedder.linear_2.bias", k_time_embed_dim);

  std::vector<float> curve_mat(std::size_t(k_curve_rows) * k_time_embed_dim);
  constexpr int half = k_freq_dim / 2;
  std::vector<float> freqs(half);
  const double log_max = std::log(10000.0);
  for (int i = 0; i < half; ++i) {
    freqs[static_cast<std::size_t>(i)] = static_cast<float>(std::exp(-log_max * double(i) / double(half)));
  }
  std::vector<float> sin_emb(k_freq_dim);
  std::vector<float> h1(k_time_embed_hidden);
  for (int ri = 0; ri < k_curve_rows; ++ri) {
    const float t_scaled = (float(ri) / float(k_curve_rows - 1)) * 1000.0f;
    for (int i = 0; i < half; ++i) {
      const float ang = t_scaled * freqs[static_cast<std::size_t>(i)];
      sin_emb[static_cast<std::size_t>(i)] = std::cos(ang);
      sin_emb[static_cast<std::size_t>(half + i)] = std::sin(ang);
    }
    for (int r = 0; r < k_time_embed_hidden; ++r) {
      float acc = tb1[static_cast<std::size_t>(r)];
      const float* row = tw1.data() + std::size_t(r) * k_freq_dim;
      for (int c = 0; c < k_freq_dim; ++c) acc += row[c] * sin_emb[static_cast<std::size_t>(c)];
      h1[static_cast<std::size_t>(r)] = silu_scalar(acc);
    }
    for (int r = 0; r < k_time_embed_dim; ++r) {
      float acc = tb2[static_cast<std::size_t>(r)];
      const float* row = tw2.data() + std::size_t(r) * k_time_embed_hidden;
      for (int c = 0; c < k_time_embed_hidden; ++c) acc += row[c] * h1[static_cast<std::size_t>(c)];
      curve_mat[std::size_t(ri) * k_time_embed_dim + r] = silu_scalar(acc);
    }
  }

  const CurveSvd svd = compute_curve_svd(curve_mat, k_curve_rows, k_time_embed_dim, k_curve_dim);
  tela::log("realita_quantize",
            "curve_dim=" + std::to_string(k_curve_dim) + " rel_err=" + std::to_string(svd.rel_error));

  const linear::int4::CalibrateOptions cal_opts = linear::int4::default_calibrate_options();
  const int group_size = cal_opts.group_size;
  const int rank = cal_opts.rank;

  std::vector<TensorSpec> specs;
  specs.push_back({"curve_table", "F32", {k_curve_rows, k_curve_dim},
                   std::uint64_t(k_curve_rows) * k_curve_dim * sizeof(float)});
  specs.push_back({"proj_in.weight", "BF16", {k_hidden, k_video_in},
                   std::uint64_t(k_hidden) * k_video_in * sizeof(__nv_bfloat16)});
  specs.push_back({"proj_in.bias", "F32", {k_hidden}, std::uint64_t(k_hidden) * sizeof(float)});
  specs.push_back({"audio_proj_in.weight", "BF16", {k_hidden, k_audio_in},
                   std::uint64_t(k_hidden) * k_audio_in * sizeof(__nv_bfloat16)});
  specs.push_back({"audio_proj_in.bias", "F32", {k_hidden}, std::uint64_t(k_hidden) * sizeof(float)});
  specs.push_back({"context_embedder.weight", "BF16", {k_hidden, k_text_dim},
                   std::uint64_t(k_hidden) * k_text_dim * sizeof(__nv_bfloat16)});
  specs.push_back({"context_embedder.bias", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
  specs.push_back(
      {"token_refiner.final_norm.weight", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
  specs.push_back({"norm_out.norm.weight", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
  specs.push_back({"norm_out.adaln_folded", "BF16", {k_head_adaln_outputs, k_curve_dim},
                   std::uint64_t(k_head_adaln_outputs) * k_curve_dim * sizeof(__nv_bfloat16)});
  specs.push_back({"norm_out.linear.bias", "BF16", {k_head_adaln_outputs},
                   std::uint64_t(k_head_adaln_outputs) * sizeof(__nv_bfloat16)});
  specs.push_back({"proj_out.weight", "BF16", {k_video_in, k_hidden},
                   std::uint64_t(k_video_in) * k_hidden * sizeof(__nv_bfloat16)});
  specs.push_back({"proj_out.bias", "F32", {k_video_in}, std::uint64_t(k_video_in) * sizeof(float)});
  specs.push_back({"audio_proj_out.weight", "BF16", {k_audio_in, k_hidden},
                   std::uint64_t(k_audio_in) * k_hidden * sizeof(__nv_bfloat16)});
  specs.push_back({"audio_proj_out.bias", "F32", {k_audio_in}, std::uint64_t(k_audio_in) * sizeof(float)});

  for (int i = 0; i < k_num_refiner_blocks; ++i) {
    const std::string at = "token_refiner.refiner_blocks." + std::to_string(i);
    specs.push_back({at + ".norm1.weight", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
    specs.push_back({at + ".norm2.weight", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
    specs.push_back(
        {at + ".attn.norm_q.weight", "BF16", {k_head_dim}, std::uint64_t(k_head_dim) * sizeof(__nv_bfloat16)});
    specs.push_back(
        {at + ".attn.norm_k.weight", "BF16", {k_head_dim}, std::uint64_t(k_head_dim) * sizeof(__nv_bfloat16)});
    push_int4_specs(specs, at + ".qkv", 3 * k_attn_dim, k_hidden, group_size, rank);
    push_int4_specs(specs, at + ".out", k_hidden, k_attn_dim, group_size, rank);
    push_int4_specs(specs, at + ".fc1", 2 * k_ffn, k_hidden, group_size, rank);
    push_int4_specs(specs, at + ".fc2", k_hidden, k_ffn, group_size, rank);
  }

  for (int b = 0; b < max_blocks; ++b) {
    const std::string at = "transformer_blocks." + std::to_string(b);
    specs.push_back({at + ".norm1.weight", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
    specs.push_back({at + ".norm2.weight", "BF16", {k_hidden}, std::uint64_t(k_hidden) * sizeof(__nv_bfloat16)});
    specs.push_back(
        {at + ".attn.norm_q.weight", "BF16", {k_head_dim}, std::uint64_t(k_head_dim) * sizeof(__nv_bfloat16)});
    specs.push_back(
        {at + ".attn.norm_k.weight", "BF16", {k_head_dim}, std::uint64_t(k_head_dim) * sizeof(__nv_bfloat16)});
    specs.push_back({at + ".adaln_folded", "BF16", {k_adaln_outputs, k_curve_dim},
                     std::uint64_t(k_adaln_outputs) * k_curve_dim * sizeof(__nv_bfloat16)});
    specs.push_back({at + ".adaln_proj.linear.bias", "BF16", {k_adaln_outputs},
                     std::uint64_t(k_adaln_outputs) * sizeof(__nv_bfloat16)});
    push_int4_specs(specs, at + ".qkv", 3 * k_attn_dim, k_hidden, group_size, rank);
    push_int4_specs(specs, at + ".out", k_hidden, k_attn_dim, group_size, rank);
    push_int4_specs(specs, at + ".fc1", 2 * k_ffn, k_hidden, group_size, rank);
    push_int4_specs(specs, at + ".fc2", k_hidden, k_ffn, group_size, rank);
  }

  const std::vector<std::pair<std::string, std::string>> meta = {
      {"tela_family", "realita"},
      {"tela_quant", "int4"},
      {"tela_curve_dim", std::to_string(k_curve_dim)},
      {"tela_group_size", std::to_string(group_size)},
      {"tela_rank", std::to_string(rank)},
      {"tela_blocks", std::to_string(max_blocks)},
  };

  SafetensorsStreamWriter writer(out_path, specs, meta);

  const std::size_t max_raw_bytes =
      std::max(std::size_t(2) * k_ffn * k_hidden, std::size_t(k_adaln_outputs) * k_time_embed_dim) *
      sizeof(__nv_bfloat16);
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t headroom = os::host_pin_headroom_bytes();
  const std::size_t avail = std::min(mem.available_bytes, mem.commit_available_bytes);
  std::unique_ptr<Pinned> pin = (avail >= max_raw_bytes + headroom)
                                    ? std::make_unique<Pinned>(max_raw_bytes, headroom)
                                    : Pinned::unpinned(max_raw_bytes);

  auto write_bf16_vec = [&](const std::vector<__nv_bfloat16>& v) {
    writer.write_host(v.data(), v.size() * sizeof(__nv_bfloat16));
  };
  auto write_f32_vec = [&](const std::vector<float>& v) { writer.write_host(v.data(), v.size() * sizeof(float)); };

  write_f32_vec(svd.curve_table);
  write_bf16_vec(load_bf16(st, p + "proj_in.weight", std::size_t(k_hidden) * k_video_in));
  write_f32_vec(load_f32(st, p + "proj_in.bias", k_hidden));
  write_bf16_vec(load_bf16(st, p + "audio_proj_in.weight", std::size_t(k_hidden) * k_audio_in));
  write_f32_vec(load_f32(st, p + "audio_proj_in.bias", k_hidden));
  write_bf16_vec(load_bf16(st, p + "context_embedder.weight", std::size_t(k_hidden) * k_text_dim));
  write_bf16_vec(load_bf16(st, p + "context_embedder.bias", k_hidden));
  write_bf16_vec(load_bf16(st, p + "token_refiner.final_norm.weight", k_hidden));
  write_bf16_vec(load_bf16(st, p + "norm_out.norm.weight", k_hidden));
  write_bf16_vec(
      fold_adaln_host(st, p + "norm_out.linear.weight", k_head_adaln_outputs, k_time_embed_dim, svd.basis_v, k_curve_dim,
                      *pin));
  write_bf16_vec(load_bf16(st, p + "norm_out.linear.bias", k_head_adaln_outputs));
  write_bf16_vec(load_bf16(st, p + "proj_out.weight", std::size_t(k_video_in) * k_hidden));
  write_f32_vec(load_f32(st, p + "proj_out.bias", k_video_in));
  write_bf16_vec(load_bf16(st, p + "audio_proj_out.weight", std::size_t(k_audio_in) * k_hidden));
  write_f32_vec(load_f32(st, p + "audio_proj_out.bias", k_audio_in));

  constexpr int k_max_rows = 2 * k_ffn;
  constexpr int k_max_cols = k_ffn;
  linear::int4::Calibrator calibrator(k_max_rows, k_max_cols, rank, cal_opts);
  Arena d_wf32;
  d_wf32.resize(std::size_t(k_max_rows) * k_hidden * sizeof(float));
  Arena d_out;
  Bump out_m = Bump::measure();
  (void)out_m.alloc<std::uint8_t>(std::size_t(k_max_rows) * (k_max_cols / 2), 256);
  (void)out_m.alloc<__half>(std::size_t(k_max_cols / group_size) * k_max_rows, 256);
  (void)out_m.alloc<__nv_bfloat16>(std::size_t(k_max_rows) * rank, 256);
  (void)out_m.alloc<__nv_bfloat16>(std::size_t(rank) * k_max_cols, 256);
  (void)out_m.alloc<__nv_bfloat16>(k_max_cols, 256);
  d_out.resize(out_m.bytes());

  std::vector<float> h_wf32(std::size_t(k_max_rows) * k_hidden);
  int layer_idx = 0;

  auto quantize_and_write = [&](int rows, int cols) {
    const std::size_t elems = std::size_t(rows) * cols;
    CUDA_CHECK(cudaMemcpyAsync(d_wf32.at(0), h_wf32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    Bump b = Bump::over(d_out.at(0), d_out.capacity());
    linear::Weight hw{};
    hw.rows = rows;
    hw.cols = cols;
    hw.group_size = group_size;
    hw.rank = rank;
    hw.codes = b.alloc<std::uint8_t>(std::size_t(rows) * (cols / 2), 256);
    hw.w_scale = b.alloc<__half>(std::size_t(cols / group_size) * rows, 256);
    hw.lora_up = b.alloc<__nv_bfloat16>(std::size_t(rows) * rank, 256);
    hw.lora_down = b.alloc<__nv_bfloat16>(std::size_t(rank) * cols, 256);
    hw.smooth_scale = b.alloc<__nv_bfloat16>(cols, 256);

    const auto raw = calibrator.calibrate_layer(reinterpret_cast<float*>(d_wf32.at(0)), nullptr, rows, cols,
                                                layer_idx++, hw, stream);
    writer.write_dev(hw.codes, std::size_t(rows) * (cols / 2), stream);
    writer.write_dev(hw.w_scale, std::size_t(cols / group_size) * rows * sizeof(__half), stream);
    writer.write_dev(hw.lora_up, std::size_t(rows) * rank * sizeof(__nv_bfloat16), stream);
    writer.write_dev(hw.lora_down, std::size_t(rank) * cols * sizeof(__nv_bfloat16), stream);
    if (raw.smooth_scale) {
      writer.write_dev(raw.smooth_scale, std::size_t(cols) * sizeof(__nv_bfloat16), stream);
    } else {
      const std::vector<__nv_bfloat16> ones(static_cast<std::size_t>(cols), __float2bfloat16(1.0f));
      writer.write_host(ones.data(), ones.size() * sizeof(__nv_bfloat16));
    }
  };

  auto write_block_linears = [&](const std::string& at) {
    const std::size_t q_elems = std::size_t(k_attn_dim) * k_hidden;
    read_raw_f32(st, at + ".attn.to_q.weight", q_elems, h_wf32.data(), *pin);
    read_raw_f32(st, at + ".attn.to_k.weight", q_elems, h_wf32.data() + q_elems, *pin);
    read_raw_f32(st, at + ".attn.to_v.weight", q_elems, h_wf32.data() + 2 * q_elems, *pin);
    quantize_and_write(3 * k_attn_dim, k_hidden);

    read_raw_f32(st, at + ".attn.to_out.0.weight", std::size_t(k_hidden) * k_attn_dim, h_wf32.data(), *pin);
    quantize_and_write(k_hidden, k_attn_dim);

    read_raw_f32(st, at + ".ff.net.0.proj.weight", std::size_t(2) * k_ffn * k_hidden, h_wf32.data(), *pin);
    quantize_and_write(2 * k_ffn, k_hidden);

    read_raw_f32(st, at + ".ff.net.2.weight", std::size_t(k_hidden) * k_ffn, h_wf32.data(), *pin);
    quantize_and_write(k_hidden, k_ffn);
  };

  for (int i = 0; i < k_num_refiner_blocks; ++i) {
    const std::string at = p + "token_refiner.refiner_blocks." + std::to_string(i);
    write_bf16_vec(load_bf16(st, at + ".norm1.weight", k_hidden));
    write_bf16_vec(load_bf16(st, at + ".norm2.weight", k_hidden));
    write_bf16_vec(load_bf16(st, at + ".attn.norm_q.weight", k_head_dim));
    write_bf16_vec(load_bf16(st, at + ".attn.norm_k.weight", k_head_dim));
    write_block_linears(at);
  }

  for (int b = 0; b < max_blocks; ++b) {
    const std::string at = p + "transformer_blocks." + std::to_string(b);
    write_bf16_vec(load_bf16(st, at + ".norm1.weight", k_hidden));
    write_bf16_vec(load_bf16(st, at + ".norm2.weight", k_hidden));
    write_bf16_vec(load_bf16(st, at + ".attn.norm_q.weight", k_head_dim));
    write_bf16_vec(load_bf16(st, at + ".attn.norm_k.weight", k_head_dim));
    write_bf16_vec(fold_adaln_host(st, at + ".adaln_proj.linear.weight", k_adaln_outputs, k_time_embed_dim,
                                   svd.basis_v, k_curve_dim, *pin));
    write_bf16_vec(load_bf16(st, at + ".adaln_proj.linear.bias", k_adaln_outputs));
    write_block_linears(at);
    if ((b + 1) % 5 == 0 || b + 1 == max_blocks) {
      tela::log("realita_quantize", "block=" + std::to_string(b + 1) + "/" + std::to_string(max_blocks));
    }
  }

  writer.finish();
  st.advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
}

void quantize_checkpoint(const engine::Options& opts, const std::filesystem::path& out_path, cudaStream_t stream,
                         tela_progress_fn fn, void* ctx) {
  if (opts.quantize_format != linear::Format::int4) {
    throw std::runtime_error("tela quantize: realita currently supports --format int4 (W4A8 + AdaLN curve table)");
  }
  export_int4(opts.checkpoint, out_path, stream, fn, ctx, k_num_blocks);
}

}
