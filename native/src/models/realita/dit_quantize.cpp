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
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/realita/kernels/rope_kv.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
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
    const float t_scaled = float(ri) / float(k_curve_rows - 1);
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
  Arena d_wbf16;
  d_wbf16.resize(std::size_t(k_max_rows) * k_hidden * sizeof(__nv_bfloat16));
  Arena d_xrms;
  d_xrms.resize(std::size_t(k_max_cols) * sizeof(__nv_bfloat16));
  Arena d_out;
  Bump out_m = Bump::measure();
  (void)out_m.alloc<std::uint8_t>(std::size_t(k_max_rows) * (k_max_cols / 2), 256);
  (void)out_m.alloc<__half>(std::size_t(k_max_cols / group_size) * k_max_rows, 256);
  (void)out_m.alloc<__nv_bfloat16>(std::size_t(k_max_rows) * rank, 256);
  (void)out_m.alloc<__nv_bfloat16>(std::size_t(rank) * k_max_cols, 256);
  (void)out_m.alloc<__nv_bfloat16>(k_max_cols, 256);
  d_out.resize(out_m.bytes());

  std::vector<float> h_wf32(std::size_t(k_max_rows) * k_hidden);
  std::vector<__nv_bfloat16> h_wbf16(std::size_t(k_max_rows) * k_hidden);
  int layer_idx = 0;

  constexpr int k_cal_vid = 32;
  constexpr int k_cal_aud = 16;
  constexpr int k_cal_txt = 16;
  constexpr int k_cal_rows = k_cal_vid + k_cal_aud + k_cal_txt;
  std::mt19937_64 cal_rng(20260401ULL);
  std::normal_distribution<float> cal_norm(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_cal_init(std::size_t(k_cal_rows) * k_hidden);
  for (std::size_t i = 0; i < h_cal_init.size(); ++i) {
    h_cal_init[i] = __float2bfloat16(cal_norm(cal_rng));
  }
  for (int c = 0; c < k_hidden; ++c) {
    if (c % 256 == 0) h_cal_init[std::size_t(k_cal_vid + k_cal_aud) * k_hidden + c] = __float2bfloat16(25.0f);
  }
  Arena d_cal_h, d_cal_normed, d_cal_qkv, d_cal_q, d_cal_k, d_cal_v, d_cal_attn, d_cal_y, d_cal_fc1, d_cal_sw;
  Arena d_cal_aux;
  d_cal_h.resize(std::size_t(k_cal_rows) * k_hidden * 2);
  d_cal_normed.resize(std::size_t(k_cal_rows) * k_hidden * 2);
  d_cal_qkv.resize(std::size_t(k_cal_rows) * 3 * k_attn_dim * 2);
  d_cal_q.resize(std::size_t(k_cal_rows) * k_attn_dim * 2);
  d_cal_k.resize(std::size_t(k_cal_rows) * k_attn_dim * 2);
  d_cal_v.resize(std::size_t(k_cal_rows) * k_attn_dim * 2);
  d_cal_attn.resize(std::size_t(k_cal_rows) * k_attn_dim * 2);
  d_cal_y.resize(std::size_t(k_cal_rows) * k_hidden * 2);
  d_cal_fc1.resize(std::size_t(k_cal_rows) * 2 * k_ffn * 2);
  d_cal_sw.resize(std::size_t(k_cal_rows) * k_ffn * 2);
  const gpu::Facts facts = gpu::read(0);
  const gpu::Profile profile = gpu::pick(facts, {});
  const attn::Path cal_attn_path = profile.precision.dense;
  const std::size_t cal_attn_ws_bytes = attn::workspace_bytes(cal_attn_path, k_cal_rows, k_num_heads, k_cal_rows);
  Arena d_cal_attn_ws;
  d_cal_attn_ws.resize(std::max<std::size_t>(cal_attn_ws_bytes, 1024));
  d_cal_aux.resize(std::size_t(k_adaln_outputs) * sizeof(float) + std::size_t(k_hidden) * 8 +
                   std::size_t(k_cal_rows) * sizeof(std::int32_t) + 4096);
  CUDA_CHECK(cudaMemcpyAsync(d_cal_h.at(0), h_cal_init.data(), d_cal_h.capacity(), cudaMemcpyHostToDevice, stream));

  std::vector<std::int32_t> h_cal_idx(k_cal_rows);
  for (int r = 0; r < k_cal_rows; ++r) {
    h_cal_idx[static_cast<std::size_t>(r)] = (r < k_cal_vid) ? 0 : (r < k_cal_vid + k_cal_aud ? 2 : 1);
  }
  Arena d_cal_idx;
  d_cal_idx.resize(h_cal_idx.size() * sizeof(std::int32_t));
  CUDA_CHECK(cudaMemcpyAsync(d_cal_idx.at(0), h_cal_idx.data(), d_cal_idx.capacity(), cudaMemcpyHostToDevice, stream));

  auto upload_xrms_from_bf16 = [&](const __nv_bfloat16* d_act, int rows, int cols) {
    std::vector<__nv_bfloat16> h_act(std::size_t(rows) * cols);
    CUDA_CHECK(cudaMemcpyAsync(h_act.data(), d_act, h_act.size() * 2, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::vector<__nv_bfloat16> h_rms(static_cast<std::size_t>(cols));
    for (int c = 0; c < cols; ++c) {
      double s2 = 0.0;
      for (int r = 0; r < rows; ++r) {
        const float v = __bfloat162float(h_act[std::size_t(r) * cols + c]);
        if (std::isfinite(v)) s2 += double(v) * double(v);
      }
      const float rms = static_cast<float>(std::sqrt(s2 / double(rows)));
      h_rms[static_cast<std::size_t>(c)] = __float2bfloat16(std::clamp(rms, 0.5f, 65000.0f));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_xrms.at(0), h_rms.data(), h_rms.size() * 2, cudaMemcpyHostToDevice, stream));
  };

  auto run_bf16_gemm = [&](const __nv_bfloat16* d_x, int m, int n, int k, __nv_bfloat16* d_y) {
    for (std::size_t i = 0; i < std::size_t(n) * k; ++i) h_wbf16[i] = __float2bfloat16(h_wf32[i]);
    CUDA_CHECK(cudaMemcpyAsync(d_wbf16.at(0), h_wbf16.data(), std::size_t(n) * k * 2, cudaMemcpyHostToDevice, stream));
    linear::Weight lw{};
    lw.rows = n;
    lw.cols = k;
    lw.codes = d_wbf16.at(0);
    const linear::Coded cx = linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain, d_x, m, k,
                                              nullptr, stream);
    linear::multiply(linear::Format::bf16, linear::Path::base, cx, lw, d_y, stream);
  };

  auto quantize_and_write = [&](int rows, int cols, bool use_xrms) {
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

    const __nv_bfloat16* xrms_ptr = use_xrms ? reinterpret_cast<const __nv_bfloat16*>(d_xrms.at(0)) : nullptr;
    const auto raw = calibrator.calibrate_layer(reinterpret_cast<float*>(d_wf32.at(0)), xrms_ptr, rows, cols,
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

  auto write_block_linears = [&](const std::string& at, const std::vector<__nv_bfloat16>& h_n1,
                                 const std::vector<__nv_bfloat16>& h_n2, const std::vector<__nv_bfloat16>& h_qn,
                                 const std::vector<__nv_bfloat16>& h_kn, const std::vector<float>* h_adaln) {
    Bump ab = Bump::over(d_cal_aux.at(0), d_cal_aux.capacity());
    auto* d_n1 = ab.alloc<__nv_bfloat16>(k_hidden, 256);
    auto* d_n2 = ab.alloc<__nv_bfloat16>(k_hidden, 256);
    auto* d_qn = ab.alloc<__nv_bfloat16>(k_head_dim, 256);
    auto* d_kn = ab.alloc<__nv_bfloat16>(k_head_dim, 256);
    auto* d_ada = h_adaln ? ab.alloc<float>(k_adaln_outputs, 256) : nullptr;
    CUDA_CHECK(cudaMemcpyAsync(d_n1, h_n1.data(), k_hidden * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_n2, h_n2.data(), k_hidden * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_qn, h_qn.data(), k_head_dim * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kn, h_kn.data(), k_head_dim * 2, cudaMemcpyHostToDevice, stream));
    if (h_adaln) CUDA_CHECK(cudaMemcpyAsync(d_ada, h_adaln->data(), k_adaln_outputs * 4, cudaMemcpyHostToDevice, stream));

    auto* p_h = reinterpret_cast<__nv_bfloat16*>(d_cal_h.at(0));
    auto* p_norm = reinterpret_cast<__nv_bfloat16*>(d_cal_normed.at(0));
    auto* p_qkv = reinterpret_cast<__nv_bfloat16*>(d_cal_qkv.at(0));
    auto* p_q = reinterpret_cast<__nv_bfloat16*>(d_cal_q.at(0));
    auto* p_k = reinterpret_cast<__nv_bfloat16*>(d_cal_k.at(0));
    auto* p_v = reinterpret_cast<__nv_bfloat16*>(d_cal_v.at(0));
    auto* p_ao = reinterpret_cast<__nv_bfloat16*>(d_cal_attn.at(0));
    auto* p_y = reinterpret_cast<__nv_bfloat16*>(d_cal_y.at(0));
    auto* p_fc1 = reinterpret_cast<__nv_bfloat16*>(d_cal_fc1.at(0));
    auto* p_sw = reinterpret_cast<__nv_bfloat16*>(d_cal_sw.at(0));
    const auto* p_idx = reinterpret_cast<const std::int32_t*>(d_cal_idx.at(0));
    constexpr int k_stride = 6 * k_hidden;

    if (d_ada) {
      norm::modulate_rows(p_h, d_n1, k_norm_eps, d_ada, d_ada + k_hidden, k_stride, p_idx, k_cal_rows, k_hidden, p_norm,
                          stream);
    } else {
      norm::rms_norm(p_h, d_n1, k_cal_rows, k_hidden, k_norm_eps, p_norm, stream);
    }
    upload_xrms_from_bf16(p_norm, k_cal_rows, k_hidden);
    const std::size_t q_elems = std::size_t(k_attn_dim) * k_hidden;
    read_raw_f32(st, at + ".attn.to_q.weight", q_elems, h_wf32.data(), *pin);
    read_raw_f32(st, at + ".attn.to_k.weight", q_elems, h_wf32.data() + q_elems, *pin);
    read_raw_f32(st, at + ".attn.to_v.weight", q_elems, h_wf32.data() + 2 * q_elems, *pin);
    run_bf16_gemm(p_norm, k_cal_rows, 3 * k_attn_dim, k_hidden, p_qkv);
    quantize_and_write(3 * k_attn_dim, k_hidden, true);

    kernels::qkv_qknorm_split(p_qkv, d_qn, d_kn, k_norm_eps, k_cal_rows, k_num_heads, p_q, p_k, p_v, stream);
    attn::Args aargs;
    aargs.q = p_q;
    aargs.k = p_k;
    aargs.v = p_v;
    aargs.rows = k_cal_rows;
    aargs.kv_rows = k_cal_rows;
    aargs.heads = k_num_heads;
    aargs.device = gpu::device(profile.facts);
    aargs.path = cal_attn_path;
    aargs.workspace = d_cal_attn_ws.at(0);
    aargs.workspace_bytes = d_cal_attn_ws.capacity();
    aargs.out = p_ao;
    attn::Plan aplan;
    aplan.keys = attn::Keys::all;
    aplan.rows.active_rows = k_cal_rows;
    attn::attend(aargs, aplan, stream);

    upload_xrms_from_bf16(p_ao, k_cal_rows, k_attn_dim);
    read_raw_f32(st, at + ".attn.to_out.0.weight", std::size_t(k_hidden) * k_attn_dim, h_wf32.data(), *pin);
    run_bf16_gemm(p_ao, k_cal_rows, k_hidden, k_attn_dim, p_y);
    quantize_and_write(k_hidden, k_attn_dim, true);
    if (d_ada) {
      norm::gate_rows(p_h, p_y, d_ada + 2 * k_hidden, k_stride, p_idx, k_cal_rows, k_hidden, stream);
      norm::modulate_rows(p_h, d_n2, k_norm_eps, d_ada + 3 * k_hidden, d_ada + 4 * k_hidden, k_stride, p_idx,
                          k_cal_rows, k_hidden, p_norm, stream);
    } else {
      norm::add_inplace(p_h, p_y, std::size_t(k_cal_rows) * k_hidden, stream);
      norm::rms_norm(p_h, d_n2, k_cal_rows, k_hidden, k_norm_eps, p_norm, stream);
    }

    upload_xrms_from_bf16(p_norm, k_cal_rows, k_hidden);
    const std::size_t fc1_half = std::size_t(k_ffn) * k_hidden;
    read_raw_f32(st, at + ".ff.net.0.proj.weight", 2 * fc1_half, h_wf32.data(), *pin);
    std::swap_ranges(h_wf32.begin(), h_wf32.begin() + static_cast<std::ptrdiff_t>(fc1_half),
                     h_wf32.begin() + static_cast<std::ptrdiff_t>(fc1_half));
    run_bf16_gemm(p_norm, k_cal_rows, 2 * k_ffn, k_hidden, p_fc1);
    quantize_and_write(2 * k_ffn, k_hidden, true);

    norm::swiglu_strip(p_fc1, 0, k_cal_rows, k_ffn, p_sw, stream);
    upload_xrms_from_bf16(p_sw, k_cal_rows, k_ffn);
    read_raw_f32(st, at + ".ff.net.2.weight", std::size_t(k_hidden) * k_ffn, h_wf32.data(), *pin);
    run_bf16_gemm(p_sw, k_cal_rows, k_hidden, k_ffn, p_y);
    quantize_and_write(k_hidden, k_ffn, true);
    if (d_ada) {
      norm::gate_rows(p_h, p_y, d_ada + 5 * k_hidden, k_stride, p_idx, k_cal_rows, k_hidden, stream);
    } else {
      norm::add_inplace(p_h, p_y, std::size_t(k_cal_rows) * k_hidden, stream);
    }
  };

  for (int i = 0; i < k_num_refiner_blocks; ++i) {
    const std::string at = p + "token_refiner.refiner_blocks." + std::to_string(i);
    const auto h_n1 = load_bf16(st, at + ".norm1.weight", k_hidden);
    const auto h_n2 = load_bf16(st, at + ".norm2.weight", k_hidden);
    const auto h_qn = load_bf16(st, at + ".attn.norm_q.weight", k_head_dim);
    const auto h_kn = load_bf16(st, at + ".attn.norm_k.weight", k_head_dim);
    write_bf16_vec(h_n1);
    write_bf16_vec(h_n2);
    write_bf16_vec(h_qn);
    write_bf16_vec(h_kn);
    write_block_linears(at, h_n1, h_n2, h_qn, h_kn, nullptr);
  }
  CUDA_CHECK(cudaMemcpyAsync(d_cal_h.at(0), h_cal_init.data(), d_cal_h.capacity(), cudaMemcpyHostToDevice, stream));

  for (int b = 0; b < max_blocks; ++b) {
    const std::string at = p + "transformer_blocks." + std::to_string(b);
    const auto h_n1 = load_bf16(st, at + ".norm1.weight", k_hidden);
    const auto h_n2 = load_bf16(st, at + ".norm2.weight", k_hidden);
    const auto h_qn = load_bf16(st, at + ".attn.norm_q.weight", k_head_dim);
    const auto h_kn = load_bf16(st, at + ".attn.norm_k.weight", k_head_dim);
    const auto h_af = fold_adaln_host(st, at + ".adaln_proj.linear.weight", k_adaln_outputs, k_time_embed_dim,
                                      svd.basis_v, k_curve_dim, *pin);
    const auto h_ab = load_bf16(st, at + ".adaln_proj.linear.bias", k_adaln_outputs);
    write_bf16_vec(h_n1);
    write_bf16_vec(h_n2);
    write_bf16_vec(h_qn);
    write_bf16_vec(h_kn);
    write_bf16_vec(h_af);
    write_bf16_vec(h_ab);

    std::vector<float> h_adaln(k_adaln_outputs);
    const float* ct_mid = svd.curve_table.data() + std::size_t(k_curve_rows / 2) * k_curve_dim;
    for (int r = 0; r < k_adaln_outputs; ++r) {
      float acc = __bfloat162float(h_ab[static_cast<std::size_t>(r)]);
      const __nv_bfloat16* wrow = h_af.data() + std::size_t(r) * k_curve_dim;
      for (int k = 0; k < k_curve_dim; ++k) acc += __bfloat162float(wrow[k]) * ct_mid[k];
      h_adaln[static_cast<std::size_t>(r)] = acc;
    }
    write_block_linears(at, h_n1, h_n2, h_qn, h_kn, &h_adaln);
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
