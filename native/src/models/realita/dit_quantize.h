#pragma once

#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/realita/config.h"

#include <cuda_runtime_api.h>

#include <filesystem>
#include <span>
#include <vector>

namespace tela::models::realita {

struct CurveSvd {
  std::vector<float> curve_table;
  std::vector<float> basis_v;
  double rel_error = 0.0;
};

CurveSvd compute_curve_svd(std::span<const float> matrix_rows_x_cols, int rows, int cols, int rank = k_curve_dim);

std::vector<float> sample_curve_table(std::span<const float> curve_table, int curve_rows, int curve_dim,
                                      std::span<const float> timesteps);

void export_int4(const std::filesystem::path& checkpoint, const std::filesystem::path& out_path, cudaStream_t stream,
                 tela_progress_fn fn = nullptr, void* ctx = nullptr, int max_blocks = k_num_blocks);

void quantize_checkpoint(const engine::Options& opts, const std::filesystem::path& out_path, cudaStream_t stream,
                         tela_progress_fn fn, void* ctx);

}
