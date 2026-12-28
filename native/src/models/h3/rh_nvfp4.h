#pragma once

#include "core/safetensors.h"

#include <string>
#include <string_view>

// Decoder for the RH-H3-Infinite single-file checkpoint
// (`format=rh_h3_infinite_nvfp4_rht16_v1`, 12.5 GB): E2M1 nibbles + 128x64x512 swizzled
// E4M3 block scales + per-tensor global scale + 16-point signed Walsh-Hadamard (RHT16).
//
// Only the 50 DiT blocks' four linears are quantized in that file; every other tensor is
// stored as plain F16/BF16/F32 under the same names tela already uses. The decoder feeds
// `tela quantize` directly so the 40 GB BF16 intermediate never has to be materialized.
namespace tela::model::rh_nvfp4 {

bool is_checkpoint(const Safetensors& file) noexcept;

// Maps a tela H3 linear key (e.g. "blocks.0.attn.qkv_proj", without "diffusion_model.")
// to the RH stem ("blocks.0.wqkv"). `swap_row_halves` is set for mlp.fc1: RH stores wup as
// [val, gate] while tela's block fc1 is [gate, val].
bool linear_stem(std::string_view rel_key, std::string& stem, bool& swap_row_halves) noexcept;

bool has_linear(const Safetensors& file, std::string_view rel_key, int rows, int cols);

// Decodes one quantized linear to row-major float32 [rows, cols] in tela's layout.
void decode_linear_f32(const Safetensors& file, std::string_view rel_key, int rows, int cols, float* dst);

}  // namespace tela::model::rh_nvfp4
