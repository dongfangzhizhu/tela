#pragma once

#include "check.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace lora_fixture {

struct TensorBuf {
  std::string name;
  h3::Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

inline void write_tensors(const std::filesystem::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, h3::TensorView>> views;
  views.reserve(bufs.size());
  for (const TensorBuf& b : bufs)
    views.push_back({b.name, h3::TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()}});
  h3::write_safetensors(path, views);
}

inline void add_bf16(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c) {
  out.push_back({name, h3::Dtype::bf16, {r, c}, std::vector<std::byte>(std::size_t(r) * std::size_t(c) * 2)});
}

inline void add_f16_halves(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c,
                           float top_val, float bot_val) {
  std::vector<__half> vals(std::size_t(r) * std::size_t(c));
  const std::size_t half = std::size_t(r / 2) * std::size_t(c);
  std::fill(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(half), __float2half(top_val));
  std::fill(vals.begin() + static_cast<std::ptrdiff_t>(half), vals.end(), __float2half(bot_val));
  std::vector<std::byte> raw(vals.size() * sizeof(__half));
  std::memcpy(raw.data(), vals.data(), raw.size());
  out.push_back({name, h3::Dtype::f16, {r, c}, std::move(raw)});
}

inline void add_alpha_f32(std::vector<TensorBuf>& out, const std::string& name, float value, bool scalar = true) {
  std::vector<std::byte> b(sizeof(float));
  std::memcpy(b.data(), &value, sizeof(float));
  out.push_back({name, h3::Dtype::f32, scalar ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{1},
                 std::move(b)});
}

inline std::size_t expected_pair_bytes(std::int64_t rows, std::int64_t cols, std::int64_t rank) {
  return h3::round_up(std::size_t(rank) * std::size_t(cols) * 2, std::size_t(256)) +
         h3::round_up(std::size_t(rows) * std::size_t(rank) * 2, std::size_t(256));
}

}
