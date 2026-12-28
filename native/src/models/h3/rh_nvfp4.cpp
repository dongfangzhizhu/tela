#include "models/h3/rh_nvfp4.h"

#include "core/safetensors.h"
#include "kernels/linear/nvfp4_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::model::rh_nvfp4 {
namespace {

constexpr std::string_view k_format_id = "rh_h3_infinite_nvfp4_rht16_v1";

struct Rht16 {
  // mt[out][in] = M[in][out]: decode is x_j = sum_i y_i * M[i][j] (Python: vb @ M).
  float mt[16][16]{};
};

const Rht16& rht16() {
  static const Rht16 table = [] {
    Rht16 t{};
    std::array<double, 8> s0{}, s1{};
    for (int k = 0; k < 8; ++k) {
      s0[std::size_t(k)] = ((0x93 >> k) & 1) ? 1.0 : -1.0;
      s1[std::size_t(k)] = ((0x66 >> k) & 1) ? 1.0 : -1.0;
    }
    for (int col = 0; col < 16; ++col) {
      std::array<double, 8> v0{}, v1{};
      const int lane = col / 2;
      const int parity = col % 2;
      (parity == 0 ? v0 : v1)[std::size_t(lane)] = 1.0;
      for (int k = 0; k < 8; ++k) {
        const double a0 = v0[std::size_t(k)] * s0[std::size_t(k)] + v1[std::size_t(k)] * s1[std::size_t(k)];
        const double a1 = v0[std::size_t(k)] * s0[std::size_t(k)] - v1[std::size_t(k)] * s1[std::size_t(k)];
        v0[std::size_t(k)] = a0;
        v1[std::size_t(k)] = a1;
      }
      for (const int off : {1, 2, 4}) {
        std::array<double, 8> n0{}, n1{};
        for (int j = 0; j < 8; ++j) {
          const double p0 = v0[std::size_t(j ^ off)];
          const double p1 = v1[std::size_t(j ^ off)];
          const bool neg = (j & off) != 0;
          n0[std::size_t(j)] = neg ? p0 - v0[std::size_t(j)] : v0[std::size_t(j)] + p0;
          n1[std::size_t(j)] = neg ? p1 - v1[std::size_t(j)] : v1[std::size_t(j)] + p1;
        }
        v0 = n0;
        v1 = n1;
      }
      std::array<double, 16> out{};
      for (int j = 0; j < 8; ++j) {
        out[std::size_t(2 * j)] = v0[std::size_t(j)] * 0.25;
        out[std::size_t(2 * j + 1)] = v1[std::size_t(j)] * 0.25;
      }
      for (int i = 0; i < 16; ++i) t.mt[col][i] = static_cast<float>(out[std::size_t(i)]);
    }
    return t;
  }();
  return table;
}

std::string_view strip_model_prefix(std::string_view key) noexcept {
  if (key.starts_with("model.")) key.remove_prefix(6);
  if (key.starts_with("diffusion_model.")) key.remove_prefix(16);
  return key;
}

}  // namespace

bool is_checkpoint(const Safetensors& file) noexcept {
  const auto& meta = file.metadata();
  const auto it = meta.find("format");
  return it != meta.end() && it->second == k_format_id;
}

bool linear_stem(std::string_view rel_key, std::string& stem, bool& swap_row_halves) noexcept {
  swap_row_halves = false;
  const std::string_view key = strip_model_prefix(rel_key);
  if (!key.starts_with("blocks.")) return false;
  const std::size_t dot = key.find('.', 7);
  if (dot == std::string_view::npos || dot == 7) return false;
  for (std::size_t i = 7; i < dot; ++i)
    if (key[i] < '0' || key[i] > '9') return false;
  const std::string_view rest = key.substr(dot + 1);
  std::string_view rh_name;
  if (rest == "attn.qkv_proj") {
    rh_name = "wqkv";
  } else if (rest == "attn.out_proj") {
    rh_name = "wo";
  } else if (rest == "mlp.fc1") {
    rh_name = "wup";
    swap_row_halves = true;
  } else if (rest == "mlp.fc2") {
    rh_name = "wdown";
  } else {
    return false;
  }
  stem.assign(key.substr(0, dot + 1));
  stem.append(rh_name);
  return true;
}

bool has_linear(const Safetensors& file, std::string_view rel_key, int rows, int cols) {
  std::string stem;
  bool swap = false;
  if (!linear_stem(rel_key, stem, swap)) return false;
  if (!file.has(stem + ".q") || !file.has(stem + ".sf") || !file.has(stem + ".sg")) return false;
  if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 64) != 0) return false;
  const TensorView& q = file.at(stem + ".q");
  const TensorView& sf = file.at(stem + ".sf");
  const TensorView& sg = file.at(stem + ".sg");
  bool ok = q.dtype == Dtype::u8 && q.shape.size() == 2 && q.shape[0] == rows && q.shape[1] == cols / 2;
  ok = ok && sf.dtype == Dtype::u8 && sf.shape.size() == 3 && sf.shape[0] == rows / 128 &&
       sf.shape[1] == cols / 64 && sf.shape[2] == 512;
  ok = ok && sg.dtype == Dtype::f32 && sg.shape.size() == 1 && sg.shape[0] == 1;
  return ok;
}

void decode_linear_f32(const Safetensors& file, std::string_view rel_key, int rows, int cols, float* dst) {
  if (!dst) throw std::invalid_argument("rh_nvfp4::decode_linear_f32: null destination");
  std::string stem;
  bool swap = false;
  if (!linear_stem(rel_key, stem, swap))
    throw std::runtime_error("rh_nvfp4: '" + std::string(rel_key) + "' is not an RH-quantized block linear");
  if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 64) != 0)
    throw std::runtime_error("rh_nvfp4: unsupported shape " + std::to_string(rows) + "x" + std::to_string(cols) +
                             " on " + stem);

  const TensorView& qv = expect_tensor(file, stem + ".q", Dtype::u8, {rows, cols / 2});
  const TensorView& sfv = expect_tensor(file, stem + ".sf", Dtype::u8, {rows / 128, cols / 64, 512});
  const TensorView& sgv = expect_tensor(file, stem + ".sg", Dtype::f32, {1});
  float s_glob = 0.f;
  std::memcpy(&s_glob, sgv.data, sizeof(float));
  const auto& meta = file.metadata();
  const auto do_rht_it = meta.find("do_rht");
  const bool do_rht = (do_rht_it == meta.end()) ? true : (do_rht_it->second == "true");

  const std::uint8_t* q = reinterpret_cast<const std::uint8_t*>(qv.data);
  const std::uint8_t* sf = reinterpret_cast<const std::uint8_t*>(sfv.data);
  const Rht16& rht = rht16();
  const int k_tiles = cols / 64;
  const int groups = cols / 16;
  const int half_rows = rows / 2;

  auto decode_row = [&](int r) {
    const int m = r / 128;
    const int ri = r % 128;
    const int row32 = ri % 32;
    const int sub = ri / 32;
    const std::uint8_t* qrow = q + std::size_t(r) * std::size_t(cols / 2);
    const std::uint8_t* sf_m = sf + std::size_t(m) * std::size_t(k_tiles) * 512;
    const int out_row = swap ? (r < half_rows ? r + half_rows : r - half_rows) : r;
    float* orow = dst + std::size_t(out_row) * std::size_t(cols);
    const std::size_t sf_inner = std::size_t(row32 * 4 + sub) * 4;
    for (int g = 0; g < groups; ++g) {
      const int k_tile = g >> 2;
      const int sub_block = g & 3;
      const float scale = linear::nvfp4::decode_e4m3(sf_m[std::size_t(k_tile) * 512 + sf_inner + std::size_t(sub_block)]) *
                          s_glob;
      float y[16];
      const std::uint8_t* qb = qrow + std::size_t(g) * 8;
      for (int i = 0; i < 8; ++i) {
        const std::uint8_t byte = qb[i];
        y[2 * i] = linear::nvfp4::decode_e2m1(byte & 0xFu) * scale;
        y[2 * i + 1] = linear::nvfp4::decode_e2m1(byte >> 4) * scale;
      }
      float* out = orow + std::size_t(g) * 16;
      if (!do_rht) {
        for (int j = 0; j < 16; ++j) out[j] = y[j];
      } else {
        for (int j = 0; j < 16; ++j) {
          const float* row = rht.mt[j];
          float acc = 0.f;
          for (int i = 0; i < 16; ++i) acc += y[i] * row[i];
          out[j] = acc;
        }
      }
    }
  };

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int workers = static_cast<int>(std::min<unsigned>(hw, 16u));
  if (workers <= 1 || rows < 256) {
    for (int r = 0; r < rows; ++r) decode_row(r);
    return;
  }
  std::exception_ptr first_err;
  std::mutex err_mu;
  {
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<std::size_t>(workers));
    const int span = (rows + workers - 1) / workers;
    for (int t = 0; t < workers; ++t) {
      const int begin = t * span;
      if (begin >= rows) break;
      const int end = std::min(rows, begin + span);
      pool.emplace_back([&, begin, end] {
        try {
          for (int r = begin; r < end; ++r) decode_row(r);
        } catch (...) {
          std::lock_guard<std::mutex> lock(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
  }
  if (first_err) std::rethrow_exception(first_err);
}

}  // namespace tela::model::rh_nvfp4
