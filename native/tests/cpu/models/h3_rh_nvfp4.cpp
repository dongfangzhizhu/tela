#include "common/bf16_support.h"
#include "common/synth_safetensors.h"

#include "kernels/linear/nvfp4_format.h"
#include "models/h3/rh_nvfp4.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::model;

// Independent copy of the RH-H3 encode transform (column builder from nvfp4_quantize_rht16_kernel).
struct RhtMatrix {
  double m[16][16]{};  // m[i][col] = M[i][col]; encode y = x @ M^T, decode x = y @ M
};

RhtMatrix build_rht_matrix() {
  RhtMatrix out{};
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
    std::array<double, 16> colv{};
    for (int j = 0; j < 8; ++j) {
      colv[std::size_t(2 * j)] = v0[std::size_t(j)] * 0.25;
      colv[std::size_t(2 * j + 1)] = v1[std::size_t(j)] * 0.25;
    }
    for (int i = 0; i < 16; ++i) out.m[i][col] = colv[std::size_t(i)];
  }
  return out;
}

struct Encoded {
  std::vector<std::uint8_t> q;
  std::vector<std::uint8_t> sf;
  float sg = 1.f;
};

Encoded encode_f32(const std::vector<float>& x, int rows, int cols, const RhtMatrix& rht, bool do_rht = true) {
  require(rows % 128 == 0 && cols % 64 == 0, "encode_f32: rows%128==0 and cols%64==0 required");
  require(x.size() == std::size_t(rows) * std::size_t(cols), "encode_f32: size mismatch");
  const int groups = cols / 16;
  float amax = 0.f;
  for (float v : x) amax = std::max(amax, std::fabs(v));
  const float sg = amax > 0.f ? amax * (do_rht ? 3.f : 1.f) / (6.f * 448.f) : 1e-12f;
  Encoded out;
  out.sg = sg;
  out.q.assign(std::size_t(rows) * std::size_t(cols / 2), 0);
  const int m_tiles = rows / 128;
  const int k_tiles = cols / 64;
  out.sf.assign(std::size_t(m_tiles) * std::size_t(k_tiles) * 512, 0);
  std::vector<float> y(static_cast<std::size_t>(cols), 0.f);
  for (int r = 0; r < rows; ++r) {
    const float* xr = x.data() + std::size_t(r) * std::size_t(cols);
    for (int g = 0; g < groups; ++g) {
      const float* xg = xr + g * 16;
      float* yg = y.data() + g * 16;
      if (do_rht) {
        for (int i = 0; i < 16; ++i) {
          double acc = 0.0;
          for (int j = 0; j < 16; ++j) acc += double(xg[j]) * rht.m[i][j];
          yg[i] = static_cast<float>(acc);
        }
      } else {
        for (int j = 0; j < 16; ++j) yg[j] = xg[j];
      }
    }
    const int m = r / 128;
    const int ri = r % 128;
    const int row32 = ri % 32;
    const int sub = ri / 32;
    for (int kb = 0; kb < cols / 16; ++kb) {
      const float* yb = y.data() + kb * 16;
      float bm = 0.f;
      for (int j = 0; j < 16; ++j) bm = std::max(bm, std::fabs(yb[j]));
      const float sb = std::min(bm / (6.f * sg), 448.f);
      const std::uint8_t sbyte = linear::nvfp4::encode_ue4m3(sb);
      const float sdec = std::max(linear::nvfp4::decode_e4m3(sbyte) * sg, 1e-30f);
      const int k_tile = kb / 4;
      const int sub_block = kb % 4;
      out.sf[std::size_t(m * k_tiles + k_tile) * 512 + std::size_t((row32 * 4 + sub) * 4 + sub_block)] = sbyte;
      std::uint8_t* qrow = out.q.data() + std::size_t(r) * std::size_t(cols / 2);
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t code = linear::nvfp4::encode_e2m1(yb[j] / sdec);
        if ((j & 1) == 0) qrow[kb * 8 + j / 2] = code;
        else qrow[kb * 8 + j / 2] |= static_cast<std::uint8_t>(code << 4);
      }
    }
  }
  return out;
}

void add_components(test_synth::StBuilder& lb, const std::string& stem, int rows, int cols, const Encoded& e) {
  lb.add_raw<std::uint8_t>(stem + ".q", Dtype::u8, {rows, cols / 2}, std::span<const std::uint8_t>(e.q));
  lb.add_raw<std::uint8_t>(stem + ".sf", Dtype::u8, {rows / 128, cols / 64, 512},
                           std::span<const std::uint8_t>(e.sf));
  lb.add_f32(stem + ".sg", {1}, std::span<const float>(&e.sg, 1));
}

std::vector<float> pattern_matrix(int rows, int cols, float hi, float lo) {
  std::vector<float> x(std::size_t(rows) * std::size_t(cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const float row_amp = (r < rows / 2) ? hi : lo;
      const float jitter = 0.05f * static_cast<float>((r * 13 + c * 7) % 5);
      x[std::size_t(r) * std::size_t(cols) + std::size_t(c)] = row_amp * (1.f + jitter);
    }
  }
  return x;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / std::sqrt(na * nb);
}

void test_stem_and_detection() {
  check::ScratchDir td("h3_rh_nvfp4_stem");
  const fs::path& dir = td.dir;

  test_synth::StBuilder lb;
  lb.add_meta("format", "rh_h3_infinite_nvfp4_rht16_v1");
  lb.add_meta("do_rht", "true");
  const std::vector<std::uint8_t> zeros_q(128 * 32, 0);
  const std::vector<std::uint8_t> zeros_sf(512, 0);
  lb.add_raw<std::uint8_t>("blocks.0.wqkv.q", Dtype::u8, {128, 32}, std::span<const std::uint8_t>(zeros_q));
  lb.add_raw<std::uint8_t>("blocks.0.wqkv.sf", Dtype::u8, {1, 1, 512}, std::span<const std::uint8_t>(zeros_sf));
  const float sg = 1.f;
  lb.add_f32("blocks.0.wqkv.sg", {1}, std::span<const float>(&sg, 1));
  lb.add_zeros("blocks.0.norm1.weight", Dtype::bf16, {16});
  const fs::path path = dir / "mini_rh.safetensors";
  lb.write(path);

  const Safetensors st(path);
  require(rh_nvfp4::is_checkpoint(st), "RH metadata format must be detected");
  std::string stem;
  bool swap = true;
  require(rh_nvfp4::linear_stem("blocks.0.attn.qkv_proj", stem, swap) && stem == "blocks.0.wqkv" && !swap,
          "qkv stem mapping");
  require(rh_nvfp4::linear_stem("blocks.0.attn.out_proj", stem, swap) && stem == "blocks.0.wo" && !swap,
          "out_proj stem mapping");
  require(rh_nvfp4::linear_stem("blocks.0.mlp.fc1", stem, swap) && stem == "blocks.0.wup" && swap,
          "fc1 stem mapping must set swap_row_halves");
  require(rh_nvfp4::linear_stem("blocks.0.mlp.fc2", stem, swap) && stem == "blocks.0.wdown" && !swap,
          "fc2 stem mapping");
  require(rh_nvfp4::linear_stem("diffusion_model.blocks.0.attn.qkv_proj", stem, swap) && stem == "blocks.0.wqkv",
          "diffusion_model prefix must be stripped");
  require(!rh_nvfp4::linear_stem("blocks.0.adaln_proj.linear", stem, swap), "non-block linear must not match");
  require(!rh_nvfp4::linear_stem("token_refiner.blocks.0.attn.qkv_proj", stem, swap), "refiner linear must not match");
  require(!rh_nvfp4::linear_stem("blocks.0.norm1", stem, swap), "norm must not match");
  require(rh_nvfp4::has_linear(st, "blocks.0.attn.qkv_proj", 128, 64), "has_linear must accept matching shape");
  require(!rh_nvfp4::has_linear(st, "blocks.0.attn.qkv_proj", 256, 64), "has_linear must reject mismatched rows");
  require(!rh_nvfp4::has_linear(st, "blocks.0.mlp.fc2", 128, 64), "has_linear must reject missing tensors");

  test_synth::StBuilder plain;
  plain.add_raw<std::uint8_t>("blocks.0.wqkv.q", Dtype::u8, {128, 32}, std::span<const std::uint8_t>(zeros_q));
  const fs::path plain_path = dir / "plain.safetensors";
  plain.write(plain_path);
  const Safetensors plain_st(plain_path);
  require(!rh_nvfp4::is_checkpoint(plain_st), "checkpoint without RH metadata must be rejected");

  const std::string err =
      error_of([&] { rh_nvfp4::decode_linear_f32(st, "blocks.0.norm1", 128, 64, nullptr); });
  require(err.find("null destination") != std::string::npos, "null dst must be rejected");
}

void test_synthetic_decode() {
  check::ScratchDir td("h3_rh_nvfp4_synth");
  const fs::path& dir = td.dir;
  const RhtMatrix rht = build_rht_matrix();

  // Orthogonality of the transform (M^T M = I).
  for (int a = 0; a < 16; ++a) {
    for (int b = 0; b < 16; ++b) {
      double acc = 0.0;
      for (int k = 0; k < 16; ++k) acc += rht.m[k][a] * rht.m[k][b];
      require(std::fabs(acc - (a == b ? 1.0 : 0.0)) < 1e-12, "RHT16 matrix must be orthogonal");
    }
  }

  constexpr int rows = 128;
  constexpr int cols = 64;
  std::vector<float> src(rows * cols);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      src[std::size_t(r) * cols + c] = std::sin(0.37f * r + 0.11f * c) + 0.3f * std::cos(0.05f * r * c);

  const Encoded enc = encode_f32(src, rows, cols, rht, true);
  // Second tensor: top half rows +1, bottom half rows -1 to exercise the wup -> fc1 swap.
  const std::vector<float> wup = pattern_matrix(rows, cols, 1.f, -1.f);
  const Encoded enc_wup = encode_f32(wup, rows, cols, rht, true);

  test_synth::StBuilder lb;
  lb.add_meta("format", "rh_h3_infinite_nvfp4_rht16_v1");
  lb.add_meta("do_rht", "true");
  add_components(lb, "blocks.0.wqkv", rows, cols, enc);
  add_components(lb, "blocks.0.wup", rows, cols, enc_wup);
  const fs::path path = dir / "synth_rh.safetensors";
  lb.write(path);
  const Safetensors st(path);

  std::vector<float> dec(src.size());
  rh_nvfp4::decode_linear_f32(st, "blocks.0.attn.qkv_proj", rows, cols, dec.data());
  const double cos = cosine(src, dec);
  const double rel = check::rel_l2(dec, src);
  require(cos > 0.99, "decoded WQKV cosine must be > 0.99");
  require(rel < 0.12, "decoded WQKV rel_l2 must be < 0.12");

  std::vector<float> fc1(wup.size());
  rh_nvfp4::decode_linear_f32(st, "blocks.0.mlp.fc1", rows, cols, fc1.data());
  double top = 0.0, bottom = 0.0;
  for (int r = 0; r < rows / 2; ++r)
    for (int c = 0; c < cols; ++c) {
      top += fc1[std::size_t(r) * cols + c];
      bottom += fc1[std::size_t(r + rows / 2) * cols + c];
    }
  // RH wup = [val, gate] has top half +1; tela fc1 = [gate, val] must put the -1 rows first.
  require(top < 0.0 && bottom > 0.0, "mlp.fc1 must apply the RH wup [val,gate] -> [gate,val] row swap");
  require(std::fabs(top + bottom) < 1e-3 * std::fabs(top), "swapped halves must preserve magnitudes");
}

void test_real_reference() {
  const char* ckpt = std::getenv("TELA_RH_NVFP4_CKPT");
  const char* ref = std::getenv("TELA_RH_NVFP4_REF");
  if (!ckpt || !ref || !*ckpt || !*ref) {
    std::printf("SKIP real RH NVFP4 reference (set TELA_RH_NVFP4_CKPT and TELA_RH_NVFP4_REF)\n");
    return;
  }
  const Safetensors st(ckpt);
  require(rh_nvfp4::is_checkpoint(st), "TELA_RH_NVFP4_CKPT is not an RH NVFP4 checkpoint");
  constexpr int rows = 5376;
  constexpr int cols = 7168;
  std::FILE* fp = std::fopen(ref, "rb");
  require(fp != nullptr, "cannot open TELA_RH_NVFP4_REF");
  std::vector<float> want(std::size_t(rows) * cols);
  const std::size_t got = std::fread(want.data(), sizeof(float), want.size(), fp);
  std::fclose(fp);
  require(got == want.size(), "TELA_RH_NVFP4_REF size mismatch");
  std::vector<float> gotv(want.size());
  rh_nvfp4::decode_linear_f32(st, "blocks.0.attn.out_proj", rows, cols, gotv.data());
  const double rel = check::rel_l2(gotv, want);
  const double cos = cosine(gotv, want);
  double max_abs = 0.0, ref_max = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    max_abs = std::max(max_abs, double(std::fabs(gotv[i] - want[i])));
    ref_max = std::max(ref_max, double(std::fabs(want[i])));
  }
  std::printf("RH NVFP4 blocks.0.wo vs Python reference: rel_l2=%.3e cos=%.9f max_abs=%.3e ref_max=%.3f\n", rel, cos,
              max_abs, ref_max);
  require(rel < 1e-4, "RH NVFP4 decode rel_l2 vs Python reference too large");
  require(cos > 0.9999999, "RH NVFP4 decode cosine vs Python reference too low");
}

}  // namespace

int main() {
  return check::run("h3_rh_nvfp4", [] {
    test_stem_and_detection();
    test_synthetic_decode();
    test_real_reference();
  });
}
