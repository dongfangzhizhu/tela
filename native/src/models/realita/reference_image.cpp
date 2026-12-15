#include "models/realita/reference_image.h"

#include "models/common/fit.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::realita {
namespace {

constexpr int k_canvas_multiple = 32;
constexpr double k_max_aspect_ratio = 4.0;

int py_round(double value) noexcept { return static_cast<int>(std::nearbyint(value)); }

void blit_centered(const std::uint8_t* src, int src_w, int src_h, int dst_w, int dst_h, std::vector<std::uint8_t>& dst) {
  const int left = (dst_w - src_w) / 2;
  const int top = (dst_h - src_h) / 2;
  for (int y = 0; y < src_h; ++y) {
    std::copy_n(src + std::size_t(y) * src_w * 3, std::size_t(src_w) * 3,
                dst.data() + (std::size_t(top + y) * dst_w + left) * 3);
  }
}

std::pair<int, int> pad_extreme_aspect(int width, int height, std::vector<std::uint8_t>& rgb) {
  if (width <= 0 || height <= 0) {
    throw std::invalid_argument("realita: reference image dimensions must be positive");
  }
  int new_width = width, new_height = height;
  if (double(width) > k_max_aspect_ratio * double(height)) {
    new_height = static_cast<int>(std::ceil(double(width) / k_max_aspect_ratio));
  } else if (double(height) > k_max_aspect_ratio * double(width)) {
    new_width = static_cast<int>(std::ceil(double(height) / k_max_aspect_ratio));
  }
  if (new_width == width && new_height == height) return {width, height};
  std::vector<std::uint8_t> padded(std::size_t(new_width) * new_height * 3, 0);
  blit_centered(rgb.data(), width, height, new_width, new_height, padded);
  rgb = std::move(padded);
  return {new_width, new_height};
}

std::pair<int, int> match_canvas(int width, int height, int target_width, int target_height) {
  const double scale = std::min(1.0, std::sqrt(double(target_width) * double(target_height) /
                                                (double(width) * double(height))));
  int resized_height =
      std::max(k_canvas_multiple, py_round(double(height) * scale / k_canvas_multiple) * k_canvas_multiple);
  int resized_width =
      std::max(k_canvas_multiple, py_round(double(width) * scale / k_canvas_multiple) * k_canvas_multiple);
  if (double(resized_width) > k_max_aspect_ratio * double(resized_height)) {
    resized_height = static_cast<int>(
        std::ceil(double(resized_width) / k_max_aspect_ratio / k_canvas_multiple)) * k_canvas_multiple;
  } else if (double(resized_height) > k_max_aspect_ratio * double(resized_width)) {
    resized_width = static_cast<int>(
        std::ceil(double(resized_height) / k_max_aspect_ratio / k_canvas_multiple)) * k_canvas_multiple;
  }
  return {resized_width, resized_height};
}

}

PreparedReferenceImage prepare_reference_image(const std::uint8_t* rgb, int width, int height,
                                               int target_width, int target_height) {
  if (!rgb || width <= 0 || height <= 0 || target_width <= 0 || target_height <= 0) {
    throw std::invalid_argument("realita: prepare_reference_image needs valid RGB and canvas dimensions");
  }
  std::vector<std::uint8_t> source(rgb, rgb + std::size_t(width) * height * 3);
  const auto [padded_w, padded_h] = pad_extreme_aspect(width, height, source);
  const auto [canvas_w, canvas_h] = match_canvas(padded_w, padded_h, target_width, target_height);
  if (canvas_w == padded_w && canvas_h == padded_h) {
    return {canvas_w, canvas_h, std::move(source)};
  }
  const double scale = std::min(double(canvas_w) / double(padded_w), double(canvas_h) / double(padded_h));
  const int resized_w = std::min(canvas_w, std::max(1, py_round(double(padded_w) * scale)));
  const int resized_h = std::min(canvas_h, std::max(1, py_round(double(padded_h) * scale)));
  std::vector<std::uint8_t> resized = vae::fit_sheet(source.data(), padded_w, padded_h, resized_w, resized_h);
  std::vector<std::uint8_t> canvas(std::size_t(canvas_w) * canvas_h * 3, 0);
  blit_centered(resized.data(), resized_w, resized_h, canvas_w, canvas_h, canvas);
  return {canvas_w, canvas_h, std::move(canvas)};
}

}
