#include "check.h"

#include "models/realita/reference_image.h"

#include <cstdint>
#include <vector>

namespace {

using check::require;
using namespace tela::models::realita;

std::vector<std::uint8_t> solid_rgb(int width, int height, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  std::vector<std::uint8_t> out(std::size_t(width) * height * 3);
  for (int i = 0; i < width * height; ++i) {
    out[std::size_t(i) * 3 + 0] = r;
    out[std::size_t(i) * 3 + 1] = g;
    out[std::size_t(i) * 3 + 2] = b;
  }
  return out;
}

bool is_black(const PreparedReferenceImage& image, int x, int y) {
  const std::size_t at = (std::size_t(y) * image.width + x) * 3;
  return image.rgb[at] == 0 && image.rgb[at + 1] == 0 && image.rgb[at + 2] == 0;
}

void test_matching_canvas_keeps_image() {
  const auto rgb = solid_rgb(64, 32, 10, 20, 30);
  const auto out = prepare_reference_image(rgb.data(), 64, 32, 64, 32);
  require(out.width == 64 && out.height == 32, "matching canvas keeps dimensions");
  require(out.rgb == rgb, "matching canvas keeps pixels");
}

void test_square_downscale() {
  const auto rgb = solid_rgb(100, 100, 200, 100, 50);
  const auto out = prepare_reference_image(rgb.data(), 100, 100, 64, 64);
  require(out.width == 64 && out.height == 64, "square reference shrinks to a 32-aligned canvas");
  require(out.rgb.size() == std::size_t(64) * 64 * 3, "square reference byte size");
  require(!is_black(out, 32, 32), "square reference keeps its centre");
}

void test_aspect_fit_pads_black() {
  const auto rgb = solid_rgb(128, 64, 240, 240, 240);
  const auto out = prepare_reference_image(rgb.data(), 128, 64, 64, 64);
  require(out.width == 96 && out.height == 32, "128x64 reference matches a 96x32 canvas");
  require(is_black(out, 0, 0) && is_black(out, 95, 31), "aspect-fit pads with black");
  require(!is_black(out, 48, 16), "aspect-fit keeps the image centre");
}

void test_extreme_aspect_padded_before_match() {
  const auto rgb = solid_rgb(400, 50, 255, 0, 0);
  const auto out = prepare_reference_image(rgb.data(), 400, 50, 64, 64);
  require(out.width == 128 && out.height == 32, "extreme aspect is padded to 4:1 then matched");
  require(out.width % 32 == 0 && out.height % 32 == 0, "matched canvas is 32-aligned");
  require(is_black(out, 0, 0), "extreme aspect pad stays black");
}

}

int main() {
  test_matching_canvas_keeps_image();
  test_square_downscale();
  test_aspect_fit_pads_black();
  test_extreme_aspect_padded_before_match();
  return 0;
}
