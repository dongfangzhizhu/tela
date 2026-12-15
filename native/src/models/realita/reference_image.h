#pragma once

#include <cstdint>
#include <vector>

namespace tela::models::realita {

// Reference image layout: upstream "match" policy (shrink-only, 32-aligned, black pad).
struct PreparedReferenceImage {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb;
};

PreparedReferenceImage prepare_reference_image(const std::uint8_t* rgb, int width, int height,
                                               int target_width, int target_height);

}
