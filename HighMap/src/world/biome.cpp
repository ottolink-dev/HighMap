/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <cstdint>

#include "highmap/colorize.hpp"
#include "highmap/random.hpp"
#include "highmap/world/biome.hpp"

namespace hmap
{

glm::vec3 Biome::get_color() const
{
  if (this->label.empty()) return {0.5f, 0.5f, 0.5f};

  uint32_t h_val = hash_fnv1a_32(this->label);

  // derive hue, saturation, and value from distinct bit ranges
  float hue = static_cast<float>(h_val & 0xFFFFu) / 65536.0f;
  float sat = 0.60f +
              0.25f * (static_cast<float>((h_val >> 16) & 0xFFu) / 255.0f);
  float val = 0.75f +
              0.20f * (static_cast<float>((h_val >> 24) & 0xFFu) / 255.0f);

  return hsv_to_rgb(hue, sat, val);
}

} // namespace hmap
