/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <algorithm>
#include <cstdint>

#include "highmap/colorize.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/random.hpp"
#include "highmap/world/biome/biome.hpp"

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

Biome mix(const std::vector<Biome> &biomes, const std::vector<float> &weights)
{
  if (biomes.size() != weights.size())
  {
    hmap::log::error("hmap::mix(Biome): biomes and weights must have the same "
                     "size ({} vs {})",
                     biomes.size(),
                     weights.size());
    return Biome{};
  }

  if (biomes.empty()) return Biome{};

  float  sum_w = 0.0f;
  size_t best_idx = 0;
  float  best_w = -1.0f;

  for (size_t k = 0; k < weights.size(); ++k)
  {
    const float w = std::max(weights[k], 0.0f);
    sum_w += w;

    if (w > best_w)
    {
      best_w = w;
      best_idx = k;
    }
  }

  if (sum_w <= 0.0f) return Biome{};

  Biome out(biomes[best_idx].label);
  out.colors = {glm::vec3(0.0f),
                glm::vec3(0.0f),
                glm::vec3(0.0f),
                glm::vec3(0.0f),
                glm::vec3(0.0f),
                glm::vec3(0.0f),
                glm::vec3(0.0f)};
  const float inv_sum = 1.0f / sum_w;

  for (size_t k = 0; k < biomes.size(); ++k)
  {
    const float w = std::max(weights[k], 0.0f) * inv_sum;

    if (w <= 0.0f) continue;

    out.colors.base += w * biomes[k].colors.base;
    out.colors.dry += w * biomes[k].colors.dry;
    out.colors.subsoil += w * biomes[k].colors.subsoil;
    out.colors.sediment += w * biomes[k].colors.sediment;
    out.colors.cliff += w * biomes[k].colors.cliff;
    out.colors.ridge += w * biomes[k].colors.ridge;
    out.colors.cover += w * biomes[k].colors.cover;

    for (const auto &[name, val] : biomes[k].scalars)
      out.scalars[name] += w * val;
  }

  return out;
}

} // namespace hmap
