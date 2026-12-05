/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file biome.hpp
 * @brief Biome data structure for describing terrain biome properties.
 * @copyright Copyright (c) 2026 Otto Link.
 */
#pragma once

#include <string>
#include <vector>

#include <glm/vec3.hpp>

#include <unordered_map>

namespace hmap
{

/**
 * @struct Biome
 * @brief Generic data structure describing terrain biome properties.
 */
struct Biome
{
  std::string label = "";                            ///< Human-readable biome name.
  std::unordered_map<std::string, glm::vec3> colors; ///< Named RGB colors.
  std::unordered_map<std::string, float> scalars;    ///< Named scalar params.

  Biome() = default;

  Biome(const std::string &label) : label(label)
  {
  }

  /**
   * @brief Returns a deterministic RGB color in [0, 1]^3 derived from the
   * biome label, intended for visualization.
   * @return glm::vec3 RGB color.
   */
  glm::vec3 get_color() const;
};

/**
 * @brief Mixes a list of biomes using the given weights.
 *
 * Uses the label of the dominant biome (highest weight). Future scalar and
 * color properties will be blended by weighted barycenter / linear mix.
 *
 * @param  biomes  Input biomes.
 * @param  weights Corresponding weights in [0, 1] (normalized internally).
 * @return         Mixed Biome, or default Biome if empty / zero total weight.
 */
Biome mix(const std::vector<Biome> &biomes, const std::vector<float> &weights);

} // namespace hmap
