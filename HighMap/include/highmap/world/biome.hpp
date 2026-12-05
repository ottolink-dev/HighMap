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

#include <glm/vec3.hpp>

namespace hmap
{

/**
 * @struct Biome
 * @brief Generic data structure describing terrain biome properties.
 */
struct Biome
{
  std::string label = ""; ///< Human-readable biome name.

  Biome() = default;

  Biome(const std::string &label) : label(label) {}

  /**
   * @brief Returns a deterministic RGB color in [0, 1]^3 derived from the
   * biome label, intended for visualization.
   * @return glm::vec3 RGB color.
   */
  glm::vec3 get_color() const;
};

} // namespace hmap
