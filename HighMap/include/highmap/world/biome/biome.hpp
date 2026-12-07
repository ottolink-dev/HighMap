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
 * @struct BiomeColors
 * @brief Strongly-typed surface role RGB colors for a biome.
 */
struct BiomeColors
{
  glm::vec3 base = {0.25f, 0.45f, 0.15f};
  glm::vec3 dry = {0.55f, 0.50f, 0.25f};
  glm::vec3 subsoil = {0.35f, 0.25f, 0.15f};
  glm::vec3 sediment = {0.65f, 0.60f, 0.45f};
  glm::vec3 cliff = {0.45f, 0.45f, 0.45f};
  glm::vec3 ridge = {0.55f, 0.55f, 0.55f};
  glm::vec3 cover = {0.95f, 0.95f, 0.98f};
};

/**
 * @struct Biome
 * @brief Generic data structure describing terrain biome properties.
 */
struct Biome
{
  std::string label = "";                         ///< Human-readable biome name.
  BiomeColors                            colors;  ///< Surface role RGB colors.
  std::unordered_map<std::string, float> scalars; ///< Named scalar params.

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
