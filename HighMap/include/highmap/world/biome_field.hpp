/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file biome_field.hpp
 * @brief Baked spatial biome partition storing blended color and scalar maps.
 * @copyright Copyright (c) 2026 Otto Link.
 */
#pragma once

#include <string>
#include <unordered_map>

#include "highmap/array.hpp"
#include "highmap/texture.hpp"

namespace hmap
{

/**
 * @struct BiomeField
 * @brief Generic baked biome partition containing spatially varying color
 * Textures and scalar Arrays keyed by property name.
 */
struct BiomeField
{
  std::unordered_map<std::string, Texture> colors;  ///< Named 3-channel RGB maps.
  std::unordered_map<std::string, Array>   scalars; ///< Named scalar maps.
};

} // namespace hmap
