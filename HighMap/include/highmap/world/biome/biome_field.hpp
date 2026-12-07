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

#include "highmap/array.hpp"
#include "highmap/texture.hpp"

#include <unordered_map>

namespace hmap
{

/**
 * @struct BiomeFieldColors
 * @brief Spatially varying 3-channel RGB Textures for each surface role.
 */
struct BiomeFieldColors
{
  Texture base;
  Texture dry;
  Texture subsoil;
  Texture sediment;
  Texture cliff;
  Texture ridge;
  Texture cover;
};

/**
 * @struct BiomeField
 * @brief Generic baked biome partition containing spatially varying color
 * Textures and scalar Arrays.
 */
struct BiomeField
{
  BiomeFieldColors                       colors;  ///< Surface role RGB maps.
  std::unordered_map<std::string, Array> scalars; ///< Named scalar maps.
};

} // namespace hmap
