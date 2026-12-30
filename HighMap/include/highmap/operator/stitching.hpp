/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file stitching.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Automated tile layout detection and heightmap stitching for Array and
 * VirtualArray reconstruction.
 * @copyright Copyright (c) 2026
 */
#pragma once

#include <vector>

#include <glm/vec2.hpp>

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"

namespace hmap
{

struct ComputeMode;  // highmap/virtual_array/virtual_array.hpp
struct VirtualArray; // highmap/virtual_array/virtual_array.hpp

/**
 * @brief Single input tile with its known (tx, ty) coordinates in the tiling
 * grid.
 */
struct TileInput
{
  TileKey      key = {0, 0};
  const Array *p_array = nullptr;
};

/**
 * @brief Reconstructs a single Array by automatically detecting uniform tile
 * overlaps and stitching all tiles together.
 *
 * Logs an error and returns an empty Array if reconstruction is not possible.
 *
 * @param  tiles                   Input tiles with known (tx, ty) grid
 *                                 coordinates.
 * @param  reverse_tile_y_indexing If true, tile y indices run top-to-bottom.
 * @param  overlap_tolerance       Max overlap RMSE relative to value range.
 * @param  max_overlap_ratio       Max candidate overlap as fraction of min tile
 *                                 dimension.
 * @param  p_overlap               Optional output pointer for detected (ox, oy)
 *                                 overlap in cells.
 * @return                         Reconstructed Array, or an empty Array on
 *                                 error.
 */
Array stitch_tiles(const std::vector<TileInput> &tiles,
                   bool                          reverse_tile_y_indexing = false,
                   float                         overlap_tolerance = 1e-3f,
                   float                         max_overlap_ratio = 0.5f,
                   glm::ivec2                   *p_overlap = nullptr);

/**
 * @brief Reconstructs a distributed VirtualArray from tiled input arrays using
 * UvTile and ICommunicator dispatch.
 *
 * Logs an error and returns an empty VirtualArray if reconstruction is not
 * possible.
 *
 * @note The output VirtualArray's @p tile_shape and @p halo are independent of
 *       the input tiles' dimensions and detected overlaps; each output UvTile
 *       composites only the input tiles intersecting its global footprint.
 *
 * @param  tiles                   Input tiles with known (tx, ty) grid
 *                                 coordinates.
 * @param  tile_shape              Target VirtualArray tile shape.
 * @param  halo                    Target VirtualArray halo width.
 * @param  cm                      ComputeMode controlling sequential/distributed
 *                                 dispatch.
 * @param  storage_mode            TileStorage backing mode (default VA_RAM).
 * @param  reverse_tile_y_indexing If true, tile y indices run top-to-bottom.
 * @param  overlap_tolerance       Max overlap RMSE relative to value range.
 * @param  max_overlap_ratio       Max candidate overlap as fraction of min tile
 *                                 dimension.
 * @param  p_overlap               Optional output pointer for detected (ox, oy)
 *                                 overlap in cells.
 * @return                         Reconstructed VirtualArray, or an empty
 *                                 VirtualArray on error.
 */
VirtualArray stitch_tiles_virtual(
    const std::vector<TileInput> &tiles,
    const glm::ivec2             &tile_shape,
    int                           halo,
    const ComputeMode            &cm,
    StorageMode                   storage_mode = StorageMode::VA_RAM,
    bool                          reverse_tile_y_indexing = false,
    float                         overlap_tolerance = 1e-3f,
    float                         max_overlap_ratio = 0.5f,
    glm::ivec2                   *p_overlap = nullptr);

} // namespace hmap
