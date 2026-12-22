/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file basin_uplift.hpp
 * @brief Steps shared by the CPU and GPU versions of basin_uplift.
 */
#pragma once
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"

namespace hmap
{

/// Flags of the cells the basins drain to: the sinks, or the lowest cell.
std::vector<uint8_t> basin_uplift_outlets(const Array &z_work);

/// Uplift of each cell from the index of its basin, before warping and
/// smoothing.
Array basin_uplift_field(const glm::ivec2       &shape,
                         const std::vector<int> &ids,
                         int                     basin_count,
                         float                   amplitude,
                         std::uint32_t           seed,
                         float                   tilt_amplitude,
                         float                   min_area_fraction,
                         Array                  *p_basin_id_map);

} // namespace hmap
