/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file temperature.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Surface temperature estimation models.
 * @copyright Copyright (c) 2026 Otto Link
 */
#pragma once

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/communicator.hpp"

namespace hmap
{

/**
 * @brief Compute surface temperature in [0, 1] from normalized elevation.
 *
 * Normalizes @p z globally across tiles using @p comm and maps it to
 * \f$T = 1 - z_{\text{norm}}\f$ (warmest at lowest elevation, coldest at
 * highest elevation).
 *
 * @param  z      Input terrain elevation array.
 * @param  region Normalized UV-domain tile descriptor.
 * @param  comm   Communicator for collective min/max normalization.
 * @return        Array Surface temperature in [0, 1].
 */
Array temperature(const Array   &z,
                  const UvTile  &region = UvTile::unit(),
                  ICommunicator &comm = SingleArrayComm::instance());

} // namespace hmap
