/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file wind.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief GPU few-layer 3D terrain-aware diagnostic wind simulation.
 *
 * @copyright Copyright (c) 2026 Otto Link
 */
#pragma once

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/communicator.hpp"

namespace hmap::gpu
{

/**
 * @brief Simulate a fast, few-layer 3D terrain-following wind field on GPU.
 *
 * Uses @p nz terrain-following layers and an XY semi-coarsened Multigrid solver
 * with exact per-column vertical tridiagonal (Thomas) line relaxation to
 * enforce 3D mass conservation
 * \f$\nabla_{xy} \cdot \mathbf{u} + \partial_z w = 0\f$ with stability
 * parameter \f$\alpha\f$ (@p stability). Low stability forces lateral splitting
 * around peaks; high stability allows air to climb ridges and produces vertical
 * uplift @p p_w.
 *
 * @param  z           Input terrain elevation array.
 * @param  angle       Prevailing wind direction in degrees.
 * @param  speed       Reference ambient wind speed.
 * @param  nz          Number of vertical layers (clamped to [2, 16]).
 * @param  layer_depth Atmospheric boundary layer depth \f$H\f$.
 * @param  stability   Vertical-to-horizontal coupling \f$\alpha\f$ (low =
 *                     split around peaks, high = climb ridges).
 * @param  blocking    Dividing-streamline peak blocking in [0, 1] (0 = wind
 *                     rides over terrain, 1 = low-level air splits around
 *                     peaks).
 * @param  v_cycles    Number of Multigrid V-cycles.
 * @param  p_roughness Optional surface/canopy drag mask in [0, 1].
 * @param  p_u         [out] Optional surface (k = 0) x-velocity.
 * @param  p_v         [out] Optional surface (k = 0) y-velocity.
 * @param  p_w         [out] Optional near-surface vertical uplift velocity.
 * @param  channeling  Terrain-following contour deflection strength in [0, 1]
 *                     (0 = no post-projection deflection, 1 = strong
 *                     small-scale channeling).
 * @param  region      Normalized UV-domain tile descriptor.
 * @param  comm        Communicator for collective tile operations.
 * @return             Array Surface wind speed magnitude \f$\|\mathbf{u}\|\f$.
 *
 * **Example**
 * @include ex_wind_simulation_3d.cpp
 */
Array wind_simulation_3d(const Array   &z,
                         float          angle = 0.f,
                         float          speed = 1.f,
                         int            nz = 6,
                         float          layer_depth = 0.5f,
                         float          stability = 0.3f,
                         float          blocking = 0.5f,
                         float          channeling = 0.75f,
                         int            v_cycles = 3,
                         const Array   *p_roughness = nullptr,
                         Array         *p_u = nullptr,
                         Array         *p_v = nullptr,
                         Array         *p_w = nullptr,
                         const UvTile  &region = UvTile::unit(),
                         ICommunicator &comm = SingleArrayComm::instance());

} // namespace hmap::gpu
