/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file moisture.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Moisture transport model with temperature-dependent saturation.
 * @copyright Copyright (c) 2026 Otto Link
 */
#pragma once

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/communicator.hpp"

namespace hmap
{

/**
 * @brief Simulate atmospheric moisture transport in [0, 1] using a
 * semi-Lagrangian advection-condensation model.
 *
 * Saturation capacity varies exponentially with temperature @p t in [0, 1]:
 * \f$q_{\text{sat}}(T) = \exp(k (T - 1))\f$, where \f$k\f$ is @p sat_scale. At
 * each step, moisture is advected along the wind field (@p u, @p v),
 * replenished by evaporation (stronger over @p p_water_mask if provided), and
 * condensed when exceeding \f$q_{\text{sat}}\f$.
 *
 * @param  t            Surface temperature array in [0, 1].
 * @param  u            Wind x-velocity component.
 * @param  v            Wind y-velocity component.
 * @param  sat_scale    Exponential saturation parameter \f$k \ge 0\f$.
 * @param  evap_rate    Evaporation rate in [0, 1].
 * @param  precip_rate  Condensation/precipitation rate in [0, 1].
 * @param  n_iter       Number of advection-condensation iterations.
 * @param  dt           Advection time step (in grid cells per unit wind).
 * @param  p_water_mask Optional ocean/water mask (> 0 acts as moisture source).
 * @param  p_w          Optional vertical uplift velocity (> 0 enhances
 *                      orographic condensation).
 * @param  uplift_scale Strength of orographic uplift cooling when @p p_w is
 *                      provided.
 * @param  p_precip     [out] Optional accumulated precipitation.
 * @param  normalize    Normalize moisture and precipitation outputs to [0, 1].
 * @return              Array Moisture in [0, 1].
 *
 * **Example**
 * @include ex_moisture.cpp
 */
Array moisture(const Array &t,
               const Array &u,
               const Array &v,
               float        sat_scale = 2.f,
               float        evap_rate = 0.05f,
               float        precip_rate = 0.2f,
               int          n_iter = 64,
               float        dt = 1.f,
               const Array *p_water_mask = nullptr,
               const Array *p_w = nullptr,
               float        uplift_scale = 0.3f,
               Array       *p_precip = nullptr,
               bool         normalize = true);

} // namespace hmap

namespace hmap::gpu
{

/**
 * @brief Compute atmospheric moisture in [0, 1] directly from terrain
 * elevation and temperature by running 3D GPU wind simulation internally.
 *
 * @param  z            Input terrain elevation array.
 * @param  t            Surface temperature array in [0, 1].
 * @param  angle        Prevailing wind direction in degrees.
 * @param  speed        Reference ambient wind speed.
 * @param  sat_scale    Exponential saturation parameter \f$k \ge 0\f$.
 * @param  evap_rate    Evaporation rate in [0, 1].
 * @param  precip_rate  Condensation/precipitation rate in [0, 1].
 * @param  n_iter       Number of advection-condensation iterations.
 * @param  dt           Advection time step (in grid cells per unit wind).
 * @param  p_water_mask Optional ocean/water mask (> 0 acts as moisture source).
 * @param  uplift_scale Strength of orographic uplift cooling from wind uplift.
 * @param  p_precip     [out] Optional accumulated precipitation.
 * @param  normalize    Normalize moisture and precipitation outputs to [0, 1].
 * @param  channeling   Terrain-following wind deflection strength in [0, 1].
 * @param  region       Normalized UV-domain tile descriptor.
 * @param  comm         Communicator for collective tile operations.
 * @return              Array Moisture in [0, 1].
 */
Array moisture(const Array   &z,
               const Array   &t,
               float          angle = 0.f,
               float          speed = 1.f,
               float          sat_scale = 2.f,
               float          evap_rate = 0.25f,
               float          precip_rate = 0.5f,
               int            n_iter = 64,
               float          dt = 1.f,
               const Array   *p_water_mask = nullptr,
               float          uplift_scale = 1.f,
               Array         *p_precip = nullptr,
               bool           normalize = true,
               float          channeling = 0.75f,
               const UvTile  &region = UvTile::unit(),
               ICommunicator &comm = SingleArrayComm::instance());

} // namespace hmap::gpu
