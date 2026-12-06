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
               Array       *p_precip = nullptr);

} // namespace hmap
