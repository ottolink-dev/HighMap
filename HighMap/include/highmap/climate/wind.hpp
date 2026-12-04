/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file wind.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief GPU 2D terrain-aware diagnostic wind simulation.
 *
 * @copyright Copyright (c) 2026 Otto Link
 */
#pragma once

#include "highmap/array.hpp"

namespace hmap::gpu
{

/**
 * @brief Parameters controlling the 2D terrain-aware wind simulation.
 */
struct WindParams
{
  // --- Ambient synoptic wind

  float angle = 0.f; ///< Prevailing wind direction in degrees.
  float speed = 1.f; ///< Reference ambient wind speed.

  // --- Atmospheric boundary layer & vertical stability

  float layer_depth = 0.25f;     ///< Characteristic atmospheric layer depth
                                 ///< H_0 above reference lid (in elevation
                                 ///< units).
  float min_depth_ratio = 0.05f; ///< Minimum clamped layer thickness fraction
                                 ///< (H_min = min_depth_ratio * layer_depth).
  float lid_following = 0.5f;    ///< Lid behavior in [0, 1]: 0 = rigid lid
                                 ///< (strong lateral splitting / Venturi),
                                 ///< 1 = terrain-following smoothed lid.
  int lid_smoothing_ir = 64;     ///< Smoothing radius (in pixels, scaled at
                                 ///< ref 256) for terrain-following lid.

  // --- Leeward flow separation & wake shelter

  bool  enable_lee_separation = true; ///< Enable upwind separation envelope
                                      ///< and leeward wake attenuation.
  float separation_angle = 12.f;      ///< Detachment slope angle in degrees on
                                      ///< steep leeward faces.
  float max_separation_dist = 64.f;   ///< Maximum upwind raymarch distance (in
                                      ///< cells at reference grid 256).
  int separation_smooth_ir = 3;       ///< Smoothing radius (in pixels) applied
                                      ///< to separation envelope z_eff.
  float wake_decay = 0.05f;           ///< Exponential attenuation depth scale
                                      ///< for near-surface wind in wakes.

  // --- Thermal slope forcing & Multigrid solver

  float thermal_slope_wind = 0.f; ///< Slope forcing added to initial wind
                                  ///< (> 0 anabatic upslope, < 0 katabatic
                                  ///< downslope drainage).
  int v_cycles = 3;               ///< Number of Multigrid V-cycles after FMG
                                  ///< initialization.
};

/**
 * @brief Simulate a 2D mass-consistent, terrain-aware surface wind field on
 * GPU.
 *
 * Models a shallow atmospheric boundary layer of spatially varying thickness
 * \f$H(x, y) = \max(H_{\min}, Z_{\text{top}}(x, y) - z_{\text{eff}}(x, y))\f$
 * and projects the initial wind field \f$\mathbf{u}_0\f$ onto the
 * depth-integrated mass conservation constraint \f$\nabla \cdot (H \mathbf{u})
 * = 0\f$ via a Full-Multigrid variable-coefficient Poisson solver:
 * \f[
 *   \nabla \cdot \big(H(x, y)\,\nabla \phi\big) =
 *   \nabla \cdot \big(H(x, y)\,\mathbf{u}_0\big), \qquad
 *   \mathbf{u} = \mathbf{u}_0 - \nabla \phi
 * \f]
 *
 * Optionally constructs an upwind aerodynamic separation envelope
 * \f$z_{\text{eff}} \ge z\f$ before projection so outer flow glides across
 * steep leeward drops while surface wind decelerates inside sheltered wakes.
 *
 * @param  z           Input terrain elevation array.
 * @param  params      Simulation parameters (wind angle, layer depth, lid
 *                     stability, separation wake, solver cycles).
 * @param  p_roughness Optional surface/canopy drag mask in [0, 1] attenuating
 *                     initial wind prior to mass-conserving deflection.
 * @param  p_u         [out] Optional output x-component of surface velocity.
 * @param  p_v         [out] Optional output y-component of surface velocity.
 * @param  p_shelter   [out] Optional output leeward wake shelter factor in
 *                     [0, 1] (0 = exposed, 1 = fully sheltered).
 * @return             Array Surface wind speed magnitude \f$\|\mathbf{u}\|\f$.
 *
 * **Example**
 * @include ex_wind_simulation.cpp
 */
Array wind_simulation(const Array      &z,
                      const WindParams &params = WindParams{},
                      const Array      *p_roughness = nullptr,
                      Array            *p_u = nullptr,
                      Array            *p_v = nullptr,
                      Array            *p_shelter = nullptr);

} // namespace hmap::gpu
