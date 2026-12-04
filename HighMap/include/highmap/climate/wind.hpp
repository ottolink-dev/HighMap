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
 * @param  z                     Input terrain elevation array.
 * @param  angle                 Prevailing wind direction in degrees.
 * @param  speed                 Reference ambient wind speed.
 * @param  layer_depth           Characteristic atmospheric layer depth
 *                               \f$H_0\f$ above reference lid.
 * @param  min_depth_ratio       Minimum clamped layer thickness fraction
 *                               (\f$H_{\min} = \text{min\_depth\_ratio} \cdot
 *                               H_0\f$).
 * @param  lid_following         Lid behavior in [0, 1]: 0 = rigid lid, 1 =
 *                               terrain-following smoothed lid.
 * @param  lid_smoothing_ir      Smoothing radius (in pixels, scaled at ref 256)
 *                               for terrain-following lid.
 * @param  enable_lee_separation Enable upwind separation envelope and leeward
 *                               wake attenuation.
 * @param  separation_talus      Detachment talus (elevation drop per cell) on
 *                               steep leeward faces.
 * @param  max_separation_dist   Maximum upwind raymarch distance (in cells at
 *                               reference grid 256).
 * @param  separation_smooth_ir  Smoothing radius (in pixels) applied to
 *                               separation envelope \f$z_{\text{eff}}\f$.
 * @param  wake_decay            Exponential attenuation depth scale for
 *                               near-surface wind in wakes.
 * @param  talus_deflection      Orographic contour channeling strength in [0,
 *                               1] (0 = off).
 * @param  talus_deflection_ref  Reference talus (elevation difference between 2
 *                               adjacent cells) for full contour deflection.
 * @param  thermal_slope_wind    Slope forcing added to initial wind (> 0
 *                               anabatic upslope, < 0 katabatic downslope).
 * @param  v_cycles              Number of Multigrid V-cycles after FMG
 *                               initialization.
 * @param  p_roughness           Optional surface/canopy drag mask in [0, 1]
 *                               attenuating initial wind prior to projection.
 * @param  p_u                   [out] Optional output x-component of surface
 *                               velocity.
 * @param  p_v                   [out] Optional output y-component of surface
 *                               velocity.
 * @param  p_shelter             [out] Optional output leeward wake shelter
 *                               factor in [0, 1].
 * @return                       Array Surface wind speed magnitude
 *                               \f$\|\mathbf{u}\|\f$.
 *
 * **Example**
 * @include ex_wind_simulation.cpp
 */
Array wind_simulation(const Array &z,
                      float        angle = 0.f,
                      float        speed = 1.f,
                      float        layer_depth = 0.25f,
                      float        min_depth_ratio = 0.05f,
                      float        lid_following = 0.5f,
                      int          lid_smoothing_ir = 64,
                      bool         enable_lee_separation = true,
                      float        separation_talus = 0.005f,
                      float        max_separation_dist = 64.f,
                      int          separation_smooth_ir = 3,
                      float        wake_decay = 0.05f,
                      float        talus_deflection = 0.5f,
                      float        talus_deflection_ref = 0.01f,
                      float        thermal_slope_wind = 0.f,
                      int          v_cycles = 3,
                      const Array *p_roughness = nullptr,
                      Array       *p_u = nullptr,
                      Array       *p_v = nullptr,
                      Array       *p_shelter = nullptr);

} // namespace hmap::gpu
