/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file snowpack_parameters.hpp
 * @brief Parameters of the multiresolution snowpack solver (hmap::snowpack).
 */
#pragma once

#include <cstdint>

namespace hmap
{

/**
 * @brief Parameters for the multiresolution snowpack solver.
 *
 * Lengths are expressed in the unit of the heightmap domain (the domain is one
 * unit wide), slopes as rise over run in that same unit (the "talus"
 * convention used elsewhere in the library) and elevations of the snowline as a
 * fraction of the elevation range of the input.
 */
struct SnowpackParams
{
  // --- Snowfall

  float snow_depth = 0.01f;   // snowfall depth on open flat ground
  float density = 0.5f;       // 0: light powder, deep, drifts and slides
                              // easily; 1: dense wet snow, packs thinner,
                              // clings to steeper ground; 0.5 is neutral
  float altitude_gain = 0.4f; // extra snowfall with altitude (0 =
                              // uniform)
  float variability = 0.5f;   // large-scale irregularity of snowfall / melt
  std::uint32_t seed = 0;     // seed of that irregularity

  // --- Stability and avalanches

  bool relative_slope = true;  // repose slope taken from the terrain
                               // itself
  float rock_exposure = 0.25f; // share of the ground above the snowline
                               // left
                               // bare because it is too steep (relative
                               // mode)
  float repose_slope = 1.5f;   // repose slope, rise over run (absolute
                               // mode)
  float stickiness = 0.5f;     // 0: nothing holds above the repose slope; 1:
                               // a
                               // thinning cover reaches far steeper ground
  float runout = 0.5f;         // 0: avalanches stop at the foot of the slope
                               // in steep aprons; 1: they run far and thin
  float settling = 0.5f;       // burial of small relief by the snow surface

  // --- Wind

  float wind_strength = 0.5f; // share of the snowfall the wind can move
  float wind_angle = 30.f;    // direction the wind blows toward, degrees
  float drift_length = 0.06f; // fetch needed for the wind to load up

  // --- Melt

  float melt_strength = 1.f;    // overall melt multiplier (0 = no melt)
  float snowline = 0.25f;       // normalized elevation where an undisturbed
                                // cover is fully melted
  float snowline_width = 0.25f; // elevation span over which the cover
                                // thins
  float sun_strength = 0.5f;    // influence of aspect and cast shadows
  float sun_azimuth = 180.f;    // horizontal direction toward the sun,
                                // degrees
  float sun_zenith = 50.f;      // angle of the sun from the vertical, degrees

  // --- Solver

  int iterations = 24; // relaxation steps at a 4096 wide level; other
                       // levels scale from it
  bool outflow_boundaries = true; // snow may leave through the domain
                                  // border

  // --- Outputs

  float coverage_depth = 0.1f; // depth giving a full cover in the
                               // coverage
                               // map, as a share of the snowfall depth
};

} // namespace hmap
