/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file snowpack_core.hpp
 * @brief Solver core of hmap::snowpack, working on raw row-major buffers.
 *
 * The core only depends on the standard library so that it can be built and
 * profiled on its own. Buffers hold `nx * ny` values with the cell (i, j)
 * stored at `j * nx + i`, which is the layout of hmap::Array.
 */
#pragma once

#include "highmap/hydrology/snowpack_parameters.hpp"

namespace hmap::snowpack_core
{

/**
 * @brief Output buffers of the solver. Only `snow` is mandatory, any other
 * pointer may be null.
 */
struct Fields
{
  float *snow = nullptr;      // final snow depth
  float *coverage = nullptr;  // ground cover in [0, 1]
  float *wind = nullptr;      // depth moved by the wind (signed)
  float *avalanche = nullptr; // depth moved by gravity (signed)
  float *melt = nullptr;      // depth removed by melt
};

/**
 * @brief Run-time information returned by the solver.
 */
struct Stats
{
  int   levels = 0;         // number of resolution levels
  float repose_slope = 0.f; // repose slope actually used
  float zmin = 0.f;         // elevation range of the input
  float zmax = 0.f;
};

/**
 * @brief Compute the snowpack resting on a terrain.
 *
 * @param z           Terrain elevation.
 * @param nx          Number of cells along i.
 * @param ny          Number of cells along j.
 * @param params      Solver parameters.
 * @param depth_map   Optional snowfall multiplier.
 * @param melting_map Optional melt factor in [0, 1], replacing the altitude
 *                    and sun based melt model.
 * @param out         Output buffers.
 * @param p_stats     Optional run-time information.
 */
void run(const float          *z,
         int                   nx,
         int                   ny,
         const SnowpackParams &params,
         const float          *depth_map,
         const float          *melting_map,
         const Fields         &out,
         Stats                *p_stats = nullptr);

} // namespace hmap::snowpack_core
