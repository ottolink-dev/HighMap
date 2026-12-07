/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file snowpack_solver.hpp
 * @brief Steps of the snowpack solver (hmap::snowpack), shared between the
 * files of src/hydrology/snowpack/.
 *
 * Lengths are in the unit of the heightmap domain, the input being one unit
 * wide: the cells of an array of shape `shape` are `1 / shape.x` wide. The
 * solver works on resolution pyramids, `std::vector<Array>` whose level 0 is
 * the input and every next level half as fine, all spanning the same domain.
 * Arrays without a border ring hold one value per cell; the relaxation works
 * on arrays with a one-cell border ring, set with the helpers of boundary.hpp.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/hydrology/snowpack_parameters.hpp"

namespace hmap
{

// --- Levels (snowpack_levels.cpp)

/**
 * @brief Resolution pyramid of `n_levels` levels: `array`, then every level
 * the mean of the previous one over cells twice as large
 * (Array::resample_to_shape_mean), which keeps the volume of snow.
 */
std::vector<Array> snowpack_pyramid(Array array, int n_levels);

/**
 * @brief Index of the first level of a pyramid whose largest dimension fits
 * in `dim`.
 */
int snowpack_level_fitting(const std::vector<Array> &pyramid, int dim);

/**
 * @brief Bilinear interpolation of an array given on the level `from` of a
 * pyramid up to the finer level `to`, one level at a time: one interpolation
 * over several levels would show the coarse cells.
 */
Array snowpack_upsample(const Array              &array,
                        const std::vector<Array> &pyramid,
                        int                       from,
                        int                       to);

/**
 * @brief Snow depth and flowing snow of a level from the solution of the
 * coarser one, the snow input being put back where the fine terrain can
 * hold it without making or losing snow.
 *
 * @param z_coarse        Terrain of the coarse level.
 * @param snowfall_coarse Snow input of the coarse level.
 * @param z_fine          Terrain of the fine level.
 * @param snowfall_fine   Snow input of the fine level.
 * @param s_coarse        Snow depth of the coarse level, with a border ring.
 * @param r_coarse        Flowing snow of the coarse level, with a border ring.
 * @param s_fine          Snow depth of the fine level, with a zero border
 *                        ring.
 * @param r_fine          Flowing snow of the fine level, with a zero border
 *                        ring.
 * @param mu0             Repose slope.
 * @param c0              Cohesion depth scale.
 */
void snowpack_upsample_state(const Array &z_coarse,
                             const Array &snowfall_coarse,
                             const Array &z_fine,
                             const Array &snowfall_fine,
                             const Array &s_coarse,
                             const Array &r_coarse,
                             Array       &s_fine,
                             Array       &r_fine,
                             float        mu0,
                             float        c0);

/**
 * @brief Depth of snow a slope `x` times the repose slope can hold.
 */
inline float snowpack_holding_depth(float x, float c0)
{
  const float e = x - 1.f;
  return e > 0.f ? c0 / std::max(e * e, 1e-12f) : 1e30f;
}

/**
 * @brief Depth scale of the cohesion: a slope `x` times the repose slope
 * holds `c0 / (x - 1)^2` of snow.
 */
float snowpack_cohesion_depth(const SnowpackParams &p);

// --- Wind (snowpack_wind.cpp)

/**
 * @brief Depth change of the snowfall `snowfall` under the wind, on the grid
 * of the terrain `z`.
 */
Array snowpack_wind(const Array          &z,
                    const Array          &snowfall,
                    float                 mu0,
                    const SnowpackParams &p);

// --- Avalanches and settling (snowpack_relaxation.cpp)

/**
 * @brief Solve gravity and settling on every level, from the coarsest one.
 *
 * @param z_pyramid        Terrain pyramid.
 * @param snowfall_pyramid Snow input pyramid (snowfall after the wind).
 * @param mu0              Repose slope.
 * @param p                Parameters.
 * @param snow             Snow depth of the finest level.
 * @param surface          Snow surface of the finest level.
 */
void snowpack_relax(const std::vector<Array> &z_pyramid,
                    const std::vector<Array> &snowfall_pyramid,
                    float                     mu0,
                    const SnowpackParams     &p,
                    Array                    &snow,
                    Array                    &surface);

// --- Melt (snowpack_melt.cpp)

/**
 * @brief Melt the snowpack and compute its ground cover.
 *
 * @param z_pyramid     Terrain pyramid.
 * @param l_meso        Level the cast shadows are computed on.
 * @param surface       Snow surface on the finest level.
 * @param mu0           Repose slope.
 * @param zrange        Elevation range the snowline refers to.
 * @param p             Parameters.
 * @param p_melting_map Optional melt factor replacing the melt model.
 * @param snow          Snow depth, melted in place.
 * @param p_coverage    Optional ground cover.
 * @param p_melt        Optional depth removed by melt.
 */
void snowpack_melt(const std::vector<Array> &z_pyramid,
                   int                       l_meso,
                   const Array              &surface,
                   float                     mu0,
                   glm::vec2                 zrange,
                   const SnowpackParams     &p,
                   const Array              *p_melting_map,
                   Array                    &snow,
                   Array                    *p_coverage,
                   Array                    *p_melt);

// --- Shared helpers (snowpack.cpp)

/**
 * @brief Smooth irregularity: fractal Perlin noise with `kw` waves across the
 * domain width, roughly in [-1, 1] (standard deviation about 0.3), computed on
 * the level `level` of a pyramid and interpolated to its finest level.
 */
Array snowpack_noise(const std::vector<Array> &pyramid,
                     int                       level,
                     float                     kw,
                     int                       octaves,
                     uint32_t                  seed);

} // namespace hmap
