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
 *
 * The steps run over the whole domain or over a tile of it: `uv_rect` is the
 * part of the domain covered by the arrays.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/hydrology/snowpack_parameters.hpp"
#include "highmap/spatial/uv_rect.hpp"

namespace hmap
{

// snow still flowing at the end of the solve finishes its run at this size
constexpr int snowpack_runout_dim = 256;

/**
 * @brief Number of cells across the domain width, for an array covering
 * `uv_rect`.
 */
inline float snowpack_domain_width(const glm::ivec2 &shape,
                                   const UvRect     &uv_rect)
{
  return float(shape.x) / (uv_rect.u_max - uv_rect.u_min);
}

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
 * @param uv_rect         Part of the domain covered by the arrays.
 */
void snowpack_upsample_state(const Array  &z_coarse,
                             const Array  &snowfall_coarse,
                             const Array  &z_fine,
                             const Array  &snowfall_fine,
                             const Array  &s_coarse,
                             const Array  &r_coarse,
                             Array        &s_fine,
                             Array        &r_fine,
                             float         mu0,
                             float         c0,
                             const UvRect &uv_rect = UvRect::unit());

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
 * @param flowing          Snow still flowing on the finest level.
 * @param p_start          Optional snow depth of the coarsest level, already
 *                         solved.
 * @param uv_rect          Part of the domain covered by the arrays.
 */
void snowpack_relax(const std::vector<Array> &z_pyramid,
                    const std::vector<Array> &snowfall_pyramid,
                    float                     mu0,
                    const SnowpackParams     &p,
                    Array                    &snow,
                    Array                    &surface,
                    Array                    &flowing,
                    const Array              *p_start = nullptr,
                    const UvRect             &uv_rect = UvRect::unit());

/**
 * @brief Deposit left by the snow still flowing at the end of the relaxation,
 * solved over the whole domain on a grid of about `snowpack_runout_dim` cells.
 */
Array snowpack_runout(const Array          &surface,
                      const Array          &flowing,
                      float                 mu0,
                      const SnowpackParams &p);

// --- Melt (snowpack_melt.cpp)

/**
 * @brief Smooth fields of the melt model, solved over the whole domain. The
 * ones the parameters do not need are left empty.
 *
 * @param z_pyramid       Terrain pyramid.
 * @param l_meso          Level the cast shadows are computed on.
 * @param surface         Snow surface on the finest level.
 * @param mu0             Repose slope.
 * @param p               Parameters.
 * @param has_melting_map A melt factor replaces the melt model.
 * @param lit             Lit share of the cells, cast shadows.
 * @param z_smooth        Terrain without its fine relief.
 * @param line_noise      Irregularity of the snowline.
 */
void snowpack_melt_fields(const std::vector<Array> &z_pyramid,
                          int                       l_meso,
                          const Array              &surface,
                          float                     mu0,
                          const SnowpackParams     &p,
                          bool                      has_melting_map,
                          Array                    &lit,
                          Array                    &z_smooth,
                          Array                    &line_noise);

/**
 * @brief Melt the snowpack and compute its ground cover.
 *
 * @param z             Terrain.
 * @param surface       Snow surface.
 * @param lit           Lit share, from `snowpack_melt_fields`.
 * @param z_smooth      Smooth terrain, from `snowpack_melt_fields`.
 * @param line_noise    Snowline noise, from `snowpack_melt_fields`.
 * @param mu0           Repose slope.
 * @param zrange        Elevation range the snowline refers to.
 * @param p             Parameters.
 * @param p_melting_map Optional melt factor replacing the melt model.
 * @param snow          Snow depth, melted in place.
 * @param p_coverage    Optional ground cover.
 * @param p_melt        Optional depth removed by melt.
 * @param uv_rect       Part of the domain covered by the arrays.
 */
void snowpack_melt(const Array          &z,
                   const Array          &surface,
                   const Array          &lit,
                   const Array          &z_smooth,
                   const Array          &line_noise,
                   float                 mu0,
                   glm::vec2             zrange,
                   const SnowpackParams &p,
                   const Array          *p_melting_map,
                   Array                &snow,
                   Array                *p_coverage,
                   Array                *p_melt,
                   const UvRect         &uv_rect = UvRect::unit());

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
