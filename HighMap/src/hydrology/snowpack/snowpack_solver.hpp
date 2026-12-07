/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file snowpack_solver.hpp
 * @brief Steps of the snowpack solver (hmap::snowpack), shared between the
 * files of src/hydrology/snowpack/.
 *
 * Lengths are in the unit of the heightmap domain, the input being one unit
 * wide. Arrays without a border ring hold one value per cell; the relaxation
 * works on arrays with a one-cell border ring, set with the helpers of
 * boundary.hpp.
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/functions/functions.hpp"
#include "highmap/hydrology/snowpack_parameters.hpp"

namespace hmap
{

/**
 * @brief One level of the resolution pyramid.
 */
struct SnowpackLevel
{
  Array z;       ///< Terrain elevation.
  Array a;       ///< Snow input: snowfall after the wind.
  float h = 0.f; ///< Cell size.
};

// --- Level transfers (snowpack_levels.cpp)

/**
 * @brief 2x2 mean of an array, the last row and column being repeated when
 * the shape is odd: the coarse level of a pyramid.
 */
Array snowpack_restrict(const Array &array);

/**
 * @brief Bilinear interpolation of an array at the cell centers of a finer
 * grid of shape `shape`, whose cells are `ratio` times smaller and share its
 * origin.
 */
Array snowpack_prolong(const Array &coarse, glm::ivec2 shape, int ratio = 2);

/**
 * @brief Same as snowpack_prolong, the coarse array being given with a border
 * ring (whose values are not used).
 */
Array snowpack_prolong_ring(const Array &coarse_ring,
                            glm::ivec2   shape,
                            int          ratio = 2);

/**
 * @brief Interpolate an array given on the level `from` of the pyramid up to
 * the finer level `to`, one level at a time.
 */
Array snowpack_prolong_to(const Array                      &array,
                          const std::vector<SnowpackLevel> &levels,
                          int                               from,
                          int                               to);

/**
 * @brief Snow depth and flowing snow of a level from the solution of the
 * coarser one, the snow input being put back where the fine terrain can
 * hold it without making or losing snow. The snow arrays carry a border ring,
 * zero in the output.
 */
void snowpack_prolong_state(const SnowpackLevel &coarse,
                            const SnowpackLevel &fine,
                            const Array         &s_coarse,
                            const Array         &r_coarse,
                            Array               &s_fine,
                            Array               &r_fine,
                            float                mu0,
                            float                c0);

/**
 * @brief Index of the first level whose largest dimension fits in `dim`.
 */
int snowpack_level_fitting(const std::vector<SnowpackLevel> &levels, int dim);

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
 * @brief Depth change of the snowfall under the wind, on the grid of the
 * level.
 */
Array snowpack_wind(const SnowpackLevel  &level,
                    float                 mu0,
                    const SnowpackParams &p);

// --- Avalanches and settling (snowpack_relaxation.cpp)

/**
 * @brief Solve gravity and settling on every level, from the coarsest one.
 * Returns the snow depth and the snow surface of the finest level.
 */
void snowpack_relax(const std::vector<SnowpackLevel> &levels,
                    float                             mu0,
                    const SnowpackParams             &p,
                    Array                            &snow,
                    Array                            &surface);

// --- Melt (snowpack_melt.cpp)

/**
 * @brief Melt the snowpack and compute its ground cover.
 *
 * @param levels        Resolution pyramid (snow inputs not needed).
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
void snowpack_melt(const std::vector<SnowpackLevel> &levels,
                   int                               l_meso,
                   const Array                      &surface,
                   float                             mu0,
                   glm::vec2                         zrange,
                   const SnowpackParams             &p,
                   const Array                      *p_melting_map,
                   Array                            &snow,
                   Array                            *p_coverage,
                   Array                            *p_melt);

// --- Shared helpers (snowpack.cpp)

/**
 * @brief Smooth irregularity: fractal Perlin noise with `kw` waves across the
 * domain width, roughly in [-1, 1] (standard deviation about 0.3).
 */
class SnowpackNoise
{
public:
  SnowpackNoise(float kw, int octaves, uint32_t seed);

  /// Value at the point (x, y) of the domain.
  float operator()(float x, float y) const
  {
    return this->scale * this->fbm(x, y);
  }

  /// Values at the cell centers of the finest level, computed on the level
  /// `level` and interpolated (the field is smooth at that scale).
  Array sample(const std::vector<SnowpackLevel> &levels, int level) const;

private:
  FbmFunction<PerlinFunction> fbm;
  float                       scale;
};

} // namespace hmap
