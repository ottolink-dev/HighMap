/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Multiresolution snowpack solver.
 *
 * The snowpack is solved from a coarse grid up to the input resolution. Each
 * level starts from the solution of the coarser one, corrected for the relief
 * that level could not see, and runs a small number of relaxation steps. Long
 * range transport is therefore paid on the small grids and the cost of the
 * whole solve stays close to a few tens of sweeps over the input.
 *
 * Processes, in the order they are applied:
 *
 * - snowfall, increasing with altitude;
 * - wind drift: a saltation flux marched along the wind picks snow up where
 *   the flow speeds up (windward slopes, convex relief) and drops it where it
 *   slows down, the deposit being bounded by a wind shadow surface that
 *   descends from the upwind crests (after Liston and Sturm 1998, Tabler 1975
 *   and the dune model of Werner 1995);
 * - gravity: resting snow fails where the snow surface is steeper than a
 *   depth dependent critical slope (Mohr-Coulomb like, a thin layer holds on
 *   slopes a thick one cannot); the released snow feeds a flowing layer that
 *   runs down the surface and settles on gentle ground and in hollows (two
 *   layer picture of Bouchaud et al. 1994, holding depth after Bernhardt and
 *   Schulz 2010);
 * - settling: depth dependent diffusion of the snow surface, which buries the
 *   relief smaller than the snow is deep;
 * - melt, applied last so that the thick deposits outlive the regular cover
 *   below the snowline: a linear lapse with altitude, shifted by insolation
 *   and cast shadows.
 *
 * The levels are resolution pyramids of Arrays: every level is the mean of
 * the finer one over cells twice as large and goes back to it by bilinear
 * interpolation (Array::resample_to_shape_mean, resample_to_shape_bilinear),
 * which keeps the volume of snow.
 *
 * Files: snowpack_levels.cpp (pyramids and transfers between levels),
 * snowpack_wind.cpp, snowpack_relaxation.cpp (avalanches and settling),
 * snowpack_melt.cpp and snowpack_colorize.cpp (color view). */
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/functions/functions.hpp"
#include "highmap/gradient.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/validation.hpp"

#include "snowpack_solver.hpp"

#include <cfloat>

namespace hmap
{

namespace
{

// largest dimension of the coarsest level
constexpr int coarsest_dim = 64;

// wind and cast shadows are meso-scale processes: they are solved on the
// first level that fits in this size and interpolated below
constexpr int meso_dim = 1024;

// slope statistics of the relative repose slope are taken at this size
constexpr int stats_dim = 512;

// the elevation range of the terrain is measured at this size
constexpr int range_dim = 256;

// cohesion depth at full stickiness, as a share of the snowfall depth
constexpr float cohesion = 0.3f;

// a slope holding less than this share of the snowfall depth counts as bare
// rock when the repose slope is derived from the terrain
constexpr float bare_depth = 0.1f;

// One control for the kind of snow, acting on the parameters it would change
// in nature and neutral at 0.5: powder is deep, weakly bonded and easily
// moved, dense snow is compact, cohesive and stays where it fell.
SnowpackParams apply_density(const SnowpackParams &params)
{
  const float d = std::clamp(params.density, 0.f, 1.f) - 0.5f;

  SnowpackParams p = params;
  p.snow_depth = params.snow_depth * (1.f - 0.5f * d);
  p.stickiness = params.stickiness * std::exp2(d);
  p.wind_strength = params.wind_strength * std::exp2(-2.f * d);
  p.runout = std::clamp(params.runout - 0.4f * d, 0.f, 1.f);
  p.repose_slope = params.repose_slope * (1.f + 0.2f * d);
  return p;
}

// Slope (rise over run) below which the given share of the cells lies, among
// the cells higher than `z_floor`: the repose slope is meant to split the
// ground that keeps its snow, and the low ground that melts out would only
// dilute the statistics. Falls back to the whole grid when too few cells
// qualify.
float slope_quantile(const Array &z, float quantile, float z_floor)
{
  const Array slope = gradient_norm(z) * float(z.shape.x);

  // cells left out are set to zero, which the percentile ignores
  Array  kept(slope.shape);
  size_t n_kept = 0;

  for (int k = 0; k < slope.size(); ++k)
    if (z.vector[k] >= z_floor)
    {
      kept.vector[k] = std::max(slope.vector[k], FLT_MIN);
      ++n_kept;
    }

  if (n_kept < size_t(slope.size()) / 50 + 1)
    for (int k = 0; k < slope.size(); ++k)
      kept.vector[k] = std::max(slope.vector[k], FLT_MIN);

  const float q = std::clamp(quantile, 0.f, 1.f);
  return kept.range_percentile(q, q, 4096, true).x;
}

// Number of levels of the pyramids: halving the shape until its largest
// dimension fits in `coarsest_dim`, while the smallest stays usable.
int level_count(glm::ivec2 shape)
{
  int n = 1;

  while (std::max(shape.x, shape.y) > coarsest_dim &&
         std::min(shape.x, shape.y) >= 16)
  {
    shape = (shape + 1) / 2;
    ++n;
  }

  return n;
}

float compute_repose_slope(const std::vector<Array> &z_pyramid,
                           const SnowpackParams     &p,
                           float                     raw_repose_slope,
                           glm::vec2                 zrange,
                           bool                      has_melting_map)
{
  float mu0 = p.repose_slope;

  if (p.relative_slope)
  {
    // statistics over the ground above the snowline, when there is one
    const bool  has_line = p.melt_strength > 0.f && !has_melting_map;
    const float z_floor = has_line
                              ? zrange.x + p.snowline * (zrange.y - zrange.x)
                              : -FLT_MAX;

    // slope of the terrain above which the requested share of that ground
    // lies, and how many times the repose slope a slope must be to hold so
    // little snow that the rock shows
    const float bare_slope = slope_quantile(
        z_pyramid[snowpack_level_fitting(z_pyramid, stats_dim)],
        1.f - p.rock_exposure,
        z_floor);
    const float x_bare = 1.f + std::sqrt(snowpack_cohesion_depth(p) /
                                         (bare_depth * p.snow_depth));

    // gentle terrain keeps all of its snow, however its slopes rank
    const float repose_factor = p.repose_slope /
                                std::max(raw_repose_slope, 1e-9f);
    mu0 = std::max(bare_slope / x_bare, 0.5f) * repose_factor;
  }

  return std::max(mu0, 1e-3f);
}

// Snowfall on the finest level, increasing with altitude.
Array compute_snowfall(const std::vector<Array> &z_pyramid,
                       const SnowpackParams     &p,
                       glm::vec2                 zrange,
                       const Array              *p_depth_map)
{
  const Array     &z = z_pyramid[0];
  const glm::ivec2 shape = z.shape;
  const float      inv_range = zrange.y - zrange.x > 1e-9f
                                   ? 1.f / (zrange.y - zrange.x)
                                   : 0.f;
  const float      variability = std::clamp(p.variability, 0.f, 1.f);

  Array snowfall(shape);

  // smooth: computed on the meso level and interpolated
  const int   l_noise = snowpack_level_fitting(z_pyramid, meso_dim);
  const Array noise = variability > 0.f
                          ? snowpack_noise(z_pyramid, l_noise, 3.f, 2, p.seed)
                          : Array();

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float zn = inv_range > 0.f ? (z(i, j) - zrange.x) * inv_range
                                       : 0.5f;
      float       v = p.snow_depth *
                std::max(1.f + p.altitude_gain * (zn - 0.5f), 0.f);

      if (variability > 0.f) v *= 1.f + 0.25f * variability * noise(i, j);
      if (p_depth_map) v *= std::max((*p_depth_map)(i, j), 0.f);

      snowfall(i, j) = v;
    }

  return snowfall;
}

// Wind drift of the snowfall, solved on the meso level and interpolated.
void apply_wind_drift(const std::vector<Array> &z_pyramid,
                      int                       l_meso,
                      float                     mu0,
                      const SnowpackParams     &p,
                      Array                    &snowfall,
                      Array                    *p_wind)
{
  const Array &z_meso = z_pyramid[l_meso];
  const Array  delta = snowpack_upsample(
      snowpack_wind(z_meso,
                    snowfall.resample_to_shape_mean(z_meso.shape),
                    mu0,
                    p),
      z_pyramid,
      l_meso,
      0);

#pragma omp parallel for schedule(static)
  for (int k = 0; k < snowfall.size(); ++k)
  {
    const float v = std::max(snowfall.vector[k] + delta.vector[k], 0.f);
    if (p_wind) p_wind->vector[k] = v - snowfall.vector[k];
    snowfall.vector[k] = v;
  }
}

} // namespace

float snowpack_cohesion_depth(const SnowpackParams &p)
{
  const float stick = std::clamp(p.stickiness, 0.f, 4.f);
  return cohesion * stick * stick * p.snow_depth;
}

// The fbm of Perlin noise has a standard deviation of about 0.2 with these
// settings, brought to about 0.3 like the irregularity fields of the model
Array snowpack_noise(const std::vector<Array> &pyramid,
                     int                       level,
                     float                     kw,
                     int                       octaves,
                     uint32_t                  seed)
{
  const FbmFunction<PerlinFunction> fbm(PerlinFunction({kw, kw}, seed),
                                        octaves,
                                        0.f, // weight
                                        0.5f,
                                        2.f);
  const glm::ivec2                  shape = pyramid[level].shape;
  const float                       h = 1.f / float(shape.x);
  Array                             noise(shape);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      noise(i, j) = 1.4f * fbm((float(i) + 0.5f) * h, (float(j) + 0.5f) * h);

  return snowpack_upsample(noise, pyramid, level, 0);
}

Array snowpack(const Array          &z,
               const SnowpackParams &params,
               const Array          *p_depth_map,
               const Array          *p_melting_map,
               Array                *p_coverage,
               Array                *p_wind,
               Array                *p_avalanche,
               Array                *p_melt,
               float                *p_repose_slope)
{
  if (!validate_non_empty(z)) return Array();
  if (p_depth_map && !validate_same_shape(z, *p_depth_map)) return Array();
  if (p_melting_map && !validate_same_shape(z, *p_melting_map)) return Array();

  const glm::ivec2     shape = z.shape;
  const SnowpackParams p = apply_density(params);

  Array snow(shape);

  if (p_coverage) *p_coverage = Array(shape);
  if (p_wind) *p_wind = Array(shape);
  if (p_avalanche) *p_avalanche = Array(shape);
  if (p_melt) *p_melt = Array(shape);
  if (p_repose_slope) *p_repose_slope = 0.f;

  if (shape.x < 8 || shape.y < 8 || !(p.snow_depth > 0.f)) return snow;

  // --- Terrain pyramid and repose slope

  const int                n_levels = level_count(shape);
  const std::vector<Array> z_pyramid = snowpack_pyramid(z, n_levels);

  // The elevation range the snowline refers to is that of a coarse level: the
  // extremes of the input itself hang on single cells, and move with the
  // resolution the terrain is computed at.
  const glm::vec2 zrange =
      z_pyramid[snowpack_level_fitting(z_pyramid, range_dim)].range();

  const float mu0 = compute_repose_slope(z_pyramid,
                                         p,
                                         params.repose_slope,
                                         zrange,
                                         p_melting_map != nullptr);
  if (p_repose_slope) *p_repose_slope = mu0;

  // --- Snowfall and wind

  Array snowfall = compute_snowfall(z_pyramid, p, zrange, p_depth_map);

  const int l_meso = snowpack_level_fitting(z_pyramid, meso_dim);

  if (p.wind_strength > 0.f)
    apply_wind_drift(z_pyramid, l_meso, mu0, p, snowfall, p_wind);

  // --- Gravity and settling

  Array surface;

  {
    const std::vector<Array> snowfall_pyramid = snowpack_pyramid(
        std::move(snowfall),
        n_levels);

    snowpack_relax(z_pyramid, snowfall_pyramid, mu0, p, snow, surface);

    if (p_avalanche) *p_avalanche = snow - snowfall_pyramid[0];
  }

  // --- Melt

  snowpack_melt(z_pyramid,
                l_meso,
                surface,
                mu0,
                zrange,
                p,
                p_melting_map,
                snow,
                p_coverage,
                p_melt);

  return snow;
}

} // namespace hmap
