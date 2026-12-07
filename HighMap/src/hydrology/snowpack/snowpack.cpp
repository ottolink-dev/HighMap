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
 * Files: snowpack_levels.cpp (transfers between levels), snowpack_wind.cpp,
 * snowpack_relaxation.cpp (avalanches and settling), snowpack_melt.cpp and
 * snowpack_colorize.cpp (color view). */
#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap/array.hpp"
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
float slope_quantile(const SnowpackLevel &level, float quantile, float z_floor)
{
  const Array slope = gradient_norm(level.z) / level.h;

  // cells left out are set to zero, which the percentile ignores
  Array  kept(slope.shape);
  size_t n_kept = 0;

  for (int k = 0; k < slope.size(); ++k)
    if (level.z.vector[k] >= z_floor)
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

std::vector<SnowpackLevel> build_terrain_pyramid(const Array &z)
{
  std::vector<SnowpackLevel> levels(1);
  levels[0].z = z;
  levels[0].h = 1.f / float(z.shape.x);

  while (std::max(levels.back().z.shape.x, levels.back().z.shape.y) >
             coarsest_dim &&
         std::min(levels.back().z.shape.x, levels.back().z.shape.y) >= 16)
  {
    SnowpackLevel lc;
    lc.z = snowpack_restrict(levels.back().z);
    lc.h = 2.f * levels.back().h;
    levels.push_back(std::move(lc));
  }

  return levels;
}

float compute_repose_slope(const std::vector<SnowpackLevel> &levels,
                           const SnowpackParams             &p,
                           float                             raw_repose_slope,
                           glm::vec2                         zrange,
                           bool                              has_melting_map)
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
        levels[snowpack_level_fitting(levels, stats_dim)],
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

void restrict_input_pyramid(std::vector<SnowpackLevel> &levels)
{
  for (size_t l = 1; l < levels.size(); ++l)
    levels[l].a = snowpack_restrict(levels[l - 1].a);
}

void compute_snowfall(std::vector<SnowpackLevel> &levels,
                      const SnowpackParams       &p,
                      glm::vec2                   zrange,
                      const Array                *p_depth_map)
{
  const Array     &z = levels[0].z;
  const glm::ivec2 shape = z.shape;
  const float      inv_range = zrange.y - zrange.x > 1e-9f
                                   ? 1.f / (zrange.y - zrange.x)
                                   : 0.f;
  const float      variability = std::clamp(p.variability, 0.f, 1.f);

  Array &a = levels[0].a;
  a = Array(shape);

  // smooth: computed on the meso level and interpolated
  const int   l_noise = snowpack_level_fitting(levels, meso_dim);
  const Array noise = variability > 0.f
                          ? snowpack_noise(levels, l_noise, 3.f, 2, p.seed)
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

      a(i, j) = v;
    }

  restrict_input_pyramid(levels);
}

void apply_wind_drift(std::vector<SnowpackLevel> &levels,
                      int                         l_meso,
                      float                       mu0,
                      const SnowpackParams       &p,
                      Array                      *p_wind)
{
  const Array delta = snowpack_prolong_to(snowpack_wind(levels[l_meso], mu0, p),
                                          levels,
                                          l_meso,
                                          0);

  Array &a = levels[0].a;

#pragma omp parallel for schedule(static)
  for (int k = 0; k < a.size(); ++k)
  {
    const float v = std::max(a.vector[k] + delta.vector[k], 0.f);
    if (p_wind) p_wind->vector[k] = v - a.vector[k];
    a.vector[k] = v;
  }

  restrict_input_pyramid(levels);
}

} // namespace

float snowpack_cohesion_depth(const SnowpackParams &p)
{
  const float stick = std::clamp(p.stickiness, 0.f, 4.f);
  return cohesion * stick * stick * p.snow_depth;
}

// The fbm of Perlin noise has a standard deviation of about 0.2 with these
// settings, brought to about 0.3 like the irregularity fields of the model
Array snowpack_noise(const std::vector<SnowpackLevel> &levels,
                     int                               level,
                     float                             kw,
                     int                               octaves,
                     uint32_t                          seed)
{
  const FbmFunction<PerlinFunction> fbm(PerlinFunction({kw, kw}, seed),
                                        octaves,
                                        0.f, // weight
                                        0.5f,
                                        2.f);
  const SnowpackLevel              &lv = levels[level];
  Array                             noise(lv.z.shape);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < noise.shape.y; ++j)
    for (int i = 0; i < noise.shape.x; ++i)
      noise(i, j) = 1.4f *
                    fbm((float(i) + 0.5f) * lv.h, (float(j) + 0.5f) * lv.h);

  if (level == 0) return noise;
  return snowpack_prolong(noise, levels[0].z.shape, 1 << level);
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

  std::vector<SnowpackLevel> levels = build_terrain_pyramid(z);

  // The elevation range the snowline refers to is that of a coarse level: the
  // extremes of the input itself hang on single cells, and move with the
  // resolution the terrain is computed at.
  const glm::vec2 zrange = levels[snowpack_level_fitting(levels, range_dim)]
                               .z.range();

  const float mu0 = compute_repose_slope(levels,
                                         p,
                                         params.repose_slope,
                                         zrange,
                                         p_melting_map != nullptr);
  if (p_repose_slope) *p_repose_slope = mu0;

  // --- Snowfall and wind

  compute_snowfall(levels, p, zrange, p_depth_map);

  const int l_meso = snowpack_level_fitting(levels, meso_dim);

  if (p.wind_strength > 0.f) apply_wind_drift(levels, l_meso, mu0, p, p_wind);

  // --- Gravity and settling

  Array surface;
  snowpack_relax(levels, mu0, p, snow, surface);

  if (p_avalanche)
  {
    const Array &a = levels[0].a;

#pragma omp parallel for schedule(static)
    for (int k = 0; k < a.size(); ++k)
      p_avalanche->vector[k] = snow.vector[k] - a.vector[k];
  }

  // the snow inputs are not needed anymore
  for (auto &level : levels)
    level.a = Array();

  // --- Melt

  snowpack_melt(levels,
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
