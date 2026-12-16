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
 * A VirtualArray larger than the cut-off resolution is solved on the levels
 * that fit in it, over the whole domain, and the finer levels are solved tile
 * by tile from that solution (hmap::va::snowpack).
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
#include "highmap/interpolate/interpolate_array.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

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

// Snowfall, increasing with altitude. `noise` is its irregularity.
Array compute_snowfall(const Array          &z,
                       const Array          &noise,
                       const SnowpackParams &p,
                       glm::vec2             zrange,
                       const Array          *p_depth_map)
{
  const glm::ivec2 shape = z.shape;
  const float      inv_range = zrange.y - zrange.x > 1e-9f
                                   ? 1.f / (zrange.y - zrange.x)
                                   : 0.f;
  const float      variability = std::clamp(p.variability, 0.f, 1.f);

  Array snowfall(shape);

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

// Adds the wind drift to the snowfall, which cannot become negative.
void apply_wind_drift(const Array &drift, Array &snowfall, Array *p_wind)
{

#pragma omp parallel for schedule(static)
  for (int k = 0; k < snowfall.size(); ++k)
  {
    const float v = std::max(snowfall.vector[k] + drift.vector[k], 0.f);
    if (p_wind) p_wind->vector[k] = v - snowfall.vector[k];
    snowfall.vector[k] = v;
  }
}

// Snowpack before the melt, solved over the whole domain, with the smooth
// fields the finer levels take from it.
struct DomainSolution
{
  std::vector<Array> z_pyramid;
  int                l_meso; // level of the wind and of the cast shadows
  glm::vec2          zrange;
  float              mu0;   // repose slope
  Array              noise; // irregularity of the snowfall
  Array              drift; // depth moved by the wind
  Array              snowfall;
  Array              snow;
  Array              surface;
};

DomainSolution solve_domain(const Array          &z,
                            const SnowpackParams &p,
                            float                 raw_repose_slope,
                            const Array          *p_depth_map,
                            bool                  has_melting_map,
                            Array                *p_wind)
{
  DomainSolution d;

  // --- Terrain pyramid and repose slope

  const int n_levels = level_count(z.shape);
  d.z_pyramid = snowpack_pyramid(z, n_levels);

  // The elevation range the snowline refers to is that of a coarse level: the
  // extremes of the input itself hang on single cells, and move with the
  // resolution the terrain is computed at.
  d.zrange = d.z_pyramid[snowpack_level_fitting(d.z_pyramid, range_dim)]
                 .range();
  d.mu0 = compute_repose_slope(d.z_pyramid,
                               p,
                               raw_repose_slope,
                               d.zrange,
                               has_melting_map);

  // --- Snowfall and wind, the smooth fields being solved on the meso level
  // --- and interpolated

  d.l_meso = snowpack_level_fitting(d.z_pyramid, meso_dim);

  if (p.variability > 0.f)
    d.noise = snowpack_noise(d.z_pyramid, d.l_meso, 3.f, 2, p.seed);

  Array snowfall = compute_snowfall(z, d.noise, p, d.zrange, p_depth_map);

  if (p.wind_strength > 0.f)
  {
    const Array &z_meso = d.z_pyramid[d.l_meso];
    d.drift = snowpack_upsample(
        snowpack_wind(z_meso,
                      snowfall.resample_to_shape_mean(z_meso.shape),
                      d.mu0,
                      p),
        d.z_pyramid,
        d.l_meso,
        0);
    apply_wind_drift(d.drift, snowfall, p_wind);
  }

  // --- Gravity and settling

  std::vector<Array> snowfall_pyramid = snowpack_pyramid(std::move(snowfall),
                                                         n_levels);
  Array              flowing;

  snowpack_relax(d.z_pyramid,
                 snowfall_pyramid,
                 d.mu0,
                 p,
                 d.snow,
                 d.surface,
                 flowing);

  const int l_run = snowpack_level_fitting(d.z_pyramid, snowpack_runout_dim);
  const glm::ivec2 run_shape = d.z_pyramid[l_run].shape;
  const Array      deposit = snowpack_upsample(
      snowpack_runout(d.surface.resample_to_shape_mean(run_shape),
                      flowing.resample_to_shape_mean(run_shape),
                      d.mu0,
                      p),
      d.z_pyramid,
      l_run,
      0);

  d.snow += deposit;
  d.surface += deposit;
  d.snowfall = std::move(snowfall_pyramid[0]);

  return d;
}

// Values on a tile of a field given over the whole domain on a grid `n_fine`
// levels coarser, interpolated one level at a time.
Array sample_domain(const Array  &field,
                    glm::ivec2    shape,
                    const UvRect &uv_rect,
                    int           n_fine)
{
  if (field.size() == 0) return Array();

  std::vector<glm::ivec2> shapes = {shape};
  for (int l = 0; l < n_fine; ++l)
    shapes.push_back((shapes.back() + 1) / 2);

  Array out(shapes.back());
  interpolate_array_bilinear(field,
                             out,
                             UvRect::unit(),
                             uv_rect,
                             false, // endpoint
                             true); // pixel_centered

  for (int l = n_fine - 1; l >= 0; --l)
    out = out.resample_to_shape_bilinear(shapes[l]);

  return out;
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

  DomainSolution d = solve_domain(z,
                                  p,
                                  params.repose_slope,
                                  p_depth_map,
                                  p_melting_map != nullptr,
                                  p_wind);

  if (p_repose_slope) *p_repose_slope = d.mu0;
  if (p_avalanche) *p_avalanche = d.snow - d.snowfall;

  // --- Melt

  Array lit, z_smooth, line_noise;

  snowpack_melt_fields(d.z_pyramid,
                       d.l_meso,
                       d.surface,
                       d.mu0,
                       p,
                       p_melting_map != nullptr,
                       lit,
                       z_smooth,
                       line_noise);

  snow = std::move(d.snow);

  snowpack_melt(z,
                d.surface,
                lit,
                z_smooth,
                line_noise,
                d.mu0,
                d.zrange,
                p,
                p_melting_map,
                snow,
                p_coverage,
                p_melt);

  return snow;
}

} // namespace hmap

namespace hmap::va
{

VirtualArray snowpack(const ComputeMode    &cm,
                      const VirtualArray   &z,
                      int                   cutoff_resolution,
                      const SnowpackParams &params,
                      const VirtualArray   *p_depth_map,
                      const VirtualArray   *p_melting_map,
                      VirtualArray         *p_coverage,
                      VirtualArray         *p_wind,
                      VirtualArray         *p_avalanche,
                      VirtualArray         *p_melt,
                      float                *p_repose_slope)
{
  VirtualArray out;
  if (z.empty()) return out;

  for (VirtualArray *p_va : {&out, p_coverage, p_wind, p_avalanche, p_melt})
    if (p_va) p_va->copy_from(z, cm, /* copy_src_data */ false);

  if (!(params.snow_depth > 0.f)) return out;

  // Levels finer than the cut-off resolution, solved per tile. The tiles must
  // remain a few cells wide on the coarsest of them.
  int        n_fine = 0;
  glm::ivec2 coarse_shape = z.shape;

  while (std::max(coarse_shape.x, coarse_shape.y) > cutoff_resolution &&
         (std::min(z.tile_shape.x, z.tile_shape.y) >> (n_fine + 1)) >= 16)
  {
    coarse_shape = (coarse_shape + 1) / 2;
    ++n_fine;
  }

  // --- The domain fits in the cut-off resolution: solved at once

  if (n_fine == 0)
  {
    const Array depth_map = p_depth_map ? p_depth_map->to_array(cm) : Array();
    const Array melting_map = p_melting_map ? p_melting_map->to_array(cm)
                                            : Array();
    Array       coverage, wind, avalanche, melt;

    const Array snow = hmap::snowpack(z.to_array(cm),
                                      params,
                                      p_depth_map ? &depth_map : nullptr,
                                      p_melting_map ? &melting_map : nullptr,
                                      p_coverage ? &coverage : nullptr,
                                      p_wind ? &wind : nullptr,
                                      p_avalanche ? &avalanche : nullptr,
                                      p_melt ? &melt : nullptr,
                                      p_repose_slope);

    out.from_array(snow, cm);
    if (p_coverage) p_coverage->from_array(coverage, cm);
    if (p_wind) p_wind->from_array(wind, cm);
    if (p_avalanche) p_avalanche->from_array(avalanche, cm);
    if (p_melt) p_melt->from_array(melt, cm);

    return out;
  }

  // --- 1. Coarse levels, over the whole domain

  const SnowpackParams p = apply_density(params);
  const Array          depth_map = p_depth_map
                                       ? p_depth_map->to_array_mean(coarse_shape, cm)
                                       : Array();

  const DomainSolution d = solve_domain(z.to_array_mean(coarse_shape, cm),
                                        p,
                                        params.repose_slope,
                                        p_depth_map ? &depth_map : nullptr,
                                        p_melting_map != nullptr,
                                        nullptr);

  if (p_repose_slope) *p_repose_slope = d.mu0;

  // --- 2. Fine levels, per tile, from the coarse solution

  // one tile at a time, each of them using every core: the steps of all the
  // tiles side by side would take more memory than the whole domain
  const ComputeMode cm_tile = {.mode = ForEachMode::VA_SEQUENTIAL,
                               .trim_storage = cm.trim_storage};

  VirtualArray flowing;
  flowing.copy_from(z, cm, false);

  hmap::for_each_tile(
      {&z, p_depth_map},
      {&out, &flowing, p_wind, p_avalanche},
      [&](std::vector<const Array *> p_arrays_in,
          std::vector<Array *>       p_arrays_out,
          const UvTile              &region)
      {
        auto [pa_z, pa_depth_map] = unpack<2>(p_arrays_in);
        auto [pa_snow, pa_flowing, pa_wind, pa_avalanche] = unpack<4>(
            p_arrays_out);

        const UvRect    &uv_rect = region.uv_rect;
        const glm::ivec2 shape = pa_z->shape;

        Array snowfall = compute_snowfall(
            *pa_z,
            sample_domain(d.noise, shape, uv_rect, n_fine),
            p,
            d.zrange,
            pa_depth_map);

        if (d.drift.size() > 0)
          apply_wind_drift(sample_domain(d.drift, shape, uv_rect, n_fine),
                           snowfall,
                           pa_wind);
        else if (pa_wind)
          *pa_wind = Array(shape);

        const std::vector<Array> z_pyramid = snowpack_pyramid(*pa_z,
                                                              n_fine + 1);
        const std::vector<Array> snowfall_pyramid = snowpack_pyramid(
            std::move(snowfall),
            n_fine + 1);
        const Array start = sample_domain(d.snow,
                                          z_pyramid.back().shape,
                                          uv_rect,
                                          0);
        Array       surface;

        snowpack_relax(z_pyramid,
                       snowfall_pyramid,
                       d.mu0,
                       p,
                       *pa_snow,
                       surface,
                       *pa_flowing,
                       &start,
                       uv_rect);

        if (pa_avalanche) *pa_avalanche = *pa_snow - snowfall_pyramid[0];
      },
      cm_tile);

  out.sync_overlap_buffers(SyncOperation::SmoothBlend);

  // --- 3. Run-out of the flowing snow, over the whole domain

  const int l_run = snowpack_level_fitting(d.z_pyramid, snowpack_runout_dim);
  const glm::ivec2 run_shape = d.z_pyramid[l_run].shape;
  const Array      deposit = snowpack_upsample(
      snowpack_runout(d.z_pyramid[l_run] + out.to_array_mean(run_shape, cm),
                      flowing.to_array_mean(run_shape, cm),
                      d.mu0,
                      p),
      d.z_pyramid,
      l_run,
      0);

  // --- 4. Melt, per tile

  Array lit, z_smooth, line_noise;

  snowpack_melt_fields(d.z_pyramid,
                       d.l_meso,
                       d.surface,
                       d.mu0,
                       p,
                       p_melting_map != nullptr,
                       lit,
                       z_smooth,
                       line_noise);

  hmap::for_each_tile(
      {&z, p_melting_map},
      {&out, p_avalanche, p_coverage, p_melt},
      [&](std::vector<const Array *> p_arrays_in,
          std::vector<Array *>       p_arrays_out,
          const UvTile              &region)
      {
        auto [pa_z, pa_melting_map] = unpack<2>(p_arrays_in);
        auto [pa_snow, pa_avalanche, pa_coverage, pa_melt] = unpack<4>(
            p_arrays_out);

        auto sample = [&](const Array &field)
        { return sample_domain(field, pa_z->shape, region.uv_rect, n_fine); };

        const Array tile_deposit = sample(deposit);

        *pa_snow += tile_deposit;
        if (pa_avalanche) *pa_avalanche += tile_deposit;

        snowpack_melt(*pa_z,
                      *pa_z + *pa_snow,
                      sample(lit),
                      sample(z_smooth),
                      sample(line_noise),
                      d.mu0,
                      d.zrange,
                      p,
                      pa_melting_map,
                      *pa_snow,
                      pa_coverage,
                      pa_melt,
                      region.uv_rect);
      },
      cm_tile);

  for (VirtualArray *p_va : {&out, p_coverage, p_wind, p_avalanche, p_melt})
    if (p_va) p_va->sync_overlap_buffers(SyncOperation::SmoothBlend);

  return out;
}

} // namespace hmap::va
