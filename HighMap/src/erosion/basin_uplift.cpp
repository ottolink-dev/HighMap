/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/erosion/strata_erosion.hpp"
#include "highmap/filters.hpp"
#include "highmap/hydrology/flow_graph.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/basin_uplift.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/random.hpp"
#include "highmap/transform.hpp"

namespace hmap
{

std::vector<uint8_t> basin_uplift_outlets(const Array &z_work)
{
  const int nx = z_work.shape.x;
  const int n = nx * z_work.shape.y;

  // --- Seed outlets from interior and border sinks

  std::vector<uint8_t> outlets(n, 0);
  int                  outlet_count = 0;

  for (const auto &p : find_flow_sinks(z_work))
  {
    const int idx = p.y * nx + p.x;
    if (!outlets[idx])
    {
      outlets[idx] = 1;
      ++outlet_count;
    }
  }

  for (const auto &p : find_flow_sinks_border(z_work))
  {
    const int idx = p.y * nx + p.x;
    if (!outlets[idx])
    {
      outlets[idx] = 1;
      ++outlet_count;
    }
  }

  // fallback to global minimum if no local sink exists
  if (outlet_count == 0)
  {
    const auto it = std::min_element(z_work.vector.begin(),
                                     z_work.vector.end());
    const int  min_idx = static_cast<int>(it - z_work.vector.begin());
    outlets[min_idx] = 1;
  }

  return outlets;
}

Array basin_uplift_field(const glm::ivec2       &shape,
                         const std::vector<int> &ids,
                         int                     basin_count,
                         float                   amplitude,
                         std::uint32_t           seed,
                         float                   tilt_amplitude,
                         float                   min_area_fraction,
                         Array                  *p_basin_id_map)
{
  const int nx = shape.x;
  const int ny = shape.y;
  const int n = nx * ny;

  // --- Compute per-basin area, centroid, and half-extents

  std::vector<int>   area(basin_count, 0);
  std::vector<float> sum_x(basin_count, 0.f);
  std::vector<float> sum_y(basin_count, 0.f);
  std::vector<float> min_x(basin_count, float(nx));
  std::vector<float> max_x(basin_count, 0.f);
  std::vector<float> min_y(basin_count, float(ny));
  std::vector<float> max_y(basin_count, 0.f);

  for (int y = 0; y < ny; ++y)
  {
    for (int x = 0; x < nx; ++x)
    {
      const int b = ids[y * nx + x];
      ++area[b];
      sum_x[b] += float(x);
      sum_y[b] += float(y);
      min_x[b] = std::min(min_x[b], float(x));
      max_x[b] = std::max(max_x[b], float(x));
      min_y[b] = std::min(min_y[b], float(y));
      max_y[b] = std::max(max_y[b], float(y));
    }
  }

  std::vector<float> cx(basin_count, 0.f);
  std::vector<float> cy(basin_count, 0.f);
  std::vector<float> rx(basin_count, 1.f);
  std::vector<float> ry(basin_count, 1.f);

  for (int b = 0; b < basin_count; ++b)
  {
    if (area[b] > 0)
    {
      cx[b] = sum_x[b] / float(area[b]);
      cy[b] = sum_y[b] / float(area[b]);
      rx[b] = std::max(1.f, 0.5f * (max_x[b] - min_x[b]));
      ry[b] = std::max(1.f, 0.5f * (max_y[b] - min_y[b]));
    }
  }

  // --- Assign deterministic signed uplift and optional planar tilt per basin

  const float mean_area = (basin_count > 0) ? (float(n) / float(basin_count))
                                            : float(n);
  const float area_threshold = min_area_fraction * mean_area;

  std::vector<float> base_uplift(basin_count, 0.f);
  std::vector<float> tilt_x(basin_count, 0.f);
  std::vector<float> tilt_y(basin_count, 0.f);

  for (int b = 0; b < basin_count; ++b)
  {
    float scale = 1.f;

    if (area_threshold > 0.f)
    {
      const float t = std::clamp(float(area[b]) / area_threshold, 0.f, 1.f);
      scale = t * t * (3.f - 2.f * t);
    }

    const float r0 = 2.f * hash01(static_cast<uint32_t>(b), seed) - 1.f;
    base_uplift[b] = amplitude * scale * r0;

    if (tilt_amplitude != 0.f)
    {
      const float r1 = 2.f * hash01(static_cast<uint32_t>(b), seed + 101u) -
                       1.f;
      const float r2 = 2.f * hash01(static_cast<uint32_t>(b), seed + 202u) -
                       1.f;

      tilt_x[b] = tilt_amplitude * scale * r1;
      tilt_y[b] = tilt_amplitude * scale * r2;
    }
  }

  // --- Populate uplift field and optional basin ID output

  Array uplift(shape);

  if (p_basin_id_map) p_basin_id_map->set_shape(shape);

  for (int y = 0; y < ny; ++y)
  {
    for (int x = 0; x < nx; ++x)
    {
      const int   idx = y * nx + x;
      const int   b = ids[idx];
      const float dx_norm = (float(x) - cx[b]) / rx[b];
      const float dy_norm = (float(y) - cy[b]) / ry[b];

      uplift.vector[idx] = base_uplift[b] + tilt_x[b] * dx_norm +
                           tilt_y[b] * dy_norm;

      if (p_basin_id_map) p_basin_id_map->vector[idx] = static_cast<float>(b);
    }
  }

  return uplift;
}

Array basin_uplift(const Array  &z,
                   float         amplitude,
                   std::uint32_t seed,
                   int           prefilter_ir,
                   int           scarp_ir,
                   float         tilt_amplitude,
                   float         min_area_fraction,
                   bool          invert_terrain,
                   bool          fast_approx,
                   const Array  *p_noise_x,
                   const Array  *p_noise_y,
                   Array        *p_uplift_map,
                   Array        *p_basin_id_map)
{
  if (!validate_non_empty(z)) return Array();
  if (p_noise_x && !validate_same_shape(z, *p_noise_x)) return Array();
  if (p_noise_y && !validate_same_shape(z, *p_noise_y)) return Array();

  const glm::ivec2 shape = z.shape;
  const int        nx = shape.x;
  const int        ny = shape.y;
  const int        n = nx * ny;

  // --- Prepare guiding surface for basin segmentation

  Array z_work = invert_terrain ? -z : z;

  if (prefilter_ir > 0) smooth_cpulse(z_work, prefilter_ir);

  const std::vector<uint8_t> outlets = basin_uplift_outlets(z_work);

  // --- Build flow graph and propagate basin IDs

  FlowGraph fg;
  fg.resize(nx, ny);
  fg.flood(z_work, outlets.data(), fast_approx, false);
  fg.receivers_steepest();

  std::vector<int> ids(n, 0);
  int              basin_count = 0;

  for (int o = 0; o < fg.n; ++o)
  {
    const int i = fg.order[o];
    const int r = fg.rcv[i];

    if (r == i)
      ids[i] = basin_count++;
    else
      ids[i] = ids[r];
  }

  Array uplift = basin_uplift_field(shape,
                                    ids,
                                    basin_count,
                                    amplitude,
                                    seed,
                                    tilt_amplitude,
                                    min_area_fraction,
                                    p_basin_id_map);

  // --- Optional domain warping and finite-width scarp smoothing

  if (p_noise_x || p_noise_y) warp(uplift, p_noise_x, p_noise_y);

  if (scarp_ir > 0) smooth_cpulse(uplift, scarp_ir);

  if (p_uplift_map) *p_uplift_map = uplift;

  return z + uplift;
}

Array basin_uplift(const Array  &z,
                   const Array  *p_mask,
                   float         amplitude,
                   std::uint32_t seed,
                   int           prefilter_ir,
                   int           scarp_ir,
                   float         tilt_amplitude,
                   float         min_area_fraction,
                   bool          invert_terrain,
                   bool          fast_approx,
                   const Array  *p_noise_x,
                   const Array  *p_noise_y,
                   Array        *p_uplift_map,
                   Array        *p_basin_id_map)
{
  if (!validate_non_empty(z)) return Array();
  if (p_mask && !validate_same_shape(z, *p_mask)) return Array();
  if (p_noise_x && !validate_same_shape(z, *p_noise_x)) return Array();
  if (p_noise_y && !validate_same_shape(z, *p_noise_y)) return Array();

  if (!p_mask)
    return basin_uplift(z,
                        amplitude,
                        seed,
                        prefilter_ir,
                        scarp_ir,
                        tilt_amplitude,
                        min_area_fraction,
                        invert_terrain,
                        fast_approx,
                        p_noise_x,
                        p_noise_y,
                        p_uplift_map,
                        p_basin_id_map);

  Array z_f = basin_uplift(z,
                           amplitude,
                           seed,
                           prefilter_ir,
                           scarp_ir,
                           tilt_amplitude,
                           min_area_fraction,
                           invert_terrain,
                           fast_approx,
                           p_noise_x,
                           p_noise_y,
                           p_uplift_map,
                           p_basin_id_map);

  if (p_uplift_map) *p_uplift_map = (*p_uplift_map) * (*p_mask);

  return lerp(z, z_f, *p_mask);
}

} // namespace hmap
