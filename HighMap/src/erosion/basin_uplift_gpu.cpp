/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/erosion/strata_erosion.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/basin_uplift.hpp"
#include "highmap/internal/gpu_flow_routing.hpp"
#include "highmap/internal/gpu_kernels.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/transform.hpp"

namespace hmap::gpu
{

namespace
{

// Index of the basin of each cell. The basins are numbered from the lowest
// outlet to the highest, the order of the flood of the CPU version: the random
// uplift of a basin depends on its number.
int find_basins(const Array                &z,
                const std::vector<uint8_t> &outlets,
                std::vector<int>           &ids)
{
  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  Kernels    k;
  FlowRouter flow(k, n);

  cl::Buffer bz = k.buffer<cl_float>(n);
  cl::Buffer outlet = k.buffer<cl_uchar>(n);
  k.write(bz, z.vector);
  k.write(outlet, outlets);

  flow.route(bz, outlet, nx, ny);
  k.run("fr_final_outlet",
        n,
        outlet,
        flow.root,
        flow.chain,
        flow.lake, // used as the output
        n);

  ids.resize(n);
  k.read(flow.lake, ids);

  std::vector<int> ends;
  for (int i = 0; i < n; ++i)
    if (ids[i] == i) ends.push_back(i);

  std::sort(ends.begin(),
            ends.end(),
            [&](int a, int b)
            {
              const float za = z.vector[a];
              const float zb = z.vector[b];
              return za != zb ? za < zb : a < b;
            });

  std::vector<int> number(n, 0);
  for (size_t b = 0; b < ends.size(); ++b)
    number[ends[b]] = static_cast<int>(b);

  for (int i = 0; i < n; ++i)
    ids[i] = number[ids[i]];

  return static_cast<int>(ends.size());
}

} // namespace

Array basin_uplift(const Array  &z,
                   const Array  *p_mask,
                   float         amplitude,
                   std::uint32_t seed,
                   int           prefilter_ir,
                   int           scarp_ir,
                   float         tilt_amplitude,
                   float         min_area_fraction,
                   bool          invert_terrain,
                   const Array  *p_noise_x,
                   const Array  *p_noise_y,
                   Array        *p_uplift_map,
                   Array        *p_basin_id_map)
{
  if (!validate_non_empty(z)) return Array();
  if (p_mask && !validate_same_shape(z, *p_mask)) return Array();
  if (p_noise_x && !validate_same_shape(z, *p_noise_x)) return Array();
  if (p_noise_y && !validate_same_shape(z, *p_noise_y)) return Array();

  Array z_work = invert_terrain ? -z : z;

  // on the CPU: the rounding differences of the GPU filter are enough to swap
  // two outlets of nearly the same elevation, and with them the uplift of their
  // basins
  if (prefilter_ir > 0) hmap::smooth_cpulse(z_work, prefilter_ir);

  std::vector<int> ids;
  const int        basin_count = find_basins(z_work,
                                      basin_uplift_outlets(z_work),
                                      ids);

  Array uplift = basin_uplift_field(z.shape,
                                    ids,
                                    basin_count,
                                    amplitude,
                                    seed,
                                    tilt_amplitude,
                                    min_area_fraction,
                                    p_basin_id_map);

  if (p_noise_x || p_noise_y) gpu::warp(uplift, p_noise_x, p_noise_y);
  if (scarp_ir > 0) gpu::smooth_cpulse(uplift, scarp_ir);

  Array z_out = z + uplift;

  if (p_uplift_map)
  {
    *p_uplift_map = uplift;
    if (p_mask) *p_uplift_map *= (*p_mask);
  }

  return p_mask ? lerp(z, z_out, *p_mask) : z_out;
}

} // namespace hmap::gpu
