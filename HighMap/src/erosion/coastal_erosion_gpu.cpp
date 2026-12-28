/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <utility>

#include "highmap/array.hpp"
#include "highmap/erosion/coastal_erosion.hpp"
#include "highmap/internal/gpu_kernels.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"

namespace hmap::gpu
{

namespace
{

// optional map on the device, a dummy buffer when there is none
cl::Buffer upload_optional(Kernels &k, const Array *p_array)
{
  if (!p_array) return k.buffer<cl_float>(1);
  cl::Buffer b = k.buffer<cl_float>(p_array->vector.size());
  k.write(b, p_array->vector);
  return b;
}

} // namespace

void coastal_erosion_diffusion(Array       &z,
                               Array       &water_depth,
                               float        additional_depth,
                               int          iterations,
                               const Array *p_mask,
                               Array       *p_water_mask)
{
  if (!validate_non_empty(z) || !validate_same_shape(z, water_depth)) return;
  if (p_mask && !validate_same_shape(z, *p_mask)) return;

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  if (iterations <= 0)
  {
    if (p_water_mask) *p_water_mask = Array();
    return;
  }

  Kernels k;

  cl::Buffer bz = k.buffer<cl_float>(n);
  cl::Buffer bz_new = k.buffer<cl_float>(n);
  cl::Buffer depth = k.buffer<cl_float>(n);
  cl::Buffer ext = k.buffer<cl_float>(n);
  cl::Buffer mask = k.buffer<cl_float>(n);
  cl::Buffer active = k.buffer<cl_uchar>(n);
  cl::Buffer changed = k.buffer<cl_int>(1);
  cl::Buffer mask_in = upload_optional(k, p_mask);

  k.write(bz, z.vector);
  k.write(depth, water_depth.vector);

  for (int it = 0; it < iterations; ++it)
  {
    // --- mask of the water and of the shore it reaches

    k.run("coastal_spread_init", n, depth, ext, n, additional_depth);

    for (int direction : {1, -1})
    {
      k.run_2d("coastal_spread_seeds",
               nx,
               ny,
               direction == 1 ? depth : ext,
               active,
               nx,
               ny);

      // the water advances by at least one cell per step
      for (int step = 0; step < nx * ny; step += 8)
      {
        k.set_int(changed, 0);
        for (int s = 0; s < 8; ++s)
          k.run_2d("coastal_spread",
                   nx,
                   ny,
                   bz,
                   ext,
                   active,
                   changed,
                   nx,
                   ny,
                   direction);
        if (k.read_int(changed) == 0) break;
      }
    }

    k.run("coastal_water_mask",
          n,
          depth,
          ext,
          mask_in,
          mask,
          n,
          additional_depth,
          int(p_mask != nullptr));

    // --- filtering, the elevation of the water surface being kept

    k.run_2d("coastal_laplace", nx, ny, bz, mask, bz_new, nx, ny, 0.125f, 1);
    k.run("coastal_adjust_depth", n, bz, bz_new, depth, n, 0);
    std::swap(bz, bz_new);
  }

  k.read(bz, z.vector);
  k.read(depth, water_depth.vector);

  if (p_water_mask)
  {
    p_water_mask->set_shape(z.shape);
    k.read(mask, p_water_mask->vector);
  }
}

} // namespace hmap::gpu
