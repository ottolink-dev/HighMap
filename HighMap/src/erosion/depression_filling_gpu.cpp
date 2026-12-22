/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cstdint>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/erosion/depression_filling.hpp"
#include "highmap/internal/gpu_flow_routing.hpp"
#include "highmap/internal/gpu_kernels.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap::gpu
{

void depression_filling(Array &z,
                        bool   apply_post_filter,
                        bool   outflow_left,
                        bool   outflow_right,
                        bool   outflow_bottom,
                        bool   outflow_top)
{
  if (!validate_non_empty(z)) return;

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  // same cells as the CPU version
  std::vector<uint8_t> outlets(n, 0);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      if ((outflow_left && i == 0) || (outflow_right && i == nx - 1) ||
          (outflow_bottom && j == 0) || (outflow_top && j == ny - 1))
        outlets[size_t(j) * nx + i] = 1;

  Kernels    k;
  FlowRouter flow(k, n);

  cl::Buffer bz = k.buffer<cl_float>(n);
  cl::Buffer outlet = k.buffer<cl_uchar>(n);
  k.write(bz, z.vector);
  k.write(outlet, outlets);

  flow.route(bz, outlet, nx, ny);

  if (!apply_post_filter)
  {
    k.read(flow.zf, z.vector);
    return;
  }

  // filter of the material added, as in the CPU version (laplace)
  cl::Buffer deposition = k.buffer<cl_float>(n);
  cl::Buffer tmp = k.buffer<cl_float>(n);
  k.run("fr_sub", n, flow.zf, bz, deposition, n);

  for (int it = 0; it < 3; ++it)
  {
    k.run_2d("coastal_laplace",
             nx,
             ny,
             deposition,
             deposition, // no mask
             tmp,
             nx,
             ny,
             0.125f,
             0);
    std::swap(deposition, tmp);
  }

  Array added(z.shape);
  k.read(deposition, added.vector);
  z += added;
}

} // namespace hmap::gpu
