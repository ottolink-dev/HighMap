/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <array>
#include <cmath>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap::gpu
{

Array flow_accumulation_from_velocity_field(const Array &u,
                                            const Array &v,
                                            int          iterations)
{
  if (!validate_non_empty(u)) return Array();
  if (!validate_same_shape(u, v)) return Array();

  const glm::ivec2 shape = u.shape;
  Array            facc(shape, 1.f);

  if (iterations <= 0) return facc;

  // Compute maximum Manhattan speed to enforce 2D upwind CFL stability:
  // dt * max(|u| + |v|) <= 0.5
  const int n_cells = shape.x * shape.y;
  float     max_speed_l1 = 0.f;

  for (int k = 0; k < n_cells; ++k)
  {
    float s = std::abs(u.vector[k]) + std::abs(v.vector[k]);
    max_speed_l1 = std::max(max_speed_l1, s);
  }

  if (max_speed_l1 <= 1e-12f) return facc;

  const float dt = 0.5f / max_speed_l1;

  using clwrapper::Direction;

  auto run = clwrapper::Run("eulerian_transport");

  run.bind_imagef("u", u.vector, shape.x, shape.y);
  run.bind_imagef("v", v.vector, shape.x, shape.y);
  run.bind_imagef("facc_a", facc.vector, shape.x, shape.y, Direction::INOUT);
  run.bind_imagef("facc_b", facc.vector, shape.x, shape.y, Direction::INOUT);

  run.bind_arguments(shape.x, shape.y, dt);

  const std::array<cl::Image2D, 2> img_facc = {
      run.get_image2d("facc_a").cl_image,
      run.get_image2d("facc_b").cl_image};

  int cur = 0;

  for (int it = 0; it < iterations; ++it)
  {
    run.set_argument(2, img_facc[cur]);
    run.set_argument(3, img_facc[1 - cur]);
    run.execute_async({shape.x, shape.y});

    cur = 1 - cur;
  }

  run.finish();
  run.read_imagef(cur == 0 ? "facc_a" : "facc_b");

  return facc;
}

} // namespace hmap::gpu
