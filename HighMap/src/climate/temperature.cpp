/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <algorithm>

#include "highmap/climate/temperature.hpp"

namespace hmap
{

Array temperature(const Array &z, const UvTile &region, ICommunicator &comm)
{
  (void)region;

  float z_min = comm.all_reduce(z.min(), ReduceOp::Min);
  float z_max = comm.all_reduce(z.max(), ReduceOp::Max);
  float range = z_max - z_min;

  Array out(z.shape);

  if (range <= 0.f)
  {
    out = 1.f;
    return out;
  }

  float inv_range = 1.f / range;

  for (int j = 0; j < z.shape.y; ++j)
  {
    for (int i = 0; i < z.shape.x; ++i)
    {
      float z_norm = (z(i, j) - z_min) * inv_range;
      out(i, j) = std::clamp(1.f - z_norm, 0.f, 1.f);
    }
  }

  return out;
}

} // namespace hmap
