/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>

#include "highmap/array.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/interpolate.hpp"
#include "highmap/synthesis.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap::gpu
{

void fill_masked_holes(Array         &z,
                       const Array   &mask,
                       int            iterations_max,
                       float          tolerance,
                       float          omega,
                       int            sync_interval,
                       const UvTile  &region,
                       ICommunicator &comm)
{
  if (!validate_non_empty(z)) return;
  if (!validate_same_shape(z, mask)) return;

  const Array z_orig = z;

  // Build fixed-value mask: 1 where terrain is preserved, 0 where removed
  Array mask_fixed(z.shape);
  for (int j = 0; j < z.shape.y; ++j)
    for (int i = 0; i < z.shape.x; ++i)
      mask_fixed(i, j) = (mask(i, j) > 0.f) ? 0.f : 1.f;

  Array z_reconstructed = gpu::biharmonic_interpolation(z_orig,
                                                        mask_fixed,
                                                        iterations_max,
                                                        tolerance,
                                                        omega,
                                                        sync_interval,
                                                        region,
                                                        comm);

  // Blend reconstructed region with original terrain, strictly preserving
  // cells where mask <= 0
  for (int j = 0; j < z.shape.y; ++j)
    for (int i = 0; i < z.shape.x; ++i)
    {
      const float w = std::clamp(mask(i, j), 0.f, 1.f);
      if (w > 0.f)
        z(i, j) = (1.f - w) * z_orig(i, j) + w * z_reconstructed(i, j);
    }

  if (comm.size() > 1)
    comm.sync_overlap_buffers(z, region, SyncOperation::SmoothBlend);
}

} // namespace hmap::gpu
