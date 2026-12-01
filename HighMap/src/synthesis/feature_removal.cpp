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

  const int   nx = z.shape.x;
  const int   ny = z.shape.y;
  const Array z_orig = z;

  // Build fixed-value mask: 1 where terrain is preserved, 0 where removed
  Array mask_fixed(z.shape);
  Array z_init(z.shape, 0.f);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const bool fixed = (mask(i, j) <= 0.f);
      mask_fixed(i, j) = fixed ? 1.f : 0.f;
      if (fixed) z_init(i, j) = z_orig(i, j);
    }

  // Extract exterior gradients only where the 4-neighborhood is outside the
  // hole, ensuring zero data leakage from inside the masked region
  Array mask_grad_fixed(z.shape, 0.f);
  Array gx(z.shape, 0.f);
  Array gy(z.shape, 0.f);

  for (int j = 1; j < ny - 1; ++j)
    for (int i = 1; i < nx - 1; ++i)
    {
      if (mask(i, j) <= 0.f && mask(i - 1, j) <= 0.f && mask(i + 1, j) <= 0.f &&
          mask(i, j - 1) <= 0.f && mask(i, j + 1) <= 0.f)
      {
        mask_grad_fixed(i, j) = 1.f;
        gx(i, j) = 0.5f * (z_orig(i + 1, j) - z_orig(i - 1, j));
        gy(i, j) = 0.5f * (z_orig(i, j + 1) - z_orig(i, j - 1));
      }
    }

  // 1. Harmonically interpolate gradients across the hole
  Array gx_interp = gpu::harmonic_interpolation(gx,
                                                mask_grad_fixed,
                                                iterations_max,
                                                tolerance,
                                                omega,
                                                sync_interval,
                                                region,
                                                comm);

  Array gy_interp = gpu::harmonic_interpolation(gy,
                                                mask_grad_fixed,
                                                iterations_max,
                                                tolerance,
                                                omega,
                                                sync_interval,
                                                region,
                                                comm);

  // 2. Compute divergence rhs = div(g) and solve harmonic equation with rhs
  Array rhs(z.shape, 0.f);
  for (int j = 1; j < ny - 1; ++j)
    for (int i = 1; i < nx - 1; ++i)
    {
      rhs(i, j) = 0.5f * (gx_interp(i + 1, j) - gx_interp(i - 1, j)) +
                  0.5f * (gy_interp(i, j + 1) - gy_interp(i, j - 1));
    }

  Array z_reconstructed = gpu::harmonic_interpolation(z_init,
                                                      mask_fixed,
                                                      iterations_max,
                                                      tolerance,
                                                      omega,
                                                      sync_interval,
                                                      region,
                                                      comm,
                                                      &rhs);

  // Blend reconstructed region with original terrain, strictly preserving
  // cells where mask <= 0
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const float w = std::clamp(mask(i, j), 0.f, 1.f);
      if (w > 0.f)
        z(i, j) = (1.f - w) * z_orig(i, j) + w * z_reconstructed(i, j);
    }

  if (comm.size() > 1)
    comm.sync_overlap_buffers(z, region, SyncOperation::SmoothBlend);
}

} // namespace hmap::gpu
