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

  // --- Compute mean of preserved terrain for initial guess

  double sum_preserved = 0.0;
  double count_preserved = 0.0;

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      if (mask(i, j) <= 0.f)
      {
        sum_preserved += static_cast<double>(z_orig(i, j));
        count_preserved += 1.0;
      }

  if (comm.size() > 1)
  {
    sum_preserved = static_cast<double>(
        comm.all_reduce(static_cast<float>(sum_preserved), ReduceOp::Sum));
    count_preserved = static_cast<double>(
        comm.all_reduce(static_cast<float>(count_preserved), ReduceOp::Sum));
  }

  const float z_mean = (count_preserved > 0.0)
                           ? static_cast<float>(sum_preserved / count_preserved)
                           : 0.f;

  // --- Build fixed-value mask: 1 where terrain is preserved, 0 where removed

  Array mask_fixed(z.shape);
  Array z_init(z.shape, z_mean);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const bool fixed = (mask(i, j) <= 0.f);
      mask_fixed(i, j) = fixed ? 1.f : 0.f;
      if (fixed) z_init(i, j) = z_orig(i, j);
    }

  // --- Extract exterior gradients where the clamped 4-neighborhood is outside
  // the hole, ensuring zero data leakage from inside the masked region

  Array mask_grad_fixed(z.shape, 0.f);
  Array gx(z.shape, 0.f);
  Array gy(z.shape, 0.f);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const int im = std::max(0, i - 1);
      const int ip = std::min(nx - 1, i + 1);
      const int jm = std::max(0, j - 1);
      const int jp = std::min(ny - 1, j + 1);

      if (mask(i, j) <= 0.f && mask(im, j) <= 0.f && mask(ip, j) <= 0.f &&
          mask(i, jm) <= 0.f && mask(i, jp) <= 0.f)
      {
        mask_grad_fixed(i, j) = 1.f;
        gx(i, j) = (ip > im) ? (z_orig(ip, j) - z_orig(im, j)) /
                                   static_cast<float>(ip - im)
                             : 0.f;
        gy(i, j) = (jp > jm) ? (z_orig(i, jp) - z_orig(i, jm)) /
                                   static_cast<float>(jp - jm)
                             : 0.f;
      }
    }

  // --- 1. Harmonically interpolate gradients across the hole (Neumann borders)

  Array gx_interp = gpu::harmonic_interpolation(gx,
                                                mask_grad_fixed,
                                                iterations_max,
                                                tolerance,
                                                omega,
                                                sync_interval,
                                                region,
                                                comm,
                                                nullptr,
                                                false);

  Array gy_interp = gpu::harmonic_interpolation(gy,
                                                mask_grad_fixed,
                                                iterations_max,
                                                tolerance,
                                                omega,
                                                sync_interval,
                                                region,
                                                comm,
                                                nullptr,
                                                false);

  // --- 2. Compute divergence rhs = div(g) and solve harmonic equation with rhs

  Array rhs(z.shape, 0.f);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const int im = std::max(0, i - 1);
      const int ip = std::min(nx - 1, i + 1);
      const int jm = std::max(0, j - 1);
      const int jp = std::min(ny - 1, j + 1);

      const float dgx = (ip > im) ? (gx_interp(ip, j) - gx_interp(im, j)) /
                                        static_cast<float>(ip - im)
                                  : 0.f;
      const float dgy = (jp > jm) ? (gy_interp(i, jp) - gy_interp(i, jm)) /
                                        static_cast<float>(jp - jm)
                                  : 0.f;
      rhs(i, j) = dgx + dgy;
    }

  Array z_reconstructed = gpu::harmonic_interpolation(z_init,
                                                      mask_fixed,
                                                      iterations_max,
                                                      tolerance,
                                                      omega,
                                                      sync_interval,
                                                      region,
                                                      comm,
                                                      &rhs,
                                                      false);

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
