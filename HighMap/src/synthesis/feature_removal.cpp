/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/interpolate.hpp"
#include "highmap/math/core.hpp"
#include "highmap/morphology.hpp"
#include "highmap/range.hpp"
#include "highmap/synthesis.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap::gpu
{

namespace
{

struct GradientPatch
{
  std::vector<float> gx;
  std::vector<float> gy;
};

Array build_patch_window(int size)
{
  Array mask(glm::ivec2(size, size));

  const float radius = 0.5f * static_cast<float>(size - 1);
  const float offset = 1.f - 1.f / static_cast<float>(size);

  for (int j = 0; j < size; ++j)
    for (int i = 0; i < size; ++i)
    {
      const float x = (static_cast<float>(i) - radius) / radius;
      const float y = (static_cast<float>(j) - radius) / radius;
      const float v = std::max(0.f, 1.f - offset * (x * x + y * y));
      mask(i, j) = v * v;
    }

  return mask;
}

std::vector<GradientPatch> harvest_gradient_patches(
    const Array  &gx,
    const Array  &gy,
    const Array  &mask_grad_fixed,
    int           patch_size,
    int           max_patches,
    std::uint32_t seed)
{
  const int nx = gx.shape.x;
  const int ny = gx.shape.y;
  if (nx < patch_size || ny < patch_size) return {};

  const int               stride = std::max(1, patch_size / 2);
  std::vector<glm::ivec2> candidates;

  for (int j0 = 0; j0 <= ny - patch_size; j0 += stride)
    for (int i0 = 0; i0 <= nx - patch_size; i0 += stride)
    {
      bool valid = true;
      for (int q = 0; q < patch_size && valid; ++q)
        for (int p = 0; p < patch_size; ++p)
          if (mask_grad_fixed(i0 + p, j0 + q) <= 0.f)
          {
            valid = false;
            break;
          }

      if (valid) candidates.push_back({i0, j0});
    }

  if (candidates.empty()) return {};

  std::mt19937 gen(seed);
  std::shuffle(candidates.begin(), candidates.end(), gen);
  if (static_cast<int>(candidates.size()) > max_patches)
    candidates.resize(max_patches);

  std::vector<GradientPatch> patches;
  patches.reserve(candidates.size());
  const int dim = patch_size * patch_size;

  for (const auto &c : candidates)
  {
    GradientPatch patch;
    patch.gx.resize(dim);
    patch.gy.resize(dim);

    double mean_x = 0.0;
    double mean_y = 0.0;

    for (int q = 0; q < patch_size; ++q)
      for (int p = 0; p < patch_size; ++p)
      {
        const float vx = gx(c.x + p, c.y + q);
        const float vy = gy(c.x + p, c.y + q);
        patch.gx[q * patch_size + p] = vx;
        patch.gy[q * patch_size + p] = vy;
        mean_x += static_cast<double>(vx);
        mean_y += static_cast<double>(vy);
      }

    mean_x /= static_cast<double>(dim);
    mean_y /= static_cast<double>(dim);

    for (int k = 0; k < dim; ++k)
    {
      patch.gx[k] -= static_cast<float>(mean_x);
      patch.gy[k] -= static_cast<float>(mean_y);
    }

    patches.push_back(std::move(patch));
  }

  return patches;
}

std::uint32_t hash_patch_coords(std::uint32_t seed, int ip, int jp)
{
  std::uint32_t h = seed ^ 0x9e3779b9u;
  h ^= static_cast<std::uint32_t>(ip) * 0x85ebca6bu;
  h = (h ^ (h >> 13)) * 0xc2b2ae35u;
  h ^= static_cast<std::uint32_t>(jp) * 0x27d4eb2fu;
  return h ^ (h >> 16);
}

void synthesize_detail_gradients(const Array   &gx,
                                 const Array   &gy,
                                 const Array   &mask,
                                 const Array   &mask_grad_fixed,
                                 int            patch_size,
                                 std::uint32_t  seed,
                                 const UvTile  &region,
                                 ICommunicator &comm,
                                 Array         &gx_detail,
                                 Array         &gy_detail)
{
  const int nx = gx.shape.x;
  const int ny = gx.shape.y;

  gx_detail = Array(gx.shape, 0.f);
  gy_detail = Array(gy.shape, 0.f);

  std::vector<GradientPatch> patches = harvest_gradient_patches(gx,
                                                                gy,
                                                                mask_grad_fixed,
                                                                patch_size,
                                                                32,
                                                                seed);
  if (patches.empty()) return;

  const Array      window = build_patch_window(patch_size);
  Array            weight(gx.shape, 0.f);
  const int        stride = std::max(1, patch_size / 2);
  const glm::ivec2 offset = region.is_valid() ? region.global_offset()
                                              : glm::ivec2{0, 0};

  const int ip_min = static_cast<int>(
      std::floor(static_cast<float>(offset.x - patch_size + 1) / stride));
  const int ip_max = static_cast<int>(
      std::floor(static_cast<float>(offset.x + nx - 1) / stride));
  const int jp_min = static_cast<int>(
      std::floor(static_cast<float>(offset.y - patch_size + 1) / stride));
  const int jp_max = static_cast<int>(
      std::floor(static_cast<float>(offset.y + ny - 1) / stride));

  for (int jp = jp_min; jp <= jp_max; ++jp)
    for (int ip = ip_min; ip <= ip_max; ++ip)
    {
      const int lx0 = ip * stride - offset.x;
      const int ly0 = jp * stride - offset.y;

      const int i_start = std::max(0, lx0);
      const int i_end = std::min(nx, lx0 + patch_size);
      const int j_start = std::max(0, ly0);
      const int j_end = std::min(ny, ly0 + patch_size);

      bool overlaps_hole = false;
      for (int j = j_start; j < j_end && !overlaps_hole; ++j)
        for (int i = i_start; i < i_end; ++i)
          if (mask(i, j) > 0.f)
          {
            overlaps_hole = true;
            break;
          }

      if (!overlaps_hole) continue;

      const std::uint32_t  h = hash_patch_coords(seed, ip, jp);
      const GradientPatch &patch = patches[h % patches.size()];
      const int            rot = static_cast<int>((h >> 16) & 3u);

      for (int j = j_start; j < j_end; ++j)
      {
        const int q = j - ly0;
        for (int i = i_start; i < i_end; ++i)
        {
          const int p = i - lx0;
          const int ps = (rot == 0)   ? p
                         : (rot == 1) ? (patch_size - 1 - q)
                         : (rot == 2) ? (patch_size - 1 - p)
                                      : q;
          const int qs = (rot == 0)   ? q
                         : (rot == 1) ? p
                         : (rot == 2) ? (patch_size - 1 - q)
                                      : (patch_size - 1 - p);

          const float px = patch.gx[qs * patch_size + ps];
          const float py = patch.gy[qs * patch_size + ps];

          const float vx = (rot == 0)   ? px
                           : (rot == 1) ? -py
                           : (rot == 2) ? -px
                                        : py;
          const float vy = (rot == 0)   ? py
                           : (rot == 1) ? px
                           : (rot == 2) ? -py
                                        : -px;

          const float w = window(p, q);
          gx_detail(i, j) += w * vx;
          gy_detail(i, j) += w * vy;
          weight(i, j) += w;
        }
      }
    }

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      if (weight(i, j) > 1e-6f)
      {
        gx_detail(i, j) /= weight(i, j);
        gy_detail(i, j) /= weight(i, j);
      }

  if (comm.size() > 1)
  {
    comm.sync_overlap_buffers(gx_detail, region, SyncOperation::SmoothBlend);
    comm.sync_overlap_buffers(gy_detail, region, SyncOperation::SmoothBlend);
  }
}

} // namespace

void fill_masked_holes(Array         &z,
                       const Array   &mask,
                       int            iterations_max,
                       float          tolerance,
                       float          omega,
                       float          detail_amplitude,
                       int            patch_size,
                       std::uint32_t  seed,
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

  // --- 2. Optional tileable gradient-patch detail injection

  if (detail_amplitude > 0.f && patch_size >= 4)
  {
    Array gx_detail;
    Array gy_detail;

    synthesize_detail_gradients(gx,
                                gy,
                                mask,
                                mask_grad_fixed,
                                patch_size,
                                seed,
                                region,
                                comm,
                                gx_detail,
                                gy_detail);

    Array       dist = distance_transform(mask_fixed, false, region, comm);
    const float taper_radius = 4.f;

    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        if (mask(i, j) > 0.f)
        {
          const float t = std::clamp(dist(i, j) / taper_radius, 0.f, 1.f);
          const float w_d = detail_amplitude * smoothstep3(t);
          gx_interp(i, j) += w_d * gx_detail(i, j);
          gy_interp(i, j) += w_d * gy_detail(i, j);
        }
  }

  // --- 3. Compute divergence rhs = div(g) and solve harmonic equation with rhs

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

  // Smooth clamp reconstructed field by the input min/max to avoid overshoot
  float z_min = z_orig.min();
  float z_max = z_orig.max();

  if (comm.size() > 1)
  {
    z_min = comm.all_reduce(z_min, ReduceOp::Min);
    z_max = comm.all_reduce(z_max, ReduceOp::Max);
  }

  const float z_ptp = z_max - z_min;
  if (z_ptp > 0.f)
    clamp_smooth(z_reconstructed, z_min, z_max, 1.f / z_ptp);
  else
    clamp(z_reconstructed, z_min, z_max);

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
