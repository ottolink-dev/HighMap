/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#pragma once

#include <algorithm>

#include "highmap/array.hpp"
#include "highmap/math/convolve.hpp"

namespace hmap
{

/**
 * @brief Downsamples a fine-grid erosion/deposition delta to a coarser grid
 * while preserving sub-pixel channel incision and ridge sharpness without
 * overshoot.
 *
 * Computes exact block-mean, block-min, and block-max over each integer
 * sub-block, boosts the Nyquist detail band of the block-mean, and clamps
 * strictly within [block_min, block_max] so narrow fine-scale rills retain
 * their centerline depth without thickening banks or introducing ringing.
 */
inline Array downsample_erosion_delta(const Array &dz_fine,
                                      glm::ivec2   dst_shape,
                                      float        sharpness)
{
  const int nx = dst_shape.x;
  const int ny = dst_shape.y;

  if (nx <= 0 || ny <= 0 || dz_fine.vector.empty()) return Array(dst_shape);

  if (dz_fine.shape == dst_shape) return dz_fine;

  const int fx = dz_fine.shape.x / nx;
  const int fy = dz_fine.shape.y / ny;

  // fallback for non-integer ratios
  if (fx <= 0 || fy <= 0 || fx * nx != dz_fine.shape.x ||
      fy * ny != dz_fine.shape.y)
  {
    return dz_fine.resample_to_shape_bicubic(dst_shape);
  }

  Array d_avg(dst_shape);
  Array d_min(dst_shape);
  Array d_max(dst_shape);

  const float inv_area = 1.f / static_cast<float>(fx * fy);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      float sum = 0.f;
      float mn = 3.0e38f;
      float mx = -3.0e38f;

      const int i0 = i * fx;
      const int j0 = j * fy;

      for (int sj = 0; sj < fy; ++sj)
      {
        for (int si = 0; si < fx; ++si)
        {
          const float v = dz_fine(i0 + si, j0 + sj);
          sum += v;
          mn = std::min(mn, v);
          mx = std::max(mx, v);
        }
      }

      d_avg(i, j) = sum * inv_area;
      d_min(i, j) = mn;
      d_max(i, j) = mx;
    }
  }

  if (sharpness <= 0.f) return d_avg;

  // boost high-frequency Nyquist band within strict sub-pixel [min, max] bounds
  const std::vector<float> kernel = {0.25f, 0.5f, 0.25f};
  Array                    d_blur = convolve1d_j(convolve1d_i(d_avg, kernel),
                              kernel);

  Array       d_out(dst_shape);
  const float boost = 2.f * sharpness;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      const float avg = d_avg(i, j);
      const float hi = avg - d_blur(i, j);
      d_out(i, j) = std::clamp(avg + boost * hi, d_min(i, j), d_max(i, j));
    }
  }

  return d_out;
}

} // namespace hmap
