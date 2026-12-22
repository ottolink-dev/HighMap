/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file overlap_sync.hpp
 * @brief Shared overlap-buffer synchronization helpers for VirtualArray and
 * communicators.
 */
#pragma once
#include <algorithm>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/math/core.hpp"

namespace hmap::detail
{

inline std::vector<float> make_smooth_blend_weights(int halo)
{
  std::vector<float> blend;
  if (halo <= 0) return blend;

  blend.resize(static_cast<size_t>(halo), 0.5f);
  if (halo > 1)
  {
    for (int p = 0; p < halo; ++p)
      blend[static_cast<size_t>(p)] = smoothstep5(float(p) / float(halo - 1));
  }

  return blend;
}

template <class Op>
void sync_x_overlap(Array &tile0,
                    Array &tile1,
                    int    halo,
                    int    width,
                    bool   use_threads,
                    Op     op)
{
  if (halo <= 0 || width <= 0 || tile0.shape.x < 2 * halo) return;

  const int pbuf_base = tile0.shape.x - 2 * halo;
  const int safe_w = std::min(
      {width, tile0.shape.x - pbuf_base, tile1.shape.x});
  const int ny = std::min(tile0.shape.y, tile1.shape.y);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int q = 0; q < ny; ++q)
  {
    float *r0 = &tile0(pbuf_base, q);
    float *r1 = &tile1(0, q);
    for (int p = 0; p < safe_w; ++p)
      op(r0[p], r1[p], p);
  }
}

template <class Op>
void sync_y_overlap(Array &tile0,
                    Array &tile1,
                    int    halo,
                    int    width,
                    bool   use_threads,
                    Op     op)
{
  if (halo <= 0 || width <= 0 || tile0.shape.y < 2 * halo) return;

  const int qbuf_base = tile0.shape.y - 2 * halo;
  const int safe_w = std::min(
      {width, tile0.shape.y - qbuf_base, tile1.shape.y});
  const int nx = std::min(tile0.shape.x, tile1.shape.x);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int q = 0; q < safe_w; ++q)
  {
    float *r0 = &tile0(0, qbuf_base + q);
    float *r1 = &tile1(0, q);
    for (int p = 0; p < nx; ++p)
      op(r0[p], r1[p], q);
  }
}

template <class SyncFn>
void apply_sync_op(Array                    &tile0,
                   Array                    &tile1,
                   int                       halo,
                   bool                      use_threads,
                   SyncOperation             op,
                   const std::vector<float> &blend,
                   SyncFn                    sync_fn)
{
  const int full_width = 2 * halo;

  switch (op)
  {
  case SyncOperation::Average:
  case SyncOperation::Mean:
    sync_fn(tile0,
            tile1,
            halo,
            full_width,
            use_threads,
            [](float &a, float &b, int)
            {
              const float avg = 0.5f * (a + b);
              a = avg;
              b = avg;
            });
    break;

  case SyncOperation::CopyFirst:
    // keep 1-halo width (used by distance_transform)
    sync_fn(tile0,
            tile1,
            halo,
            halo,
            use_threads,
            [](float &a, float &b, int) { b = a; });
    break;

  case SyncOperation::CopySecond:
    // keep 1-halo width (used by distance_transform)
    sync_fn(tile0,
            tile1,
            halo,
            halo,
            use_threads,
            [](float &a, float &b, int) { a = b; });
    break;

  case SyncOperation::Min:
    sync_fn(tile0,
            tile1,
            halo,
            full_width,
            use_threads,
            [](float &a, float &b, int)
            {
              const float m = std::min(a, b);
              a = m;
              b = m;
            });
    break;

  case SyncOperation::Max:
    sync_fn(tile0,
            tile1,
            halo,
            full_width,
            use_threads,
            [](float &a, float &b, int)
            {
              const float m = std::max(a, b);
              a = m;
              b = m;
            });
    break;

  case SyncOperation::Sum:
    // keep 1-halo width to preserve existing seam-sum semantics
    sync_fn(tile0,
            tile1,
            halo,
            halo,
            use_threads,
            [](float &a, float &b, int)
            {
              const float s = a + b;
              a = s;
              b = s;
            });
    break;

  case SyncOperation::SmoothBlend:
    // first half keeps the 0 -> 1 blend ramp; second half copies
    // tile1's
    // inner strip into tile0's right/top halo so both halves agree
    sync_fn(tile0,
            tile1,
            halo,
            full_width,
            use_threads,
            [&blend, halo](float &a, float &b, int idx)
            {
              if (idx < halo)
              {
                b = lerp(a, b, blend[static_cast<size_t>(idx)]);
                a = b;
              }
              else
              {
                a = b;
              }
            });
    break;
  }
}

} // namespace hmap::detail
