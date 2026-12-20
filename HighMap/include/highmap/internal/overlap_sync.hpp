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
                    bool   use_threads,
                    Op     op)
{
  if (halo <= 0 || tile0.shape.x < 2 * halo || tile1.shape.x < halo) return;

  const int pbuf_base = tile0.shape.x - 2 * halo;
  const int ny = std::min(tile0.shape.y, tile1.shape.y);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int q = 0; q < ny; ++q)
  {
    float *r0 = &tile0(pbuf_base, q);
    float *r1 = &tile1(0, q);
    for (int p = 0; p < halo; ++p)
      op(r0[p], r1[p], p);
  }
}

template <class Op>
void sync_y_overlap(Array &tile0,
                    Array &tile1,
                    int    halo,
                    bool   use_threads,
                    Op     op)
{
  if (halo <= 0 || tile0.shape.y < 2 * halo || tile1.shape.y < halo) return;

  const int qbuf_base = tile0.shape.y - 2 * halo;
  const int nx = std::min(tile0.shape.x, tile1.shape.x);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int q = 0; q < halo; ++q)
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
  switch (op)
  {
  case SyncOperation::Average:
  case SyncOperation::Mean:
    sync_fn(tile0,
            tile1,
            halo,
            use_threads,
            [](float &a, float &b, int)
            {
              const float avg = 0.5f * (a + b);
              a = avg;
              b = avg;
            });
    break;

  case SyncOperation::CopyFirst:
    sync_fn(tile0,
            tile1,
            halo,
            use_threads,
            [](float &a, float &b, int) { b = a; });
    break;

  case SyncOperation::CopySecond:
    sync_fn(tile0,
            tile1,
            halo,
            use_threads,
            [](float &a, float &b, int) { a = b; });
    break;

  case SyncOperation::Min:
    sync_fn(tile0,
            tile1,
            halo,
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
            use_threads,
            [](float &a, float &b, int)
            {
              const float m = std::max(a, b);
              a = m;
              b = m;
            });
    break;

  case SyncOperation::Sum:
    sync_fn(tile0,
            tile1,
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
    sync_fn(tile0,
            tile1,
            halo,
            use_threads,
            [&blend](float &a, float &b, int idx)
            {
              b = lerp(a, b, blend[static_cast<size_t>(idx)]);
              a = b;
            });
    break;
  }
}

} // namespace hmap::detail
