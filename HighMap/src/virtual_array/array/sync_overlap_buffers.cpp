/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <memory>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/core.hpp"
#include "highmap/profiling.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/tile_worker.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

namespace
{

template <class Op>
void sync_x_overlap(Array &tile0,
                    Array &tile1,
                    int    halo,
                    bool   use_threads,
                    Op     op)
{
  if (halo <= 0 || tile0.shape.x < 2 * halo || tile1.shape.x < halo) return;

  const int pbuf_base = tile0.shape.x - 2 * halo;

#pragma omp parallel for schedule(static) if (use_threads)
  for (int q = 0; q < tile0.shape.y; ++q)
    for (int p = 0; p < halo; ++p)
      op(tile0(pbuf_base + p, q), tile1(p, q), p);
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

#pragma omp parallel for schedule(static) if (use_threads)
  for (int q = 0; q < halo; ++q)
    for (int p = 0; p < tile0.shape.x; ++p)
      op(tile0(p, qbuf_base + q), tile1(p, q), q);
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
              b = lerp(a, b, blend[idx]);
              a = b;
            });
    break;
  }
}

} // namespace

void VirtualArray::sync_overlap_buffers(SyncOperation op)
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::sync_overlap_buffers");

  if (!this->storage || this->empty() || this->tile_shape.x <= 0 ||
      this->tile_shape.y <= 0)
    return;

  if (this->halo <= 0)
  {
    this->storage->overlaps_synced = true;
    return;
  }

  // the overlaps already agree (see TileStorage::overlaps_synced): every
  // operation but the sum leaves them as they are, the blend included since
  // lerp(a, a, t) == a
  if (op != SyncOperation::Sum && this->storage->overlaps_synced) return;

  // Tiles are pinned and released per pair dynamically

  int nx = ceil_div(this->shape.x, this->tile_shape.x);
  int ny = ceil_div(this->shape.y, this->tile_shape.y);

  if (nx <= 1 && ny <= 1)
  {
    this->storage->overlaps_synced = true;
    return;
  }

  // blending factor across the overlap (SmoothBlend)
  std::vector<float> blend;
  if (op == SyncOperation::SmoothBlend)
  {
    blend.resize(this->halo, 0.5f);
    if (this->halo > 1)
    {
      for (int p = 0; p < this->halo; ++p)
        blend[p] = smoothstep5(float(p) / float(this->halo - 1));
    }
  }

  const bool use_threads = should_parallelize(
      static_cast<std::size_t>(this->tile_shape.x) * this->tile_shape.y,
      1 << 18);

  // --- x-direction

  for (int ty = 0; ty < ny; ++ty)
    for (int tx = 0; tx < nx - 1; ++tx)
    {
      UvTile       region0 = this->tile_region_from_tile_coords(tx, ty);
      UvTile       region1 = this->tile_region_from_tile_coords(tx + 1, ty);
      TilePinGuard guard;
      Array       &tile0 = this->storage->get_tile(region0);
      guard.add(this->storage.get(), region0);
      Array &tile1 = this->storage->get_tile(region1);
      guard.add(this->storage.get(), region1);

      apply_sync_op(tile0,
                    tile1,
                    this->halo,
                    use_threads,
                    op,
                    blend,
                    [](Array &t0, Array &t1, int h, bool ut, auto fn)
                    { sync_x_overlap(t0, t1, h, ut, fn); });
    }

  // --- y-direction

  for (int ty = 0; ty < ny - 1; ++ty)
    for (int tx = 0; tx < nx; ++tx)
    {
      UvTile       region0 = this->tile_region_from_tile_coords(tx, ty);
      UvTile       region1 = this->tile_region_from_tile_coords(tx, ty + 1);
      TilePinGuard guard;
      Array       &tile0 = this->storage->get_tile(region0);
      guard.add(this->storage.get(), region0);
      Array &tile1 = this->storage->get_tile(region1);
      guard.add(this->storage.get(), region1);

      apply_sync_op(tile0,
                    tile1,
                    this->halo,
                    use_threads,
                    op,
                    blend,
                    [](Array &t0, Array &t1, int h, bool ut, auto fn)
                    { sync_y_overlap(t0, t1, h, ut, fn); });
    }

  this->storage->overlaps_synced = true;
}

} // namespace hmap
