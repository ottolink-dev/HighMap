/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <memory>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/tile_worker.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/core.hpp"
#include "highmap/profiling.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

void VirtualArray::sync_overlap_buffers(SyncOperation op)
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::sync_overlap_buffers");

  // the overlaps already agree (see TileStorage::overlaps_synced): every
  // operation but the sum leaves them as they are, the blend included since
  // lerp(a, a, t) == a
  if (op != SyncOperation::Sum && this->storage &&
      this->storage->overlaps_synced)
    return;

  // Tiles are pinned and released per pair dynamically

  int nx = ceil_div(this->shape.x, this->tile_shape.x);
  int ny = ceil_div(this->shape.y, this->tile_shape.y);

  // blending factor across the overlap (SmoothBlend)
  std::vector<float> blend(std::max(this->halo, 0));

  for (int p = 0; p < this->halo; p++)
    blend[p] = smoothstep5(float(p) / float(this->halo - 1));

  // the lines of the overlap of a pair of tiles are independent: threaded
  // for large tiles, the tiles themselves being loaded and released by this
  // thread only
  const bool use_threads = !internal::in_concurrent_tile_worker() &&
                           this->tile_shape.x * this->tile_shape.y >= (1 << 18);

  // --- x-direction

  for (int ty = 0; ty < ny; ++ty)
    for (int tx = 0; tx < nx - 1; ++tx)
    {
      // load
      UvTile region0 = this->tile_region_from_tile_coords(tx, ty);
      UvTile region1 = this->tile_region_from_tile_coords(tx + 1, ty);
      Array &tile0 = this->storage->get_tile(region0);
      Array &tile1 = this->storage->get_tile(region1);

      switch (op)
      {
      case SyncOperation::Average:
      case SyncOperation::Mean:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
          {
            int   pbuf = tile0.shape.x - 2 * this->halo + p;
            float avg = 0.5f * (tile0(pbuf, q) + tile1(p, q));
            tile0(pbuf, q) = avg;
            tile1(p, q) = avg;
          }
        break;

      case SyncOperation::CopyFirst:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
            tile1(p, q) = tile0(tile0.shape.x - 2 * this->halo + p, q);
        break;

      case SyncOperation::CopySecond:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
            tile0(tile0.shape.x - 2 * this->halo + p, q) = tile1(p, q);
        break;

      case SyncOperation::Min:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
          {
            int   pbuf = tile0.shape.x - 2 * this->halo + p;
            float m = std::min(tile0(pbuf, q), tile1(p, q));
            tile0(pbuf, q) = m;
            tile1(p, q) = m;
          }
        break;

      case SyncOperation::Max:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
          {
            int   pbuf = tile0.shape.x - 2 * this->halo + p;
            float m = std::max(tile0(pbuf, q), tile1(p, q));
            tile0(pbuf, q) = m;
            tile1(p, q) = m;
          }
        break;

      case SyncOperation::Sum:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
          {
            int   pbuf = tile0.shape.x - 2 * this->halo + p;
            float s = tile0(pbuf, q) + tile1(p, q);
            tile0(pbuf, q) = s;
            tile1(p, q) = s;
          }
        break;

      case SyncOperation::SmoothBlend:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < tile0.shape.y; q++)
          for (int p = 0; p < this->halo; p++)
          {
            int pbuf = tile0.shape.x - 2 * this->halo + p;
            tile1(p, q) = lerp(tile0(pbuf, q), tile1(p, q), blend[p]);
            tile0(pbuf, q) = tile1(p, q);
          }
        break;
      }

      // release
      this->storage->release_tile(region0);
      this->storage->release_tile(region1);
    }

  // --- y-direction

  for (int ty = 0; ty < ny - 1; ++ty)
    for (int tx = 0; tx < nx; ++tx)
    {
      // load
      UvTile region0 = this->tile_region_from_tile_coords(tx, ty);
      UvTile region1 = this->tile_region_from_tile_coords(tx, ty + 1);
      Array &tile0 = this->storage->get_tile(region0);
      Array &tile1 = this->storage->get_tile(region1);

      switch (op)
      {
      case SyncOperation::Average:
      case SyncOperation::Mean:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;
          for (int p = 0; p < tile0.shape.x; p++)
          {
            float avg = 0.5f * (tile0(p, qbuf) + tile1(p, q));
            tile0(p, qbuf) = avg;
            tile1(p, q) = avg;
          }
        }
        break;

      case SyncOperation::CopyFirst:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;
          for (int p = 0; p < tile0.shape.x; p++)
            tile1(p, q) = tile0(p, qbuf);
        }
        break;

      case SyncOperation::CopySecond:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;
          for (int p = 0; p < tile0.shape.x; p++)
            tile0(p, qbuf) = tile1(p, q);
        }
        break;

      case SyncOperation::Min:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;
          for (int p = 0; p < tile0.shape.x; p++)
          {
            float m = std::min(tile0(p, qbuf), tile1(p, q));
            tile0(p, qbuf) = m;
            tile1(p, q) = m;
          }
        }
        break;

      case SyncOperation::Max:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;
          for (int p = 0; p < tile0.shape.x; p++)
          {
            float m = std::max(tile0(p, qbuf), tile1(p, q));
            tile0(p, qbuf) = m;
            tile1(p, q) = m;
          }
        }
        break;

      case SyncOperation::Sum:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;
          for (int p = 0; p < tile0.shape.x; p++)
          {
            float s = tile0(p, qbuf) + tile1(p, q);
            tile0(p, qbuf) = s;
            tile1(p, q) = s;
          }
        }
        break;

      case SyncOperation::SmoothBlend:
#pragma omp parallel for schedule(static) if (use_threads)
        for (int q = 0; q < this->halo; q++)
        {
          int qbuf = tile0.shape.y - 2 * this->halo + q;

          for (int p = 0; p < tile0.shape.x; p++)
          {
            tile1(p, q) = lerp(tile0(p, qbuf), tile1(p, q), blend[q]);
            tile0(p, qbuf) = tile1(p, q);
          }
        }
        break;
      }

      // release
      this->storage->release_tile(region0);
      this->storage->release_tile(region1);
    }

  this->storage->overlaps_synced = true;
}

} // namespace hmap
