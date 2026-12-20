/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/overlap_sync.hpp"
#include "highmap/math/core.hpp"
#include "highmap/profiling.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/tile_worker.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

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
    blend = detail::make_smooth_blend_weights(this->halo);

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

      detail::apply_sync_op(tile0,
                            tile1,
                            this->halo,
                            use_threads,
                            op,
                            blend,
                            [](Array &t0, Array &t1, int h, bool ut, auto fn)
                            { detail::sync_x_overlap(t0, t1, h, ut, fn); });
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

      detail::apply_sync_op(tile0,
                            tile1,
                            this->halo,
                            use_threads,
                            op,
                            blend,
                            [](Array &t0, Array &t1, int h, bool ut, auto fn)
                            { detail::sync_y_overlap(t0, t1, h, ut, fn); });
    }

  this->storage->overlaps_synced = true;
}

} // namespace hmap
