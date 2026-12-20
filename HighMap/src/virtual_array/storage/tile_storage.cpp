/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <memory>
#include <string>

#include "highmap/logger.hpp"
#include "highmap/math/core.hpp"
#include "highmap/virtual_array/tile_storage.hpp"

namespace hmap
{

const Array &TileStorage::get_tile_readonly(const UvTile &region)
{
  return this->get_tile(region);
}

void TileStorage::put_tile(const UvTile &region, Array &&tile)
{
  Array &dst = this->get_tile(region);
  dst = std::move(tile);
  this->release_tile(region);
}

void TileStorage::trim()
{
}

std::unique_ptr<TileStorage> make_storage(glm::ivec2  shape,
                                          glm::ivec2  tile_shape,
                                          StorageMode storage_mode)
{
  size_t grid_size = 0;
  if (shape.x > 0 && shape.y > 0 && tile_shape.x > 0 && tile_shape.y > 0)
  {
    grid_size = static_cast<size_t>(ceil_div(shape.x, tile_shape.x)) *
                static_cast<size_t>(ceil_div(shape.y, tile_shape.y));
  }

  switch (storage_mode)
  {
  case StorageMode::VA_RAM: return std::make_unique<RamTileStorage>(grid_size);

  case StorageMode::VA_DISK_LRU_STREAM:
  case StorageMode::VA_DISK_LRU_FULL:
    return std::make_unique<DiskLruTileStorage>(storage_mode);
  }

  // fallback
  hmap::log::error("Unknown StorageMode, defaulting to RAM");
  return std::make_unique<RamTileStorage>(grid_size);
}

std::string to_string(StorageMode m)
{
  switch (m)
  {
  case StorageMode::VA_RAM: return "VA_RAM";
  case StorageMode::VA_DISK_LRU_STREAM: return "VA_DISK_LRU_STREAM";
  case StorageMode::VA_DISK_LRU_FULL: return "VA_DISK_LRU_FULL";
  }
  return "UNKNOWN";
}

} // namespace hmap
