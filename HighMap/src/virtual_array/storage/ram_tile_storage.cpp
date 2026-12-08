/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"

#include <unordered_map>

namespace hmap
{

RamTileStorage::RamTileStorage(const RamTileStorage &other)
{
  std::lock_guard<std::mutex> lock(other.mtx);
  this->tiles = other.tiles;
}

std::unique_ptr<TileStorage> RamTileStorage::clone() const
{
  return std::make_unique<RamTileStorage>(*this);
}

std::unique_ptr<TileStorage> RamTileStorage::clone_empty() const
{
  return std::make_unique<RamTileStorage>();
}

Array &RamTileStorage::get_tile(const UvTile &region)
{
  {
    std::lock_guard<std::mutex> lock(this->mtx);
    this->overlaps_synced = false;
    auto it = tiles.find(region.key);
    if (it != tiles.end()) return it->second;
  }

  // the new tile (zeros) is made without the lock, so that the tile workers
  // creating their tiles at once do not wait for each other; emplace keeps
  // the tile created meanwhile for the same key, if any
  glm::ivec2 total = region.shape; // include halo
  Array      tile(total);

  std::lock_guard<std::mutex> lock(this->mtx);
  this->overlaps_synced = false;
  auto [inserted_it, _] = tiles.emplace(region.key, std::move(tile));
  return inserted_it->second;
}

std::string RamTileStorage::info_string() const
{
  return "RAM";
};

size_t RamTileStorage::max_live_tiles() const
{
  return std::numeric_limits<size_t>::max();
}

void RamTileStorage::release_tile(const UvTile & /* region */)
{
  // nothing for RAM
}

size_t RamTileStorage::live_tile_count() const
{
  std::lock_guard<std::mutex> lock(this->mtx);
  return tiles.size();
}

size_t RamTileStorage::live_memory_bytes() const
{
  std::lock_guard<std::mutex> lock(this->mtx);
  size_t                      bytes = 0;
  for (const auto &[key, arr] : tiles)
  {
    bytes += arr.vector.capacity() * sizeof(float) + sizeof(Array) +
             sizeof(key);
  }
  return bytes;
}

} // namespace hmap
