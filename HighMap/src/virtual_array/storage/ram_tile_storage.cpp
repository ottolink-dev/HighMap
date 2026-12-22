/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

RamTileStorage::RamTileStorage(size_t grid_size) : num_slots(grid_size)
{
  if (this->num_slots > 0)
    this->tile_slots = std::make_unique<Slot[]>(this->num_slots);
}

RamTileStorage::RamTileStorage(const RamTileStorage &other)
{
  std::lock_guard<std::mutex> lock(other.mtx);

  this->overlaps_synced.store(
      other.overlaps_synced.load(std::memory_order_acquire),
      std::memory_order_release);

  this->num_slots = other.num_slots;
  if (this->num_slots > 0)
    this->tile_slots = std::make_unique<Slot[]>(this->num_slots);

  std::vector<std::pair<const Array *, Array *>> copies;
  copies.reserve(this->num_slots + other.overflow_tiles.size());

  for (size_t i = 0; i < this->num_slots; ++i)
  {
    const Array *src = other.tile_slots[i].ptr.load(std::memory_order_acquire);
    if (!src) continue;

    this->tile_slots[i].owned = std::make_unique<Array>();
    Array *dst = this->tile_slots[i].owned.get();
    this->tile_slots[i].ptr.store(dst, std::memory_order_release);
    copies.emplace_back(src, dst);
  }

  for (const auto &[key, arr] : other.overflow_tiles)
  {
    auto [it, _] = this->overflow_tiles.emplace(key, Array());
    copies.emplace_back(&arr, &it->second);
  }

  const int ncopies = static_cast<int>(copies.size());

#pragma omp parallel for if (!in_concurrent_tile_worker() && ncopies > 1)
  for (int k = 0; k < ncopies; ++k)
    *copies[k].second = *copies[k].first;
}

std::unique_ptr<TileStorage> RamTileStorage::clone() const
{
  return std::make_unique<RamTileStorage>(*this);
}

std::unique_ptr<TileStorage> RamTileStorage::clone_empty() const
{
  return std::make_unique<RamTileStorage>(this->num_slots);
}

Array &RamTileStorage::get_tile(const UvTile &region)
{
  return this->get_tile_impl(region, false);
}

const Array &RamTileStorage::get_tile_readonly(const UvTile &region)
{
  return this->get_tile_impl(region, true);
}

Array &RamTileStorage::get_tile_impl(const UvTile &region, bool read_only)
{
  if (!read_only && this->overlaps_synced.load(std::memory_order_relaxed))
    this->overlaps_synced.store(false, std::memory_order_release);

  const int  idx = region.linear_index();
  const bool in_grid = (this->num_slots > 0 && region.key.tx >= 0 &&
                        region.key.ty >= 0 &&
                        region.key.tx < region.tile_grid.x &&
                        region.key.ty < region.tile_grid.y && idx >= 0 &&
                        static_cast<size_t>(idx) < this->num_slots);

  if (in_grid)
  {
    // lock-free fast path after first touch
    if (Array *p = this->tile_slots[idx].ptr.load(std::memory_order_acquire))
      return *p;

    auto new_arr = std::make_unique<Array>(region.shape);

    std::lock_guard<std::mutex> lock(this->mtx);
    if (Array *p = this->tile_slots[idx].ptr.load(std::memory_order_relaxed))
      return *p;

    Array *raw = new_arr.get();
    this->tile_slots[idx].owned = std::move(new_arr);
    this->tile_slots[idx].ptr.store(raw, std::memory_order_release);
    return *raw;
  }

  // fallback for tiles without static grid dimensions
  {
    std::lock_guard<std::mutex> lock(this->mtx);
    auto                        it = this->overflow_tiles.find(region.key);
    if (it != this->overflow_tiles.end()) return it->second;
  }

  Array tile(region.shape);

  std::lock_guard<std::mutex> lock(this->mtx);
  auto [inserted_it, _] = this->overflow_tiles.emplace(region.key,
                                                       std::move(tile));
  return inserted_it->second;
}

std::string RamTileStorage::info_string() const
{
  return "RAM";
}

size_t RamTileStorage::live_tile_count() const
{
  std::lock_guard<std::mutex> lock(this->mtx);
  size_t                      count = this->overflow_tiles.size();

  for (size_t i = 0; i < this->num_slots; ++i)
  {
    if (this->tile_slots[i].ptr.load(std::memory_order_relaxed)) ++count;
  }

  return count;
}

size_t RamTileStorage::live_memory_bytes() const
{
  std::lock_guard<std::mutex> lock(this->mtx);
  size_t                      bytes = 0;

  for (size_t i = 0; i < this->num_slots; ++i)
  {
    if (const Array *p = this->tile_slots[i].ptr.load(
            std::memory_order_relaxed))
      bytes += p->vector.capacity() * sizeof(float) + sizeof(Array);
  }

  for (const auto &[key, arr] : this->overflow_tiles)
  {
    bytes += arr.vector.capacity() * sizeof(float) + sizeof(Array) +
             sizeof(key);
  }

  return bytes;
}

size_t RamTileStorage::max_live_tiles() const
{
  return std::numeric_limits<size_t>::max();
}

void RamTileStorage::put_tile(const UvTile &region, Array &&tile)
{
  this->overlaps_synced.store(false, std::memory_order_release);

  const int  idx = region.linear_index();
  const bool in_grid = (this->num_slots > 0 && region.key.tx >= 0 &&
                        region.key.ty >= 0 &&
                        region.key.tx < region.tile_grid.x &&
                        region.key.ty < region.tile_grid.y && idx >= 0 &&
                        static_cast<size_t>(idx) < this->num_slots);

  if (in_grid)
  {
    if (Array *p = this->tile_slots[idx].ptr.load(std::memory_order_acquire))
    {
      *p = std::move(tile);
      return;
    }

    auto new_arr = std::make_unique<Array>(std::move(tile));

    std::lock_guard<std::mutex> lock(this->mtx);
    if (Array *p = this->tile_slots[idx].ptr.load(std::memory_order_relaxed))
    {
      *p = std::move(*new_arr);
      return;
    }

    Array *raw = new_arr.get();
    this->tile_slots[idx].owned = std::move(new_arr);
    this->tile_slots[idx].ptr.store(raw, std::memory_order_release);
    return;
  }

  std::lock_guard<std::mutex> lock(this->mtx);
  this->overflow_tiles.insert_or_assign(region.key, std::move(tile));
}

void RamTileStorage::release_tile(const UvTile & /* region */)
{
  // nothing for RAM
}

} // namespace hmap
