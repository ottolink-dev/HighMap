/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/string_utils.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

DiskLruTileStorage::DiskLruTileStorage(StorageMode mode) : mode(mode)
{
  // the temporary directory is created by the first tile written to disk
}

DiskLruTileStorage::~DiskLruTileStorage()
{
  if (this->root_dir.empty()) return;

  std::error_code ec;
  std::filesystem::remove_all(this->root_dir, ec);
}

std::unique_ptr<TileStorage> DiskLruTileStorage::clone() const
{
  auto new_storage = std::make_unique<DiskLruTileStorage>(this->mode);

  std::filesystem::path                  src_root;
  std::vector<std::pair<TileKey, Array>> to_flush;

  {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->io_cv.wait(lock, [&]() { return this->io_in_flight.empty(); });

    new_storage->overlaps_synced.store(
        this->overlaps_synced.load(std::memory_order_acquire),
        std::memory_order_release);

    if (this->mode == StorageMode::VA_DISK_LRU_STREAM)
    {
      // flush unpinned dirty tiles outside the lock
      for (auto it = this->tiles.begin(); it != this->tiles.end();)
      {
        if (it->second.pin_count == 0)
        {
          if (it->second.dirty)
          {
            const_cast<DiskLruTileStorage *>(this)->ensure_root_dir();
            to_flush.emplace_back(it->first, std::move(it->second.value));
          }
          it = const_cast<DiskLruTileStorage *>(this)->tiles.erase(it);
        }
        else
        {
          ++it;
        }
      }

      for (const auto &[key, _] : to_flush)
        const_cast<DiskLruTileStorage *>(this)->io_in_flight.insert(key);

      src_root = this->root_dir;
    }
    else
    {
      // VA_DISK_LRU_FULL: copy all live RAM tiles (pinned or unpinned)
      std::vector<std::pair<const Array *, Array *>> copies;
      copies.reserve(this->tiles.size());

      for (const auto &[key, entry] : this->tiles)
      {
        auto [it,
              _] = new_storage->tiles.emplace(key,
                                              LruTileEntry{Array(), 0, true});
        copies.emplace_back(&entry.value, &it->second.value);
      }

      const int ncopies = static_cast<int>(copies.size());

#pragma omp parallel for if (!in_concurrent_tile_worker() && ncopies > 1)
      for (int k = 0; k < ncopies; ++k)
        *copies[k].second = *copies[k].first;

      new_storage->on_disk_tiles = this->on_disk_tiles;
      src_root = this->root_dir;
    }
  }

  if (!to_flush.empty())
  {
    std::mutex         exc_mtx;
    std::exception_ptr first_exc = nullptr;
    const int          nflush = static_cast<int>(to_flush.size());

#pragma omp parallel for if (!in_concurrent_tile_worker() && nflush > 1)
    for (int k = 0; k < nflush; ++k)
    {
      try
      {
        this->save_tile_to_disk_path(this->tile_path(to_flush[k].first),
                                     to_flush[k].second);
      }
      catch (...)
      {
        std::lock_guard<std::mutex> lock(exc_mtx);
        if (!first_exc) first_exc = std::current_exception();
      }
    }

    {
      std::lock_guard<std::mutex> lock(this->mutex);
      for (auto &[key, arr] : to_flush)
      {
        const_cast<DiskLruTileStorage *>(this)->io_in_flight.erase(key);
        if (!first_exc)
        {
          const_cast<DiskLruTileStorage *>(this)->on_disk_tiles.insert(key);
        }
        else
        {
          const_cast<DiskLruTileStorage *>(this)->tiles.insert_or_assign(
              key,
              LruTileEntry{std::move(arr), 0, true});
        }
      }
      new_storage->on_disk_tiles = this->on_disk_tiles;
    }

    const_cast<DiskLruTileStorage *>(this)->io_cv.notify_all();

    if (first_exc) std::rethrow_exception(first_exc);
  }
  else if (this->mode == StorageMode::VA_DISK_LRU_STREAM)
  {
    std::lock_guard<std::mutex> lock(this->mutex);
    new_storage->on_disk_tiles = this->on_disk_tiles;
    src_root = this->root_dir;
  }

  if (!src_root.empty())
  {
    new_storage->ensure_root_dir();

    std::error_code ec;
    std::filesystem::copy(src_root,
                          new_storage->root_dir,
                          std::filesystem::copy_options::recursive |
                              std::filesystem::copy_options::overwrite_existing,
                          ec);
    if (ec)
    {
      throw std::runtime_error("DiskLRU: failed to copy tile directory: " +
                               ec.message());
    }
  }

  return new_storage;
}

std::unique_ptr<TileStorage> DiskLruTileStorage::clone_empty() const
{
  return std::make_unique<DiskLruTileStorage>(this->mode);
}

void DiskLruTileStorage::ensure_root_dir()
{
  if (this->root_dir.empty()) this->root_dir = make_unique_temp_dir("va_disk");
}

StorageMode DiskLruTileStorage::get_mode() const
{
  return this->mode;
}

Array &DiskLruTileStorage::get_tile(const UvTile &region)
{
  return this->get_tile_impl(region, false);
}

const Array &DiskLruTileStorage::get_tile_readonly(const UvTile &region)
{
  return this->get_tile_impl(region, true);
}

Array &DiskLruTileStorage::get_tile_impl(const UvTile &region, bool read_only)
{
  const TileKey &key = region.key;

  std::unique_lock<std::mutex> lock(this->mutex);
  this->io_cv.wait(lock, [&]() { return !this->io_in_flight.contains(key); });

  if (!read_only) this->overlaps_synced.store(false, std::memory_order_release);

  // 1. RAM hit
  auto it = this->tiles.find(key);
  if (it != this->tiles.end())
  {
    it->second.pin_count++;
    if (!read_only) it->second.dirty = true;
    return it->second.value;
  }

  // 2. Disk hit: load outside the mutex
  if (this->on_disk_tiles.contains(key))
  {
    this->io_in_flight.insert(key);
    const std::filesystem::path path = this->tile_path(key);
    lock.unlock();

    Array tile;
    try
    {
      tile = this->load_tile_from_disk_path(path, region.shape);
    }
    catch (...)
    {
      lock.lock();
      this->io_in_flight.erase(key);
      this->io_cv.notify_all();
      throw;
    }

    lock.lock();
    this->io_in_flight.erase(key);
    auto [inserted_it, _] = this->tiles.emplace(
        key,
        LruTileEntry{std::move(tile), 1, !read_only});
    this->io_cv.notify_all();
    return inserted_it->second.value;
  }

  // 3. New tile allocation outside the mutex
  this->io_in_flight.insert(key);
  lock.unlock();

  Array tile(region.shape);

  lock.lock();
  this->io_in_flight.erase(key);
  auto [inserted_it,
        _] = this->tiles.emplace(key,
                                 LruTileEntry{std::move(tile), 1, !read_only});
  this->io_cv.notify_all();
  return inserted_it->second.value;
}

std::string DiskLruTileStorage::info_string() const
{
  return (this->mode == StorageMode::VA_DISK_LRU_STREAM) ? "DiskLRU (Stream)"
                                                         : "DiskLRU (Full)";
}

size_t DiskLruTileStorage::live_memory_bytes() const
{
  std::lock_guard<std::mutex> lock(this->mutex);
  size_t                      bytes = 0;

  for (const auto &[key, entry] : this->tiles)
  {
    bytes += entry.value.vector.capacity() * sizeof(float) +
             sizeof(LruTileEntry) + sizeof(key);
  }

  return bytes;
}

size_t DiskLruTileStorage::live_tile_count() const
{
  std::lock_guard<std::mutex> lock(this->mutex);
  return this->tiles.size();
}

Array DiskLruTileStorage::load_tile_from_disk_path(
    const std::filesystem::path &path,
    const glm::ivec2            &shape) const
{
  Array tile(shape);

  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("DiskLRU: cannot open tile for reading");

  const std::streamsize expected_bytes = static_cast<std::streamsize>(
      static_cast<size_t>(tile.size()) * sizeof(float));
  in.read(reinterpret_cast<char *>(tile.vector.data()), expected_bytes);
  if (in.gcount() != expected_bytes)
  {
    throw std::runtime_error("DiskLRU: incomplete tile read from disk");
  }

  return tile;
}

size_t DiskLruTileStorage::max_live_tiles() const
{
  return (this->mode == StorageMode::VA_DISK_LRU_STREAM)
             ? 0
             : std::numeric_limits<size_t>::max();
}

void DiskLruTileStorage::put_tile(const UvTile &region, Array &&tile)
{
  const TileKey &key = region.key;

  std::unique_lock<std::mutex> lock(this->mutex);
  this->io_cv.wait(lock, [&]() { return !this->io_in_flight.contains(key); });

  this->overlaps_synced.store(false, std::memory_order_release);

  if (this->mode == StorageMode::VA_DISK_LRU_FULL)
  {
    auto it = this->tiles.find(key);
    if (it != this->tiles.end())
    {
      it->second.value = std::move(tile);
      it->second.dirty = true;
    }
    else
    {
      this->tiles.emplace(key, LruTileEntry{std::move(tile), 0, true});
    }
    return;
  }

  // VA_DISK_LRU_STREAM: if currently pinned, update in RAM
  auto it = this->tiles.find(key);
  if (it != this->tiles.end() && it->second.pin_count > 0)
  {
    it->second.value = std::move(tile);
    it->second.dirty = true;
    return;
  }

  // Not pinned: drop any stale RAM entry and write directly outside the lock
  if (it != this->tiles.end()) this->tiles.erase(it);

  this->ensure_root_dir();
  const std::filesystem::path path = this->tile_path(key);
  this->io_in_flight.insert(key);
  lock.unlock();

  try
  {
    this->save_tile_to_disk_path(path, tile);
  }
  catch (...)
  {
    lock.lock();
    this->io_in_flight.erase(key);
    this->tiles.insert_or_assign(key, LruTileEntry{std::move(tile), 0, true});
    this->io_cv.notify_all();
    throw;
  }

  lock.lock();
  this->on_disk_tiles.insert(key);
  this->io_in_flight.erase(key);
  this->io_cv.notify_all();
}

void DiskLruTileStorage::release_tile(const UvTile &region)
{
  const TileKey &key = region.key;

  std::unique_lock<std::mutex> lock(this->mutex);
  auto                         it = this->tiles.find(key);
  if (it == this->tiles.end()) return;

  if (it->second.pin_count > 0) it->second.pin_count--;

  if (this->mode != StorageMode::VA_DISK_LRU_STREAM ||
      it->second.pin_count != 0)
  {
    return;
  }

  // Read-only or clean tile: drop without writing to disk
  if (!it->second.dirty)
  {
    this->tiles.erase(it);
    return;
  }

  // Wait if another thread has I/O in flight for this key
  if (this->io_in_flight.contains(key))
  {
    this->io_cv.wait(lock, [&]() { return !this->io_in_flight.contains(key); });
    it = this->tiles.find(key);
    if (it == this->tiles.end() || it->second.pin_count > 0 ||
        !it->second.dirty)
      return;
  }

  this->ensure_root_dir();
  const std::filesystem::path path = this->tile_path(key);
  Array                       to_save = std::move(it->second.value);
  this->tiles.erase(it);
  this->io_in_flight.insert(key);
  lock.unlock();

  try
  {
    this->save_tile_to_disk_path(path, to_save);
  }
  catch (...)
  {
    lock.lock();
    this->io_in_flight.erase(key);
    this->tiles.insert_or_assign(key,
                                 LruTileEntry{std::move(to_save), 0, true});
    this->io_cv.notify_all();
    throw;
  }

  lock.lock();
  this->on_disk_tiles.insert(key);
  this->io_in_flight.erase(key);
  this->io_cv.notify_all();
}

void DiskLruTileStorage::save_tile_to_disk_path(
    const std::filesystem::path &path,
    const Array                 &tile) const
{
  auto tmp_path = path;
  tmp_path += ".tmp";

  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("DiskLRU: cannot write tile to temp file");

    const std::streamsize expected_bytes = static_cast<std::streamsize>(
        static_cast<size_t>(tile.size()) * sizeof(float));
    out.write(reinterpret_cast<const char *>(tile.vector.data()),
              expected_bytes);
    out.flush();
    if (!out.good())
    {
      throw std::runtime_error("DiskLRU: failed to flush tile to disk");
    }
  }

  std::error_code ec;
  std::filesystem::rename(tmp_path, path, ec);
  if (ec)
  {
    std::filesystem::remove(tmp_path, ec);
    throw std::runtime_error("DiskLRU: cannot rename temp tile to destination");
  }
}

std::filesystem::path DiskLruTileStorage::tile_path(const TileKey &key) const
{
  return this->root_dir / ("tile_" + std::to_string(key.tx) + "_" +
                           std::to_string(key.ty) + ".bin");
}

void DiskLruTileStorage::trim()
{
  std::vector<std::pair<TileKey, Array>> to_save;
  std::filesystem::path                  dir_snapshot;

  {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->io_cv.wait(lock, [&]() { return this->io_in_flight.empty(); });

    for (auto it = this->tiles.begin(); it != this->tiles.end();)
    {
      if (it->second.pin_count == 0)
      {
        if (it->second.dirty)
        {
          this->ensure_root_dir();
          to_save.emplace_back(it->first, std::move(it->second.value));
          this->io_in_flight.insert(it->first);
        }
        it = this->tiles.erase(it);
      }
      else
      {
        ++it;
      }
    }

    dir_snapshot = this->root_dir;
  }

  if (to_save.empty()) return;

  std::mutex         exc_mtx;
  std::exception_ptr first_exc = nullptr;
  const int          nsave = static_cast<int>(to_save.size());

#pragma omp parallel for if (!in_concurrent_tile_worker() && nsave > 1)
  for (int k = 0; k < nsave; ++k)
  {
    try
    {
      const std::filesystem::path path = dir_snapshot /
                                         ("tile_" +
                                          std::to_string(to_save[k].first.tx) +
                                          "_" +
                                          std::to_string(to_save[k].first.ty) +
                                          ".bin");
      this->save_tile_to_disk_path(path, to_save[k].second);
    }
    catch (...)
    {
      std::lock_guard<std::mutex> lock(exc_mtx);
      if (!first_exc) first_exc = std::current_exception();
    }
  }

  {
    std::lock_guard<std::mutex> lock(this->mutex);
    for (auto &[key, arr] : to_save)
    {
      this->io_in_flight.erase(key);
      if (!first_exc)
      {
        this->on_disk_tiles.insert(key);
      }
      else
      {
        this->tiles.insert_or_assign(key,
                                     LruTileEntry{std::move(arr), 0, true});
      }
    }
  }

  this->io_cv.notify_all();

  if (first_exc) std::rethrow_exception(first_exc);
}

} // namespace hmap
