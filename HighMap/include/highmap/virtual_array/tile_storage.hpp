/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file tile_storage.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @copyright Copyright (c) 2025
 */
#pragma once
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <optional>

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"

#include <unordered_map>

namespace hmap
{

// =====================================
// Storage Modes
// =====================================

enum StorageMode : int
{
  VA_RAM = 0,
  VA_DISK_LRU_STREAM = 1,
  VA_DISK_LRU_FULL = 2
};

std::string to_string(StorageMode m);

struct TileKeyHash
{
  size_t operator()(const TileKey &k) const noexcept
  {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.tx)) << 32) |
                 static_cast<uint64_t>(static_cast<uint32_t>(k.ty));
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

// =====================================
// Abstract TileStorage
// =====================================

class TileStorage
{
public:
  virtual ~TileStorage() = default;

  virtual std::unique_ptr<TileStorage> clone() const = 0;

  /**
   * @brief Returns a storage of the same kind and mode holding no tile, for the
   * callers that overwrite every tile right after the copy.
   */
  virtual std::unique_ptr<TileStorage> clone_empty() const = 0;

  virtual Array      &get_tile(const UvTile &region) = 0;
  virtual std::string info_string() const = 0;
  virtual size_t      live_tile_count() const = 0;
  virtual size_t      live_memory_bytes() const = 0;
  virtual size_t      max_live_tiles() const = 0;
  virtual void        release_tile(const UvTile &region) = 0;
  virtual void        trim();

  // True when VirtualArray::sync_overlap_buffers would change nothing: the
  // overlapping cells of the tiles were written by from_array, which gives
  // every cell the value of its global index, or synchronized since. Every
  // get_tile clears it (its caller may write the tile). Set and read by the
  // VirtualArray outside of the tile loops, cleared under the lock of the
  // storage.
  bool overlaps_synced = false;
};

// =====================================
// RAM Storage
// =====================================

class RamTileStorage : public TileStorage
{
public:
  RamTileStorage() = default;
  RamTileStorage(const RamTileStorage &other);

  std::unique_ptr<TileStorage> clone() const override;
  std::unique_ptr<TileStorage> clone_empty() const override;

  Array      &get_tile(const UvTile &region) override;
  std::string info_string() const override;
  size_t      live_tile_count() const override;
  size_t      live_memory_bytes() const override;
  size_t      max_live_tiles() const override;
  void        release_tile(const UvTile &region) override;

private:
  mutable std::mutex                              mtx;
  std::unordered_map<TileKey, Array, TileKeyHash> tiles;
};

// =====================================
// Disk LRU Storage
// =====================================

struct LruTileEntry
{
  Array                        value;
  std::list<TileKey>::iterator lru_it;
  size_t                       pin_count = 0;
  bool                         dirty = true;
};

class DiskLruTileStorage : public TileStorage
{
public:
  explicit DiskLruTileStorage(
      StorageMode mode = StorageMode::VA_DISK_LRU_STREAM);
  ~DiskLruTileStorage() override;

  std::unique_ptr<TileStorage> clone() const override;
  std::unique_ptr<TileStorage> clone_empty() const override;

  Array      &get_tile(const UvTile &region) override;
  std::string info_string() const override;
  size_t      live_tile_count() const override;
  size_t      live_memory_bytes() const override;
  size_t      max_live_tiles() const override;
  void        release_tile(const UvTile &region) override;
  void        trim() override;

  StorageMode get_mode() const;

private:
  StorageMode mode;

  // Created by the first tile written to disk, empty until then: a storage
  // whose tiles all stay in memory never touches the file system.
  std::filesystem::path                                  root_dir;
  std::list<TileKey>                                     lru;
  std::unordered_map<TileKey, LruTileEntry, TileKeyHash> tiles;
  mutable std::mutex                                     mutex;

  void                  ensure_root_dir();
  std::filesystem::path tile_path(const TileKey &key) const;
  Array                 load_tile_from_disk(const UvTile &region);
  void save_tile_to_disk(const TileKey &key, const Array &tile);
  void evict_entry_no_mutex_lock(
      std::unordered_map<TileKey, LruTileEntry, TileKeyHash>::iterator it);
  void evict_all_unpinned_no_mutex_lock();
};

// =====================================
// Factory function
// =====================================

std::unique_ptr<TileStorage> make_storage(glm::ivec2  shape,
                                          glm::ivec2  tile_shape,
                                          StorageMode storage_mode);

} // namespace hmap
