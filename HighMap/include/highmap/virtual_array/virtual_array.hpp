/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file virtual_array.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @copyright Copyright (c) 2025
 */
#pragma once
#include <future>
#include <map>
#include <optional>
#include <thread>

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/core.hpp"
#include "highmap/profiling.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/communicator.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

// =====================================
// Peripheric classes
// =====================================

enum ForEachMode : int
{
  VA_SEQUENTIAL,  // tile-by-tile, single thread
  VA_DISTRIBUTED, // tile-by-tile, multi-threaded
  VA_SINGLE_ARRAY // full array materialized at once
};

inline std::string to_string(ForEachMode m)
{
  switch (m)
  {
  case ForEachMode::VA_SEQUENTIAL: return "VA_SEQUENTIAL";
  case ForEachMode::VA_DISTRIBUTED: return "VA_DISTRIBUTED";
  case ForEachMode::VA_SINGLE_ARRAY: return "VA_SINGLE_ARRAY";
  }
  return "UNKNOWN";
}

inline const std::map<std::string, int> for_each_mode_as_string = {
    {"Distributed", ForEachMode::VA_DISTRIBUTED},
    {"Sequential", ForEachMode::VA_SEQUENTIAL},
    {"Single array", ForEachMode::VA_SINGLE_ARRAY}};

struct ComputeMode
{
  ForEachMode mode = ForEachMode::VA_SEQUENTIAL;
  bool        trim_storage = false;
  int         stride = 1;
};

// =====================================
// VirtualArray class
// =====================================

struct VirtualArray
{
  // --- Ctor...

  VirtualArray() = default;

  VirtualArray(glm::ivec2                   shape,
               glm::ivec2                   tile_shape,
               int                          halo,
               std::unique_ptr<TileStorage> storage);

  VirtualArray(glm::ivec2  shape,
               glm::ivec2  tile_shape,
               int         halo,
               StorageMode storage_mode = StorageMode::VA_RAM);

  // --- Duplicate

  std::unique_ptr<VirtualArray> clone(const ComputeMode &cm,
                                      bool deep_copy = false) const;
  void                          copy_from(const VirtualArray &src,
                                          const ComputeMode  &cm,
                                          bool                copy_src_data = true);

  // --- Access individual cells (slower)

  float       get(int global_i, int global_j) const;
  float       get_bilinear(float x, float y) const;
  float       get_nearest(float x, float y) const;
  void        set(int global_i, int global_j, float v);
  glm::ivec2  get_max_tiles() const;
  int         get_ntiles() const;
  std::string info_string(const ComputeMode &cm, int indent = 0) const;

  void  fill(float value, const ComputeMode &cm);
  void  from_array(const Array &array, const ComputeMode &cm);
  void  from_array_bilinear(const Array &array, const ComputeMode &cm);
  void  from_array_bicubic(const Array &array, const ComputeMode &cm);
  Array to_array(const glm::ivec2 &array_shape, const ComputeMode &cm) const;
  Array to_array(const ComputeMode &cm) const;
  Array to_array_dbg() const;

  // box filter, keeps the mean (see Array::resample_to_shape_mean)
  Array to_array_mean(const glm::ivec2  &array_shape,
                      const ComputeMode &cm) const;

  // --- Processing methods

  float max(const ComputeMode &cm) const;
  float mean(const ComputeMode &cm) const;
  float min(const ComputeMode &cm) const;
  float sum(const ComputeMode &cm) const;

  glm::vec2 range(const ComputeMode &cm) const;
  glm::vec2 range_percentile(float              p_low,
                             float              p_high,
                             const ComputeMode &cm,
                             size_t             bins = 1024) const;

  void inverse(const ComputeMode &cm);
  void remap(float vmin, float vmax, const ComputeMode &cm);
  void remap(float              vmin,
             float              vmax,
             float              from_min,
             float              from_max,
             const ComputeMode &cm);

  std::vector<float> unique_values(const ComputeMode &cm) const;

  void sync_overlap_buffers(SyncOperation op = SyncOperation::SmoothBlend);

  // Find which tile covers a given index
  glm::vec2  tile_region_global_position(const UvTile &region) const;
  glm::ivec2 tile_region_global_indices(const UvTile &region) const;
  UvTile     tile_region_from_global_index(int global_i, int global_j) const;
  UvTile     tile_region_from_tile_coords(int tile_x, int tile_y) const;
  glm::ivec2 local_indices(const UvTile &region,
                           int           global_i,
                           int           global_j) const;

  void   trim_storage() const;
  size_t live_tile_count() const;
  size_t live_memory_bytes() const;

  bool empty() const;

  // --- Members

  glm::ivec2                   shape = {0, 0};
  glm::ivec2                   tile_shape = {0, 0};
  int                          halo = 0;
  std::unique_ptr<TileStorage> storage;
};

// actual implementation
#include "highmap/virtual_array/virtual_array.inl"

// functions
inline ComputeMode tiled_compute_mode(const VirtualArray &va,
                                      const ComputeMode  &cm)
{
  if (cm.mode != ForEachMode::VA_SINGLE_ARRAY) return cm;

  ComputeMode  out = cm;
  const size_t n_tiles = static_cast<size_t>(va.get_ntiles());
  const bool   low_mem = va.storage && va.storage->max_live_tiles() < n_tiles;
  out.mode = low_mem ? ForEachMode::VA_SEQUENTIAL : ForEachMode::VA_DISTRIBUTED;
  out.stride = 1;
  return out;
}

void copy_data(const VirtualArray &src,
               VirtualArray       &dst,
               const ComputeMode  &cm);

void sum_per_tile(const VirtualArray &va,
                  std::vector<float> &tile_sums,
                  float              *p_total_inner_sum = nullptr,
                  const VirtualArray *p_exclusion_mask = nullptr,
                  float               exclusion_threshold = 0.f,
                  const ComputeMode  &cm = {});

// unpack vectors helper
template <std::size_t N, typename T, std::size_t... Is>
auto unpack_impl(const std::vector<T *> &v, std::index_sequence<Is...>)
{
  assert(v.size() >= N);
  return std::make_tuple(v[Is]...);
}

template <std::size_t N, typename T> auto unpack(const std::vector<T *> &v)
{
  return unpack_impl<N>(v, std::make_index_sequence<N>{});
}

} // namespace hmap
