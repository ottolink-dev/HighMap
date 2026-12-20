/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cstddef>
#include <future>
#include <limits>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/array/execution.hpp"
#include "highmap/range.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/vectors.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

void VirtualArray::inverse(const ComputeMode &cm)
{
  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);
  const bool        was_synced = this->storage &&
                          this->storage->overlaps_synced.load(
                              std::memory_order_acquire);
  const float hmax = this->max(cm_tiled);

  for_each_tile(
      {},
      {this},
      [hmax](const std::vector<const hmap::Array *> &,
             std::vector<hmap::Array *> &p_arrays_out,
             const UvTile &)
      {
        hmap::Array *pa_out = p_arrays_out[0];
        parallel_transform(pa_out->vector.begin(),
                           pa_out->vector.end(),
                           pa_out->vector.begin(),
                           [hmax](float x) { return hmax - x; });
      },
      cm_tiled);

  if (was_synced && this->storage) this->storage->overlaps_synced = true;
}

float VirtualArray::max(const ComputeMode &cm) const
{
  glm::ivec2 nt = this->get_max_tiles();

  if (nt.x * nt.y == 0) return 0.f;

  const ComputeMode  cm_tiled = tiled_compute_mode(*this, cm);
  std::vector<float> max_per_tile(nt.x * nt.y,
                                  std::numeric_limits<float>::lowest());

  auto lambda = [&max_per_tile](const Array &tile, const UvTile &region)
  {
    const glm::ivec4 &h = region.halo;
    const int         i0 = h.x;
    const int         i1 = region.shape.x - h.y;
    const int         j0 = h.z;
    const int         j1 = region.shape.y - h.w;
    float             local_max = std::numeric_limits<float>::lowest();

    for (int j = j0; j < j1; ++j)
    {
      const float *row = &tile(0, j);
      for (int i = i0; i < i1; ++i)
        local_max = std::max(local_max, row[i]);
    }

    max_per_tile[region.linear_index()] = local_max;
  };

  for_each_tile(*this, lambda, cm_tiled);

  return *std::max_element(max_per_tile.begin(), max_per_tile.end());
}

float VirtualArray::mean(const ComputeMode &cm) const
{
  if (this->empty()) return 0.f;

  const double n_cells = static_cast<double>(this->shape.x) *
                         static_cast<double>(this->shape.y);
  return static_cast<float>(static_cast<double>(this->sum(cm)) / n_cells);
}

float VirtualArray::min(const ComputeMode &cm) const
{
  glm::ivec2 nt = this->get_max_tiles();

  if (nt.x * nt.y == 0) return 0.f;

  const ComputeMode  cm_tiled = tiled_compute_mode(*this, cm);
  std::vector<float> min_per_tile(nt.x * nt.y,
                                  std::numeric_limits<float>::max());

  auto lambda = [&min_per_tile](const Array &tile, const UvTile &region)
  {
    const glm::ivec4 &h = region.halo;
    const int         i0 = h.x;
    const int         i1 = region.shape.x - h.y;
    const int         j0 = h.z;
    const int         j1 = region.shape.y - h.w;
    float             local_min = std::numeric_limits<float>::max();

    for (int j = j0; j < j1; ++j)
    {
      const float *row = &tile(0, j);
      for (int i = i0; i < i1; ++i)
        local_min = std::min(local_min, row[i]);
    }

    min_per_tile[region.linear_index()] = local_min;
  };

  for_each_tile(*this, lambda, cm_tiled);

  return *std::min_element(min_per_tile.begin(), min_per_tile.end());
}

glm::vec2 VirtualArray::range(const ComputeMode &cm) const
{
  glm::ivec2 nt = this->get_max_tiles();

  if (nt.x * nt.y == 0) return glm::vec2(0.f, 0.f);

  const ComputeMode  cm_tiled = tiled_compute_mode(*this, cm);
  std::vector<float> max_per_tile(nt.x * nt.y,
                                  std::numeric_limits<float>::lowest());
  std::vector<float> min_per_tile(nt.x * nt.y,
                                  std::numeric_limits<float>::max());

  auto lambda =
      [&max_per_tile, &min_per_tile](const Array &tile, const UvTile &region)
  {
    const glm::ivec4 &h = region.halo;
    const int         i0 = h.x;
    const int         i1 = region.shape.x - h.y;
    const int         j0 = h.z;
    const int         j1 = region.shape.y - h.w;
    float             local_min = std::numeric_limits<float>::max();
    float             local_max = std::numeric_limits<float>::lowest();

    for (int j = j0; j < j1; ++j)
    {
      const float *row = &tile(0, j);
      for (int i = i0; i < i1; ++i)
      {
        const float v = row[i];
        local_min = std::min(local_min, v);
        local_max = std::max(local_max, v);
      }
    }

    const int tile_idx = region.linear_index();
    max_per_tile[tile_idx] = local_max;
    min_per_tile[tile_idx] = local_min;
  };

  for_each_tile(*this, lambda, cm_tiled);

  float gmin = *std::min_element(min_per_tile.begin(), min_per_tile.end());
  float gmax = *std::max_element(max_per_tile.begin(), max_per_tile.end());

  return glm::vec2(gmin, gmax);
}

glm::vec2 VirtualArray::range_percentile(float              p_low,
                                         float              p_high,
                                         const ComputeMode &cm,
                                         size_t             bins) const
{
  glm::ivec2 nt = this->get_max_tiles();

  if (nt.x * nt.y == 0 || bins == 0) return glm::vec2(0.f, 0.f);

  p_low = std::clamp(p_low, 0.f, 1.f);
  p_high = std::clamp(p_high, 0.f, 1.f);

  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);

  // global range
  glm::vec2 range = this->range(cm_tiled);

  if (range.x == range.y) return range;

  const float scale = static_cast<float>(bins) / (range.y - range.x);
  const int   max_bin = static_cast<int>(bins) - 1;

  // global and per-tile histograms
  const bool                       direct_hist = (cm_tiled.mode ==
                            ForEachMode::VA_SEQUENTIAL);
  std::vector<size_t>              global_hist(bins, 0);
  std::vector<std::vector<size_t>> hist_per_tile;

  if (!direct_hist)
    hist_per_tile.assign(nt.x * nt.y, std::vector<size_t>(bins, 0));

  auto lambda = [&](const Array &tile, const UvTile &region)
  {
    auto &hist = direct_hist ? global_hist
                             : hist_per_tile[region.linear_index()];

    // sum over the inner cells only to avoid double count
    const glm::ivec4 &h = region.halo;

    for (int j = h.z; j < region.shape.y - h.w; ++j)
    {
      const float *row = &tile(0, j);
      for (int i = h.x; i < region.shape.x - h.y; ++i)
      {
        const float  t = (row[i] - range.x) * scale;
        const size_t idx = static_cast<size_t>(
            std::clamp(static_cast<int>(t), 0, max_bin));
        hist[idx]++;
      }
    }
  };

  for_each_tile(*this, lambda, cm_tiled);

  // reduce
  if (!direct_hist)
  {
    for (const auto &hist : hist_per_tile)
    {
      for (size_t i = 0; i < bins; ++i)
        global_hist[i] += hist[i];
    }
  }

  // percentile extraction
  size_t total = 0;
  for (size_t v : global_hist)
    total += v;

  size_t low_target = size_t(p_low * total);
  size_t high_target = size_t(p_high * total);

  size_t acc = 0;
  float  low = range.x;
  float  high = range.y;
  bool   low_found = false;

  for (size_t i = 0; i < bins; ++i)
  {
    acc += global_hist[i];

    if (!low_found && acc >= low_target)
    {
      low = range.x + (range.y - range.x) * (float(i) / float(bins));
      low_found = true;
    }

    if (acc >= high_target)
    {
      high = range.x + (range.y - range.x) * (float(i) / float(bins));
      break;
    }
  }

  return {low, high};
}

void VirtualArray::remap(float vmin, float vmax, const ComputeMode &cm)
{
  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);
  const bool        was_synced = this->storage &&
                          this->storage->overlaps_synced.load(
                              std::memory_order_acquire);

  // minimum and maximum in one pass over the tiles
  const glm::vec2 range = this->range(cm_tiled);
  const float     global_min = range.x;
  const float     global_max = range.y;

  // all values lie in [global_min, global_max]: clamp the result to
  // [vmin, vmax] to drop the last-ulp rounding overshoot (see hmap::remap)
  const float lo = std::min(vmin, vmax);
  const float hi = std::max(vmin, vmax);

  // hmap::remap then hmap::clamp, in one pass over a tile
  auto lambda =
      [vmin, vmax, global_min, global_max, lo, hi](Array &tile, const UvTile &)
  {
    if (global_min == global_max)
    {
      std::fill(tile.vector.begin(),
                tile.vector.end(),
                std::clamp(vmin, lo, hi));
      return;
    }

    const float scale = (vmax - vmin) / (global_max - global_min);

    parallel_transform(
        tile.vector.begin(),
        tile.vector.end(),
        tile.vector.begin(),
        [global_min, scale, vmin, lo, hi](float x)
        { return std::clamp((x - global_min) * scale + vmin, lo, hi); });
  };

  for_each_tile(*this, lambda, cm_tiled);

  if (was_synced && this->storage) this->storage->overlaps_synced = true;
}

void VirtualArray::remap(float              vmin,
                         float              vmax,
                         float              from_min,
                         float              from_max,
                         const ComputeMode &cm)
{
  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);
  const bool        was_synced = this->storage &&
                          this->storage->overlaps_synced.load(
                              std::memory_order_acquire);

  auto lambda = [vmin, vmax, from_min, from_max](Array &tile, const UvTile &)
  { hmap::remap(tile, vmin, vmax, from_min, from_max); };

  for_each_tile(*this, lambda, cm_tiled);

  if (was_synced && this->storage) this->storage->overlaps_synced = true;
}

float VirtualArray::sum(const ComputeMode &cm) const
{
  glm::ivec2 nt = this->get_max_tiles();

  if (nt.x * nt.y == 0) return 0.f;

  const ComputeMode   cm_tiled = tiled_compute_mode(*this, cm);
  std::vector<double> sum_per_tile(nt.x * nt.y, 0.0);

  auto lambda = [&sum_per_tile](const Array &tile, const UvTile &region)
  {
    // sum over the inner cells only to avoid double count
    const glm::ivec4 &h = region.halo;
    double            sum = 0.0;
    int               tile_idx = region.linear_index();

    for (int j = h.z; j < region.shape.y - h.w; ++j)
    {
      const float *row = &tile(0, j);
      for (int i = h.x; i < region.shape.x - h.y; ++i)
        sum += static_cast<double>(row[i]);
    }

    sum_per_tile[tile_idx] = sum;
  };

  for_each_tile(*this, lambda, cm_tiled);

  double total = 0.0;
  for (double v : sum_per_tile)
    total += v;

  return static_cast<float>(total);
}

std::vector<float> VirtualArray::unique_values(const ComputeMode &cm) const
{
  glm::ivec2 nt = this->get_max_tiles();

  if (nt.x * nt.y == 0) return {};

  const ComputeMode                cm_tiled = tiled_compute_mode(*this, cm);
  std::vector<std::vector<float>> unique_per_tile(nt.x * nt.y);

  auto lambda = [&unique_per_tile](const Array &tile, const UvTile &region)
  {
    const glm::ivec4 &h = region.halo;
    const int         i0 = h.x;
    const int         i1 = region.shape.x - h.y;
    const int         j0 = h.z;
    const int         j1 = region.shape.y - h.w;

    if (i1 <= i0 || j1 <= j0) return;

    std::vector<float> vals;
    vals.reserve(static_cast<size_t>(i1 - i0) * static_cast<size_t>(j1 - j0));

    for (int j = j0; j < j1; ++j)
    {
      const float *row = &tile(0, j);
      vals.insert(vals.end(), row + i0, row + i1);
    }

    vector_unique_values(vals);
    unique_per_tile[region.linear_index()] = std::move(vals);
  };

  for_each_tile(*this, lambda, cm_tiled);

  size_t total_count = 0;
  for (const auto &vec : unique_per_tile)
    total_count += vec.size();

  // flatten
  std::vector<float> unique_values;
  unique_values.reserve(total_count);
  for (const auto &vec : unique_per_tile)
    unique_values.insert(unique_values.end(), vec.begin(), vec.end());

  vector_unique_values(unique_values);
  return unique_values;
}

} // namespace hmap
