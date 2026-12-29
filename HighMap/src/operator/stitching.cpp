/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/operator/stitching.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

namespace
{

struct SeamMetrics
{
  float rmse = 0.f;
  float max_err = 0.f;
  float local_grad = 0.f;
  float strip_std = 0.f;
};

struct TileLayout
{
  glm::ivec2                 grid_shape = {0, 0};
  glm::ivec2                 overlap = {0, 0};
  glm::ivec2                 global_shape = {0, 0};
  std::vector<int>           col_widths;
  std::vector<int>           row_heights;
  std::vector<int>           col_origins;
  std::vector<int>           row_origins;
  std::vector<const Array *> tile_grid;

  bool is_valid() const
  {
    return global_shape.x > 0 && global_shape.y > 0 && grid_shape.x > 0 &&
           grid_shape.y > 0;
  }
};

// --- Evaluate candidate horizontal overlap k between tile A (left) and B
// (right)

SeamMetrics eval_x_seam(const Array &a, const Array &b, int k)
{
  const int wa = a.shape.x;
  const int ny = a.shape.y;

  double sum_sq = 0.0;
  double sum_val = 0.0;
  double sum_val_sq = 0.0;
  float  max_err = 0.f;

  for (int q = 0; q < ny; ++q)
  {
    for (int p = 0; p < k; ++p)
    {
      const float va = a(wa - k + p, q);
      const float vb = b(p, q);
      const float diff = std::abs(va - vb);

      sum_sq += static_cast<double>(diff) * static_cast<double>(diff);
      max_err = std::max(max_err, diff);

      sum_val += static_cast<double>(va);
      sum_val_sq += static_cast<double>(va) * static_cast<double>(va);
    }
  }

  const double n = static_cast<double>(k) * static_cast<double>(ny);
  const double mean = sum_val / n;
  const double var = std::max(0.0, sum_val_sq / n - mean * mean);

  // interior 1-pixel step gradient near the seam
  double grad_sq = 0.0;
  int    grad_count = 0;

  if (wa >= 2)
  {
    for (int q = 0; q < ny; ++q)
    {
      const double d = static_cast<double>(a(wa - 1, q) - a(wa - 2, q));
      grad_sq += d * d;
      ++grad_count;
    }
  }

  if (b.shape.x >= 2)
  {
    for (int q = 0; q < ny; ++q)
    {
      const double d = static_cast<double>(b(1, q) - b(0, q));
      grad_sq += d * d;
      ++grad_count;
    }
  }

  SeamMetrics m;
  m.rmse = static_cast<float>(std::sqrt(sum_sq / n));
  m.max_err = max_err;
  m.strip_std = static_cast<float>(std::sqrt(var));
  m.local_grad = grad_count > 0
                     ? static_cast<float>(std::sqrt(grad_sq / grad_count))
                     : 0.f;
  return m;
}

// --- Evaluate candidate vertical overlap k between tile A (bottom) and B (top)

SeamMetrics eval_y_seam(const Array &a, const Array &b, int k)
{
  const int ha = a.shape.y;
  const int nx = a.shape.x;

  double sum_sq = 0.0;
  double sum_val = 0.0;
  double sum_val_sq = 0.0;
  float  max_err = 0.f;

  for (int q = 0; q < k; ++q)
  {
    for (int p = 0; p < nx; ++p)
    {
      const float va = a(p, ha - k + q);
      const float vb = b(p, q);
      const float diff = std::abs(va - vb);

      sum_sq += static_cast<double>(diff) * static_cast<double>(diff);
      max_err = std::max(max_err, diff);

      sum_val += static_cast<double>(va);
      sum_val_sq += static_cast<double>(va) * static_cast<double>(va);
    }
  }

  const double n = static_cast<double>(k) * static_cast<double>(nx);
  const double mean = sum_val / n;
  const double var = std::max(0.0, sum_val_sq / n - mean * mean);

  double grad_sq = 0.0;
  int    grad_count = 0;

  if (ha >= 2)
  {
    for (int p = 0; p < nx; ++p)
    {
      const double d = static_cast<double>(a(p, ha - 1) - a(p, ha - 2));
      grad_sq += d * d;
      ++grad_count;
    }
  }

  if (b.shape.y >= 2)
  {
    for (int p = 0; p < nx; ++p)
    {
      const double d = static_cast<double>(b(p, 1) - b(p, 0));
      grad_sq += d * d;
      ++grad_count;
    }
  }

  SeamMetrics m;
  m.rmse = static_cast<float>(std::sqrt(sum_sq / n));
  m.max_err = max_err;
  m.strip_std = static_cast<float>(std::sqrt(var));
  m.local_grad = grad_count > 0
                     ? static_cast<float>(std::sqrt(grad_sq / grad_count))
                     : 0.f;
  return m;
}

// --- Detect uniform overlap along one axis (x or y)

bool detect_uniform_axis_overlap(
    const std::vector<std::pair<const Array *, const Array *>> &seams,
    int                                                         k_max,
    float                                                       global_range,
    float       overlap_tolerance,
    const char *axis_name,
    bool        is_x_axis,
    int        &out_overlap)
{
  out_overlap = 0;

  if (seams.empty() || k_max <= 0) return true;
  if (global_range <= 1e-12f) return true;

  const float abs_tol = overlap_tolerance * global_range;
  const float max_err_tol = std::max(5.f * abs_tol, 1e-4f * global_range);
  const float flat_eps = 1e-6f * global_range;

  std::vector<bool>   valid_all(static_cast<size_t>(k_max + 1), true);
  std::vector<double> total_sq_err(static_cast<size_t>(k_max + 1), 0.0);
  valid_all[0] = false;

  bool any_seam_matched_positive = false;
  int  informative_seams = 0;

  for (const auto &seam : seams)
  {
    const Array &a = *seam.first;
    const Array &b = *seam.second;

    bool seam_is_informative = false;
    bool seam_matched_any = false;

    for (int k = 1; k <= k_max; ++k)
    {
      const SeamMetrics m = is_x_axis ? eval_x_seam(a, b, k)
                                      : eval_y_seam(a, b, k);

      const bool informative = (m.local_grad > flat_eps) ||
                               (m.strip_std > flat_eps);

      if (informative) seam_is_informative = true;

      bool matches = (m.rmse <= abs_tol) && (m.max_err <= max_err_tol);

      // distinguish true overlap from adjacent non-overlapping terrain
      if (matches && informative)
      {
        const float ref_scale = std::max(m.local_grad, m.strip_std);
        if (m.rmse > 0.25f * ref_scale) matches = false;
      }

      if (!matches)
      {
        valid_all[static_cast<size_t>(k)] = false;
      }
      else
      {
        total_sq_err[static_cast<size_t>(k)] += static_cast<double>(m.rmse) *
                                                static_cast<double>(m.rmse);

        if (informative) seam_matched_any = true;
      }
    }

    if (seam_is_informative)
    {
      ++informative_seams;
      if (seam_matched_any) any_seam_matched_positive = true;
    }
  }

  if (informative_seams == 0)
  {
    out_overlap = 0;
    return true;
  }

  int    best_k = 0;
  double best_err = std::numeric_limits<double>::max();

  for (int k = 1; k <= k_max; ++k)
  {
    if (!valid_all[static_cast<size_t>(k)]) continue;

    const double err = total_sq_err[static_cast<size_t>(k)];
    if (err < best_err)
    {
      best_err = err;
      best_k = k;
    }
  }

  if (best_k > 0)
  {
    out_overlap = best_k;
    return true;
  }

  if (any_seam_matched_positive)
  {
    hmap::log::error(
        "stitch_tiles: conflicting non-uniform {} overlap detected across "
        "seams",
        axis_name);
    return false;
  }

  out_overlap = 0;
  return true;
}

// --- Validate input tiles and detect uniform layout and overlap

TileLayout detect_tile_layout(const std::vector<TileInput> &tiles,
                              bool  reverse_tile_y_indexing,
                              float overlap_tolerance,
                              float max_overlap_ratio)
{
  TileLayout layout;

  if (tiles.empty())
  {
    hmap::log::error("stitch_tiles: input tile list is empty");
    return layout;
  }

  if (overlap_tolerance < 0.f || max_overlap_ratio <= 0.f ||
      max_overlap_ratio > 1.f)
  {
    hmap::log::error("stitch_tiles: invalid parameters (overlap_tolerance={}, "
                     "max_overlap_ratio={})",
                     overlap_tolerance,
                     max_overlap_ratio);
    return layout;
  }

  // --- Validate tiles and find grid bounds

  int   min_tx = std::numeric_limits<int>::max();
  int   max_tx = std::numeric_limits<int>::min();
  int   min_ty = std::numeric_limits<int>::max();
  int   max_ty = std::numeric_limits<int>::min();
  float global_min = std::numeric_limits<float>::max();
  float global_max = std::numeric_limits<float>::lowest();

  for (size_t idx = 0; idx < tiles.size(); ++idx)
  {
    const TileInput &t = tiles[idx];

    if (!t.p_array || !validate_non_empty(*t.p_array))
    {
      hmap::log::error("stitch_tiles: tile {} at ({}, {}) is null or empty",
                       idx,
                       t.key.tx,
                       t.key.ty);
      return layout;
    }

    min_tx = std::min(min_tx, t.key.tx);
    max_tx = std::max(max_tx, t.key.tx);
    min_ty = std::min(min_ty, t.key.ty);
    max_ty = std::max(max_ty, t.key.ty);

    const glm::vec2 r = t.p_array->range();
    global_min = std::min(global_min, r.x);
    global_max = std::max(global_max, r.y);
  }

  const int grid_nx = max_tx - min_tx + 1;
  const int grid_ny = max_ty - min_ty + 1;

  if (static_cast<size_t>(grid_nx) * static_cast<size_t>(grid_ny) !=
      tiles.size())
  {
    hmap::log::error("stitch_tiles: expected {} tiles for {}x{} grid, got {}",
                     grid_nx * grid_ny,
                     grid_nx,
                     grid_ny,
                     tiles.size());
    return layout;
  }

  // --- Populate normalized tile grid and check duplicates / completeness

  std::vector<const Array *> grid(static_cast<size_t>(grid_nx) *
                                      static_cast<size_t>(grid_ny),
                                  nullptr);

  for (const TileInput &t : tiles)
  {
    const int nx_idx = t.key.tx - min_tx;
    int       ny_idx = t.key.ty - min_ty;

    if (reverse_tile_y_indexing) ny_idx = grid_ny - 1 - ny_idx;

    const size_t flat_idx = static_cast<size_t>(ny_idx) *
                                static_cast<size_t>(grid_nx) +
                            static_cast<size_t>(nx_idx);

    if (grid[flat_idx] != nullptr)
    {
      hmap::log::error("stitch_tiles: duplicate tile coordinate ({}, {})",
                       t.key.tx,
                       t.key.ty);
      return layout;
    }

    grid[flat_idx] = t.p_array;
  }

  for (size_t i = 0; i < grid.size(); ++i)
  {
    if (grid[i] == nullptr)
    {
      hmap::log::error("stitch_tiles: missing tile in bounding grid ({}x{})",
                       grid_nx,
                       grid_ny);
      return layout;
    }
  }

  // --- Validate column widths and row heights

  std::vector<int> col_widths(static_cast<size_t>(grid_nx), 0);
  std::vector<int> row_heights(static_cast<size_t>(grid_ny), 0);

  for (int ty = 0; ty < grid_ny; ++ty)
  {
    for (int tx = 0; tx < grid_nx; ++tx)
    {
      const Array &arr = *grid[static_cast<size_t>(ty) * grid_nx + tx];

      if (col_widths[static_cast<size_t>(tx)] == 0)
      {
        col_widths[static_cast<size_t>(tx)] = arr.shape.x;
      }
      else if (col_widths[static_cast<size_t>(tx)] != arr.shape.x)
      {
        hmap::log::error(
            "stitch_tiles: inconsistent tile width in column {} (expected {}, "
            "got {})",
            tx + min_tx,
            col_widths[static_cast<size_t>(tx)],
            arr.shape.x);
        return layout;
      }

      if (row_heights[static_cast<size_t>(ty)] == 0)
      {
        row_heights[static_cast<size_t>(ty)] = arr.shape.y;
      }
      else if (row_heights[static_cast<size_t>(ty)] != arr.shape.y)
      {
        hmap::log::error(
            "stitch_tiles: inconsistent tile height in row {} (expected {}, "
            "got {})",
            ty + min_ty,
            row_heights[static_cast<size_t>(ty)],
            arr.shape.y);
        return layout;
      }
    }
  }

  // --- Detect uniform horizontal and vertical overlaps

  const float global_range = global_max - global_min;

  int ox = 0;
  if (grid_nx > 1)
  {
    const int min_w = *std::min_element(col_widths.begin(), col_widths.end());
    int       k_max_x = min_w >= 2
                            ? std::min(min_w - 1,
                                 std::max(1,
                                          static_cast<int>(std::floor(
                                              max_overlap_ratio *
                                              static_cast<float>(min_w)))))
                            : 0;

    if (grid_nx >= 3)
    {
      int min_interior_w = col_widths[1];
      for (int tx = 1; tx < grid_nx - 1; ++tx)
        min_interior_w = std::min(min_interior_w, col_widths[tx]);

      k_max_x = std::min(k_max_x, min_interior_w / 2);
    }

    std::vector<std::pair<const Array *, const Array *>> x_seams;
    x_seams.reserve(static_cast<size_t>(grid_nx - 1) * grid_ny);

    for (int ty = 0; ty < grid_ny; ++ty)
    {
      for (int tx = 0; tx < grid_nx - 1; ++tx)
      {
        const Array *a = grid[static_cast<size_t>(ty) * grid_nx + tx];
        const Array *b = grid[static_cast<size_t>(ty) * grid_nx + tx + 1];
        x_seams.emplace_back(a, b);
      }
    }

    if (!detect_uniform_axis_overlap(x_seams,
                                     k_max_x,
                                     global_range,
                                     overlap_tolerance,
                                     "horizontal",
                                     true,
                                     ox))
    {
      return layout;
    }
  }

  int oy = 0;
  if (grid_ny > 1)
  {
    const int min_h = *std::min_element(row_heights.begin(), row_heights.end());
    int       k_max_y = min_h >= 2
                            ? std::min(min_h - 1,
                                 std::max(1,
                                          static_cast<int>(std::floor(
                                              max_overlap_ratio *
                                              static_cast<float>(min_h)))))
                            : 0;

    if (grid_ny >= 3)
    {
      int min_interior_h = row_heights[1];
      for (int ty = 1; ty < grid_ny - 1; ++ty)
        min_interior_h = std::min(min_interior_h, row_heights[ty]);

      k_max_y = std::min(k_max_y, min_interior_h / 2);
    }

    std::vector<std::pair<const Array *, const Array *>> y_seams;
    y_seams.reserve(static_cast<size_t>(grid_nx) * (grid_ny - 1));

    for (int ty = 0; ty < grid_ny - 1; ++ty)
    {
      for (int tx = 0; tx < grid_nx; ++tx)
      {
        const Array *a = grid[static_cast<size_t>(ty) * grid_nx + tx];
        const Array *b = grid[static_cast<size_t>(ty + 1) * grid_nx + tx];
        y_seams.emplace_back(a, b);
      }
    }

    if (!detect_uniform_axis_overlap(y_seams,
                                     k_max_y,
                                     global_range,
                                     overlap_tolerance,
                                     "vertical",
                                     false,
                                     oy))
    {
      return layout;
    }
  }

  // --- Compute global origins and reconstructed shape

  std::vector<int> col_origins(static_cast<size_t>(grid_nx), 0);
  int              total_nx = col_widths[0];

  for (int tx = 1; tx < grid_nx; ++tx)
  {
    col_origins[static_cast<size_t>(tx)] = total_nx - ox;
    total_nx += col_widths[static_cast<size_t>(tx)] - ox;
  }

  std::vector<int> row_origins(static_cast<size_t>(grid_ny), 0);
  int              total_ny = row_heights[0];

  for (int ty = 1; ty < grid_ny; ++ty)
  {
    row_origins[static_cast<size_t>(ty)] = total_ny - oy;
    total_ny += row_heights[static_cast<size_t>(ty)] - oy;
  }

  if (total_nx <= 0 || total_ny <= 0)
  {
    hmap::log::error("stitch_tiles: invalid reconstructed shape ({}x{})",
                     total_nx,
                     total_ny);
    return layout;
  }

  layout.grid_shape = {grid_nx, grid_ny};
  layout.overlap = {ox, oy};
  layout.global_shape = {total_nx, total_ny};
  layout.col_widths = std::move(col_widths);
  layout.row_heights = std::move(row_heights);
  layout.col_origins = std::move(col_origins);
  layout.row_origins = std::move(row_origins);
  layout.tile_grid = std::move(grid);

  return layout;
}

// --- SPMD region reconstruction (CopyFirst semantics)

void stitch_tiles_region(Array            &local_tile,
                         const TileLayout &layout,
                         const UvTile     &region,
                         ICommunicator    &comm)
{
  const bool local_valid = layout.is_valid() &&
                           validate_non_empty(local_tile) &&
                           (region.shape == local_tile.shape) &&
                           (region.global_shape == layout.global_shape);

  const float any_invalid = comm.all_reduce(local_valid ? 0.f : 1.f,
                                            ReduceOp::Max);

  if (any_invalid > 0.f)
  {
    if (comm.rank() == 0)
    {
      hmap::log::error(
          "stitch_tiles: invalid layout or incompatible UvTile region");
    }
    return;
  }

  const glm::ivec2 offset = region.global_offset();
  const int        rx0 = offset.x;
  const int        ry0 = offset.y;
  const int        rx1 = rx0 + local_tile.shape.x;
  const int        ry1 = ry0 + local_tile.shape.y;

  const int grid_nx = layout.grid_shape.x;
  const int grid_ny = layout.grid_shape.y;

  local_tile = 0.f;

  // iterate in reverse (ty, tx) order so lower-(tx, ty) tiles take precedence
  for (int ty = grid_ny - 1; ty >= 0; --ty)
  {
    const int tile_y0 = layout.row_origins[static_cast<size_t>(ty)];
    const int tile_y1 = tile_y0 + layout.row_heights[static_cast<size_t>(ty)];

    if (tile_y1 <= ry0 || tile_y0 >= ry1) continue;

    const int gy_start = std::max(ry0, tile_y0);
    const int gy_end = std::min(ry1, tile_y1);

    for (int tx = grid_nx - 1; tx >= 0; --tx)
    {
      const int tile_x0 = layout.col_origins[static_cast<size_t>(tx)];
      const int tile_x1 = tile_x0 + layout.col_widths[static_cast<size_t>(tx)];

      if (tile_x1 <= rx0 || tile_x0 >= rx1) continue;

      const int gx_start = std::max(rx0, tile_x0);
      const int gx_end = std::min(rx1, tile_x1);

      const Array
          &src = *layout.tile_grid[static_cast<size_t>(ty) * grid_nx + tx];

      for (int gy = gy_start; gy < gy_end; ++gy)
      {
        const int src_j = gy - tile_y0;
        const int dst_j = gy - ry0;

        for (int gx = gx_start; gx < gx_end; ++gx)
        {
          local_tile(gx - rx0, dst_j) = src(gx - tile_x0, src_j);
        }
      }
    }
  }

  // synchronize VirtualArray halos across ranks when distributed
  if (comm.size() > 1 && (region.halo.x > 0 || region.halo.y > 0 ||
                          region.halo.z > 0 || region.halo.w > 0))
  {
    comm.sync_overlap_buffers(local_tile, region, SyncOperation::CopyFirst);
  }
}

} // namespace

// =====================================
// Single-Array Reconstruction
// =====================================

Array stitch_tiles(const std::vector<TileInput> &tiles,
                   bool                          reverse_tile_y_indexing,
                   float                         overlap_tolerance,
                   float                         max_overlap_ratio,
                   glm::ivec2                   *p_overlap)
{
  const TileLayout layout = detect_tile_layout(tiles,
                                               reverse_tile_y_indexing,
                                               overlap_tolerance,
                                               max_overlap_ratio);
  if (!layout.is_valid()) return Array();

  if (p_overlap) *p_overlap = layout.overlap;

  Array out(layout.global_shape, 0.f);

  const UvTile full_region(TileKey{0, 0},
                           UvRect::unit(),
                           layout.global_shape,
                           glm::ivec4{0, 0, 0, 0},
                           layout.global_shape,
                           layout.global_shape,
                           glm::ivec2{1, 1});

  stitch_tiles_region(out, layout, full_region, SingleArrayComm::instance());

  return out;
}

// =====================================
// VirtualArray Distributed Reconstruction
// =====================================

VirtualArray stitch_tiles_virtual(const std::vector<TileInput> &tiles,
                                  const glm::ivec2             &tile_shape,
                                  int                           halo,
                                  const ComputeMode            &cm,
                                  StorageMode                   storage_mode,
                                  bool        reverse_tile_y_indexing,
                                  float       overlap_tolerance,
                                  float       max_overlap_ratio,
                                  glm::ivec2 *p_overlap)
{
  if (!validate_shape(tile_shape) || halo < 0)
  {
    hmap::log::error(
        "stitch_tiles_virtual: invalid tile_shape ({}x{}) or halo ({})",
        tile_shape.x,
        tile_shape.y,
        halo);
    return VirtualArray();
  }

  const TileLayout layout = detect_tile_layout(tiles,
                                               reverse_tile_y_indexing,
                                               overlap_tolerance,
                                               max_overlap_ratio);
  if (!layout.is_valid()) return VirtualArray();

  if (p_overlap) *p_overlap = layout.overlap;

  ComputeMode cm_eff = cm;
  cm_eff.stride = 1;

  VirtualArray out(layout.global_shape, tile_shape, halo, storage_mode);

  for_each_tile(
      {{}, {&out}},
      [&layout](const std::vector<const Array *> &,
                std::vector<Array *> &outputs,
                const UvTile         &region,
                ICommunicator        &comm)
      { stitch_tiles_region(*outputs[0], layout, region, comm); },
      cm_eff);

  return out;
}

} // namespace hmap
