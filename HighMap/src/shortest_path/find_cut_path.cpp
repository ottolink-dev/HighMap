/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

#include "highmap/algebra.hpp"
#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/multiscale/pyramid.hpp"
#include "highmap/shortest_path.hpp"
#include "highmap/terrain_tri_mesh.hpp"

namespace hmap
{

namespace
{

float helper_score_boundary_point(const std::vector<float> &elevations,
                                  size_t                    k,
                                  float                     min_z,
                                  float                     delta,
                                  bool  favor_boundary_center,
                                  bool  favor_lower_elevation,
                                  bool  favor_sinks,
                                  float endpoint_scale)
{
  const size_t n = elevations.size();
  float        score = 0.f;

  if (favor_lower_elevation && delta > 1e-7f)
  {
    score += (elevations[k] - min_z) / delta;
  }

  if (favor_boundary_center && n > 1)
  {
    float u = 2.f * (float(k) / float(n - 1)) - 1.f;
    score += 0.5f * u * u;
  }

  if (favor_sinks)
  {
    float center = elevations[k];
    float left = (k > 0) ? elevations[k - 1] : center;
    float right = (k + 1 < n) ? elevations[k + 1] : center;

    if (center > left || center > right) score += 0.1f;
  }

  return endpoint_scale * score;
}

float helper_compute_step_cost(float dz_raw,
                               float ds_norm,
                               float z_norm,
                               float center_penalty,
                               float elevation_ratio,
                               float distance_exponent,
                               float upward_penalization)
{
  float slope = std::abs(dz_raw) / ds_norm;

  float dz_cost = 0.f;
  if (distance_exponent == 1.f)
    dz_cost = slope;
  else if (distance_exponent == 2.f)
    dz_cost = slope * slope;
  else
    dz_cost = std::pow(slope, distance_exponent);

  if (dz_raw > 0.f) dz_cost *= (1.f + 0.02f * upward_penalization);

  return ds_norm * (1e-3f + (1.f - elevation_ratio) * dz_cost +
                    elevation_ratio * z_norm + center_penalty);
}

void helper_smooth_preserve_endpoints(Path &path)
{
  if (path.size() <= 2) return;

  Point p_front = path.front();
  Point p_back = path.back();
  path = smooth(path);
  path.front() = p_front;
  path.back() = p_back;
}

std::vector<std::pair<glm::ivec2, float>> helper_build_boundary_cells(
    const Array        &z,
    DomainBoundary      boundary,
    bool                favor_boundary_center,
    bool                favor_lower_elevation,
    bool                favor_sinks,
    float               endpoint_scale,
    const Mat<uint8_t> *p_corridor = nullptr)
{
  const int nx = z.shape.x;
  const int ny = z.shape.y;

  std::vector<glm::ivec2> cells;

  switch (boundary)
  {
  case BOUNDARY_LEFT:
    cells.reserve(ny);
    for (int j = 0; j < ny; ++j)
      cells.emplace_back(0, j);
    break;

  case BOUNDARY_RIGHT:
    cells.reserve(ny);
    for (int j = 0; j < ny; ++j)
      cells.emplace_back(nx - 1, j);
    break;

  case BOUNDARY_BOTTOM:
    cells.reserve(nx);
    for (int i = 0; i < nx; ++i)
      cells.emplace_back(i, 0);
    break;

  case BOUNDARY_TOP:
    cells.reserve(nx);
    for (int i = 0; i < nx; ++i)
      cells.emplace_back(i, ny - 1);
    break;
  }

  const size_t ncells = cells.size();
  if (ncells == 0) return {};

  // boundary-local elevation range (computed over full boundary for stability)
  std::vector<float> elevations;
  elevations.reserve(ncells);

  float min_z = z(cells[0]);
  float max_z = min_z;

  for (size_t k = 0; k < ncells; ++k)
  {
    float v = z(cells[k]);
    elevations.push_back(v);
    min_z = std::min(min_z, v);
    max_z = std::max(max_z, v);
  }

  const float delta = max_z - min_z;

  std::vector<std::pair<glm::ivec2, float>> result;
  result.reserve(ncells);

  for (size_t k = 0; k < ncells; ++k)
  {
    const glm::ivec2 &cell = cells[k];
    if (p_corridor && !(*p_corridor)(cell.x, cell.y)) continue;

    float cost = helper_score_boundary_point(elevations,
                                             k,
                                             min_z,
                                             delta,
                                             favor_boundary_center,
                                             favor_lower_elevation,
                                             favor_sinks,
                                             endpoint_scale);

    result.emplace_back(cell, cost);
  }

  return result;
}

std::vector<std::pair<size_t, float>> helper_build_mesh_boundary_vertices(
    const TerrainTriMesh &mesh,
    DomainBoundary        boundary,
    bool                  favor_boundary_center,
    bool                  favor_lower_elevation,
    bool                  favor_sinks,
    float                 endpoint_scale)
{
  const auto               &pts = mesh.get_points();
  const std::vector<size_t> candidates = mesh.get_boundary_vertices(boundary);
  const size_t              nc = candidates.size();

  if (nc == 0) return {};

  std::vector<float> elevations;
  elevations.reserve(nc);

  float min_z = pts[candidates[0]].z;
  float max_z = min_z;

  for (size_t k = 0; k < nc; ++k)
  {
    float v = pts[candidates[k]].z;
    elevations.push_back(v);
    min_z = std::min(min_z, v);
    max_z = std::max(max_z, v);
  }

  const float delta = max_z - min_z;

  std::vector<std::pair<size_t, float>> result;
  result.reserve(nc);

  for (size_t k = 0; k < nc; ++k)
  {
    float cost = helper_score_boundary_point(elevations,
                                             k,
                                             min_z,
                                             delta,
                                             favor_boundary_center,
                                             favor_lower_elevation,
                                             favor_sinks,
                                             endpoint_scale);

    result.emplace_back(candidates[k], cost);
  }

  return result;
}

std::vector<glm::ivec2> helper_solve_boundary_dijkstra(
    const Array                                     &z,
    const std::vector<std::pair<glm::ivec2, float>> &sources,
    const std::vector<std::pair<glm::ivec2, float>> &targets,
    const Mat<uint8_t>                              *p_corridor,
    float                                            elevation_ratio,
    float                                            distance_exponent,
    float                                            upward_penalization,
    float                                            domain_center_weight)
{
  if (sources.empty() || targets.empty()) return {};

  const glm::ivec2 shape = z.shape;
  const glm::vec2  z_range = z.range();
  const float      z_min = z_range.x;
  const float      z_span = z_range.y - z_range.x;
  const float      inv_span = (z_span > 1e-7f) ? (1.f / z_span) : 0.f;

  const auto  &neighbors = neighborhood::MOORE_8;
  const size_t nb = neighbors.size();

  const float inf = std::numeric_limits<float>::infinity();

  Mat<float> target_cost(shape, inf);
  for (const auto &[cell, cost] : targets)
  {
    target_cost(cell.x, cell.y) = std::min(target_cost(cell.x, cell.y), cost);
  }

  Mat<float> distance(shape, inf);
  Mat<int>   parent_i(shape, -1);
  Mat<int>   parent_j(shape, -1);

  using QueueElement = std::pair<float, int>;
  std::priority_queue<QueueElement,
                      std::vector<QueueElement>,
                      std::greater<QueueElement>>
      queue;

  for (const auto &[cell, init_cost] : sources)
  {
    if (init_cost < distance(cell.x, cell.y))
    {
      distance(cell.x, cell.y) = init_cost;
      parent_i(cell.x, cell.y) = cell.x;
      parent_j(cell.x, cell.y) = cell.y;
      queue.emplace(init_cost, cell.y * shape.x + cell.x);
    }
  }

  const float denom_x = (shape.x > 1) ? float(shape.x - 1) : 1.f;
  const float denom_y = (shape.y > 1) ? float(shape.y - 1) : 1.f;
  const float inv_L = 1.f / float(std::max(1, std::max(shape.x, shape.y) - 1));

  float      best_total_cost = inf;
  glm::ivec2 best_target(-1, -1);

  while (!queue.empty())
  {
    auto [curr_dist, idx] = queue.top();
    queue.pop();

    int i = idx % shape.x;
    int j = idx / shape.x;

    if (curr_dist > distance(i, j)) continue;

    // exact early exit: all terminal costs are >= 0
    if (curr_dist >= best_total_cost) break;

    if (target_cost(i, j) < inf)
    {
      float total = curr_dist + target_cost(i, j);
      if (total < best_total_cost)
      {
        best_total_cost = total;
        best_target = {i, j};
      }
    }

    const float z_curr = z(i, j);

    for (size_t k = 0; k < nb; ++k)
    {
      int p = i + neighbors[k].offset.x;
      int q = j + neighbors[k].offset.y;

      if (p < 0 || p >= shape.x || q < 0 || q >= shape.y) continue;
      if (p_corridor && !(*p_corridor)(p, q)) continue;

      const float ds_norm = neighbors[k].distance * inv_L;
      const float z_next = z(p, q);

      // resolution-invariant slope: |dz| / ds in normalized [0, 1] domain
      float dz_raw = (z_next - z_curr) * inv_span;
      float z_norm = (z_next - z_min) * inv_span;
      float center_penalty = 0.f;

      if (domain_center_weight > 0.f)
      {
        float di = (shape.x > 1) ? float(std::min(p, shape.x - 1 - p)) / denom_x
                                 : 0.f;
        float dj = (shape.y > 1) ? float(std::min(q, shape.y - 1 - q)) / denom_y
                                 : 0.f;
        float d_border = std::clamp(std::min(di, dj), 0.f, 0.5f);
        center_penalty = domain_center_weight * (1.f - 2.f * d_border);
      }

      float step_cost = helper_compute_step_cost(dz_raw,
                                                 ds_norm,
                                                 z_norm,
                                                 center_penalty,
                                                 elevation_ratio,
                                                 distance_exponent,
                                                 upward_penalization);

      float new_dist = curr_dist + step_cost;

      if (new_dist < distance(p, q))
      {
        distance(p, q) = new_dist;
        parent_i(p, q) = i;
        parent_j(p, q) = j;
        queue.emplace(new_dist, q * shape.x + p);
      }
    }
  }

  if (best_target.x < 0) return {};

  // --- Reconstruct path backwards to winning source

  std::vector<glm::ivec2> path;
  int                     ic = best_target.x;
  int                     jc = best_target.y;
  const size_t            max_steps = size_t(shape.x) * size_t(shape.y);

  while (true)
  {
    path.emplace_back(ic, jc);

    int pi = parent_i(ic, jc);
    int pj = parent_j(ic, jc);

    if (pi == ic && pj == jc) break;
    if (pi < 0 || pj < 0 || path.size() > max_steps) return {};

    ic = pi;
    jc = pj;
  }

  std::reverse(path.begin(), path.end());
  return path;
}

Path helper_grid_path_to_path(const Array                   &z,
                              const std::vector<glm::ivec2> &indices,
                              const UvRect                  &uv_rect)
{
  if (indices.empty()) return Path();

  const float lx = uv_rect.u_max - uv_rect.u_min;
  const float ly = uv_rect.v_max - uv_rect.v_min;
  const float denom_x = (z.shape.x > 1) ? float(z.shape.x - 1) : 1.f;
  const float denom_y = (z.shape.y > 1) ? float(z.shape.y - 1) : 1.f;

  std::vector<Point> points;
  points.reserve(indices.size());

  for (const auto &p : indices)
  {
    float px = (float(p.x) / denom_x) * lx + uv_rect.u_min;
    float py = (float(p.y) / denom_y) * ly + uv_rect.v_min;
    float pv = z(p.x, p.y);
    points.emplace_back(px, py, pv);
  }

  return Path(points);
}

// Build a min-biased multiresolution pyramid (0.7 * min + 0.3 * mean per block)
// so narrow valleys and canyons remain visible at coarse levels.
std::vector<Array> helper_build_min_pyramid(const Array &z,
                                            int          n_levels,
                                            int          min_side = 32)
{
  const std::vector<glm::ivec2> shapes = halving_shapes_n(z.shape,
                                                          std::max(1, n_levels),
                                                          min_side);

  std::vector<Array> levels;
  levels.reserve(shapes.size());
  levels.push_back(z);

  for (size_t l = 1; l < shapes.size(); ++l)
  {
    const Array     &prev = levels.back();
    const glm::ivec2 src_shape = prev.shape;
    const glm::ivec2 dst_shape = shapes[l];

    Array       cur(dst_shape);
    const float sx = float(src_shape.x) / float(dst_shape.x);
    const float sy = float(src_shape.y) / float(dst_shape.y);

    for (int j = 0; j < dst_shape.y; ++j)
    {
      int j0 = int(std::floor(float(j) * sy));
      int j1 = std::min(src_shape.y - 1,
                        std::max(j0, int(std::ceil(float(j + 1) * sy)) - 1));

      for (int i = 0; i < dst_shape.x; ++i)
      {
        int i0 = int(std::floor(float(i) * sx));
        int i1 = std::min(src_shape.x - 1,
                          std::max(i0, int(std::ceil(float(i + 1) * sx)) - 1));

        float vmin = std::numeric_limits<float>::infinity();
        float vsum = 0.f;
        int   cnt = 0;

        for (int q = j0; q <= j1; ++q)
          for (int p = i0; p <= i1; ++p)
          {
            float v = prev(p, q);
            vmin = std::min(vmin, v);
            vsum += v;
            ++cnt;
          }

        float vmean = (cnt > 0) ? (vsum / float(cnt)) : vmin;
        cur(i, j) = 0.7f * vmin + 0.3f * vmean;
      }
    }

    levels.push_back(std::move(cur));
  }

  return levels;
}

// Build a blended raw-elevation / detrended TPI cost field so paths follow
// relative valleys even on globally tilted terrains.
const Array &helper_prepare_cost_field(const Array &z,
                                       float        detrend_weight,
                                       Array       &storage)
{
  detrend_weight = std::clamp(detrend_weight, 0.f, 1.f);
  if (detrend_weight <= 1e-6f) return z;

  // coarse background surface via mean pyramid (~16x16) upsampled smoothly
  const ArrayPyramid pyr = ArrayPyramid::build(z, 16, PyramidMode::MEAN, 4);
  const Array        z_bg = (pyr.size() > 1)
                                ? pyr.upsample_to(pyr.coarsest(), pyr.size() - 1, 0)
                                : z;

  Array tpi = z - z_bg;

  const glm::vec2 z_range = z.range();
  const float     z_span = z_range.y - z_range.x;
  const float     inv_z = (z_span > 1e-7f) ? (1.f / z_span) : 0.f;

  const glm::vec2 tpi_range = tpi.range();
  const float     tpi_span = tpi_range.y - tpi_range.x;
  const float     inv_tpi = (tpi_span > 1e-7f) ? (1.f / tpi_span) : 0.f;

  storage = Array(z.shape);
  for (int j = 0; j < z.shape.y; ++j)
  {
    for (int i = 0; i < z.shape.x; ++i)
    {
      float z_n = (z(i, j) - z_range.x) * inv_z;
      float tpi_n = (tpi(i, j) - tpi_range.x) * inv_tpi;
      storage(i, j) = (1.f - detrend_weight) * z_n + detrend_weight * tpi_n;
    }
  }

  return storage;
}

} // namespace

Path find_cut_path_dijkstra(const Array   &z,
                            DomainBoundary start,
                            DomainBoundary end,
                            float          dijk_elevation_ratio,
                            float          dijk_distance_exponent,
                            float          dijk_upward_penalization,
                            bool           favor_boundary_center,
                            bool           favor_lower_elevation,
                            bool           favor_sinks,
                            bool           favor_domain_center,
                            float          detrend_weight)
{
  if (!validate_non_empty(z)) return Path();

  Array        cost_storage;
  const Array &z_cost = helper_prepare_cost_field(z,
                                                  detrend_weight,
                                                  cost_storage);

  const float endpoint_scale = 0.25f;
  const float domain_center_weight = favor_domain_center ? 0.5f : 0.f;

  auto sources = helper_build_boundary_cells(z_cost,
                                             start,
                                             favor_boundary_center,
                                             favor_lower_elevation,
                                             favor_sinks,
                                             endpoint_scale);
  auto targets = helper_build_boundary_cells(z_cost,
                                             end,
                                             favor_boundary_center,
                                             favor_lower_elevation,
                                             favor_sinks,
                                             endpoint_scale);

  std::vector<glm::ivec2> indices = helper_solve_boundary_dijkstra(
      z_cost,
      sources,
      targets,
      nullptr,
      dijk_elevation_ratio,
      dijk_distance_exponent,
      dijk_upward_penalization,
      domain_center_weight);

  return helper_grid_path_to_path(z, indices, UvRect::unit());
}

Path find_cut_path_dijkstra(const Array   &z,
                            DomainBoundary start,
                            DomainBoundary end,
                            std::uint32_t  seed,
                            size_t         control_points_count,
                            bool           favor_boundary_center,
                            bool           favor_lower_elevation,
                            bool           favor_sinks,
                            bool           favor_domain_center,
                            const UvTile  &region,
                            ICommunicator &comm)
{
  TerrainTriMesh mesh = hmap::generate_terrain_tri_mesh_from_heightmap_random(
      z,
      control_points_count,
      seed,
      region,
      &comm);

  if (comm.rank() != 0 || mesh.size() == 0) return Path();

  const float endpoint_scale = 0.05f;

  auto sources = helper_build_mesh_boundary_vertices(mesh,
                                                     start,
                                                     favor_boundary_center,
                                                     favor_lower_elevation,
                                                     favor_sinks,
                                                     endpoint_scale);
  auto targets = helper_build_mesh_boundary_vertices(mesh,
                                                     end,
                                                     favor_boundary_center,
                                                     favor_lower_elevation,
                                                     favor_sinks,
                                                     endpoint_scale);

  // when start and end are adjacent boundaries, avoid degenerate corner
  // shortcuts by trimming vertices near the shared corner
  if (start != end && !sources.empty() && !targets.empty())
  {
    const auto &pts = mesh.get_points();

    std::unordered_set<size_t> target_ids;
    target_ids.reserve(targets.size());

    for (const auto &entry : targets)
      target_ids.insert(entry.first);

    std::vector<glm::vec2> shared_corners;

    for (const auto &entry : sources)
    {
      if (target_ids.count(entry.first) > 0)
        shared_corners.emplace_back(pts[entry.first].x, pts[entry.first].y);
    }

    if (!shared_corners.empty())
    {
      float min_x = pts[0].x;
      float max_x = pts[0].x;
      float min_y = pts[0].y;
      float max_y = pts[0].y;

      for (const auto &pt : pts)
      {
        min_x = std::min(min_x, pt.x);
        max_x = std::max(max_x, pt.x);
        min_y = std::min(min_y, pt.y);
        max_y = std::max(max_y, pt.y);
      }

      const float domain_extent = std::min(max_x - min_x, max_y - min_y);
      const float corner_margin = 0.2f * domain_extent;

      auto filter_corner = [&](std::vector<std::pair<size_t, float>> &verts)
      {
        std::vector<std::pair<size_t, float>> filtered;
        filtered.reserve(verts.size());

        for (const auto &entry : verts)
        {
          const glm::vec2 p(pts[entry.first].x, pts[entry.first].y);
          bool            near_corner = false;

          for (const glm::vec2 &c : shared_corners)
          {
            if (glm::length(p - c) < corner_margin)
            {
              near_corner = true;
              break;
            }
          }

          if (!near_corner) filtered.push_back(entry);
        }

        if (!filtered.empty()) verts = std::move(filtered);
      };

      filter_corner(sources);
      filter_corner(targets);
    }
  }

  TerrainTriMesh::MeshPathCostConfig config;
  config.metric = TerrainTriMesh::MeshPathCostConfig::Metric::SYMMETRIC_Z;
  config.elevation_weight = 1.f;
  config.domain_center_weight = favor_domain_center ? 0.5f : 0.f;

  std::vector<size_t> vertex_indices = mesh.shortest_path(sources,
                                                          targets,
                                                          config);

  if (vertex_indices.empty() && !sources.empty() && !targets.empty())
  {
    vertex_indices = {sources.front().first, targets.front().first};
  }

  const auto        &pts = mesh.get_points();
  std::vector<Point> path_points;
  path_points.reserve(vertex_indices.size());

  for (size_t v : vertex_indices)
  {
    const auto &p = pts[v];
    path_points.emplace_back(p.x, p.y, p.z);
  }

  return Path(path_points);
}

Path find_cut_path_midpoint(const Array   &z,
                            DomainBoundary start,
                            DomainBoundary end,
                            std::uint32_t /*seed*/,
                            float          offset_ratio,
                            int            steps,
                            bool           favor_boundary_center,
                            bool           favor_lower_elevation,
                            bool           favor_sinks,
                            const UvTile  &region,
                            ICommunicator &comm,
                            float          detrend_weight)
{
  if (!validate_non_empty(z)) return Path();
  if (comm.rank() != 0) return Path();

  Array        cost_storage;
  const Array &z_cost = helper_prepare_cost_field(z,
                                                  detrend_weight,
                                                  cost_storage);

  // --- pick best start and end cells deterministically

  auto pick_best_cell = [&](DomainBoundary boundary) -> glm::ivec2
  {
    auto candidates = helper_build_boundary_cells(z_cost,
                                                  boundary,
                                                  favor_boundary_center,
                                                  favor_lower_elevation,
                                                  favor_sinks,
                                                  1.f);
    if (candidates.empty()) return glm::ivec2(0, 0);

    auto best_it = std::min_element(candidates.begin(),
                                    candidates.end(),
                                    [](const auto &a, const auto &b)
                                    { return a.second < b.second; });
    return best_it->first;
  };

  glm::ivec2 start_pt = pick_best_cell(start);
  glm::ivec2 end_pt = pick_best_cell(end);

  // --- find cut path

  const int max_it = 0; // => autoset by algo

  std::vector<glm::ivec2> indices = find_path_midpoint(z_cost,
                                                       start_pt,
                                                       end_pt,
                                                       offset_ratio,
                                                       max_it,
                                                       steps);

  return helper_grid_path_to_path(z, indices, region.uv_rect);
}

Path find_cut_path_multiscale(const Array   &z,
                              DomainBoundary start,
                              DomainBoundary end,
                              int            n_levels,
                              int            corridor_radius,
                              float          corridor_decay,
                              float          dijk_elevation_ratio,
                              float          dijk_distance_exponent,
                              float          dijk_upward_penalization,
                              bool           favor_boundary_center,
                              bool           favor_lower_elevation,
                              bool           favor_sinks,
                              bool           favor_domain_center,
                              bool           smooth_path,
                              float          detrend_weight)
{
  if (!validate_non_empty(z)) return Path();

  Array        cost_storage;
  const Array &z_cost = helper_prepare_cost_field(z,
                                                  detrend_weight,
                                                  cost_storage);

  const float domain_center_weight = favor_domain_center ? 0.5f : 0.f;

  // --- Build min-biased downsampled pyramid (preserves narrow valleys)

  const std::vector<Array> z_pyramid = helper_build_min_pyramid(z_cost,
                                                                n_levels,
                                                                32);

  const int actual_levels = int(z_pyramid.size());
  const int coarsest = actual_levels - 1;

  // --- Coarsest level multi-source boundary-to-boundary solve

  const Array &z_coarsest = z_pyramid[coarsest];
  const float  endpoint_scale_c = 0.25f;

  auto sources_c = helper_build_boundary_cells(z_coarsest,
                                               start,
                                               favor_boundary_center,
                                               favor_lower_elevation,
                                               favor_sinks,
                                               endpoint_scale_c);
  auto targets_c = helper_build_boundary_cells(z_coarsest,
                                               end,
                                               favor_boundary_center,
                                               favor_lower_elevation,
                                               favor_sinks,
                                               endpoint_scale_c);

  std::vector<glm::ivec2> current_path = helper_solve_boundary_dijkstra(
      z_coarsest,
      sources_c,
      targets_c,
      nullptr,
      dijk_elevation_ratio,
      dijk_distance_exponent,
      dijk_upward_penalization,
      domain_center_weight);

  if (current_path.empty()) return Path();

  // --- Propagate coarse-to-fine with corridor-restricted boundary refinement

  for (int l = coarsest - 1; l >= 0; --l)
  {
    const Array     &z_cur = z_pyramid[l];
    const glm::ivec2 prev_shape = z_pyramid[l + 1].shape;
    const glm::ivec2 cur_shape = z_cur.shape;

    int cur_radius = std::max(
        1,
        int(std::round(float(corridor_radius) *
                       std::pow(corridor_decay, float(l)))));

    Mat<uint8_t> corridor(cur_shape, uint8_t(0));

    auto mark_corridor_cell = [&](int cx, int cy)
    {
      for (int dx = -cur_radius; dx <= cur_radius; ++dx)
      {
        for (int dy = -cur_radius; dy <= cur_radius; ++dy)
        {
          if (dx * dx + dy * dy <= cur_radius * cur_radius)
          {
            int px = cx + dx;
            int py = cy + dy;
            if (px >= 0 && px < cur_shape.x && py >= 0 && py < cur_shape.y)
            {
              corridor(px, py) = 1;
            }
          }
        }
      }
    };

    const float prev_denom_x = (prev_shape.x > 1) ? float(prev_shape.x - 1)
                                                  : 1.f;
    const float prev_denom_y = (prev_shape.y > 1) ? float(prev_shape.y - 1)
                                                  : 1.f;

    for (size_t k = 0; k < current_path.size(); ++k)
    {
      float u0 = float(current_path[k].x) / prev_denom_x *
                 float(cur_shape.x - 1);
      float v0 = float(current_path[k].y) / prev_denom_y *
                 float(cur_shape.y - 1);

      if (k + 1 < current_path.size())
      {
        float u1 = float(current_path[k + 1].x) / prev_denom_x *
                   float(cur_shape.x - 1);
        float v1 = float(current_path[k + 1].y) / prev_denom_y *
                   float(cur_shape.y - 1);

        float seg_len = std::hypot(u1 - u0, v1 - v0);
        int   steps = std::max(1, int(std::ceil(seg_len * 2.f)));

        for (int s = 0; s <= steps; ++s)
        {
          float t = float(s) / float(steps);
          int   sx = int(std::round(u0 + t * (u1 - u0)));
          int   sy = int(std::round(v0 + t * (v1 - v0)));
          mark_corridor_cell(sx, sy);
        }
      }
      else
      {
        mark_corridor_cell(int(std::round(u0)), int(std::round(v0)));
      }
    }

    const float endpoint_scale_cur = 0.25f;

    auto sources_cur = helper_build_boundary_cells(z_cur,
                                                   start,
                                                   favor_boundary_center,
                                                   favor_lower_elevation,
                                                   favor_sinks,
                                                   endpoint_scale_cur,
                                                   &corridor);
    auto targets_cur = helper_build_boundary_cells(z_cur,
                                                   end,
                                                   favor_boundary_center,
                                                   favor_lower_elevation,
                                                   favor_sinks,
                                                   endpoint_scale_cur,
                                                   &corridor);

    std::vector<glm::ivec2> next_path = helper_solve_boundary_dijkstra(
        z_cur,
        sources_cur,
        targets_cur,
        &corridor,
        dijk_elevation_ratio,
        dijk_distance_exponent,
        dijk_upward_penalization,
        domain_center_weight);

    if (next_path.empty())
    {
      // fallback to unconstrained boundary search if corridor disconnected
      auto sources_all = helper_build_boundary_cells(z_cur,
                                                     start,
                                                     favor_boundary_center,
                                                     favor_lower_elevation,
                                                     favor_sinks,
                                                     endpoint_scale_cur);
      auto targets_all = helper_build_boundary_cells(z_cur,
                                                     end,
                                                     favor_boundary_center,
                                                     favor_lower_elevation,
                                                     favor_sinks,
                                                     endpoint_scale_cur);

      next_path = helper_solve_boundary_dijkstra(z_cur,
                                                 sources_all,
                                                 targets_all,
                                                 nullptr,
                                                 dijk_elevation_ratio,
                                                 dijk_distance_exponent,
                                                 dijk_upward_penalization,
                                                 domain_center_weight);
    }

    if (!next_path.empty()) current_path = std::move(next_path);
  }

  Path path = helper_grid_path_to_path(z, current_path, UvRect::unit());

  if (smooth_path) helper_smooth_preserve_endpoints(path);

  return path;
}

Path find_cut_path_seam(const Array   &z,
                        DomainBoundary start,
                        DomainBoundary end,
                        int            max_step,
                        float          elevation_ratio,
                        float          distance_exponent,
                        float          upward_penalization,
                        bool           favor_boundary_center,
                        bool           favor_lower_elevation,
                        bool           favor_sinks,
                        bool           favor_domain_center,
                        bool           smooth_path,
                        float          detrend_weight)
{
  if (!validate_non_empty(z)) return Path();

  const bool horiz = (start == BOUNDARY_LEFT && end == BOUNDARY_RIGHT) ||
                     (start == BOUNDARY_RIGHT && end == BOUNDARY_LEFT);
  const bool vert = (start == BOUNDARY_BOTTOM && end == BOUNDARY_TOP) ||
                    (start == BOUNDARY_TOP && end == BOUNDARY_BOTTOM);

  if (!horiz && !vert)
  {
    // non-opposite boundaries: delegate to multiscale boundary-to-boundary
    return find_cut_path_multiscale(z,
                                    start,
                                    end,
                                    3,
                                    4,
                                    1.5f,
                                    elevation_ratio,
                                    distance_exponent,
                                    upward_penalization,
                                    favor_boundary_center,
                                    favor_lower_elevation,
                                    favor_sinks,
                                    favor_domain_center,
                                    smooth_path,
                                    detrend_weight);
  }

  Array        cost_storage;
  const Array &z_cost = helper_prepare_cost_field(z,
                                                  detrend_weight,
                                                  cost_storage);

  const glm::ivec2 shape = z_cost.shape;
  const glm::vec2  z_range = z_cost.range();
  const float      z_min = z_range.x;
  const float      z_span = z_range.y - z_range.x;
  const float      inv_span = (z_span > 1e-7f) ? (1.f / z_span) : 0.f;

  const bool reverse_sweep = (start == BOUNDARY_RIGHT || start == BOUNDARY_TOP);
  const int  ns = horiz ? shape.x : shape.y;
  const int  nt = horiz ? shape.y : shape.x;

  max_step = std::max(1, max_step);

  auto to_grid = [&](int s, int t) -> glm::ivec2
  {
    int s_idx = reverse_sweep ? (ns - 1 - s) : s;
    return horiz ? glm::ivec2(s_idx, t) : glm::ivec2(t, s_idx);
  };

  const float endpoint_scale = 0.25f;
  const float domain_center_weight = favor_domain_center ? 0.5f : 0.f;
  const float denom_x = (shape.x > 1) ? float(shape.x - 1) : 1.f;
  const float denom_y = (shape.y > 1) ? float(shape.y - 1) : 1.f;
  const float inv_L = 1.f / float(std::max(1, std::max(shape.x, shape.y) - 1));

  // --- boundary start and end costs

  auto start_cells = helper_build_boundary_cells(z_cost,
                                                 start,
                                                 favor_boundary_center,
                                                 favor_lower_elevation,
                                                 favor_sinks,
                                                 endpoint_scale);
  auto end_cells = helper_build_boundary_cells(z_cost,
                                               end,
                                               favor_boundary_center,
                                               favor_lower_elevation,
                                               favor_sinks,
                                               endpoint_scale);

  const float inf = std::numeric_limits<float>::infinity();

  std::vector<float> dp_prev(nt, inf);
  std::vector<float> dp_curr(nt, inf);
  std::vector<int>   pred(size_t(ns) * size_t(nt), -1);

  for (const auto &[cell, cost] : start_cells)
  {
    int t = horiz ? cell.y : cell.x;
    dp_prev[t] = std::min(dp_prev[t], cost);
  }

  // precompute step lengths ds_norm for |dt| in [0, max_step]
  std::vector<float> ds_lut(max_step + 1);
  for (int dt = 0; dt <= max_step; ++dt)
    ds_lut[dt] = std::hypot(1.f, float(dt)) * inv_L;

  // --- forward DP sweep

  for (int s = 1; s < ns; ++s)
  {
    for (int t = 0; t < nt; ++t)
    {
      const glm::ivec2 cur_ij = to_grid(s, t);
      const float      z_next = z_cost(cur_ij.x, cur_ij.y);
      const float      z_norm = (z_next - z_min) * inv_span;

      float center_pen = 0.f;
      if (domain_center_weight > 0.f)
      {
        float di = (shape.x > 1)
                       ? float(std::min(cur_ij.x, shape.x - 1 - cur_ij.x)) /
                             denom_x
                       : 0.f;
        float dj = (shape.y > 1)
                       ? float(std::min(cur_ij.y, shape.y - 1 - cur_ij.y)) /
                             denom_y
                       : 0.f;
        float d_border = std::clamp(std::min(di, dj), 0.f, 0.5f);
        center_pen = domain_center_weight * (1.f - 2.f * d_border);
      }

      const int t_min = std::max(0, t - max_step);
      const int t_max = std::min(nt - 1, t + max_step);

      float best_val = inf;
      int   best_tp = t;

      for (int tp = t_min; tp <= t_max; ++tp)
      {
        const glm::ivec2 prev_ij = to_grid(s - 1, tp);
        const float      z_curr = z_cost(prev_ij.x, prev_ij.y);
        const float      ds_norm = ds_lut[std::abs(t - tp)];

        float dz_raw = (z_next - z_curr) * inv_span;
        float step_cost = helper_compute_step_cost(dz_raw,
                                                   ds_norm,
                                                   z_norm,
                                                   center_pen,
                                                   elevation_ratio,
                                                   distance_exponent,
                                                   upward_penalization);

        float cand = dp_prev[tp] + step_cost;
        if (cand < best_val)
        {
          best_val = cand;
          best_tp = tp;
        }
      }

      dp_curr[t] = best_val;
      pred[size_t(s) * size_t(nt) + size_t(t)] = best_tp;
    }

    std::swap(dp_prev, dp_curr);
  }

  // --- pick best terminal cell and backtrack

  std::vector<float> end_cost(nt, 0.f);
  for (const auto &[cell, cost] : end_cells)
  {
    int t = horiz ? cell.y : cell.x;
    end_cost[t] = cost;
  }

  float best_total = inf;
  int   best_t = 0;

  for (int t = 0; t < nt; ++t)
  {
    float total = dp_prev[t] + end_cost[t];
    if (total < best_total)
    {
      best_total = total;
      best_t = t;
    }
  }

  std::vector<glm::ivec2> indices;
  indices.reserve(ns);

  int t = best_t;
  for (int s = ns - 1; s >= 0; --s)
  {
    indices.push_back(to_grid(s, t));
    if (s > 0) t = pred[size_t(s) * size_t(nt) + size_t(t)];
  }

  std::reverse(indices.begin(), indices.end());

  Path path = helper_grid_path_to_path(z, indices, UvRect::unit());

  if (smooth_path) helper_smooth_preserve_endpoints(path);

  return path;
}

} // namespace hmap
