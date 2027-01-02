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
  float min_z = z(cells[0]);
  float max_z = min_z;

  for (size_t k = 1; k < ncells; ++k)
  {
    float v = z(cells[k]);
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

    float score = 0.f;

    if (favor_lower_elevation && delta > 1e-7f)
    {
      score += (z(cell) - min_z) / delta;
    }

    if (favor_boundary_center && ncells > 1)
    {
      float u = 2.f * (float(k) / float(ncells - 1)) - 1.f;
      score += 0.5f * u * u;
    }

    if (favor_sinks)
    {
      float center = z(cell);
      float left = (k > 0) ? z(cells[k - 1]) : center;
      float right = (k + 1 < ncells) ? z(cells[k + 1]) : center;

      if (center > left || center > right) score += 0.1f;
    }

    result.emplace_back(cell, endpoint_scale * score);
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

  float min_z = pts[candidates[0]].z;
  float max_z = min_z;

  for (size_t k = 1; k < nc; ++k)
  {
    float v = pts[candidates[k]].z;
    min_z = std::min(min_z, v);
    max_z = std::max(max_z, v);
  }

  const float delta = max_z - min_z;

  std::vector<std::pair<size_t, float>> result;
  result.reserve(nc);

  for (size_t k = 0; k < nc; ++k)
  {
    const size_t idx = candidates[k];
    float        score = 0.f;

    if (favor_lower_elevation && delta > 1e-7f)
    {
      score += (pts[idx].z - min_z) / delta;
    }

    if (favor_boundary_center && nc > 1)
    {
      float u = 2.f * (float(k) / float(nc - 1)) - 1.f;
      score += 0.5f * u * u;
    }

    if (favor_sinks)
    {
      float center = pts[idx].z;
      float left = (k > 0) ? pts[candidates[k - 1]].z : center;
      float right = (k + 1 < nc) ? pts[candidates[k + 1]].z : center;

      if (center > left || center > right) score += 0.1f;
    }

    result.emplace_back(idx, endpoint_scale * score);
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
      float slope = std::abs(dz_raw) / ds_norm;

      float dz_cost = 0.f;
      if (distance_exponent == 1.f)
        dz_cost = slope;
      else if (distance_exponent == 2.f)
        dz_cost = slope * slope;
      else
        dz_cost = std::pow(slope, distance_exponent);

      if (dz_raw > 0.f) dz_cost *= (1.f + 0.02f * upward_penalization);

      float z_norm = (z_next - z_min) * inv_span;

      float step_cost = ds_norm * (1e-3f + (1.f - elevation_ratio) * dz_cost +
                                   elevation_ratio * z_norm);

      if (domain_center_weight > 0.f)
      {
        float di = (shape.x > 1) ? float(std::min(p, shape.x - 1 - p)) / denom_x
                                 : 0.f;
        float dj = (shape.y > 1) ? float(std::min(q, shape.y - 1 - q)) / denom_y
                                 : 0.f;
        float d_border = std::clamp(std::min(di, dj), 0.f, 0.5f);
        float penalty = 1.f - 2.f * d_border;
        step_cost += ds_norm * domain_center_weight * penalty;
      }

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
                            bool           favor_domain_center)
{
  if (!validate_non_empty(z)) return Path();

  const float endpoint_scale = 0.25f;
  const float domain_center_weight = favor_domain_center ? 0.5f : 0.f;

  auto sources = helper_build_boundary_cells(z,
                                             start,
                                             favor_boundary_center,
                                             favor_lower_elevation,
                                             favor_sinks,
                                             endpoint_scale);
  auto targets = helper_build_boundary_cells(z,
                                             end,
                                             favor_boundary_center,
                                             favor_lower_elevation,
                                             favor_sinks,
                                             endpoint_scale);

  std::vector<glm::ivec2> indices = helper_solve_boundary_dijkstra(
      z,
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
                            ICommunicator &comm)
{
  if (!validate_non_empty(z)) return Path();
  if (comm.rank() != 0) return Path();

  // --- pick best start and end cells deterministically

  auto pick_best_cell = [&](DomainBoundary boundary) -> glm::ivec2
  {
    auto candidates = helper_build_boundary_cells(z,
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

  return find_path_midpoint(z,
                            start_pt,
                            end_pt,
                            region.uv_rect,
                            offset_ratio,
                            max_it,
                            steps);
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
                              bool           smooth_path)
{
  if (!validate_non_empty(z)) return Path();

  const float domain_center_weight = favor_domain_center ? 0.5f : 0.f;

  // --- Build downsampled pyramid

  const ArrayPyramid z_pyramid = ArrayPyramid::build_n_levels(
      z,
      std::max(1, n_levels),
      PyramidMode::BILINEAR,
      4);

  const int actual_levels = z_pyramid.size();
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
    const glm::ivec2 prev_shape = z_pyramid.shape(l + 1);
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

  if (smooth_path && path.size() > 2)
  {
    Point p_front = path.front();
    Point p_back = path.back();
    path = smooth(path);
    path.front() = p_front;
    path.back() = p_back;
  }

  return path;
}

} // namespace hmap
