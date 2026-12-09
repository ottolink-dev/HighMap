/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/geometry/point.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/shortest_path.hpp"
#include "highmap/terrain_tri_mesh.hpp"
#include "highmap/virtual_array/tile_worker.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

Path flow_stream(const Array             &z,
                 const glm::ivec2         ij_start,
                 const float              elevation_ratio,
                 const float              distance_exponent,
                 const float              upward_penalization,
                 const std::vector<Path> &existing_streams,
                 const int                valley_radius,
                 const float              valley_factor,
                 const bool               truncate_at_intersection)
{
  if (!validate_non_empty(z)) return Path();

  glm::ivec2 shape = z.shape;

  // find exit points on the boundaries
  std::vector<glm::ivec2> ij_exits = {};

  for (int i = 1; i < shape.x - 1; ++i)
    for (int j : {0, shape.y - 1})
      if (z(i - 1, j) > z(i, j) && z(i + 1, j) > z(i, j))
        ij_exits.push_back(glm::ivec2(i, j));

  for (int j = 1; j < shape.y - 1; ++j)
    for (int i : {0, shape.x - 1})
      if (z(i, j - 1) > z(i, j) && z(i, j + 1) > z(i, j))
        ij_exits.push_back(glm::ivec2(i, j));

  // ensure exit points of existing streams are considered
  for (const auto &stream : existing_streams)
  {
    if (!stream.empty())
    {
      const auto &last_pt = stream.back();
      glm::ivec2  ij_exit(
          std::clamp(static_cast<int>(std::round(last_pt.x * (shape.x - 1.f))),
                     0,
                     shape.x - 1),
          std::clamp(static_cast<int>(std::round(last_pt.y * (shape.y - 1.f))),
                     0,
                     shape.y - 1));

      if (std::find(ij_exits.begin(), ij_exits.end(), ij_exit) ==
          ij_exits.end())
      {
        ij_exits.push_back(ij_exit);
      }
    }
  }

  // fallback to all boundary cells if no exit was detected
  if (ij_exits.empty())
  {
    for (int i = 0; i < shape.x; ++i)
    {
      ij_exits.push_back(glm::ivec2(i, 0));
      ij_exits.push_back(glm::ivec2(i, shape.y - 1));
    }
    for (int j = 1; j < shape.y - 1; ++j)
    {
      ij_exits.push_back(glm::ivec2(0, j));
      ij_exits.push_back(glm::ivec2(shape.x - 1, j));
    }
  }

  // if favoring existing streams, compute node cost multipliers directly
  // to attract new flow paths into existing riverbeds without modifying z
  Array  weights;
  Array *p_weights = nullptr;

  if (!existing_streams.empty())
  {
    weights = Array(shape, 1.0f);

    for (const auto &stream : existing_streams)
    {
      if (stream.empty()) continue;

      for (size_t k = 0; k < stream.size(); ++k)
      {
        int pi = std::clamp(
            static_cast<int>(std::round(stream[k].x * (shape.x - 1.f))),
            0,
            shape.x - 1);
        int pj = std::clamp(
            static_cast<int>(std::round(stream[k].y * (shape.y - 1.f))),
            0,
            shape.y - 1);

        auto stamp_attraction = [&](int ci, int cj)
        {
          for (int di = -valley_radius; di <= valley_radius; ++di)
          {
            for (int dj = -valley_radius; dj <= valley_radius; ++dj)
            {
              int ni = ci + di;
              int nj = cj + dj;

              if (ni >= 0 && ni < shape.x && nj >= 0 && nj < shape.y)
              {
                float d = std::sqrt(static_cast<float>(di * di + dj * dj));
                if (d <= static_cast<float>(valley_radius))
                {
                  float falloff = std::max(0.f, 1.f - valley_factor * d);
                  float w = std::max(0.01f, 1.f - 0.9f * falloff);
                  weights(ni, nj) = std::min(weights(ni, nj), w);
                }
              }
            }
          }
        };

        stamp_attraction(pi, pj);

        if (k + 1 < stream.size())
        {
          int qi = std::clamp(
              static_cast<int>(std::round(stream[k + 1].x * (shape.x - 1.f))),
              0,
              shape.x - 1);
          int qj = std::clamp(
              static_cast<int>(std::round(stream[k + 1].y * (shape.y - 1.f))),
              0,
              shape.y - 1);

          int di = std::abs(qi - pi);
          int dj = std::abs(qj - pj);
          int n_steps = std::max(di, dj);

          for (int s = 1; s <= n_steps; ++s)
          {
            float t = static_cast<float>(s) / static_cast<float>(n_steps);
            int   ci = std::clamp(
                static_cast<int>(std::round(pi + t * (qi - pi))),
                0,
                shape.x - 1);
            int cj = std::clamp(
                static_cast<int>(std::round(pj + t * (qj - pj))),
                0,
                shape.y - 1);

            stamp_attraction(ci, cj);
          }
        }
      }
    }

    p_weights = &weights;
  }

  std::vector<std::vector<int>> i_path_list;
  std::vector<std::vector<int>> j_path_list;

  find_path_dijkstra(z,
                     ij_start,
                     ij_exits,
                     i_path_list,
                     j_path_list,
                     elevation_ratio,
                     distance_exponent,
                     upward_penalization,
                     nullptr,
                     p_weights);

  // keep the path with the minimum upward cumulated elevation on z
  size_t kmin = 0;
  float  dz_cum_min = std::numeric_limits<float>::max();

  for (size_t k = 0; k < i_path_list.size(); k++)
  {
    if (i_path_list[k].empty()) continue;

    float dz_cum = 0.f;
    for (size_t r = 0; r < i_path_list[k].size() - 1; r++)
    {
      float dz = z(i_path_list[k][r + 1], j_path_list[k][r + 1]) -
                 z(i_path_list[k][r], j_path_list[k][r]);
      if (dz > 0.f) dz_cum += dz;
    }

    if (dz_cum < dz_cum_min)
    {
      dz_cum_min = dz_cum;
      kmin = k;
    }
  }

  if (i_path_list.empty() || i_path_list[kmin].empty()) return Path();

  // output as a Path object (assuming a unit square bounding box)
  size_t             npts = i_path_list[kmin].size();
  std::vector<float> x(npts), y(npts), v(npts);

  for (size_t r = 0; r < i_path_list[kmin].size(); r++)
  {
    x[r] = (float)i_path_list[kmin][r] / (shape.x - 1.f);
    y[r] = (float)j_path_list[kmin][r] / (shape.y - 1.f);
    v[r] = z(i_path_list[kmin][r], j_path_list[kmin][r]);
  }

  Path path(x, y, v);

  if (truncate_at_intersection && !existing_streams.empty())
    path = truncate_at_first_intersection(path, existing_streams);

  return path;
}

namespace
{

// Vertex of the mesh the closest to a position.
size_t find_nearest_vertex(const std::vector<glm::vec3> &pts, glm::vec2 xy)
{
  size_t idx = 0;
  float  min_dist2 = std::numeric_limits<float>::max();

  for (size_t i = 0; i < pts.size(); ++i)
  {
    float dx = pts[i].x - xy.x;
    float dy = pts[i].y - xy.y;
    float d2 = dx * dx + dy * dy;

    if (d2 < min_dist2)
    {
      min_dist2 = d2;
      idx = i;
    }
  }

  return idx;
}

// Exit points along the boundary (convex hull): local minima of the elevation.
std::vector<size_t> find_boundary_exits(const TerrainTriMesh &mesh)
{
  const auto &points = mesh.get_points();
  const auto &convex_hull = mesh.get_convex_hull();

  std::vector<size_t> exits;
  const size_t        hull_size = convex_hull.size();

  for (size_t k = 0; k < hull_size; ++k)
  {
    size_t prev_k = (k + hull_size - 1) % hull_size;
    size_t next_k = (k + 1) % hull_size;

    size_t curr_idx = convex_hull[k];
    size_t prev_idx = convex_hull[prev_k];
    size_t next_idx = convex_hull[next_k];

    float z_curr = points[curr_idx].z;
    float z_prev = points[prev_idx].z;
    float z_next = points[next_idx].z;

    // local minimum along the boundary
    if (z_curr <= z_prev && z_curr <= z_next)
    {
      exits.push_back(curr_idx);
    }
  }

  return exits;
}

// Ensures the boundary exit of an existing stream is part of the exits.
void add_stream_exit(const TerrainTriMesh &mesh,
                     const Path           &stream,
                     std::vector<size_t>  &exits)
{
  if (stream.empty()) return;

  const auto &points = mesh.get_points();
  const auto &convex_hull = mesh.get_convex_hull();

  const auto &last_pt = stream.back();
  float       min_d2 = std::numeric_limits<float>::max();
  size_t      closest_hull_idx = convex_hull[0];

  for (size_t h_idx : convex_hull)
  {
    float dx = points[h_idx].x - last_pt.x;
    float dy = points[h_idx].y - last_pt.y;
    float d2 = dx * dx + dy * dy;

    if (d2 < min_d2)
    {
      min_d2 = d2;
      closest_hull_idx = h_idx;
    }
  }

  if (std::find(exits.begin(), exits.end(), closest_hull_idx) == exits.end())
  {
    exits.push_back(closest_hull_idx);
  }
}

// Lowers the cost multiplier of the vertices close to an existing stream, to
// attract the new flow paths into the existing riverbeds. The multipliers of
// several streams combine with a minimum: they can be applied one stream after
// the other, in any order.
void apply_stream_attraction(const std::vector<glm::vec3> &points,
                             const Path                   &stream,
                             float                         valley_radius,
                             float                         valley_factor,
                             std::vector<float>           &multipliers)
{
  if (stream.empty()) return;

  float thresh = valley_radius;
  float thresh2 = thresh * thresh;

  const int npoints = static_cast<int>(points.size());

  // each vertex is independent from the others
#pragma omp parallel for if (!in_concurrent_tile_worker())
  for (int i = 0; i < npoints; ++i)
  {
    float min_d2 = std::numeric_limits<float>::max();

    for (size_t k = 0; k < stream.size(); ++k)
    {
      float dx = points[i].x - stream[k].x;
      float dy = points[i].y - stream[k].y;
      float d2 = dx * dx + dy * dy;

      if (d2 < min_d2) min_d2 = d2;

      if (k + 1 < stream.size())
      {
        float sx = stream[k + 1].x - stream[k].x;
        float sy = stream[k + 1].y - stream[k].y;
        float seg_len2 = sx * sx + sy * sy;

        if (seg_len2 > 1e-12f)
        {
          float t = ((points[i].x - stream[k].x) * sx +
                     (points[i].y - stream[k].y) * sy) /
                    seg_len2;
          t = std::clamp(t, 0.f, 1.f);
          float px = stream[k].x + t * sx;
          float py = stream[k].y + t * sy;
          float dist2 = (points[i].x - px) * (points[i].x - px) +
                        (points[i].y - py) * (points[i].y - py);

          if (dist2 < min_d2) min_d2 = dist2;
        }
      }
    }

    if (min_d2 < thresh2)
    {
      float d = std::sqrt(min_d2);
      float falloff = std::max(0.f, 1.f - (d / thresh) * valley_factor * 2.f);
      float w = std::max(0.01f, 1.f - 0.9f * falloff);
      multipliers[i] = std::min(multipliers[i], w);
    }
  }
}

TerrainTriMesh::MeshPathCostConfig make_flow_stream_config(
    float elevation_ratio,
    float distance_exponent,
    float upward_penalization,
    bool  favor_domain_center)
{
  TerrainTriMesh::MeshPathCostConfig config;
  config.metric = TerrainTriMesh::MeshPathCostConfig::Metric::HYDROLOGICAL;
  config.elevation_ratio = elevation_ratio;
  config.distance_exponent = distance_exponent;
  config.upward_penalization = upward_penalization;
  config.domain_center_weight = favor_domain_center ? 1.f : 0.f;
  return config;
}

// Shortest paths from the start vertex with the hydrological metric, keeping
// the path to the exit with the minimal upward cumulated elevation.
Path flow_stream_to_exits(const TerrainTriMesh      &mesh,
                          size_t                     start_vertex_index,
                          const std::vector<size_t> &exits,
                          const TerrainTriMesh::MeshPathCostConfig &config,
                          const std::vector<Path> &existing_streams,
                          bool                     truncate_at_intersection)
{
  const auto &points = mesh.get_points();

  TerrainTriMesh::ShortestPathResult result = mesh.compute_shortest_paths(
      start_vertex_index,
      config);

  // reconstruct path to each exit and pick the one with minimal upward
  // cumulated elevation
  float               min_cum_upward = std::numeric_limits<float>::max();
  std::vector<size_t> best_path;

  for (size_t exit_idx : exits)
  {
    std::vector<size_t> path_indices = mesh.reconstruct_path(start_vertex_index,
                                                             exit_idx,
                                                             result);

    if (path_indices.empty()) continue;

    // compute cumulative upward elevation along the path
    float cum_upward = 0.f;

    for (size_t i = 0; i < path_indices.size() - 1; ++i)
    {
      float dz = points[path_indices[i + 1]].z - points[path_indices[i]].z;

      if (dz > 0.f) cum_upward += dz;
    }

    if (cum_upward < min_cum_upward)
    {
      min_cum_upward = cum_upward;
      best_path = std::move(path_indices);
    }
  }

  if (best_path.empty()) return Path();

  std::vector<Point> path_points;
  path_points.reserve(best_path.size());

  for (size_t v_idx : best_path)
  {
    const auto &p = points[v_idx];
    path_points.emplace_back(p.x, p.y, p.z);
  }

  Path path(path_points);
  path.enforce_monotonic_values(true);

  if (truncate_at_intersection && !existing_streams.empty())
    path = truncate_at_first_intersection(path, existing_streams);

  return path;
}

// Flow paths of a list of sources on a single mesh, each stream being
// attracted by the previous ones (favor_stream_merging): the same paths as
// flow_stream() called for each source with the streams found so far.
std::vector<Path> trace_flow_streams(const TerrainTriMesh         &mesh,
                                     const std::vector<glm::vec2> &xy_starts,
                                     float elevation_ratio,
                                     float distance_exponent,
                                     float upward_penalization,
                                     bool  favor_domain_center,
                                     bool  favor_stream_merging,
                                     float valley_radius,
                                     float valley_factor,
                                     bool  truncate_at_intersection)
{
  std::vector<Path> streams;

  if (mesh.size() == 0 || mesh.get_convex_hull().empty()) return streams;

  const auto &points = mesh.get_points();
  const auto &convex_hull = mesh.get_convex_hull();

  streams.reserve(xy_starts.size());

  // the exits and the cost multipliers only depend on the streams found so
  // far: they are updated with each new stream instead of being rebuilt from
  // the whole list for every source
  std::vector<size_t> exits = find_boundary_exits(mesh);

  TerrainTriMesh::MeshPathCostConfig config = make_flow_stream_config(
      elevation_ratio,
      distance_exponent,
      upward_penalization,
      favor_domain_center);

  const std::vector<Path> no_streams;

  for (const auto &xy_start : xy_starts)
  {
    const size_t start_idx = find_nearest_vertex(points, xy_start);

    Path path = flow_stream_to_exits(mesh,
                                     start_idx,
                                     exits.empty() ? convex_hull : exits,
                                     config,
                                     favor_stream_merging ? streams
                                                          : no_streams,
                                     truncate_at_intersection);

    if (path.size() < 2) continue;

    if (favor_stream_merging)
    {
      add_stream_exit(mesh, path, exits);

      if (config.vertex_cost_multipliers.empty())
        config.vertex_cost_multipliers.assign(points.size(), 1.0f);

      apply_stream_attraction(points,
                              path,
                              valley_radius,
                              valley_factor,
                              config.vertex_cost_multipliers);
    }

    streams.push_back(std::move(path));
  }

  return streams;
}

} // namespace

Path flow_stream(const TerrainTriMesh    &mesh,
                 glm::vec2                xy_start,
                 float                    elevation_ratio,
                 float                    distance_exponent,
                 float                    upward_penalization,
                 bool                     favor_domain_center,
                 const std::vector<Path> &existing_streams,
                 float                    valley_radius,
                 float                    valley_factor,
                 bool                     truncate_at_intersection)
{
  if (mesh.size() == 0) return Path();

  // find nearest vertex to starting position
  const size_t start_idx = find_nearest_vertex(mesh.get_points(), xy_start);

  return flow_stream(mesh,
                     start_idx,
                     elevation_ratio,
                     distance_exponent,
                     upward_penalization,
                     favor_domain_center,
                     existing_streams,
                     valley_radius,
                     valley_factor,
                     truncate_at_intersection);
}

Path flow_stream(const TerrainTriMesh    &mesh,
                 size_t                   start_vertex_index,
                 float                    elevation_ratio,
                 float                    distance_exponent,
                 float                    upward_penalization,
                 bool                     favor_domain_center,
                 const std::vector<Path> &existing_streams,
                 float                    valley_radius,
                 float                    valley_factor,
                 bool                     truncate_at_intersection)
{
  if (mesh.size() == 0 || start_vertex_index >= mesh.size()) return Path();

  const auto &points = mesh.get_points();
  const auto &convex_hull = mesh.get_convex_hull();

  if (convex_hull.empty()) return Path();

  // find exit points along the boundary (convex hull)
  std::vector<size_t> exits = find_boundary_exits(mesh);

  // ensure boundary exits of existing streams are considered
  for (const auto &stream : existing_streams)
    add_stream_exit(mesh, stream, exits);

  // fallback to all boundary vertices if no local dip was detected
  if (exits.empty())
  {
    exits = convex_hull;
  }

  // --- Compute shortest paths using TerrainTriMesh hydrological metric

  TerrainTriMesh::MeshPathCostConfig config = make_flow_stream_config(
      elevation_ratio,
      distance_exponent,
      upward_penalization,
      favor_domain_center);

  if (!existing_streams.empty())
  {
    config.vertex_cost_multipliers.assign(points.size(), 1.0f);

    for (const auto &stream : existing_streams)
      apply_stream_attraction(points,
                              stream,
                              valley_radius,
                              valley_factor,
                              config.vertex_cost_multipliers);
  }

  return flow_stream_to_exits(mesh,
                              start_vertex_index,
                              exits,
                              config,
                              existing_streams,
                              truncate_at_intersection);
}

} // namespace hmap

namespace hmap::va
{

namespace
{

// Random terrain mesh of the whole heightmap (collective over the tiles).
TerrainTriMesh generate_random_mesh(const ComputeMode  &cm,
                                    const VirtualArray &z,
                                    size_t              control_points_count,
                                    std::uint32_t       seed)
{
  TerrainTriMesh mesh;

  hmap::for_each_tile(
      {&z},
      {},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>,
          const hmap::UvTile &region,
          ICommunicator      &comm)
      {
        auto [pa_z] = unpack<1>(p_arrays_in);

        TerrainTriMesh tile_mesh =
            hmap::generate_terrain_tri_mesh_from_heightmap_random(
                *pa_z,
                control_points_count,
                seed,
                region,
                &comm);

        if (comm.rank() == 0) mesh = std::move(tile_mesh);
      },
      cm);

  return mesh;
}

} // namespace

Path flow_stream(const ComputeMode       &cm,
                 const VirtualArray      &z,
                 glm::vec2                start,
                 std::uint32_t            seed,
                 size_t                   control_points_count,
                 float                    elevation_ratio,
                 float                    distance_exponent,
                 float                    upward_penalization,
                 bool                     favor_domain_center,
                 const std::vector<Path> &existing_streams,
                 float                    valley_radius,
                 float                    valley_factor,
                 bool                     truncate_at_intersection)
{
  const TerrainTriMesh mesh = generate_random_mesh(cm,
                                                   z,
                                                   control_points_count,
                                                   seed);

  return hmap::flow_stream(mesh,
                           start,
                           elevation_ratio,
                           distance_exponent,
                           upward_penalization,
                           favor_domain_center,
                           existing_streams,
                           valley_radius,
                           valley_factor,
                           truncate_at_intersection);
}

std::vector<Path> flow_streams(const ComputeMode            &cm,
                               const VirtualArray           &z,
                               const std::vector<glm::vec2> &starts,
                               std::uint32_t                 seed,
                               size_t control_points_count,
                               float  elevation_ratio,
                               float  distance_exponent,
                               float  upward_penalization,
                               bool   favor_domain_center,
                               bool   favor_stream_merging,
                               float  valley_radius,
                               float  valley_factor,
                               bool   truncate_at_intersection)
{
  if (starts.empty()) return {};

  // the mesh is the same for every source: build it once
  const TerrainTriMesh mesh = generate_random_mesh(cm,
                                                   z,
                                                   control_points_count,
                                                   seed);

  return hmap::trace_flow_streams(mesh,
                                  starts,
                                  elevation_ratio,
                                  distance_exponent,
                                  upward_penalization,
                                  favor_domain_center,
                                  favor_stream_merging,
                                  valley_radius,
                                  valley_factor,
                                  truncate_at_intersection);
}

} // namespace hmap::va
