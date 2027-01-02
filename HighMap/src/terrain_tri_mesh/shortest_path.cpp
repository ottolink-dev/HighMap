/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <utility>
#include <vector>

#include "highmap/terrain_tri_mesh.hpp"

namespace hmap
{

namespace
{

inline float compute_mesh_edge_cost(
    const std::vector<glm::vec3>             &points,
    size_t                                    v,
    const TerrainTriMesh::Neighbor           &nb,
    const TerrainTriMesh::MeshPathCostConfig &config,
    float                                     min_z,
    float                                     inv_span)
{
  const size_t nb_idx = nb.index;
  float        edge_cost = 0.f;

  switch (config.metric)
  {
  case TerrainTriMesh::MeshPathCostConfig::Metric::EUCLIDEAN_2D:
  {
    edge_cost = nb.distance2d;
    break;
  }

  case TerrainTriMesh::MeshPathCostConfig::Metric::SYMMETRIC_Z:
  {
    float dz = std::abs(points[v].z - points[nb_idx].z) * inv_span;
    float z_avg = 0.5f * (points[v].z + points[nb_idx].z - 2.f * min_z) *
                  inv_span;
    edge_cost = nb.distance2d * (1e-3f + config.elevation_weight * z_avg) + dz;
    break;
  }

  case TerrainTriMesh::MeshPathCostConfig::Metric::HYDROLOGICAL:
  {
    float dz = points[nb_idx].z - points[v].z;
    edge_cost = (1.f - config.elevation_ratio) * nb.distance2d;

    if (dz > 0.f)
    {
      float dz_pow = 0.f;
      if (config.distance_exponent == 1.f)
        dz_pow = dz;
      else if (config.distance_exponent == 2.f)
        dz_pow = dz * dz;
      else
        dz_pow = std::pow(dz, config.distance_exponent);

      edge_cost += config.upward_penalization * dz_pow;
    }
    else
    {
      edge_cost += std::abs(dz);
    }

    edge_cost += config.elevation_ratio * std::max(0.f, dz);
    break;
  }
  }

  if (config.domain_center_weight > 0.f)
  {
    const auto &np = points[nb_idx];
    float       dist_border = std::min({np.x, 1.f - np.x, np.y, 1.f - np.y});
    dist_border = std::clamp(dist_border, 0.f, 0.5f);

    // penalty is highest at boundary (1.0) and 0 at center
    float penalty = 1.f - 2.f * dist_border;
    edge_cost += config.domain_center_weight * penalty * nb.distance2d;
  }

  if (!config.vertex_cost_multipliers.empty() &&
      nb_idx < config.vertex_cost_multipliers.size())
  {
    edge_cost *= config.vertex_cost_multipliers[nb_idx];
  }

  return edge_cost;
}

} // namespace

TerrainTriMesh::ShortestPathResult TerrainTriMesh::compute_shortest_paths(
    const std::vector<std::pair<size_t, float>> &sources,
    const MeshPathCostConfig                    &config) const
{
  constexpr size_t INVALID = std::numeric_limits<size_t>::max();

  ShortestPathResult result;

  const size_t n = points.size();

  float min_z = 0.f;
  float inv_span = 0.f;
  if (config.metric == MeshPathCostConfig::Metric::SYMMETRIC_Z)
  {
    glm::vec2 range = this->get_range_z();
    min_z = range.x;
    float span = range.y - range.x;
    inv_span = (span > 1e-7f) ? (1.f / span) : 0.f;
  }

  result.distance.assign(n, std::numeric_limits<float>::infinity());
  result.parent.assign(n, INVALID);

  using QueueNode = std::pair<float, size_t>;

  std::
      priority_queue<QueueNode, std::vector<QueueNode>, std::greater<QueueNode>>
          queue;

  for (const auto &[src, init_dist] : sources)
  {
    if (src >= n) continue;

    if (init_dist < result.distance[src])
    {
      result.distance[src] = init_dist;
      result.parent[src] = src;
      queue.emplace(init_dist, src);
    }
  }

  while (!queue.empty())
  {
    auto [dist, v] = queue.top();
    queue.pop();

    if (dist > result.distance[v]) continue;

    for (const Neighbor &nb : neighbors.adjacency[v])
    {
      size_t nb_idx = nb.index;
      float  edge_cost = compute_mesh_edge_cost(points,
                                               v,
                                               nb,
                                               config,
                                               min_z,
                                               inv_span);

      float new_dist = dist + edge_cost;

      if (new_dist < result.distance[nb_idx])
      {
        result.distance[nb_idx] = new_dist;
        result.parent[nb_idx] = v;

        queue.emplace(new_dist, nb_idx);
      }
    }
  }

  return result;
}

TerrainTriMesh::ShortestPathResult TerrainTriMesh::compute_shortest_paths(
    size_t                    start,
    const MeshPathCostConfig &config) const
{
  return compute_shortest_paths({{start, 0.f}}, config);
}

TerrainTriMesh::ShortestPathResult TerrainTriMesh::compute_shortest_paths(
    size_t start,
    bool   use_delta_z,
    float  elevation_weight,
    float  domain_center_weight) const
{
  MeshPathCostConfig config;
  config.metric = use_delta_z ? MeshPathCostConfig::Metric::SYMMETRIC_Z
                              : MeshPathCostConfig::Metric::EUCLIDEAN_2D;
  config.elevation_weight = elevation_weight;
  config.domain_center_weight = domain_center_weight;

  return compute_shortest_paths(start, config);
}

TerrainTriMesh::ShortestPathResult TerrainTriMesh::
    compute_shortest_paths_to_hull(bool  use_delta_z,
                                   float elevation_weight) const
{
  MeshPathCostConfig config;
  config.metric = use_delta_z ? MeshPathCostConfig::Metric::SYMMETRIC_Z
                              : MeshPathCostConfig::Metric::EUCLIDEAN_2D;
  config.elevation_weight = elevation_weight;

  std::vector<std::pair<size_t, float>> sources;
  sources.reserve(convex_hull.size());

  for (size_t v : convex_hull)
  {
    sources.emplace_back(v, 0.f);
  }

  return compute_shortest_paths(sources, config);
}

std::vector<size_t> TerrainTriMesh::reconstruct_path(
    size_t                    start,
    size_t                    end,
    const ShortestPathResult &result) const
{
  constexpr size_t INVALID = std::numeric_limits<size_t>::max();

  std::vector<size_t> path;

  if (end >= result.parent.size() || result.parent[end] == INVALID) return path;

  const size_t n = points.size();

  for (size_t v = end;; v = result.parent[v])
  {
    path.push_back(v);

    if (v == start) break;

    if (result.parent[v] == INVALID || result.parent[v] == v || path.size() > n)
    {
      return {};
    }
  }

  std::reverse(path.begin(), path.end());

  return path;
}

std::vector<size_t> TerrainTriMesh::shortest_path(
    size_t                    start,
    size_t                    end,
    const MeshPathCostConfig &config) const
{
  return shortest_path({{start, 0.f}}, {{end, 0.f}}, config);
}

std::vector<size_t> TerrainTriMesh::shortest_path(
    size_t start,
    size_t end,
    bool   use_delta_z,
    float  elevation_weight,
    float  domain_center_weight) const
{
  MeshPathCostConfig config;
  config.metric = use_delta_z ? MeshPathCostConfig::Metric::SYMMETRIC_Z
                              : MeshPathCostConfig::Metric::EUCLIDEAN_2D;
  config.elevation_weight = elevation_weight;
  config.domain_center_weight = domain_center_weight;

  return shortest_path(start, end, config);
}

std::vector<size_t> TerrainTriMesh::shortest_path(
    const std::vector<std::pair<size_t, float>> &sources,
    const std::vector<std::pair<size_t, float>> &targets,
    const MeshPathCostConfig                    &config) const
{
  constexpr size_t INVALID = std::numeric_limits<size_t>::max();
  const size_t     n = points.size();

  if (n == 0 || sources.empty() || targets.empty()) return {};

  float min_z = 0.f;
  float inv_span = 0.f;
  if (config.metric == MeshPathCostConfig::Metric::SYMMETRIC_Z)
  {
    glm::vec2 range = this->get_range_z();
    min_z = range.x;
    float span = range.y - range.x;
    inv_span = (span > 1e-7f) ? (1.f / span) : 0.f;
  }

  // target terminal costs (inf = not a target)
  std::vector<float> target_cost(n, std::numeric_limits<float>::infinity());
  for (const auto &[tgt, cost] : targets)
  {
    if (tgt < n) target_cost[tgt] = std::min(target_cost[tgt], cost);
  }

  std::vector<float>  distance(n, std::numeric_limits<float>::infinity());
  std::vector<size_t> parent(n, INVALID);

  using QueueNode = std::pair<float, size_t>;
  std::
      priority_queue<QueueNode, std::vector<QueueNode>, std::greater<QueueNode>>
          queue;

  for (const auto &[src, init_dist] : sources)
  {
    if (src >= n) continue;

    if (init_dist < distance[src])
    {
      distance[src] = init_dist;
      parent[src] = src;
      queue.emplace(init_dist, src);
    }
  }

  float  best_total_cost = std::numeric_limits<float>::infinity();
  size_t best_target = INVALID;

  while (!queue.empty())
  {
    auto [dist, v] = queue.top();
    queue.pop();

    if (dist > distance[v]) continue;

    // exact early exit: all target_cost >= 0 so no future node can improve
    if (dist >= best_total_cost) break;

    // skip zero-edge self-matches (e.g. shared corner between adjacent
    // boundaries)
    if (parent[v] != v &&
        target_cost[v] < std::numeric_limits<float>::infinity())
    {
      float total = dist + target_cost[v];
      if (total < best_total_cost)
      {
        best_total_cost = total;
        best_target = v;
      }
    }

    for (const Neighbor &nb : neighbors.adjacency[v])
    {
      size_t nb_idx = nb.index;
      float  edge_cost = compute_mesh_edge_cost(points,
                                               v,
                                               nb,
                                               config,
                                               min_z,
                                               inv_span);

      float new_dist = dist + edge_cost;

      if (new_dist < distance[nb_idx])
      {
        distance[nb_idx] = new_dist;
        parent[nb_idx] = v;

        queue.emplace(new_dist, nb_idx);
      }
    }
  }

  if (best_target == INVALID) return {};

  // reconstruct path back to the winning source (where parent[v] == v)
  std::vector<size_t> path;
  for (size_t v = best_target;; v = parent[v])
  {
    path.push_back(v);

    if (parent[v] == v) break;
    if (parent[v] == INVALID || path.size() > n) return {};
  }

  std::reverse(path.begin(), path.end());
  return path;
}

std::vector<size_t> TerrainTriMesh::path_to_hull(
    size_t                    start,
    const ShortestPathResult &result) const
{
  constexpr size_t INVALID = std::numeric_limits<size_t>::max();

  std::vector<size_t> path;

  if (start >= result.parent.size() || result.parent[start] == INVALID)
    return path;

  for (size_t v = start;; v = result.parent[v])
  {
    path.push_back(v);

    if (result.parent[v] == v) break;
  }

  return path;
}

std::vector<size_t> TerrainTriMesh::get_boundary_vertices(
    DomainBoundary boundary) const
{
  if (this->points.empty()) return {};

  constexpr float     eps = 1e-4f;
  std::vector<size_t> candidates;

  for (size_t i = 0; i < this->points.size(); ++i)
  {
    const auto &p = this->points[i];

    bool match = false;
    switch (boundary)
    {
    case BOUNDARY_LEFT: match = (p.x <= eps); break;

    case BOUNDARY_RIGHT: match = (p.x >= 1.f - eps); break;

    case BOUNDARY_BOTTOM: match = (p.y <= eps); break;

    case BOUNDARY_TOP: match = (p.y >= 1.f - eps); break;
    }

    if (match) candidates.push_back(i);
  }

  // fallback to convex hull vertices if none strictly matched
  if (candidates.empty())
  {
    if (!this->convex_hull.empty())
    {
      candidates = this->convex_hull;
    }
    else
    {
      candidates.resize(this->points.size());
      std::iota(candidates.begin(), candidates.end(), 0);
    }
  }

  // sort candidates along the boundary coordinate for consistent ordering
  if (boundary == BOUNDARY_LEFT || boundary == BOUNDARY_RIGHT)
  {
    std::sort(candidates.begin(),
              candidates.end(),
              [&](size_t a, size_t b)
              { return this->points[a].y < this->points[b].y; });
  }
  else
  {
    std::sort(candidates.begin(),
              candidates.end(),
              [&](size_t a, size_t b)
              { return this->points[a].x < this->points[b].x; });
  }

  return candidates;
}

size_t TerrainTriMesh::pick_mesh_boundary_vertex(DomainBoundary boundary,
                                                 std::uint32_t  seed,
                                                 bool favor_boundary_center,
                                                 bool favor_lower_elevation,
                                                 bool favor_sinks) const
{
  if (this->points.empty()) return 0;

  std::vector<size_t> candidates = this->get_boundary_vertices(boundary);
  const size_t        nc = candidates.size();
  if (nc == 0) return 0;
  if (nc == 1) return candidates[0];

  // find min and max elevation among candidates
  float min_z = this->points[candidates.front()].z;
  float max_z = min_z;
  for (size_t idx : candidates)
  {
    min_z = std::min(min_z, this->points[idx].z);
    max_z = std::max(max_z, this->points[idx].z);
  }

  const float        delta = max_z - min_z;
  std::vector<float> weights(nc, 1.f);

  for (size_t k = 0; k < nc; ++k)
  {
    size_t idx = candidates[k];

    if (favor_boundary_center)
    {
      float t = float(k) / float(nc - 1);
      weights[k] *= 4.f * t * (1.f - t);
    }

    if (favor_lower_elevation && delta > 1e-7f)
    {
      float z_norm = (this->points[idx].z - min_z) / delta;
      weights[k] *= std::exp(-6.f * z_norm);
    }

    if (favor_sinks)
    {
      float center_z = this->points[idx].z;
      float left_z = (k > 0) ? this->points[candidates[k - 1]].z : center_z;
      float right_z = (k + 1 < nc) ? this->points[candidates[k + 1]].z
                                   : center_z;

      if (center_z <= left_z && center_z <= right_z) weights[k] *= 4.f;
    }
  }

  // handle case where all weights sum to zero
  float sum_w = 0.f;
  for (float w : weights)
    sum_w += w;

  if (sum_w <= 1e-7f) return candidates[nc / 2];

  std::mt19937                    gen(seed);
  std::discrete_distribution<int> dist(weights.begin(), weights.end());

  return candidates[dist(gen)];
}

} // namespace hmap
