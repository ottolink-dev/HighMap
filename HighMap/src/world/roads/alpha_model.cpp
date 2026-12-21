/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <glm/vec2.hpp>

#include "highmap/array.hpp"
#include "highmap/geometry/cloud.hpp"
#include "highmap/geometry/graph.hpp"
#include "highmap/geometry/point.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/world/roads.hpp"

namespace hmap
{

namespace
{

// bit-level finiteness check that remains valid under -ffast-math
bool is_finite_float(float val) noexcept
{
  std::uint32_t bits;
  std::memcpy(&bits, &val, sizeof(float));
  return (bits & 0x7F800000u) != 0x7F800000u;
}

} // namespace

Graph generate_network_alpha_model(const std::vector<float> &xc,
                                   const std::vector<float> &yc,
                                   const std::vector<float> &size,
                                   const BBox2D             &bbox,
                                   const Array              &z,
                                   std::uint32_t             seed,
                                   float                     alpha,
                                   int                       n_dummy_nodes,
                                   float                     dz_weight,
                                   const Array              *p_weight)
{
  // --- Input validation

  if (!validate_non_empty(z)) return Graph();
  if (!validate_min_size(xc, 2, "xc")) return Graph();

  if (xc.size() != yc.size() || xc.size() != size.size())
  {
    hmap::log::warn("Mismatched city vector sizes: xc={}, yc={}, size={}",
                    xc.size(),
                    yc.size(),
                    size.size());
    return Graph();
  }

  if (p_weight && !validate_same_shape(z, *p_weight)) return Graph();

  if (n_dummy_nodes < 0)
  {
    hmap::log::warn("n_dummy_nodes must be non-negative (got {})",
                    n_dummy_nodes);
    return Graph();
  }

  if (!is_finite_float(alpha) || alpha < 0.f || !is_finite_float(dz_weight) ||
      dz_weight < 0.f)
  {
    hmap::log::warn(
        "alpha ({}) and dz_weight ({}) must be finite and non-negative",
        alpha,
        dz_weight);
    return Graph();
  }

  if (!is_finite_float(bbox.min.x) || !is_finite_float(bbox.max.x) ||
      !is_finite_float(bbox.min.y) || !is_finite_float(bbox.max.y) ||
      bbox.max.x <= bbox.min.x || bbox.max.y <= bbox.min.y)
  {
    hmap::log::warn("Invalid bounding box: [{}, {}] x [{}, {}]",
                    bbox.min.x,
                    bbox.max.x,
                    bbox.min.y,
                    bbox.max.y);
    return Graph();
  }

  const size_t nc = xc.size();

  for (size_t k = 0; k < nc; ++k)
  {
    if (!is_finite_float(xc[k]) || !is_finite_float(yc[k]) ||
        !is_finite_float(size[k]))
    {
      hmap::log::warn("Non-finite city data at index {}", k);
      return Graph();
    }
  }

  // --- Tessellation: add dummy nodes and build Delaunay mesh

  Cloud cloud;

  if (n_dummy_nodes > 0)
  {
    const glm::vec2 jitter_amount = {0.5f, 0.5f};
    const glm::vec2 stagger_ratio = {0.f, 0.f};

    Cloud dummy_cloud = random_cloud_jittered(
        static_cast<size_t>(n_dummy_nodes),
        jitter_amount,
        stagger_ratio,
        seed,
        bbox);

    // discard dummy nodes that coincide with a city so Delaunay keeps all
    // cities connected
    constexpr float dup_eps_sq = 1e-12f;

    cloud.reserve(dummy_cloud.size() + nc);

    for (const auto &p : dummy_cloud)
    {
      bool overlaps_city = false;

      for (size_t k = 0; k < nc; ++k)
      {
        float dx = p.x - xc[k];
        float dy = p.y - yc[k];

        if (dx * dx + dy * dy <= dup_eps_sq)
        {
          overlaps_city = true;
          break;
        }
      }

      if (!overlaps_city) cloud.push_back(p);
    }
  }
  else
  {
    cloud.reserve(nc);
  }

  for (size_t k = 0; k < nc; ++k)
    cloud.emplace_back(xc[k], yc[k], 0.f);

  Graph graph;

  if (cloud.size() == 2)
  {
    graph = Graph(cloud);
    graph.add_edge(0, 1);
  }
  else
  {
    try
    {
      graph = cloud.to_graph_delaunay();
    }
    catch (const std::runtime_error &e)
    {
      hmap::log::warn("Delaunay triangulation failed: {}", e.what());
      return Graph();
    }
  }

  graph.set_values_from_array(z, bbox);

  // --- Edge weights

  std::vector<float> local_weight;

  if (p_weight != nullptr)
    local_weight = interpolate_values_from_array(graph, *p_weight, bbox);

  for (size_t k = 0; k < graph.num_edges(); ++k)
  {
    Edge  e = graph.get_edge(k);
    float dz = graph[e.u].v - graph[e.v].v;
    float w = e.weight + std::abs(dz) * dz_weight;

    if (!local_weight.empty()) w += local_weight[e.u] + local_weight[e.v];

    graph.set_edge_weight(k, std::max(w, 0.f));
  }

  // --- Demand-ordered routing with alpha discount

  struct CityTrip
  {
    int   i;
    int   j;
    float demand;
  };

  const size_t          n_trips = nc * (nc - 1) / 2;
  std::vector<CityTrip> trips;
  trips.reserve(n_trips);

  for (size_t i = 0; i < nc; ++i)
  {
    for (size_t j = i + 1; j < nc; ++j)
    {
      float dx = xc[i] - xc[j];
      float dy = yc[i] - yc[j];
      float dist_sq = dx * dx + dy * dy;

      trips.push_back({static_cast<int>(i),
                       static_cast<int>(j),
                       size[i] * size[j] / (1.f + dist_sq)});
    }
  }

  // start with the most important connections
  std::stable_sort(trips.begin(),
                   trips.end(),
                   [](const CityTrip &a, const CityTrip &b)
                   { return a.demand > b.demand; });

  const size_t     city_offset = graph.size() - nc;
  std::vector<int> edge_usage(graph.num_edges(), 0);

  for (const auto &trip : trips)
  {
    int i0 = static_cast<int>(city_offset) + trip.i;
    int j0 = static_cast<int>(city_offset) + trip.j;

    // shortest path between the two cities (i0 and j0)
    std::vector<int> path = graph.dijkstra(i0, j0);

    if (path.size() < 2) continue;

    // update road usage and discount edge weight on first activation
    for (size_t i = 0; i < path.size() - 1; ++i)
    {
      int u = path[i];
      int v = path[i + 1];

      for (const auto &nbr : graph.neighbors(u))
      {
        if (nbr.target == v)
        {
          const size_t edge_idx = static_cast<size_t>(nbr.edge_index);
          edge_usage[edge_idx] += 1;

          if (edge_usage[edge_idx] == 1)
            graph.set_edge_weight(edge_idx, nbr.weight * alpha);

          break;
        }
      }
    }
  }

  // --- Extract active road network and remove orphan points

  Graph network = Graph(graph.get_x(), graph.get_y());

  const auto &edges = graph.get_edges();

  for (size_t k = 0; k < edges.size(); ++k)
  {
    if (edge_usage[k] > 0)
      network.add_edge(edges[k].u,
                       edges[k].v,
                       static_cast<float>(edge_usage[k]));
  }

  // store city size in node value (0 for non-city nodes)
  for (size_t k = 0; k < nc; ++k)
    network[city_offset + k].v = size[k];

  // final clean-up
  network = network.remove_orphan_points();

  return network;
}

} // namespace hmap
