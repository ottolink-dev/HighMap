/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/math/core.hpp"
#include "highmap/terrain_tri_mesh.hpp"
#include "highmap/world/flora/forest.hpp"
#include "highmap/world/flora/forest_growth.hpp"
#include "highmap/world/flora/species.hpp"
#include "highmap/world/flora/tree.hpp"

#include "flora_internal.hpp"

#include <numbers>

namespace hmap
{

Forest grow_forest_competition_voronoi(
    const Forest               &forest,
    const std::vector<Species> &species,
    const InteractionMatrix    &competition_matrix,
    const Array                &max_radius_scale,
    float                       max_radius_scale_strength,
    bool                        prune_unviable,
    const BBox2D               &bbox)
{
  if (forest.empty()) return Forest();

  const ForestScaleSampler sampler(max_radius_scale,
                                   max_radius_scale_strength,
                                   bbox);
  const SpeciesLookup      lookup(species);

  // if fewer than 3 trees, triangulation cannot form triangles
  if (forest.size() < 3)
  {
    return flora_internal::clamp_forest_radii(forest, lookup, sampler);
  }

  // --- Build 3D points for Delaunay triangulation (TerrainTriMesh)

  std::vector<glm::vec3> points;
  points.reserve(forest.size());

  for (const auto &tree : forest)
  {
    if (!std::isfinite(tree.position.x) || !std::isfinite(tree.position.y))
    {
      return flora_internal::clamp_forest_radii(forest, lookup, sampler);
    }

    points.push_back(glm::vec3(tree.position.x, tree.position.y, 0.0f));
  }

  std::vector<float> vertex_areas;
  bool               triangulation_failed = false;

  try
  {
    const TerrainTriMesh mesh(points);

    if (mesh.get_triangles().empty())
    {
      triangulation_failed = true;
    }
    else
    {
      vertex_areas = mesh.get_vertex_areas(false);
    }
  }
  catch (const std::exception &)
  {
    triangulation_failed = true;
  }

  if (triangulation_failed || vertex_areas.size() != forest.size())
  {
    return flora_internal::clamp_forest_radii(forest, lookup, sampler);
  }

  // --- Compute potential growing space and radii

  std::vector<Tree> result;
  result.reserve(forest.size());

  const float inv_pi = 1.0f / std::numbers::pi_v<float>;

  for (size_t i = 0; i < forest.size(); ++i)
  {
    const Tree   &tree = forest[i];
    const Species sp_i = lookup.get(tree);

    // determine species competition factor alpha
    const float alpha = lookup.get_alpha(sp_i, sp_i.id, competition_matrix);

    // territory area and unconstrained equivalent radius
    const float area_i = std::isfinite(vertex_areas[i])
                             ? std::max(0.0f, vertex_areas[i])
                             : 0.0f;
    const float r_raw = std::sqrt(area_i * inv_pi);

    // scale max_radius locally if array is provided
    const float s = sampler.sample(tree.position.x, tree.position.y);
    const float r_max_eff = std::max(sp_i.radius_min,
                                     lerp(sp_i.radius_min, sp_i.radius_max, s));

    // estimated crown radius
    const float r_est = alpha * r_raw;

    // cull choked plant
    if (prune_unviable && r_est < sp_i.radius_min) continue;

    Tree grown_tree = tree;
    grown_tree.radius = std::clamp(r_est, sp_i.radius_min, r_max_eff);
    result.push_back(grown_tree);
  }

  Forest grown_forest(std::move(result));

  // avoid re-pruning Voronoi-viable trees with the nearest-neighbor heuristic
  if (prune_unviable) grown_forest.prune_collisions();

  return grown_forest;
}

} // namespace hmap
