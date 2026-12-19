/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "point_sampler/metrics.hpp"

#include "highmap/array.hpp"
#include "highmap/math/core.hpp"
#include "highmap/world/flora/forest.hpp"
#include "highmap/world/flora/forest_growth.hpp"
#include "highmap/world/flora/species.hpp"
#include "highmap/world/flora/tree.hpp"

#include "flora_internal.hpp"

namespace hmap
{

Forest grow_forest_iterative(const Forest               &forest,
                             const std::vector<Species> &species,
                             size_t                      iterations,
                             float                       growth_rate,
                             const InteractionMatrix    &competition_matrix,
                             const Array                &max_radius_scale,
                             float         max_radius_scale_strength,
                             bool          prune_unviable,
                             const BBox2D &bbox,
                             const UvTile &region)
{
  if (forest.empty()) return Forest();

  const float rate = std::clamp(growth_rate, 0.0f, 1.0f);
  if (rate <= 1e-6f || iterations == 0) return forest;

  const float  width = bbox.max.x - bbox.min.x;
  const float  height = bbox.max.y - bbox.min.y;
  const BBox2D local_bbox(bbox.min.x + region.uv_rect.u_min * width,
                          bbox.min.x + region.uv_rect.u_max * width,
                          bbox.min.y + region.uv_rect.v_min * height,
                          bbox.min.y + region.uv_rect.v_max * height);

  const ForestScaleSampler sampler(max_radius_scale,
                                   max_radius_scale_strength,
                                   local_bbox);
  const SpeciesLookup      lookup(species);

  // if only 1 tree, clamp and return
  if (forest.size() == 1)
  {
    return Forest(std::vector<Tree>{
        flora_internal::clamp_tree_radius(forest[0], lookup, sampler)});
  }

  std::vector<Tree> current_trees(forest.begin(), forest.end());

  // --- Iterative growth and competition simulation loop

  for (size_t iter = 0; iter < iterations; ++iter)
  {
    if (current_trees.empty()) break;

    const auto points = flora_internal::to_ps_points_2d(current_trees);

    // query nearest neighbors (up to 8 neighbors)
    const size_t safe_k = std::min<size_t>(8, current_trees.size() - 1);
    const auto   neighbors_idx = ps::nearest_neighbors_indices(points, safe_k);

    std::vector<Tree> next_trees;
    next_trees.reserve(current_trees.size());

    float max_delta_r = 0.0f;

    for (size_t i = 0; i < current_trees.size(); ++i)
    {
      const Tree   &tree = current_trees[i];
      const Species sp_i = lookup.get(tree);

      // scale max radius locally from map
      const float s = sampler.sample(tree.position.x, tree.position.y);
      const float r_max_eff = std::max(
          sp_i.radius_min,
          lerp(sp_i.radius_min, sp_i.radius_max, s));

      // intrinsic potential growth increment
      const float growth_potential = rate * (r_max_eff - sp_i.radius_min);

      // --- Evaluate neighborhood competition

      float competition = 0.0f;

      for (size_t neighbor_idx : neighbors_idx[i])
      {
        const Tree &neighbor_tree = current_trees[neighbor_idx];
        const float dx = tree.position.x - neighbor_tree.position.x;
        const float dy = tree.position.y - neighbor_tree.position.y;
        const float dist = std::sqrt(dx * dx + dy * dy);

        const float alpha = lookup.get_alpha(sp_i,
                                             neighbor_tree.class_id,
                                             competition_matrix);

        // crown overlap / encroachment interaction
        const float crown_reach = tree.radius + neighbor_tree.radius;

        if (tree.radius <= 1e-6f)
        {
          if (dist < neighbor_tree.radius) competition = 1.0f;
        }
        else if (dist < crown_reach)
        {
          const float overlap = (crown_reach - dist) / tree.radius;
          competition += alpha * std::max(0.0f, overlap);
        }
      }

      const float comp_clamped = std::clamp(competition, 0.0f, 1.0f);

      // --- Update crown radius

      float r_new = tree.radius + growth_potential * (1.0f - comp_clamped);
      r_new = std::clamp(r_new, sp_i.radius_min, r_max_eff);

      max_delta_r = std::max(max_delta_r, std::abs(r_new - tree.radius));

      Tree grown_tree = tree;
      grown_tree.radius = r_new;
      next_trees.push_back(grown_tree);
    }

    current_trees = std::move(next_trees);

    // stop if system converged
    if (max_delta_r < 1e-5f) break;
  }

  Forest result(std::move(current_trees));

  if (prune_unviable) result.prune_unviable(species, true);

  return result;
}

} // namespace hmap
