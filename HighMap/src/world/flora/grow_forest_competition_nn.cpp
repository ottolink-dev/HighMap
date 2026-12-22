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

Forest grow_forest_competition_nn(const Forest               &forest,
                                  const std::vector<Species> &species,
                                  const InteractionMatrix &competition_matrix,
                                  const Array             &max_radius_scale,
                                  float         max_radius_scale_strength,
                                  bool          prune_unviable,
                                  const BBox2D &bbox)
{
  if (forest.empty()) return Forest();

  const ForestScaleSampler sampler(max_radius_scale,
                                   max_radius_scale_strength,
                                   bbox);
  const SpeciesLookup      lookup(species);

  // if only 1 tree, clamp according to its species if available
  if (forest.size() == 1)
  {
    return Forest(std::vector<Tree>{
        flora_internal::clamp_tree_radius(forest[0], lookup, sampler)});
  }

  // --- Build 2D point list for nearest neighbor query

  const auto points = flora_internal::to_ps_points_2d(forest);
  const auto neighbors_idx = ps::nearest_neighbors_indices(points, 1);

  std::vector<Tree> result;
  result.reserve(forest.size());

  for (size_t i = 0; i < forest.size(); ++i)
  {
    const Tree   &tree = forest[i];
    const Species sp_i = lookup.get(tree);

    // find distance to closest neighbor
    const size_t neighbor_idx = neighbors_idx[i].empty() ? i
                                                         : neighbors_idx[i][0];
    const Tree  &neighbor_tree = forest[neighbor_idx];

    const float dx = tree.position.x - neighbor_tree.position.x;
    const float dy = tree.position.y - neighbor_tree.position.y;
    const float d_nn = std::sqrt(dx * dx + dy * dy);

    // determine pairwise competition factor alpha
    const float alpha = lookup.get_alpha(sp_i,
                                         neighbor_tree.class_id,
                                         competition_matrix);

    // scale max_radius locally if array is provided
    const float s = sampler.sample(tree.position.x, tree.position.y);
    const float r_max_eff = std::max(sp_i.radius_min,
                                     lerp(sp_i.radius_min, sp_i.radius_max, s));

    // estimated crown radius
    const float r_est = alpha * d_nn;

    // cull choked plant
    if (prune_unviable && r_est < sp_i.radius_min) continue;

    Tree grown_tree = tree;
    grown_tree.radius = std::clamp(r_est, sp_i.radius_min, r_max_eff);
    result.push_back(grown_tree);
  }

  return Forest(std::move(result));
}

} // namespace hmap
