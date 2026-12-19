/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "point_sampler/metrics.hpp"

#include "highmap/geometry/cloud.hpp"
#include "highmap/scatter/scatter_field.hpp"
#include "highmap/world/flora/forest.hpp"
#include "highmap/world/flora/forest_growth.hpp"
#include "highmap/world/flora/species.hpp"
#include "highmap/world/flora/tree.hpp"

#include "flora_internal.hpp"

namespace hmap
{

// --- Constructors

Forest::Forest(const std::vector<Tree> &trees) : ScatterField(trees)
{
}

Forest::Forest(std::vector<Tree> &&trees) noexcept
    : ScatterField(std::move(trees))
{
}

Forest::Forest(const ScatterField &field) : ScatterField(field)
{
}

Forest::Forest(ScatterField &&field) noexcept : ScatterField(std::move(field))
{
}

Forest::Forest(const Cloud &cloud, uint32_t species_id, float default_radius)
    : ScatterField(cloud, species_id, default_radius)
{
}

void Forest::prune_unviable(const std::vector<Species> &species,
                            bool                        prune_collisions)
{
  if (items.size() < 2) return;

  // --- Map species definitions for fast lookup

  const SpeciesLookup lookup(species);

  // --- KD-tree nearest neighbor query

  const auto points = flora_internal::to_ps_points_2d(items);
  const auto neighbors_idx = ps::nearest_neighbors_indices(points, 1);

  // --- Check minimum radius / viability

  std::vector<Tree> viable;
  viable.reserve(items.size());

  for (size_t i = 0; i < items.size(); ++i)
  {
    const Tree   &tree = items[i];
    const Species sp_i = lookup.get(tree);

    const size_t neighbor_idx = neighbors_idx[i].empty() ? i
                                                         : neighbors_idx[i][0];
    const Tree  &neighbor_tree = items[neighbor_idx];

    const float dx = tree.position.x - neighbor_tree.position.x;
    const float dy = tree.position.y - neighbor_tree.position.y;
    const float d_nn = std::sqrt(dx * dx + dy * dy);

    const float r_est = sp_i.competition_factor * d_nn;

    // cull choked plants that cannot meet species radius_min
    if (r_est < sp_i.radius_min) continue;

    viable.push_back(tree);
  }

  items = std::move(viable);

  if (prune_collisions)
  {
    ScatterField::prune_collisions();
  }
}

std::string Forest::to_string() const
{
  return format_summary("Forest", "trees", "species");
}

} // namespace hmap
