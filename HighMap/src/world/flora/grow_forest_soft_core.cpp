/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/math/core.hpp"
#include "highmap/world/flora/forest.hpp"
#include "highmap/world/flora/forest_growth.hpp"
#include "highmap/world/flora/species.hpp"
#include "highmap/world/flora/tree.hpp"

#include "flora_internal.hpp"

namespace hmap
{

Forest grow_forest_soft_core(const Forest               &forest,
                             const std::vector<Species> &species,
                             const InteractionMatrix    &repulsion_distances,
                             const InteractionMatrix    &repulsion_strengths,
                             size_t                      target_count,
                             const Array                &max_radius_scale,
                             float         max_radius_scale_strength,
                             uint32_t      seed,
                             const BBox2D &bbox)
{
  if (forest.empty()) return Forest();

  const ForestScaleSampler sampler(max_radius_scale,
                                   max_radius_scale_strength,
                                   bbox);
  const SpeciesLookup      lookup(species);

  const size_t max_target = (target_count == 0) ? forest.size() : target_count;

  // build interaction distances matrix if empty from species
  InteractionMatrix eff_repulsion_dist = repulsion_distances;
  if (eff_repulsion_dist.size == 0 && !species.empty())
  {
    eff_repulsion_dist = InteractionMatrix::from_species(species, 2.0f);
  }

  InteractionMatrix eff_repulsion_str = repulsion_strengths;
  if (eff_repulsion_str.size == 0)
  {
    const size_t num_sp = std::max<size_t>(1, species.size());
    eff_repulsion_str = InteractionMatrix::uniform(num_sp, 1.0f);
  }

  // determine maximum interaction distance
  float max_r = 0.0f;
  for (float r : eff_repulsion_dist.values)
  {
    max_r = std::max(max_r, r);
  }

  // if still 0, fallback to twice maximum tree radius
  if (max_r <= 1e-6f)
  {
    for (const auto &sp : species)
    {
      max_r = std::max(max_r, 2.0f * sp.radius_max);
    }
  }

  // prioritize candidates randomly
  std::mt19937                          rng(seed);
  std::uniform_real_distribution<float> dist_uni(0.0f, 1.0f);

  std::vector<size_t> indices(forest.size());
  std::iota(indices.begin(), indices.end(), 0);

  std::vector<float> priorities(forest.size());
  for (size_t i = 0; i < forest.size(); ++i)
  {
    priorities[i] = dist_uni(rng);
  }

  std::sort(indices.begin(),
            indices.end(),
            [&](size_t a, size_t b) { return priorities[a] < priorities[b]; });

  if (max_r <= 1e-6f)
  {
    std::vector<Tree> accepted;
    const size_t      limit = std::min(max_target, indices.size());
    accepted.reserve(limit);

    for (size_t i = 0; i < limit; ++i)
    {
      accepted.push_back(flora_internal::clamp_tree_radius(forest[indices[i]],
                                                           lookup,
                                                           sampler));
    }

    return Forest(std::move(accepted));
  }

  // --- Spatial hash grid for neighbor lookup

  // 3x3 search covers distances up to 3 * max_r when cell_size = 3 * max_r
  flora_internal::FloraSpatialHashGrid2D grid(3.0f * max_r, bbox.min);

  std::vector<Tree> accepted;
  accepted.reserve(std::min(max_target, forest.size()));

  for (size_t idx : indices)
  {
    const Tree  &p = forest[idx];
    const size_t p_idx = lookup.matrix_index(p.class_id);

    float survival_prob = 1.0f;

    grid.for_each_neighbor(
        p.position.x,
        p.position.y,
        [&](size_t accepted_idx)
        {
          const Tree &q = accepted[accepted_idx];

          const float dx = p.position.x - q.position.x;
          const float dy = p.position.y - q.position.y;
          const float dist_sq = dx * dx + dy * dy;

          const size_t q_idx = lookup.matrix_index(q.class_id);
          const float  r = eff_repulsion_dist.get(p_idx, q_idx);
          const float  theta = eff_repulsion_str.get(p_idx, q_idx);

          if (r > 1e-6f && theta > 1e-6f)
          {
            const float r_sq = r * r;

            if (dist_sq < 9.0f * r_sq)
            {
              const float factor = 1.0f - theta * std::exp(-dist_sq / r_sq);
              survival_prob *= std::max(0.0f, factor);
            }
          }

          return true;
        });

    if (dist_uni(rng) < survival_prob)
    {
      accepted.push_back(flora_internal::clamp_tree_radius(p, lookup, sampler));
      grid.insert(p.position.x, p.position.y, accepted.size() - 1);

      if (accepted.size() >= max_target) break;
    }
  }

  return Forest(std::move(accepted));
}

} // namespace hmap
