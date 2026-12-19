/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "point_sampler/kmeans_clustering.hpp"
#include "point_sampler/metrics.hpp"
#include "point_sampler/point.hpp"
#include "point_sampler/utils.hpp"

#include "highmap/array.hpp"
#include "highmap/geometry/inverse_sampler_2d.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/local_metrics.hpp"
#include "highmap/math/array.hpp"
#include "highmap/range.hpp"
#include "highmap/selector.hpp"
#include "highmap/world/flora/forest.hpp"
#include "highmap/world/flora/forest_seeding.hpp"
#include "highmap/world/flora/species.hpp"
#include "highmap/world/flora/tree.hpp"

#include "flora_internal.hpp"

namespace hmap
{

// --- Seeding functions

Array build_tree_density(const Array &heightmap,
                         float        min_elev,
                         float        max_elev,
                         float        elev_transition_width,
                         float        min_talus,
                         float        max_talus,
                         float        angle,
                         float        angle_width,
                         float        weight_elev,
                         float        weight_talus,
                         float        weight_angle,
                         float        weight_twi,
                         const Array &secondary_density,
                         float        weight_secondary,
                         const Array &exclusion_mask,
                         float        exclusion_threshold)
{
  // validate inputs
  if (!validate_non_empty(heightmap)) return Array();

  // --- Elevation criterion

  Array cz;
  if (weight_elev > 0.0f)
  {
    cz = select_range(heightmap, min_elev, max_elev, elev_transition_width);
  }

  // --- Talus / slope criterion

  Array cg;
  if (weight_talus > 0.0f)
  {
    const Array gn = gradient_norm(heightmap);
    cg = 1.0f - threshold_smooth(gn, min_talus, max_talus);
  }

  // --- Aspect angle criterion

  Array ca;
  if (weight_angle > 0.0f) ca = select_angle(heightmap, angle, angle_width);

  // --- Topographic wetness index criterion

  Array cw;
  if (weight_twi > 0.0f)
  {
    cw = topographic_wetness_index(heightmap);
    remap(cw);
  }

  // --- Combine density layers

  std::vector<const Array *> layers;
  std::vector<float>         weights;

  if (weight_elev > 0.0f)
  {
    layers.push_back(&cz);
    weights.push_back(weight_elev);
  }

  if (weight_talus > 0.0f)
  {
    layers.push_back(&cg);
    weights.push_back(weight_talus);
  }

  if (weight_angle > 0.0f)
  {
    layers.push_back(&ca);
    weights.push_back(weight_angle);
  }

  if (weight_twi > 0.0f)
  {
    layers.push_back(&cw);
    weights.push_back(weight_twi);
  }

  if (flora_internal::has_array_input(secondary_density) &&
      weight_secondary > 0.0f)
  {
    if (!validate_non_empty(secondary_density) ||
        !validate_same_shape(heightmap, secondary_density))
    {
      return Array();
    }

    layers.push_back(&secondary_density);
    weights.push_back(weight_secondary);
  }

  // failsafe if all weights are zero
  Array density = layers.empty() ? Array(heightmap.shape, 1.0f)
                                 : build_density_linear(layers, weights);

  // --- Exclusion mask

  if (flora_internal::has_array_input(exclusion_mask))
  {
    if (!validate_non_empty(exclusion_mask) ||
        !validate_same_shape(heightmap, exclusion_mask))
    {
      return Array();
    }

    for (size_t i = 0; i < density.vector.size(); ++i)
    {
      if (exclusion_mask.vector[i] > exclusion_threshold)
      {
        density.vector[i] = 0.0f;
      }
    }
  }

  return density;
}

Forest seed_forest_clusters(size_t                      species_count,
                            size_t                      tree_count,
                            const Array                &density,
                            const Array                &exclusion,
                            float                       cluster_spread,
                            size_t                      points_per_cluster,
                            const ForestSeedingOptions &options,
                            const UvTile               &region,
                            ICommunicator              &comm)
{
  if (points_per_cluster == 0) return Forest();

  const auto ctx = flora_internal::prepare_forest_seeding(species_count,
                                                          tree_count,
                                                          density,
                                                          exclusion,
                                                          options,
                                                          region,
                                                          comm);
  if (!ctx.valid) return Forest();

  InverseSampler2D sampler(ctx.effective_density,
                           ctx.local_seed,
                           ctx.local_bbox);
  if (sampler.get_total_weight() <= 1e-7f) return Forest();

  // --- Determine species quotas

  std::vector<size_t> species_tree_counts(species_count, 0);

  if (options.species.size() == species_count)
  {
    float  total_w = 0.0f;
    size_t adjust_idx = species_count;

    for (size_t s = 0; s < species_count; ++s)
    {
      const float w = std::max(0.0f, options.species[s].weight);

      if (w > 0.0f && adjust_idx == species_count) adjust_idx = s;
      total_w += w;
    }

    if (total_w > 1e-6f && adjust_idx < species_count)
    {
      size_t allocated = 0;

      for (size_t s = 0; s < species_count; ++s)
      {
        const float norm_w = std::max(0.0f, options.species[s].weight) /
                             total_w;
        species_tree_counts[s] = static_cast<size_t>(
            std::round(static_cast<float>(ctx.local_tree_count) * norm_w));
        allocated += species_tree_counts[s];
      }

      // adjust rounding difference on positive-weight species
      if (allocated < ctx.local_tree_count)
      {
        species_tree_counts[adjust_idx] += (ctx.local_tree_count - allocated);
      }
      else if (allocated > ctx.local_tree_count)
      {
        size_t excess = allocated - ctx.local_tree_count;

        const size_t first_take = std::min(excess,
                                           species_tree_counts[adjust_idx]);
        species_tree_counts[adjust_idx] -= first_take;
        excess -= first_take;

        for (size_t s = 0; s < species_count && excess > 0; ++s)
        {
          if (s == adjust_idx) continue;

          const size_t take = std::min(excess, species_tree_counts[s]);
          species_tree_counts[s] -= take;
          excess -= take;
        }
      }
    }
  }
  else
  {
    const size_t base_count = ctx.local_tree_count / species_count;
    const size_t remainder = ctx.local_tree_count % species_count;

    for (size_t s = 0; s < species_count; ++s)
    {
      species_tree_counts[s] = base_count + (s < remainder ? 1 : 0);
    }
  }

  // --- Generate clusters per species

  std::vector<Tree> candidate_trees;
  candidate_trees.reserve(ctx.local_tree_count);

  for (size_t s = 0; s < species_count; ++s)
  {
    const size_t target_s = species_tree_counts[s];
    if (target_s == 0) continue;

    const size_t cluster_count = std::max<size_t>(
        1,
        (target_s + points_per_cluster - 1) / points_per_cluster);

    const auto parent_samples = sampler.sample(cluster_count);

    const uint32_t species_id = (s < options.species.size())
                                    ? options.species[s].id
                                    : static_cast<uint32_t>(s);
    const float    default_radius = (s < options.species.size())
                                        ? options.species[s].radius
                                        : HMAP_DEFAULT_TREE_RADIUS;

    size_t count_for_s = 0;

    for (size_t c = 0; c < cluster_count && count_for_s < target_s; ++c)
    {
      const float cx = parent_samples[0][c];
      const float cy = parent_samples[1][c];

      const size_t pts_to_sample = std::min(points_per_cluster,
                                            target_s - count_for_s);
      if (pts_to_sample == 0) break;

      const BBox2D cluster_bbox(cx - cluster_spread,
                                cx + cluster_spread,
                                cy - cluster_spread,
                                cy + cluster_spread);

      for (size_t k = 0; k < pts_to_sample; ++k)
      {
        const glm::vec2 pt = sampler.sample(cluster_bbox);

        candidate_trees.emplace_back(pt.x,
                                     pt.y,
                                     0.0f,
                                     species_id,
                                     default_radius);
        count_for_s++;
      }
    }
  }

  flora_internal::filter_excluded_trees(candidate_trees,
                                        exclusion,
                                        options.exclusion_threshold,
                                        ctx.local_bbox);

  return Forest(std::move(candidate_trees));
}

Forest seed_forest_kmeans(size_t                      species_count,
                          size_t                      tree_count,
                          const Array                &density,
                          const Array                &exclusion,
                          float                       cluster_randomness,
                          size_t                      k_neighbors,
                          const ForestSeedingOptions &options,
                          const UvTile               &region,
                          ICommunicator              &comm)
{
  const auto ctx = flora_internal::prepare_forest_seeding(species_count,
                                                          tree_count,
                                                          density,
                                                          exclusion,
                                                          options,
                                                          region,
                                                          comm);
  if (!ctx.valid) return Forest();

  InverseSampler2D sampler(ctx.effective_density,
                           ctx.local_seed,
                           ctx.local_bbox);
  if (sampler.get_total_weight() <= 1e-7f) return Forest();

  // --- Sample coordinates using 2D inverse sampling

  const auto   samples = sampler.sample(ctx.local_tree_count);
  const size_t actual_count = samples[0].size();
  if (actual_count == 0) return Forest();

  // --- Cluster and tag species

  std::vector<Tree> candidate_trees;
  candidate_trees.reserve(actual_count);

  if (species_count == 1 || actual_count == 1)
  {
    const uint32_t species_id = (!options.species.empty())
                                    ? options.species[0].id
                                    : 0u;
    const float    default_radius = (!options.species.empty())
                                        ? options.species[0].radius
                                        : HMAP_DEFAULT_TREE_RADIUS;

    for (size_t i = 0; i < actual_count; ++i)
    {
      candidate_trees.emplace_back(samples[0][i],
                                   samples[1][i],
                                   0.0f,
                                   species_id,
                                   default_radius);
    }
  }
  else
  {
    // construct point list for spatial neighbor analysis
    std::vector<ps::Point<float, 2>> points;
    points.reserve(actual_count);

    for (size_t i = 0; i < actual_count; ++i)
    {
      points.push_back(ps::Point<float, 2>({samples[0][i], samples[1][i]}));
    }

    // extract local compactness features using k-nearest neighbors:
    // rather than clustering on raw (x, y) coordinates (which would partition
    // space into geometric voronoi cells), we compute the minimum distance
    // (dmin) and average distance (davg) to nearest neighbors. this
    // characterizes whether a point is in a dense cluster core, transition
    // zone, or isolated. note that species abundance emerges from cluster
    // geometry and Species::weight is not taken into account.
    const size_t safe_k_neighbors = std::min(std::max<size_t>(1, k_neighbors),
                                             actual_count - 1);

    const auto idx = ps::nearest_neighbors_indices(points, safe_k_neighbors);

    std::vector<float> dist_min;
    std::vector<float> dist_avg;
    dist_min.reserve(idx.size());
    dist_avg.reserve(idx.size());

    float min_dmin = std::numeric_limits<float>::infinity();
    float max_dmin = 0.0f;
    float min_davg = std::numeric_limits<float>::infinity();
    float max_davg = 0.0f;

    for (size_t k = 0; k < idx.size(); ++k)
    {
      float        dmin = std::numeric_limits<float>::infinity();
      float        davg = 0.0f;
      const size_t n_nbrs = idx[k].size();

      for (size_t r = 0; r < n_nbrs; ++r)
      {
        const float dist = ps::distance_squared(points[k], points[idx[k][r]]);
        dmin = std::min(dist, dmin);
        davg += dist;
      }

      if (n_nbrs > 0)
      {
        davg /= static_cast<float>(n_nbrs);
      }
      else
      {
        dmin = 0.0f;
      }

      dist_min.push_back(dmin);
      dist_avg.push_back(davg);

      min_dmin = std::min(min_dmin, dmin);
      max_dmin = std::max(max_dmin, dmin);
      min_davg = std::min(min_davg, davg);
      max_davg = std::max(max_davg, davg);
    }

    // add scalable random component in [0, 1] to features if requested
    const float rand_amount = std::clamp(cluster_randomness, 0.0f, 1.0f);

    if (rand_amount > 0.0f)
    {
      std::mt19937                          rng(ctx.local_seed + 1);
      std::uniform_real_distribution<float> dist_uni(-0.5f, 0.5f);

      const float span_min = std::max(1e-6f, max_dmin - min_dmin);
      const float span_avg = std::max(1e-6f, max_davg - min_davg);

      for (size_t k = 0; k < idx.size(); ++k)
      {
        dist_min[k] += rand_amount * span_min * dist_uni(rng);
        dist_avg[k] += rand_amount * span_avg * dist_uni(rng);
      }
    }

    // merge [dmin, davg] into 2d feature points for k-means partitioning
    const std::vector<ps::Point<float, 2>> data =
        ps::merge_by_dimension<float, 2>({dist_min, dist_avg});

    // cluster points in the compactness feature space (data is normalized
    // internally)
    const size_t k_clusters = std::min(species_count, actual_count);
    auto [centroids, labels] = ps::kmeans_clustering(data, k_clusters);

    // establish correspondence between cluster compactness and species radii:
    // clusters with smaller neighbor distances (dmin/davg, dense areas)
    // correspond to species with smaller radii, while clusters with larger
    // neighbor distances (sparse areas) correspond to species with larger
    // radii.
    std::vector<size_t> cluster_to_species_idx(k_clusters);
    std::iota(cluster_to_species_idx.begin(),
              cluster_to_species_idx.end(),
              0);

    if (!options.species.empty() && options.species.size() == species_count)
    {
      // sort cluster indices by centroid distance in compactness feature space
      std::vector<size_t> cluster_order(k_clusters);
      std::iota(cluster_order.begin(), cluster_order.end(), 0);
      std::sort(cluster_order.begin(),
                cluster_order.end(),
                [&centroids](size_t a, size_t b)
                {
                  const float norm_a = centroids[a][0] + centroids[a][1];
                  const float norm_b = centroids[b][0] + centroids[b][1];
                  return norm_a < norm_b;
                });

      // sort species indices by their radii ascending
      std::vector<size_t> species_order(species_count);
      std::iota(species_order.begin(), species_order.end(), 0);
      std::sort(species_order.begin(),
                species_order.end(),
                [&options](size_t a, size_t b)
                { return options.species[a].radius < options.species[b].radius; });

      for (size_t rank = 0; rank < k_clusters; ++rank)
      {
        cluster_to_species_idx[cluster_order[rank]] = species_order[rank];
      }
    }

    // populate tree objects with assigned species tags and radii
    for (size_t i = 0; i < actual_count; ++i)
    {
      const size_t   cluster_id = labels[i];
      const size_t   sp_idx = (cluster_id < cluster_to_species_idx.size())
                                  ? cluster_to_species_idx[cluster_id]
                                  : cluster_id;
      const uint32_t species_id = (sp_idx < options.species.size())
                                      ? options.species[sp_idx].id
                                      : static_cast<uint32_t>(sp_idx);
      const float    radius = (sp_idx < options.species.size())
                                  ? options.species[sp_idx].radius
                                  : HMAP_DEFAULT_TREE_RADIUS;

      candidate_trees.emplace_back(samples[0][i],
                                   samples[1][i],
                                   0.0f,
                                   species_id,
                                   radius);
    }
  }

  flora_internal::filter_excluded_trees(candidate_trees,
                                        exclusion,
                                        options.exclusion_threshold,
                                        ctx.local_bbox);

  return Forest(std::move(candidate_trees));
}

} // namespace hmap
