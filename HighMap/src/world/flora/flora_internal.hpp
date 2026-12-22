/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file flora_internal.hpp
 * @brief Internal helpers shared across the flora subsystem.
 * @copyright Copyright (c) 2026 Otto Link.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "point_sampler/point.hpp"

#include "highmap/array.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/geometry/inverse_sampler_2d.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/core.hpp"
#include "highmap/spatial/bbox2d.hpp"
#include "highmap/spatial/uv_rect.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/world/flora/forest.hpp"
#include "highmap/world/flora/forest_growth.hpp"
#include "highmap/world/flora/forest_seeding.hpp"
#include "highmap/world/flora/species.hpp"
#include "highmap/world/flora/tree.hpp"

#include <unordered_map>

namespace hmap::flora_internal
{

struct ForestSeedingContext
{
  BBox2D   local_bbox = BBox2D::unit();
  Array    effective_density = {};
  size_t   local_tree_count = 0;
  uint32_t local_seed = 0;
  bool     valid = false;
};

class FloraSpatialHashGrid2D
{
public:
  explicit FloraSpatialHashGrid2D(float     cell_size,
                                  glm::vec2 origin = {0.f, 0.f})
      : cell_size_(cell_size), origin_(origin)
  {
  }

  void insert(float x, float y, size_t index)
  {
    int gx = 0;
    int gy = 0;

    if (!try_compute_cell(x, y, gx, gy))
    {
      overflow_.push_back(index);
      return;
    }

    cells_[make_key(gx, gy)].push_back(index);
  }

  template <typename Fn> void for_each_neighbor(float x, float y, Fn &&fn) const
  {
    for (size_t idx : overflow_)
    {
      if (!fn(idx)) return;
    }

    int gx = 0;
    int gy = 0;

    if (!try_compute_cell(x, y, gx, gy)) return;

    for (int dy = -1; dy <= 1; ++dy)
    {
      for (int dx = -1; dx <= 1; ++dx)
      {
        const auto it = cells_.find(make_key(gx + dx, gy + dy));
        if (it == cells_.end()) continue;

        for (size_t idx : it->second)
        {
          if (!fn(idx)) return;
        }
      }
    }
  }

private:
  float                                             cell_size_ = 1.0f;
  glm::vec2                                         origin_ = {0.f, 0.f};
  std::unordered_map<uint64_t, std::vector<size_t>> cells_;
  std::vector<size_t>                               overflow_;

  static uint64_t make_key(int gx, int gy)
  {
    const uint64_t ux = static_cast<uint32_t>(gx);
    const uint64_t uy = static_cast<uint32_t>(gy);

    return (ux << 32) | uy;
  }

  bool try_compute_cell(float x, float y, int &gx, int &gy) const
  {
    if (cell_size_ <= 1e-7f || !std::isfinite(x) || !std::isfinite(y))
    {
      return false;
    }

    const double fx = std::floor(
        (static_cast<double>(x) - static_cast<double>(origin_.x)) /
        static_cast<double>(cell_size_));
    const double fy = std::floor(
        (static_cast<double>(y) - static_cast<double>(origin_.y)) /
        static_cast<double>(cell_size_));

    constexpr double k_min = static_cast<double>(
        std::numeric_limits<int>::min() + 1);
    constexpr double k_max = static_cast<double>(
        std::numeric_limits<int>::max() - 1);

    if (!std::isfinite(fx) || !std::isfinite(fy) || fx < k_min || fx > k_max ||
        fy < k_min || fy > k_max)
    {
      return false;
    }

    gx = static_cast<int>(fx);
    gy = static_cast<int>(fy);

    return true;
  }
};

inline bool has_array_input(const Array &array)
{
  return !array.vector.empty() || array.shape.x > 0 || array.shape.y > 0;
}

inline Tree clamp_tree_radius(const Tree               &tree,
                              const SpeciesLookup      &lookup,
                              const ForestScaleSampler &sampler)
{
  Tree          out = tree;
  const Species sp_i = lookup.get(tree);
  const float   s = sampler.sample(tree.position.x, tree.position.y);
  const float   r_max_eff = std::max(sp_i.radius_min,
                                   lerp(sp_i.radius_min, sp_i.radius_max, s));

  out.radius = std::clamp(tree.radius, sp_i.radius_min, r_max_eff);

  return out;
}

inline Forest clamp_forest_radii(const Forest             &forest,
                                 const SpeciesLookup      &lookup,
                                 const ForestScaleSampler &sampler)
{
  std::vector<Tree> result;
  result.reserve(forest.size());

  for (const auto &tree : forest)
  {
    result.push_back(clamp_tree_radius(tree, lookup, sampler));
  }

  return Forest(std::move(result));
}

inline void filter_excluded_trees(std::vector<Tree> &trees,
                                  const Array       &exclusion,
                                  float              exclusion_threshold,
                                  const BBox2D      &local_bbox)
{
  if (!has_array_input(exclusion) || trees.empty()) return;

  const UvRect uv_rect = UvRect::from_bbox2d(local_bbox);
  const int    nx = exclusion.shape.x;
  const int    ny = exclusion.shape.y;

  std::erase_if(
      trees,
      [&](const Tree &tree)
      {
        const glm::vec2 uv = uv_rect.normalize(tree.position.x,
                                               tree.position.y);
        const int       i = std::clamp(
            static_cast<int>(std::lround(uv.x * static_cast<float>(nx - 1))),
            0,
            nx - 1);
        const int j = std::clamp(
            static_cast<int>(std::lround(uv.y * static_cast<float>(ny - 1))),
            0,
            ny - 1);

        return exclusion(i, j) > exclusion_threshold;
      });
}

inline ForestSeedingContext prepare_forest_seeding(
    size_t                      species_count,
    size_t                      tree_count,
    const Array                &density,
    const Array                &exclusion,
    const ForestSeedingOptions &options,
    const UvTile               &region,
    ICommunicator              &comm)
{
  ForestSeedingContext ctx;

  if (species_count == 0 || tree_count == 0 || !validate_non_empty(density))
  {
    return ctx;
  }

  const float width = options.bbox.max.x - options.bbox.min.x;
  const float height = options.bbox.max.y - options.bbox.min.y;

  if (width <= 1e-7f || height <= 1e-7f) return ctx;

  ctx.local_bbox = BBox2D(options.bbox.min.x + region.uv_rect.u_min * width,
                          options.bbox.min.x + region.uv_rect.u_max * width,
                          options.bbox.min.y + region.uv_rect.v_min * height,
                          options.bbox.min.y + region.uv_rect.v_max * height);

  ctx.effective_density = density;

  if (has_array_input(exclusion))
  {
    if (!validate_non_empty(exclusion) ||
        !validate_same_shape(density, exclusion))
    {
      return ctx;
    }

    for (size_t i = 0; i < ctx.effective_density.vector.size(); ++i)
    {
      if (exclusion.vector[i] > options.exclusion_threshold)
      {
        ctx.effective_density.vector[i] = 0.0f;
      }
    }
  }

  // clamp negative densities to match InverseSampler2D and avoid signed wrap
  float local_sum = 0.0f;

  for (float v : ctx.effective_density.vector)
  {
    if (v > 0.0f) local_sum += v;
  }

  const float total_sum = comm.all_reduce(local_sum, ReduceOp::Sum);
  if (total_sum <= 1e-7f) return ctx;

  ctx.local_tree_count = tree_count;

  if (comm.size() > 1)
  {
    const float ratio = std::clamp(local_sum / total_sum, 0.0f, 1.0f);
    ctx.local_tree_count = static_cast<size_t>(
        std::round(static_cast<float>(tree_count) * ratio));
  }

  if (ctx.local_tree_count == 0) return ctx;

  ctx.local_seed = (comm.size() > 1)
                       ? (options.seed +
                          static_cast<uint32_t>(comm.rank()) * 1999u + 17u)
                       : options.seed;
  ctx.valid = true;

  return ctx;
}

template <typename Range>
inline std::vector<ps::Point<float, 2>> to_ps_points_2d(const Range &trees)
{
  std::vector<ps::Point<float, 2>> points;
  points.reserve(trees.size());

  for (const auto &tree : trees)
  {
    points.push_back({tree.position.x, tree.position.y});
  }

  return points;
}

} // namespace hmap::flora_internal
