/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file rock_internal.hpp
 * @brief Internal helpers shared across the rock subsystem.
 * @copyright Copyright (c) 2026 Otto Link.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "highmap/array.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/scatter/scatter_field.hpp"
#include "highmap/spatial/bbox2d.hpp"
#include "highmap/spatial/uv_rect.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/world/rocks/rock_seeding.hpp"

namespace hmap::rocks_internal
{

struct RockSeedingContext
{
  BBox2D   local_bbox = BBox2D::unit();
  Array    effective_density = {};
  size_t   local_rock_count = 0;
  uint32_t local_seed = 0;
  bool     valid = false;
};

inline bool has_array_input(const Array &array)
{
  return !array.vector.empty() || array.shape.x > 0 || array.shape.y > 0;
}

inline uint32_t mix_seed(uint32_t seed, uint32_t salt)
{
  uint32_t x = seed ^ (salt * 0x9e3779b9u + 0x85ebca6bu);
  x = (x ^ 61u) ^ (x >> 16);
  x *= 9u;
  x ^= (x >> 4);
  x *= 0x27d4eb2du;
  x ^= (x >> 15);

  return x;
}

inline RockSeedingContext prepare_rock_seeding(size_t       rock_count,
                                               const Array &density,
                                               const Array &exclusion,
                                               const RockSeedingOptions &options,
                                               const UvTile             &region,
                                               ICommunicator            &comm)
{
  RockSeedingContext ctx;

  if (rock_count == 0 || !validate_non_empty(density)) return ctx;

  const float width = options.bbox.max.x - options.bbox.min.x;
  const float height = options.bbox.max.y - options.bbox.min.y;

  if (width <= 1e-7f || height <= 1e-7f) return ctx;

  ctx.local_bbox = BBox2D(options.bbox.min.x + region.uv_rect.u_min * width,
                          options.bbox.min.x + region.uv_rect.u_max * width,
                          options.bbox.min.y + region.uv_rect.v_min * height,
                          options.bbox.min.y + region.uv_rect.v_max * height);

  // modulate density by exclusion map once for both quota and sampling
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

  ctx.local_rock_count = rock_count;

  if (comm.size() > 1)
  {
    const float ratio = std::clamp(local_sum / total_sum, 0.0f, 1.0f);
    ctx.local_rock_count = static_cast<size_t>(
        std::round(static_cast<float>(rock_count) * ratio));
  }

  if (ctx.local_rock_count == 0) return ctx;

  ctx.local_seed = (comm.size() > 1)
                       ? options.seed + static_cast<uint32_t>(comm.rank())
                       : options.seed;
  ctx.valid = true;

  return ctx;
}

inline void filter_excluded_rocks(ScatterField &field,
                                  const Array  &exclusion,
                                  float         exclusion_threshold,
                                  const BBox2D &local_bbox)
{
  if (!has_array_input(exclusion) || field.empty()) return;

  const UvRect uv_rect = UvRect::from_bbox2d(local_bbox);
  const int    nx = exclusion.shape.x;
  const int    ny = exclusion.shape.y;

  ScatterField retained;
  retained.reserve(field.size());

  for (const auto &item : field)
  {
    const glm::vec2 uv = uv_rect.normalize(item.position.x, item.position.y);
    const int       i = std::clamp(
        static_cast<int>(std::lround(uv.x * static_cast<float>(nx - 1))),
        0,
        nx - 1);
    const int j = std::clamp(
        static_cast<int>(std::lround(uv.y * static_cast<float>(ny - 1))),
        0,
        ny - 1);

    if (exclusion(i, j) <= exclusion_threshold)
    {
      retained.push_back(item);
    }
  }

  field = std::move(retained);
}

inline bool sanitize_radius_bounds(float r_min,
                                   float r_max,
                                   float &out_min,
                                   float &out_max)
{
  if (!std::isfinite(r_min) || !std::isfinite(r_max)) return false;

  float r0 = std::min(r_min, r_max);
  float r1 = std::max(r_min, r_max);

  if (r0 <= 0.0f) r0 = 1e-4f;
  if (r1 < r0) r1 = r0;

  out_min = r0;
  out_max = r1;

  return true;
}

// samples from bounded Pareto with survival P(R >= r) ~ r^-alpha in [r0, r1]
inline float sample_bounded_pareto(float r0, float r1, float alpha, float u)
{
  if (r1 <= r0) return r0;

  const double d0 = static_cast<double>(r0);
  const double d1 = static_cast<double>(r1);
  const double du = std::clamp(static_cast<double>(u), 0.0, 1.0);
  const double log_ratio = std::log(d1 / d0);
  const double beta = std::max(0.0, static_cast<double>(alpha));

  if (beta <= 1e-4)
  {
    // log-uniform fallback when alpha approaches 0
    return static_cast<float>(std::clamp(d0 * std::exp(du * log_ratio), d0, d1));
  }

  // numerically stable form: never overflows even for large alpha or tiny r0
  const double q = std::exp(-beta * log_ratio);
  const double term = std::max(1e-300, 1.0 - du * (1.0 - q));
  const double radius = d0 * std::exp(-std::log(term) / beta);

  return static_cast<float>(std::clamp(radius, d0, d1));
}

} // namespace hmap::rocks_internal
