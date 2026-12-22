/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/geometry/cloud.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/scatter/scatter_field.hpp"
#include "highmap/spatial/uv_rect.hpp"
#include "highmap/world/rocks/rock.hpp"
#include "highmap/world/rocks/rock_distribution.hpp"
#include "highmap/world/rocks/rock_field.hpp"
#include "highmap/world/rocks/rock_simulation.hpp"

#include "rock_internal.hpp"

namespace hmap
{

// --- Constructors

RockField::RockField(const std::vector<Rock> &rocks) : ScatterField(rocks)
{
}

RockField::RockField(std::vector<Rock> &&rocks) noexcept
    : ScatterField(std::move(rocks))
{
}

RockField::RockField(const ScatterField &field) : ScatterField(field)
{
}

RockField::RockField(ScatterField &&field) noexcept
    : ScatterField(std::move(field))
{
}

RockField::RockField(const Cloud &cloud,
                     uint32_t     class_id,
                     float        default_radius)
    : ScatterField(cloud, class_id, default_radius)
{
}

// --- Rock-specific operations

void RockField::apply_power_law_distribution(float    alpha,
                                             float    r_min,
                                             float    r_max,
                                             uint32_t seed)
{
  if (items.empty() || !std::isfinite(alpha)) return;

  float r0 = 0.0f;
  float r1 = 0.0f;

  if (!rocks_internal::sanitize_radius_bounds(r_min, r_max, r0, r1)) return;

  if (r1 <= r0)
  {
    for (auto &rock : items)
    {
      rock.radius = r0;
    }

    return;
  }

  std::mt19937                          gen(seed);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);

  for (auto &rock : items)
  {
    rock.radius = rocks_internal::sample_bounded_pareto(r0,
                                                        r1,
                                                        alpha,
                                                        dis(gen));
  }
}

void RockField::apply_power_law_distribution(const RockDistribution &dist,
                                             uint32_t                seed)
{
  apply_power_law_distribution(dist.power_law_alpha,
                               dist.radius_min,
                               dist.radius_max,
                               seed);
}

void RockField::apply_slope_sorting(const Array  &slope,
                                    float         sorting_strength,
                                    const BBox2D &bbox)
{
  if (items.size() < 2 || !validate_non_empty(slope)) return;

  const float width = bbox.max.x - bbox.min.x;
  const float height = bbox.max.y - bbox.min.y;

  if (width <= 1e-7f || height <= 1e-7f) return;

  const float strength = std::clamp(sorting_strength, 0.0f, 1.0f);
  if (strength <= 1e-6f) return;

  // --- Sample local slopes at rock positions

  const UvRect       uv_rect = UvRect::from_bbox2d(bbox);
  std::vector<float> sampled_slopes(items.size());

  for (size_t i = 0; i < items.size(); ++i)
  {
    sampled_slopes[i] = slope.get_value_bilinear(items[i].position.x,
                                                 items[i].position.y,
                                                 uv_rect);
  }

  // --- Sort rocks by local slope ascending (gentle to steep)

  std::vector<size_t> slope_order(items.size());
  std::iota(slope_order.begin(), slope_order.end(), 0);
  std::stable_sort(slope_order.begin(),
                   slope_order.end(),
                   [&](size_t a, size_t b)
                   { return sampled_slopes[a] < sampled_slopes[b]; });

  // --- Collect and sort existing radii descending (largest to smallest)

  std::vector<float> sorted_radii;
  sorted_radii.reserve(items.size());

  for (const auto &rock : items)
  {
    sorted_radii.push_back(rock.radius);
  }

  std::sort(sorted_radii.begin(), sorted_radii.end(), std::greater<float>());

  // --- Blend radii towards gravitational slope sorting

  for (size_t rank = 0; rank < items.size(); ++rank)
  {
    const size_t rock_idx = slope_order[rank];
    const float  target_radius = sorted_radii[rank];

    items[rock_idx].radius = (1.0f - strength) * items[rock_idx].radius +
                             strength * target_radius;
  }
}

void RockField::simulate_physics(const Array                 &elevation,
                                 const Array                 *p_friction_map,
                                 const RockSimulationOptions &options)
{
  *this = simulate_rock_trajectories(*this, elevation, p_friction_map, options);
}

std::string RockField::to_string() const
{
  return format_summary("RockField", "rocks", "rock class");
}

} // namespace hmap
