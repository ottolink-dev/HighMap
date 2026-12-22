/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/filters.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/primitives/functions.hpp"
#include "highmap/range.hpp"
#include "highmap/scatter/scatter_field.hpp"
#include "highmap/scatter/scatter_seeding.hpp"
#include "highmap/selector.hpp"
#include "highmap/spatial/uv_rect.hpp"
#include "highmap/world/rocks/rock_field.hpp"
#include "highmap/world/rocks/rock_procedural.hpp"
#include "highmap/world/rocks/rock_seeding.hpp"

#include "rock_internal.hpp"

namespace hmap
{

// --- Procedural rock placement functions

Array build_rock_density(const Array  &heightmap,
                         float         max_slope,
                         float         bulkify_amp,
                         float         weight_elev,
                         float         weight_slope,
                         float         weight_rivers,
                         float         river_talus_ref,
                         float         river_clipping_ratio,
                         const Array  &secondary_density,
                         float         weight_secondary,
                         const Array  &exclusion_mask,
                         float         exclusion_threshold,
                         const BBox2D &bbox)
{
  if (!validate_non_empty(heightmap)) return Array();

  // --- Bulkify filter to eliminate micro-depressions and guide flow

  Array z_work;

  if (bulkify_amp > 0.f)
  {
    z_work = bulkify(heightmap,
                     PrimitiveType::PRIM_CUBIC_PULSE,
                     bulkify_amp,
                     nullptr,
                     nullptr,
                     {0.5f, 0.5f},
                     UvRect::from_bbox2d(bbox));
  }
  else
  {
    z_work = heightmap;
  }

  // --- Elevation criterion (prefer valleys and low elevation)

  Array cz;

  if (weight_elev > 0.f)
  {
    cz = -z_work;
    remap(cz);
  }

  // --- Slope criterion (penalize steep slopes)

  Array cg;

  if (weight_slope > 0.f)
  {
    Array slope = gradient_norm(z_work);
    cg = 1.0f - threshold_smooth(slope, 0.f, max_slope);
  }

  // --- River bed / drainage criterion

  Array cr;

  if (weight_rivers > 0.f)
  {
    cr = select_rivers(z_work, river_talus_ref, river_clipping_ratio);
    remap(cr);
  }

  // --- Combine density layers

  std::vector<const Array *> layers;
  std::vector<float>         weights;

  if (weight_elev > 0.f)
  {
    layers.push_back(&cz);
    weights.push_back(weight_elev);
  }

  if (weight_slope > 0.f)
  {
    layers.push_back(&cg);
    weights.push_back(weight_slope);
  }

  if (weight_rivers > 0.f)
  {
    layers.push_back(&cr);
    weights.push_back(weight_rivers);
  }

  if (rocks_internal::has_array_input(secondary_density) &&
      weight_secondary > 0.f)
  {
    if (!validate_non_empty(secondary_density) ||
        !validate_same_shape(heightmap, secondary_density))
    {
      return Array();
    }

    layers.push_back(&secondary_density);
    weights.push_back(weight_secondary);
  }

  Array density;

  if (layers.empty())
  {
    density = Array(heightmap.shape, 1.0f);
  }
  else
  {
    density = build_density_log(layers, weights);
  }

  // --- Exclusion mask

  if (rocks_internal::has_array_input(exclusion_mask))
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
        density.vector[i] = 0.f;
      }
    }
  }

  return density;
}

RockField place_rocks_procedural(size_t       rock_count,
                                 const Array &elevation,
                                 float        min_elev,
                                 float        max_elev,
                                 float        max_slope,
                                 const Array &density,
                                 const Array &exclusion,
                                 float        size_slope_weight,
                                 float        size_elevation_gain,
                                 float        size_elevation_exponent,
                                 const RockSeedingOptions &options,
                                 const UvTile             &region,
                                 ICommunicator            &comm)
{
  if (rock_count == 0 || !validate_non_empty(elevation)) return RockField();

  // use user density if supplied, otherwise flat density equal to 1
  Array target_density;

  if (rocks_internal::has_array_input(density))
  {
    if (!validate_non_empty(density) ||
        !validate_same_shape(elevation, density))
    {
      return RockField();
    }

    target_density = density;
  }
  else
  {
    target_density = Array(elevation.shape, 1.0f);
  }

  if (rocks_internal::has_array_input(exclusion) &&
      (!validate_non_empty(exclusion) ||
       !validate_same_shape(elevation, exclusion)))
  {
    return RockField();
  }

  const auto ctx = rocks_internal::prepare_rock_seeding(rock_count,
                                                        target_density,
                                                        exclusion,
                                                        options,
                                                        region,
                                                        comm);
  if (!ctx.valid) return RockField();

  // --- Normalized elevation and optional slope

  const Array z_norm = threshold_smooth(elevation, min_elev, max_elev);
  const float clamped_slope_weight = std::clamp(size_slope_weight, 0.f, 1.f);
  Array       slope;

  if (clamped_slope_weight > 0.f)
  {
    slope = threshold_smooth(gradient_norm(elevation), 0.f, max_slope);
  }

  // --- Sample positions

  ScatterSeedingOptions scatter_opts;
  scatter_opts.bbox = ctx.local_bbox;
  scatter_opts.seed = ctx.local_seed;
  scatter_opts.exclusion_threshold = options.exclusion_threshold;
  scatter_opts.default_radius = options.distribution.radius_min;

  // effective_density is already exclusion-masked, so pass an empty exclusion
  ScatterField field = seed_scatter_clusters(1,
                                             ctx.local_rock_count,
                                             ctx.effective_density,
                                             {},
                                             0.05f,
                                             8,
                                             scatter_opts);

  rocks_internal::filter_excluded_rocks(field,
                                        exclusion,
                                        options.exclusion_threshold,
                                        ctx.local_bbox);

  RockField rock_field(std::move(field));

  // --- Elevation-driven bounded Pareto radius sampling

  float radius_min = 0.0f;
  float radius_max = 0.0f;

  if (!rocks_internal::sanitize_radius_bounds(options.distribution.radius_min,
                                              options.distribution.radius_max,
                                              radius_min,
                                              radius_max))
  {
    return RockField();
  }

  const float alpha = std::max(options.distribution.power_law_alpha, 0.f);

  // decorrelate radius sampling from position sampling
  std::mt19937 gen(rocks_internal::mix_seed(ctx.local_seed, 1u));
  std::uniform_real_distribution<float> dis(0.f, 1.f);

  const UvRect local_uv_rect = UvRect::from_bbox2d(ctx.local_bbox);

  for (auto &rock : rock_field)
  {
    const float e = z_norm.get_value_bilinear(rock.position.x,
                                              rock.position.y,
                                              local_uv_rect);

    const float t = std::clamp(size_elevation_gain *
                                   std::pow(1.f - e, size_elevation_exponent),
                               0.f,
                               1.f);

    float slope_factor = 1.f;

    if (clamped_slope_weight > 0.f)
    {
      // steep slopes reduce the maximum rock size
      const float s = slope.get_value_bilinear(rock.position.x,
                                               rock.position.y,
                                               local_uv_rect);
      slope_factor = 1.f - clamped_slope_weight * s;
    }

    const float local_radius_max = radius_min +
                                   t * slope_factor * (radius_max - radius_min);

    rock.radius = rocks_internal::sample_bounded_pareto(radius_min,
                                                        local_radius_max,
                                                        alpha,
                                                        dis(gen));
    rock.class_id = options.distribution.class_id;
    rock.position.z = elevation.get_value_bilinear(rock.position.x,
                                                   rock.position.y,
                                                   local_uv_rect);
  }

  return rock_field;
}

} // namespace hmap
