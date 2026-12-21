/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/colorize.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/range.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/texture.hpp"

namespace hmap
{

Texture sand_colorize(const Array  &z,
                      const Array  &sand_depth,
                      const Array  &coverage,
                      float         depth_ref,
                      float         repose_slope,
                      SandColoring  coloring,
                      const Array  *p_abrasion,
                      const Array  *p_vegetation,
                      glm::vec3     sand_color,
                      glm::vec3     ground_color,
                      const UvTile &region,
                      bool          transparent_ground)
{
  if (!validate_non_empty(z)) return Texture();
  if (!validate_same_shape(z, sand_depth)) return Texture();
  if (!validate_same_shape(z, coverage)) return Texture();

  const glm::ivec2 shape = z.shape;
  const float      inv_ref = 1.f / std::max(depth_ref, 1e-9f);

  const bool has_abrasion = p_abrasion && p_abrasion->shape == shape;
  const bool has_vegetation = p_vegetation && p_vegetation->shape == shape;

  // --- Color palette

  // depth ramp: pale dusting, warm ochre, deep amber, dark rust beyond 4x ref
  const std::vector<float> ramp_positions = {0.f, 1.f / 3.f, 2.f / 3.f, 1.f};
  const std::vector<glm::vec3> ramp_colors = {{0.96f, 0.90f, 0.70f},
                                              {0.89f, 0.68f, 0.32f},
                                              {0.76f, 0.40f, 0.16f},
                                              {0.48f, 0.16f, 0.10f}};

  const glm::vec3 slipface_color = {0.95f, 0.32f, 0.15f};
  const glm::vec3 abrasion_color = {0.32f, 0.58f, 0.85f};
  const glm::vec3 vegetation_color = {0.28f, 0.52f, 0.24f};
  const glm::vec3 neutral_ground = {0.30f, 0.28f, 0.26f};

  // --- Slope ratio relative to angle of repose

  const float domain_w = static_cast<float>(shape.x) /
                         std::max(region.uv_rect.u_max - region.uv_rect.u_min,
                                  1e-9f);
  const float inv_repose = 1.f / std::max(repose_slope, 1e-3f);
  const Array slope_ratio = gradient_norm(z) * (domain_w * inv_repose);

  // bare bedrock darkens between 1x and 2x the repose slope to keep relief
  // readable
  Array steep = slope_ratio - 1.f;
  clamp(steep, 0.f, 1.f);

  const glm::vec3 base = (coloring == SDC_COVER) ? ground_color
                                                 : neutral_ground;
  Texture ground = colorize(steep, 0.f, 1.f, {0.f, 1.f}, {base, 0.65f * base});
  Texture sand;

  // --- Coloring modes

  if (coloring == SDC_DEPTH)
  {
    sand = colorize(sand_depth,
                    0.f,
                    4.f * depth_ref,
                    ramp_positions,
                    ramp_colors);
  }
  else if (coloring == SDC_PROCESSES)
  {
    sand = Texture(shape, sand_color);

    // slipfaces sit near/at repose because stabilization relaxes steeper sand
    Array slipface = (slope_ratio - 0.8f) * 5.f;
    clamp(slipface, 0.f, 1.f);

    sand = mix(sand,
               Texture(shape, slipface_color),
               0.85f * slipface,
               MM_LINEAR);

    if (has_abrasion)
    {
      const Array worn = scale_and_clamp(*p_abrasion, inv_ref);

      ground = mix(ground,
                   Texture(shape, abrasion_color),
                   0.8f * worn,
                   MM_LINEAR);
    }

    if (has_vegetation)
    {
      const Array veg = scale_and_clamp(*p_vegetation, 1.f);

      ground = mix(ground,
                   Texture(shape, vegetation_color),
                   0.75f * veg,
                   MM_LINEAR);

      sand = mix(sand,
                 Texture(shape, vegetation_color),
                 0.45f * veg,
                 MM_LINEAR);
    }
  }
  else
  {
    sand = Texture(shape, sand_color);
  }

  Texture tex;

  if (transparent_ground)
  {
    tex = std::move(sand);

    Array alpha = coverage;
    clamp(alpha, 0.f, 1.f);
    tex.channels.push_back(std::move(alpha));
  }
  else
  {
    tex = mix(ground, sand, coverage, MM_LINEAR);

    // opaque
    tex.channels.push_back(Array(shape, 1.f));
  }

  return tex;
}

Texture sand_colorize(const Array  &z,
                      const Array  &sand_depth,
                      float         depth_ref,
                      float         repose_slope,
                      SandColoring  coloring,
                      const Array  *p_abrasion,
                      const Array  *p_vegetation,
                      glm::vec3     sand_color,
                      glm::vec3     ground_color,
                      const UvTile &region,
                      bool          transparent_ground)
{
  const float inv_ref = 1.f / std::max(depth_ref, 1e-9f);
  const Array coverage = scale_and_clamp(sand_depth, inv_ref);

  return sand_colorize(z,
                       sand_depth,
                       coverage,
                       depth_ref,
                       repose_slope,
                       coloring,
                       p_abrasion,
                       p_vegetation,
                       sand_color,
                       ground_color,
                       region,
                       transparent_ground);
}

} // namespace hmap
