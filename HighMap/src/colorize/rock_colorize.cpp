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

Texture rock_colorize(const Array  &z,
                      const Array  &rock_elevation,
                      const Array  &coverage,
                      float         height_ref,
                      float         repose_slope,
                      RockColoring  coloring,
                      const Array  *p_density,
                      glm::vec3     rock_color,
                      glm::vec3     ground_color,
                      const UvTile &region,
                      bool          transparent_ground)
{
  if (!validate_non_empty(z)) return Texture();
  if (!validate_same_shape(z, rock_elevation)) return Texture();
  if (!validate_same_shape(z, coverage)) return Texture();

  const glm::ivec2 shape = z.shape;
  const bool       has_density = p_density && p_density->shape == shape;

  // --- Color palette

  // height ramp: pale gravel, warm slate, ironstone, crimson beyond 4x ref
  const std::vector<float> ramp_positions = {0.f, 1.f / 3.f, 2.f / 3.f, 1.f};
  const std::vector<glm::vec3> ramp_colors = {{0.82f, 0.80f, 0.76f},
                                              {0.62f, 0.56f, 0.48f},
                                              {0.42f, 0.28f, 0.22f},
                                              {0.65f, 0.16f, 0.24f}};

  const glm::vec3 piling_color = {0.95f, 0.45f, 0.12f};
  const glm::vec3 talus_color = {0.88f, 0.28f, 0.18f};
  const glm::vec3 density_color = {0.28f, 0.58f, 0.85f};
  const glm::vec3 neutral_ground = {0.30f, 0.29f, 0.28f};

  // --- Slope ratio relative to angle of repose

  const float domain_w = static_cast<float>(shape.x) /
                         std::max(region.uv_rect.u_max - region.uv_rect.u_min,
                                  1e-9f);
  const float inv_repose = 1.f / std::max(repose_slope, 1e-3f);
  const Array slope_ratio = gradient_norm(z) * (domain_w * inv_repose);

  // bare ground darkens between 1x and 2x the repose slope to keep relief
  // readable
  Array steep = slope_ratio - 1.f;
  clamp(steep, 0.f, 1.f);

  const glm::vec3 base = (coloring == RKC_COVER) ? ground_color
                                                 : neutral_ground;
  Texture ground = colorize(steep, 0.f, 1.f, {0.f, 1.f}, {base, 0.65f * base});
  Texture rocks;

  // --- Coloring modes

  if (coloring == RKC_DEPTH)
  {
    rocks = colorize(rock_elevation,
                     0.f,
                     4.f * height_ref,
                     ramp_positions,
                     ramp_colors);
  }
  else if (coloring == RKC_PROCESSES)
  {
    const float inv_ref = 1.f / std::max(height_ref, 1e-9f);

    rocks = Texture(shape, rock_color);

    // highlight overlapping or oversized rocks exceeding reference height
    const Array piling = scale_and_clamp(rock_elevation - height_ref, inv_ref);

    rocks = mix(rocks, Texture(shape, piling_color), 0.85f * piling, MM_LINEAR);

    // highlight steep cliff and talus zones near/above repose on bare ground
    Array talus = (slope_ratio - 0.8f) * 5.f;
    clamp(talus, 0.f, 1.f);

    ground = mix(ground, Texture(shape, talus_color), 0.65f * talus, MM_LINEAR);

    if (has_density)
    {
      const Array dens = scale_and_clamp(*p_density, 1.f);

      ground = mix(ground,
                   Texture(shape, density_color),
                   0.70f * dens,
                   MM_LINEAR);
    }
  }
  else
  {
    rocks = Texture(shape, rock_color);
  }

  Texture tex;

  if (transparent_ground)
  {
    tex = std::move(rocks);

    Array alpha = coverage;
    clamp(alpha, 0.f, 1.f);
    tex.channels.push_back(std::move(alpha));
  }
  else
  {
    tex = mix(ground, rocks, coverage, MM_LINEAR);

    // opaque
    tex.channels.push_back(Array(shape, 1.f));
  }

  return tex;
}

Texture rock_colorize(const Array  &z,
                      const Array  &rock_elevation,
                      float         height_ref,
                      float         repose_slope,
                      RockColoring  coloring,
                      const Array  *p_density,
                      glm::vec3     rock_color,
                      glm::vec3     ground_color,
                      const UvTile &region,
                      bool          transparent_ground)
{
  const float inv_ref = 1.f / std::max(height_ref, 1e-9f);
  const Array coverage = scale_and_clamp(rock_elevation, inv_ref);

  return rock_colorize(z,
                       rock_elevation,
                       coverage,
                       height_ref,
                       repose_slope,
                       coloring,
                       p_density,
                       rock_color,
                       ground_color,
                       region,
                       transparent_ground);
}

} // namespace hmap
