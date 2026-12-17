/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/colorize.hpp"
#include "highmap/gradient.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/range.hpp"
#include "highmap/texture.hpp"

#include "snowpack_solver.hpp"

namespace hmap
{

namespace
{

// texture of a single color
Texture uniform_texture(glm::ivec2 shape, glm::vec3 color)
{
  Texture tex(shape, 3);
  for (int c = 0; c < 3; ++c)
    tex[c] = color[c];
  return tex;
}

// `array * scale` clamped to [0, 1]
Array clamped(const Array &array, float scale)
{
  Array out = array * scale;
  clamp(out, 0.f, 1.f);
  return out;
}

} // namespace

Texture snow_colorize(const Array     &z,
                      const Array     &snow_depth,
                      const Array     &coverage,
                      float            depth_ref,
                      float            repose_slope,
                      SnowpackColoring coloring,
                      const Array     *p_wind,
                      const Array     *p_avalanche,
                      const Array     *p_melt,
                      glm::vec3        snow_color,
                      glm::vec3        ground_color,
                      const UvTile    &region)
{
  if (!validate_non_empty(z)) return Texture();
  if (!validate_same_shape(z, snow_depth)) return Texture();
  if (!validate_same_shape(z, coverage)) return Texture();

  const glm::ivec2 shape = z.shape;

  // the process view needs every layer, fall back to the cover otherwise
  const bool has_layers = p_wind && p_avalanche && p_melt &&
                          p_wind->shape == shape &&
                          p_avalanche->shape == shape && p_melt->shape == shape;

  if (coloring == SPC_PROCESSES && !has_layers) coloring = SPC_COVER;

  const float inv_ref = 1.f / std::max(depth_ref, 1e-9f);

  // depth ramp: pale ice blue for a dusting, deep blue for a drift, violet
  // beyond four times the snowfall
  const std::vector<float> ramp_positions = {0.f, 1.f / 3.f, 2.f / 3.f, 1.f};
  const std::vector<glm::vec3> ramp_colors = {{0.80f, 0.92f, 1.00f},
                                              {0.25f, 0.62f, 0.98f},
                                              {0.10f, 0.20f, 0.80f},
                                              {0.55f, 0.10f, 0.75f}};

  const glm::vec3 drift_color = {0.22f, 0.50f, 1.00f};
  const glm::vec3 deposit_color = {1.00f, 0.50f, 0.12f};
  const glm::vec3 release_color = {0.50f, 0.16f, 0.14f};
  const glm::vec3 melted_color = {0.33f, 0.40f, 0.24f};
  const glm::vec3 neutral_ground = {0.30f, 0.30f, 0.30f};

  // The ground darkens on the slopes too steep to hold snow, which keeps the
  // relief readable where everything is bare: steepness 0 at the repose slope,
  // 1 at twice of it.
  const float inv_repose = 1.f / std::max(repose_slope, 1e-3f);
  const float width = snowpack_domain_width(shape, region.uv_rect);
  Array       steep = gradient_norm(z) * (width * inv_repose) - 1.f;
  clamp(steep, 0.f, 1.f);

  const glm::vec3 base = coloring == SPC_COVER ? ground_color : neutral_ground;
  Texture ground = colorize(steep, 0.f, 1.f, {0.f, 1.f}, {base, 0.65f * base});
  Texture snow;

  if (coloring == SPC_DEPTH)
  {
    snow = colorize(snow_depth,
                    0.f,
                    4.f * depth_ref,
                    ramp_positions,
                    ramp_colors);
  }
  else if (coloring == SPC_PROCESSES)
  {
    // deposits tint the snow, the stronger of the two wins
    snow = colorize(*p_wind,
                    0.f,
                    depth_ref,
                    {0.f, 1.f},
                    {snow_color, drift_color});
    snow = mix(snow,
               uniform_texture(shape, deposit_color),
               clamped(*p_avalanche, 0.5f * inv_ref),
               MM_LINEAR);

    // bare ground tells why it is bare: shed by gravity or melted out
    const Array shed = clamped(*p_avalanche, -inv_ref);
    const Array melted = clamped(*p_melt, inv_ref) * (1.f - shed);

    ground = mix(ground,
                 uniform_texture(shape, melted_color),
                 0.8f * melted,
                 MM_LINEAR);
    ground = mix(ground,
                 uniform_texture(shape, release_color),
                 0.8f * shed,
                 MM_LINEAR);
  }
  else
  {
    snow = uniform_texture(shape, snow_color);
  }

  Texture tex = mix(ground, snow, coverage, MM_LINEAR);

  // opaque
  tex.channels.push_back(Array(shape, 1.f));

  return tex;
}

Texture snow_colorize(const Array     &z,
                      const Array     &snow_depth,
                      float            depth_ref,
                      float            repose_slope,
                      SnowpackColoring coloring,
                      glm::vec3        snow_color,
                      glm::vec3        ground_color,
                      const UvTile    &region)
{
  const float inv_ref = 1.f / std::max(depth_ref, 1e-9f);
  const Array coverage = clamped(snow_depth, inv_ref);

  return snow_colorize(z,
                       snow_depth,
                       coverage,
                       depth_ref,
                       repose_slope,
                       coloring,
                       nullptr,
                       nullptr,
                       nullptr,
                       snow_color,
                       ground_color,
                       region);
}

} // namespace hmap
