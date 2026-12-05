/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>

#include <glm/glm.hpp>

#include "highmap/array.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/snowpack_core.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/texture.hpp"

namespace hmap
{

Array snowpack(const Array          &z,
               const SnowpackParams &params,
               const Array          *p_depth_map,
               const Array          *p_melting_map,
               SnowpackLayers       *p_layers)
{
  if (!validate_non_empty(z)) return Array();
  if (p_depth_map && !validate_same_shape(z, *p_depth_map)) return Array();
  if (p_melting_map && !validate_same_shape(z, *p_melting_map)) return Array();

  const glm::ivec2 shape = z.shape;
  Array            snow(shape);

  snowpack_core::Fields out;
  out.snow = snow.vector.data();

  if (p_layers)
  {
    p_layers->coverage = Array(shape);
    p_layers->wind = Array(shape);
    p_layers->avalanche = Array(shape);
    p_layers->melt = Array(shape);

    out.coverage = p_layers->coverage.vector.data();
    out.wind = p_layers->wind.vector.data();
    out.avalanche = p_layers->avalanche.vector.data();
    out.melt = p_layers->melt.vector.data();
  }

  snowpack_core::Stats stats;

  snowpack_core::run(z.vector.data(),
                     shape.x,
                     shape.y,
                     params,
                     p_depth_map ? p_depth_map->vector.data() : nullptr,
                     p_melting_map ? p_melting_map->vector.data() : nullptr,
                     out,
                     &stats);

  if (p_layers) p_layers->repose_slope = stats.repose_slope;

  return snow;
}

Texture snowpack_colorize(const Array          &z,
                          const Array          &snow_depth,
                          const SnowpackLayers &layers,
                          float                 depth_ref,
                          SnowpackColoring      coloring,
                          glm::vec3             snow_color,
                          glm::vec3             ground_color)
{
  if (!validate_non_empty(z)) return Texture();
  if (!validate_same_shape(z, snow_depth)) return Texture();
  if (!validate_same_shape(z, layers.coverage)) return Texture();

  const glm::ivec2 shape = z.shape;
  Texture          tex(shape, 4, 1.f);

  // the process view needs every layer, fall back to the cover otherwise
  const bool has_layers = layers.wind.shape == shape &&
                          layers.avalanche.shape == shape &&
                          layers.melt.shape == shape;

  if (coloring == SPC_PROCESSES && !has_layers) coloring = SPC_COVER;

  const float inv_ref = 1.f / std::max(depth_ref, 1e-9f);

  // the ground darkens on the slopes too steep to hold snow, which keeps the
  // relief readable where everything is bare
  const float nx = float(shape.x);
  const float inv_repose = 1.f / std::max(layers.repose_slope, 1e-3f);

  // depth ramp: pale ice blue for a dusting, deep blue for a drift, violet
  // beyond four times the snowfall
  const glm::vec3 ramp[4] = {{0.80f, 0.92f, 1.00f},
                             {0.25f, 0.62f, 0.98f},
                             {0.10f, 0.20f, 0.80f},
                             {0.55f, 0.10f, 0.75f}};

  const glm::vec3 drift_color = {0.22f, 0.50f, 1.00f};
  const glm::vec3 deposit_color = {1.00f, 0.50f, 0.12f};
  const glm::vec3 release_color = {0.50f, 0.16f, 0.14f};
  const glm::vec3 melted_color = {0.33f, 0.40f, 0.24f};
  const glm::vec3 neutral_ground = {0.30f, 0.30f, 0.30f};

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
  {
    const int jm = std::max(j - 1, 0);
    const int jp = std::min(j + 1, shape.y - 1);

    for (int i = 0; i < shape.x; ++i)
    {
      const int im = std::max(i - 1, 0);
      const int ip = std::min(i + 1, shape.x - 1);

      const float gx = 0.5f * (z(ip, j) - z(im, j)) * nx;
      const float gy = 0.5f * (z(i, jp) - z(i, jm)) * nx;
      const float steep = std::clamp(std::sqrt(gx * gx + gy * gy) * inv_repose -
                                         1.f,
                                     0.f,
                                     1.f);

      const float cover = layers.coverage(i, j);
      const float depth = snow_depth(i, j) * inv_ref;

      glm::vec3 ground = ground_color * (1.f - 0.35f * steep);
      glm::vec3 snow = snow_color;

      if (coloring == SPC_DEPTH)
      {
        const float t = std::clamp(depth / 4.f, 0.f, 1.f) * 3.f;
        const int   k = std::min(int(t), 2);
        snow = glm::mix(ramp[k], ramp[k + 1], t - float(k));
        ground = neutral_ground * (1.f - 0.35f * steep);
      }
      else if (coloring == SPC_PROCESSES)
      {
        const float wind = layers.wind(i, j) * inv_ref;
        const float aval = layers.avalanche(i, j) * inv_ref;
        const float melt = layers.melt(i, j) * inv_ref;

        // deposits tint the snow, the stronger of the two wins
        const float drift = std::clamp(wind, 0.f, 1.f);
        const float deposit = std::clamp(0.5f * aval, 0.f, 1.f);

        snow = glm::mix(snow_color, drift_color, drift);
        snow = glm::mix(snow, deposit_color, deposit);

        // bare ground tells why it is bare: shed by gravity or melted out
        const float shed = std::clamp(-aval, 0.f, 1.f);
        const float melted = std::clamp(melt, 0.f, 1.f) * (1.f - shed);

        ground = neutral_ground * (1.f - 0.35f * steep);
        ground = glm::mix(ground, melted_color, 0.8f * melted);
        ground = glm::mix(ground, release_color, 0.8f * shed);
      }

      const glm::vec3 color = glm::mix(ground, snow, cover);

      tex.channels[0](i, j) = color.r;
      tex.channels[1](i, j) = color.g;
      tex.channels[2](i, j) = color.b;
    }
  }

  return tex;
}

} // namespace hmap
