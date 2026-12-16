/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Melt of the snowpack, applied last so that the thick deposits outlive the
 * regular cover below the snowline: a linear lapse with altitude, shifted by
 * insolation and cast shadows, by the fine relief and by an irregularity of
 * its own. Also computes the ground cover. */
#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/functions/functions.hpp"
#include "highmap/gradient.hpp"
#include "highmap/math/constants.hpp"
#include "highmap/math/core.hpp"
#include "highmap/shadows.hpp"

#include "snowpack_solver.hpp"

namespace hmap
{

namespace
{

// the fine relief that modulates the melt is what this size cannot resolve
constexpr int relief_dim = 256;

// tangent of the repose angle of real snow, used to turn the slopes of the
// heightmap (whose vertical scale is unknown) into physical angles for the sun
constexpr float physical_repose = 0.8f;

// waves across the domain of the irregularity of the snowline, and of the
// grain that breaks up a thin cover
constexpr float snowline_kw = 6.f;
constexpr float grain_kw = 192.f;

// The course of the sun over the day: a few azimuths around the given one,
// `sun_spread` degrees apart, with these weights.
constexpr int   n_sun = 3;
constexpr float sun_weights[n_sun] = {0.25f, 0.5f, 0.25f};
constexpr float sun_spread = 35.f;

// Lit share of every cell of the meso level, cast shadows of the snow surface
// with a soft edge, interpolated to the finest level. `drop` is the drop of a
// sun ray per unit of horizontal distance, in heightmap units.
Array lit_share(const std::vector<Array> &z_pyramid,
                int                       l_meso,
                const Array              &surface,
                float                     sun_azimuth,
                float                     drop)
{
  const Array meso_surface = surface.resample_to_shape_mean(
      z_pyramid[l_meso].shape);

  // drop of a sun ray per cell traveled, and the depth below the shadow line
  // at which a cell is fully shaded
  const float drop_cell = drop / float(meso_surface.shape.x);
  const float inv_penumbra = 1.f / std::max(4.f * drop_cell, 1e-9f);

  std::vector<Array> shadow(n_sun);

#pragma omp parallel for schedule(static, 1)
  for (int k = 0; k < n_sun; ++k)
    shadow[k] = shadow_grid(meso_surface,
                            drop_cell,
                            sun_azimuth + sun_spread * float(k - 1));

  Array lit(meso_surface.shape);

#pragma omp parallel for schedule(static)
  for (int c = 0; c < lit.size(); ++c)
    for (int k = 0; k < n_sun; ++k)
      lit.vector[c] += sun_weights[k] *
                       (1.f - smoothstep3(-shadow[k].vector[c] * inv_penumbra,
                                          0.f,
                                          1.f));

  return snowpack_upsample(lit, z_pyramid, l_meso, 0);
}

// Insolation of the snow surface relative to open flat ground, per unit of
// horizontal area like the snow depth itself, in [0, 2]: slopes of the
// surface facing the sun and cast shadows. `v_scale` turns the slopes of the
// heightmap into physical ones.
Array insolation(const Array          &lit,
                 const Array          &surface,
                 float                 v_scale,
                 const SnowpackParams &p,
                 const UvRect         &uv_rect)
{
  const float zenith = std::clamp(p.sun_zenith, 0.f, 85.f) * cte::deg_to_rad;
  const float cos_z = std::cos(zenith);
  const float sin_z = std::sin(zenith);
  float       sun_x[n_sun], sun_y[n_sun]; // horizontal directions to the sun

  for (int k = 0; k < n_sun; ++k)
  {
    const float azimuth = p.sun_azimuth + sun_spread * float(k - 1);
    sun_x[k] = std::cos(azimuth * cte::deg_to_rad);
    sun_y[k] = std::sin(azimuth * cte::deg_to_rad);
  }

  Array out = lit;

  const Array hx = gradient_x(surface);
  const Array hy = gradient_y(surface);
  const float slope_scale = snowpack_domain_width(surface.shape, uv_rect) *
                            v_scale;
  const float inv_cos_z = 1.f / std::max(cos_z, 0.1f);

#pragma omp parallel for schedule(static)
  for (int k = 0; k < out.size(); ++k)
  {
    float direct = 0.f;
    for (int s = 0; s < n_sun; ++s)
      direct += sun_weights[s] * std::max(cos_z - sin_z * slope_scale *
                                                      (hx.vector[k] * sun_x[s] +
                                                       hy.vector[k] * sun_y[s]),
                                          0.f);

    out.vector[k] = std::min(out.vector[k] * direct * inv_cos_z, 2.f);
  }

  return out;
}

// Fine relief: the terrain minus its smooth version, in units of half the
// snowfall depth (ribs and bumps positive).
Array fine_relief(const Array &z, const Array &z_smooth, float depth)
{
  const float inv_relief = 1.f / std::max(0.5f * depth, 1e-9f);
  Array       relief(z.shape);

#pragma omp parallel for schedule(static)
  for (int k = 0; k < relief.size(); ++k)
    relief.vector[k] = (z.vector[k] - z_smooth.vector[k]) * inv_relief;

  return relief;
}

// Ground cover in [0, 1]: a thin snow cover is patchy rather than
// translucent, it holds in the small hollows first and breaks up at the scale
// of a few cells. `relief` may be empty.
void ground_cover(const Array          &snow,
                  const Array          &relief,
                  const SnowpackParams &p,
                  const UvRect         &uv_rect,
                  Array                &coverage)
{
  const glm::ivec2 shape = snow.shape;
  const float      width = snowpack_domain_width(shape, uv_rect);
  const bool       use_relief = relief.size() > 0;
  const float      inv_cover = 1.f /
                          std::max(p.coverage_depth * p.snow_depth, 1e-9f);

  // grain of a thin cover, down to two cells; a coarse grid gets a coarser
  // grain rather than one it cannot sample. Only the thin cover needs it.
  const float grain_kw_level = std::min(grain_kw, 0.25f * width);
  const FbmFunction<PerlinFunction> grain(
      PerlinFunction({grain_kw_level, grain_kw_level}, p.seed + 211u),
      std::clamp(int(std::log2(width / (2.f * grain_kw_level))) + 1, 1, 5),
      0.f, // weight
      0.5f,
      2.f);
  const float h = 1.f / width;

  // center of the first cell, in cells of the domain
  const float i0 = uv_rect.u_min * width + 0.5f;
  const float j0 = uv_rect.v_min * float(shape.y) /
                       (uv_rect.v_max - uv_rect.v_min) +
                   0.5f;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float t = snow(i, j) * inv_cover;

      if (t > 0.f && t < 4.f)
      {
        float g = 0.8f * 1.4f * grain((float(i) + i0) * h, (float(j) + j0) * h);
        if (use_relief) g -= 0.5f * std::clamp(relief(i, j), -1.f, 1.f);
        t *= std::max(1.f + g, 0.f);
      }

      coverage(i, j) = smoothstep3((t - 0.3f) * 2.5f, 0.f, 1.f);
    }
}

} // namespace

void snowpack_melt_fields(const std::vector<Array> &z_pyramid,
                          int                       l_meso,
                          const Array              &surface,
                          float                     mu0,
                          const SnowpackParams     &p,
                          bool                      has_melting_map,
                          Array                    &lit,
                          Array                    &z_smooth,
                          Array                    &line_noise)
{
  if (has_melting_map || !(p.melt_strength > 0.f)) return;

  if (p.sun_strength > 0.f)
  {
    const float zenith = std::clamp(p.sun_zenith, 0.f, 85.f) * cte::deg_to_rad;
    const float v_scale = physical_repose / mu0;
    const float drop = (std::cos(zenith) / std::max(std::sin(zenith), 1e-3f)) /
                       v_scale;

    lit = lit_share(z_pyramid, l_meso, surface, p.sun_azimuth, drop);
  }

  const int l_relief = snowpack_level_fitting(z_pyramid, relief_dim);

  if (l_relief > 0)
    z_smooth = snowpack_upsample(z_pyramid[l_relief], z_pyramid, l_relief, 0);

  if (p.variability > 0.f)
  {
    const int octaves = std::clamp(
        int(std::log2(float(z_pyramid[0].shape.x) / (8.f * snowline_kw))) + 1,
        1,
        5);
    line_noise = snowpack_noise(z_pyramid,
                                l_meso,
                                snowline_kw,
                                octaves,
                                p.seed + 101u);
  }
}

// The snowline is not a contour line: besides the sun, the melt follows the
// fine relief (ribs and bumps clear first, the snow lingers in the hollows)
// and an irregularity of its own.
void snowpack_melt(const Array          &z,
                   const Array          &surface,
                   const Array          &lit,
                   const Array          &z_smooth,
                   const Array          &line_noise,
                   float                 mu0,
                   glm::vec2             zrange,
                   const SnowpackParams &p,
                   const Array          *p_melting_map,
                   Array                &snow,
                   Array                *p_coverage,
                   Array                *p_melt,
                   const UvRect         &uv_rect)
{
  const glm::ivec2 shape = z.shape;

  const float depth = p.snow_depth;
  const float melt_strength = std::max(p.melt_strength, 0.f);
  const float variability = std::clamp(p.variability, 0.f, 1.f);
  const bool  use_sun = lit.size() > 0;

  const Array insol = use_sun ? insolation(lit,
                                           surface,
                                           physical_repose / mu0,
                                           p,
                                           uv_rect)
                              : Array();
  const Array relief = z_smooth.size() > 0 ? fine_relief(z, z_smooth, depth)
                                           : Array();

  const bool  use_relief = relief.size() > 0;
  const float inv_range = zrange.y - zrange.x > 1e-9f
                              ? 1.f / (zrange.y - zrange.x)
                              : 0.f;
  const float inv_width = 1.f / std::max(p.snowline_width, 1e-3f);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float sv = snow(i, j);
      float       melted = 0.f;

      if (p_melting_map)
      {
        const float m = std::clamp((*p_melting_map)(i, j), 0.f, 1.f);
        melted = depth * melt_strength * m / (1.001f - m);
      }
      else if (melt_strength > 0.f)
      {
        float shift = 0.f;

        if (use_sun) shift += 0.2f * p.sun_strength * (insol(i, j) - 1.f);
        if (use_relief) shift += 0.05f * std::clamp(relief(i, j), -1.5f, 1.5f);
        if (variability > 0.f) shift += 0.12f * variability * line_noise(i, j);

        const float zn = inv_range > 0.f ? (z(i, j) - zrange.x) * inv_range
                                         : 0.5f;
        const float lapse = 1.f + (p.snowline + shift - zn) * inv_width;
        melted = depth * melt_strength * std::max(lapse, 0.f);
      }

      const float left = std::max(sv - melted, 0.f);

      snow(i, j) = left;
      if (p_melt) (*p_melt)(i, j) = sv - left;
    }

  if (p_coverage) ground_cover(snow, relief, p, uv_rect, *p_coverage);
}

} // namespace hmap
