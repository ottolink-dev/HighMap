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

// Sun directions: a few azimuths around the given one, standing for the
// course of the sun over the day.
struct Sun
{
  static constexpr int n = 3;
  float                weight[n] = {0.25f, 0.5f, 0.25f};
  float                azimuth[n]; // degrees
  float                x[n];       // horizontal direction toward the sun
  float                y[n];
  float                cos_z;
  float                sin_z;
};

Sun make_sun(const SnowpackParams &p)
{
  Sun         sun;
  const float spread = 35.f;
  const float zenith = std::clamp(p.sun_zenith, 0.f, 85.f) * cte::deg_to_rad;

  sun.cos_z = std::cos(zenith);
  sun.sin_z = std::sin(zenith);

  for (int k = 0; k < Sun::n; ++k)
  {
    sun.azimuth[k] = p.sun_azimuth + spread * float(k - 1);
    sun.x[k] = std::cos(sun.azimuth[k] * cte::deg_to_rad);
    sun.y[k] = std::sin(sun.azimuth[k] * cte::deg_to_rad);
  }

  return sun;
}

// Lit share of every cell of the meso level, cast shadows of the snow surface
// with a soft edge, interpolated to the finest level.
Array lit_share(const std::vector<SnowpackLevel> &levels,
                int                               l_meso,
                const Array                      &surface,
                const Sun                        &sun,
                float                             v_scale)
{
  Array meso_surface = l_meso > 0 ? snowpack_restrict(surface) : surface;
  for (int l = 1; l < l_meso; ++l)
    meso_surface = snowpack_restrict(meso_surface);

  // drop of a sun ray per cell traveled, in heightmap units, and the depth
  // below the shadow line at which a cell is fully shaded
  const float drop = (sun.cos_z / std::max(sun.sin_z, 1e-3f)) / v_scale *
                     levels[l_meso].h;
  const float inv_penumbra = 1.f / std::max(4.f * drop, 1e-9f);

  std::vector<Array> shadow(Sun::n);

#pragma omp parallel for schedule(static, 1)
  for (int k = 0; k < Sun::n; ++k)
    shadow[k] = shadow_grid(meso_surface, drop, sun.azimuth[k]);

  Array lit(meso_surface.shape);

#pragma omp parallel for schedule(static)
  for (int c = 0; c < lit.size(); ++c)
    for (int k = 0; k < Sun::n; ++k)
      lit.vector[c] += sun.weight[k] *
                       (1.f - smoothstep3(-shadow[k].vector[c] * inv_penumbra,
                                          0.f,
                                          1.f));

  return snowpack_prolong_to(lit, levels, l_meso, 0);
}

} // namespace

void snowpack_melt(const std::vector<SnowpackLevel> &levels,
                   int                               l_meso,
                   const Array                      &surface,
                   float                             mu0,
                   glm::vec2                         zrange,
                   const SnowpackParams             &p,
                   const Array                      *p_melting_map,
                   Array                            &snow,
                   Array                            *p_coverage,
                   Array                            *p_melt)
{
  const Array     &z = levels[0].z;
  const glm::ivec2 shape = z.shape;

  const float depth = p.snow_depth;
  const float melt_strength = std::max(p.melt_strength, 0.f);
  const float variability = std::clamp(p.variability, 0.f, 1.f);
  const bool  use_lapse = melt_strength > 0.f && !p_melting_map;
  const bool  use_sun = use_lapse && p.sun_strength > 0.f;

  // physical slope of a heightmap slope
  const float v_scale = physical_repose / mu0;
  const Sun   sun = make_sun(p);

  // insolation: lit share and slopes of the snow surface
  Array lit, hx, hy;

  if (use_sun)
  {
    lit = lit_share(levels, l_meso, surface, sun, v_scale);

    hx = gradient_x(surface);
    hy = gradient_y(surface);
  }

  // The snowline is not a contour line: besides the sun, the melt follows the
  // fine relief (ribs and bumps clear first, the snow lingers in the hollows)
  // and an irregularity of its own. The fine relief is the terrain minus its
  // smooth interpolation from a coarse level.
  const int l_relief = snowpack_level_fitting(levels, relief_dim);
  Array     smooth_z;

  if (use_lapse && l_relief > 0)
    smooth_z = snowpack_prolong_to(levels[l_relief].z, levels, l_relief, 0);

  const bool  use_relief = smooth_z.size() > 0;
  const float inv_relief = 1.f / std::max(0.5f * depth, 1e-9f);

  // irregularity of the snowline, down to a few cells of the input; smooth,
  // it is computed on the meso level and interpolated
  Array line_noise;

  if (use_lapse && variability > 0.f)
  {
    const int octaves = std::clamp(
        int(std::log2(float(shape.x) / (8.f * snowline_kw))) + 1,
        1,
        5);
    line_noise = snowpack_noise(levels,
                                l_meso,
                                snowline_kw,
                                octaves,
                                p.seed + 101u);
  }

  // grain of a thin cover, down to two cells; a coarse grid gets a coarser
  // grain rather than one it cannot sample. Only the thin cover needs it.
  const float grain_kw_level = std::min(grain_kw, 0.25f * float(shape.x));
  const FbmFunction<PerlinFunction> grain(
      PerlinFunction({grain_kw_level, grain_kw_level}, p.seed + 211u),
      std::clamp(int(std::log2(float(shape.x) / (2.f * grain_kw_level))) + 1,
                 1,
                 5),
      0.f, // weight
      0.5f,
      2.f);
  const float h = levels[0].h;

  const float inv_range = zrange.y - zrange.x > 1e-9f
                              ? 1.f / (zrange.y - zrange.x)
                              : 0.f;
  const float inv_width = 1.f / std::max(p.snowline_width, 1e-3f);
  const float inv_cover = 1.f / std::max(p.coverage_depth * depth, 1e-9f);
  const float slope_scale = float(shape.x) * v_scale;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float sv = snow(i, j);
      const float relief = use_relief ? (z(i, j) - smooth_z(i, j)) * inv_relief
                                      : 0.f;
      float       melted = 0.f;

      if (p_melting_map)
      {
        const float m = std::clamp((*p_melting_map)(i, j), 0.f, 1.f);
        melted = depth * melt_strength * m / (1.001f - m);
      }
      else if (melt_strength > 0.f)
      {
        float shift = 0.f;

        if (use_sun)
        {
          // insolation of the snow surface relative to open flat ground, per
          // unit of horizontal area like the snow depth itself
          float direct = 0.f;
          for (int k = 0; k < Sun::n; ++k)
            direct += sun.weight[k] *
                      std::max(sun.cos_z - sun.sin_z * slope_scale *
                                               (hx(i, j) * sun.x[k] +
                                                hy(i, j) * sun.y[k]),
                               0.f);

          const float insolation = std::min(lit(i, j) * direct /
                                                std::max(sun.cos_z, 0.1f),
                                            2.f);
          shift += 0.2f * p.sun_strength * (insolation - 1.f);
        }

        if (use_relief) shift += 0.05f * std::clamp(relief, -1.5f, 1.5f);

        if (variability > 0.f) shift += 0.12f * variability * line_noise(i, j);

        const float zn = inv_range > 0.f ? (z(i, j) - zrange.x) * inv_range
                                         : 0.5f;
        const float lapse = 1.f + (p.snowline + shift - zn) * inv_width;
        melted = depth * melt_strength * std::max(lapse, 0.f);
      }

      const float left = std::max(sv - melted, 0.f);

      snow(i, j) = left;
      if (p_melt) (*p_melt)(i, j) = sv - left;

      if (p_coverage)
      {
        // a thin snow cover is patchy rather than translucent: it holds in
        // the small hollows first and breaks up at the scale of a few cells
        float t = left * inv_cover;

        if (t > 0.f && t < 4.f)
        {
          float g = 0.8f * 1.4f *
                    grain((float(i) + 0.5f) * h, (float(j) + 0.5f) * h);
          if (use_relief) g -= 0.5f * std::clamp(relief, -1.f, 1.f);
          t *= std::max(1.f + g, 0.f);
        }

        (*p_coverage)(i, j) = smoothstep3((t - 0.3f) * 2.5f, 0.f, 1.f);
      }
    }
}

} // namespace hmap
