/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Wind redistribution of the snowfall: a saltation flux marched along the
 * wind picks snow up where the flow speeds up (windward slopes, convex relief)
 * and drops it where it slows down, the deposit being bounded by a wind shadow
 * surface that descends from the upwind crests (after Liston and Sturm 1998,
 * Tabler 1975 and the dune model of Werner 1995). */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/snowpack_solver.hpp"
#include "highmap/math/constants.hpp"
#include "highmap/shadows.hpp"

namespace hmap
{

namespace
{

// Marching order over a grid for a quantity transported along a direction:
// lines are visited from upstream to downstream, the value entering the cell
// `c` of a line being interpolated between the cells `c` and `c + o` of the
// previous one.
struct Sweep
{
  int            n_march = 0;
  int            n_cross = 0;
  std::ptrdiff_t s_march = 0;
  std::ptrdiff_t s_cross = 0;
  std::ptrdiff_t start = 0;
  int            o = 0;
  float          a = 0.f;    // weight of the neighbor cell
  float          b = 1.f;    // weight of the facing cell
  float          step = 1.f; // path length per line, in cells
};

Sweep make_sweep(glm::ivec2 shape, float dx, float dy)
{
  Sweep sw;
  float t; // cross displacement per line

  if (std::fabs(dy) >= std::fabs(dx))
  {
    sw.n_march = shape.y;
    sw.n_cross = shape.x;
    sw.s_cross = 1;
    sw.s_march = dy >= 0.f ? shape.x : -shape.x;
    sw.start = dy >= 0.f ? 0 : std::ptrdiff_t(shape.y - 1) * shape.x;
    t = dx / std::max(std::fabs(dy), 1e-6f);
  }
  else
  {
    sw.n_march = shape.x;
    sw.n_cross = shape.y;
    sw.s_cross = shape.x;
    sw.s_march = dx >= 0.f ? 1 : -1;
    sw.start = dx >= 0.f ? 0 : std::ptrdiff_t(shape.x - 1);
    t = dy / std::max(std::fabs(dx), 1e-6f);
  }

  sw.o = t >= 0.f ? -1 : 1;
  sw.a = std::fabs(t);
  sw.b = 1.f - sw.a;
  sw.step = std::sqrt(1.f + t * t);
  return sw;
}

// Terrain seen by the wind: slopes and a normalized curvature in [-1, 1],
// positive on convex relief.
struct WindTerrain
{
  Array gx;
  Array gy;
  Array cv;
};

WindTerrain wind_terrain(const Array &z, float h, float mu0)
{
  const glm::ivec2 shape = z.shape;

  // the wind does not feel the relief the snow buries
  Array zs = z;
  smooth_cpulse(zs, 3);

  WindTerrain wt;
  wt.gx = gradient_x(zs) / h;
  wt.gy = gradient_y(zs) / h;
  wt.cv = Array(shape);

  const int r1 = std::max(2, int(0.006f / h + 0.5f));
  const int r2 = std::max(4, int(0.02f / h + 0.5f));

  // height above the mean of a ring of eight samples, over its radius
  auto ring = [&](int i, int j, int r)
  {
    const int rd = std::max(1, int(0.7071f * float(r) + 0.5f));
    const int il = std::max(i - r, 0), ir = std::min(i + r, shape.x - 1);
    const int jl = std::max(j - r, 0), jr = std::min(j + r, shape.y - 1);
    const int idl = std::max(i - rd, 0), idr = std::min(i + rd, shape.x - 1);
    const int jdl = std::max(j - rd, 0), jdr = std::min(j + rd, shape.y - 1);

    const float mean = 0.125f * (zs(il, j) + zs(ir, j) + zs(i, jl) + zs(i, jr) +
                                 zs(idl, jdl) + zs(idr, jdl) + zs(idl, jdr) +
                                 zs(idr, jdr));

    return (zs(i, j) - mean) / (float(r) * h);
  };

#pragma omp parallel for schedule(static)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float c = 0.5f * (ring(i, j, r1) + ring(i, j, r2));
      wt.cv(i, j) = std::clamp(c / (0.5f * mu0), -1.f, 1.f);
    }

  return wt;
}

// One wind direction: marches the saltation flux and returns the depth change
// (deposit minus erosion) of every cell.
Array wind_march(const Array          &z,
                 const Array          &snowfall,
                 const WindTerrain    &wt,
                 float                 angle,
                 float                 h,
                 float                 mu0,
                 const SnowpackParams &p)
{
  const float cx = std::cos(angle);
  const float cy = std::sin(angle);
  const Sweep sw = make_sweep(z.shape, cx, cy);
  const int   nc = sw.n_cross;

  const float strength = std::max(p.wind_strength, 0.f);
  const float depth = p.snow_depth;
  const float fetch = std::max(p.drift_length, 2.f * h);
  const float lh = sw.step * h; // path length across one line

  // saturated flux over open flat ground, and the relaxation of the flux
  // toward its capacity when loading (slow) and unloading (fast)
  const float q_ref = depth * fetch * strength;
  const float k_sat = 1.f - std::exp(-lh / fetch);
  const float k_dep = 1.f - std::exp(-lh / (0.5f * fetch));

  // The wind shadow descends from the upwind crests with the slope of a lee
  // drift, cells below it are sheltered. It is the shadow of a light coming
  // from upwind.
  const Array shadow = shadow_grid(z,
                                   0.3f * mu0 * h,
                                   angle * cte::rad_to_deg + 180.f);
  const float inv_shelter = 1.f / std::max(0.5f * depth, 1e-9f);

  const float erodible = std::min(strength, 0.95f) * lh;
  const float open_deposit = 0.5f * depth * strength;
  const float inv_lh = 1.f / lh;
  const float inv_mu = 1.f / mu0;

  const float *pa = snowfall.vector.data();
  const float *psh = shadow.vector.data();
  const float *pgx = wt.gx.vector.data();
  const float *pgy = wt.gy.vector.data();
  const float *pcv = wt.cv.vector.data();

  Array  out(z.shape);
  float *po = out.vector.data();

  // wind speed-up factor from the slope along the wind and the curvature
  auto exposure = [&](std::ptrdiff_t k)
  {
    const float sl = std::clamp((pgx[k] * cx + pgy[k] * cy) * inv_mu,
                                -1.f,
                                1.f);
    return 1.f + 0.5f * (0.6f * sl + 0.4f * pcv[k]);
  };

  std::vector<float> q0(nc), q1(nc);

  // upwind border: the flux comes in at equilibrium with the snow lying there
  const float inv_depth = 1.f / depth;

  for (int c = 0; c < nc; ++c)
  {
    const std::ptrdiff_t k = sw.start + c * sw.s_cross;
    const float          w = exposure(k);
    q0[c] = q_ref * w * w * w * std::min(pa[k] * inv_depth, 1.f);
  }

  for (int m = 1; m < sw.n_march; ++m)
  {
    const std::ptrdiff_t base = sw.start + m * sw.s_march;

    for (int c = 0; c < nc; ++c)
    {
      const int   cn = std::clamp(c + sw.o, 0, nc - 1);
      const float q_in = sw.a * q0[cn] + sw.b * q0[c];

      const std::ptrdiff_t k = base + c * sw.s_cross;

      // the snow that falls buries the relief lower than it is deep before
      // the wind can work on it: only the part of the shadow deeper than the
      // snowfall shelters, otherwise every small step of the terrain collects
      // a drift line
      const float below = std::max(-psh[k] - pa[k], 0.f);
      const float shelter = std::min(1.f, below * inv_shelter);

      const float w = exposure(k);
      const float capacity = q_ref * w * w * w * (1.f - shelter);

      const float erosion = std::min(std::max(0.f, capacity - q_in) * k_sat,
                                     erodible * pa[k]);
      const float deposit = std::min(std::max(0.f, q_in - capacity) * k_dep,
                                     (0.8f * below + open_deposit) * lh);

      q1[c] = q_in + erosion - deposit;
      po[k] = (deposit - erosion) * inv_lh;
    }

    q0.swap(q1);
  }

  return out;
}

} // namespace

Array snowpack_wind(const SnowpackLevel  &level,
                    float                 mu0,
                    const SnowpackParams &p)
{
  const WindTerrain wt = wind_terrain(level.z, level.h, mu0);

  // a few directions around the prevailing one, to avoid streaks
  const int   n_dirs = 3;
  const float spread = 18.f * cte::deg_to_rad;
  const float weights[n_dirs] = {0.25f, 0.5f, 0.25f};
  const float angle = p.wind_angle * cte::deg_to_rad;

  std::vector<Array> parts(n_dirs);

#pragma omp parallel for schedule(static, 1)
  for (int d = 0; d < n_dirs; ++d)
    parts[d] = wind_march(level.z,
                          level.a,
                          wt,
                          angle + spread * float(d - 1),
                          level.h,
                          mu0,
                          p);

  Array out = weights[0] * parts[0];
  for (int d = 1; d < n_dirs; ++d)
    out += weights[d] * parts[d];

  // The march switches from scour to deposit within a cell or two where the
  // flow crosses a crest, and a deposit starts at full strength: the depth
  // change has steps, as high as the drifts are deep. Snow settles them into
  // ramps (the edges of a drift are never vertical), and the relaxation of
  // the finest levels is too short-sighted to do it, so the change is
  // smoothed here over a length that grows with the depth, like settling. The
  // kernel is symmetric and the borders are repeated, which keeps the mass.
  const float settle_len = 2.f * std::max(p.settling, 0.f) / mu0 * p.snow_depth;
  const float sigma = std::clamp(0.5f * settle_len, 0.002f, 0.02f) / level.h;

  // the cubic pulse kernel has a standard deviation of a third of its radius
  smooth_cpulse(out, int(3.f * sigma + 0.5f));

  return out;
}

} // namespace hmap
