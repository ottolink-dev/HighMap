/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Multiresolution snowpack solver.
 *
 * The snowpack is solved from a coarse grid up to the input resolution. Each
 * level starts from the solution of the coarser one, corrected for the relief
 * that level could not see, and runs a small number of relaxation steps. Long
 * range transport is therefore paid on the small grids and the cost of the
 * whole solve stays close to a few tens of sweeps over the input.
 *
 * Processes, in the order they are applied:
 *
 * - snowfall, increasing with altitude;
 * - wind drift: a saltation flux marched along the wind picks snow up where
 *   the flow speeds up (windward slopes, convex relief) and drops it where it
 *   slows down, the deposit being bounded by a wind shadow surface that
 *   descends from the upwind crests (after Liston and Sturm 1998, Tabler 1975
 *   and the dune model of Werner 1995);
 * - gravity: resting snow fails where the snow surface is steeper than a
 *   depth dependent critical slope (Mohr-Coulomb like, a thin layer holds on
 *   slopes a thick one cannot); the released snow feeds a flowing layer that
 *   runs down the surface and settles on gentle ground and in hollows (two
 *   layer picture of Bouchaud et al. 1994, holding depth after Bernhardt and
 *   Schulz 2010);
 * - settling: depth dependent diffusion of the snow surface, which buries the
 *   relief smaller than the snow is deep;
 * - melt, applied last so that the thick deposits outlive the regular cover
 *   below the snowline: a linear lapse with altitude, shifted by insolation
 *   and cast shadows. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "highmap/internal/snowpack_core.hpp"

namespace hmap::snowpack_core
{

namespace
{

// --- Internal constants

constexpr float k_pi = 3.14159265358979f;

// largest dimension of the coarsest level
constexpr int k_coarsest_dim = 64;

// wind and cast shadows are meso-scale processes: they are solved on the
// first level that fits in this size and interpolated below
constexpr int k_meso_dim = 1024;

// slope statistics of the relative repose slope are taken at this size
constexpr int k_stats_dim = 512;

// snow still flowing at the end of the solve finishes its run at this size
constexpr int k_runout_dim = 256;

// the fine relief that modulates the melt is what this size cannot resolve
constexpr int k_relief_dim = 256;

// the elevation range of the terrain is measured at this size
constexpr int k_range_dim = 256;

// distance over which a thin flow of snow dies out on gentle ground
constexpr float k_settling_length = 0.015f;

// cohesion depth at full stickiness, as a share of the snowfall depth
constexpr float k_cohesion = 0.3f;

// a slope holding less than this share of the snowfall depth counts as bare
// rock when the repose slope is derived from the terrain
constexpr float k_bare_depth = 0.1f;

// share of the unstable excess released per step
constexpr float k_entrain = 0.5f;

// explicit diffusion number bound of the settling term, and largest share
// of a cell depth that settling may move through one face per step
constexpr float k_creep_max = 0.15f;
constexpr float k_creep_limit = 0.15f;

// tangent of the repose angle of real snow, used to turn the slopes of the
// heightmap (whose vertical scale is unknown) into physical angles for the
// sun and for the lee side of the wind
constexpr float k_physical_repose = 0.8f;

constexpr float k_huge = 1e30f;

// level of the ghost cells of a closed border; its square must stay finite
constexpr float k_wall = 1e15f;

// -----------------------------------------------------------------------------
// Grid with a one-cell ghost border
// -----------------------------------------------------------------------------

struct Grid
{
  int                nx = 0;
  int                ny = 0;
  std::ptrdiff_t     stride = 0;
  std::vector<float> data;

  Grid() = default;

  Grid(int nx_, int ny_, float value = 0.f)
      : nx(nx_),
        ny(ny_),
        stride(nx_ + 2),
        data(std::size_t(nx_ + 2) * std::size_t(ny_ + 2), value)
  {
  }

  // rows are valid for j in [-1, ny] and cells for i in [-1, nx]
  float *row(int j)
  {
    return this->data.data() + (j + 1) * this->stride + 1;
  }

  const float *row(int j) const
  {
    return this->data.data() + (j + 1) * this->stride + 1;
  }
};

inline float sq(float v)
{
  return v * v;
}

inline float smoothstep01(float t)
{
  t = std::clamp(t, 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

void ghost_clamp(Grid &g)
{
  const int nx = g.nx;
  const int ny = g.ny;

  for (int j = 0; j < ny; ++j)
  {
    float *r = g.row(j);
    r[-1] = r[0];
    r[nx] = r[nx - 1];
  }

  float       *top = g.row(-1);
  float       *bot = g.row(ny);
  const float *first = g.row(0);
  const float *last = g.row(ny - 1);

  for (int i = -1; i <= nx; ++i)
  {
    top[i] = first[i];
    bot[i] = last[i];
  }
}

void ghost_extrapolate(Grid &g)
{
  const int nx = g.nx;
  const int ny = g.ny;

  for (int j = 0; j < ny; ++j)
  {
    float *r = g.row(j);
    r[-1] = 2.f * r[0] - r[1];
    r[nx] = 2.f * r[nx - 1] - r[nx - 2];
  }

  float       *top = g.row(-1);
  float       *bot = g.row(ny);
  const float *r0 = g.row(0);
  const float *r1 = g.row(1);
  const float *rn = g.row(ny - 1);
  const float *rm = g.row(ny - 2);

  for (int i = -1; i <= nx; ++i)
  {
    top[i] = 2.f * r0[i] - r1[i];
    bot[i] = 2.f * rn[i] - rm[i];
  }
}

void ghost_value(Grid &g, float value)
{
  const int nx = g.nx;
  const int ny = g.ny;

  for (int j = 0; j < ny; ++j)
  {
    float *r = g.row(j);
    r[-1] = value;
    r[nx] = value;
  }

  float *top = g.row(-1);
  float *bot = g.row(ny);

  for (int i = -1; i <= nx; ++i)
  {
    top[i] = value;
    bot[i] = value;
  }
}

// -----------------------------------------------------------------------------
// Transfers between levels
// -----------------------------------------------------------------------------

// 2x2 mean, the source must have clamped ghosts
Grid restrict_mean(const Grid &f)
{
  Grid      c((f.nx + 1) / 2, (f.ny + 1) / 2);
  const int nx = c.nx;
  const int ny = c.ny;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *r0 = f.row(2 * j);
    const float *r1 = f.row(2 * j + 1);
    float       *rc = c.row(j);

    for (int i = 0; i < nx; ++i)
      rc[i] = 0.25f * (r0[2 * i] + r0[2 * i + 1] + r1[2 * i] + r1[2 * i + 1]);
  }

  ghost_clamp(c);
  return c;
}

// cell-centered bilinear interpolation of one row of a coarse grid (clamped
// ghosts) to the fine row `j` of width `nxf`
void prolong_row(const Grid &c, int j, int nxf, float *dst)
{
  const int    jc = j >> 1;
  const float *ra = c.row(jc);
  const float *rb = c.row((j & 1) ? jc + 1 : jc - 1);
  const int    n2 = nxf >> 1;

  for (int ic = 0; ic < n2; ++ic)
  {
    const float am = 0.75f * ra[ic - 1] + 0.25f * rb[ic - 1];
    const float a0 = 0.75f * ra[ic] + 0.25f * rb[ic];
    const float ap = 0.75f * ra[ic + 1] + 0.25f * rb[ic + 1];

    dst[2 * ic] = 0.75f * a0 + 0.25f * am;
    dst[2 * ic + 1] = 0.75f * a0 + 0.25f * ap;
  }

  if (nxf & 1)
  {
    const float am = 0.75f * ra[n2 - 1] + 0.25f * rb[n2 - 1];
    const float a0 = 0.75f * ra[n2] + 0.25f * rb[n2];
    dst[nxf - 1] = 0.75f * a0 + 0.25f * am;
  }
}

Grid prolong(const Grid &c, int nxf, int nyf)
{
  Grid f(nxf, nyf);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < nyf; ++j)
    prolong_row(c, j, nxf, f.row(j));

  ghost_clamp(f);
  return f;
}

// -----------------------------------------------------------------------------
// Smooth pseudo-random field (value noise)
// -----------------------------------------------------------------------------

inline float lattice_value(int ix, int iy, std::uint32_t seed)
{
  std::uint32_t h = std::uint32_t(ix) * 0x8da6b343u ^
                    std::uint32_t(iy) * 0xd8163841u ^ (seed * 0xcb1ab31fu);
  h ^= h >> 15;
  h *= 0x2c1b3c6du;
  h ^= h >> 12;
  h *= 0x297a2d39u;
  h ^= h >> 15;
  return float(h & 0xffffffu) * (2.f / 16777215.f) - 1.f;
}

float value_noise(float x, float y, std::uint32_t seed)
{
  const float fx = std::floor(x);
  const float fy = std::floor(y);
  const int   ix = int(fx);
  const int   iy = int(fy);
  float       tx = x - fx;
  float       ty = y - fy;

  tx = tx * tx * tx * (tx * (tx * 6.f - 15.f) + 10.f);
  ty = ty * ty * ty * (ty * (ty * 6.f - 15.f) + 10.f);

  const float v00 = lattice_value(ix, iy, seed);
  const float v10 = lattice_value(ix + 1, iy, seed);
  const float v01 = lattice_value(ix, iy + 1, seed);
  const float v11 = lattice_value(ix + 1, iy + 1, seed);

  const float a = v00 + tx * (v10 - v00);
  const float b = v01 + tx * (v11 - v01);
  return a + ty * (b - a);
}

// two octaves, roughly in [-1, 1]
inline float soft_noise(float x, float y, std::uint32_t seed)
{
  return 0.67f * value_noise(x, y, seed) +
         0.33f * value_noise(2.03f * x + 7.1f, 2.03f * y + 3.7f, seed + 17u);
}

// `octaves` octaves with a gain of 0.55, roughly in [-1, 1]
inline float fractal_noise(float x, float y, std::uint32_t seed, int octaves)
{
  float sum = 0.f;
  float norm = 0.f;
  float amp = 1.f;

  for (int o = 0; o < octaves; ++o)
  {
    sum += amp * value_noise(x, y, seed + 31u * std::uint32_t(o));
    norm += amp;
    amp *= 0.55f;
    x = 2.03f * x + 5.3f;
    y = 2.03f * y + 1.9f;
  }

  return sum / norm;
}

// -----------------------------------------------------------------------------
// Slopes
// -----------------------------------------------------------------------------

// downhill gradient magnitude times the cell size (Rouy-Tourin upwinding):
// monotone, and it sees the cell-to-cell steps a centered difference misses
inline float downhill_drop(const float *rm,
                           const float *rc,
                           const float *rp,
                           int          i)
{
  const float hc = rc[i];
  const float gx = std::max(std::max(hc - rc[i + 1], hc - rc[i - 1]), 0.f);
  const float gy = std::max(std::max(hc - rp[i], hc - rm[i]), 0.f);
  return std::sqrt(gx * gx + gy * gy);
}

// depth a slope can hold, `x` being the slope relative to the repose slope
inline float holding_depth(float x, float c0)
{
  const float e = x - 1.f;
  return e > 0.f ? c0 / std::max(e * e, 1e-12f) : k_huge;
}

// Slope below which the given share of the cells lies, among the cells
// higher than `z_floor`: the repose slope is meant to split the ground that
// keeps its snow, and the low ground that melts out would only dilute the
// statistics. Falls back to the whole grid when too few cells qualify.
float slope_quantile(const Grid &z, float h, float quantile, float z_floor)
{
  const int nx = z.nx;
  const int ny = z.ny;

  auto collect = [&](float floor_value)
  {
    std::vector<float> slopes;
    slopes.reserve(std::size_t(nx) * std::size_t(ny));

    for (int j = 0; j < ny; ++j)
    {
      const float *rm = z.row(j - 1);
      const float *rc = z.row(j);
      const float *rp = z.row(j + 1);

      for (int i = 0; i < nx; ++i)
      {
        if (rc[i] < floor_value) continue;

        const float gx = 0.5f * (rc[i + 1] - rc[i - 1]);
        const float gy = 0.5f * (rp[i] - rm[i]);
        slopes.push_back(std::sqrt(gx * gx + gy * gy) / h);
      }
    }

    return slopes;
  };

  std::vector<float> slopes = collect(z_floor);

  if (slopes.size() < std::size_t(nx) * std::size_t(ny) / 50 + 1)
    slopes = collect(-k_huge);

  const std::size_t n = slopes.size();
  const std::size_t k = std::min(
      n - 1,
      std::size_t(std::clamp(quantile, 0.f, 1.f) * float(n)));

  std::nth_element(slopes.begin(),
                   slopes.begin() + std::ptrdiff_t(k),
                   slopes.end());
  return slopes[k];
}

// -----------------------------------------------------------------------------
// Directional sweeps
// -----------------------------------------------------------------------------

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

Sweep make_sweep(const Grid &g, float dx, float dy)
{
  Sweep sw;
  float t; // cross displacement per line

  if (std::fabs(dy) >= std::fabs(dx))
  {
    sw.n_march = g.ny;
    sw.n_cross = g.nx;
    sw.s_cross = 1;
    sw.s_march = dy >= 0.f ? g.stride : -g.stride;
    sw.start = dy >= 0.f ? 0 : std::ptrdiff_t(g.ny - 1) * g.stride;
    t = dx / std::max(std::fabs(dy), 1e-6f);
  }
  else
  {
    sw.n_march = g.nx;
    sw.n_cross = g.ny;
    sw.s_cross = g.stride;
    sw.s_march = dx >= 0.f ? 1 : -1;
    sw.start = dx >= 0.f ? 0 : std::ptrdiff_t(g.nx - 1);
    t = dy / std::max(std::fabs(dx), 1e-6f);
  }

  sw.o = t >= 0.f ? -1 : 1;
  sw.a = std::fabs(t);
  sw.b = 1.f - sw.a;
  sw.step = std::sqrt(1.f + t * t);
  return sw;
}

// -----------------------------------------------------------------------------
// Wind redistribution
// -----------------------------------------------------------------------------

void smooth_binomial(Grid &g)
{
  const int nx = g.nx;
  const int ny = g.ny;
  Grid      tmp(nx, ny);

  ghost_clamp(g);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *r = g.row(j);
    float       *t = tmp.row(j);

    for (int i = 0; i < nx; ++i)
      t[i] = 0.25f * (r[i - 1] + r[i + 1]) + 0.5f * r[i];
  }

  ghost_clamp(tmp);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *tm = tmp.row(j - 1);
    const float *tc = tmp.row(j);
    const float *tp = tmp.row(j + 1);
    float       *r = g.row(j);

    for (int i = 0; i < nx; ++i)
      r[i] = 0.25f * (tm[i] + tp[i]) + 0.5f * tc[i];
  }

  ghost_clamp(g);
}

struct WindFields
{
  Grid gx; // terrain slope along i
  Grid gy; // terrain slope along j
  Grid cv; // normalized curvature in [-1, 1], positive on convex relief
};

// One wind direction: marches the saltation flux and writes the depth change
// (deposit minus erosion) of every cell.
void wind_march(const Grid           &z,
                const Grid           &snowfall,
                const WindFields     &wf,
                Grid                 &out,
                float                 cx,
                float                 cy,
                float                 h,
                float                 mu0,
                const SnowpackParams &p)
{
  const Sweep sw = make_sweep(z, cx, cy);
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

  // the wind shadow descends from the upwind crests with the slope of a lee
  // drift, cells below it are sheltered
  const float lee_drop = 0.3f * mu0 * lh;
  const float inv_shelter = 1.f / std::max(0.5f * depth, 1e-9f);

  const float erodible = std::min(strength, 0.95f) * lh;
  const float open_deposit = 0.5f * depth * strength;
  const float inv_lh = 1.f / lh;
  const float inv_mu = 1.f / mu0;

  const float *pz = z.row(0);
  const float *pa = snowfall.row(0);
  const float *pgx = wf.gx.row(0);
  const float *pgy = wf.gy.row(0);
  const float *pcv = wf.cv.row(0);
  float       *po = out.row(0);

  // wind speed-up factor from the slope along the wind and the curvature
  auto exposure = [&](std::ptrdiff_t k)
  {
    const float sl = std::clamp((pgx[k] * cx + pgy[k] * cy) * inv_mu,
                                -1.f,
                                1.f);
    return 1.f + 0.5f * (0.6f * sl + 0.4f * pcv[k]);
  };

  std::vector<float> q0(nc), q1(nc), hs0(nc), hs1(nc);

  // upwind border: the flux comes in at equilibrium with the snow lying there
  const float inv_depth = 1.f / depth;

  for (int c = 0; c < nc; ++c)
  {
    const std::ptrdiff_t k = sw.start + c * sw.s_cross;
    const float          w = exposure(k);
    q0[c] = q_ref * w * w * w * std::min(pa[k] * inv_depth, 1.f);
    hs0[c] = pz[k];
    po[k] = 0.f;
  }

  for (int m = 1; m < sw.n_march; ++m)
  {
    const std::ptrdiff_t base = sw.start + m * sw.s_march;

    for (int c = 0; c < nc; ++c)
    {
      const int   cn = std::clamp(c + sw.o, 0, nc - 1);
      const float q_in = sw.a * q0[cn] + sw.b * q0[c];
      const float h_in = sw.a * hs0[cn] + sw.b * hs0[c] - lee_drop;

      const std::ptrdiff_t k = base + c * sw.s_cross;
      const float          zk = pz[k];
      const float          hs = std::max(zk, h_in);
      // the snow that falls buries the relief lower than it is deep before
      // the wind can work on it: only the part of the shadow deeper than
      // the snowfall shelters, otherwise every small step of the terrain
      // collects a drift line
      const float below = std::max(hs - zk - pa[k], 0.f);
      const float shelter = std::min(1.f, below * inv_shelter);

      const float w = exposure(k);
      const float capacity = q_ref * w * w * w * (1.f - shelter);

      const float erosion = std::min(std::max(0.f, capacity - q_in) * k_sat,
                                     erodible * pa[k]);
      const float deposit = std::min(std::max(0.f, q_in - capacity) * k_dep,
                                     (0.8f * below + open_deposit) * lh);

      q1[c] = q_in + erosion - deposit;
      hs1[c] = hs;
      po[k] = (deposit - erosion) * inv_lh;
    }

    q0.swap(q1);
    hs0.swap(hs1);
  }
}

// Depth change of the snowfall under the wind, on the grid of `z`.
Grid wind_redistribution(const Grid           &z,
                         const Grid           &snowfall,
                         float                 h,
                         float                 mu0,
                         const SnowpackParams &p)
{
  const int nx = z.nx;
  const int ny = z.ny;

  // the wind does not feel the relief the snow buries
  Grid zs = z;
  smooth_binomial(zs);
  smooth_binomial(zs);

  WindFields wf{Grid(nx, ny), Grid(nx, ny), Grid(nx, ny)};

  const int r1 = std::max(2, int(0.006f / h + 0.5f));
  const int r2 = std::max(4, int(0.02f / h + 0.5f));

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *rc = zs.row(j);
    const float *rm = zs.row(j - 1);
    const float *rp = zs.row(j + 1);
    float       *pgx = wf.gx.row(j);
    float       *pgy = wf.gy.row(j);
    float       *pcv = wf.cv.row(j);

    // height above the mean of a ring of eight samples, over its radius
    auto ring = [&](int i, int r)
    {
      const int rd = std::max(1, int(0.7071f * float(r) + 0.5f));
      const int il = std::max(i - r, 0), ir = std::min(i + r, nx - 1);
      const int jl = std::max(j - r, 0), jr = std::min(j + r, ny - 1);
      const int idl = std::max(i - rd, 0), idr = std::min(i + rd, nx - 1);
      const int jdl = std::max(j - rd, 0), jdr = std::min(j + rd, ny - 1);

      const float mean = 0.125f *
                         (rc[il] + rc[ir] + zs.row(jl)[i] + zs.row(jr)[i] +
                          zs.row(jdl)[idl] + zs.row(jdl)[idr] +
                          zs.row(jdr)[idl] + zs.row(jdr)[idr]);

      return (rc[i] - mean) / (float(r) * h);
    };

    for (int i = 0; i < nx; ++i)
    {
      pgx[i] = 0.5f * (rc[i + 1] - rc[i - 1]) / h;
      pgy[i] = 0.5f * (rp[i] - rm[i]) / h;

      const float c = 0.5f * (ring(i, r1) + ring(i, r2));
      pcv[i] = std::clamp(c / (0.5f * mu0), -1.f, 1.f);
    }
  }

  // a few directions around the prevailing one, to avoid streaks
  const int   n_dirs = 3;
  const float spread = 18.f * k_pi / 180.f;
  const float weights[n_dirs] = {0.25f, 0.5f, 0.25f};
  const float angle = p.wind_angle * k_pi / 180.f;

  std::vector<Grid> parts(n_dirs);

#pragma omp parallel for schedule(static, 1)
  for (int d = 0; d < n_dirs; ++d)
  {
    const float a = angle + spread * float(d - 1);
    parts[d] = Grid(nx, ny);
    wind_march(z, snowfall, wf, parts[d], std::cos(a), std::sin(a), h, mu0, p);
  }

  Grid out(nx, ny);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    float *ro = out.row(j);

    for (int i = 0; i < nx; ++i)
    {
      float v = 0.f;
      for (int d = 0; d < n_dirs; ++d)
        v += weights[d] * parts[d].row(j)[i];
      ro[i] = v;
    }
  }

  ghost_clamp(out);

  // The march switches from scour to deposit within a cell or two where the
  // flow crosses a crest, and a deposit starts at full strength: the depth
  // change has steps, as high as the drifts are deep. Snow settles them
  // into ramps (the edges of a drift are never vertical), and the relaxation
  // of the finest levels is too short-sighted to do it, so the change is
  // smoothed here over a length that grows with the depth, like settling.
  // A binomial pass adds half a cell squared of variance and keeps the mass.
  const float settle_len = 2.f * std::max(p.settling, 0.f) / mu0 * p.snow_depth;
  const float sigma = std::clamp(0.5f * settle_len, 0.002f, 0.02f) / h;
  const int   n_pass = std::min(int(std::ceil(2.f * sigma * sigma)), 400);

  for (int k = 0; k < n_pass; ++k)
    smooth_binomial(out);

  return out;
}

// -----------------------------------------------------------------------------
// Cast shadows
// -----------------------------------------------------------------------------

// Lit share of every cell for light traveling along (lx, ly) and dropping
// by `drop` per cell traveled. `penumbra` is the depth below the shadow
// line at which a cell is fully shaded.
void shadow_march(const Grid &surface,
                  Grid       &lit,
                  float       lx,
                  float       ly,
                  float       drop,
                  float       penumbra,
                  float       weight)
{
  const Sweep sw = make_sweep(surface, lx, ly);
  const int   nc = sw.n_cross;
  const float line_drop = drop * sw.step;
  const float inv_pen = 1.f / std::max(penumbra, 1e-9f);

  const float *ph = surface.row(0);
  float       *pl = lit.row(0);

  std::vector<float> hs0(nc), hs1(nc);

  for (int c = 0; c < nc; ++c)
  {
    const std::ptrdiff_t k = sw.start + c * sw.s_cross;
    hs0[c] = ph[k];
    pl[k] += weight;
  }

  for (int m = 1; m < sw.n_march; ++m)
  {
    const std::ptrdiff_t base = sw.start + m * sw.s_march;

    for (int c = 0; c < nc; ++c)
    {
      const int   cn = std::clamp(c + sw.o, 0, nc - 1);
      const float h_in = sw.a * hs0[cn] + sw.b * hs0[c] - line_drop;

      const std::ptrdiff_t k = base + c * sw.s_cross;
      const float          hk = ph[k];
      const float          hs = std::max(hk, h_in);

      hs1[c] = hs;
      pl[k] += weight * (1.f - smoothstep01((hs - hk) * inv_pen));
    }

    hs0.swap(hs1);
  }
}

// -----------------------------------------------------------------------------
// Relaxation
// -----------------------------------------------------------------------------

struct RelaxParams
{
  float mu_h; // repose slope times the cell size
  float inv_mu_h;
  float c0;       // cohesion depth scale
  float dep_a;    // cell size over the runout length
  float inv_stop; // inverse of the relative slope where settling stops
  float friction; // drop a cell needs for flowing snow to leave it
  float creep_k;  // settling diffusion number per squared depth
};

// First half of a step. For every cell: release of the unstable resting
// snow, settling of the flowing snow, creep of the surface; writes the new
// depth and surface, and the flowing depth leaving the cell divided by the
// sum of its outflow weights (`q`).
void relax_release(const Grid        &H,
                   const Grid        &s,
                   const Grid        &r,
                   Grid              &H2,
                   Grid              &s2,
                   Grid              &q,
                   const RelaxParams &P)
{
  const int nx = H.nx;
  const int ny = H.ny;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *hm = H.row(j - 1);
    const float *hc = H.row(j);
    const float *hp = H.row(j + 1);
    const float *sm = s.row(j - 1);
    const float *sc = s.row(j);
    const float *sp = s.row(j + 1);
    const float *rc = r.row(j);
    float       *h2 = H2.row(j);
    float       *s2r = s2.row(j);
    float       *qr = q.row(j);

    for (int i = 0; i < nx; ++i)
    {
      const float h0 = hc[i];
      const float sv = sc[i];
      const float rv = rc[i];

      // drops toward the eight neighbors (positive when they are lower)
      const float de = h0 - hc[i + 1];
      const float dw = h0 - hc[i - 1];
      const float dn = h0 - hp[i];
      const float ds = h0 - hm[i];
      const float dne = h0 - hp[i + 1];
      const float dnw = h0 - hp[i - 1];
      const float dse = h0 - hm[i + 1];
      const float dsw = h0 - hm[i - 1];

      // drop to the lowest neighbor (negative in a hollow)
      const float d_low = std::max(
          std::max(std::max(de, dw), std::max(dn, ds)),
          std::max(std::max(dne, dnw), std::max(dse, dsw)));

      // slope of the snow surface relative to the repose slope
      const float gx = std::max(std::max(de, dw), 0.f);
      const float gy = std::max(std::max(dn, ds), 0.f);
      const float x = std::sqrt(gx * gx + gy * gy) * P.inv_mu_h;

      // creep: diffusion of the surface through the four faces, the
      // mobility being that of the upper cell of a face so that bare ground
      // gives nothing. It is the slow settling of a stable cover, so the
      // drop it acts on is capped at the repose drop: a face steeper than
      // that is the business of the release below, and letting both work on
      // the same step overshoots and leaves a checkerboard. The cap has to
      // be a plateau: a flux that decreases as the drop grows turns the
      // diffusion backwards, which sharpens the surface into steps locked
      // on the grid instead of smoothing it.
      auto face = [&P](float drop, float s_up)
      {
        const float nu = std::min(k_creep_max, P.creep_k * s_up * s_up);
        return std::clamp(nu * std::clamp(drop, -P.mu_h, P.mu_h),
                          -k_creep_limit * s_up,
                          k_creep_limit * s_up);
      };

      const float creep = -(face(de, de < 0.f ? sc[i + 1] : sv) +
                            face(dw, dw < 0.f ? sc[i - 1] : sv) +
                            face(dn, dn < 0.f ? sp[i] : sv) +
                            face(ds, ds < 0.f ? sm[i] : sv));

      // release: the surface is steeper than what this depth can hold. What
      // creeps out of the cell is not there to be released.
      float release = 0.f;

      if (x > 1.f)
      {
        const float crit = 1.f + std::sqrt(P.c0 / (sv + 1e-9f));
        const float excess = std::max(x - crit, 0.f) * P.mu_h;
        const float mobile = std::max(sv + std::min(creep, 0.f) -
                                          holding_depth(x, P.c0),
                                      0.f);
        release = std::min(mobile, k_entrain * excess);
      }

      float moving = rv + release;

      // most cells carry no flowing snow at all
      if (!(moving > 0.f))
      {
        const float sn = std::max(sv + creep, 0.f);

        qr[i] = 0.f;
        s2r[i] = sn;
        h2[i] = h0 + (sn - sv);
        continue;
      }

      // Settling of the flowing snow. On gentle ground a share of it stops
      // in every cell crossed, so that a thin flow dies out within the
      // settling length. Where the surface is too flat for it to keep
      // going (less than the friction drop to the lowest neighbor) all of
      // it tries to stop, and the cell rises toward the level it can spill
      // from: hollows fill up and overflow, flat ground builds a fan.
      //
      // Two bounds keep the deposit a smooth sheet. The rise toward the
      // outlet is taken by halves, and never above it: neighboring cells
      // stay level with each other and a deposit cannot dam the flow behind
      // it. And a cell is not raised above the mean of its neighbors by
      // more than the friction drop: a stream cannot build a ridge under
      // itself, it has to spread.
      const float a = P.dep_a * std::max(1.f - x * P.inv_stop, 0.f);
      const bool  flat = d_low < P.friction;
      const float want = flat ? moving : rv * a / (1.f + a);
      const float d_mean = 0.125f * (de + dw + dn + ds + dne + dnw + dse + dsw);
      const float room = std::min(flat ? 0.5f * (P.friction - d_low)
                                       : P.friction,
                                  std::max(0.25f * P.friction - d_mean, 0.f));
      const float deposit = std::min(want, room);

      moving -= deposit;

      const float sn = std::max(sv - release + deposit + creep, 0.f);
      const float hn = h0 + (sn - sv);

      // outflow weights from the updated surface: squared drops, hence a
      // flow that gathers in the thalwegs. They are built from the very
      // values the receiving cells will read, which keeps the transfer
      // exactly conservative whatever the size of the drops.
      const float pe = std::max(hn - hc[i + 1], 0.f);
      const float pw = std::max(hn - hc[i - 1], 0.f);
      const float pn = std::max(hn - hp[i], 0.f);
      const float ps = std::max(hn - hm[i], 0.f);
      const float pne = std::max(hn - hp[i + 1], 0.f);
      const float pnw = std::max(hn - hp[i - 1], 0.f);
      const float pse = std::max(hn - hm[i + 1], 0.f);
      const float psw = std::max(hn - hm[i - 1], 0.f);

      const float wsum = pe * pe + pw * pw + pn * pn + ps * ps +
                         0.5f * (pne * pne + pnw * pnw + pse * pse + psw * psw);

      // A cell still below all its neighbors has no outlet yet: what is
      // moving waits in it, flagged by a negative value.
      qr[i] = wsum > 1e-24f ? moving / wsum : -moving;

      s2r[i] = sn;
      h2[i] = hn;
    }
  }
}

// Second half of a step: every cell gathers the flowing snow its higher
// neighbors send down. `H` is the surface before the step (level of the
// receiving cell) and `H2` the surface after it (level of the senders),
// which is what the outflow weights were built from.
void relax_gather(const Grid &H, const Grid &H2, const Grid &q, Grid &r)
{
  const int nx = H.nx;
  const int ny = H.ny;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *h_self = H.row(j);
    const float *hm = H2.row(j - 1);
    const float *hc = H2.row(j);
    const float *hp = H2.row(j + 1);
    const float *qm = q.row(j - 1);
    const float *qc = q.row(j);
    const float *qp = q.row(j + 1);
    float       *rr = r.row(j);

    // senders have a positive `q`, a negative one is snow waiting in place
    auto sent = [](float qv, float drop)
    { return std::max(qv, 0.f) * sq(std::max(drop, 0.f)); };

    for (int i = 0; i < nx; ++i)
    {
      const float waiting = std::max(-qc[i], 0.f);

      // most cells have no sender around them
      const float q_max = std::max(
          std::max(std::max(qc[i + 1], qc[i - 1]), std::max(qp[i], qm[i])),
          std::max(std::max(qp[i + 1], qp[i - 1]),
                   std::max(qm[i + 1], qm[i - 1])));

      if (!(q_max > 0.f))
      {
        rr[i] = waiting;
        continue;
      }

      const float h0 = h_self[i];

      const float axis = sent(qc[i + 1], hc[i + 1] - h0) +
                         sent(qc[i - 1], hc[i - 1] - h0) +
                         sent(qp[i], hp[i] - h0) + sent(qm[i], hm[i] - h0);

      const float diag = sent(qp[i + 1], hp[i + 1] - h0) +
                         sent(qp[i - 1], hp[i - 1] - h0) +
                         sent(qm[i + 1], hm[i + 1] - h0) +
                         sent(qm[i - 1], hm[i - 1] - h0);

      rr[i] = axis + 0.5f * diag + waiting;
    }
  }
}

// -----------------------------------------------------------------------------
// Multiresolution solve
// -----------------------------------------------------------------------------

struct Level
{
  int   nx = 0;
  int   ny = 0;
  float h = 0.f; // cell size
  Grid  z;       // terrain
  Grid  a;       // snow input: snowfall after the wind
};

// Depth scale of the cohesion: a slope `x` times the repose slope holds
// `c0 / (x - 1)^2` of snow.
float cohesion_depth(const SnowpackParams &p)
{
  const float stick = std::clamp(p.stickiness, 0.f, 4.f);
  return k_cohesion * stick * stick * p.snow_depth;
}

// first level whose largest dimension fits in `dim`
int level_fitting(const std::vector<Level> &levels, int dim)
{
  const int n = int(levels.size());
  int       l = 0;

  while (l < n - 1 && std::max(levels[l].nx, levels[l].ny) > dim)
    ++l;

  return l;
}

int level_iterations(int dim, int base)
{
  const float n = float(std::max(base, 1)) *
                  std::pow(4096.f / float(dim), 0.77f);
  return std::max(4, int(std::min(n, 2.f * float(dim) + 32.f) + 0.5f));
}

// State of a level from the solution of the coarser one.
//
// A coarse cell that shed its snow because it is steep says nothing about the
// ledges it contains, and a coarse cell that kept its snow nothing about the
// small cliffs: the snow input of the fine level is therefore put back where
// the fine terrain can hold it, and the coarse solution only contributes what
// it moved (deposits, thinning near the edges).
void prolong_state(const Level &lc,
                   const Level &lf,
                   const Grid  &sc,
                   const Grid  &rcoarse,
                   Grid        &sf,
                   Grid        &rf,
                   float        mu0,
                   float        c0)
{
  const int nxc = lc.nx;
  const int nyc = lc.ny;

  Grid shed(nxc, nyc);  // loss explained by the steepness of the coarse cell
  Grid moved(nxc, nyc); // everything else: deposits minus other losses

  {
    const float inv_mu_h = 1.f / (mu0 * lc.h);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < nyc; ++j)
    {
      const float *zm = lc.z.row(j - 1);
      const float *zc = lc.z.row(j);
      const float *zp = lc.z.row(j + 1);
      const float *pa = lc.a.row(j);
      const float *ps = sc.row(j);
      float       *psh = shed.row(j);
      float       *pmv = moved.row(j);

      for (int i = 0; i < nxc; ++i)
      {
        const float x = downhill_drop(zm, zc, zp, i) * inv_mu_h;
        const float loss = std::max(pa[i] - ps[i], 0.f);
        const float steep = std::max(pa[i] - holding_depth(x, c0), 0.f);

        psh[i] = std::min(loss, steep);
        pmv[i] = (ps[i] - pa[i]) + psh[i];
      }
    }
  }

  ghost_clamp(shed);
  ghost_clamp(moved);

  Grid rc = rcoarse;
  ghost_clamp(rc);

  const int   nx = lf.nx;
  const int   ny = lf.ny;
  const float inv_mu_h = 1.f / (mu0 * lf.h);
  const float ledge_depth = mu0 * lf.h;

  sf = Grid(nx, ny);
  rf = Grid(nx, ny);

  // The snow put back on the ledges was carried away by the coarse level
  // and sits in its deposits: these are scaled down by as much, so that the
  // transfer between two levels neither makes nor loses snow. The sums are
  // taken row by row to keep the result independent of the threading.
  Grid                moved_f(nx, ny);
  std::vector<double> row_ledge(ny, 0.0), row_deposit(ny, 0.0);

#pragma omp parallel
  {
    std::vector<float> b_shed(nx);

#pragma omp for schedule(static)
    for (int j = 0; j < ny; ++j)
    {
      float *pm = moved_f.row(j);

      prolong_row(shed, j, nx, b_shed.data());
      prolong_row(moved, j, nx, pm);
      prolong_row(rc, j, nx, rf.row(j));

      const float *zm = lf.z.row(j - 1);
      const float *zc = lf.z.row(j);
      const float *zp = lf.z.row(j + 1);
      const float *pa = lf.a.row(j);
      float       *ps = sf.row(j);
      float       *pr = rf.row(j);
      double       sum_ledge = 0.0;
      double       sum_deposit = 0.0;

      for (int i = 0; i < nx; ++i)
      {
        // what the coarse cell kept, plus what a ledge of the size of a
        // fine cell can carry at the repose slope if this cell is one
        const float x = downhill_drop(zm, zc, zp, i) * inv_mu_h;
        const float coarse = pa[i] - b_shed[i];
        const float ledge = std::min(std::min(pa[i], holding_depth(x, c0)),
                                     coarse + ledge_depth);
        const float kept = std::max(ledge, coarse);

        ps[i] = kept;
        pr[i] = std::max(pr[i], 0.f);

        sum_ledge += double(kept - coarse);
        sum_deposit += double(std::max(pm[i], 0.f));
      }

      row_ledge[j] = sum_ledge;
      row_deposit[j] = sum_deposit;
    }
  }

  double total_ledge = 0.0;
  double total_deposit = 0.0;

  for (int j = 0; j < ny; ++j)
  {
    total_ledge += row_ledge[j];
    total_deposit += row_deposit[j];
  }

  const float scale = total_deposit > 0.0
                          ? float(std::max(1.0 - total_ledge / total_deposit,
                                           0.0))
                          : 1.f;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *pm = moved_f.row(j);
    float       *ps = sf.row(j);

    for (int i = 0; i < nx; ++i)
      ps[i] = std::max(ps[i] + (pm[i] > 0.f ? scale * pm[i] : pm[i]), 0.f);
  }
}

// Solves the snowpack on every level, from the coarsest one. Returns the snow
// depth and the snow surface at the finest level.
void solve_levels(const std::vector<Level> &levels,
                  float                     mu0,
                  const SnowpackParams     &p,
                  Grid                     &s_out,
                  Grid                     &h_out)
{
  const int   n_levels = int(levels.size());
  const float c0 = cohesion_depth(p);

  // Flowing snow stops on a surface gentler than the friction slope, which
  // is the slope of the fans it builds; a long runout is a low friction. It
  // starts losing snow on ground somewhat steeper than that.
  const float friction_ratio = 0.12f +
                               0.43f * (1.f - std::clamp(p.runout, 0.f, 1.f));
  const float stop_ratio = std::min(2.8f * friction_ratio, 0.9f);

  // Settling spreads the snow surface over a length proportional to the snow
  // depth. A relief is buried when it is lower than the snow is deep, and at
  // the repose slope such a relief is `depth / mu0` wide: that is the length
  // meant here, twice of it at full strength.
  const float k_settle = 2.f * std::max(p.settling, 0.f) / mu0;

  Grid s, r;

  for (int l = n_levels - 1; l >= 0; --l)
  {
    const Level &lv = levels[l];
    const int    nx = lv.nx;
    const int    ny = lv.ny;

    if (l == n_levels - 1)
    {
      s = lv.a;
      r = Grid(nx, ny);
    }
    else
    {
      Grid sf, rf;
      prolong_state(levels[l + 1], lv, s, r, sf, rf, mu0, c0);
      s = std::move(sf);
      r = std::move(rf);
    }

    // no snow comes in from outside
    ghost_value(s, 0.f);
    ghost_value(r, 0.f);

    Grid H(nx, ny), H2(nx, ny), s2(nx, ny), q(nx, ny);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j)
    {
      const float *pz = lv.z.row(j);
      const float *ps = s.row(j);
      float       *ph = H.row(j);

      for (int i = 0; i < nx; ++i)
        ph[i] = pz[i] + ps[i];
    }

    auto set_border = [&](Grid &g)
    {
      if (p.outflow_boundaries)
        ghost_extrapolate(g);
      else
        ghost_value(g, k_wall);
    };

    set_border(H);

    const int n_iter = level_iterations(std::max(nx, ny), p.iterations);

    RelaxParams rp;
    rp.mu_h = mu0 * lv.h;
    rp.inv_mu_h = 1.f / rp.mu_h;
    rp.c0 = c0;
    rp.dep_a = lv.h / k_settling_length;
    rp.inv_stop = 1.f / stop_ratio;
    rp.friction = friction_ratio * rp.mu_h;

    // the steps of a level spread the surface over `k_settle` snow depths
    rp.creep_k = k_settle * k_settle / (2.f * lv.h * lv.h * float(n_iter));

    for (int it = 0; it < n_iter; ++it)
    {
      relax_release(H, s, r, H2, s2, q, rp);
      relax_gather(H, H2, q, r);

      H.data.swap(H2.data);
      s.data.swap(s2.data);
      set_border(H);
    }

    if (l == 0)
    {
      // Snow still on the move after the last step has a long way to go on
      // this grid. It finishes its run on a coarse one, over the surface
      // just computed, and comes back as a smooth deposit.
      const int l_run = level_fitting(levels, k_runout_dim);

      Grid base = H;
      Grid flow = r;
      ghost_clamp(base);
      ghost_clamp(flow);

      for (int k = 0; k < l_run; ++k)
      {
        base = restrict_mean(base);
        flow = restrict_mean(flow);
      }

      const Level &lr = levels[l_run];
      Grid         settled(lr.nx, lr.ny);
      Grid         b2(lr.nx, lr.ny), s2r(lr.nx, lr.ny), qr(lr.nx, lr.ny);

      ghost_value(flow, 0.f);
      set_border(base);

      RelaxParams rr = rp;
      rr.mu_h = mu0 * lr.h;
      rr.inv_mu_h = 1.f / rr.mu_h;
      rr.dep_a = lr.h / k_settling_length;
      rr.friction = friction_ratio * rr.mu_h;
      rr.creep_k = 0.f;

      const int n_run = 2 * std::max(lr.nx, lr.ny) + 32;

      for (int it = 0; it < n_run; ++it)
      {
        relax_release(base, settled, flow, b2, s2r, qr, rr);
        relax_gather(base, b2, qr, flow);

        base.data.swap(b2.data);
        settled.data.swap(s2r.data);
        set_border(base);
      }

#pragma omp parallel for schedule(static)
      for (int j = 0; j < lr.ny; ++j)
      {
        float       *pd = settled.row(j);
        const float *pf = flow.row(j);

        for (int i = 0; i < lr.nx; ++i)
          pd[i] += pf[i];
      }

      ghost_clamp(settled);

      for (int k = l_run - 1; k >= 0; --k)
        settled = prolong(settled, levels[k].nx, levels[k].ny);

#pragma omp parallel for schedule(static)
      for (int j = 0; j < ny; ++j)
      {
        float       *ps = s.row(j);
        float       *ph = H.row(j);
        const float *pd = settled.row(j);

        for (int i = 0; i < nx; ++i)
        {
          ps[i] += pd[i];
          ph[i] += pd[i];
        }
      }

      ghost_clamp(H);
      s_out = std::move(s);
      h_out = std::move(H);
    }
  }
}

} // namespace

// -----------------------------------------------------------------------------
// Entry point
// -----------------------------------------------------------------------------

void run(const float          *z,
         int                   nx,
         int                   ny,
         const SnowpackParams &params,
         const float          *depth_map,
         const float          *melting_map,
         const Fields         &out,
         Stats                *p_stats)
{
  if (!z || !out.snow || nx <= 0 || ny <= 0) return;

  const std::size_t n_cells = std::size_t(nx) * std::size_t(ny);
  Stats             stats;

  auto fill = [n_cells](float *dst, float value)
  {
    if (dst) std::fill(dst, dst + n_cells, value);
  };

  // --- Snow density
  //
  // One control for the kind of snow, acting on the parameters it would
  // change in nature and neutral at 0.5: powder is deep, weakly bonded and
  // easily moved, dense snow is compact, cohesive and stays where it fell.

  SnowpackParams p = params;
  {
    const float d = std::clamp(params.density, 0.f, 1.f) - 0.5f;

    p.snow_depth = params.snow_depth * (1.f - 0.5f * d);
    p.stickiness = params.stickiness * std::exp2(d);
    p.wind_strength = params.wind_strength * std::exp2(-2.f * d);
    p.runout = std::clamp(params.runout - 0.4f * d, 0.f, 1.f);
    p.repose_slope = params.repose_slope * (1.f + 0.2f * d);
  }

  const float repose_factor = p.repose_slope /
                              std::max(params.repose_slope, 1e-9f);

  if (nx < 8 || ny < 8 || !(p.snow_depth > 0.f))
  {
    fill(out.snow, 0.f);
    fill(out.coverage, 0.f);
    fill(out.wind, 0.f);
    fill(out.avalanche, 0.f);
    fill(out.melt, 0.f);
    if (p_stats) *p_stats = stats;
    return;
  }

  const auto row_of = [nx](int j) { return std::size_t(j) * std::size_t(nx); };

  // --- Terrain pyramid

  std::vector<Level> levels(1);
  {
    Level &l0 = levels[0];
    l0.nx = nx;
    l0.ny = ny;
    l0.h = 1.f / float(nx);
    l0.z = Grid(nx, ny);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j)
      std::copy(z + row_of(j), z + row_of(j) + nx, l0.z.row(j));

    ghost_clamp(l0.z);
  }

  while (std::max(levels.back().nx, levels.back().ny) > k_coarsest_dim &&
         std::min(levels.back().nx, levels.back().ny) >= 16)
  {
    const Level &lf = levels.back();
    Level        lc;
    lc.z = restrict_mean(lf.z);
    lc.nx = lc.z.nx;
    lc.ny = lc.z.ny;
    lc.h = 2.f * lf.h;
    levels.push_back(std::move(lc));
  }

  const int n_levels = int(levels.size());
  stats.levels = n_levels;

  // The elevation range the snowline refers to is that of a coarse level:
  // the extremes of the input itself hang on single cells, and move with the
  // resolution the terrain is computed at.
  {
    const Level &lr = levels[level_fitting(levels, k_range_dim)];
    float        zmin = lr.z.row(0)[0];
    float        zmax = zmin;

    for (int j = 0; j < lr.ny; ++j)
    {
      const float *pz = lr.z.row(j);

      for (int i = 0; i < lr.nx; ++i)
      {
        zmin = std::min(zmin, pz[i]);
        zmax = std::max(zmax, pz[i]);
      }
    }

    stats.zmin = zmin;
    stats.zmax = zmax;
  }

  // --- Repose slope

  float mu0 = p.repose_slope;

  if (p.relative_slope)
  {
    // statistics over the ground above the snowline, when there is one
    const bool  has_line = p.melt_strength > 0.f && !melting_map;
    const float z_floor = has_line ? stats.zmin +
                                         p.snowline * (stats.zmax - stats.zmin)
                                   : -k_huge;

    // slope of the terrain above which the requested share of that ground
    // lies, and how many times the repose slope a slope must be to hold so
    // little snow that the rock shows
    const Level &ls = levels[level_fitting(levels, k_stats_dim)];
    const float  bare_slope = slope_quantile(ls.z,
                                            ls.h,
                                            1.f - p.rock_exposure,
                                            z_floor);
    const float  x_bare = 1.f + std::sqrt(cohesion_depth(p) /
                                         (k_bare_depth * p.snow_depth));

    // gentle terrain keeps all of its snow, however its slopes rank
    mu0 = std::max(bare_slope / x_bare, 0.5f) * repose_factor;
  }

  mu0 = std::max(mu0, 1e-3f);
  stats.repose_slope = mu0;

  const float depth = p.snow_depth;
  const float z_range = stats.zmax - stats.zmin;
  const float inv_range = z_range > 1e-9f ? 1.f / z_range : 0.f;
  const float variability = std::clamp(p.variability, 0.f, 1.f);
  const float inv_nx = 1.f / float(nx);

  // normalized elevation of a terrain value
  auto normalized = [&](float v)
  { return inv_range > 0.f ? (v - stats.zmin) * inv_range : 0.5f; };

  // --- Snowfall

  Level &l0 = levels[0];
  l0.a = Grid(nx, ny);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *pz = l0.z.row(j);
    const float *pd = depth_map ? depth_map + row_of(j) : nullptr;
    float       *pa = l0.a.row(j);
    const float  y = float(j) * inv_nx;

    for (int i = 0; i < nx; ++i)
    {
      const float zn = normalized(pz[i]);
      float v = depth * std::max(1.f + p.altitude_gain * (zn - 0.5f), 0.f);

      if (variability > 0.f)
        v *= 1.f + 0.25f * variability *
                       soft_noise(3.f * float(i) * inv_nx, 3.f * y, p.seed);

      if (pd) v *= std::max(pd[i], 0.f);

      pa[i] = v;
    }
  }

  ghost_clamp(l0.a);

  auto build_input_pyramid = [&]()
  {
    for (int l = 1; l < n_levels; ++l)
      levels[l].a = restrict_mean(levels[l - 1].a);
  };

  build_input_pyramid();

  // --- Wind

  const int l_meso = level_fitting(levels, k_meso_dim);

  if (p.wind_strength > 0.f)
  {
    const Level &lm = levels[l_meso];
    Grid         delta = wind_redistribution(lm.z, lm.a, lm.h, mu0, p);

    for (int l = l_meso - 1; l >= 0; --l)
      delta = prolong(delta, levels[l].nx, levels[l].ny);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j)
    {
      const float *pd = delta.row(j);
      float       *pa = l0.a.row(j);
      float       *pw = out.wind ? out.wind + row_of(j) : nullptr;

      for (int i = 0; i < nx; ++i)
      {
        const float v = std::max(pa[i] + pd[i], 0.f);
        if (pw) pw[i] = v - pa[i];
        pa[i] = v;
      }
    }

    ghost_clamp(l0.a);
    build_input_pyramid();
  }
  else
  {
    fill(out.wind, 0.f);
  }

  // --- Gravity and settling

  Grid s, H;
  solve_levels(levels, mu0, p, s, H);
  ghost_clamp(s);

  if (out.avalanche)
  {
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j)
    {
      const float *ps = s.row(j);
      const float *pa = l0.a.row(j);
      float       *po = out.avalanche + row_of(j);

      for (int i = 0; i < nx; ++i)
        po[i] = ps[i] - pa[i];
    }
  }

  // the coarse snow inputs are not needed anymore
  for (int l = 0; l < n_levels; ++l)
    levels[l].a = Grid();

  // --- Melt

  const float melt_strength = std::max(p.melt_strength, 0.f);
  const bool  use_sun = melt_strength > 0.f && !melting_map &&
                       p.sun_strength > 0.f;

  // physical slope of a heightmap slope
  const float v_scale = k_physical_repose / mu0;

  const float zenith = std::clamp(p.sun_zenith, 0.f, 85.f) * k_pi / 180.f;
  const float cos_z = std::cos(zenith);
  const float sin_z = std::sin(zenith);

  const int   n_sun = 3;
  const float sun_spread = 35.f * k_pi / 180.f;
  const float sun_weights[n_sun] = {0.25f, 0.5f, 0.25f};
  float       sun_x[n_sun];
  float       sun_y[n_sun];

  for (int k = 0; k < n_sun; ++k)
  {
    const float a = p.sun_azimuth * k_pi / 180.f + sun_spread * float(k - 1);
    sun_x[k] = std::cos(a);
    sun_y[k] = std::sin(a);
  }

  Grid lit;

  if (use_sun)
  {
    // cast shadows of the snow surface, on the meso level
    Grid surface = std::move(H);
    for (int l = 0; l < l_meso; ++l)
      surface = restrict_mean(surface);
    ghost_clamp(surface);

    const Level &lm = levels[l_meso];
    lit = Grid(lm.nx, lm.ny);

    // drop of a sun ray per cell traveled, in heightmap units
    const float drop = (cos_z / std::max(sin_z, 1e-3f)) / v_scale * lm.h;

    for (int k = 0; k < n_sun; ++k)
      shadow_march(surface,
                   lit,
                   -sun_x[k],
                   -sun_y[k],
                   drop,
                   4.f * drop,
                   sun_weights[k]);

    ghost_clamp(lit);

    for (int l = l_meso - 1; l >= 0; --l)
      lit = prolong(lit, levels[l].nx, levels[l].ny);
  }

  // The snowline is not a contour line: besides the sun, the melt follows the
  // fine relief (ribs and bumps clear first, the snow lingers in the hollows)
  // and an irregularity of its own. The fine relief is the terrain minus its
  // smooth interpolation from a coarse level.
  const bool use_lapse = melt_strength > 0.f && !melting_map;
  const int  l_relief = level_fitting(levels, k_relief_dim);
  Grid       smooth_z;

  if (use_lapse && l_relief > 0)
  {
    smooth_z = levels[l_relief].z;
    for (int l = l_relief - 1; l >= 0; --l)
      smooth_z = prolong(smooth_z, levels[l].nx, levels[l].ny);
  }

  const bool  use_relief = smooth_z.nx > 0;
  const float inv_relief = 1.f / std::max(0.5f * depth, 1e-9f);
  const int n_octaves = std::clamp(int(std::log2(float(nx) / 48.f)) + 1, 1, 5);

  const float line = p.snowline;
  const float inv_width = 1.f / std::max(p.snowline_width, 1e-3f);
  const float inv_cover = 1.f / std::max(p.coverage_depth * depth, 1e-9f);
  const float slope_scale = 0.5f * float(nx) * v_scale;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *pz = l0.z.row(j);
    const float *pzm = l0.z.row(j - 1);
    const float *pzp = l0.z.row(j + 1);
    const float *ps = s.row(j);
    const float *psm = s.row(j - 1);
    const float *psp = s.row(j + 1);
    const float *pl = use_sun ? lit.row(j) : nullptr;
    const float *pb = use_relief ? smooth_z.row(j) : nullptr;
    const float *pm = melting_map ? melting_map + row_of(j) : nullptr;

    float *o_snow = out.snow + row_of(j);
    float *o_cov = out.coverage ? out.coverage + row_of(j) : nullptr;
    float *o_melt = out.melt ? out.melt + row_of(j) : nullptr;

    const float y = float(j) * inv_nx;

    for (int i = 0; i < nx; ++i)
    {
      const float sv = ps[i];
      float       melted = 0.f;

      if (pm)
      {
        const float m = std::clamp(pm[i], 0.f, 1.f);
        melted = depth * melt_strength * m / (1.001f - m);
      }
      else if (melt_strength > 0.f)
      {
        float shift = 0.f;

        if (pl)
        {
          // insolation of the snow surface relative to open flat ground,
          // per unit of horizontal area like the snow depth itself
          const float hx = ((pz[i + 1] + ps[i + 1]) - (pz[i - 1] + ps[i - 1])) *
                           slope_scale;
          const float hy = ((pzp[i] + psp[i]) - (pzm[i] + psm[i])) *
                           slope_scale;

          float direct = 0.f;
          for (int k = 0; k < n_sun; ++k)
            direct += sun_weights[k] *
                      std::max(cos_z - sin_z * (hx * sun_x[k] + hy * sun_y[k]),
                               0.f);

          const float insolation = std::min(pl[i] * direct /
                                                std::max(cos_z, 0.1f),
                                            2.f);
          shift += 0.2f * p.sun_strength * (insolation - 1.f);
        }

        if (pb)
          shift += 0.05f *
                   std::clamp((pz[i] - pb[i]) * inv_relief, -1.5f, 1.5f);

        if (variability > 0.f)
          shift += 0.12f * variability *
                   fractal_noise(6.f * float(i) * inv_nx,
                                 6.f * y,
                                 p.seed + 101u,
                                 n_octaves);

        const float lapse = 1.f +
                            (line + shift - normalized(pz[i])) * inv_width;
        melted = depth * melt_strength * std::max(lapse, 0.f);
      }

      const float left = std::max(sv - melted, 0.f);

      o_snow[i] = left;
      if (o_melt) o_melt[i] = sv - left;

      if (o_cov)
      {
        // a thin snow cover is patchy rather than translucent: it holds in
        // the small hollows first and breaks up at the scale of a few cells
        float t = left * inv_cover;

        if (t > 0.f && t < 4.f)
        {
          float grain = 0.8f * fractal_noise(float(i) * 0.19f,
                                             float(j) * 0.19f,
                                             p.seed + 211u,
                                             3);

          if (pb)
            grain -= 0.5f * std::clamp((pz[i] - pb[i]) * inv_relief, -1.f, 1.f);

          t *= std::max(1.f + grain, 0.f);
        }

        o_cov[i] = smoothstep01((t - 0.3f) * 2.5f);
      }
    }
  }

  if (p_stats) *p_stats = stats;
}

} // namespace hmap::snowpack_core
