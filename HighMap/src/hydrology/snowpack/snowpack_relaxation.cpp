/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Gravity and settling of the snowpack, level after level.
 *
 * Resting snow fails where the snow surface is steeper than a depth dependent
 * critical slope (Mohr-Coulomb like, a thin layer holds on slopes a thick one
 * cannot); the released snow feeds a flowing layer that runs down the surface
 * and settles on gentle ground and in hollows (two layer picture of Bouchaud
 * et al. 1994, holding depth after Bernhardt and Schulz 2010). Settling is a
 * depth dependent diffusion of the snow surface, which buries the relief
 * smaller than the snow is deep.
 *
 * A relaxation step has two halves: every cell first releases, settles and
 * creeps, then gathers the flowing snow its higher neighbors send down. The
 * arrays of the relaxation carry a one-cell border ring: the snow surface
 * there is extrapolated (outflow borders) or raised to a wall (closed
 * borders), the snow depths are zero so that no snow comes in from outside. */
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"

#include "snowpack_solver.hpp"

#include <cfloat>

namespace hmap
{

namespace
{

// snow still flowing at the end of the solve finishes its run at this size
constexpr int runout_dim = 256;

// distance over which a thin flow of snow dies out on gentle ground
constexpr float settling_length = 0.015f;

// share of the unstable excess released per step
constexpr float entrain = 0.5f;

// explicit diffusion number bound of the settling term, and largest share of
// a cell depth that settling may move through one face per step
constexpr float creep_max = 0.15f;
constexpr float creep_limit = 0.15f;

// level of the border ring of a closed border; its square must stay finite
constexpr float wall = 1e15f;

// Flowing snow stops on a surface gentler than the friction slope, which is
// the slope of the fans it builds; a long runout is a low friction. It starts
// losing snow on ground somewhat steeper than that. Both are relative to the
// repose slope.
float friction_ratio(const SnowpackParams &p)
{
  return 0.12f + 0.43f * (1.f - std::clamp(p.runout, 0.f, 1.f));
}

float stop_ratio(const SnowpackParams &p)
{
  return std::min(2.8f * friction_ratio(p), 0.9f);
}

// first interior cell of the row j, j in [-1, ny], of an array with a border
// ring
float *row(Array &array, int j)
{
  return array.vector.data() + (j + 1) * array.shape.x + 1;
}

const float *row(const Array &array, int j)
{
  return array.vector.data() + (j + 1) * array.shape.x + 1;
}

// array with a zero border ring around the values of `array`
Array with_ring(const Array &array)
{
  return generate_buffered_array(array, {1, 1, 1, 1}, true);
}

// values of an array with a border ring, without it
Array without_ring(const Array &array)
{
  return array.extract_slice(1, array.shape.x - 1, 1, array.shape.y - 1);
}

// Border ring of the snow surface: extrapolated through an outflow border, a
// wall along a closed one (the extrapolation floored at the wall level).
void set_surface_ring(Array &surface, bool outflow)
{
  extrapolate_borders(surface, 1, 0.f, outflow ? -FLT_MAX : wall);
}

int level_iterations(int dim, int base)
{
  const float n = float(std::max(base, 1)) *
                  std::pow(4096.f / float(dim), 0.77f);
  return std::max(4, int(std::min(n, 2.f * float(dim) + 32.f) + 0.5f));
}

// Creep through a face: diffusion of the surface, the mobility being that of
// the upper cell of the face so that bare ground gives nothing. It is the slow
// settling of a stable cover, so the drop it acts on is capped at the repose
// drop: a face steeper than that is the business of the release, and letting
// both work on the same step overshoots and leaves a checkerboard. The cap has
// to be a plateau: a flux that decreases as the drop grows turns the diffusion
// backwards, which sharpens the surface into steps locked on the grid instead
// of smoothing it.
inline float creep_flux(float drop, float s_up, float mu_h, float creep_k)
{
  const float nu = std::min(creep_max, creep_k * s_up * s_up);
  return std::clamp(nu * std::clamp(drop, -mu_h, mu_h),
                    -creep_limit * s_up,
                    creep_limit * s_up);
}

// First half of a step. For every cell: release of the unstable resting snow,
// settling of the flowing snow, creep of the surface; writes the new depth and
// surface, and the flowing depth leaving the cell divided by the sum of its
// outflow weights (`q`). `h` is the cell size and `creep_k` the settling
// diffusion number per squared depth.
void relax_release(const Array          &surface,
                   const Array          &s,
                   const Array          &r,
                   Array                &surface_next,
                   Array                &s_next,
                   Array                &q,
                   const SnowpackParams &p,
                   float                 h,
                   float                 mu0,
                   float                 creep_k)
{
  const int nx = surface.shape.x - 2;
  const int ny = surface.shape.y - 2;

  const float mu_h = mu0 * h; // repose drop across a cell
  const float inv_mu_h = 1.f / mu_h;
  const float c0 = snowpack_cohesion_depth(p);
  const float dep_a = h / settling_length;
  const float inv_stop = 1.f / stop_ratio(p);
  const float friction = friction_ratio(p) * mu_h; // drop flowing snow needs

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *hm = row(surface, j - 1);
    const float *hc = row(surface, j);
    const float *hp = row(surface, j + 1);
    const float *sm = row(s, j - 1);
    const float *sc = row(s, j);
    const float *sp = row(s, j + 1);
    const float *rc = row(r, j);
    float       *h2 = row(surface_next, j);
    float       *s2 = row(s_next, j);
    float       *qr = row(q, j);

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
      const float x = std::sqrt(gx * gx + gy * gy) * inv_mu_h;

      const float creep = -(
          creep_flux(de, de < 0.f ? sc[i + 1] : sv, mu_h, creep_k) +
          creep_flux(dw, dw < 0.f ? sc[i - 1] : sv, mu_h, creep_k) +
          creep_flux(dn, dn < 0.f ? sp[i] : sv, mu_h, creep_k) +
          creep_flux(ds, ds < 0.f ? sm[i] : sv, mu_h, creep_k));

      // release: the surface is steeper than what this depth can hold. What
      // creeps out of the cell is not there to be released.
      float release = 0.f;

      if (x > 1.f)
      {
        const float crit = 1.f + std::sqrt(c0 / (sv + 1e-9f));
        const float excess = std::max(x - crit, 0.f) * mu_h;
        const float mobile = std::max(sv + std::min(creep, 0.f) -
                                          snowpack_holding_depth(x, c0),
                                      0.f);
        release = std::min(mobile, entrain * excess);
      }

      float moving = rv + release;

      // most cells carry no flowing snow at all
      if (!(moving > 0.f))
      {
        const float sn = std::max(sv + creep, 0.f);

        qr[i] = 0.f;
        s2[i] = sn;
        h2[i] = h0 + (sn - sv);
        continue;
      }

      // Settling of the flowing snow. On gentle ground a share of it stops in
      // every cell crossed, so that a thin flow dies out within the settling
      // length. Where the surface is too flat for it to keep going (less than
      // the friction drop to the lowest neighbor) all of it tries to stop,
      // and the cell rises toward the level it can spill from: hollows fill up
      // and overflow, flat ground builds a fan.
      //
      // Two bounds keep the deposit a smooth sheet. The rise toward the outlet
      // is taken by halves, and never above it: neighboring cells stay level
      // with each other and a deposit cannot dam the flow behind it. And a
      // cell is not raised above the mean of its neighbors by more than the
      // friction drop: a stream cannot build a ridge under itself, it has to
      // spread.
      const float a = dep_a * std::max(1.f - x * inv_stop, 0.f);
      const bool  flat = d_low < friction;
      const float want = flat ? moving : rv * a / (1.f + a);
      const float d_mean = 0.125f * (de + dw + dn + ds + dne + dnw + dse + dsw);
      const float room = std::min(flat ? 0.5f * (friction - d_low) : friction,
                                  std::max(0.25f * friction - d_mean, 0.f));
      const float deposit = std::min(want, room);

      moving -= deposit;

      const float sn = std::max(sv - release + deposit + creep, 0.f);
      const float hn = h0 + (sn - sv);

      // outflow weights from the updated surface: squared drops, hence a flow
      // that gathers in the thalwegs. They are built from the very values the
      // receiving cells will read, which keeps the transfer exactly
      // conservative whatever the size of the drops.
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

      s2[i] = sn;
      h2[i] = hn;
    }
  }
}

// Second half of a step: every cell gathers the flowing snow its higher
// neighbors send down. `surface` is the surface before the step (level of the
// receiving cell) and `surface_next` the surface after it (level of the
// senders), which is what the outflow weights were built from.
void relax_gather(const Array &surface,
                  const Array &surface_next,
                  const Array &q,
                  Array       &r)
{
  const int nx = surface.shape.x - 2;
  const int ny = surface.shape.y - 2;

  // senders have a positive `q`, a negative one is snow waiting in place
  auto sent = [](float qv, float drop)
  {
    const float d = std::max(drop, 0.f);
    return std::max(qv, 0.f) * d * d;
  };

#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    const float *h_self = row(surface, j);
    const float *hm = row(surface_next, j - 1);
    const float *hc = row(surface_next, j);
    const float *hp = row(surface_next, j + 1);
    const float *qm = row(q, j - 1);
    const float *qc = row(q, j);
    const float *qp = row(q, j + 1);
    float       *rr = row(r, j);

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

// Runs `n_iter` relaxation steps. `surface`, `s` and `r` carry a border ring,
// the ring of `surface` is set by the caller.
void relax_steps(Array                &surface,
                 Array                &s,
                 Array                &r,
                 const SnowpackParams &p,
                 float                 h,
                 float                 mu0,
                 float                 creep_k,
                 int                   n_iter)
{
  Array surface_next(surface.shape);
  Array s_next(surface.shape);
  Array q(surface.shape); // its ring stays zero: nothing is sent from outside

  for (int it = 0; it < n_iter; ++it)
  {
    relax_release(surface, s, r, surface_next, s_next, q, p, h, mu0, creep_k);
    relax_gather(surface, surface_next, q, r);

    surface.vector.swap(surface_next.vector);
    s.vector.swap(s_next.vector);
    set_surface_ring(surface, p.outflow_boundaries);
  }
}

// Snow still on the move after the last step has a long way to go on the
// finest grid. It finishes its run on a coarse one, over the surface just
// computed, and comes back as a smooth deposit (returned on the finest grid).
Array runout(const std::vector<Array> &z_pyramid,
             const Array              &surface,
             const Array              &flowing,
             const SnowpackParams     &p,
             float                     mu0)
{
  const int        l_run = snowpack_level_fitting(z_pyramid, runout_dim);
  const glm::ivec2 shape = z_pyramid[l_run].shape;

  Array base = with_ring(surface.resample_to_shape_mean(shape));
  Array flow = with_ring(flowing.resample_to_shape_mean(shape));
  set_surface_ring(base, p.outflow_boundaries);

  Array     settled(base.shape);
  const int n_run = 2 * std::max(shape.x, shape.y) + 32;

  // the flowing snow runs on, the coarse surface does not settle
  relax_steps(base, settled, flow, p, 1.f / float(shape.x), mu0, 0.f, n_run);

  const Array deposit = without_ring(settled) + without_ring(flow);

  return snowpack_upsample(deposit, z_pyramid, l_run, 0);
}

} // namespace

void snowpack_relax(const std::vector<Array> &z_pyramid,
                    const std::vector<Array> &snowfall_pyramid,
                    float                     mu0,
                    const SnowpackParams     &p,
                    Array                    &snow,
                    Array                    &surface)
{
  const int   n_levels = int(z_pyramid.size());
  const float c0 = snowpack_cohesion_depth(p);

  // Settling spreads the snow surface over a length proportional to the snow
  // depth. A relief is buried when it is lower than the snow is deep, and at
  // the repose slope such a relief is `depth / mu0` wide: that is the length
  // meant here, twice of it at full strength.
  const float settle = 2.f * std::max(p.settling, 0.f) / mu0;

  // snow depth and flowing snow, with a border ring
  Array sr, rr;

  for (int l = n_levels - 1; l >= 0; --l)
  {
    const Array     &z = z_pyramid[l];
    const glm::ivec2 shape = z.shape;
    const float      h = 1.f / float(shape.x);

    // no snow comes in from outside: the rings stay zero
    if (l == n_levels - 1)
    {
      sr = with_ring(snowfall_pyramid[l]);
      rr = Array(shape + 2);
    }
    else
    {
      Array sf, rf;
      snowpack_upsample_state(z_pyramid[l + 1],
                              snowfall_pyramid[l + 1],
                              z,
                              snowfall_pyramid[l],
                              sr,
                              rr,
                              sf,
                              rf,
                              mu0,
                              c0);
      sr = std::move(sf);
      rr = std::move(rf);
    }

    Array hr(shape + 2);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
        hr(i + 1, j + 1) = z(i, j) + sr(i + 1, j + 1);

    set_surface_ring(hr, p.outflow_boundaries);

    const int n_iter = level_iterations(std::max(shape.x, shape.y),
                                        p.iterations);

    // the steps of a level spread the surface over `settle` snow depths
    const float creep_k = settle * settle / (2.f * h * h * float(n_iter));

    relax_steps(hr, sr, rr, p, h, mu0, creep_k, n_iter);

    if (l == 0)
    {
      snow = without_ring(sr);
      surface = without_ring(hr);

      const Array deposit = runout(z_pyramid,
                                   surface,
                                   without_ring(rr),
                                   p,
                                   mu0);
      snow += deposit;
      surface += deposit;
    }
  }
}

} // namespace hmap
