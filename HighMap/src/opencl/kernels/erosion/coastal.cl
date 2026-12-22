R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// 8 neighbors Laplacian filter, the change being weighted by a mask
void kernel coastal_laplace(global const float *in,
                            global const float *mask,
                            global float       *out,
                            const int           nx,
                            const int           ny,
                            const float         sigma,
                            const int           has_mask)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  float sum = 0.f;

  for (int q = -1; q <= 1; ++q)
    for (int p = -1; p <= 1; ++p)
      sum += in[clamp(y + q, 0, ny - 1) * nx + clamp(x + p, 0, nx - 1)] - in[i];

  out[i] = in[i] + (has_mask ? mask[i] : 1.f) * sigma * sum;
}

// --- Water depth raised by a given amount and spread over the shore

// active: cells the water spreads from (at first the limits of the water)
void kernel coastal_spread_init(global const float *depth,
                                global float       *ext,
                                const int           n,
                                const float         additional_depth)
{
  int i = get_global_id(0);
  if (i < n) ext[i] = depth[i] > 0.f ? depth[i] + additional_depth : 0.f;
}

void kernel coastal_spread_seeds(global const float *depth,
                                 global uchar       *active,
                                 const int           nx,
                                 const int           ny)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  uchar a = 0;

  if (depth[i] > 0.f)
    for (int k = 0; k < 8; ++k)
    {
      int xx = x + d8_di[k];
      int yy = y + d8_dj[k];
      if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;
      if (depth[yy * nx + xx] <= 0.f) a = 1;
    }

  active[i] = a;
}

// One step, in place: the depths only increase, up to a limit which does not
// depend on the order of the cells. direction 1: up the slopes, -1: down.
void kernel coastal_spread(global const float *z,
                           global float       *ext,
                           global uchar       *active,
                           global int         *changed,
                           const int           nx,
                           const int           ny,
                           const int           direction)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  float best = ext[i];
  bool  updated = false;

  for (int k = 0; k < 8; ++k)
  {
    int xx = x + d8_di[k];
    int yy = y + d8_dj[k];
    if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

    int j = yy * nx + xx;
    if (!active[j]) continue;

    float dz = (z[i] - z[j]) * (float)direction;
    if (dz <= 0.f) continue;

    // the margin stops the updates made of rounding errors
    float v = ext[j] - dz;
    if (v > best + 1e-7f)
    {
      best = v;
      updated = true;
    }
  }

  if (updated)
  {
    ext[i] = best;
    active[i] = 1;
    changed[0] = 1;
  }
}

void kernel coastal_water_mask(global const float *depth,
                               global const float *ext,
                               global const float *mask_in,
                               global float       *mask,
                               const int           n,
                               const float         additional_depth,
                               const int           has_mask)
{
  int i = get_global_id(0);
  if (i >= n) return;

  // the water which runs down into a depression can be deeper than the
  // additional depth
  float t = clamp((ext[i] - depth[i]) / additional_depth, 0.f, 1.f);
  mask[i] = t * t * (3.f - 2.f * t) * (has_mask ? mask_in[i] : 1.f);
}

// keeps the elevation of the water surface
void kernel coastal_adjust_depth(global const float *z_before,
                                 global const float *z,
                                 global float       *depth,
                                 const int           n,
                                 const int           clamp_depth)
{
  int i = get_global_id(0);
  if (i >= n) return;

  if (depth[i] > 0.f)
  {
    depth[i] += z_before[i] - z[i];
    if (clamp_depth) depth[i] = max(0.f, depth[i]);
  }
  else if (clamp_depth)
    depth[i] = 0.f;
}
)""
