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

// a = lerp(a, b, t)
void kernel coastal_lerp(global float       *a,
                         global const float *b,
                         global const float *t,
                         const int           n)
{
  int i = get_global_id(0);
  if (i < n) a[i] = mix(a[i], b[i], t[i]);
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

// --- Shore profile

// closest: index of the closest water cell (x) and dry cell (y), -1 for none
void kernel coastal_closest_init(global const float *depth,
                                 global int2        *closest,
                                 const int           n)
{
  int i = get_global_id(0);
  if (i < n) closest[i] = depth[i] > 0.f ? (int2)(i, -1) : (int2)(-1, i);
}

float coastal_dist2(int x, int y, int s, int nx)
{
  if (s < 0) return FLT_MAX;
  float dx = (float)(s % nx - x);
  float dy = (float)(s / nx - y);
  return dx * dx + dy * dy;
}

// jump flooding
void kernel coastal_closest_step(global const int2 *in,
                                 global int2       *out,
                                 const int          nx,
                                 const int          ny,
                                 const int          step)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  int2  best = in[i];
  float dx = coastal_dist2(x, y, best.x, nx);
  float dy = coastal_dist2(x, y, best.y, nx);

  for (int k = 0; k < 8; ++k)
  {
    int xx = x + step * d8_di[k];
    int yy = y + step * d8_dj[k];
    if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

    int2  c = in[yy * nx + xx];
    float d = coastal_dist2(x, y, c.x, nx);
    if (d < dx || (d == dx && c.x < best.x))
    {
      dx = d;
      best.x = c.x;
    }
    d = coastal_dist2(x, y, c.y, nx);
    if (d < dy || (d == dy && c.y < best.y))
    {
      dy = d;
      best.y = c.y;
    }
  }
  out[i] = best;
}

float coastal_smoothstep(float t)
{
  return t * t * (3.f - 2.f * t);
}

float coastal_threshold(float v, float v0, float v1)
{
  if (v < v0) return 0.f;
  if (v < v1) return coastal_smoothstep((v - v0) / (v1 - v0));
  return 1.f;
}

void kernel coastal_profile(global const float *z,
                            global const float *depth,
                            global const float *noise,
                            global const int2  *closest,
                            global float       *z_out,
                            global float       *shore_mask,
                            global float       *smooth_mask,
                            global float       *scarp_mask,
                            const int           nx,
                            const int           ny,
                            const int           has_noise,
                            const float         ground_extent,
                            const float         water_extent,
                            const float         slope_shore,
                            const float         slope_shore_water,
                            const float         t_scarp,
                            const int           solid_shore_mask,
                            const float         scarp_mask_ratio)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  float zi = z[i];
  float zn = zi;
  float shore = 0.f;
  float smooth_m = 0.f;
  float scarp = 0.f;

  if (depth[i] <= 0.f)
  {
    // ground
    int   s = closest[i].x;
    float r = s < 0 ? (float)(nx + ny) : sqrt(coastal_dist2(x, y, s, nx));
    float extent = max(1.f,
                       ground_extent * (1.f + (has_noise ? noise[i] : 0.f)));
    float t = r / extent;

    if (t <= 1.f)
    {
      shore = solid_shore_mask ? 1.f : 1.f - t;
      smooth_m = 1.f - t;

      float h = z[max(s, 0)] + slope_shore * r;
      if (t >= t_scarp)
      {
        float ts = coastal_smoothstep((t - t_scarp) / (1.f - t_scarp));
        h = mix(h, zi, ts);
        scarp = coastal_threshold(ts, 0.f, scarp_mask_ratio);
      }
      zn = min(zi, h);
    }
    else if (t <= 1.1f && t_scarp < 1.f)
      scarp = coastal_smoothstep((1.1f - t) / 0.1f);
  }
  else
  {
    // underwater
    int   s = closest[i].y;
    float r = s < 0 ? (float)(nx + ny) : sqrt(coastal_dist2(x, y, s, nx));

    if (r <= water_extent && water_extent > 0.f)
    {
      float t = r / water_extent;
      shore = 1.f - t;
      smooth_m = 1.f;
      float slope = mix(slope_shore, slope_shore_water, t);
      float h = z[max(s, 0)] - slope * r;
      zn = min(zi, mix(h, zi, coastal_smoothstep(t)));
    }
  }

  z_out[i] = zn;
  shore_mask[i] = shore;
  smooth_mask[i] = coastal_threshold(smooth_m, 1.f - t_scarp, 1.f);
  scarp_mask[i] = scarp;
}
)""
