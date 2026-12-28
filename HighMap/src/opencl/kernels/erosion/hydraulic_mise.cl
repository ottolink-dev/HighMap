R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software.
 *
 * Adapted from MISE (Multiscale Implicit Stream-power Erosion) by Leonhard
 * https://github.com/Leonhardmaster2 */

// GPU version of hydraulic_mise.cpp, see also flow_routing.cl and flow_walk.cl

float mise_hash01(uint a, uint b)
{
  return (float)(hash32(a ^ hash32(b + 0x9e3779b9u)) >> 8) * (1.f / 16777216.f);
}

// receiver drawn among the lower neighbors of the filled surface, with the same
// random numbers as the CPU version: the rivers take the same paths
void kernel mise_receivers(global const float *zf,
                           global const uchar *outlet,
                           global const uchar *wet,
                           global const int   *root,
                           global const int   *jump,
                           global const int   *lake,
                           global int         *rcv,
                           const int           nx,
                           const int           ny,
                           const float         p,
                           const uint          seed)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int i = y * nx + x;
  if (outlet[i])
  {
    rcv[i] = i;
    return;
  }

  // rcv holds the steepest receiver, kept in the lakes and where no neighbor is
  // lower. The end of a lake drains to the cell beyond its spill point
  bool is_pit = root[i] == i;

  if (!wet[i])
  {
    float zi = zf[i];
    int   cj[8];
    float cw[8];
    int   cnt = 0;
    float sum = 0.f;

    for (int k = 0; k < 8; ++k)
    {
      int xx = x + fr_di[k];
      int yy = y + fr_dj[k];
      if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

      int   j = yy * nx + xx;
      float d = zi - zf[j];
      if (d <= 0.f || fr_key(zf[j]) >= fr_key(zi)) continue;

      float w = (p == 1.f) ? d : ((p == 2.f) ? d * d : pow(d, p));
      cj[cnt] = j;
      cw[cnt] = w;
      sum += w;
      ++cnt;
    }

    if (cnt > 0)
    {
      int pick = cnt - 1;
      if (cnt > 1)
      {
        float u = mise_hash01((uint)i, seed) * sum;
        float acc = 0.f;
        for (int k = 0; k < cnt; ++k)
        {
          acc += cw[k];
          if (u < acc)
          {
            pick = k;
            break;
          }
        }
      }
      rcv[i] = cj[pick];
      return;
    }
  }

  if (!is_pit || jump[i] < 0) return;

  int j = jump[i];
  rcv[i] = j;

  // The spill point is the highest of the two cells of the pass. When it is on
  // the side of the lake, the water has to go through it, not over it: the
  // river leaving the lake erodes it and drains the lake
  if (wet[i] && zf[j] < zf[i])
  {
    int jx = j % nx;
    int jy = j / nx;
    for (int k = 0; k < 8; ++k)
    {
      int xx = jx + fr_di[k];
      int yy = jy + fr_dj[k];
      if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

      int s = yy * nx + xx;
      if (!outlet[s] && !wet[s] && zf[s] == zf[i] && root[s] != s &&
          lake[root[s]] == i)
      {
        rcv[i] = s;
        return;
      }
    }
  }
}

// The implicit incision gives the new elevation of a cell from the new
// elevation zr of its receiver: zn = a + b * zr, where a and b depend on which
// process acts on the cell (river, debris, cliff, bedrock). They are evaluated
// here for the current estimate of the elevations, the chains of equations are
// then solved by doubling, and the two steps repeated.
void kernel mise_incision_equations(global const float *z,
                                    global const float *z_est,
                                    global const float *sed,
                                    global const uchar *wet,
                                    global const int   *rcv,
                                    global const float *area,
                                    global const float *steep,
                                    global const float *erodibility,
                                    global const float *bedrock,
                                    global float2      *eq,
                                    global int         *ptr,
                                    const int           nx,
                                    const int           n,
                                    const int           has_erodibility,
                                    const int           has_bedrock,
                                    const float         dtK,
                                    const float         dtKt,
                                    const float         dtKd,
                                    const float         area_exp,
                                    const float         downcutting,
                                    const float         sed_erodibility,
                                    const float         rho_max,
                                    const float         talus,
                                    const float         cliff)
{
  int i = get_global_id(0);
  if (i >= n) return;

  float zi = z[i];
  int   r = rcv[i];
  eq[i] = (float2)(zi, 0.f);
  ptr[i] = -1;

  if (r == i || wet[i]) return;

  float d = fr_link_dist(i, r, nx);
  float zr = z_est[r];
  if (d == 0.f || zi <= zr) return;

  const float dx = 1.f / (float)nx;
  const float cell_area = dx * dx;
  const float dd = d * dx;

  float am = pow(min(area[i] * cell_area, downcutting), area_exp);
  float ke = has_erodibility ? erodibility[i] : 1.f;
  float soft = sed[i] > 0.f ? sed_erodibility : 1.f;
  float rho = 1.f;

  // the outlets are on the borders: the neighbors exist
  if (rho_max > 1.f)
  {
    // only the neighbors lower than the cell before the erosion: the CPU
    // version has not eroded the other ones yet when it gets to the cell
    float gx = max(z[i - 1] < zi ? zi - z_est[i - 1] : 0.f,
                   z[i + 1] < zi ? zi - z_est[i + 1] : 0.f);
    float gy = max(z[i - nx] < zi ? zi - z_est[i - nx] : 0.f,
                   z[i + nx] < zi ? zi - z_est[i + nx] : 0.f);
    rho = clamp(sqrt(gx * gx + gy * gy) * d / (zi - zr), 1.f, rho_max);
  }

  float Ff = dtK * ke * soft * am * rho / dd;
  float a = zi / (1.f + Ff);
  float b = Ff / (1.f + Ff);
  float zn = a + b * zr;

  float zc = zr + talus * dd;
  if (zn > zc && (dtKt > 0.f || dtKd > 0.f))
  {
    float Fh = (dtKt + dtKd * steep[i] * cell_area) * ke * soft / dd;
    float inv = 1.f / (1.f + Ff + Fh);
    a = (zi + Fh * talus * dd) * inv;
    b = (Ff + Fh) * inv;
    zn = a + b * zr;
  }

  if (cliff > 0.f && zn > zr + cliff * dd)
  {
    a = cliff * dd;
    b = 1.f;
    zn = a + zr;
  }

  if (has_bedrock && zn < bedrock[i])
  {
    a = min(zi, bedrock[i]);
    b = 0.f;
  }

  eq[i] = (float2)(a, b);
  ptr[i] = b > 0.f ? r : -1;
}

void kernel mise_incision_double(global const float2 *eq_in,
                                 global const int    *ptr_in,
                                 global float2       *eq_out,
                                 global int          *ptr_out,
                                 const int            n)
{
  int i = get_global_id(0);
  if (i >= n) return;

  float2 e = eq_in[i];
  int    p = ptr_in[i];

  if (p >= 0)
  {
    float2 f = eq_in[p];
    e = (float2)(e.x + e.y * f.x, e.y * f.y);
    p = ptr_in[p];
  }

  eq_out[i] = e;
  ptr_out[i] = p;
}

// what is left of a chain longer than the doublings done uses the estimate
void kernel mise_incision_solve(global const float  *z,
                                global const float2 *eq,
                                global const int    *ptr,
                                global const float  *z_est,
                                global float        *z_new,
                                const int            n)
{
  int i = get_global_id(0);
  if (i >= n) return;

  float zn = eq[i].x;
  if (ptr[i] >= 0) zn += eq[i].y * z_est[ptr[i]];
  z_new[i] = min(z[i], zn);
}

void kernel mise_incision_apply(global float       *z,
                                global float       *sed,
                                global float       *ero,
                                global const float *z_est,
                                global const float *bedrock,
                                const int           n,
                                const int           has_bedrock)
{
  int i = get_global_id(0);
  if (i >= n) return;

  float zi = z[i];
  float zn = z_est[i];
  if (has_bedrock) zn = max(zn, min(zi, bedrock[i]));
  zn = min(zn, zi);

  float e = zi - zn;
  ero[i] = e;
  z[i] = zn;
  sed[i] = max(0.f, sed[i] - e);
}

// sediment carried downstream, deposited where the slope is below the
// equilibrium slope and in the lakes (walkers, see flow_walk.cl)
void kernel mise_sediment(volatile global float *z,
                          global float          *sed,
                          global const float    *ero,
                          global const float    *zf,
                          global const uchar    *wet,
                          global const int      *rcv,
                          global const uchar    *mask,
                          global const int      *ndon,
                          volatile global int   *arrived,
                          global const int      *spill_head,
                          global const int      *spill_next,
                          global const int      *root,
                          global const float    *area,
                          global const float    *volume,
                          volatile global float *q,
                          global float          *target,
                          const int              nx,
                          const int              n,
                          const float            deposition_slope,
                          const float            deposition_exp,
                          const float            deposition_area,
                          const float            deposition_rate,
                          const float            lake_fill)
{
  int c = get_global_id(0);
  if (c >= n || ndon[c] != 0) return;

  const float dx = 1.f / (float)nx;
  const float cell_area = dx * dx;
  const float fixed_scale = 1073741824.f;

  while (true)
  {
    int   r = rcv[c];
    float qs = 0.f;
    float zdon = 3.0e38f;

    uint m = mask[c];
    for (int k = 0; k < 8; ++k)
      if (m & (1u << k))
      {
        int   j = c + fr_dj[k] * nx + fr_di[k];
        float qj = q[j];
        if (qj > 0.f)
        {
          qs += qj;
          if (!wet[j]) zdon = min(zdon, z[j]);
        }
      }

    if (spill_head[c] >= 0)
    {
      long l = 0;
      for (int j = spill_head[c]; j >= 0; j = spill_next[j])
        l += convert_long(q[j] * fixed_scale);
      qs += convert_float(l) / fixed_scale;
    }

    float out = 0.f;

    if (r != c)
    {
      if (wet[c])
      {
        out = qs + ero[c];

        // last pit of the lake: what does not fit in goes over the spill point
        if (root[c] == c && !(wet[r] && zf[r] == zf[c]))
        {
          float fill = lake_fill * min(out, volume[c]);
          target[c] = fill;
          out = max(0.f, out - fill);
        }
      }
      else
      {
        if (qs > 0.f)
        {
          float an = area[c] * cell_area;
          float seq = deposition_slope;
          if (an > deposition_area)
            seq *= pow(an / deposition_area, -deposition_exp);

          float d = max(1.f, fr_link_dist(c, r, nx));
          float zc = z[c];
          float room = min(z[r] + seq * d * dx, zdon) - zc;

          if (room > 0.f)
          {
            float dep = min(qs, deposition_rate * room);
            z[c] = zc + dep;
            sed[c] += dep;
            qs -= dep;
          }
        }
        out = qs + ero[c];
      }
    }

    q[c] = out;
    if (r == c) return;

    mem_fence(CLK_GLOBAL_MEM_FENCE);
    if (atomic_inc(arrived + r) + 1 < ndon[r]) return;
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    c = r;
  }
}
)""
