R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software.
 *
 * Adapted from MISE (Multiscale Implicit Stream-power Erosion) by Leonhard
 * https://github.com/Leonhardmaster2 */

// --- Level of the sediment in the lakes, by bisection

void kernel mise_lake_init(global const int   *pits,
                           global const int   *lake,
                           global const float *zf,
                           global const float *volume,
                           global const float *target,
                           global float       *lo,
                           global float       *hi,
                           global uint        *acc_lo,
                           global uint        *acc_hi,
                           const int           npits,
                           const float         zmin)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int p = pits[k];
  acc_lo[p] = 0;
  acc_hi[p] = 0;
  hi[p] = zf[p];

  // a full lake is filled up to its spill level
  bool full = lake[p] == p && target[p] >= volume[p] * 0.9999f;
  lo[p] = (full && target[p] > 0.f) ? zf[p] : zmin;
}

void kernel mise_lake_list(global const uchar  *wet,
                           global const int    *root,
                           global const int    *lake,
                           global const float  *target,
                           global const float  *volume,
                           global int          *cells,
                           volatile global int *count,
                           const int            n)
{
  int i = get_global_id(0);
  if (i >= n || !wet[i]) return;

  int p = lake[root[i]];
  if (target[p] > 0.f && target[p] < volume[p] * 0.9999f)
    cells[atomic_inc(count)] = i;
}

// the volumes are summed as 64 bit fixed point numbers, held in two 32 bit
// integers: the sum does not depend on the order
void kernel mise_lake_volume(global const int     *cells,
                             global const int     *root,
                             global const int     *lake,
                             global const float   *z,
                             global const float   *lo,
                             global const float   *hi,
                             volatile global uint *acc_lo,
                             volatile global uint *acc_hi,
                             const int             count)
{
  int k = get_global_id(0);
  if (k >= count) return;

  int   i = cells[k];
  int   p = lake[root[i]];
  float h = 0.5f * (lo[p] + hi[p]) - z[i];
  if (h <= 0.f) return;

  ulong v = convert_ulong(h * 1073741824.f);
  uint  vl = (uint)(v & 0xffffffffu);
  uint  vh = (uint)(v >> 32);
  uint  old = atomic_add(acc_lo + p, vl);
  if (old + vl < old) ++vh;
  if (vh) atomic_add(acc_hi + p, vh);
}

void kernel mise_lake_bisect(global const int   *pits,
                             global const float *target,
                             global float       *lo,
                             global float       *hi,
                             global uint        *acc_lo,
                             global uint        *acc_hi,
                             const int           npits)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int p = pits[k];
  if (lo[p] >= hi[p]) return;

  ulong a = ((ulong)acc_hi[p] << 32) | (ulong)acc_lo[p];
  float mid = 0.5f * (lo[p] + hi[p]);

  if (convert_float(a) / 1073741824.f > target[p])
    hi[p] = mid;
  else
    lo[p] = mid;

  acc_lo[p] = 0;
  acc_hi[p] = 0;
}

void kernel mise_lake_fill(global const uchar *wet,
                           global const int   *root,
                           global const int   *lake,
                           global const float *zf,
                           global const float *target,
                           global const float *lo,
                           global float       *z,
                           global float       *sed,
                           const int           n)
{
  int i = get_global_id(0);
  if (i >= n || !wet[i]) return;

  int p = lake[root[i]];
  if (target[p] <= 0.f) return;

  float level = min(lo[p], zf[i]);
  if (level > z[i])
  {
    sed[i] += level - z[i];
    z[i] = level;
  }
}

// --- Talus of the loose sediment

float mise_excess(global const float *z, int a, int b, int k, float talus_cell)
{
  return max(0.f, z[a] - z[b] - talus_cell * fr_dist[k]);
}

void kernel mise_relax_share(global const float *z,
                             global const float *sed,
                             global float       *amount,
                             global float       *share,
                             const int           nx,
                             const int           ny,
                             const float         talus_cell)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int i = y * nx + x;
  amount[i] = 0.f;
  share[i] = 0.f;

  if (x == 0 || y == 0 || x == nx - 1 || y == ny - 1 || sed[i] <= 0.f) return;

  float sum = 0.f;
  float mx = 0.f;

  for (int k = 0; k < 8; ++k)
  {
    float e = mise_excess(z, i, i + fr_dj[k] * nx + fr_di[k], k, talus_cell);
    sum += e;
    mx = max(mx, e);
  }

  if (sum <= 0.f) return;

  amount[i] = min(0.25f * mx, sed[i]);
  share[i] = amount[i] / sum;
}

void kernel mise_relax_apply(global const float *z,
                             global const float *sed,
                             global const float *amount,
                             global const float *share,
                             global float       *z_out,
                             global float       *sed_out,
                             const int           nx,
                             const int           ny,
                             const float         talus_cell)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  float d = 0.f;

  if (x > 0 && y > 0 && x < nx - 1 && y < ny - 1)
  {
    d = -amount[i];
    for (int k = 0; k < 8; ++k)
    {
      int j = i + fr_dj[k] * nx + fr_di[k];
      if (share[j] > 0.f) d += share[j] * mise_excess(z, j, i, k, talus_cell);
    }
  }

  z_out[i] = z[i] + d;
  sed_out[i] = d == 0.f ? sed[i] : max(0.f, sed[i] + d);
}
)""
