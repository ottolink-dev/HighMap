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

// --- Transfers between levels

void kernel mise_downsample(global const float *src,
                            global float       *dst,
                            const int           sx,
                            const int           sy,
                            const int           nx,
                            const int           ny)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  float xc = clamp(((float)x + 0.5f) * (float)sx / (float)nx - 0.5f,
                   0.f,
                   (float)(sx - 1));
  float yc = clamp(((float)y + 0.5f) * (float)sy / (float)ny - 0.5f,
                   0.f,
                   (float)(sy - 1));
  int   x0 = (int)xc;
  int   y0 = (int)yc;
  int   x1 = min(x0 + 1, sx - 1);
  int   y1 = min(y0 + 1, sy - 1);
  float u = xc - (float)x0;
  float v = yc - (float)y0;

  dst[y * nx + x] = mix(mix(src[y0 * sx + x0], src[y0 * sx + x1], u),
                        mix(src[y1 * sx + x0], src[y1 * sx + x1], u),
                        v);
}

float mise_vnoise(float x, float y, uint seed)
{
  float fx = floor(x);
  float fy = floor(y);
  uint  xi = (uint)(int)fx * 0x9E3779B1u;
  uint  yi = (uint)(int)fy * 0x85EBCA77u;
  float tx = x - fx;
  float ty = y - fy;
  tx = tx * tx * (3.f - 2.f * tx);
  ty = ty * ty * (3.f - 2.f * ty);

  float a = 2.f * mise_hash01(xi + yi, seed) - 1.f;
  float b = 2.f * mise_hash01(xi + 0x9E3779B1u + yi, seed) - 1.f;
  float c = 2.f * mise_hash01(xi + yi + 0x85EBCA77u, seed) - 1.f;
  float d = 2.f * mise_hash01(xi + 0x9E3779B1u + yi + 0x85EBCA77u, seed) - 1.f;
  return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

float4 mise_bspline(float t)
{
  float t2 = t * t;
  float t3 = t2 * t;
  return (float4)(1.f - 3.f * t + 3.f * t2 - t3,
                  4.f - 6.f * t2 + 3.f * t3,
                  1.f + 3.f * t + 3.f * t2 - 3.f * t3,
                  t3) /
         6.f;
}

// interpolating weights, used without warp like the CPU version
float4 mise_catmull(float t)
{
  float t2 = t * t;
  float t3 = t2 * t;
  return 0.5f * (float4)(-t + 2.f * t2 - t3,
                         2.f - 5.f * t2 + 3.f * t3,
                         t + 4.f * t2 - 3.f * t3,
                         t3 - t2);
}

// change of the bedrock of a level brought to the full resolution, the finer
// detail being attenuated where the cut is deep
void kernel mise_upsample(global const float *zl,
                          global const float *sl,
                          global const float *bl_before,
                          global float       *z,
                          global float       *sed,
                          global const float *z0,
                          global const float *bedrock,
                          const int           sx,
                          const int           sy,
                          const int           nx,
                          const int           ny,
                          const int           has_bedrock,
                          const float         warp,
                          const uint          seed,
                          const float         zfloor)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  float fx = ((float)x + 0.5f) * ((float)sx / (float)nx) - 0.5f;
  float fy = ((float)y + 0.5f) * ((float)sy / (float)ny) - 0.5f;

  if (warp > 0.f)
  {
    float u = fx * 0.5f;
    float v = fy * 0.5f;
    fx += warp * mise_vnoise(u + 13.7f, v + 3.1f, seed);
    fy += warp * mise_vnoise(u + 71.3f, v + 47.9f, seed + 101u);
  }

  int    xi = (int)floor(fx);
  int    yi = (int)floor(fy);
  float  tx = fx - (float)xi;
  float  ty = fy - (float)yi;
  float4 wx = warp > 0.f ? mise_bspline(tx) : mise_catmull(tx);
  float4 wy = warp > 0.f ? mise_bspline(ty) : mise_catmull(ty);
  float  wxa[4], wya[4];
  vstore4(wx, 0, wxa);
  vstore4(wy, 0, wya);

  // x: elevation, y: sediment, z: change of the bedrock
  float4 sum = (float4)(0.f);
  for (int q = 0; q < 4; ++q)
  {
    int row = clamp(yi - 1 + q, 0, sy - 1);
    for (int p = 0; p < 4; ++p)
    {
      int   j = row * sx + clamp(xi - 1 + p, 0, sx - 1);
      float zv = zl[j];
      float sv = sl[j];
      sum += wxa[p] * wya[q] * (float4)(zv, sv, zv - sv - bl_before[j], 0.f);
    }
  }

  int   i = y * nx + x;
  float b1 = sum.x - sum.y;
  float detail = (z[i] - sed[i]) - (b1 - sum.z);
  float ad = fabs(detail);
  float cut = fabs(sum.z);
  float b = b1 + (ad > 0.f ? detail * ad / (ad + cut) : 0.f);
  float s = min(max(sum.x - b, 0.f), 2.f * max(sum.y, 0.f));
  float zn = max(b + s, zfloor);

  if (has_bedrock) zn = max(zn, min(z0[i], bedrock[i]));
  z[i] = zn;
  sed[i] = s;
}

// binomial blur of the change made at the full resolution
void kernel mise_antialias(global const float *before,
                           global const float *z,
                           global float       *out,
                           const int           nx,
                           const int           ny,
                           const float         antialias,
                           const float         zfloor)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  float blur = 0.f;
  for (int q = -1; q <= 1; ++q)
    for (int p = -1; p <= 1; ++p)
    {
      int j = clamp(y + q, 0, ny - 1) * nx + clamp(x + p, 0, nx - 1);
      blur += (z[j] - before[j]) * (p ? 0.25f : 0.5f) * (q ? 0.25f : 0.5f);
    }

  int   i = y * nx + x;
  float d = z[i] - before[i];
  out[i] = max(before[i] + d + antialias * (blur - d), zfloor);
}
)""
