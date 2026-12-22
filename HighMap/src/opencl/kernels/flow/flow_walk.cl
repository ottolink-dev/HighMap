R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// Upstream to downstream passes. A walker starts from each cell without donor
// and goes down the receivers. At a confluence it stops, except the last one to
// arrive, which has the results of all the donors and goes on: each cell is
// treated once, after its donors, in a single run of the kernel.

// donors of each cell: the neighbors as a bit mask, the spills of the lakes
// (coming from any distance) as a linked list
void kernel fr_donors(global const int *rcv,
                      global uchar     *mask,
                      global int       *ndon,
                      global int       *arrived,
                      global int       *spill_head,
                      const int         nx,
                      const int         ny)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int  i = y * nx + x;
  uint m = 0;

  for (int k = 0; k < 8; ++k)
  {
    int xx = x + fr_di[k];
    int yy = y + fr_dj[k];
    if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;
    if (rcv[yy * nx + xx] == i) m |= 1u << k;
  }

  mask[i] = (uchar)m;
  ndon[i] = (int)popcount(m);
  arrived[i] = 0;
  spill_head[i] = -1;
}

void kernel fr_donors_spill(global const int    *pits,
                            global const int    *rcv,
                            volatile global int *ndon,
                            volatile global int *spill_head,
                            global int          *spill_next,
                            const int            npits,
                            const int            nx)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int p = pits[k];
  int r = rcv[p];
  if (r == p || fr_link_dist(p, r, nx) > 0.f) return;

  atomic_inc(ndon + r);
  spill_next[p] = atomic_xchg(spill_head + r, p);
}

void kernel fr_reset_arrived(global int *arrived, const int n)
{
  int i = get_global_id(0);
  if (i < n) arrived[i] = 0;
}

// The spills are in no particular order in the list: they are summed as fixed
// point numbers, which gives the same result in any order.
#define FR_FIXED 1048576.f

// drainage area, sum of the slope excess above the talus, and volume of the
// lakes (at the last pit of each lake)
void kernel fr_accumulate(global const float    *z,
                          global const float    *zf,
                          global const uchar    *wet,
                          global const int      *rcv,
                          global const uchar    *mask,
                          global const int      *ndon,
                          volatile global int   *arrived,
                          global const int      *spill_head,
                          global const int      *spill_next,
                          global const float    *rain,
                          volatile global float *area,
                          volatile global float *steep,
                          volatile global float *volume,
                          const int              nx,
                          const int              n,
                          const int              has_rain,
                          const float            talus_cell)
{
  int c = get_global_id(0);
  if (c >= n || ndon[c] != 0) return;

  while (true)
  {
    int   r = rcv[c];
    float a = has_rain ? rain[c] : 1.f;
    float s = 0.f;
    float v = wet[c] ? zf[c] - z[c] : 0.f;

    if (r != c && !wet[c])
    {
      float d = fr_link_dist(c, r, nx);
      if (d > 0.f)
      {
        float slope = (z[c] - z[r]) / d;
        if (slope > talus_cell) s = (slope - talus_cell) / talus_cell;
      }
    }

    uint m = mask[c];
    for (int k = 0; k < 8; ++k)
      if (m & (1u << k))
      {
        int j = c + fr_dj[k] * nx + fr_di[k];
        a += area[j];
        s += steep[j];
        if (wet[c] && wet[j] && zf[j] == zf[c]) v += volume[j];
      }

    if (spill_head[c] >= 0)
    {
      long la = 0, ls = 0, lv = 0;
      for (int j = spill_head[c]; j >= 0; j = spill_next[j])
      {
        la += convert_long(area[j] * FR_FIXED);
        ls += convert_long(steep[j] * FR_FIXED);
        if (wet[c] && wet[j] && zf[j] == zf[c])
          lv += convert_long(volume[j] * (FR_FIXED * 1024.f));
      }
      a += convert_float(la) / FR_FIXED;
      s += convert_float(ls) / FR_FIXED;
      v += convert_float(lv) / (FR_FIXED * 1024.f);
    }

    area[c] = a;
    steep[c] = s;
    volume[c] = v;

    if (r == c) return;

    mem_fence(CLK_GLOBAL_MEM_FENCE);
    if (atomic_inc(arrived + r) + 1 < ndon[r]) return;
    mem_fence(CLK_GLOBAL_MEM_FENCE);
    c = r;
  }
}
)""
