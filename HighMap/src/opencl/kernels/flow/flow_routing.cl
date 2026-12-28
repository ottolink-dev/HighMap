R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// Drainage of a heightmap with its closed depressions routed to their spill
// point, without a priority queue:
//
// 1. each cell drains to its steepest lower neighbor; following the receivers
//    gives the outlet or the pit each cell drains to,
// 2. the pits are linked to each other, then to the outlets, through the lowest
//    passes between their basins (minimum spanning tree, Boruvka's algorithm),
// 3. the highest pass on the way out of a pit is the level of its lake.

// neighbors in the order used by FlowGraph, the opposite of k is (k + 4) & 7
__constant const int   fr_di[8] = {1, 1, 0, -1, -1, -1, 0, 1};
__constant const int   fr_dj[8] = {0, 1, 1, 1, 0, -1, -1, -1};
__constant const float fr_dist[8] =
    {1.f, 1.41421356f, 1.f, 1.41421356f, 1.f, 1.41421356f, 1.f, 1.41421356f};

#define FR_NONE 0xffffffffu

// unsigned integer in the same order as the float. The passes are compared as
// integers: every cell gets the same order, whatever the float optimisations
uint fr_key(float v)
{
  if (fabs(v) < 1e-30f) return 0x80000000u;
  uint u = as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

float fr_unkey(uint k)
{
  return as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// distance between a cell and its receiver, 0 when they are not neighbors
// (spill of a lake)
float fr_link_dist(int i, int r, int nx)
{
  int dx = abs((i % nx) - (r % nx));
  int dy = abs((i / nx) - (r / nx));
  if (dx > 1 || dy > 1) return 0.f;
  return (dx + dy == 2) ? 1.41421356f : 1.f;
}

void kernel fr_receivers_steepest(global const float *z,
                                  global const uchar *outlet,
                                  global int         *rcv,
                                  global int         *root,
                                  const int           nx,
                                  const int           ny)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int   i = y * nx + x;
  int   r = i;
  float best = 0.f;

  if (!outlet[i])
  {
    uint  ki = fr_key(z[i]);
    float zi = z[i];

    for (int k = 0; k < 8; ++k)
    {
      int xx = x + fr_di[k];
      int yy = y + fr_dj[k];
      if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

      int   j = yy * nx + xx;
      float s = (zi - z[j]) / fr_dist[k];

      if (fr_key(z[j]) < ki && s > best)
      {
        best = s;
        r = j;
      }
    }
  }

  rcv[i] = r;
  root[i] = r;
}

// pointer jumping, in place: a pointer only ever moves further down its own
// chain, whichever of the old or the new value the others read
void kernel fr_jump(global int *root, global int *changed, const int n)
{
  int i = get_global_id(0);
  if (i >= n) return;

  int r0 = root[i];
  int r = r0;

  for (int h = 0; h < 16; ++h)
  {
    int q = root[r];
    if (q == r) break;
    r = q;
  }

  if (r != r0)
  {
    root[i] = r;
    changed[0] = 1;
  }
}

// same thing for the cells of a list, a negative pointer being an end
void kernel fr_jump_list(global const int *list,
                         global int       *next,
                         global int       *changed,
                         const int         count)
{
  int k = get_global_id(0);
  if (k >= count) return;

  int p = list[k];
  int r0 = next[p];
  int r = r0;

  for (int h = 0; h < 16 && r >= 0; ++h)
  {
    int q = next[r];
    if (q == r) break;
    r = q;
  }

  if (r != r0)
  {
    next[p] = r;
    changed[0] = 1;
  }
}

// comp: component of a pit, -1 for the outside (what drains to an outlet)
void kernel fr_list_pits(global const int    *root,
                         global const uchar  *outlet,
                         global int          *comp,
                         global int          *jump,
                         global int          *pits,
                         volatile global int *count,
                         const int            n)
{
  int i = get_global_id(0);
  if (i >= n) return;

  comp[i] = outlet[i] ? -1 : i;
  jump[i] = -1;

  if (root[i] == i && !outlet[i]) pits[atomic_inc(count)] = i;
}

void kernel fr_pass_reset(global const int *pits,
                          global uint      *best_w,
                          global uint      *best_e,
                          const int         npits)
{
  int k = get_global_id(0);
  if (k >= npits) return;
  best_w[pits[k]] = FR_NONE;
  best_e[pits[k]] = FR_NONE;
}

// lowest pass out of each component (mode 0: its elevation, mode 1: the edge,
// the smallest index being taken between passes of the same elevation)
void kernel fr_pass_find(global const float   *z,
                         global const int     *root,
                         global const int     *comp,
                         volatile global uint *best_w,
                         volatile global uint *best_e,
                         const int             nx,
                         const int             ny,
                         const int             mode)
{
  int x = get_global_id(0);
  int y = get_global_id(1);
  if (x >= nx || y >= ny) return;

  int i = y * nx + x;
  int c = comp[root[i]];
  if (c < 0) return;

  uint ki = fr_key(z[i]);
  uint target = mode ? best_w[c] : 0u;
  if (mode && ki > target) return;

  uint best = FR_NONE;

  for (int k = 0; k < 8; ++k)
  {
    int xx = x + fr_di[k];
    int yy = y + fr_dj[k];
    if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

    int j = yy * nx + xx;
    if (comp[root[j]] == c) continue;

    uint w = max(ki, fr_key(z[j]));

    if (mode == 0)
      best = min(best, w);
    else if (w == target)
    {
      // the edge is numbered from its first cell, with a forward direction
      uint e = (k < 4) ? 4u * (uint)i + (uint)k : 4u * (uint)j + (uint)(k - 4);
      best = min(best, e);
    }
  }

  if (best == FR_NONE) return;

  if (mode == 0)
  {
    if (best < best_w[c]) atomic_min(best_w + c, best);
  }
  else
  {
    if (best < best_e[c]) atomic_min(best_e + c, best);
  }
}

// links each component to the one on the other side of its lowest pass
void kernel fr_pass_link(global const int  *pits,
                         global const int  *root,
                         global const int  *comp,
                         global const uint *best_w,
                         global const uint *best_e,
                         global int        *next,
                         global int        *jump,
                         global uint       *pass_key,
                         const int          npits,
                         const int          nx)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int p = pits[k];
  if (comp[p] != p) return;

  next[p] = p;
  uint e = best_e[p];
  if (e == FR_NONE) return;

  int dir = (int)(e & 3u);
  int a = (int)(e >> 2);
  int b = a + fr_dj[dir] * nx + fr_di[dir];
  int j = (comp[root[a]] == p) ? b : a;
  int t = comp[root[j]];

  // two components linked to each other by the same pass: one stays the end of
  // the merged component
  if (t >= 0 && best_e[t] == e && p < t) return;

  next[p] = t;
  jump[p] = j;
  pass_key[p] = best_w[p];
}

void kernel fr_pass_merge(global const int    *pits,
                          global const int    *next,
                          global int          *comp,
                          volatile global int *remaining,
                          const int            npits)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int p = pits[k];
  int c = comp[p];
  if (c >= 0) c = next[c];
  comp[p] = c;
  if (c == p) atomic_inc(remaining);
}

// chain of a pit: x: next pit on the way out, or -2 - outlet, y: highest pass
void kernel fr_chain_init(global const int   *pits,
                          global const int   *root,
                          global const int   *jump,
                          global const uchar *outlet,
                          global const uint  *pass_key,
                          global int2        *chain,
                          const int           npits)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int  p = pits[k];
  int2 c = (int2)(-1, 0);

  if (jump[p] >= 0)
  {
    int q = root[jump[p]];
    c = (int2)(outlet[q] ? -2 - q : q, as_int(pass_key[p]));
  }
  chain[p] = c;
}

void kernel fr_chain_double(global const int  *pits,
                            global const int2 *chain_in,
                            global int2       *chain_out,
                            global int        *changed,
                            const int          npits)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int  p = pits[k];
  int2 c = chain_in[p];

  if (c.x >= 0)
  {
    int2 d = chain_in[c.x];
    c = (int2)(d.x, as_int(max(as_uint(c.y), as_uint(d.y))));
    if (c.x >= 0) changed[0] = 1;
  }
  chain_out[p] = c;
}

// filled surface; wet: cell below the level of its lake
void kernel fr_fill(global const float *z,
                    global const uchar *outlet,
                    global const int   *root,
                    global const int2  *chain,
                    global float       *zf,
                    global uchar       *wet,
                    const int           n)
{
  int i = get_global_id(0);
  if (i >= n) return;

  int   r = root[i];
  float zi = z[i];
  zf[i] = zi;
  wet[i] = 0;

  if (outlet[r]) return;

  int2 c = chain[r];
  if (c.x == -1) return;

  uint level = as_uint(c.y);

  if (level > fr_key(zi))
  {
    zf[i] = fr_unkey(level);
    wet[i] = 1;
  }
  // the cells of a flat (a lake filled with sediment for instance) are pits at
  // the level of their pass: part of a lake, without depth
  else if (r == i && level == fr_key(zi))
    wet[i] = 1;
}

// outlet each cell drains to in the end, the pits being followed
void kernel fr_final_outlet(global const uchar *outlet,
                            global const int   *root,
                            global const int2  *chain,
                            global int         *basin,
                            const int           n)
{
  int i = get_global_id(0);
  if (i >= n) return;

  int r = root[i];
  basin[i] = (outlet[r] || chain[r].x >= -1) ? r : -2 - chain[r].x;
}

// pits of the same lake (their basins merge below the spill level) are linked
// to the last one before the spill
void kernel fr_lake_init(global const int   *pits,
                         global const int   *root,
                         global const int   *jump,
                         global const float *zf,
                         global const uchar *wet,
                         global int         *lake,
                         const int           npits)
{
  int k = get_global_id(0);
  if (k >= npits) return;

  int p = pits[k];
  int j = jump[p];
  lake[p] = (j >= 0 && wet[p] && wet[j] && zf[j] == zf[p]) ? root[j] : p;
}

// out = a - b
void kernel fr_sub(global const float *a,
                   global const float *b,
                   global float       *out,
                   const int           n)
{
  int i = get_global_id(0);
  if (i < n) out[i] = a[i] - b[i];
}
)""
