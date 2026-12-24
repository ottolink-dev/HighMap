R""(
/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
void kernel water_depth_filter(read_only image2d_t  depth,
                               read_only image2d_t  water_mask,
                               read_only image2d_t  zt,
                               write_only image2d_t zt_out,
                               const int            nx,
                               const int            ny,
                               const int            ir)
{
  const int2 g = {get_global_id(0), get_global_id(1)};

  if (g.x >= nx || g.y >= ny) return;

  const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE |
                            CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

  const int i = g.x;
  const int j = g.y;

  if (TGET(water_mask, i, j) == 0.f) return;

  float val = 0.f;
  float sum = 0.f;

  for (int r = -ir; r <= ir; r++)
    for (int s = -ir; s <= ir; s++)
    {
      const int ni = i + r;
      const int nj = j + s;

      if (is_within_radius_and_inside(ni, nj, g.x, g.y, ir, nx, ny))
      {
        const float current_depth = TGET(depth, ni, nj);

        // only take into account "water" cells
        if (current_depth > 0.f)
        {
          const float current_zt = TGET(zt, ni, nj);
          const float w = 1.f;
          val += w * current_zt;
          sum += w;
        }
      }
    }

  if (sum > 0.f) TSET(zt_out, i, j, val / sum);
}
)""
