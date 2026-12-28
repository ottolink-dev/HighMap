R""(
/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
void kernel ridge_accentuate(global const float *z_in,
                             global float       *z_out,
                             const int           nx,
                             const int           ny,
                             const float         scale_x,
                             const float         scale_y,
                             const float         step_px,
                             const int           reverse)
{
  int i = get_global_id(0);
  int j = get_global_id(1);
  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float z_c = z_in[idx];

  float3 dp = ridge_pinch_direction(z_in, i, j, nx, ny, scale_x, scale_y, reverse);
  if (dp.z <= 0.f)
  {
    z_out[idx] = z_c;
    return;
  }

  float2 dir = dp.xy;
  float  phi = dp.z;

  float disp = min(0.75f, step_px) * phi;
  z_out[idx] = ridge_pinch_advect(z_in, i, j, nx, ny, z_c, dir, disp, reverse);
}
)""
