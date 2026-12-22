R""(
/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
void kernel eulerian_transport(read_only image2d_t  u,
                               read_only image2d_t  v,
                               read_only image2d_t  field_in,
                               write_only image2d_t field_out,
                               const int            nx,
                               const int            ny,
                               const float          dt)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE |
                            CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

  float a_c = TGET(field_in, i, j);
  float u_c = TGET(u, i, j);
  float v_c = TGET(v, i, j);

  // Staggered face velocities
  float u_e = 0.5f * (u_c + TGET(u, i + 1, j));
  float u_w = 0.5f * (TGET(u, i - 1, j) + u_c);
  float v_n = 0.5f * (v_c + TGET(v, i, j + 1));
  float v_s = 0.5f * (TGET(v, i, j - 1) + v_c);

  // Conservative upwind face fluxes (with zero inflow from outside domain
  // and free outflow through domain boundaries)
  float a_e = (i < nx - 1) ? TGET(field_in, i + 1, j) : 0.f;
  float a_w = (i > 0) ? TGET(field_in, i - 1, j) : 0.f;
  float a_n = (j < ny - 1) ? TGET(field_in, i, j + 1) : 0.f;
  float a_s = (j > 0) ? TGET(field_in, i, j - 1) : 0.f;

  float flux_e = (u_e >= 0.f) ? (u_e * a_c) : (u_e * a_e);
  float flux_w = (u_w >= 0.f) ? (u_w * a_w) : (u_w * a_c);
  float flux_n = (v_n >= 0.f) ? (v_n * a_c) : (v_n * a_n);
  float flux_s = (v_s >= 0.f) ? (v_s * a_s) : (v_s * a_c);

  float div_flux = (flux_e - flux_w) + (flux_n - flux_s);
  float src = hypot(u_c, v_c);

  float a_new = max(0.f, a_c + dt * (src - div_flux));

  TSET(field_out, i, j, a_new);
}
)""
