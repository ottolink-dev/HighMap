R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// --- Pass 1: compute per-cell limited outgoing mobility coefficient `c_out`
//
// Isotropic 8-neighbor stencil:
//   w_card = 2/3, w_diag = 1/6, W8 = 4 * (2/3) + 4 * (1/6) = 10/3
// Edge lengths in normalized domain units (dx = 1 / nx):
//   dx_card = dx, dx_diag = sqrt(2) * dx
//
// Every outgoing flux from cell i shares the same scalar multiplier:
//   c_i = s_i * phi(r_i) / (2 * W8)
// where phi(r) = r / (1 + r) guarantees unconditional stability without a
// global CFL dt limit, and s_i = min(1, h_i / (V_out_i + eps)) guarantees exact
// non-negativity and mass conservation when paired with Pass 2.
kernel void shallow_viscous_flow_coeff(read_only image2d_t  z,
                                       read_only image2d_t  h_in,
                                       write_only image2d_t c_out,
                                       int                  nx,
                                       int                  ny,
                                       float                dt,
                                       float                dx,
                                       float                viscosity,
                                       float                power,
                                       float                yield_stress,
                                       float                friction_slope,
                                       int                  outflow_boundaries)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if (i >= nx || j >= ny) return;

  const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE |
                            CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

  const float h = TGET(h_in, i, j);
  if (h <= 0.f)
  {
    TSET(c_out, i, j, 0.f);
    return;
  }

  const float w_card = 0.66666667f;
  const float w_diag = 0.16666667f;
  const float W8 = 3.33333333f;
  const float inv_2W8 = 0.15f; // 1 / (2 * 10/3)
  const float sqrt2 = 1.41421356f;
  const float dx_card = dx;
  const float dx_diag = sqrt2 * dx;

  const float zc = TGET(z, i, j);
  const float Hc = zc + h;

  const float yield_slope = yield_stress / max(h, 1e-4f);
  const float thresh_card = dx_card * (friction_slope + yield_slope);
  const float thresh_diag = dx_diag * (friction_slope + yield_slope);

  // dimensionless local stiffness number r = 2 * W8 * dt * M / dx^2
  const float mob = pow(h, power) / max(viscosity, 1e-6f);
  const float r = (2.f * W8 * dt * mob) / max(dx * dx, 1e-12f);
  const float phi = r / (1.f + r);
  const float base_c = phi * inv_2W8;

  const int   di[8] = {1, -1, 0, 0, 1, -1, 1, -1};
  const int   dj[8] = {0, 0, 1, -1, 1, 1, -1, -1};
  const float w[8] = {w_card,
                      w_card,
                      w_card,
                      w_card,
                      w_diag,
                      w_diag,
                      w_diag,
                      w_diag};
  const float thr[8] = {thresh_card,
                        thresh_card,
                        thresh_card,
                        thresh_card,
                        thresh_diag,
                        thresh_diag,
                        thresh_diag,
                        thresh_diag};

  float sum_w_dh = 0.f;

  for (int k = 0; k < 8; ++k)
  {
    const int ni = i + di[k];
    const int nj = j + dj[k];

    const int is_out = (ni < 0 || ni >= nx || nj < 0 || nj >= ny);
    float     Hn;

    if (is_out)
    {
      if (!outflow_boundaries) continue;
      Hn = zc;
    }
    else
    {
      Hn = TGET(z, ni, nj) + TGET(h_in, ni, nj);
    }

    const float dh_eff = max(0.f, (Hc - Hn) - thr[k]);
    sum_w_dh += w[k] * dh_eff;
  }

  const float v_out = base_c * sum_w_dh;

  if (v_out <= 0.f)
  {
    TSET(c_out, i, j, 0.f);
    return;
  }

  const float s = min(1.f, h / (v_out + 1e-8f));
  TSET(c_out, i, j, s * base_c);
}

// --- Pass 2: exact conservative gather + optional evaporation/solidification
kernel void shallow_viscous_flow_update(read_only image2d_t  z,
                                        read_only image2d_t  h_in,
                                        read_only image2d_t  c_in,
                                        write_only image2d_t h_out,
                                        int                  nx,
                                        int                  ny,
                                        float                dt,
                                        float                dx,
                                        float                yield_stress,
                                        float                friction_slope,
                                        float                evap_rate,
                                        int                  outflow_boundaries)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if (i >= nx || j >= ny) return;

  const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE |
                            CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

  const float h = TGET(h_in, i, j);
  const float c_i = TGET(c_in, i, j);

  const int di[8] = {1, -1, 0, 0, 1, -1, 1, -1};
  const int dj[8] = {0, 0, 1, -1, 1, 1, -1, -1};

  // fast early-exit if cell and all 8 neighbors are inactive
  float c_sum = c_i;
  for (int k = 0; k < 8; ++k)
  {
    const int ni = i + di[k];
    const int nj = j + dj[k];
    if (ni >= 0 && ni < nx && nj >= 0 && nj < ny) c_sum += TGET(c_in, ni, nj);
  }

  if (h <= 0.f && c_sum <= 0.f)
  {
    TSET(h_out, i, j, 0.f);
    return;
  }

  const float w_card = 0.66666667f;
  const float w_diag = 0.16666667f;
  const float sqrt2 = 1.41421356f;
  const float dx_card = dx;
  const float dx_diag = sqrt2 * dx;

  const float w[8] = {w_card,
                      w_card,
                      w_card,
                      w_card,
                      w_diag,
                      w_diag,
                      w_diag,
                      w_diag};
  const float dxe[8] = {dx_card,
                        dx_card,
                        dx_card,
                        dx_card,
                        dx_diag,
                        dx_diag,
                        dx_diag,
                        dx_diag};

  const float zc = TGET(z, i, j);
  const float Hc = zc + h;
  const float yield_slope_i = yield_stress / max(h, 1e-4f);

  float delta = 0.f;

  for (int k = 0; k < 8; ++k)
  {
    const int ni = i + di[k];
    const int nj = j + dj[k];
    const int is_out = (ni < 0 || ni >= nx || nj < 0 || nj >= ny);

    if (is_out)
    {
      if (outflow_boundaries && c_i > 0.f)
      {
        const float thr_i = dxe[k] * (friction_slope + yield_slope_i);
        const float dh_out = max(0.f, (Hc - zc) - thr_i);
        delta -= c_i * w[k] * dh_out;
      }
      continue;
    }

    const float hn = TGET(h_in, ni, nj);
    const float Hn = TGET(z, ni, nj) + hn;

    // outgoing from i to neighbor
    if (c_i > 0.f && Hc > Hn)
    {
      const float thr_i = dxe[k] * (friction_slope + yield_slope_i);
      const float dh_out = max(0.f, (Hc - Hn) - thr_i);
      delta -= c_i * w[k] * dh_out;
    }

    // incoming from neighbor to i
    const float c_n = TGET(c_in, ni, nj);
    if (c_n > 0.f && Hn > Hc)
    {
      const float yield_slope_n = yield_stress / max(hn, 1e-4f);
      const float thr_n = dxe[k] * (friction_slope + yield_slope_n);
      const float dh_in = max(0.f, (Hn - Hc) - thr_n);
      delta += c_n * w[k] * dh_in;
    }
  }

  float h_new = max(0.f, h + delta);

  if (evap_rate > 0.f)
  {
    h_new = max(0.f, h_new * (1.f - evap_rate * dt));
  }

  TSET(h_out, i, j, h_new);
}

// --- Optional solidification / crusting pass (moves mobile fluid into frozen
// bed layer while conserving total mass h_mobile + h_solid)
kernel void shallow_viscous_flow_solidify(read_only image2d_t  z_base,
                                          read_only image2d_t  h_in,
                                          read_only image2d_t  s_in,
                                          write_only image2d_t z_eff_out,
                                          write_only image2d_t h_out,
                                          write_only image2d_t s_out,
                                          int                  nx,
                                          int                  ny,
                                          float                dt,
                                          float                solid_rate,
                                          float                h_ref)
{
  const int i = get_global_id(0);
  const int j = get_global_id(1);
  if (i >= nx || j >= ny) return;

  const sampler_t sampler = CLK_NORMALIZED_COORDS_FALSE |
                            CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;

  const float z0 = TGET(z_base, i, j);
  const float h = TGET(h_in, i, j);
  const float s = TGET(s_in, i, j);

  if (h <= 0.f)
  {
    TSET(z_eff_out, i, j, z0 + s);
    TSET(h_out, i, j, 0.f);
    TSET(s_out, i, j, s);
    return;
  }

  // thin edges freeze faster than deep cores, naturally forming levees
  const float freeze = min(h, solid_rate * dt * exp(-h / max(h_ref, 1e-4f)));
  const float h_new = h - freeze;
  const float s_new = s + freeze;

  TSET(z_eff_out, i, j, z0 + s_new);
  TSET(h_out, i, j, h_new);
  TSET(s_out, i, j, s_new);
}
)""
