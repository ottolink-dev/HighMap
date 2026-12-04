R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// --- 2D Terrain-Aware Wind Simulation kernels

inline float helper_wind_height_clamped(const global float *z,
                                        float               x,
                                        float               y,
                                        int                 nx,
                                        int                 ny)
{
  float cx = clamp(x, 0.f, (float)(nx - 1));
  float cy = clamp(y, 0.f, (float)(ny - 1));

  int x0 = (int)floor(cx);
  int y0 = (int)floor(cy);
  int x1 = min(x0 + 1, nx - 1);
  int y1 = min(y0 + 1, ny - 1);

  float fx = cx - (float)x0;
  float fy = cy - (float)y0;

  float h00 = z[linear_index(x0, y0, nx)];
  float h10 = z[linear_index(x1, y0, nx)];
  float h01 = z[linear_index(x0, y1, nx)];
  float h11 = z[linear_index(x1, y1, nx)];

  float h0 = mix(h00, h10, fx);
  float h1 = mix(h01, h11, fx);

  return mix(h0, h1, fy);
}

inline float helper_wind_harmonic_face(const float a, const float b)
{
  float denom = a + b;
  return denom > 1e-12f ? (2.f * a * b) / denom : 0.f;
}

void kernel wind_separation_envelope(const global float *z,
                                     global float       *z_eff,
                                     const int           nx,
                                     const int           ny,
                                     const float         wind_dir_x,
                                     const float         wind_dir_y,
                                     const float         talus_sep,
                                     const float         max_dist_cells)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float z_c = z[idx];
  float env = z_c;

  // Raymarch upwind along ambient wind direction to build aerodynamic
  // separation surface bridging over steep leeward drops
  for (float step = 1.f; step <= max_dist_cells; step += 1.f)
  {
    float up_x = (float)i - step * wind_dir_x;
    float up_y = (float)j - step * wind_dir_y;

    // Stop once ray leaves the domain
    if (up_x < 0.f || up_x > (float)(nx - 1) || up_y < 0.f ||
        up_y > (float)(ny - 1))
    {
      break;
    }

    float z_up = helper_wind_height_clamped(z, up_x, up_y, nx, ny);
    float z_sep = z_up - step * talus_sep;

    env = max(env, z_sep);
  }

  z_eff[idx] = env;
}

void kernel wind_prepare_fields(const global float *z,
                                const global float *z_eff,
                                const global float *z_lid_smooth,
                                const global float *roughness,
                                global float       *layer_h,
                                global float       *u0,
                                global float       *v0,
                                const int           nx,
                                const int           ny,
                                const float         base_u,
                                const float         base_v,
                                const float         z_max,
                                const float         layer_depth,
                                const float         h_min,
                                const float         lid_following,
                                const float         talus_deflection,
                                const float         talus_deflection_ref,
                                const float         thermal_slope_wind,
                                const float         inv_dx,
                                const float         inv_dy,
                                const int           has_roughness)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int idx = linear_index(i, j, nx);

  // Effective atmospheric lid blending rigid top and terrain-following top
  float z_ref = mix(z_max, z_lid_smooth[idx], lid_following);
  float z_top = z_ref + layer_depth;

  float drag = 1.f;

  if (has_roughness != 0)
  {
    drag = clamp(1.f - roughness[idx], 0.05f, 1.f);
  }

  // Depth-integrated mass conservation div(H * u) = 0 stays exact on physical
  // column thickness H = max(h_min, z_top - z_eff), while canopy / surface
  // roughness acts as a penalty weight (1 / drag) in the kinetic-energy norm
  // by scaling conductivity H * drag and initial velocity u0 = drag * base_u
  float h_phys = max(h_min, z_top - z_eff[idx]);
  layer_h[idx] = h_phys * drag;

  float u_init = base_u * drag;
  float v_init = base_v * drag;

  // Orographic talus-contour deflection and/or thermal slope forcing
  if (talus_deflection > 1e-6f || fabs(thermal_slope_wind) > 1e-7f)
  {
    int im1 = max(0, i - 1);
    int ip1 = min(nx - 1, i + 1);
    int jm1 = max(0, j - 1);
    int jp1 = min(ny - 1, j + 1);

    float scale_x = (ip1 > im1) ? inv_dx / (float)(ip1 - im1) : 0.f;
    float scale_y = (jp1 > jm1) ? inv_dy / (float)(jp1 - jm1) : 0.f;

    if (talus_deflection > 1e-6f)
    {
      float cell_dx = (ip1 > im1) ? 1.f / (float)(ip1 - im1) : 0.f;
      float cell_dy = (jp1 > jm1) ? 1.f / (float)(jp1 - jm1) : 0.f;

      // Talus: elevation difference between adjacent cells
      float gs_x = (z_lid_smooth[linear_index(ip1, j, nx)] -
                    z_lid_smooth[linear_index(im1, j, nx)]) *
                   cell_dx;
      float gs_y = (z_lid_smooth[linear_index(i, jp1, nx)] -
                    z_lid_smooth[linear_index(i, jm1, nx)]) *
                   cell_dy;
      float g_norm = hypot(gs_x, gs_y);

      if (g_norm > 1e-6f)
      {
        float nx_g = gs_x / g_norm;
        float ny_g = gs_y / g_norm;
        float tx_g = -ny_g;
        float ty_g = nx_g;

        float wn = u_init * nx_g + v_init * ny_g;
        float wt = u_init * tx_g + v_init * ty_g;

        // Only apply slope deflection when wind blows upslope (against rising
        // terrain, wn > 0)
        if (wn > 0.f)
        {
          float t_ref = max(1e-6f, talus_deflection_ref);
          float d = clamp(talus_deflection, 0.f, 1.f) *
                    smoothstep(0.f, t_ref, g_norm);

          // Reduce permeability and cross-slope velocity on steep slopes so
          // mass conservation deflects streamlines away from sharp slopes
          layer_h[idx] *= max(0.05f, 1.f - d);

          float wn_new = (1.f - d) * wn;
          float wt_new = (1.f - 0.5f * d) * wt;

          u_init = wn_new * nx_g + wt_new * tx_g;
          v_init = wn_new * ny_g + wt_new * ty_g;
        }
      }
    }

    if (fabs(thermal_slope_wind) > 1e-7f)
    {
      float dz_dx = (z[linear_index(ip1, j, nx)] -
                     z[linear_index(im1, j, nx)]) *
                    scale_x;
      float dz_dy = (z[linear_index(i, jp1, nx)] -
                     z[linear_index(i, jm1, nx)]) *
                    scale_y;

      u_init += thermal_slope_wind * dz_dx;
      v_init += thermal_slope_wind * dz_dy;
    }
  }

  u0[idx] = u_init;
  v0[idx] = v_init;
}

void kernel wind_compute_rhs(const global float *z_eff,
                             const global float *z_lid_smooth,
                             const global float *u0,
                             const global float *v0,
                             global float       *rhs,
                             const int           nx,
                             const int           ny,
                             const float         z_max,
                             const float         layer_depth,
                             const float         h_min,
                             const float         lid_following,
                             const float         inv_dx,
                             const float         inv_dy)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float z_top_c = mix(z_max, z_lid_smooth[idx], lid_following) + layer_depth;
  float h_c = max(h_min, z_top_c - z_eff[idx]);
  float u_c = u0[idx];
  float v_c = v0[idx];

  // Physical depth-integrated flux div(H_phys * u0)
  float flux_e = h_c * u_c;
  if (i < nx - 1)
  {
    int   idx_e = linear_index(i + 1, j, nx);
    float h_e = max(h_min,
                    mix(z_max, z_lid_smooth[idx_e], lid_following) +
                        layer_depth - z_eff[idx_e]);
    flux_e = helper_wind_harmonic_face(h_c, h_e) * 0.5f * (u_c + u0[idx_e]);
  }

  float flux_w = h_c * u_c;
  if (i > 0)
  {
    int   idx_w = linear_index(i - 1, j, nx);
    float h_w = max(h_min,
                    mix(z_max, z_lid_smooth[idx_w], lid_following) +
                        layer_depth - z_eff[idx_w]);
    flux_w = helper_wind_harmonic_face(h_c, h_w) * 0.5f * (u0[idx_w] + u_c);
  }

  float flux_n = h_c * v_c;
  if (j < ny - 1)
  {
    int   idx_n = linear_index(i, j + 1, nx);
    float h_n = max(h_min,
                    mix(z_max, z_lid_smooth[idx_n], lid_following) +
                        layer_depth - z_eff[idx_n]);
    flux_n = helper_wind_harmonic_face(h_c, h_n) * 0.5f * (v_c + v0[idx_n]);
  }

  float flux_s = h_c * v_c;
  if (j > 0)
  {
    int   idx_s = linear_index(i, j - 1, nx);
    float h_s = max(h_min,
                    mix(z_max, z_lid_smooth[idx_s], lid_following) +
                        layer_depth - z_eff[idx_s]);
    flux_s = helper_wind_harmonic_face(h_c, h_s) * 0.5f * (v0[idx_s] + v_c);
  }

  rhs[idx] = (flux_e - flux_w) * inv_dx + (flux_n - flux_s) * inv_dy;
}

void kernel wind_project_velocity(const global float *z,
                                  const global float *z_eff,
                                  const global float *u0,
                                  const global float *v0,
                                  const global float *phi,
                                  const global float *roughness,
                                  global float       *u_out,
                                  global float       *v_out,
                                  global float       *speed_out,
                                  global float       *shelter_out,
                                  const int           nx,
                                  const int           ny,
                                  const float         inv_dx,
                                  const float         inv_dy,
                                  const float         wake_decay,
                                  const int           enable_wake,
                                  const int           has_roughness)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float phi_c = phi[idx];

  // Compute grad(phi) consistent with homogeneous Neumann BCs at outer faces
  float dphi_dx = 0.f;

  if (i > 0 && i < nx - 1)
  {
    dphi_dx = 0.5f *
              (phi[linear_index(i + 1, j, nx)] -
               phi[linear_index(i - 1, j, nx)]) *
              inv_dx;
  }
  else if (i == 0 && nx > 1)
  {
    dphi_dx = 0.5f * (phi[linear_index(1, j, nx)] - phi_c) * inv_dx;
  }
  else if (i == nx - 1 && nx > 1)
  {
    dphi_dx = 0.5f * (phi_c - phi[linear_index(nx - 2, j, nx)]) * inv_dx;
  }

  float dphi_dy = 0.f;

  if (j > 0 && j < ny - 1)
  {
    dphi_dy = 0.5f *
              (phi[linear_index(i, j + 1, nx)] -
               phi[linear_index(i, j - 1, nx)]) *
              inv_dy;
  }
  else if (j == 0 && ny > 1)
  {
    dphi_dy = 0.5f * (phi[linear_index(i, 1, nx)] - phi_c) * inv_dy;
  }
  else if (j == ny - 1 && ny > 1)
  {
    dphi_dy = 0.5f * (phi_c - phi[linear_index(i, ny - 2, nx)]) * inv_dy;
  }

  float drag = 1.f;

  if (has_roughness != 0)
  {
    drag = clamp(1.f - roughness[idx], 0.05f, 1.f);
  }

  float u = u0[idx] - drag * dphi_dx;
  float v = v0[idx] - drag * dphi_dy;

  // Attenuate near-surface wind inside leeward separation bubble
  float shelter = 0.f;

  if (enable_wake != 0)
  {
    float sep_depth = max(0.f, z_eff[idx] - z[idx]);
    float decay = max(1e-6f, wake_decay);
    float factor = exp(-sep_depth / decay);

    shelter = 1.f - factor;
    u *= factor;
    v *= factor;
  }

  u_out[idx] = u;
  v_out[idx] = v;
  speed_out[idx] = hypot(u, v);
  shelter_out[idx] = shelter;
}
)""
