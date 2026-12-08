R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// --- Few-layer 3D terrain-following wind simulation kernels
// Uses XY semi-coarsened Multigrid with exact per-column Thomas tridiagonal
// line relaxation along Z (up to MAX_NZ layers in registers).

#define WIND3D_MAX_NZ 16

inline int wind3d_idx(int i, int j, int k, int nx, int ny)
{
  return (k * ny + j) * nx + i;
}

void kernel wind_3d_zero(global float *buf, const int n)
{
  int idx = get_global_id(0);

  if (idx >= n) return;

  buf[idx] = 0.f;
}

void kernel wind_3d_prepare(const global float *z,
                            const global float *roughness,
                            global float       *u0,
                            global float       *v0,
                            const int           nx,
                            const int           ny,
                            const int           nz,
                            const float         base_u,
                            const float         base_v,
                            const float         inv_dx,
                            const float         inv_dy,
                            const float         z_min,
                            const float         z_max,
                            const float         blocking,
                            const int           has_roughness)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  // Terrain gradient for bottom no-penetration vertical flux
  int im1 = max(0, i - 1);
  int ip1 = min(nx - 1, i + 1);
  int jm1 = max(0, j - 1);
  int jp1 = min(ny - 1, j + 1);

  float scale_x = (ip1 > im1) ? inv_dx / (float)(ip1 - im1) : 0.f;
  float scale_y = (jp1 > jm1) ? inv_dy / (float)(jp1 - jm1) : 0.f;

  float dz_dx = (z[linear_index(ip1, j, nx)] - z[linear_index(im1, j, nx)]) *
                scale_x;
  float dz_dy = (z[linear_index(i, jp1, nx)] - z[linear_index(i, jm1, nx)]) *
                scale_y;

  float drag = 1.f;
  if (has_roughness != 0)
  {
    drag = clamp(1.f - roughness[linear_index(i, j, nx)], 0.05f, 1.f);
  }

  float z_c = z[linear_index(i, j, nx)];
  float z_span = z_max - z_min;
  float z_norm = (z_span > 1e-6f)
                     ? clamp((z_c - z_min) / z_span, 0.f, 1.f)
                     : 0.f;

  // Terrain-following channeling along slopes/gullies and Venturi speedup in
  // concave channels (positive Laplacian)
  float slope = hypot(dz_dx, dz_dy);
  float base_speed = hypot(base_u, base_v);
  float steer_u = base_u;
  float steer_v = base_v;

  if (slope > 1e-5f && base_speed > 1e-6f)
  {
    float base_dir_u = base_u / base_speed;
    float base_dir_v = base_v / base_speed;
    float tx = -dz_dy / slope;
    float ty = dz_dx / slope;
    float dot_t = tx * base_dir_u + ty * base_dir_v;

    // Smooth orthogonal projection onto contour tangent (no sign-flip jump)
    float proj_u = tx * dot_t;
    float proj_v = ty * dot_t;

    float channel_w = clamp(slope * 0.25f, 0.f, 0.45f);
    float dir_u = mix(base_dir_u, proj_u, channel_w);
    float dir_v = mix(base_dir_v, proj_v, channel_w);
    float dir_len = max(1e-6f, hypot(dir_u, dir_v));
    steer_u = base_speed * (dir_u / dir_len);
    steer_v = base_speed * (dir_v / dir_len);
  }

  float z_xm = z[linear_index(im1, j, nx)];
  float z_xp = z[linear_index(ip1, j, nx)];
  float z_ym = z[linear_index(i, jm1, nx)];
  float z_yp = z[linear_index(i, jp1, nx)];
  float lap_z = (z_xm + z_xp + z_ym + z_yp - 4.f * z_c);
  float gully_boost = (z_span > 1e-6f)
                          ? 1.f + clamp((lap_z / z_span) * 6.f, 0.f, 0.6f)
                          : 1.f;

  // Logarithmic-like vertical wind profile across nz stretched layers,
  // attenuated in lower layers on high terrain by dividing-streamline blocking
  for (int k = 0; k < nz; ++k)
  {
    float s = ((float)k + 0.5f) / (float)nz;
    float profile = mix(0.45f, 1.0f, sqrt(s));
    float layer_drag = (k == 0) ? drag : mix(drag, 1.f, s);
    float block = clamp(blocking * z_norm * (1.f - s), 0.f, 0.95f);
    float clearance = 1.f - block;
    float layer_boost = mix(gully_boost, 1.f, s);

    int idx = wind3d_idx(i, j, k, nx, ny);
    u0[idx] = steer_u * profile * layer_drag * clearance * layer_boost;
    v0[idx] = steer_v * profile * layer_drag * clearance * layer_boost;
  }
}

void kernel wind_3d_compute_rhs(const global float *z,
                                const global float *u0,
                                const global float *v0,
                                global float       *rhs,
                                const int           nx,
                                const int           ny,
                                const int           nz,
                                const float         inv_dx,
                                const float         inv_dy,
                                const float         inv_dz,
                                const float         blocking)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int im1 = max(0, i - 1);
  int ip1 = min(nx - 1, i + 1);
  int jm1 = max(0, j - 1);
  int jp1 = min(ny - 1, j + 1);

  float scale_x = (ip1 > im1) ? inv_dx / (float)(ip1 - im1) : 0.f;
  float scale_y = (jp1 > jm1) ? inv_dy / (float)(jp1 - jm1) : 0.f;

  float dz_dx = (z[linear_index(ip1, j, nx)] - z[linear_index(im1, j, nx)]) *
                scale_x;
  float dz_dy = (z[linear_index(i, jp1, nx)] - z[linear_index(i, jm1, nx)]) *
                scale_y;

  float w_scale = 1.f - 0.85f * clamp(blocking, 0.f, 1.f);

  for (int k = 0; k < nz; ++k)
  {
    int   idx = wind3d_idx(i, j, k, nx, ny);
    float div_xy = 0.f;

    if (i > 0 && i < nx - 1)
    {
      float du = 0.25f * (u0[wind3d_idx(i + 1, jm1, k, nx, ny)] +
                          2.f * u0[wind3d_idx(i + 1, j, k, nx, ny)] +
                          u0[wind3d_idx(i + 1, jp1, k, nx, ny)] -
                          u0[wind3d_idx(i - 1, jm1, k, nx, ny)] -
                          2.f * u0[wind3d_idx(i - 1, j, k, nx, ny)] -
                          u0[wind3d_idx(i - 1, jp1, k, nx, ny)]);
      div_xy += 0.5f * du * inv_dx;
    }

    if (j > 0 && j < ny - 1)
    {
      float dv = 0.25f * (v0[wind3d_idx(im1, j + 1, k, nx, ny)] +
                          2.f * v0[wind3d_idx(i, j + 1, k, nx, ny)] +
                          v0[wind3d_idx(ip1, j + 1, k, nx, ny)] -
                          v0[wind3d_idx(im1, j - 1, k, nx, ny)] -
                          2.f * v0[wind3d_idx(i, j - 1, k, nx, ny)] -
                          v0[wind3d_idx(ip1, j - 1, k, nx, ny)]);
      div_xy += 0.5f * dv * inv_dy;
    }

    float w_bot = (k == 0)
                      ? (u0[idx] * dz_dx + v0[idx] * dz_dy) * inv_dz * w_scale
                      : 0.f;
    rhs[idx] = div_xy - w_bot;
  }
}

void kernel wind_3d_rb_line(global float       *phi,
                            const global float *rhs,
                            const int           nx,
                            const int           ny,
                            const int           nz,
                            const float         inv_dx2,
                            const float         inv_dy2,
                            const float         az2,
                            const int           color,
                            const float         omega)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;
  if (((i + j) & 1) != color) return;

  float c_prime[WIND3D_MAX_NZ];
  float d_prime[WIND3D_MAX_NZ];

  float w_x = ((i > 0) ? inv_dx2 : 0.f) + ((i < nx - 1) ? inv_dx2 : 0.f);
  float w_y = ((j > 0) ? inv_dy2 : 0.f) + ((j < ny - 1) ? inv_dy2 : 0.f);

  // Forward sweep of Thomas algorithm along vertical column k = 0..nz-1
  for (int k = 0; k < nz; ++k)
  {
    float a_k = (k > 0) ? -az2 : 0.f;
    float c_k = (k < nz - 1) ? -az2 : 0.f;
    float b_k = w_x + w_y + ((k > 0) ? az2 : 0.f) + ((k < nz - 1) ? az2 : 0.f);

    float sum_xy = 0.f;
    if (i > 0) sum_xy += inv_dx2 * phi[wind3d_idx(i - 1, j, k, nx, ny)];
    if (i < nx - 1) sum_xy += inv_dx2 * phi[wind3d_idx(i + 1, j, k, nx, ny)];
    if (j > 0) sum_xy += inv_dy2 * phi[wind3d_idx(i, j - 1, k, nx, ny)];
    if (j < ny - 1) sum_xy += inv_dy2 * phi[wind3d_idx(i, j + 1, k, nx, ny)];

    float d_k = sum_xy - rhs[wind3d_idx(i, j, k, nx, ny)];

    if (k == 0)
    {
      c_prime[0] = c_k / max(1e-12f, b_k);
      d_prime[0] = d_k / max(1e-12f, b_k);
    }
    else
    {
      float denom = max(1e-12f, b_k - a_k * c_prime[k - 1]);
      c_prime[k] = c_k / denom;
      d_prime[k] = (d_k - a_k * d_prime[k - 1]) / denom;
    }
  }

  // Back substitution with SOR relaxation
  float phi_col[WIND3D_MAX_NZ];
  phi_col[nz - 1] = d_prime[nz - 1];

  for (int k = nz - 2; k >= 0; --k)
  {
    phi_col[k] = d_prime[k] - c_prime[k] * phi_col[k + 1];
  }

  for (int k = 0; k < nz; ++k)
  {
    int   idx = wind3d_idx(i, j, k, nx, ny);
    float old_val = phi[idx];
    phi[idx] = old_val + omega * (phi_col[k] - old_val);
  }
}
)""
R""(
void kernel wind_3d_residual(const global float *phi,
                             const global float *rhs,
                             global float       *res,
                             const int           nx,
                             const int           ny,
                             const int           nz,
                             const float         inv_dx2,
                             const float         inv_dy2,
                             const float         az2)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  for (int k = 0; k < nz; ++k)
  {
    int   idx = wind3d_idx(i, j, k, nx, ny);
    float p_c = phi[idx];
    float lap = 0.f;

    if (i > 0) lap += inv_dx2 * (phi[wind3d_idx(i - 1, j, k, nx, ny)] - p_c);
    if (i < nx - 1)
      lap += inv_dx2 * (phi[wind3d_idx(i + 1, j, k, nx, ny)] - p_c);
    if (j > 0) lap += inv_dy2 * (phi[wind3d_idx(i, j - 1, k, nx, ny)] - p_c);
    if (j < ny - 1)
      lap += inv_dy2 * (phi[wind3d_idx(i, j + 1, k, nx, ny)] - p_c);
    if (k > 0) lap += az2 * (phi[wind3d_idx(i, j, k - 1, nx, ny)] - p_c);
    if (k < nz - 1) lap += az2 * (phi[wind3d_idx(i, j, k + 1, nx, ny)] - p_c);

    res[idx] = rhs[idx] - lap;
  }
}

void kernel wind_3d_restrict_xy(const global float *fine,
                                global float       *coarse,
                                const int           nx_f,
                                const int           ny_f,
                                const int           nx_c,
                                const int           ny_c,
                                const int           nz)
{
  int ic = get_global_id(0);
  int jc = get_global_id(1);

  if (ic >= nx_c || jc >= ny_c) return;

  int i0 = (ic * nx_f) / nx_c;
  int i1 = max(i0 + 1, min(nx_f, ((ic + 1) * nx_f) / nx_c));
  int j0 = (jc * ny_f) / ny_c;
  int j1 = max(j0 + 1, min(ny_f, ((jc + 1) * ny_f) / ny_c));

  for (int k = 0; k < nz; ++k)
  {
    float sum = 0.f;
    int   count = 0;

    for (int jf = j0; jf < j1; ++jf)
      for (int if_idx = i0; if_idx < i1; ++if_idx)
      {
        sum += fine[wind3d_idx(if_idx, jf, k, nx_f, ny_f)];
        count++;
      }

    coarse[wind3d_idx(ic, jc, k, nx_c, ny_c)] = sum / (float)max(1, count);
  }
}

inline float wind3d_catmull_rom(float p0, float p1, float p2, float p3, float t)
{
  float t2 = t * t;
  float t3 = t2 * t;
  return 0.5f * ((2.f * p1) + (-p0 + p2) * t +
                 (2.f * p0 - 5.f * p1 + 4.f * p2 - p3) * t2 +
                 (-p0 + 3.f * p1 - 3.f * p2 + p3) * t3);
}

void kernel wind_3d_prolongate_add_xy(const global float *coarse,
                                      global float       *fine,
                                      const int           nx_c,
                                      const int           ny_c,
                                      const int           nx_f,
                                      const int           ny_f,
                                      const int           nz)
{
  int i = get_global_id(0);
  int j = get_global_id(1);
)""
R""(

  if (i >= nx_f || j >= ny_f) return;

  float xc = (((float)i + 0.5f) * (float)nx_c / (float)nx_f) - 0.5f;
  float yc = (((float)j + 0.5f) * (float)ny_c / (float)ny_f) - 0.5f;

  xc = clamp(xc, 0.f, (float)(nx_c - 1));
  yc = clamp(yc, 0.f, (float)(ny_c - 1));

  int i1 = (int)floor(xc);
  int j1 = (int)floor(yc);
  int i0 = max(0, i1 - 1);
  int i2 = min(nx_c - 1, i1 + 1);
  int i3 = min(nx_c - 1, i1 + 2);
  int j0 = max(0, j1 - 1);
  int j2 = min(ny_c - 1, j1 + 1);
  int j3 = min(ny_c - 1, j1 + 2);

  float fx = xc - (float)i1;
  float fy = yc - (float)j1;

  for (int k = 0; k < nz; ++k)
  {
    float r0 = wind3d_catmull_rom(
        coarse[wind3d_idx(i0, j0, k, nx_c, ny_c)],
        coarse[wind3d_idx(i1, j0, k, nx_c, ny_c)],
        coarse[wind3d_idx(i2, j0, k, nx_c, ny_c)],
        coarse[wind3d_idx(i3, j0, k, nx_c, ny_c)],
        fx);
    float r1 = wind3d_catmull_rom(
        coarse[wind3d_idx(i0, j1, k, nx_c, ny_c)],
        coarse[wind3d_idx(i1, j1, k, nx_c, ny_c)],
        coarse[wind3d_idx(i2, j1, k, nx_c, ny_c)],
        coarse[wind3d_idx(i3, j1, k, nx_c, ny_c)],
        fx);
    float r2 = wind3d_catmull_rom(
        coarse[wind3d_idx(i0, j2, k, nx_c, ny_c)],
        coarse[wind3d_idx(i1, j2, k, nx_c, ny_c)],
        coarse[wind3d_idx(i2, j2, k, nx_c, ny_c)],
        coarse[wind3d_idx(i3, j2, k, nx_c, ny_c)],
        fx);
    float r3 = wind3d_catmull_rom(
        coarse[wind3d_idx(i0, j3, k, nx_c, ny_c)],
        coarse[wind3d_idx(i1, j3, k, nx_c, ny_c)],
        coarse[wind3d_idx(i2, j3, k, nx_c, ny_c)],
        coarse[wind3d_idx(i3, j3, k, nx_c, ny_c)],
        fx);

    fine[wind3d_idx(i, j, k, nx_f, ny_f)] +=
        wind3d_catmull_rom(r0, r1, r2, r3, fy);
  }
}

void kernel wind_3d_project(const global float *z,
                            const global float *u0,
                            const global float *v0,
                            const global float *phi,
                            global float       *u_out,
                            global float       *v_out,
                            global float       *w_out,
                            global float       *speed_out,
                            const int           nx,
                            const int           ny,
                            const int           nz,
                            const float         inv_dx,
                            const float         inv_dy,
                            const float         alpha2_inv_dz,
                            const float         channeling)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int idx0 = wind3d_idx(i, j, 0, nx, ny);
  int idx2d = linear_index(i, j, nx);

  int im1 = max(0, i - 1);
  int ip1 = min(nx - 1, i + 1);
  int jm1 = max(0, j - 1);
  int jp1 = min(ny - 1, j + 1);

  float p_c = phi[idx0];
  float dphi_dx = 0.f;
  float dphi_dy = 0.f;

  if (i > 0 && i < nx - 1)
  {
    float dp = 0.25f * (phi[wind3d_idx(i + 1, jm1, 0, nx, ny)] +
                        2.f * phi[wind3d_idx(i + 1, j, 0, nx, ny)] +
                        phi[wind3d_idx(i + 1, jp1, 0, nx, ny)] -
                        phi[wind3d_idx(i - 1, jm1, 0, nx, ny)] -
                        2.f * phi[wind3d_idx(i - 1, j, 0, nx, ny)] -
                        phi[wind3d_idx(i - 1, jp1, 0, nx, ny)]);
    dphi_dx = 0.5f * dp * inv_dx;
  }
  if (j > 0 && j < ny - 1)
  {
    float dp = 0.25f * (phi[wind3d_idx(im1, j + 1, 0, nx, ny)] +
                        2.f * phi[wind3d_idx(i, j + 1, 0, nx, ny)] +
                        phi[wind3d_idx(ip1, j + 1, 0, nx, ny)] -
                        phi[wind3d_idx(im1, j - 1, 0, nx, ny)] -
                        2.f * phi[wind3d_idx(i, j - 1, 0, nx, ny)] -
                        phi[wind3d_idx(ip1, j - 1, 0, nx, ny)]);
    dphi_dy = 0.5f * dp * inv_dy;
  }

  float u = u0[idx0] - dphi_dx;
  float v = v0[idx0] - dphi_dy;

  // Vertical uplift w from vertical potential gradient + terrain slope
  float w = 0.f;
  if (nz > 1)
  {
    w = -alpha2_inv_dz * (phi[wind3d_idx(i, j, 1, nx, ny)] - p_c);
  }

  float dz_dx = (ip1 > im1) ? (z[linear_index(ip1, j, nx)] -
                               z[linear_index(im1, j, nx)]) *
                                  inv_dx / (float)(ip1 - im1)
                            : 0.f;
  float dz_dy = (jp1 > jm1) ? (z[linear_index(i, jp1, nx)] -
                               z[linear_index(i, jm1, nx)]) *
                                  inv_dy / (float)(jp1 - jm1)
                            : 0.f;

  // Apply post-projection terrain-following contour deflection so streamlines
  // hug ridges and gullies without being washed out by the Poisson solve
  float slope = hypot(dz_dx, dz_dy);
  float spd = hypot(u, v);
  if (slope > 1e-5f && spd > 1e-6f)
  {
    float dir_u = u / spd;
    float dir_v = v / spd;
    float tx = -dz_dy / slope;
    float ty = dz_dx / slope;
    float dot_t = tx * dir_u + ty * dir_v;

    float proj_u = tx * dot_t;
    float proj_v = ty * dot_t;

    float channel_w = clamp(slope * 0.45f, 0.f, 1.f) *
                      clamp(channeling, 0.f, 1.f);
    float new_u = mix(dir_u, proj_u, channel_w);
    float new_v = mix(dir_v, proj_v, channel_w);
    float new_len = max(1e-6f, hypot(new_u, new_v));
    u = spd * (new_u / new_len);
    v = spd * (new_v / new_len);
  }

  w += u * dz_dx + v * dz_dy;

  u_out[idx2d] = u;
  v_out[idx2d] = v;
  w_out[idx2d] = w;
  speed_out[idx2d] = hypot(u, v);
}
)""
