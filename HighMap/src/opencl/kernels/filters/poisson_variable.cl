R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// --- Variable-coefficient Poisson Multigrid kernels
// Solves div(w * grad(phi)) = rhs with homogeneous Neumann boundary conditions
// using cell-centered finite volumes and harmonic face conductivities.

inline float helper_poisson_harmonic_face(const float a, const float b)
{
  float denom = a + b;
  return denom > 1e-12f ? (2.f * a * b) / denom : 0.f;
}

void kernel poisson_var_zero(global float *buf, const int n)
{
  int idx = get_global_id(0);

  if (idx >= n) return;

  buf[idx] = 0.f;
}

void kernel poisson_var_red_black(global float       *phi,
                                  const global float *rhs,
                                  const global float *weight,
                                  const int           nx,
                                  const int           ny,
                                  const float         inv_dx2,
                                  const float         inv_dy2,
                                  const int           color,
                                  const float         omega)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;
  if (((i + j) & 1) != color) return;

  int   idx = linear_index(i, j, nx);
  float w_c = weight[idx];

  float w_e = (i < nx - 1) ? helper_poisson_harmonic_face(
                                 w_c,
                                 weight[linear_index(i + 1, j, nx)]) *
                                 inv_dx2
                           : 0.f;

  float w_w = (i > 0) ? helper_poisson_harmonic_face(
                            w_c,
                            weight[linear_index(i - 1, j, nx)]) *
                            inv_dx2
                      : 0.f;

  float w_n = (j < ny - 1) ? helper_poisson_harmonic_face(
                                 w_c,
                                 weight[linear_index(i, j + 1, nx)]) *
                                 inv_dy2
                           : 0.f;

  float w_s = (j > 0) ? helper_poisson_harmonic_face(
                            w_c,
                            weight[linear_index(i, j - 1, nx)]) *
                            inv_dy2
                      : 0.f;

  float diag = w_e + w_w + w_n + w_s;

  if (diag <= 1e-12f) return;

  float sum_nb = 0.f;

  if (i < nx - 1) sum_nb += w_e * phi[linear_index(i + 1, j, nx)];
  if (i > 0) sum_nb += w_w * phi[linear_index(i - 1, j, nx)];
  if (j < ny - 1) sum_nb += w_n * phi[linear_index(i, j + 1, nx)];
  if (j > 0) sum_nb += w_s * phi[linear_index(i, j - 1, nx)];

  float phi_curr = phi[idx];
  float phi_star = (sum_nb - rhs[idx]) / diag;

  phi[idx] = phi_curr + omega * (phi_star - phi_curr);
}

void kernel poisson_var_residual(const global float *phi,
                                 const global float *rhs,
                                 const global float *weight,
                                 global float       *res,
                                 const int           nx,
                                 const int           ny,
                                 const float         inv_dx2,
                                 const float         inv_dy2)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float w_c = weight[idx];
  float phi_c = phi[idx];

  float lap = 0.f;

  if (i < nx - 1)
  {
    float w_e = helper_poisson_harmonic_face(
                    w_c,
                    weight[linear_index(i + 1, j, nx)]) *
                inv_dx2;
    lap += w_e * (phi[linear_index(i + 1, j, nx)] - phi_c);
  }

  if (i > 0)
  {
    float w_w = helper_poisson_harmonic_face(
                    w_c,
                    weight[linear_index(i - 1, j, nx)]) *
                inv_dx2;
    lap += w_w * (phi[linear_index(i - 1, j, nx)] - phi_c);
  }

  if (j < ny - 1)
  {
    float w_n = helper_poisson_harmonic_face(
                    w_c,
                    weight[linear_index(i, j + 1, nx)]) *
                inv_dy2;
    lap += w_n * (phi[linear_index(i, j + 1, nx)] - phi_c);
  }

  if (j > 0)
  {
    float w_s = helper_poisson_harmonic_face(
                    w_c,
                    weight[linear_index(i, j - 1, nx)]) *
                inv_dy2;
    lap += w_s * (phi[linear_index(i, j - 1, nx)] - phi_c);
  }

  res[idx] = rhs[idx] - lap;
}

void kernel poisson_var_restrict(const global float *fine,
                                 global float       *coarse,
                                 const int           nx_f,
                                 const int           ny_f,
                                 const int           nx_c,
                                 const int           ny_c)
{
  int ic = get_global_id(0);
  int jc = get_global_id(1);

  if (ic >= nx_c || jc >= ny_c) return;

  // Map coarse cell block onto fine cells conservatively (cell-average)
  int i0 = (ic * nx_f) / nx_c;
  int i1 = ((ic + 1) * nx_f) / nx_c;
  int j0 = (jc * ny_f) / ny_c;
  int j1 = ((jc + 1) * ny_f) / ny_c;

  i1 = max(i0 + 1, min(nx_f, i1));
  j1 = max(j0 + 1, min(ny_f, j1));

  float sum = 0.f;
  int   count = 0;

  for (int jf = j0; jf < j1; ++jf)
    for (int if_idx = i0; if_idx < i1; ++if_idx)
    {
      sum += fine[linear_index(if_idx, jf, nx_f)];
      count++;
    }

  coarse[linear_index(ic, jc, nx_c)] = sum / (float)max(1, count);
}

void kernel poisson_var_prolongate_add(const global float *coarse,
                                       global float       *fine,
                                       const int           nx_c,
                                       const int           ny_c,
                                       const int           nx_f,
                                       const int           ny_f)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx_f || j >= ny_f) return;

  // Cell-centered bilinear prolongation from coarse to fine
  float xc = (((float)i + 0.5f) * (float)nx_c / (float)nx_f) - 0.5f;
  float yc = (((float)j + 0.5f) * (float)ny_c / (float)ny_f) - 0.5f;

  xc = clamp(xc, 0.f, (float)(nx_c - 1));
  yc = clamp(yc, 0.f, (float)(ny_c - 1));

  int i0 = (int)floor(xc);
  int j0 = (int)floor(yc);
  int i1 = min(i0 + 1, nx_c - 1);
  int j1 = min(j0 + 1, ny_c - 1);

  float fx = xc - (float)i0;
  float fy = yc - (float)j0;

  float c00 = coarse[linear_index(i0, j0, nx_c)];
  float c10 = coarse[linear_index(i1, j0, nx_c)];
  float c01 = coarse[linear_index(i0, j1, nx_c)];
  float c11 = coarse[linear_index(i1, j1, nx_c)];

  float c0 = mix(c00, c10, fx);
  float c1 = mix(c01, c11, fx);

  fine[linear_index(i, j, nx_f)] += mix(c0, c1, fy);
}
)""
