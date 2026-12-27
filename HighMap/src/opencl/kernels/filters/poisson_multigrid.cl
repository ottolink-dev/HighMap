R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// --- Unified 2D Poisson Multigrid kernels
// Solves div(w * grad(h)) - sigma * (h - elev) = rhs with natural (homogeneous
// Neumann) domain boundaries.
//   has_weight == 0 : constant conductivity w = 1
//   has_weight >  0 : variable conductivity w > 0 with harmonic face averages
//   has_sigma  == 0 : pure Neumann (sigma = 0 everywhere)
//   has_sigma  >  0 : mixed constraints encoded in sigma:
//                       sigma <  0.f : hard Dirichlet (h = elev on full pass,
//                                      e = 0 on coarse error-correction pass)
//                       sigma == 0.f : free Poisson cell
//                       sigma >  0.f : soft screened constraint

inline float helper_poisson_harmonic_face(const float a, const float b)
{
  float denom = a + b;
  return denom > 1e-12f ? (2.f * a * b) / denom : 0.f;
}

void kernel poisson_mg_zero(global float *buf, const int n)
{
  int idx = get_global_id(0);

  if (idx >= n) return;

  buf[idx] = 0.f;
}

void kernel poisson_mg_init_level_h(global float       *h,
                                    const global float *elev,
                                    const global float *sigma,
                                    const int           n)
{
  int idx = get_global_id(0);

  if (idx >= n) return;

  h[idx] = (sigma[idx] < 0.f) ? elev[idx] : 0.f;
}

void kernel poisson_mg_apply_dirichlet(global float       *h,
                                       const global float *elev,
                                       const global float *sigma,
                                       const int           n)
{
  int idx = get_global_id(0);

  if (idx >= n) return;

  if (sigma[idx] < 0.f) h[idx] = elev[idx];
}

void kernel poisson_mg_divergence_fv(const global float *gx,
                                     const global float *gy,
                                     const global float *gmask,
                                     global float       *rhs,
                                     const int           nx,
                                     const int           ny,
                                     const int           has_gx,
                                     const int           has_gy,
                                     const int           has_gmask,
                                     const float         gradient_scale)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float w_c = (has_gmask > 0) ? clamp(gmask[idx], 0.f, 1.f) : 1.f;

  float flux_x = 0.f;

  if (has_gx > 0)
  {
    float gx_c = gradient_scale * w_c * gx[idx];

    if (i < nx - 1)
    {
      int   idx_e = linear_index(i + 1, j, nx);
      float w_e = (has_gmask > 0) ? clamp(gmask[idx_e], 0.f, 1.f) : 1.f;
      float gx_e = gradient_scale * w_e * gx[idx_e];
      flux_x += 0.5f * (gx_c + gx_e);
    }

    if (i > 0)
    {
      int   idx_w = linear_index(i - 1, j, nx);
      float w_w = (has_gmask > 0) ? clamp(gmask[idx_w], 0.f, 1.f) : 1.f;
      float gx_w = gradient_scale * w_w * gx[idx_w];
      flux_x -= 0.5f * (gx_w + gx_c);
    }
  }

  float flux_y = 0.f;

  if (has_gy > 0)
  {
    float gy_c = gradient_scale * w_c * gy[idx];

    if (j < ny - 1)
    {
      int   idx_n = linear_index(i, j + 1, nx);
      float w_n = (has_gmask > 0) ? clamp(gmask[idx_n], 0.f, 1.f) : 1.f;
      float gy_n = gradient_scale * w_n * gy[idx_n];
      flux_y += 0.5f * (gy_c + gy_n);
    }

    if (j > 0)
    {
      int   idx_s = linear_index(i, j - 1, nx);
      float w_s = (has_gmask > 0) ? clamp(gmask[idx_s], 0.f, 1.f) : 1.f;
      float gy_s = gradient_scale * w_s * gy[idx_s];
      flux_y -= 0.5f * (gy_s + gy_c);
    }
  }

  rhs[idx] = flux_x + flux_y;
}

void kernel poisson_mg_laplacian_fv(const global float *src,
                                    global float       *lap,
                                    const int           nx,
                                    const int           ny)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float c = src[idx];
  float val = 0.f;

  if (i < nx - 1) val += src[linear_index(i + 1, j, nx)] - c;
  if (i > 0) val += src[linear_index(i - 1, j, nx)] - c;
  if (j < ny - 1) val += src[linear_index(i, j + 1, nx)] - c;
  if (j > 0) val += src[linear_index(i, j - 1, nx)] - c;

  lap[idx] = val;
}

void kernel poisson_mg_coarsen_constraints(const global float *fine_elev,
                                           const global float *fine_sigma,
                                           global float       *coarse_elev,
                                           global float       *coarse_sigma,
                                           const int           nx_f,
                                           const int           ny_f,
                                           const int           nx_c,
                                           const int           ny_c,
                                           const float         fine_inv_dx2,
                                           const float         fine_inv_dy2)
{
  int ic = get_global_id(0);
  int jc = get_global_id(1);

  if (ic >= nx_c || jc >= ny_c) return;

  int i0 = (ic * nx_f) / nx_c;
  int i1 = ((ic + 1) * nx_f) / nx_c;
  int j0 = (jc * ny_f) / ny_c;
  int j1 = ((jc + 1) * ny_f) / ny_c;

  i1 = max(i0 + 1, min(nx_f, i1));
  j1 = max(j0 + 1, min(ny_f, j1));

  int   count = 0;
  int   n_hard = 0;
  float sum_hard_elev = 0.f;
  float sum_soft_sigma = 0.f;
  float sum_soft_w_elev = 0.f;

  for (int jf = j0; jf < j1; ++jf)
    for (int if_idx = i0; if_idx < i1; ++if_idx)
    {
      int   idx_f = linear_index(if_idx, jf, nx_f);
      float sf = fine_sigma[idx_f];
      float ef = fine_elev[idx_f];

      if (sf < 0.f)
      {
        n_hard++;
        sum_hard_elev += ef;
      }
      else if (sf > 0.f)
      {
        sum_soft_sigma += sf;
        sum_soft_w_elev += sf * ef;
      }

      count++;
    }

  int idx_c = linear_index(ic, jc, nx_c);

  if (n_hard == count && count > 0)
  {
    coarse_sigma[idx_c] = -1.f;
    coarse_elev[idx_c] = sum_hard_elev / (float)n_hard;
  }
  else if (n_hard > 0)
  {
    // partially Dirichlet coarse cell: keep strong anchor without locking free
    // neighbor error correction to zero
    float hard_equiv = 4.f * (fine_inv_dx2 + fine_inv_dy2);
    coarse_sigma[idx_c] = ((float)n_hard * hard_equiv + sum_soft_sigma) /
                          (float)max(1, count);
    coarse_elev[idx_c] = sum_hard_elev / (float)n_hard;
  }
  else if (sum_soft_sigma > 0.f)
  {
    coarse_sigma[idx_c] = sum_soft_sigma / (float)max(1, count);
    coarse_elev[idx_c] = sum_soft_w_elev / sum_soft_sigma;
  }
  else
  {
    coarse_sigma[idx_c] = 0.f;
    coarse_elev[idx_c] = 0.f;
  }
}

void kernel poisson_mg_red_black(global float       *h,
                                 const global float *rhs,
                                 const global float *elev,
                                 const global float *sigma,
                                 const global float *weight,
                                 const int           nx,
                                 const int           ny,
                                 const float         inv_dx2,
                                 const float         inv_dy2,
                                 const int           color,
                                 const float         omega,
                                 const int           use_elev,
                                 const int           has_sigma,
                                 const int           has_weight)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;
  if (((i + j) & 1) != color) return;

  int   idx = linear_index(i, j, nx);
  float s = (has_sigma > 0) ? sigma[idx] : 0.f;

  if (s < 0.f)
  {
    h[idx] = (use_elev > 0) ? elev[idx] : 0.f;
    return;
  }

  float w_c = (has_weight > 0) ? weight[idx] : 1.f;

  float w_e = 0.f;
  float w_w = 0.f;
  float w_n = 0.f;
  float w_s = 0.f;

  if (i < nx - 1)
  {
    float fe = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i + 1, j, nx)])
                   : 1.f;
    w_e = fe * inv_dx2;
  }

  if (i > 0)
  {
    float fw = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i - 1, j, nx)])
                   : 1.f;
    w_w = fw * inv_dx2;
  }

  if (j < ny - 1)
  {
    float fn = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i, j + 1, nx)])
                   : 1.f;
    w_n = fn * inv_dy2;
  }

  if (j > 0)
  {
    float fs = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i, j - 1, nx)])
                   : 1.f;
    w_s = fs * inv_dy2;
  }

  float denom = w_e + w_w + w_n + w_s + s;
  if (denom <= 1e-12f) return;

  float sum_nb = 0.f;

  if (i < nx - 1) sum_nb += w_e * h[linear_index(i + 1, j, nx)];
  if (i > 0) sum_nb += w_w * h[linear_index(i - 1, j, nx)];
  if (j < ny - 1) sum_nb += w_n * h[linear_index(i, j + 1, nx)];
  if (j > 0) sum_nb += w_s * h[linear_index(i, j - 1, nx)];

  float target_term = (use_elev > 0 && s > 0.f) ? (s * elev[idx]) : 0.f;
  float h_curr = h[idx];
  float h_star = (sum_nb + target_term - rhs[idx]) / denom;

  h[idx] = h_curr + omega * (h_star - h_curr);
}

void kernel poisson_mg_residual(const global float *h,
                                const global float *rhs,
                                const global float *elev,
                                const global float *sigma,
                                const global float *weight,
                                global float       *res,
                                const int           nx,
                                const int           ny,
                                const float         inv_dx2,
                                const float         inv_dy2,
                                const int           use_elev,
                                const int           has_sigma,
                                const int           has_weight)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx || j >= ny) return;

  int   idx = linear_index(i, j, nx);
  float s = (has_sigma > 0) ? sigma[idx] : 0.f;

  if (s < 0.f)
  {
    res[idx] = 0.f;
    return;
  }

  float w_c = (has_weight > 0) ? weight[idx] : 1.f;
  float h_c = h[idx];
  float lap = 0.f;

  if (i < nx - 1)
  {
    float fe = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i + 1, j, nx)])
                   : 1.f;
    lap += fe * inv_dx2 * (h[linear_index(i + 1, j, nx)] - h_c);
  }

  if (i > 0)
  {
    float fw = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i - 1, j, nx)])
                   : 1.f;
    lap += fw * inv_dx2 * (h[linear_index(i - 1, j, nx)] - h_c);
  }

  if (j < ny - 1)
  {
    float fn = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i, j + 1, nx)])
                   : 1.f;
    lap += fn * inv_dy2 * (h[linear_index(i, j + 1, nx)] - h_c);
  }

  if (j > 0)
  {
    float fs = (has_weight > 0)
                   ? helper_poisson_harmonic_face(
                         w_c,
                         weight[linear_index(i, j - 1, nx)])
                   : 1.f;
    lap += fs * inv_dy2 * (h[linear_index(i, j - 1, nx)] - h_c);
  }

  float screen = 0.f;

  if (s > 0.f)
  {
    float target = (use_elev > 0) ? elev[idx] : 0.f;
    screen = s * (h_c - target);
  }

  res[idx] = rhs[idx] - (lap - screen);
}

void kernel poisson_mg_restrict(const global float *fine,
                                global float       *coarse,
                                const int           nx_f,
                                const int           ny_f,
                                const int           nx_c,
                                const int           ny_c)
{
  int ic = get_global_id(0);
  int jc = get_global_id(1);

  if (ic >= nx_c || jc >= ny_c) return;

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

void kernel poisson_mg_prolongate_add(const global float *coarse,
                                      global float       *fine,
                                      const global float *fine_sigma,
                                      const int           nx_c,
                                      const int           ny_c,
                                      const int           nx_f,
                                      const int           ny_f,
                                      const int           has_sigma)
{
  int i = get_global_id(0);
  int j = get_global_id(1);

  if (i >= nx_f || j >= ny_f) return;

  int idx_f = linear_index(i, j, nx_f);

  if (has_sigma > 0 && fine_sigma[idx_f] < 0.f) return;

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

  fine[idx_f] += mix(c0, c1, fy);
}
)""
