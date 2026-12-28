R""(
/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// --- Planar ridge inward normal pinching helpers

// bilinearly samples z_in along dir by disp pixels and enforces monotonic
// shoulder pinching (never raises for ridges, never lowers for valleys)
inline float ridge_pinch_advect(global const float *z_in,
                                const int           i,
                                const int           j,
                                const int           nx,
                                const int           ny,
                                const float         z_c,
                                const float2        dir,
                                const float         disp,
                                const int           reverse)
{
  float sx = clamp((float)i + disp * dir.x, 0.f, (float)(nx - 1));
  float sy = clamp((float)j + disp * dir.y, 0.f, (float)(ny - 1));

  int   si = min((int)sx, nx - 2);
  int   sj = min((int)sy, ny - 2);
  float u = sx - (float)si;
  float v = sy - (float)sj;

  int   base = linear_index(si, sj, nx);
  float f00 = z_in[base];
  float f10 = z_in[base + 1];
  float f01 = z_in[base + nx];
  float f11 = z_in[base + nx + 1];

  float a10 = f10 - f00;
  float a01 = f01 - f00;
  float a11 = f11 - f10 - f01 + f00;

  float z_sampled = f00 + a10 * u + a01 * v + a11 * u * v;

  return (reverse != 0) ? max(z_c, z_sampled) : min(z_c, z_sampled);
}

// computes horizontal pinching direction (xy) and curvature weight phi (z) for
// an interior cell; returns (0, 0, 0) when the cell should remain unchanged
inline float3 ridge_pinch_direction(global const float *z_in,
                                    const int           i,
                                    const int           j,
                                    const int           nx,
                                    const int           ny,
                                    const float         scale_x,
                                    const float         scale_y,
                                    const int           reverse)
{
  if (i == 0 || j == 0 || i == nx - 1 || j == ny - 1)
    return (float3)(0.f, 0.f, 0.f);

  int   idx = linear_index(i, j, nx);
  float z_c = z_in[idx];

  float z_xm = z_in[idx - 1];
  float z_xp = z_in[idx + 1];
  float z_ym = z_in[idx - nx];
  float z_yp = z_in[idx + nx];

  float z_mm = z_in[idx - nx - 1];
  float z_pp = z_in[idx + nx + 1];
  float z_pm = z_in[idx - nx + 1];
  float z_mp = z_in[idx + nx - 1];

  // float32 rounding tolerance so 1-ULP noise along flat axes never falsely
  // triggers spine/thalweg pinning or planar-slope curvature
  float eps = 1e-6f * (fabs(z_c) + 1e-6f);

  // preserve peaks and descending 1D ridge spines (or valley thalwegs when
  // reversed) along any of the 4 antipodal axes
  if (reverse == 0)
  {
    if ((z_c - z_xm > eps && z_c - z_xp > eps) ||
        (z_c - z_ym > eps && z_c - z_yp > eps) ||
        (z_c - z_mm > eps && z_c - z_pp > eps) ||
        (z_c - z_pm > eps && z_c - z_mp > eps))
      return (float3)(0.f, 0.f, 0.f);
  }
  else
  {
    if ((z_xm - z_c > eps && z_xp - z_c > eps) ||
        (z_ym - z_c > eps && z_yp - z_c > eps) ||
        (z_mm - z_c > eps && z_pp - z_c > eps) ||
        (z_pm - z_c > eps && z_mp - z_c > eps))
      return (float3)(0.f, 0.f, 0.f);
  }

  float z_xx = z_xp - 2.f * z_c + z_xm;
  float z_yy = z_yp - 2.f * z_c + z_ym;
  float z_xy = 0.25f * (z_pp - z_pm - z_mp + z_mm);

  // sharpen convex ridges only (or concave valleys when reversed); leave
  // planar slopes, opposite-curvature regions, and flats untouched
  float lap = z_xx + z_yy;
  float signed_lap = (reverse != 0) ? -lap : lap;

  if (signed_lap >= -eps) return (float3)(0.f, 0.f, 0.f);

  // horizontal surface normal in domain units
  float gx = 0.5f * (z_xp - z_xm) * scale_x;
  float gy = 0.5f * (z_yp - z_ym) * scale_y;
  float g2 = gx * gx + gy * gy;

  if (g2 < 1e-12f) return (float3)(0.f, 0.f, 0.f);

  float inv_n = rsqrt(g2 + 1.f);
  float dir_sign = (reverse != 0) ? 1.f : -1.f;

  float hess_scale = fabs(z_xx) + fabs(z_yy) + 2.f * fabs(z_xy) + 1e-7f;
  float phi = clamp((-signed_lap) / hess_scale, 0.f, 1.f);

  return (float3)(dir_sign * gx * inv_n, dir_sign * gy * inv_n, phi);
}
)""
