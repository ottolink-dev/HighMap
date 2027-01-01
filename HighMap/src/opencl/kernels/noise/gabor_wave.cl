R""(
/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// Adapted from https://www.shadertoy.com/view/clGyWm
// Original author:  Inigo Quilez
// License: MIT (see THIRD_PARTY_LICENSES.md)

// circular bilinear sampling of an angle field (stored in degrees), returns
// angle in radians
inline float gabor_sample_angle_rad(global const float *angle,
                                    const int           nx,
                                    const int           ny,
                                    const float2        uv)
{
  float fx = clamp(uv.x * (float)nx - 0.5f, 0.f, (float)(nx - 1));
  float fy = clamp(uv.y * (float)ny - 0.5f, 0.f, (float)(ny - 1));

  int x0 = (int)fx;
  int y0 = (int)fy;
  int x1 = min(x0 + 1, nx - 1);
  int y1 = min(y0 + 1, ny - 1);

  float u = fx - (float)x0;
  float v = fy - (float)y0;

  const float deg2rad = 0.0174532925f;

  float a00 = angle[linear_index(x0, y0, nx)] * deg2rad;
  float a10 = angle[linear_index(x1, y0, nx)] * deg2rad;
  float a01 = angle[linear_index(x0, y1, nx)] * deg2rad;
  float a11 = angle[linear_index(x1, y1, nx)] * deg2rad;

  float w00 = (1.f - u) * (1.f - v);
  float w10 = u * (1.f - v);
  float w01 = (1.f - u) * v;
  float w11 = u * v;

  float cs = w00 * cos(a00) + w10 * cos(a10) + w01 * cos(a01) + w11 * cos(a11);
  float sn = w00 * sin(a00) + w10 * sin(a10) + w01 * sin(a01) + w11 * sin(a11);

  if (cs * cs + sn * sn < 1e-10f) return a00;

  return atan2(sn, cs);
}

float gabor_wave_scalar(const float2 p,
                        const float2 dir,
                        const float  angle_spread_ratio,
                        const float  fseed)
{
  float2 ip = floor(p);
  float2 qi;
  float2 fp = fract(p, &qi);

  const float fr = 6.2831853f;
  const float pi = 3.14159265f;
  const float r2_max = 4.f;
  const float inv_r2_max = 0.25f;

  uint  useed = as_uint(fseed);
  int   ix0 = (int)ip.x;
  int   iy0 = (int)ip.y;
  float base_ang = atan2(dir.y, dir.x);

  float av = 0.f;
  float at = 0.f;

  for (int j = -2; j <= 2; j++)
    for (int i = -2; i <= 2; i++)
    {
      float2 o = (float2)((float)i, (float)j);
      float2 h = hash22u_f(ix0 + i, iy0 + j, useed);
      float2 r = fp - (o + h);

      float d = dot(r, r);
      if (d >= r2_max) continue;

      float t = 1.f - d * inv_r2_max;
      float w = t * t * t;

      float rand_ang = hash12u_f(ix0 + i + 11, iy0 + j + 31, useed ^ 0x9e3779b9u);
      float ang = base_ang + angle_spread_ratio * pi * (2.f * rand_ang - 1.f);
      float2 k = (float2)(cos(ang), sin(ang));

      float l = dot(r, k);
      float cs = cos(fr * l);

      av += w * cs;
      at += w;
    }

  return (at > 1e-6f) ? (av / at) : 0.f;
}

float gabor_wave_scalar_field(const float2        p,
                              const float2        uv,
                              const float2        inv_scale_uv,
                              global const float *angle_field,
                              const int           nx,
                              const int           ny,
                              const float         angle_spread_ratio,
                              const uint          seed)
{
  float2 ip = floor(p);
  float2 qi;
  float2 fp = fract(p, &qi);

  const float fr = 6.2831853f;
  const float pi = 3.14159265f;
  const float r2_max = 4.f;
  const float inv_r2_max = 0.25f;

  int ix0 = (int)ip.x;
  int iy0 = (int)ip.y;

  float av = 0.f;
  float at = 0.f;

  for (int j = -2; j <= 2; j++)
    for (int i = -2; i <= 2; i++)
    {
      float2 o = (float2)((float)i, (float)j);
      float2 h = hash22u_f(ix0 + i, iy0 + j, seed);
      float2 r = fp - (o + h);

      float d = dot(r, r);
      if (d >= r2_max) continue;

      float t = 1.f - d * inv_r2_max;
      float w = t * t * t;

      // sample angle at the cell center so each cell's wavevector is constant
      // (eliminates phase-folding around gradient_angle singularities)
      float2 uv_cell = uv - r * inv_scale_uv;
      float  base_ang = gabor_sample_angle_rad(angle_field, nx, ny, uv_cell);

      float rand_ang = hash12u_f(ix0 + i + 11, iy0 + j + 31, seed ^ 0x9e3779b9u);
      float ang = base_ang + angle_spread_ratio * pi * (2.f * rand_ang - 1.f);
      float2 k = (float2)(cos(ang), sin(ang));

      float l = dot(r, k);
      float cs = cos(fr * l);

      av += w * cs;
      at += w;
    }

  return (at > 1e-6f) ? (av / at) : 0.f;
}

// <<<

float gabor_wave_scalar_fbm(const float2 p,
                            const float2 dir,
                            const float  angle_spread_ratio,
                            const int    octaves,
                            const float  weight,
                            const float  persistence,
                            const float  lacunarity,
                            const float  fseed)
{
  float        n = 0.f;
  float        nf = 1.f;
  float        na = 0.6f;
  const float2 oct_shift = (float2)(13.7f, 23.3f);

  for (int i = 0; i < octaves; i++)
  {
    float oct_fseed = fseed + (float)i * 0.1731f;
    float v = gabor_wave_scalar(p * nf + oct_shift * (float)i,
                                dir,
                                angle_spread_ratio,
                                oct_fseed);
    n += v * na;
    na *= (1.f - weight) + weight * min(v + 1.f, 2.f) * 0.5f;
    na *= persistence;
    nf *= lacunarity;
  }
  return n;
}

float gabor_wave_scalar_fbm_field(const float2        p,
                                  const float2        uv,
                                  const float2        base_scale,
                                  global const float *angle_field,
                                  const int           nx,
                                  const int           ny,
                                  const float         angle_spread_ratio,
                                  const int           octaves,
                                  const float         weight,
                                  const float         persistence,
                                  const float         lacunarity,
                                  const uint          seed)
{
  float        n = 0.f;
  float        nf = 1.f;
  float        na = 0.6f;
  const float2 oct_shift = (float2)(13.7f, 23.3f);

  for (int i = 0; i < octaves; i++)
  {
    uint   oct_seed = seed + (uint)i * 747796405u;
    float2 inv_scale_uv = (float2)(1.f, 1.f) / (base_scale * nf);

    float v = gabor_wave_scalar_field(p * nf + oct_shift * (float)i,
                                      uv,
                                      inv_scale_uv,
                                      angle_field,
                                      nx,
                                      ny,
                                      angle_spread_ratio,
                                      oct_seed);
    n += v * na;
    na *= (1.f - weight) + weight * min(v + 1.f, 2.f) * 0.5f;
    na *= persistence;
    nf *= lacunarity;
  }
  return n;
}

void kernel gabor_wave(global float *output,
                       global float *angle,
                       const int     nx,
                       const int     ny,
                       const float   kx,
                       const float   ky,
                       const uint    seed,
                       const float   angle_spread_ratio,
                       const float4  bbox)
{
  int2 g = {get_global_id(0), get_global_id(1)};

  if (g.x >= nx || g.y >= ny) return;

  int index = linear_index(g.x, g.y, nx);

  // "0.5f * kx" to keep it coherent with Perlin
  float2 uv = ((float2)((float)g.x + 0.5f, (float)g.y + 0.5f)) /
              (float2)((float)nx, (float)ny);
  float2 pos = g_to_xy(g, nx, ny, 0.5f * kx, 0.5f * ky, 0.f, 0.f, bbox);

  float  bbox_w = max(fabs(bbox.y - bbox.x), 1e-4f);
  float  bbox_h = max(fabs(bbox.w - bbox.z), 1e-4f);
  float2 inv_scale_uv = (float2)(1.f / (bbox_w * max(0.5f * kx, 1e-4f)),
                                 1.f / (bbox_h * max(0.5f * ky, 1e-4f)));

  output[index] = gabor_wave_scalar_field(pos,
                                          uv,
                                          inv_scale_uv,
                                          angle,
                                          nx,
                                          ny,
                                          angle_spread_ratio,
                                          seed);
}

void kernel gabor_wave_fbm(global float *output,
                           global float *angle,
                           global float *ctrl_param,
                           global float *noise_x,
                           global float *noise_y,
                           const int     nx,
                           const int     ny,
                           const float   kx,
                           const float   ky,
                           const uint    seed,
                           const float   angle_spread_ratio,
                           const int     octaves,
                           const float   weight,
                           const float   persistence,
                           const float   lacunarity,
                           const int     has_ctrl_param,
                           const int     has_noise_x,
                           const int     has_noise_y,
                           const float4  bbox)
{
  int2 g = {get_global_id(0), get_global_id(1)};

  if (g.x >= nx || g.y >= ny) return;

  int index = linear_index(g.x, g.y, nx);

  float ct = has_ctrl_param > 0 ? ctrl_param[index] : 1.f;
  float dx = has_noise_x > 0 ? noise_x[index] : 0.f;
  float dy = has_noise_y > 0 ? noise_y[index] : 0.f;

  // "0.5f * kx" to keep it coherent with Perlin
  float2 uv = ((float2)((float)g.x + 0.5f, (float)g.y + 0.5f)) /
              (float2)((float)nx, (float)ny);
  float2 pos = g_to_xy(g, nx, ny, 0.5f * kx, 0.5f * ky, dx, dy, bbox);

  float  bbox_w = max(fabs(bbox.y - bbox.x), 1e-4f);
  float  bbox_h = max(fabs(bbox.w - bbox.z), 1e-4f);
  float2 base_scale = (float2)(bbox_w * max(0.5f * kx, 1e-4f),
                               bbox_h * max(0.5f * ky, 1e-4f));

  output[index] = gabor_wave_scalar_fbm_field(pos,
                                              uv,
                                              base_scale,
                                              angle,
                                              nx,
                                              ny,
                                              angle_spread_ratio,
                                              octaves,
                                              (1.f - ct) + ct * weight,
                                              persistence,
                                              lacunarity,
                                              seed);
}
)""
