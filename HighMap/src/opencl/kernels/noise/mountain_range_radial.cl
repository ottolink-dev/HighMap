R""(
/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// cell-centered radial Gabor wave: evaluates the radial tangent direction at
// each cell center so each cell's wavevector is spatially constant (eliminates
// phase-folding singularities near the mountain range origin)
float gabor_wave_scalar_radial(const float2 p,
                               const float2 xy,
                               const float2 inv_scale_xy,
                               const float  angle_spread_ratio,
                               const uint   seed)
{
  float2 ip = floor(p);
  float2 qi;
  float2 fp = fract(p, &qi);

  const float fr = 6.2831853f;
  const float pi = 3.14159265f;
  const float half_pi = 1.57079633f;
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

      // cell center relative to range center (constant per cell)
      float2 xy_cell = xy - r * inv_scale_xy;
      float  r_cell = length(xy_cell);

      float rand_ang = hash12u_f(ix0 + i + 11,
                                 iy0 + j + 31,
                                 seed ^ 0x9e3779b9u);
      float base_ang = (r_cell > 1e-6f) ? (atan2(xy_cell.y, xy_cell.x) + half_pi)
                                        : (fr * rand_ang);

      float ang = base_ang + angle_spread_ratio * pi * (2.f * rand_ang - 1.f);
      float2 k = (float2)(cos(ang), sin(ang));

      float l = dot(r, k);
      float cs = cos(fr * l);

      av += w * cs;
      at += w;
    }

  return (at > 1e-6f) ? (av / at) : 0.f;
}

float gabor_wave_scalar_radial_fbm(const float2 p,
                                   const float2 xy,
                                   const float2 base_scale,
                                   const float  angle_spread_ratio,
                                   const int    octaves,
                                   const float  weight,
                                   const float  persistence,
                                   const float  lacunarity,
                                   const uint   seed)
{
  float        n = 0.f;
  float        nf = 1.f;
  float        na = 0.6f;
  const float2 oct_shift = (float2)(13.7f, 23.3f);

  for (int i = 0; i < octaves; i++)
  {
    uint   oct_seed = seed + (uint)i * 747796405u;
    float2 inv_scale_xy = (float2)(1.f, 1.f) / (base_scale * nf);

    float v = gabor_wave_scalar_radial(p * nf + oct_shift * (float)i,
                                       xy,
                                       inv_scale_xy,
                                       angle_spread_ratio,
                                       oct_seed);
    n += v * na;
    na *= (1.f - weight) + weight * min(v + 1.f, 2.f) * 0.5f;
    na *= persistence;
    nf *= lacunarity;
  }

  return n;
}

void kernel mountain_range_radial(global float *output,
                                  global float *ctrl_param,
                                  global float *noise_x,
                                  global float *noise_y,
                                  global float *angle,
                                  const int     nx,
                                  const int     ny,
                                  const float   kx,
                                  const float   ky,
                                  const uint    seed,
                                  const float   half_width,
                                  const float   angle_spread_ratio,
                                  const float   core_size_ratio,
                                  const float2  center,
                                  const int     octaves,
                                  const float   weight,
                                  const float   persistence,
                                  const float   lacunarity,
                                  const int     has_ctrl_param,
                                  const int     has_noise_x,
                                  const int     has_noise_y,
                                  const int     has_angle,
                                  const float4  bbox)
{
  int2 g = {get_global_id(0), get_global_id(1)};

  if (g.x >= nx || g.y >= ny) return;

  int index = linear_index(g.x, g.y, nx);

  float ct = has_ctrl_param > 0 ? ctrl_param[index] : 1.f;
  float dx = has_noise_x > 0 ? noise_x[index] : 0.f;
  float dy = has_noise_y > 0 ? noise_y[index] : 0.f;

  float2 pos = g_to_xy(g, nx, ny, kx, ky, dx, dy, bbox);

  // overall amplitude (Gaussian pulse)
  float2 xy = g_to_xy(g, nx, ny, 1.f, 1.f, 0.f, 0.f, bbox) - center;
  float  r2 = dot(xy, xy);
  float  amp = exp(-0.5f * r2 / (half_width * half_width));

  float2 base_scale = (float2)(max(kx, 1e-4f), max(ky, 1e-4f));

  // align roughness with amplitude
  ct *= amp;
  float noise = gabor_wave_scalar_radial_fbm(pos,
                                             xy,
                                             base_scale,
                                             angle_spread_ratio,
                                             octaves,
                                             (1.f - ct) + ct * weight,
                                             persistence,
                                             lacunarity,
                                             seed);

  // optional gentle core blend
  float r2_max = core_size_ratio / max(kx, ky);
  float t = (r2_max > 1e-6f) ? min(1.f, r2 / r2_max) : 1.f;
  t = sqrt(t) * (1.f - exp(-500.f * t));
  t = smoothstep3_upper(t);

  output[index] = amp * lerp(1.f, 0.5f * noise + 0.5f, t);

  if (has_angle) angle[index] = atan2(xy.y, xy.x) + 1.57079633f;
}
)""
