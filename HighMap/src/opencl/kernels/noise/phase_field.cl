R""(
/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

float sample_angle_field(global const float *angle,
                         const float2        cell_pos,
                         const int           nx,
                         const int           ny,
                         const float         kx,
                         const float         ky,
                         const float4        bbox)
{
  float bbox_w = max(fabs(bbox.y - bbox.x), 1e-6f);
  float bbox_h = max(fabs(bbox.w - bbox.z), 1e-6f);

  float u = (cell_pos.x / max(kx, 1e-6f) - bbox.x) / bbox_w;
  float v = (cell_pos.y / max(ky, 1e-6f) - bbox.z) / bbox_h;

  float px = clamp(u * (float)nx - 0.5f, 0.f, (float)(nx - 1));
  float py = clamp(v * (float)ny - 0.5f, 0.f, (float)(ny - 1));

  int x0 = (int)px;
  int y0 = (int)py;
  int x1 = min(x0 + 1, nx - 1);
  int y1 = min(y0 + 1, ny - 1);

  float fx = px - (float)x0;
  float fy = py - (float)y0;

  float a00 = angle[linear_index(x0, y0, nx)];
  float a10 = angle[linear_index(x1, y0, nx)];
  float a01 = angle[linear_index(x0, y1, nx)];
  float a11 = angle[linear_index(x1, y1, nx)];

  float w00 = (1.f - fx) * (1.f - fy);
  float w10 = fx * (1.f - fy);
  float w01 = (1.f - fx) * fy;
  float w11 = fx * fy;

  float cos_val = w00 * cos(a00) + w10 * cos(a10) + w01 * cos(a01) +
                  w11 * cos(a11);
  float sin_val = w00 * sin(a00) + w10 * sin(a10) + w01 * sin(a01) +
                  w11 * sin(a11);

  if (cos_val * cos_val + sin_val * sin_val < 1e-10f) return a00;

  return atan2(sin_val, cos_val);
}

// returns (normalized_re, normalized_im, raw_modulus)
float3 base_phase_field(global const float *angle_field,
                        const float2        p,
                        const float2        jitter,
                        const float         freq,
                        const float         normalization,
                        const uint          seed,
                        const int           nx,
                        const int           ny,
                        const float         kx,
                        const float         ky,
                        const float4        bbox)
{
  float2 p_int = floor(p);
  float2 p_frac = p - p_int;

  float2      phase_dir = (float2)(0.f, 0.f);
  float       weight_sum = 0.f;
  const float tau = 6.283185307179586f;
  const float r2_max = 4.f;
  const float inv_r2_max = 0.25f;

  int ix0 = (int)p_int.x;
  int iy0 = (int)p_int.y;

  for (int i = -2; i <= 2; ++i)
  {
    for (int j = -2; j <= 2; ++j)
    {
      float2 grid_offset = (float2)((float)i, (float)j);
      float2 grid_point = p_int + grid_offset;

      // integer hash to avoid polynomial hash axis artifacts
      float2 rand_val = hash22u_f(ix0 + i, iy0 + j, seed);
      float2 random_offset = (rand_val - 0.5f) * jitter;
      float2 cell_point = grid_point + random_offset;

      float2 vec_from_cell = p_frac - grid_offset - random_offset;

      // C2-compact radial weight vanishing cleanly at the [-2, 2] boundary
      float sqr_dist = dot(vec_from_cell, vec_from_cell);
      if (sqr_dist >= r2_max) continue;

      float t = 1.f - sqr_dist * inv_r2_max;
      float weight = t * t * t;
      weight_sum += weight;

      float cell_angle = sample_angle_field(angle_field,
                                            cell_point,
                                            nx,
                                            ny,
                                            kx,
                                            ky,
                                            bbox);

      // wave vector along the guidance direction (constant per cell)
      float2 wave_vec = (float2)(cos(cell_angle), sin(cell_angle)) *
                        (freq * tau);

      float wave_input = dot(vec_from_cell, wave_vec);

      phase_dir += (float2)(cos(wave_input), sin(wave_input)) * weight;
    }
  }

  if (weight_sum <= 1e-6f) return (float3)(0.f, 0.f, 0.f);

  float2 interpolated = phase_dir / weight_sum;
  float  raw_modulus = length(interpolated);
  float  clamped_mag = max(1.f - normalization, raw_modulus);

  float2 normalized = (clamped_mag > 1e-6f) ? (interpolated / clamped_mag)
                                            : interpolated;

  return (float3)(normalized.x, normalized.y, raw_modulus);
}

void kernel phase_field(global float *angle,
                        global float *phase,
                        global float *ctrl_param,
                        global float *noise_x,
                        global float *noise_y,
                        global float *modulus,
                        const int     nx,
                        const int     ny,
                        const float   kx,
                        const float   ky,
                        const uint    seed,
                        const float2  jitter,
                        const float   normalization,
                        const float   kp,
                        const int     has_ctrl_param,
                        const int     has_noise_x,
                        const int     has_noise_y,
                        const int     has_modulus,
                        const float4  bbox)
{
  int2 g = {get_global_id(0), get_global_id(1)};

  if (g.x >= nx || g.y >= ny) return;

  int idx = linear_index(g.x, g.y, nx);

  float ct = has_ctrl_param > 0 ? ctrl_param[idx] : 1.f;
  float dx = has_noise_x > 0 ? noise_x[idx] : 0.f;
  float dy = has_noise_y > 0 ? noise_y[idx] : 0.f;

  float2 pos = g_to_xy(g, nx, ny, kx, ky, dx, dy, bbox);

  float3 phacelle = base_phase_field(angle,
                                     pos,
                                     jitter,
                                     ct * kp,
                                     normalization,
                                     seed,
                                     nx,
                                     ny,
                                     kx,
                                     ky,
                                     bbox);

  phase[idx] = atan2(phacelle.y, phacelle.x);

  // output true unnormalized phasor coherence so phase_smoothing attenuates
  // singularities on peaks, ridges, saddles, and valleys
  if (has_modulus) modulus[idx] = phacelle.z;
}
)""
