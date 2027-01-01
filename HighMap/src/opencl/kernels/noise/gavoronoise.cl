R""(
/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

// Adapted from https://www.shadertoy.com/view/MtGcWh
// Original author: Clay John
// License: see THIRD_PARTY_LICENSES.md

// Adapted from https://www.shadertoy.com/view/llsGWl
// Original author: S.Guillitte
// License: see THIRD_PARTY_LICENSES.md

// --- Helpers

inline float2 gavoronoise_sample_grad_bilinear(global const float *gx,
                                               global const float *gy,
                                               const int           nx,
                                               const int           ny,
                                               const float2        uv)
{
  float fx = clamp(uv.x * (float)nx - 0.5f, 0.f, (float)(nx - 1));
  float fy = clamp(uv.y * (float)ny - 0.5f, 0.f, (float)(ny - 1));

  int i0 = (int)fx;
  int j0 = (int)fy;
  int i1 = min(i0 + 1, nx - 1);
  int j1 = min(j0 + 1, ny - 1);

  float u = fx - (float)i0;
  float v = fy - (float)j0;

  int idx00 = linear_index(i0, j0, nx);
  int idx10 = linear_index(i1, j0, nx);
  int idx01 = linear_index(i0, j1, nx);
  int idx11 = linear_index(i1, j1, nx);

  float w00 = (1.f - u) * (1.f - v);
  float w10 = u * (1.f - v);
  float w01 = (1.f - u) * v;
  float w11 = u * v;

  float rx = w00 * gx[idx00] + w10 * gx[idx10] + w01 * gx[idx01] +
             w11 * gx[idx11];
  float ry = w00 * gy[idx00] + w10 * gy[idx10] + w01 * gy[idx01] +
             w11 * gy[idx11];

  return (float2)(rx, ry);
}

// evaluates one octave of Gabor erosion with cell-centered gradient sampling
// so each cell's wavevector is spatially constant (zero phase-folding across
// peaks, ridges, saddles, and valley bottoms)
float3 gavoronoise_eroder(const float2        p,
                          const float2        uv,
                          const float2        inv_scale_uv,
                          global const float *gx,
                          global const float *gy,
                          const int           nx,
                          const int           ny,
                          const float         slope_strength,
                          const float         branch_strength,
                          const float2        branch_dir,
                          const uint          seed)
{
  float2 ip = floor(p);
  float2 fi;
  float2 fp = fract(p, &fi);

  const float two_pi = 6.2831853f;
  const float r2_max = 4.f;
  const float inv_r2_max = 0.25f;

  float3 va = (float3)(0.f, 0.f, 0.f);
  float  wt = 0.f;

  int ix0 = (int)ip.x;
  int iy0 = (int)ip.y;

  for (int i = -2; i <= 2; i++)
    for (int j = -2; j <= 2; j++)
    {
      float2 o = (float2)((float)i, (float)j);
      float2 h = (hash22u_f(ix0 - i, iy0 - j, seed) - 0.5f) * 0.8f;
      float2 pp = fp + o - h;

      float d = dot(pp, pp);
      if (d >= r2_max) continue;

      // C2-compact radial weight vanishing cleanly at the [-2, 2] boundary
      float t = 1.f - d * inv_r2_max;
      float w = t * t * t;
      wt += w;

      // sample precomputed macro gradient at the cell center (constant per cell)
      float2 uv_cell = uv - pp * inv_scale_uv;
      float2 grad_c = gavoronoise_sample_grad_bilinear(gx, gy, nx, ny, uv_cell);
      float  slope_c = length(grad_c);

      float has_dir_c = smoothstep3_gl(slope_c * max(slope_strength, 0.f),
                                       0.05f,
                                       0.8f);

      // random fallback orientation for flat cells (constant per cell)
      float2 cell_rand = hash22u_f(ix0 - i + 17,
                                   iy0 - j + 31,
                                   seed ^ 0x9e3779b9u);
      float  cell_ang = two_pi * cell_rand.x;

      // shortest-arc angle blend between random cell angle and contour tangent
      float base_ang = cell_ang;
      if (slope_c > 1e-5f)
      {
        float flow_ang = atan2(-grad_c.x, grad_c.y);
        float delta_ang = atan2(sin(flow_ang - cell_ang),
                                cos(flow_ang - cell_ang));
        base_ang = cell_ang + has_dir_c * delta_ang;
      }

      // bounded dendritic branching from coarser octaves (never flips or zeroes)
      float2 k0 = (float2)(cos(base_ang), sin(base_ang));
      float  cross_val = k0.x * branch_dir.y - k0.y * branch_dir.x;
      float  bend = branch_strength * 0.35f * tanh(cross_val);
      float  ang = base_ang + bend;
      float2 k_dir = (float2)(cos(ang), sin(ang));

      float phase = dot(pp, k_dir) * two_pi;

      // zero-mean asymmetric gully profile: deeper incised troughs, softer crests
      float shaped = 0.74f * (cos(phase) - 0.35f * cos(2.f * phase));
      float dshaped = 0.74f * (-sin(phase) + 0.7f * sin(2.f * phase));

      va.x += shaped * w;
      va.yz += (dshaped * k_dir) * w;
    }

  return (wt > 1e-6f) ? (va / wt) : (float3)(0.f, 0.f, 0.f);
}

// --- Kernels

// Pass 1 (standalone): evaluate Gabor fBm base heightmap once per pixel
void kernel gavoronoise_base(global float       *base_out,
                             global const float *angle,
                             global const float *noise_x,
                             global const float *noise_y,
                             const int           nx,
                             const int           ny,
                             const float         kx,
                             const float         ky,
                             const uint          seed,
                             const float         angle_spread_ratio,
                             const int           has_noise_x,
                             const int           has_noise_y,
                             const float4        bbox)
{
  int2 g = {get_global_id(0), get_global_id(1)};
  if (g.x >= nx || g.y >= ny) return;

  int index = linear_index(g.x, g.y, nx);

  float dx = has_noise_x > 0 ? noise_x[index] : 0.f;
  float dy = has_noise_y > 0 ? noise_y[index] : 0.f;

  float2 uv = ((float2)((float)g.x + 0.5f, (float)g.y + 0.5f)) /
              (float2)((float)nx, (float)ny);
  float2 pos = g_to_xy(g, nx, ny, kx, ky, dx, dy, bbox);

  float  bbox_w = max(fabs(bbox.y - bbox.x), 1e-4f);
  float  bbox_h = max(fabs(bbox.w - bbox.z), 1e-4f);
  float2 base_scale = (float2)(bbox_w * max(kx, 1e-4f),
                               bbox_h * max(ky, 1e-4f));

  base_out[index] = gabor_wave_scalar_fbm_field(pos,
                                                uv,
                                                base_scale,
                                                angle,
                                                nx,
                                                ny,
                                                angle_spread_ratio,
                                                8,
                                                1.f,
                                                0.5f,
                                                2.f,
                                                seed);
}

// Pass 2: compute smooth macro-scale gradient (gx, gy) from base heightmap
void kernel gavoronoise_grad(global const float *base_in,
                             global float       *gx_out,
                             global float       *gy_out,
                             const int           nx,
                             const int           ny,
                             const float         kx,
                             const float         ky)
{
  int i = get_global_id(0);
  int j = get_global_id(1);
  if (i >= nx || j >= ny) return;

  int r = max(1, max(nx, ny) / 128);

  int im = max(i - r, 0);
  int ip = min(i + r, nx - 1);
  int jm = max(j - r, 0);
  int jp = min(j + r, ny - 1);

  // 3x3 Sobel at stride r for smooth macro slope estimation
  float z_mm = base_in[linear_index(im, jm, nx)];
  float z_0m = base_in[linear_index(i, jm, nx)];
  float z_pm = base_in[linear_index(ip, jm, nx)];

  float z_m0 = base_in[linear_index(im, j, nx)];
  float z_p0 = base_in[linear_index(ip, j, nx)];

  float z_mp = base_in[linear_index(im, jp, nx)];
  float z_0p = base_in[linear_index(i, jp, nx)];
  float z_pp = base_in[linear_index(ip, jp, nx)];

  float dx_uv = (float)(ip - im) / (float)nx;
  float dy_uv = (float)(jp - jm) / (float)ny;

  float gx_raw = 0.25f * ((z_pm + 2.f * z_p0 + z_pp) -
                          (z_mm + 2.f * z_m0 + z_mp));
  float gy_raw = 0.25f * ((z_mp + 2.f * z_0p + z_pp) -
                          (z_mm + 2.f * z_0m + z_pm));

  float gx = (dx_uv > 1e-6f) ? (gx_raw / (dx_uv * max(kx, 1e-4f))) : 0.f;
  float gy = (dy_uv > 1e-6f) ? (gy_raw / (dy_uv * max(ky, 1e-4f))) : 0.f;

  int index = linear_index(i, j, nx);
  gx_out[index] = gx;
  gy_out[index] = gy;
}

// Pass 3: multi-octave cell-centered Gabor erosion over base + precomputed grad
void kernel gavoronoise_erode(global const float *base_in,
                              global const float *gx_in,
                              global const float *gy_in,
                              global float       *output,
                              global const float *ctrl_param,
                              global const float *noise_x,
                              global const float *noise_y,
                              const int           nx,
                              const int           ny,
                              const float         kx,
                              const float         ky,
                              const uint          seed,
                              const float         amplitude,
                              const float2        kw_multiplier,
                              const float         slope_strength,
                              const float         branch_strength,
                              const float         z_cut_min,
                              const float         z_cut_max,
                              const int           octaves,
                              const float         persistence,
                              const float         lacunarity,
                              const int           has_ctrl_param,
                              const int           has_noise_x,
                              const int           has_noise_y,
                              const float4        bbox)
{
  int2 g = {get_global_id(0), get_global_id(1)};
  if (g.x >= nx || g.y >= ny) return;

  int index = linear_index(g.x, g.y, nx);

  float ct = has_ctrl_param > 0 ? ctrl_param[index] : 1.f;
  float dx = has_noise_x > 0 ? noise_x[index] : 0.f;
  float dy = has_noise_y > 0 ? noise_y[index] : 0.f;

  float2 uv = ((float2)((float)g.x + 0.5f, (float)g.y + 0.5f)) /
              (float2)((float)nx, (float)ny);
  float2 pos = g_to_xy(g, nx, ny, kx, ky, dx, dy, bbox);

  float base = base_in[index];
  float slope_p = hypot(gx_in[index], gy_in[index]);

  // smooth slope & elevation masks with a subtle flat-area detail floor
  float slope_factor = smoothstep3_gl(slope_p * max(slope_strength, 0.f),
                                      0.05f,
                                      0.8f);

  float z_min = z_cut_min;
  float z_max = max(z_cut_min + 1e-4f, z_cut_max);
  float elev_mask = smoothstep3_gl(base * 0.5f + 0.5f, z_min, z_max);

  float a = 0.6f * mix(0.25f, 1.f, elev_mask) * mix(0.35f, 1.f, slope_factor);
  a *= ct;

  float bbox_w = max(fabs(bbox.y - bbox.x), 1e-4f);
  float bbox_h = max(fabs(bbox.w - bbox.z), 1e-4f);
  float2 base_scale = (float2)(bbox_w * max(kx, 1e-4f) *
                                   max(kw_multiplier.x, 1e-4f),
                               bbox_h * max(ky, 1e-4f) *
                                   max(kw_multiplier.y, 1e-4f));

  float  h_acc = 0.f;
  float2 dir_acc = (float2)(0.f, 0.f);
  float  f = 1.f;

  const float2 oct_shift = (float2)(17.3f, 29.7f);

  for (int i = 0; i < octaves; i++)
  {
    float2 branch_dir = (float2)(dir_acc.y, -dir_acc.x);
    uint   oct_seed = seed + (uint)i * 747796405u;
    float2 oct_pos = pos * kw_multiplier * f + oct_shift * (float)i;
    float2 inv_scale_uv = (float2)(1.f, 1.f) / (base_scale * f);

    float3 e = gavoronoise_eroder(oct_pos,
                                  uv,
                                  inv_scale_uv,
                                  gx_in,
                                  gy_in,
                                  nx,
                                  ny,
                                  slope_strength,
                                  branch_strength,
                                  branch_dir,
                                  oct_seed);

    h_acc += a * e.x;

    // bounded derivative feedback decoupled from output amplitude
    float2 d_scaled = e.yz * a;
    float  d_len = length(d_scaled);
    if (d_len > 1.f) d_scaled /= d_len;
    dir_acc += d_scaled * 0.35f;

    a *= persistence;
    f *= lacunarity;
  }

  output[index] = base + h_acc * amplitude;
}
)""
