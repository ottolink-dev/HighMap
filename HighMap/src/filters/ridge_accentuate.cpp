/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/interpolate/interpolate2d.hpp"
#include "highmap/multiscale/pyramid.hpp"
#include "highmap/operator.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

#include <bit>

namespace hmap
{

namespace
{

void compute_multiscale_strengths(const std::vector<glm::ivec2> &shapes,
                                  float                          strength,
                                  int                            ir,
                                  std::vector<float>            &out_strengths)
{
  const int   n_levels = static_cast<int>(shapes.size());
  const float base_dim = static_cast<float>(std::max(shapes[0].x, shapes[0].y));

  out_strengths.assign(n_levels, 0.f);

  float raw_sum = 0.f;

  for (int l = 0; l < n_levels; ++l)
  {
    const float lvl_dim = static_cast<float>(
        std::max(shapes[l].x, shapes[l].y));
    const float scale = base_dim / lvl_dim;

    float cutoff_w = 1.f;
    if (ir > 0)
    {
      const float cutoff = static_cast<float>(ir) + 1.f;
      cutoff_w = std::clamp((2.f * scale - cutoff) / scale, 0.f, 1.f);
    }

    // weight by pixel scale so every active octave pinches by the same
    // proportion of its own feature width while summing to `strength`
    const float raw = scale * cutoff_w;
    out_strengths[l] = raw;
    raw_sum += raw;
  }

  // if ir exceeds the coarsest available scale, fall back to the coarsest level
  if (raw_sum <= 0.f)
  {
    out_strengths[n_levels - 1] = strength;
    return;
  }

  const float norm = strength / raw_sum;
  for (float &s : out_strengths)
    s *= norm;
}

void compute_ridge_pinch_schedule(float  domain_scale_x,
                                  float  domain_scale_y,
                                  float  strength,
                                  int   &out_pairs,
                                  float &out_step_px)
{
  constexpr float max_step_px = 0.65f;
  constexpr int   max_pairs = 128;

  const float total_disp_px = strength *
                              std::max(domain_scale_x, domain_scale_y);
  out_pairs = std::clamp(
      static_cast<int>(std::ceil(total_disp_px / (2.f * max_step_px))),
      1,
      max_pairs);
  out_step_px = std::min(max_step_px,
                         total_disp_px / static_cast<float>(2 * out_pairs));
}

glm::vec2 get_domain_scales(int nx, int ny, const UvTile &region)
{
  const float local_sx = static_cast<float>(nx - 1);
  const float local_sy = static_cast<float>(ny - 1);

  if (!region.is_valid() || region.global_shape.x <= 1 ||
      region.global_shape.y <= 1 || region.shape.x <= 1 || region.shape.y <= 1)
    return {local_sx, local_sy};

  const float ratio_x = local_sx / static_cast<float>(region.shape.x - 1);
  const float ratio_y = local_sy / static_cast<float>(region.shape.y - 1);

  return {static_cast<float>(region.global_shape.x - 1) * ratio_x,
          static_cast<float>(region.global_shape.y - 1) * ratio_y};
}

// bit-level finiteness check that remains valid under -ffast-math
bool is_finite_float(float val) noexcept
{
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(val);
  return (bits & 0x7F800000u) != 0x7F800000u;
}

template <typename LevelFn>
void ridge_accentuate_multiscale(Array        &array,
                                 float         strength,
                                 int           ir,
                                 bool          reverse,
                                 const UvTile &region,
                                 LevelFn       level_fn)
{
  if (!validate_non_empty(array)) return;
  if (!is_finite_float(strength)) return;

  if (strength < 0.f)
  {
    strength = -strength;
    reverse = !reverse;
  }

  if (strength == 0.f) return;

  const int nx = array.shape.x;
  const int ny = array.shape.y;

  if (nx < 3 || ny < 3) return;

  ir = std::max(0, ir);

  // --- Build halving pyramid ladder and per-level strength budgets

  const int max_dim = std::max(nx, ny);
  const int coarsest_dim = (ir > 0) ? std::clamp(max_dim / ir, 16, 32) : 32;

  const std::vector<glm::ivec2> shapes = halving_shapes(array.shape,
                                                        coarsest_dim,
                                                        coarsest_dim + 2);
  const int                     n_levels = static_cast<int>(shapes.size());

  std::vector<float> level_strengths;
  compute_multiscale_strengths(shapes, strength, ir, level_strengths);

  const bool           use_threads = should_parallelize(array.size());
  const std::ptrdiff_t n_cells = static_cast<std::ptrdiff_t>(
      array.vector.size());

  // --- Coarse-to-fine detail-preserving delta cascade

  for (int l = n_levels - 1; l >= 0; --l)
  {
    if (level_strengths[l] <= 0.f) continue;

    if (l == 0)
    {
      level_fn(array, level_strengths[0], reverse, region);
    }
    else
    {
      Array z_coarse = downsample_mean_2x2(array);
      for (int k = 2; k <= l; ++k)
        z_coarse = downsample_mean_2x2(z_coarse);

      Array z_before = z_coarse;
      level_fn(z_coarse, level_strengths[l], reverse, region);

      Array delta = z_coarse - z_before;
      Array delta_full = upsample_to_shapes(delta, shapes, l, 0);

      float       *dst = array.vector.data();
      const float *src = delta_full.vector.data();

#pragma omp parallel for schedule(static) if (use_threads)
      for (std::ptrdiff_t k = 0; k < n_cells; ++k)
      {
        const float d = reverse ? std::max(0.f, src[k]) : std::min(0.f, src[k]);
        dst[k] += d;
      }
    }
  }
}

void ridge_pinch_step(const Array &z_in,
                      Array       &z_out,
                      float        scale_x,
                      float        scale_y,
                      float        step_px,
                      bool         reverse)
{
  const int nx = z_in.shape.x;
  const int ny = z_in.shape.y;

  const float max_i = static_cast<float>(nx - 1);
  const float max_j = static_cast<float>(ny - 1);
  const float dir_sign = reverse ? 1.f : -1.f;
  const float max_disp = std::min(0.75f, step_px);
  const bool  use_threads = should_parallelize(z_in.size());

  // preserve borders
  for (int i = 0; i < nx; ++i)
  {
    z_out(i, 0) = z_in(i, 0);
    z_out(i, ny - 1) = z_in(i, ny - 1);
  }

  for (int j = 1; j < ny - 1; ++j)
  {
    z_out(0, j) = z_in(0, j);
    z_out(nx - 1, j) = z_in(nx - 1, j);
  }

  // interior inward normal pinching
#pragma omp parallel for schedule(static) if (use_threads)
  for (int j = 1; j < ny - 1; ++j)
  {
    for (int i = 1; i < nx - 1; ++i)
    {
      const float z_c = z_in(i, j);

      const float z_xm = z_in(i - 1, j);
      const float z_xp = z_in(i + 1, j);
      const float z_ym = z_in(i, j - 1);
      const float z_yp = z_in(i, j + 1);

      const float z_mm = z_in(i - 1, j - 1);
      const float z_pp = z_in(i + 1, j + 1);
      const float z_pm = z_in(i + 1, j - 1);
      const float z_mp = z_in(i - 1, j + 1);

      // float32 rounding tolerance so 1-ULP noise along flat axes never
      // falsely triggers spine/thalweg pinning or planar-slope curvature
      const float eps = 1e-6f * (std::abs(z_c) + 1e-6f);

      // preserve peaks and descending 1D ridge spines (or valley thalwegs)
      if (!reverse)
      {
        if ((z_c - z_xm > eps && z_c - z_xp > eps) ||
            (z_c - z_ym > eps && z_c - z_yp > eps) ||
            (z_c - z_mm > eps && z_c - z_pp > eps) ||
            (z_c - z_pm > eps && z_c - z_mp > eps))
        {
          z_out(i, j) = z_c;
          continue;
        }
      }
      else
      {
        if ((z_xm - z_c > eps && z_xp - z_c > eps) ||
            (z_ym - z_c > eps && z_yp - z_c > eps) ||
            (z_mm - z_c > eps && z_pp - z_c > eps) ||
            (z_pm - z_c > eps && z_mp - z_c > eps))
        {
          z_out(i, j) = z_c;
          continue;
        }
      }

      const float z_xx = z_xp - 2.f * z_c + z_xm;
      const float z_yy = z_yp - 2.f * z_c + z_ym;
      const float z_xy = 0.25f * (z_pp - z_pm - z_mp + z_mm);

      // sharpen convex ridges only (or concave valleys when reversed)
      const float lap = z_xx + z_yy;
      const float signed_lap = reverse ? -lap : lap;

      if (signed_lap >= -eps)
      {
        z_out(i, j) = z_c;
        continue;
      }

      // horizontal surface normal in domain units
      const float gx = 0.5f * (z_xp - z_xm) * scale_x;
      const float gy = 0.5f * (z_yp - z_ym) * scale_y;
      const float g2 = gx * gx + gy * gy;

      if (g2 < 1e-12f)
      {
        z_out(i, j) = z_c;
        continue;
      }

      const float inv_n = 1.f / std::sqrt(g2 + 1.f);
      const float dir_x = dir_sign * gx * inv_n;
      const float dir_y = dir_sign * gy * inv_n;

      const float hess_scale = std::abs(z_xx) + std::abs(z_yy) +
                               2.f * std::abs(z_xy) + 1e-7f;
      const float phi = std::clamp((-signed_lap) / hess_scale, 0.f, 1.f);
      const float disp = max_disp * phi;

      const float sx = std::clamp(static_cast<float>(i) + disp * dir_x,
                                  0.f,
                                  max_i);
      const float sy = std::clamp(static_cast<float>(j) + disp * dir_y,
                                  0.f,
                                  max_j);

      const int   si = std::min(static_cast<int>(sx), nx - 2);
      const int   sj = std::min(static_cast<int>(sy), ny - 2);
      const float u = sx - static_cast<float>(si);
      const float v = sy - static_cast<float>(sj);

      const float z_sampled = bilinear_interp(z_in(si, sj),
                                              z_in(si + 1, sj),
                                              z_in(si, sj + 1),
                                              z_in(si + 1, sj + 1),
                                              u,
                                              v);

      z_out(i, j) = reverse ? std::max(z_c, z_sampled)
                            : std::min(z_c, z_sampled);
    }
  }
}

void ridge_pinch_level_cpu(Array        &array,
                           float         strength,
                           bool          reverse,
                           const UvTile &region)
{
  const int nx = array.shape.x;
  const int ny = array.shape.y;

  if (nx < 3 || ny < 3 || strength <= 0.f) return;

  const glm::vec2 scales = get_domain_scales(nx, ny, region);

  int   pairs = 0;
  float step_px = 0.f;
  compute_ridge_pinch_schedule(scales.x, scales.y, strength, pairs, step_px);

  Array z_tmp(array.shape);

  for (int p = 0; p < pairs; ++p)
  {
    ridge_pinch_step(array, z_tmp, scales.x, scales.y, step_px, reverse);
    ridge_pinch_step(z_tmp, array, scales.x, scales.y, step_px, reverse);
  }
}

void ridge_pinch_level_gpu(Array        &array,
                           float         strength,
                           bool          reverse,
                           const UvTile &region)
{
  const int nx = array.shape.x;
  const int ny = array.shape.y;

  if (nx < 3 || ny < 3 || strength <= 0.f) return;

  const glm::vec2 scales = get_domain_scales(nx, ny, region);

  int   pairs = 0;
  float step_px = 0.f;
  compute_ridge_pinch_schedule(scales.x, scales.y, strength, pairs, step_px);

  std::vector<float> z_tmp(array.vector.size());

  auto run_ab = clwrapper::Run("ridge_accentuate");
  auto run_ba = clwrapper::Run("ridge_accentuate", run_ab.get_queue());

  const int rev_flag = reverse ? 1 : 0;

  run_ab.bind_buffer<float>("z_in", array.vector);
  run_ab.bind_buffer<float>("z_out", z_tmp);
  run_ab.bind_arguments(nx, ny, scales.x, scales.y, step_px, rev_flag);

  run_ba.bind_buffer("z_in", run_ab.get_buffer("z_out"));
  run_ba.bind_buffer("z_out", run_ab.get_buffer("z_in"));
  run_ba.bind_arguments(nx, ny, scales.x, scales.y, step_px, rev_flag);

  run_ab.write_buffer("z_in");

  for (int p = 0; p < pairs; ++p)
  {
    run_ab.execute_async({nx, ny});
    run_ba.execute_async({nx, ny});
  }

  run_ab.read_buffer("z_in");
}

} // namespace

// --- CPU implementation

void ridge_accentuate(Array        &array,
                      float         strength,
                      int           ir,
                      bool          reverse,
                      const UvTile &region)
{
  ridge_accentuate_multiscale(array,
                              strength,
                              ir,
                              reverse,
                              region,
                              ridge_pinch_level_cpu);
}

void ridge_accentuate(Array        &array,
                      const Array  *p_mask,
                      float         strength,
                      int           ir,
                      bool          reverse,
                      const UvTile &region)
{
  if (!validate_non_empty(array)) return;
  if (p_mask && !validate_same_shape(array, *p_mask)) return;

  apply_with_mask(array,
                  p_mask,
                  [&](Array &a)
                  { ridge_accentuate(a, strength, ir, reverse, region); });
}

// --- GPU implementation

namespace gpu
{

void ridge_accentuate(Array        &array,
                      float         strength,
                      int           ir,
                      bool          reverse,
                      const UvTile &region)
{
  ridge_accentuate_multiscale(array,
                              strength,
                              ir,
                              reverse,
                              region,
                              ridge_pinch_level_gpu);
}

void ridge_accentuate(Array        &array,
                      const Array  *p_mask,
                      float         strength,
                      int           ir,
                      bool          reverse,
                      const UvTile &region)
{
  if (!validate_non_empty(array)) return;
  if (p_mask && !validate_same_shape(array, *p_mask)) return;

  apply_with_mask(array,
                  p_mask,
                  [&](Array &a)
                  { gpu::ridge_accentuate(a, strength, ir, reverse, region); });
}

} // namespace gpu

} // namespace hmap
