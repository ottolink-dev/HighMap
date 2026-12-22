/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/functions.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/primitives/geo.hpp"
#include "highmap/range.hpp"

namespace hmap
{

Array volcano(glm::ivec2    shape,
              float         radius,
              float         rim_exp,
              float         slope_exp,
              float         crater_depth,
              float         crater_width,
              float         k_smoothing,
              std::uint32_t seed,
              float         theta_kw,
              float         noise_r_amp,
              float         noise_r_exp,
              int           octaves,
              float         breach_angle,
              float         breach_width,
              float         breach_depth,
              float         dome_height,
              float         dome_width,
              glm::vec2     crater_offset,
              const Array  *p_noise_z,
              glm::vec2     center,
              Array        *p_volcano_mask,
              const UvRect &uv_rect)
{
  if (!validate_shape(shape)) return Array();
  if (p_noise_z && !validate_same_shape(shape, *p_noise_z)) return Array(shape);

  Array z = Array(shape);

  if (p_volcano_mask) *p_volcano_mask = Array(shape);

  if (radius <= 0.f || rim_exp <= 0.f || slope_exp <= 0.f) return z;

  std::vector<float> gx, gy;
  grid_xy_vector(gx, gy, shape, uv_rect, false);

  const int safe_octaves = std::max(1, octaves);

  constexpr float fbm_weight = 0.7f;
  constexpr float fbm_persistence = 0.5f;
  constexpr float fbm_lacunarity = 2.f;

  // 1D periodic FBM simplex noise evaluated on a radius-varied circle
  const FbmFunction fbm_theta(
      Simplex2Function(glm::vec2(theta_kw, theta_kw), seed),
      safe_octaves,
      fbm_weight,
      fbm_persistence,
      fbm_lacunarity);

  const float inv_2s2 = (crater_width > 0.f)
                            ? 1.f / (2.f * crater_width * crater_width)
                            : 0.f;
  const float inv_2dome2 = (dome_width > 0.f)
                               ? 1.f / (2.f * dome_width * dome_width)
                               : 0.f;
  const float breach_angle_rad = breach_angle / 180.f *
                                 static_cast<float>(M_PI);
  const float inv_2breach2 = (breach_width > 0.f)
                                 ? 1.f / (2.f * breach_width * breach_width)
                                 : 0.f;

  for (int j = 0; j < z.shape.y; j++)
  {
    const float dy = gy[j] - center.y;
    const float dy_c = dy - crater_offset.y;

    for (int i = 0; i < z.shape.x; i++)
    {
      const float dx = gx[i] - center.x;
      const float dx_c = dx - crater_offset.x;
      const float r = std::hypot(dx, dy);
      const float r_c = std::hypot(dx_c, dy_c);
      const float r_ratio = std::min(r / radius, 1.f);
      const float theta = std::atan2(dy, dx);
      const float cos_t = std::cos(theta);
      const float sin_t = std::sin(theta);

      float r_ref = radius;

      if (noise_r_amp != 0.f)
      {
        const float r_circle = 1.f + 0.25f * r_ratio;
        const float n = fbm_theta(r_circle * cos_t, r_circle * sin_t, 0.f);
        const float n_amp = noise_r_amp * std::pow(r_ratio, noise_r_exp);
        r_ref = radius * std::max(0.1f, 1.f + n_amp * n);
      }

      const float x = r / r_ref;

      // only evaluate volcano profile inside the noised radius
      if (x >= 1.f)
      {
        z(i, j) = 0.f;
        continue;
      }

      // outer cone term: (1 - x^rim_exp)^slope_exp
      float z_val = std::pow(1.f - std::pow(x, rim_exp), slope_exp);
      bool  in_inner_cone = false;

      if (p_volcano_mask) (*p_volcano_mask)(i, j) = 1.f;

      // inner cone depression: smooth min with
      // 1 - crater_depth * exp(-x_crater^2 / (2 * crater_width^2))
      if (crater_depth != 0.f && crater_width > 0.f)
      {
        const float x_c = r_c / r_ref;
        const float z_inner = 1.f -
                              crater_depth * std::exp(-x_c * x_c * inv_2s2);
        in_inner_cone = (z_inner < z_val);
        z_val = (k_smoothing > 0.f)
                    ? minimum_smooth(z_val, z_inner, k_smoothing)
                    : std::min(z_val, z_inner);
      }

      // optional central resurgent dome
      if (dome_height != 0.f && dome_width > 0.f)
      {
        const float x_c = r_c / r_ref;
        z_val += dome_height * std::exp(-x_c * x_c * inv_2dome2);
      }

      // optional directional crater breach (horseshoe rim)
      if (breach_depth != 0.f && breach_width > 0.f)
      {
        float       d_theta = std::remainder(theta - breach_angle_rad,
                                       2.f * static_cast<float>(M_PI));
        const float angular = std::exp(-d_theta * d_theta * inv_2breach2);
        const float radial = std::sin(static_cast<float>(M_PI) *
                                      std::min(x * 1.25f, 1.f));
        z_val -= breach_depth * angular * radial;
        z_val = std::max(0.f, z_val);
      }

      if (p_noise_z) z_val *= 1.f - (*p_noise_z)(i, j);

      if (p_volcano_mask && in_inner_cone) (*p_volcano_mask)(i, j) = 0.5f;

      z(i, j) = std::max(0.f, z_val);
    }
  }

  return z;
}

} // namespace hmap
