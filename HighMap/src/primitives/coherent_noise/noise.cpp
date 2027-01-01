/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/functions.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/operator.hpp"
#include "highmap/primitives/coherent_noise.hpp"

namespace hmap
{

namespace
{

template <typename EvalFn>
void fill_array_with_angle_bank(Array        &array,
                                const UvRect &uv_rect,
                                const Array  *p_ctrl_param,
                                const Array  *p_noise_x,
                                const Array  *p_noise_y,
                                float         angle,
                                const Array  &angle_map,
                                EvalFn      &&eval_fn)
{
  constexpr int   k_bins = 8;
  constexpr float k_step = 180.f / static_cast<float>(k_bins);
  constexpr float k_deg_to_rad = 3.14159265358979323846f / 180.f;
  constexpr float k_half_pi = 1.5707963267948966f;

  // precompute canonical bin directions
  float cos_bins[k_bins];
  float sin_bins[k_bins];

  for (int b = 0; b < k_bins; ++b)
  {
    float theta = static_cast<float>(b) * k_step * k_deg_to_rad;
    cos_bins[b] = std::cos(theta);
    sin_bins[b] = std::sin(theta);
  }

  glm::ivec2         shape = array.shape;
  std::vector<float> x, y;
  grid_xy_vector(x, y, shape, uv_rect, false);

  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      float xs = p_noise_x ? (x[i] + (*p_noise_x)(i, j)) : x[i];
      float ys = p_noise_y ? (y[j] + (*p_noise_y)(i, j)) : y[j];
      float ctrl = p_ctrl_param ? (*p_ctrl_param)(i, j) : 1.f;

      float eff_angle = angle + angle_map(i, j);
      float wrapped = std::fmod(eff_angle, 180.f);
      if (wrapped < 0.f) wrapped += 180.f;

      float pos = wrapped / k_step;
      int   b0 = static_cast<int>(std::floor(pos)) % k_bins;
      int   b1 = (b0 + 1) % k_bins;
      float t = pos - std::floor(pos);

      float w0 = std::cos(t * k_half_pi);
      float w1 = std::sin(t * k_half_pi);

      float v0 = eval_fn(xs, ys, ctrl, cos_bins[b0], sin_bins[b0]);

      if (w1 > 1e-6f)
      {
        float v1 = eval_fn(xs, ys, ctrl, cos_bins[b1], sin_bins[b1]);
        array(i, j) = w0 * v0 + w1 * v1;
      }
      else
      {
        array(i, j) = v0;
      }
    }
  }
}

} // namespace

Array noise(NoiseType     noise_type,
            glm::ivec2    shape,
            glm::vec2     kw,
            std::uint32_t seed,
            const Array  *p_noise_x,
            const Array  *p_noise_y,
            const UvRect &uv_rect,
            float         angle,
            float         stretch,
            const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        if (stretch == 1.f)
                        {
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       nullptr,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       base_fn);
                        }
                        else if (p_angle)
                        {
                          float inv_stretch = 1.f / std::max(stretch, 1e-6f);

                          auto eval_fn = [&](float x,
                                             float y,
                                             float ctrl,
                                             float dir_cos_a,
                                             float dir_sin_a) -> float
                          {
                            float xl = x * dir_cos_a + y * dir_sin_a;
                            float yl = -x * dir_sin_a + y * dir_cos_a;
                            xl *= inv_stretch;
                            float xs = xl * dir_cos_a - yl * dir_sin_a;
                            float ys = xl * dir_sin_a + yl * dir_cos_a;
                            return base_fn(xs, ys, ctrl);
                          };

                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     nullptr,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     eval_fn);
                        }
                        else
                        {
                          float theta = angle * 3.14159265358979323846f / 180.f;
                          float cos_a = std::cos(theta);
                          float sin_a = std::sin(theta);
                          float inv_stretch = 1.f / std::max(stretch, 1e-6f);

                          auto stretched_fn =
                              [&](float x, float y, float ctrl) -> float
                          {
                            float xl = x * cos_a + y * sin_a;
                            float yl = -x * sin_a + y * cos_a;
                            xl *= inv_stretch;
                            float xs = xl * cos_a - yl * sin_a;
                            float ys = xl * sin_a + yl * cos_a;
                            return base_fn(xs, ys, ctrl);
                          };

                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       nullptr,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       stretched_fn);
                        }
                      });
  return array;
}

Array noise_fbm(NoiseType     noise_type,
                glm::ivec2    shape,
                glm::vec2     kw,
                std::uint32_t seed,
                int           octaves,
                float         weight,
                float         persistence,
                float         lacunarity,
                const Array  *p_ctrl_param,
                const Array  *p_noise_x,
                const Array  *p_noise_y,
                const UvRect &uv_rect,
                float         angle,
                float         stretch,
                float         stretch_decay,
                const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmFunction f = hmap::FbmFunction(base_fn,
                                                                octaves,
                                                                weight,
                                                                persistence,
                                                                lacunarity);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

Array noise_iq(NoiseType     noise_type,
               glm::ivec2    shape,
               glm::vec2     kw,
               std::uint32_t seed,
               int           octaves,
               float         weight,
               float         persistence,
               float         lacunarity,
               float         gradient_scale,
               const Array  *p_ctrl_param,
               const Array  *p_noise_x,
               const Array  *p_noise_y,
               const UvRect &uv_rect,
               float         angle,
               float         stretch,
               float         stretch_decay,
               const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmIqFunction f = hmap::FbmIqFunction(
                            base_fn,
                            octaves,
                            weight,
                            persistence,
                            lacunarity,
                            gradient_scale);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

Array noise_jordan(NoiseType     noise_type,
                   glm::ivec2    shape,
                   glm::vec2     kw,
                   std::uint32_t seed,
                   int           octaves,
                   float         weight,
                   float         persistence,
                   float         lacunarity,
                   float         warp0,
                   float         damp0,
                   float         warp_scale,
                   float         damp_scale,
                   const Array  *p_ctrl_param,
                   const Array  *p_noise_x,
                   const Array  *p_noise_y,
                   const UvRect &uv_rect,
                   float         angle,
                   float         stretch,
                   float         stretch_decay,
                   const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmJordanFunction f = hmap::FbmJordanFunction(
                            base_fn,
                            octaves,
                            weight,
                            persistence,
                            lacunarity,
                            warp0,
                            damp0,
                            warp_scale,
                            damp_scale);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

Array noise_parberry(glm::ivec2    shape,
                     glm::vec2     kw,
                     std::uint32_t seed,
                     int           octaves,
                     float         weight,
                     float         persistence,
                     float         lacunarity,
                     float         mu,
                     const Array  *p_ctrl_param,
                     const Array  *p_noise_x,
                     const Array  *p_noise_y,
                     const UvRect &uv_rect,
                     float         angle,
                     float         stretch,
                     float         stretch_decay,
                     const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  std::unique_ptr<NoiseFunction> p = std::unique_ptr<NoiseFunction>(
      new ParberryFunction(kw, seed, mu));

  hmap::FbmFunction f = hmap::FbmFunction(ParberryFunction(kw, seed, mu),
                                          octaves,
                                          weight,
                                          persistence,
                                          lacunarity);
  f.set_stretch(angle, stretch, stretch_decay);

  if (p_angle && stretch != 1.f)
    fill_array_with_angle_bank(array,
                               uv_rect,
                               p_ctrl_param,
                               p_noise_x,
                               p_noise_y,
                               angle,
                               *p_angle,
                               f);
  else
    fill_array_using_xy_function(array,
                                 uv_rect,
                                 p_ctrl_param,
                                 p_noise_x,
                                 p_noise_y,
                                 nullptr,
                                 f);
  return array;
}

Array noise_pingpong(NoiseType     noise_type,
                     glm::ivec2    shape,
                     glm::vec2     kw,
                     std::uint32_t seed,
                     int           octaves,
                     float         weight,
                     float         persistence,
                     float         lacunarity,
                     const Array  *p_ctrl_param,
                     const Array  *p_noise_x,
                     const Array  *p_noise_y,
                     const UvRect &uv_rect,
                     float         angle,
                     float         stretch,
                     float         stretch_decay,
                     const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmPingpongFunction f = hmap::FbmPingpongFunction(
                            base_fn,
                            octaves,
                            weight,
                            persistence,
                            lacunarity);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

Array noise_ridged(NoiseType     noise_type,
                   glm::ivec2    shape,
                   glm::vec2     kw,
                   std::uint32_t seed,
                   int           octaves,
                   float         weight,
                   float         persistence,
                   float         lacunarity,
                   float         k_smoothing,
                   const Array  *p_ctrl_param,
                   const Array  *p_noise_x,
                   const Array  *p_noise_y,
                   const UvRect &uv_rect,
                   float         angle,
                   float         stretch,
                   float         stretch_decay,
                   const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmRidgedFunction f = hmap::FbmRidgedFunction(
                            base_fn,
                            octaves,
                            weight,
                            persistence,
                            lacunarity,
                            k_smoothing);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

Array noise_slope(NoiseType     noise_type,
                  glm::ivec2    shape,
                  glm::vec2     kw,
                  std::uint32_t seed,
                  int           octaves,
                  float         weight,
                  float         persistence,
                  float         lacunarity,
                  float         gradient_scale,
                  float         slope_power,
                  float         octave_blend,
                  float         bias_angle,
                  float         bias_strength,
                  const Array  *p_ctrl_param,
                  const Array  *p_noise_x,
                  const Array  *p_noise_y,
                  const UvRect &uv_rect,
                  float         angle,
                  float         stretch,
                  float         stretch_decay,
                  const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmSlopeFunction f = hmap::FbmSlopeFunction(
                            base_fn,
                            octaves,
                            weight,
                            persistence,
                            lacunarity,
                            gradient_scale,
                            slope_power,
                            octave_blend,
                            bias_angle,
                            bias_strength);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

Array noise_swiss(NoiseType     noise_type,
                  glm::ivec2    shape,
                  glm::vec2     kw,
                  std::uint32_t seed,
                  int           octaves,
                  float         weight,
                  float         persistence,
                  float         lacunarity,
                  float         warp_scale,
                  const Array  *p_ctrl_param,
                  const Array  *p_noise_x,
                  const Array  *p_noise_y,
                  const UvRect &uv_rect,
                  float         angle,
                  float         stretch,
                  float         stretch_decay,
                  const Array  *p_angle)
{
  if (!validate_shape(shape)) return Array();
  if (p_ctrl_param && !validate_same_shape(shape, *p_ctrl_param))
    return Array(shape);
  if (p_noise_x && !validate_same_shape(shape, *p_noise_x)) return Array(shape);
  if (p_noise_y && !validate_same_shape(shape, *p_noise_y)) return Array(shape);
  if (p_angle && !validate_same_shape(shape, *p_angle)) return Array(shape);

  Array array = Array(shape);

  with_noise_function(noise_type,
                      kw,
                      seed,
                      [&](const auto &base_fn)
                      {
                        hmap::FbmSwissFunction f = hmap::FbmSwissFunction(
                            base_fn,
                            octaves,
                            weight,
                            persistence,
                            lacunarity,
                            warp_scale);
                        f.set_stretch(angle, stretch, stretch_decay);

                        if (p_angle && stretch != 1.f)
                          fill_array_with_angle_bank(array,
                                                     uv_rect,
                                                     p_ctrl_param,
                                                     p_noise_x,
                                                     p_noise_y,
                                                     angle,
                                                     *p_angle,
                                                     f);
                        else
                          fill_array_using_xy_function(array,
                                                       uv_rect,
                                                       p_ctrl_param,
                                                       p_noise_x,
                                                       p_noise_y,
                                                       nullptr,
                                                       f);
                      });
  return array;
}

} // namespace hmap
