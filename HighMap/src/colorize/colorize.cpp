/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/array/execution.hpp"
#include "highmap/colorize.hpp"
#include "highmap/colormaps.hpp"
#include "highmap/filters.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/interpolate/interpolate1d.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/array.hpp"
#include "highmap/random.hpp"
#include "highmap/range.hpp"
#include "highmap/shadows.hpp"
#include "highmap/texture.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

#include "mixbox.h"

#include <format>

namespace hmap
{

void apply_hillshade(Texture     &color3,
                     const Array &array,
                     float        vmin,
                     float        vmax,
                     float        exponent)
{
  if (!validate_non_empty(array)) return;
  if (!validate_non_empty(color3)) return;
  if (!validate_same_shape(color3, array)) return;

  // compute and scale hillshading
  Array hs = Array(array.shape, 1.f);
  hs = hillshade(array, 180.f, 45.f, 10.f * array.ptp() / (float)array.shape.y);
  remap(hs, vmin, vmax);

  if (exponent != 1.f) hs = pow(hs, exponent);

  clamp(hs);

  // apply to image
  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
      for (int ch = 0; ch < 3 && ch < color3.num_channels(); ch++)
        color3(i, j, ch) *= hs(i, j);
}

void apply_hillshade(std::vector<uint8_t> &img,
                     const Array          &array,
                     float                 vmin,
                     float                 vmax,
                     float                 exponent,
                     bool                  is_img_rgba)
{
  if (!validate_non_empty(array)) return;
  size_t expected_size = (size_t)array.shape.x * (size_t)array.shape.y *
                         (is_img_rgba ? 4 : 3);
  if (img.size() < expected_size)
  {
    hmap::log::warn("Image buffer size ({}) is smaller than required size ({})",
                    img.size(),
                    expected_size);
    return;
  }

  // compute and scale hillshading
  Array hs = Array(array.shape, 1.f);
  hs = hillshade(array, 180.f, 45.f, 10.f * array.ptp() / (float)array.shape.y);
  remap(hs, vmin, vmax);

  if (exponent != 1.f) hs = pow(hs, exponent);

  clamp(hs);

  // apply to image
  int k = 0;

  if (is_img_rgba)
  {
    for (int j = array.shape.y - 1; j > -1; j--)
      for (int i = 0; i < array.shape.x; i++)
      {
        img[k] = (uint8_t)((float)img[k] * hs(i, j));
        img[k + 1] = (uint8_t)((float)img[k + 1] * hs(i, j));
        img[k + 2] = (uint8_t)((float)img[k + 2] * hs(i, j));
        // skip alpha channel
        k += 4;
      }
  }
  else
  {
    for (int j = array.shape.y - 1; j > -1; j--)
      for (int i = 0; i < array.shape.x; i++)
      {
        img[k] = (uint8_t)((float)img[k] * hs(i, j));
        img[k + 1] = (uint8_t)((float)img[k + 1] * hs(i, j));
        img[k + 2] = (uint8_t)((float)img[k + 2] * hs(i, j));
        k += 3;
      }
  }
}

Texture colorize(const Array &array,
                 float        vmin,
                 float        vmax,
                 int          cmap,
                 bool         hillshading,
                 bool         reverse,
                 const Array *p_noise)
{
  if (!validate_non_empty(array)) return Texture();
  if (p_noise && !validate_same_shape(array, *p_noise)) return Texture();

  // get the colormap and reverse if needed
  const auto colormap_colors = get_colormap_data(cmap);
  if (reverse) std::swap(vmin, vmax);

  // initialize color texture and normalization factors
  const int nc = static_cast<int>(colormap_colors.size());
  glm::vec2 normalization_factors = array.normalization_coeff(vmin, vmax);
  normalization_factors.x *= (nc - 1);
  normalization_factors.y *= (nc - 1);

  Texture color3(array.shape, 3);

  // lambda function to apply colormap
  auto apply_colormap = [&](float value) -> glm::vec3
  {
    if (!std::isfinite(value)) return colormap_colors.front();

    value = std::clamp(value, 0.f, static_cast<float>(nc - 1));

    int   q = static_cast<int>(value);
    float t = value - static_cast<float>(q);

    if (q < nc - 1)
      return (1.f - t) * colormap_colors[q] + t * colormap_colors[q + 1];

    return colormap_colors[q];
  };

  // process each pixel
  for (int j = 0; j < array.shape.y; ++j)
    for (int i = 0; i < array.shape.x; ++i)
    {
      float value = array(i, j);
      if (p_noise) value += (*p_noise)(i, j);

      float vnorm = normalization_factors.x * value + normalization_factors.y;

      float normalized_value = std::clamp(vnorm,
                                          0.f,
                                          static_cast<float>(nc - 1));

      glm::vec3 color = apply_colormap(normalized_value);

      // assign color values to the tensor
      color3(i, j, 0) = color.x;
      color3(i, j, 1) = color.y;
      color3(i, j, 2) = color.z;
    }

  // apply hillshading if required
  if (hillshading) apply_hillshade(color3, array);

  return color3;
}

Texture colorize(const Array                  &array,
                 float                         vmin,
                 float                         vmax,
                 const std::vector<float>     &positions,
                 const std::vector<glm::vec3> &colormap_colors,
                 bool                          reverse,
                 const Array                  *p_noise)
{
  if (!validate_non_empty(array)) return Texture();
  if (p_noise && !validate_same_shape(array, *p_noise)) return Texture();
  if (!validate_non_empty(positions, "Colormap positions")) return Texture();
  if (!validate_non_empty(colormap_colors, "Colormap colors")) return Texture();
  if (positions.size() != colormap_colors.size())
  {
    hmap::log::warn(
        "Colormap positions size ({}) does not match colors size ({})",
        positions.size(),
        colormap_colors.size());
    return Texture();
  }

  auto cpos = positions;
  auto colors = colormap_colors;

  if (reverse)
  {
    std::reverse(colors.begin(), colors.end());
    std::reverse(cpos.begin(), cpos.end());

    for (auto &p : cpos)
      p = 1.f - p;
  }

  std::vector<float> cc_r, cc_g, cc_b;
  for (const auto &col : colors)
  {
    cc_r.push_back(col[0]);
    cc_g.push_back(col[1]);
    cc_b.push_back(col[2]);
  }

  try
  {
    const Interpolator1D check(cpos, cc_r, hmap::InterpolationMethod1D::LINEAR);
  }
  catch (const std::exception &e)
  {
    hmap::log::error("colorize: {}", e.what());
    return Texture();
  }

  Texture out(array.shape, 3);

  // Interpolator1D owns a non-copyable gsl_interp_accel that is mutated on
  // lookup, so each thread must construct its own instances; the try/catch
  // above validates the colormap before entering the parallel region because
  // exceptions cannot leave an OpenMP region.
#pragma omp parallel
  {
    const Interpolator1D itp_r(cpos, cc_r, hmap::InterpolationMethod1D::LINEAR);
    const Interpolator1D itp_g(cpos, cc_g, hmap::InterpolationMethod1D::LINEAR);
    const Interpolator1D itp_b(cpos, cc_b, hmap::InterpolationMethod1D::LINEAR);

#pragma omp for schedule(static)
    for (int j = 0; j < array.shape.y; ++j)
    {
      for (int i = 0; i < array.shape.x; ++i)
      {
        float v = array(i, j) + (p_noise ? (*p_noise)(i, j) : 0.f);
        v = (v - vmin) / (vmax - vmin);
        v = std::clamp(v, 0.f, 1.f);

        out(i, j, 0) = itp_r(v);
        out(i, j, 1) = itp_g(v);
        out(i, j, 2) = itp_b(v);
      }
    }
  }

  return out;
}

Texture colorize_bivariate(const Array                  &a1,
                           const Array                  &a2,
                           const glm::vec2               range1,
                           const glm::vec2               range2,
                           const std::vector<float>     &positions1,
                           const std::vector<float>     &positions2,
                           const std::vector<glm::vec3> &colormap_colors1,
                           const std::vector<glm::vec3> &colormap_colors2,
                           MixMethod                     method,
                           bool                          reverse1,
                           bool                          reverse2,
                           const Array                  *p_noise1,
                           const Array                  *p_noise2)
{
  if (!validate_non_empty(a1) || !validate_same_shape(a1, a2)) return Texture();
  if (p_noise1 && !validate_same_shape(a1, *p_noise1)) return Texture();
  if (p_noise2 && !validate_same_shape(a1, *p_noise2)) return Texture();
  if (!validate_non_empty(positions1, "Colormap positions 1")) return Texture();
  if (!validate_non_empty(colormap_colors1, "Colormap colors 1"))
    return Texture();
  if (positions1.size() != colormap_colors1.size())
  {
    hmap::log::warn(
        "Colormap 1 positions size ({}) does not match colors size ({})",
        positions1.size(),
        colormap_colors1.size());
    return Texture();
  }
  if (!validate_non_empty(positions2, "Colormap positions 2")) return Texture();
  if (!validate_non_empty(colormap_colors2, "Colormap colors 2"))
    return Texture();
  if (positions2.size() != colormap_colors2.size())
  {
    hmap::log::warn(
        "Colormap 2 positions size ({}) does not match colors size ({})",
        positions2.size(),
        colormap_colors2.size());
    return Texture();
  }

  const glm::ivec2 shape = a1.shape;
  Texture          color3(shape, 3);

  // --- Colormap preparation

  auto prepare_colormap = [](const std::vector<float>     &positions,
                             const std::vector<glm::vec3> &colors,
                             bool                          reverse)
  {
    auto cpos = positions;
    auto colors_ = colors;

    if (reverse)
    {
      std::reverse(colors_.begin(), colors_.end());
      std::reverse(cpos.begin(), cpos.end());

      for (auto &p : cpos)
        p = 1.f - p;
    }

    return std::make_pair(std::move(cpos), std::move(colors_));
  };

  // --- Build color interpolator

  auto make_color_interpolator = [](const std::vector<float>     &positions,
                                    const std::vector<glm::vec3> &colors)
  {
    std::vector<float> r;
    std::vector<float> g;
    std::vector<float> b;

    r.reserve(colors.size());
    g.reserve(colors.size());
    b.reserve(colors.size());

    for (const auto &color : colors)
    {
      r.push_back(color[0]);
      g.push_back(color[1]);
      b.push_back(color[2]);
    }

    return std::array<Interpolator1D, 3>{
        Interpolator1D(positions, r, hmap::InterpolationMethod1D::LINEAR),
        Interpolator1D(positions, g, hmap::InterpolationMethod1D::LINEAR),
        Interpolator1D(positions, b, hmap::InterpolationMethod1D::LINEAR)};
  };

  auto [cpos1,
        colors1] = prepare_colormap(positions1, colormap_colors1, reverse1);

  auto [cpos2,
        colors2] = prepare_colormap(positions2, colormap_colors2, reverse2);

  auto citp1 = make_color_interpolator(cpos1, colors1);
  auto citp2 = make_color_interpolator(cpos2, colors2);

  // --- Color mixing

  auto mix_colors = [method](const glm::vec3 &color1, const glm::vec3 &color2)
  {
    switch (method)
    {
    case MixMethod::MM_SQRT_AVG:
    case MixMethod::MM_LINEAR: return 0.5f * (color1 + color2);

    case MixMethod::MM_MIXBOX:
    {
      glm::vec3 cmix;
      mixbox_lerp_float(color1.x,
                        color1.y,
                        color1.z,
                        color2.x,
                        color2.y,
                        color2.z,
                        0.5f,
                        &cmix.x,
                        &cmix.y,
                        &cmix.z);
      return cmix;
    }

    default: return color1;
    }
  };

  // --- Apply colormaps and mix

  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      float v1 = a1(i, j);
      float v2 = a2(i, j);

      if (p_noise1) v1 += (*p_noise1)(i, j);

      if (p_noise2) v2 += (*p_noise2)(i, j);

      v1 = (v1 - range1.x) / (range1.y - range1.x);
      v2 = (v2 - range2.x) / (range2.y - range2.x);

      v1 = std::clamp(v1, 0.f, 1.f);
      v2 = std::clamp(v2, 0.f, 1.f);

      const glm::vec3 color1{citp1[0](v1), citp1[1](v1), citp1[2](v1)};

      const glm::vec3 color2{citp2[0](v2), citp2[1](v2), citp2[2](v2)};

      const glm::vec3 color = mix_colors(color1, color2);

      color3(i, j, 0) = color[0];
      color3(i, j, 1) = color[1];
      color3(i, j, 2) = color[2];
    }
  }

  return color3;
}

Texture colorize_bivariate(const Array    &a1,
                           const Array    &a2,
                           const glm::vec2 range1,
                           const glm::vec2 range2,
                           const Texture  &colormap,
                           const Array    *p_noise1,
                           const Array    *p_noise2)
{
  if (!validate_non_empty(a1) || !validate_same_shape(a1, a2)) return Texture();
  if (p_noise1 && !validate_same_shape(a1, *p_noise1)) return Texture();
  if (p_noise2 && !validate_same_shape(a1, *p_noise2)) return Texture();
  if (colormap.is_empty())
  {
    hmap::log::warn("Colormap texture is empty");
    return Texture();
  }

  const glm::ivec2 shape = a1.shape;
  const int        n_channels = colormap.num_channels();
  Texture          out(shape, n_channels);

  const float denom1 = range1.y - range1.x;
  const float denom2 = range2.y - range2.x;

  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      float v1 = a1(i, j);
      float v2 = a2(i, j);

      if (p_noise1) v1 += (*p_noise1)(i, j);
      if (p_noise2) v2 += (*p_noise2)(i, j);

      v1 = (denom1 != 0.f) ? (v1 - range1.x) / denom1 : 0.f;
      v2 = (denom2 != 0.f) ? (v2 - range2.x) / denom2 : 0.f;

      v1 = std::clamp(v1, 0.f, 1.f);
      v2 = std::clamp(v2, 0.f, 1.f);

      for (int c = 0; c < n_channels; ++c)
      {
        out(i, j, c) = colormap.channels[c].get_value_bilinear(v1, v2);
      }
    }
  }

  return out;
}

Texture colorize_grayscale(const Array &array)
{
  if (!validate_non_empty(array)) return Texture();
  Texture color1 = Texture(array);
  color1.remap();
  return color1;
}

Texture colorize_histogram(const Array &array)
{
  if (!validate_non_empty(array)) return Texture();
  Texture color1 = Texture(array.shape, 1);

  // normalization factors
  float a = 0.f;
  float b = 0.f;
  float vmin = array.min();
  float vmax = array.max();

  if (vmin != vmax)
  {
    a = 1.f / (vmax - vmin) * (float)(array.shape.x - 1);
    b = -vmin / (vmax - vmin) * (float)(array.shape.x - 1);
  }

  // compute histogram
  std::vector<int> hist(array.shape.x);
  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
      hist[(int)(a * array(i, j) + b)] += 1;

  int hmax = 1;
  if (!hist.empty()) hmax = *std::max_element(hist.begin(), hist.end());

  for (auto &v : hist)
    v = (int)((float)v / (float)hmax * (float)(array.shape.y - 1));

  // create histogram image
  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
      if (j < hist[i]) color1(i, j, 0) = 1.f;

  return color1;
}

Texture colorize_lic(const Array  &u,
                     const Array  &v,
                     float         kernel_length,
                     float         step_size,
                     float         contrast,
                     int           cmap,
                     bool          reverse,
                     std::uint32_t seed,
                     const Array  *p_noise,
                     const Array  *p_color_field)
{
  if (!validate_non_empty(u) || !validate_same_shape(u, v)) return Texture();
  if (p_noise && !validate_same_shape(u, *p_noise)) return Texture();
  if (p_color_field && !validate_same_shape(u, *p_color_field))
    return Texture();

  const int nx = u.shape.x;
  const int ny = u.shape.y;
  const int n_cells = nx * ny;

  kernel_length = std::max(0.f, kernel_length);
  step_size = std::max(0.05f, step_size);
  contrast = std::clamp(contrast, 0.f, 1.f);

  // --- Prepare white noise source array

  Array noise(u.shape);

  if (p_noise)
  {
    noise = *p_noise;
    remap(noise, 0.f, 1.f);
  }
  else
  {
    for (int k = 0; k < n_cells; ++k)
    {
      noise.vector[k] = splitmix64_to_unit_float(seed, static_cast<size_t>(k));
    }
  }

  // --- Bilinear sampling helpers

  auto sample_bilinear = [&](const Array &arr, float x, float y) -> float
  {
    float cx = std::clamp(x, 0.f, static_cast<float>(nx - 1));
    float cy = std::clamp(y, 0.f, static_cast<float>(ny - 1));

    int x0 = static_cast<int>(cx);
    int y0 = static_cast<int>(cy);
    int x1 = std::min(x0 + 1, nx - 1);
    int y1 = std::min(y0 + 1, ny - 1);

    float fx = cx - static_cast<float>(x0);
    float fy = cy - static_cast<float>(y0);

    float v00 = arr(x0, y0);
    float v10 = arr(x1, y0);
    float v01 = arr(x0, y1);
    float v11 = arr(x1, y1);

    float v0 = v00 + fx * (v10 - v00);
    float v1 = v01 + fx * (v11 - v01);

    return v0 + fy * (v1 - v0);
  };

  auto sample_unit_dir = [&](float x, float y) -> glm::vec2
  {
    float vx = sample_bilinear(u, x, y);
    float vy = sample_bilinear(v, x, y);
    float mag = std::hypot(vx, vy);

    if (mag <= 1e-8f) return {0.f, 0.f};

    return {vx / mag, vy / mag};
  };

  // --- Integrate streamlines forward and backward (RK2 + Hann window)

  const int   n_steps = static_cast<int>(std::ceil(kernel_length / step_size));
  const float max_arc = std::max(step_size,
                                 static_cast<float>(n_steps) * step_size);
  const float pi = static_cast<float>(M_PI);

  Array lic(u.shape);
  Array speed(u.shape);

  // Interpolator1D owns a non-copyable gsl_interp_accel that is mutated on
  // lookup, so each thread must construct its own instances; the try/catch
  // above validates the colormap before entering the parallel region because
  // exceptions cannot leave an OpenMP region.
#pragma omp parallel for schedule(static)
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      float ux = u(i, j);
      float uy = v(i, j);
      speed(i, j) = std::hypot(ux, uy);

      float accum = noise(i, j);
      float weight_sum = 1.f;

      if (n_steps > 0 && speed(i, j) > 1e-8f)
      {
        for (int dir_idx = 0; dir_idx < 2; ++dir_idx)
        {
          float sign = (dir_idx == 0) ? 1.f : -1.f;
          float px = static_cast<float>(i);
          float py = static_cast<float>(j);

          for (int s = 1; s <= n_steps; ++s)
          {
            glm::vec2 d1 = sample_unit_dir(px, py);
            if (d1.x == 0.f && d1.y == 0.f) break;

            float mid_x = px + 0.5f * sign * step_size * d1.x;
            float mid_y = py + 0.5f * sign * step_size * d1.y;

            glm::vec2 d2 = sample_unit_dir(mid_x, mid_y);
            if (d2.x == 0.f && d2.y == 0.f) break;

            px += sign * step_size * d2.x;
            py += sign * step_size * d2.y;

            if (px < 0.f || px > static_cast<float>(nx - 1) || py < 0.f ||
                py > static_cast<float>(ny - 1))
            {
              break;
            }

            float arc = static_cast<float>(s) * step_size;
            float w = 0.5f * (1.f + std::cos(pi * arc / max_arc));

            accum += w * sample_bilinear(noise, px, py);
            weight_sum += w;
          }
        }
      }

      lic(i, j) = accum / weight_sum;
    }
  }

  // --- Normalize LIC streaks using mean/std for crisp uniform contrast

  if (n_steps > 0)
  {
    float mean_val = lic.mean();
    float var_sum = 0.f;

    for (float val : lic.vector)
    {
      float diff = val - mean_val;
      var_sum += diff * diff;
    }

    float std_val = std::sqrt(var_sum / static_cast<float>(n_cells));

    if (std_val > 1e-6f)
    {
      float inv_span = 1.f / (4.f * std_val);

      for (float &val : lic.vector)
      {
        val = std::clamp(0.5f + (val - mean_val) * inv_span, 0.f, 1.f);
      }
    }
    else
    {
      remap(lic, 0.f, 1.f);
    }
  }

  // --- Apply colormap to p_color_field (or speed)

  const Array &color_src = p_color_field ? *p_color_field : speed;

  if (cmap == Cmap::GRAY)
  {
    Array gray(u.shape);
    float s_min = color_src.min();
    float s_max = color_src.max();
    float s_span = s_max - s_min;

    for (int k = 0; k < n_cells; ++k)
    {
      float s_norm = (s_span > 1e-8f) ? (color_src.vector[k] - s_min) / s_span
                                      : 1.f;
      if (reverse) s_norm = 1.f - s_norm;

      float base_lum = 0.35f + 0.65f * s_norm;
      float streak = (1.f - contrast) + contrast * lic.vector[k];
      float lum = std::clamp(base_lum * streak, 0.f, 1.f);

      gray.vector[k] = lum;
    }

    return Texture(gray, gray, gray);
  }

  Texture out = colorize(color_src,
                         color_src.min(),
                         color_src.max(),
                         cmap,
                         false,
                         reverse);

  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      // Modulate RGB channels with LIC streaks while preserving hue highlights
      float l = lic(i, j);
      float shade = (1.f - contrast) + contrast * (0.25f + 0.95f * l);

      for (int c = 0; c < 3; ++c)
      {
        out(i, j, c) = std::clamp(out(i, j, c) * shade, 0.f, 1.f);
      }
    }
  }

  return out;
}

Texture colorize_slope_height_heatmap(const Array &array, int cmap)
{
  if (!validate_non_empty(array)) return Texture();
  Array dz = gradient_norm(array);

  // normalization factors / 1
  float a1 = 0.f;
  float b1 = 0.f;
  float vmin1 = array.min();
  float vmax1 = array.max();

  if (vmin1 != vmax1)
  {
    a1 = 1.f / (vmax1 - vmin1) * (float)(array.shape.x - 1);
    b1 = -vmin1 / (vmax1 - vmin1) * (float)(array.shape.x - 1);
  }

  // normalization factors / 2
  float a2 = 0.f;
  float b2 = 0.f;
  float vmin2 = dz.min();
  float vmax2 = dz.max();

  if (vmin2 != vmax2)
  {
    a2 = 1.f / (vmax2 - vmin2) * (float)(array.shape.y - 1);
    b2 = -vmin2 / (vmax2 - vmin2) * (float)(array.shape.y - 1);
  }

  // compute 2D histogram
  Array sum = Array(array.shape);

  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
    {
      int p = (int)(a1 * array(i, j) + b1);
      int q = (int)(a2 * dz(i, j) + b2);

      sum(p, q) += 1.f;
    }

  bool    hillshading = false;
  Texture col3 = colorize(sum, sum.min(), sum.max(), cmap, hillshading);

  return col3;
}

Texture colorize_vec2(const Array &array1, const Array &array2)
{
  if (!validate_non_empty(array1) || !validate_same_shape(array1, array2))
    return Texture();

  // create image
  Texture col3 = Texture(array1.shape, 3);

  // normalization factors / 1
  float a1 = 0.f;
  float b1 = 0.f;
  float vmin1 = array1.min();
  float vmax1 = array1.max();

  if (vmin1 != vmax1)
  {
    a1 = 1.f / (vmax1 - vmin1);
    b1 = -vmin1 / (vmax1 - vmin1);
  }

  // normalization factors / 2
  float a2 = 0.f;
  float b2 = 0.f;
  float vmin2 = array2.min();
  float vmax2 = array2.max();

  if (vmin2 != vmax2)
  {
    a2 = 1.f / (vmax2 - vmin2);
    b2 = -vmin2 / (vmax2 - vmin2);
  }

  for (int j = 0; j < array1.shape.y; j++)
    for (int i = 0; i < array1.shape.x; i++)
    {
      float u = a1 * array1(i, j) + b1;
      float v = a2 * array2(i, j) + b2;
      float w = u * v * (1.f - u) * (1.f - v);

      col3(i, j, 0) = u;
      col3(i, j, 1) = v;
      col3(i, j, 2) = w;
    }

  return col3;
}

Array luminance(const Texture &tex)
{
  if (!validate_non_empty(tex, 3)) return Array();
  return 0.299f * tex[0] + 0.587f * tex[1] + 0.114f * tex[2];
}

namespace
{

// colors c1 and c2 (channels 0 to 2) mixed with the ratio t, out may be c1
void mix_rgb(const float *c1,
             const float *c2,
             float        t,
             MixMethod    method,
             float       *out)
{
  if (method == MM_MIXBOX)
  {
    mixbox_lerp_float(c1[0],
                      c1[1],
                      c1[2],
                      c2[0],
                      c2[1],
                      c2[2],
                      t,
                      &out[0],
                      &out[1],
                      &out[2]);
    return;
  }

  for (int ch = 0; ch < 3; ++ch)
    out[ch] = method == MM_SQRT_AVG
                  ? std::sqrt((1.f - t) * c1[ch] * c1[ch] + t * c2[ch] * c2[ch])
                  : c1[ch] * (1.f - t) + c2[ch] * t;
}

// mix of two textures given by their channels (at least 3, of the shape of
// the mixing ratio t), the channels after the third one mixed linearly
Texture mix_masked_channels(const std::vector<const Array *> &tex1,
                            const std::vector<const Array *> &tex2,
                            const Array                      &t,
                            MixMethod                         method)
{
  const int            nch = (int)std::min(tex1.size(), tex2.size());
  const std::ptrdiff_t n = t.vector.size();
  Texture              out(t.shape, nch);

#pragma omp parallel for if (transform_use_threads(n))
  for (std::ptrdiff_t k = 0; k < n; ++k)
  {
    const float tk = t.vector[k];
    float       c1[3], c2[3], c[3];

    for (int ch = 0; ch < 3; ++ch)
    {
      c1[ch] = tex1[ch]->vector[k];
      c2[ch] = tex2[ch]->vector[k];
    }

    mix_rgb(c1, c2, tk, method, c);

    for (int ch = 0; ch < 3; ++ch)
      out[ch].vector[k] = c[ch];

    for (int ch = 3; ch < nch; ++ch)
      out[ch].vector[k] = tex1[ch]->vector[k] * (1.f - tk) +
                          tex2[ch]->vector[k] * tk;
  }

  return out;
}

} // namespace

Texture mix(const Texture &tex1, const Texture &tex2, MixMethod method)
{
  return mix(std::vector<const Texture *>{&tex1, &tex2}, method);
}

Texture mix(const Texture &tex1,
            const Texture &tex2,
            const Array   &mask,
            MixMethod      method,
            float          gain_factor)
{
  if (!validate_non_empty(tex1, 3)) return Texture();
  if (!validate_non_empty(tex2, 3)) return Texture();
  if (!validate_same_shape(tex1, tex2)) return Texture();
  if (!validate_non_empty(mask)) return Texture();
  if (!validate_same_shape(tex1, mask)) return Texture();

  Array t = mask;
  if (gain_factor != 1.f)
  {
    gain(t, gain_factor);
  }

  std::vector<const Array *> c1, c2;
  for (const Array &a : tex1.channels)
    c1.push_back(&a);
  for (const Array &a : tex2.channels)
    c2.push_back(&a);

  return mix_masked_channels(c1, c2, t, method);
}

Texture mix(const std::array<const Array *, 4> &tex1,
            const std::array<const Array *, 4> &tex2,
            const Array                        &mask,
            MixMethod                           method,
            float                               gain_factor)
{
  if (!validate_non_empty(mask)) return Texture();
  for (const auto *tex : {&tex1, &tex2})
    for (const Array *a : *tex)
      if (!a || !validate_same_shape(mask, *a)) return Texture();

  Array t = mask;
  if (gain_factor != 1.f)
  {
    gain(t, gain_factor);
  }

  return mix_masked_channels({tex1.begin(), tex1.end()},
                             {tex2.begin(), tex2.end()},
                             t,
                             method);
}

Texture mix(const std::vector<const Texture *> &texs, MixMethod method)
{
  if (!validate_non_empty(texs, "Texture list")) return Texture();

  std::vector<std::array<const Array *, 4>> channels;

  for (const auto *t : texs)
  {
    if (!t)
    {
      hmap::log::warn("Null texture pointer encountered in mix");
      return Texture();
    }
    if (!validate_non_empty(*t, 4) || !validate_channels(*t, 4))
    {
      return Texture();
    }
    channels.push_back({&(*t)[0], &(*t)[1], &(*t)[2], &(*t)[3]});
  }

  return mix(channels, method);
}

Texture mix(const std::vector<std::array<const Array *, 4>> &texs,
            MixMethod                                        method)
{
  if (!validate_non_empty(texs, "Texture list")) return Texture();
  for (const auto &tex : texs)
    for (const Array *a : tex)
      if (!a || !validate_non_empty(*a) ||
          !validate_same_shape(*texs.front()[0], *a))
        return Texture();

  // the first texture mixed with the second, the result with the third and
  // so on, cell by cell rather than with a new array for each operation
  const std::ptrdiff_t n = texs.front()[0]->vector.size();
  Texture              out(texs.front()[0]->shape, 4);

#pragma omp parallel for if (transform_use_threads(n))
  for (std::ptrdiff_t k = 0; k < n; ++k)
  {
    float c[4];
    for (int ch = 0; ch < 4; ++ch)
      c[ch] = texs.front()[ch]->vector[k];

    for (size_t r = 1; r < texs.size(); ++r)
    {
      float c2[4];
      for (int ch = 0; ch < 4; ++ch)
        c2[ch] = texs[r][ch]->vector[k];

      const float a1 = c[3];
      const float a2 = c2[3];

      mix_rgb(c, c2, a2 / (a2 + a1 * (1.f - a2)), method, c);
      c[3] = a1 + a2 * (1.f - a1);
    }

    for (int ch = 0; ch < 4; ++ch)
      out[ch].vector[k] = c[ch];
  }

  return out;
}

namespace
{

// mix_normal_map() on the channels of the base (3, or 4 with the alpha) and
// of the detail (3), checked to be of the same shape
Texture mix_normal_map_channels(const std::vector<const Array *> &base,
                                const std::vector<const Array *> &detail,
                                float                   detail_scaling,
                                NormalMapBlendingMethod blending_method)
{
  const glm::ivec2 shape = base[0]->shape;

  Texture out(shape, 4);
  // Copy alpha from base (or detail)
  if (base.size() == 4)
    out[3] = *base[3];
  else
    out[3] = Array(shape, 1.f);

  std::function<glm::vec3(glm::vec3 &, glm::vec3 &)> blending_fct;

  switch (blending_method)
  {
  case NormalMapBlendingMethod::NMAP_LINEAR:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2) { return n1 + n2; };
  }
  break;
  case NormalMapBlendingMethod::NMAP_DERIVATIVE:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      return glm::vec3(n1.x * n2.z + n2.x * n1.z,
                       n1.y * n2.z + n2.y * n1.z,
                       n1.z * n2.z);
    };
  }
  break;
  case NormalMapBlendingMethod::NMAP_UDN:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    { return glm::vec3(n1.x + n2.x, n1.y + n2.y, n1.z); };
  }
  break;
  case NormalMapBlendingMethod::NMAP_UNITY:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      glm::vec3 m0 = glm::vec3(n1.z, n1.x, -n1.x);
      glm::vec3 m1 = glm::vec3(n1.x, n1.z, -n1.y);
      glm::vec3 m2 = glm::vec3(n1.x, n1.y, n1.z);

      return glm::vec3(n2.x * m0.x + n2.y * m1.x + n2.z * m2.x,
                       n2.x * m0.y + n2.y * m1.y + n2.z * m2.y,
                       n2.x * m0.z + n2.y * m1.z + n2.z * m2.z);
    };
  }
  break;
  case NormalMapBlendingMethod::NMAP_WHITEOUT:
  default:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    { return glm::vec3(n1.x + n2.x, n1.y + n2.y, n1.z * n2.z); };
  }
  }

  // rows on several threads, the blending function being only read
#pragma omp parallel for if (!in_concurrent_tile_worker())
  for (int j = 0; j < shape.y; j++)
  {
    for (int i = 0; i < shape.x; i++)
    {
      glm::vec3 v111 = glm::vec3(1.f, 1.f, 1.f);
      glm::vec3 n1 = 2.f * glm::vec3((*base[0])(i, j),
                                     (*base[1])(i, j),
                                     (*base[2])(i, j)) -
                     v111;
      glm::vec3 n2 = 2.f * glm::vec3((*detail[0])(i, j),
                                     (*detail[1])(i, j),
                                     (*detail[2])(i, j)) -
                     v111;

      n2.x *= detail_scaling;
      n2.y *= detail_scaling;
      n2.z *= detail_scaling;

      glm::vec3 vn = blending_fct(n1, n2);
      vn = glm::normalize(vn);

      out(i, j, 0) = 0.5f * vn.x + 0.5f;
      out(i, j, 1) = 0.5f * vn.y + 0.5f;
      out(i, j, 2) = 0.5f * vn.z + 0.5f;
    }
  }

  return out;
}

} // namespace

Texture mix_normal_map(const Texture          &nmap_base,
                       const Texture          &nmap_detail,
                       float                   detail_scaling,
                       NormalMapBlendingMethod blending_method)
{
  if (!validate_non_empty(nmap_base, 3)) return Texture();
  if (!validate_non_empty(nmap_detail, 3)) return Texture();
  if (!validate_same_shape(nmap_base, nmap_detail)) return Texture();

  std::vector<const Array *> base, detail;
  for (int ch = 0; ch < std::min(nmap_base.num_channels(), 4); ++ch)
    base.push_back(&nmap_base[ch]);
  for (int ch = 0; ch < 3; ++ch)
    detail.push_back(&nmap_detail[ch]);

  return mix_normal_map_channels(base, detail, detail_scaling, blending_method);
}

Texture mix_normal_map(const std::vector<const Array *> &nmap_base,
                       const std::vector<const Array *> &nmap_detail,
                       float                             detail_scaling,
                       NormalMapBlendingMethod           blending_method)
{
  if (nmap_base.size() < 3 || nmap_detail.size() < 3) return Texture();
  for (const auto *channels : {&nmap_base, &nmap_detail})
    for (const Array *a : *channels)
      if (!a || !validate_non_empty(*a) ||
          !validate_same_shape(*nmap_base[0], *a))
        return Texture();

  return mix_normal_map_channels(
      {nmap_base.begin(),
       nmap_base.begin() + std::min<size_t>(nmap_base.size(), 4)},
      {nmap_detail.begin(), nmap_detail.begin() + 3},
      detail_scaling,
      blending_method);
}

} // namespace hmap
