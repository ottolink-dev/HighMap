/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/core.hpp"
#include "highmap/math/distance_functions.hpp"
#include "highmap/operator.hpp"
#include "highmap/transform.hpp"

namespace hmap
{

void extrapolate_borders(Array &array, int nbuffer, float sigma, float vmin)
{
  if (!validate_non_empty(array)) return;
  if (nbuffer < 0) return;

  const int ni = array.shape.x;
  const int nj = array.shape.y;

  if (ni < nbuffer + 2 || nj < nbuffer + 2) return;

  if (sigma == 0.f)
  {
    for (int j = 0; j < nj; j++)
      for (int k = nbuffer - 1; k > -1; k--)
      {
        array(k, j) = std::max(vmin, 2.f * array(k + 1, j) - array(k + 2, j));
        array(ni - 1 - k,
              j) = std::max(vmin,
                            2.f * array(ni - 2 - k, j) - array(ni - 3 - k, j));
      }

    for (int i = 0; i < ni; i++)
      for (int k = nbuffer - 1; k > -1; k--)
      {
        array(i, k) = std::max(vmin, 2.f * array(i, k + 1) - array(i, k + 2));
        array(i, nj - 1 - k) = std::max(vmin,
                                        2.f * array(i, nj - 2 - k) -
                                            array(i, nj - 3 - k));
      }
  }
  else
  {
    for (int j = 0; j < nj; j++)
    {
      float vref1 = array(nbuffer, j);
      float vref2 = array(ni - 1 - nbuffer, j);

      for (int k = nbuffer - 1; k > -1; k--)
      {
        array(k, j) = std::max(vmin, 2.f * array(k + 1, j) - array(k + 2, j));
        array(ni - 1 - k,
              j) = std::max(vmin,
                            2.f * array(ni - 2 - k, j) - array(ni - 3 - k, j));

        array(k, j) = std::max(vmin, lerp(array(k, j), vref1, sigma));
        array(ni - 1 - k,
              j) = std::max(vmin, lerp(array(ni - 1 - k, j), vref2, sigma));
      }
    }

    for (int i = 0; i < ni; i++)
    {
      float vref1 = array(i, nbuffer);
      float vref2 = array(i, nj - 1 - nbuffer);

      for (int k = nbuffer - 1; k > -1; k--)
      {
        array(i, k) = std::max(vmin, 2.f * array(i, k + 1) - array(i, k + 2));
        array(i, nj - 1 - k) = std::max(vmin,
                                        2.f * array(i, nj - 2 - k) -
                                            array(i, nj - 3 - k));

        array(i, k) = std::max(vmin, lerp(array(i, k), vref1, sigma));
        array(i,
              nj - 1 - k) = std::max(vmin,
                                     lerp(array(i, nj - 1 - k), vref2, sigma));
      }
    }
  }
}

void falloff(Array           &array,
             float            strength,
             DistanceFunction dist_fct,
             const Array     *p_noise,
             const UvRect    &uv_rect)
{
  if (!validate_non_empty(array)) return;
  if (p_noise && !validate_same_shape(array, *p_noise)) return;

  glm::vec2 shift = {uv_rect.u_min, uv_rect.v_min};
  glm::vec2 scale = {uv_rect.u_max - uv_rect.u_min,
                     uv_rect.v_max - uv_rect.v_min};

  std::vector<float> x = linspace(shift.x - 0.5f,
                                  shift.x - 0.5f + scale.x,
                                  array.shape.x,
                                  false);
  std::vector<float> y = linspace(shift.y - 0.5f,
                                  shift.y - 0.5f + scale.y,
                                  array.shape.y,
                                  false);

  std::function<float(float, float)> r_fct = get_distance_function(dist_fct);

  if (!p_noise)
    for (int j = 0; j < array.shape.y; j++)
      for (int i = 0; i < array.shape.x; i++)
      {
        float r = r_fct(2.f * x[i], 2.f * y[j]);
        r = 1.f - strength * r * r;
        array(i, j) *= r;
      }
  else
    for (int j = 0; j < array.shape.y; j++)
      for (int i = 0; i < array.shape.x; i++)
      {
        float r = r_fct(2.f * x[i], 2.f * y[j]);
        r += (*p_noise)(i, j) * (*p_noise)(i, j);
        r = 1.f - strength * r * r;
        array(i, j) *= r;
      }
}

void fill_borders(Array &array)
{
  if (!validate_non_empty(array)) return;

  const int ni = array.shape.x;
  const int nj = array.shape.y;

  if (ni < 2 || nj < 2) return;

  for (int j = 0; j < nj; j++)
  {
    array(0, j) = array(1, j);
    array(ni - 1, j) = array(ni - 2, j);
  }

  for (int i = 0; i < ni; i++)
  {
    array(i, 0) = array(i, 1);
    array(i, nj - 1) = array(i, nj - 2);
  }
}

void fill_borders(Array &array, int nbuffer)
{
  if (!validate_non_empty(array)) return;
  if (nbuffer < 0) return;

  const int ni = array.shape.x;
  const int nj = array.shape.y;

  for (int j = 0; j < nj; j++)
    for (int i = nbuffer - 1; i >= 0; i--)
    {
      if (i + 1 < ni && ni - i - 2 >= 0)
      {
        array(i, j) = array(i + 1, j);
        array(ni - i - 1, j) = array(ni - i - 2, j);
      }
    }

  for (int j = nbuffer - 1; j >= 0; j--)
    for (int i = 0; i < ni; i++)
    {
      if (j + 1 < nj && nj - j - 2 >= 0)
      {
        array(i, j) = array(i, j + 1);
        array(i, nj - j - 1) = array(i, nj - j - 2);
      }
    }
}

Array generate_buffered_array(const Array &array,
                              glm::ivec4   buffers,
                              bool         zero_padding)
{
  if (!validate_non_empty(array)) return Array();
  if (buffers.x < 0 || buffers.y < 0 || buffers.z < 0 || buffers.w < 0)
    return Array();

  Array array_out = Array(glm::ivec2(array.shape.x + buffers.x + buffers.y,
                                     array.shape.y + buffers.z + buffers.w));

#pragma omp parallel for schedule(static)
  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
      array_out(i + buffers.x, j + buffers.z) = array(i, j);

  if (!zero_padding)
  {
    int i1 = buffers.x;
    int i2 = buffers.y;
    int j1 = buffers.z;
    int j2 = buffers.w;

    for (int j = j1; j < array_out.shape.y - j2; j++)
      for (int i = 0; i < i1; i++)
        array_out(i, j) = array_out(2 * i1 - i, j);

    for (int j = j1; j < array_out.shape.y - j2; j++)
      for (int i = array_out.shape.x - i2; i < array_out.shape.x; i++)
        array_out(i, j) = array_out(2 * (array_out.shape.x - i2 - 1) - i, j);

    for (int j = 0; j < j1; j++)
      for (int i = 0; i < array_out.shape.x; i++)
        array_out(i, j) = array_out(i, 2 * j1 - j);

    for (int j = array_out.shape.y - j2; j < array_out.shape.y; j++)
      for (int i = 0; i < array_out.shape.x; i++)
        array_out(i, j) = array_out(i, 2 * (array_out.shape.y - j2 - 1) - j);
  }

  return array_out;
}

void make_periodic(Array                 &array,
                   int                    nbuffer,
                   const PeriodicityType &periodicity_type)
{
  if (!validate_non_empty(array)) return;

  const int ni = array.shape.x;
  const int nj = array.shape.y;

  if (nbuffer <= 0) return;
  if (nbuffer > ni / 2 || nbuffer > nj / 2) nbuffer = std::min(ni, nj) / 2;

  auto compute_weight = [&](int k) -> float
  {
    // k in [0, nbuffer-1]
    if (nbuffer <= 1) return 0.0f;

    float t = 0.5f * (float)k / (float)(nbuffer - 1);
    return 0.5f * smoothstep3(2.f * t);
  };

  // blends a pair of values symmetrically:
  //    out0 = (0.5 + r)*a0 + (0.5 - r)*a1
  //    out1 = (0.5 + r)*a1 + (0.5 - r)*a0
  auto blend_pair = [&](float &v0, float &v1, float r)
  {
    const float w0 = 0.5f + r;
    const float w1 = 0.5f - r;
    const float a0 = v0;
    const float a1 = v1;
    v0 = w0 * a0 + w1 * a1;
    v1 = w0 * a1 + w1 * a0;
  };

  Array tmp = array; // X pass writes to tmp, Y pass reads from tmp

  // --- X periodicity

  if (periodicity_type == PeriodicityType::PERIODICITY_X ||
      periodicity_type == PeriodicityType::PERIODICITY_XY)
  {
    for (int i = 0; i < nbuffer; ++i)
    {
      float r = compute_weight(i);
      int   ir = ni - 1 - i;

      for (int j = 0; j < nj; ++j)
        blend_pair(tmp(i, j), tmp(ir, j), r);
    }
  }

  Array result = tmp;

  // --- Y periodicity

  if (periodicity_type == PeriodicityType::PERIODICITY_Y ||
      periodicity_type == PeriodicityType::PERIODICITY_XY)
  {
    for (int j = 0; j < nbuffer; ++j)
    {
      float r = compute_weight(j);
      int   jr = nj - 1 - j;

      for (int i = 0; i < ni; ++i)
        blend_pair(result(i, j), result(i, jr), r);
    }
  }

  array = result;
}

Array make_periodic_stitching(const Array &array, float overlap)
{
  if (!validate_non_empty(array)) return Array();

  Array      array_p = array;
  glm::ivec2 shape = array.shape;

  glm::ivec2 noverlap = {(int)(0.5f * overlap * shape.x),
                         (int)(0.5f * overlap * shape.y)};
  int        ir = (int)noverlap.x / 2;

  // east/west frontier
  if (noverlap.x > 0)
  {
    Array error = Array(glm::ivec2(noverlap.x, shape.y));
    for (int j = 0; j < shape.y; j++)
      for (int i = 0; i < noverlap.x; i++)
        error(i,
              j) = std::abs(array(i, j) - array(shape.x - noverlap.x + i, j));

    // find cut path
    std::vector<int> cut_path_i;
    find_vertical_cut_path(error, cut_path_i);

    // define lerp factor: 0 on left (use east side), 1 on right (use west side)
    Array mask = generate_mask(error.shape, cut_path_i, ir);

    for (int j = 0; j < shape.y; j++)
      for (int i = 0; i < noverlap.x; i++)
      {
        float blended = lerp(array(shape.x - noverlap.x + i, j),
                             array(i, j),
                             mask(i, j));
        array_p(i, j) = blended;
        array_p(shape.x - noverlap.x + i, j) = blended;
      }
  }

  // north/south frontier
  if (noverlap.y > 0)
  {
    Array error = Array(glm::ivec2(shape.x, noverlap.y));
    for (int j = 0; j < noverlap.y; j++)
      for (int i = 0; i < shape.x; i++)
        error(i, j) = std::abs(array_p(i, j) -
                               array_p(i, shape.y - noverlap.y + j));

    Array mask = Array(error.shape);
    {
      Array            error_t = transpose(error);
      std::vector<int> cut_path_i;
      find_vertical_cut_path(error_t, cut_path_i);
      Array mask_t = generate_mask(error_t.shape,
                                   cut_path_i,
                                   (int)noverlap.y / 2);
      mask = transpose(mask_t);
    }

    // make the north/south mask periodic across the east/west overlap so
    // the second pass does not break the east/west periodicity near j = 0
    if (noverlap.x > 0)
    {
      for (int j = 0; j < noverlap.y; j++)
        for (int i = 0; i < noverlap.x; i++)
        {
          float t = (noverlap.x > 1) ? (float)i / (float)(noverlap.x - 1) : 0.f;
          t = t * t * t * (t * (6.f * t - 15.f) + 10.f);
          float m = lerp(mask(shape.x - noverlap.x + i, j), mask(i, j), t);
          mask(i, j) = m;
          mask(shape.x - noverlap.x + i, j) = m;
        }
    }

    for (int j = 0; j < noverlap.y; j++)
      for (int i = 0; i < shape.x; i++)
      {
        float blended = lerp(array_p(i, shape.y - noverlap.y + j),
                             array_p(i, j),
                             mask(i, j));
        array_p(i, j) = blended;
        array_p(i, shape.y - noverlap.y + j) = blended;
      }
  }

  // extract the periodic core of size (shape - noverlap)
  Array core = array_p.extract_slice(
      glm::ivec4(0, shape.x - noverlap.x, 0, shape.y - noverlap.y));

  return core.resample_to_shape(shape);
}

Array make_periodic_tiling(const Array &array, float overlap, glm::ivec2 tiling)
{
  if (!validate_non_empty(array)) return Array();
  if (!validate_shape(tiling)) return Array(array.shape);

  Array array_periodic = make_periodic_stitching(array, overlap);

  glm::ivec2 shape_tile = {array.shape.x / tiling.x, array.shape.y / tiling.y};
  array_periodic = array_periodic.resample_to_shape(shape_tile);

  Array array_out = array_periodic;

  for (int k = 1; k < tiling.x; k++)
    array_out = hstack(array_out, array_periodic);

  Array array_strip = array_out;

  for (int k = 1; k < tiling.y; k++)
    array_out = vstack(array_out, array_strip);

  if (array_out.shape != array.shape)
    array_out = array_out.resample_to_shape(array.shape);

  return array_out;
}

void sym_borders(Array &array, glm::ivec4 buffer_sizes)
{
  if (!validate_non_empty(array)) return;

  const int i1 = buffer_sizes.x;
  const int i2 = buffer_sizes.y;
  const int j1 = buffer_sizes.z;
  const int j2 = buffer_sizes.w;

  // fill-in the blanks...
  for (int j = j1; j < array.shape.y - j2; j++)
    for (int i = 0; i < i1; i++)
      array(i, j) = array(2 * i1 - i, j);

  for (int j = j1; j < array.shape.y - j2; j++)
    for (int i = array.shape.x - i2; i < array.shape.x; i++)
      array(i, j) = array(2 * (array.shape.x - i2 - 1) - i, j);

  for (int j = 0; j < j1; j++)
    for (int i = 0; i < array.shape.x; i++)
      array(i, j) = array(i, 2 * j1 - j);

  for (int j = array.shape.y - j2; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
      array(i, j) = array(i, 2 * (array.shape.y - j2 - 1) - j);
}

void zeroed_borders(Array &array)
{
  if (!validate_non_empty(array)) return;

  const int ni = array.shape.x;
  const int nj = array.shape.y;

  for (int j = 0; j < nj; j++)
  {
    array(0, j) = 0.f;
    array(ni - 1, j) = 0.f;
  }

  for (int i = 0; i < ni; i++)
  {
    array(i, 0) = 0.f;
    array(i, nj - 1) = 0.f;
  }
}

} // namespace hmap
