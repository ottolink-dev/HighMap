/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file execution.hpp
 * @brief Parallel execution helpers over the elements of an array, by blocks on
 * several threads.
 *
 * Each block runs on a range starting at a multiple of TRANSFORM_BLOCK
 * elements, so that the vectorized and scalar parts of the loop are split as in
 * a single pass.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

#include "highmap/array/array.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

Array lerp(const Array &array1, const Array &array2, const Array &t);

void grid_xy_vector(std::vector<float> &x,
                    std::vector<float> &y,
                    glm::ivec2          shape,
                    const UvRect       &uv_rect,
                    bool                endpoint);

constexpr std::ptrdiff_t TRANSFORM_BLOCK = 1 << 15;

/**
 * @brief Whether a pass over n elements is worth a team of threads: large
 * enough, and not already in one of the concurrent tile workers.
 */
inline bool transform_use_threads(std::ptrdiff_t n)
{
  return n > 0 &&
         should_parallelize(static_cast<std::size_t>(n),
                            static_cast<std::size_t>(2 * TRANSFORM_BLOCK));
}

/**
 * @brief Runs fn(s, e) over [0, n) in blocks of TRANSFORM_BLOCK elements,
 * parallelized across threads when n is large enough and not inside a tile
 * worker.
 */
template <class Fn> void parallel_for_blocks(std::ptrdiff_t n, Fn fn)
{
  const int nblocks = static_cast<int>((n + TRANSFORM_BLOCK - 1) /
                                       TRANSFORM_BLOCK);

#pragma omp parallel for schedule(static) if (transform_use_threads(n))
  for (int b = 0; b < nblocks; ++b)
  {
    const std::ptrdiff_t s = static_cast<std::ptrdiff_t>(b) * TRANSFORM_BLOCK;
    const std::ptrdiff_t e = std::min(n, s + TRANSFORM_BLOCK);
    fn(s, e);
  }
}

/**
 * @brief Same as std::transform(first, last, d_first, op), op being a pure
 * function of the element.
 */
template <class InIt, class OutIt, class Op>
void parallel_transform(InIt first, InIt last, OutIt d_first, Op op)
{
  const std::ptrdiff_t n = last - first;
  parallel_for_blocks(
      n,
      [&](std::ptrdiff_t s, std::ptrdiff_t e)
      { std::transform(first + s, first + e, d_first + s, op); });
}

/**
 * @brief Same as std::transform(first1, last1, first2, d_first, op), op being a
 * pure function of the two elements.
 */
template <class InIt1, class InIt2, class OutIt, class Op>
void parallel_transform(InIt1 first1,
                        InIt1 last1,
                        InIt2 first2,
                        OutIt d_first,
                        Op    op)
{
  const std::ptrdiff_t n = last1 - first1;
  parallel_for_blocks(
      n,
      [&](std::ptrdiff_t s, std::ptrdiff_t e)
      { std::transform(first1 + s, first1 + e, first2 + s, d_first + s, op); });
}

/**
 * @brief Fill an array using a scalar function based on (x, y) coordinates.
 *
 * This function populates an array with values computed from a scalar function
 * that depends on (x, y) coordinates. Additional input arrays can affect the
 * function's computation, such as control parameters, noise, and stretching.
 *
 * @param array        The array to be filled with computed values.
 * @param uv_rect      The bounding box of the domain.
 * @param p_ctrl_param Pointer to an array of control parameters affecting the
 *                     scalar function.
 * @param p_noise_x    Pointer to an array of noise values along the x-direction
 *                     for domain warping.
 * @param p_noise_y    Pointer to an array of noise values along the y-direction
 *                     for domain warping.
 * @param p_stretching Pointer to an array of local wavenumber multipliers for
 *                     adjusting the function.
 * @param fct_xy       The scalar function to compute values at (x, y) with an
 *                     initial value.
 *
 * **Example**
 * @include ex_fill_array_using_xy_function.cpp
 *
 * **Result**
 * @image html ex_fill_array_using_xy_function.png
 */
template <typename Fn>
void fill_array_using_xy_function(Array        &array,
                                  const UvRect &uv_rect,
                                  const Array  *p_ctrl_param,
                                  const Array  *p_noise_x,
                                  const Array  *p_noise_y,
                                  const Array  *p_stretching,
                                  Fn          &&fct_xy)
{
  if (!validate_non_empty(array)) return;
  if (p_ctrl_param && !validate_same_shape(array, *p_ctrl_param)) return;
  if (p_noise_x && !validate_same_shape(array, *p_noise_x)) return;
  if (p_noise_y && !validate_same_shape(array, *p_noise_y)) return;
  if (p_stretching && !validate_same_shape(array, *p_stretching)) return;

  glm::ivec2         shape = array.shape;
  std::vector<float> x, y;
  grid_xy_vector(x, y, shape, uv_rect, false);

  Array ctrl_array = p_ctrl_param == nullptr ? Array(shape, 1.f)
                                             : *p_ctrl_param;

  if (p_stretching) // with stretching
  {
    if ((!p_noise_x) and (!p_noise_y))
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i, j) = fct_xy(x[i] * (*p_stretching)(i, j),
                               y[j] * (*p_stretching)(i, j),
                               ctrl_array(i, j));
    }
    else if (p_noise_x and (!p_noise_y))
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i,
                j) = fct_xy(x[i] * (*p_stretching)(i, j) + (*p_noise_x)(i, j),
                            y[j] * (*p_stretching)(i, j),
                            ctrl_array(i, j));
    }
    else if ((!p_noise_x) and p_noise_y)
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i,
                j) = fct_xy(x[i] * (*p_stretching)(i, j),
                            y[j] * (*p_stretching)(i, j) + (*p_noise_y)(i, j),
                            ctrl_array(i, j));
    }
    else if (p_noise_x and p_noise_y)
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i,
                j) = fct_xy(x[i] * (*p_stretching)(i, j) + (*p_noise_x)(i, j),
                            y[j] * (*p_stretching)(i, j) + (*p_noise_y)(i, j),
                            ctrl_array(i, j));
    }
  }
  else // without stretching
  {
    if ((!p_noise_x) and (!p_noise_y))
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i, j) = fct_xy(x[i], y[j], ctrl_array(i, j));
    }
    else if (p_noise_x and (!p_noise_y))
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i,
                j) = fct_xy(x[i] + (*p_noise_x)(i, j), y[j], ctrl_array(i, j));
    }
    else if ((!p_noise_x) and p_noise_y)
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i,
                j) = fct_xy(x[i], y[j] + (*p_noise_y)(i, j), ctrl_array(i, j));
    }
    else if (p_noise_x and p_noise_y)
    {
      for (int j = 0; j < shape.y; j++)
        for (int i = 0; i < shape.x; i++)
          array(i, j) = fct_xy(x[i] + (*p_noise_x)(i, j),
                               y[j] + (*p_noise_y)(i, j),
                               ctrl_array(i, j));
    }
  }
}

/**
 * @brief Fill an array using a scalar function based on (x, y) coordinates with
 * subsampling.
 *
 * This function is similar to the one above but includes a `subsampling`
 * parameter to optimize performance. The array is subsampled during computation
 * based on the `subsampling` factor, which determines how frequently the scalar
 * function is applied.
 *
 * @param array        The array to be filled with computed values.
 * @param uv_rect      The bounding box of the domain.
 * @param p_ctrl_param Pointer to an array of control parameters affecting the
 *                     scalar function.
 * @param p_noise_x    Pointer to an array of noise values along the x-direction
 *                     for domain warping.
 * @param p_noise_y    Pointer to an array of noise values along the y-direction
 *                     for domain warping.
 * @param p_stretching Pointer to an array of local wavenumber multipliers for
 *                     adjusting the function.
 * @param fct_xy       The scalar function to compute values at (x, y) with an
 *                     initial value.
 * @param subsampling  The factor by which the array is subsampled during
 *                     computation.
 *
 * **Example**
 * @include ex_fill_array_using_xy_function.cpp
 *
 * **Result**
 * @image html ex_fill_array_using_xy_function.png
 */

/// @overload
template <typename Fn>
void fill_array_using_xy_function(Array        &array,
                                  const UvRect &uv_rect,
                                  const Array  *p_ctrl_param,
                                  const Array  *p_noise_x,
                                  const Array  *p_noise_y,
                                  const Array  *p_stretching,
                                  Fn          &&fct_xy,
                                  int           subsampling)
{
  if (!validate_non_empty(array)) return;
  if (p_ctrl_param && !validate_same_shape(array, *p_ctrl_param)) return;
  if (p_noise_x && !validate_same_shape(array, *p_noise_x)) return;
  if (p_noise_y && !validate_same_shape(array, *p_noise_y)) return;
  if (p_stretching && !validate_same_shape(array, *p_stretching)) return;

  glm::ivec2 shape = array.shape;
  glm::ivec2 shape_sub = glm::ivec2(shape.x / subsampling,
                                    shape.y / subsampling);
  Array      array_sub = Array(shape_sub);

  std::vector<float> x, y;
  grid_xy_vector(x, y, shape, uv_rect, false);

  Array ctrl_array = p_ctrl_param == nullptr ? Array(shape, 1.f)
                                             : *p_ctrl_param;

  // subsampled grid (with endpoints to cover the exact same domain as
  // the original grid)
  UvRect uv_rect_sub(x.front(), x.back(), y.front(), y.back());

  // resample control parameter
  Array ctrl_array_sub = ctrl_array.resample_to_shape(shape_sub);

  // also resample input noise and stretching
  Array noise_x_sub;
  Array noise_y_sub;
  Array stretching_sub;

  Array *p_noise_x_sub = nullptr;
  Array *p_noise_y_sub = nullptr;
  Array *p_stretching_sub = nullptr;

  if (p_noise_x != nullptr)
  {
    noise_x_sub = p_noise_x->resample_to_shape(shape_sub);
    p_noise_x_sub = &noise_x_sub;
  }

  if (p_noise_y != nullptr)
  {
    noise_x_sub = p_noise_y->resample_to_shape(shape_sub);
    p_noise_y_sub = &noise_x_sub;
  }

  if (p_stretching != nullptr)
  {
    noise_x_sub = p_stretching->resample_to_shape(shape_sub);
    p_stretching_sub = &noise_x_sub;
  }

  fill_array_using_xy_function(array_sub,
                               uv_rect_sub,
                               &ctrl_array_sub,
                               p_noise_x_sub,
                               p_noise_y_sub,
                               p_stretching_sub,
                               fct_xy);

  // interpolate on finer grid
  array = array_sub.resample_to_shape(shape);
}

/**
 * @brief Applies a transformation function with optional masked blending.
 *
 * If `p_mask` is null, the function operates directly on `array` in-place.
 * Otherwise, the transformation is applied on a temporary copy and blended back
 * into `array` using the mask values.
 *
 * @param array  Input/output array to modify.
 * @param p_mask Optional mask controlling interpolation strength.
 * @param fn     Transformation function operating in-place on an Array.
 */
template <typename Fn>
void apply_with_mask(Array &array, const Array *p_mask, Fn &&fn)
{
  if (!validate_non_empty(array)) return;
  if (p_mask && !validate_same_shape(array, *p_mask)) return;

  if (!p_mask)
  {
    fn(array);
  }
  else
  {
    Array result = array;
    fn(result);
    array = lerp(array, result, *p_mask);
  }
}

/**
 * @brief Applies a transformation function with optional masked blending.
 *
 * The function computes a transformed array using `fn(array)`. If `p_mask`
 * is provided, the result is blended with the original array using the mask
 * values.
 *
 * @param  array  Input array.
 * @param  p_mask Optional mask controlling interpolation strength.
 * @param  fn     Transformation function returning a new Array.
 * @return        The transformed (and optionally blended) array.
 */
template <typename Fn>
Array transform_with_mask(const Array &array, const Array *p_mask, Fn &&fn)
{
  if (!validate_non_empty(array)) return Array();
  if (p_mask && !validate_same_shape(array, *p_mask)) return Array(array.shape);

  Array result = fn(array);

  if (p_mask)
    return lerp(array, result, *p_mask);
  else
    return result;
}

} // namespace hmap
