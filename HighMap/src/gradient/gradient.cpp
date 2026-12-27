/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/array/execution.hpp"
#include "highmap/boundary.hpp"
#include "highmap/filters.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/range.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

namespace
{

// rows (or columns) of the gradients below are independent: threads for a
// whole array, not in the concurrent tile workers
bool helper_use_threads(const Array &array)
{
  return array.size() >= 65536 && !in_concurrent_tile_worker();
}

} // namespace

// Helper for generic gradient function to compute different types of gradients
void compute_gradient(const Array &array,
                      Array       &dx,
                      Array       &dy,
                      float        x_coeff[3],
                      float        y_coeff[3],
                      float        normalize_factor)
{
  for (int j = 1; j < array.shape.y - 1; ++j)
    for (int i = 1; i < array.shape.x - 1; ++i)
    {
      dx(i, j) = x_coeff[0] * (array(i + 1, j) - array(i - 1, j)) +
                 x_coeff[1] * (array(i + 1, j - 1) - array(i - 1, j - 1)) +
                 x_coeff[2] * (array(i + 1, j + 1) - array(i - 1, j + 1));

      dy(i, j) = y_coeff[0] * (array(i, j + 1) - array(i, j - 1)) +
                 y_coeff[1] * (array(i - 1, j + 1) - array(i - 1, j - 1)) +
                 y_coeff[2] * (array(i + 1, j + 1) - array(i + 1, j - 1));
    }

  extrapolate_borders(dx);
  extrapolate_borders(dy);

  dx *= normalize_factor;
  dy *= normalize_factor;
}

Array compute_gradient_norm(const Array &array,
                            float        x_coeff[3],
                            float        y_coeff[3],
                            float        normalize_factor,
                            Array       *p_dx = nullptr,
                            Array       *p_dy = nullptr)
{
  Array dx(array.shape), dy(array.shape);
  compute_gradient(array, dx, dy, x_coeff, y_coeff, normalize_factor);

  if (p_dx) *p_dx = dx;
  if (p_dy) *p_dy = dy;

  return hypot(dx, dy);
}

// functions

Array divergence_from_gradients(const Array &dx, const Array &dy)
{
  if (!validate_non_empty(dx) || !validate_same_shape(dx, dy)) return Array();

  Array ddx = gradient_x(dx);
  Array ddy = gradient_y(dy);
  return ddx + ddy;
}

Array divergence_from_gradients_fv(const Array &dx, const Array &dy)
{
  if (!validate_non_empty(dx) || !validate_same_shape(dx, dy)) return Array();

  const int  nx = dx.shape.x;
  const int  ny = dx.shape.y;
  Array      div(dx.shape, 0.f);
  const bool use_threads = helper_use_threads(dx);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const float flux_xp = (i + 1 < nx) ? 0.5f * (dx(i, j) + dx(i + 1, j))
                                         : 0.f;
      const float flux_xm = (i > 0) ? 0.5f * (dx(i - 1, j) + dx(i, j)) : 0.f;
      const float flux_yp = (j + 1 < ny) ? 0.5f * (dy(i, j) + dy(i, j + 1))
                                         : 0.f;
      const float flux_ym = (j > 0) ? 0.5f * (dy(i, j - 1) + dy(i, j)) : 0.f;

      div(i, j) = (flux_xp - flux_xm) + (flux_yp - flux_ym);
    }

  return div;
}

Array gradient_angle(const Array &array, bool downward)
{
  if (!validate_non_empty(array)) return Array();

  Array dx = gradient_x(array);
  Array dy = gradient_y(array);
  Array alpha = Array(array.shape);

  if (downward)
  {
    dx = -1.f * dx;
    dy = -1.f * dy;
  }

  parallel_transform(dx.vector.begin(),
                     dx.vector.end(),
                     dy.vector.begin(),
                     alpha.vector.begin(),
                     [](float a, float b) { return std::atan2(b, a); });

  return alpha;
}

Array gradient_angle_circular_smoothing(const Array &array,
                                        int          ir,
                                        bool         downward)
{
  if (!validate_non_empty(array)) return Array();

  // gradients
  Array dx = gradient_x(array);
  Array dy = gradient_y(array);
  Array dn = hypot(dx, dy);
  Array dn_safe = maximum(dn, 1e-9f);

  if (downward)
  {
    dx = -1.f * dx;
    dy = -1.f * dy;
  }

  // angle to unit vector
  Array u = dx / dn_safe;
  Array v = dy / dn_safe;

  // smoothing
  smooth_cpulse(u, ir);
  smooth_cpulse(v, ir);
  smooth_cpulse(dn, ir);

  // renormalize and compute the angle
  dn_safe = maximum(dn, 1e-9f);
  u /= dn_safe;
  v /= dn_safe;

  return atan2(v, u);
}

Array gradient_norm(const Array &array, Array *p_dx, Array *p_dy)
{
  if (!validate_non_empty(array)) return Array();

  Array dx = gradient_x(array);
  Array dy = gradient_y(array);

  // store directional gradients is requested
  if (p_dx) *p_dx = dx;
  if (p_dy) *p_dy = dy;

  Array dm = hypot(dx, dy);
  return dm;
}

Array gradient_norm_filtered(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();

  const glm::ivec2 &shape = array.shape;
  const glm::ivec2  shape_f = {int(float(shape.x) / ir),
                               int(float(shape.y) / ir)};

  Array array_f = array.resample_to_shape_nearest(shape_f);
  Array gn_f = gradient_norm(array_f) / ir;
  Array gn = gn_f.resample_to_shape_bicubic(shape);

  return gn;
}

Array gradient_norm_prewitt(const Array &array, Array *p_dx, Array *p_dy)
{
  if (!validate_non_empty(array)) return Array();

  float x_coeff[3] = {1.0f, 1.0f, 1.0f};
  float y_coeff[3] = {1.0f, 1.0f, 1.0f};
  return compute_gradient_norm(array,
                               x_coeff,
                               y_coeff,
                               1.0f / 6.0f,
                               p_dx,
                               p_dy);
}

// Sobel gradient function
Array gradient_norm_sobel(const Array &array, Array *p_dx, Array *p_dy)
{
  if (!validate_non_empty(array)) return Array();

  float x_coeff[3] = {2.0f, 1.0f, 1.0f};
  float y_coeff[3] = {2.0f, 1.0f, 1.0f};
  return compute_gradient_norm(array,
                               x_coeff,
                               y_coeff,
                               1.0f / 8.0f,
                               p_dx,
                               p_dy);
}

// Scharr gradient function
Array gradient_norm_scharr(const Array &array, Array *p_dx, Array *p_dy)
{
  if (!validate_non_empty(array)) return Array();

  float x_coeff[3] = {10.0f, 3.0f, 3.0f};
  float y_coeff[3] = {10.0f, 3.0f, 3.0f};
  return compute_gradient_norm(array,
                               x_coeff,
                               y_coeff,
                               1.0f / 32.0f,
                               p_dx,
                               p_dy);
}

Array gradient_x(const Array &array)
{
  if (!validate_non_empty(array)) return Array();

  Array dx = Array(array.shape);
  gradient_x(array, dx);
  return dx;
}

void gradient_x(const Array &array, Array &dx)
{
  if (!validate_non_empty(array)) return;
  if (!validate_same_shape(array, dx)) dx = Array(array.shape);

  const bool use_threads = helper_use_threads(array);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int j = 0; j < array.shape.y; j++)
    for (int i = 1; i < array.shape.x - 1; i++)
      dx(i, j) = 0.5f * (array(i + 1, j) - array(i - 1, j));

  for (int j = 0; j < array.shape.y; j++)
  {
    dx(0, j) = array(1, j) - array(0, j);
    dx(array.shape.x - 1, j) = array(array.shape.x - 1, j) -
                               array(array.shape.x - 2, j);
  }
}

Array gradient_y(const Array &array)
{
  if (!validate_non_empty(array)) return Array();

  Array dy = Array(array.shape);
  gradient_y(array, dy);
  return dy;
}

void gradient_y(const Array &array, Array &dy)
{
  if (!validate_non_empty(array)) return;
  if (!validate_same_shape(array, dy)) dy = Array(array.shape);

  const bool use_threads = helper_use_threads(array);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int j = 1; j < array.shape.y - 1; j++)
    for (int i = 0; i < array.shape.x; i++)
      dy(i, j) = 0.5f * (array(i, j + 1) - array(i, j - 1));

  for (int i = 0; i < array.shape.x; i++)
  {
    dy(i, 0) = array(i, 1) - array(i, 0);
    dy(i, array.shape.y - 1) = array(i, array.shape.y - 1) -
                               array(i, array.shape.y - 2);
  }
}

void gradients_from_slope_aspect(const Array &slope,
                                 const Array &aspect,
                                 Array       &gx,
                                 Array       &gy)
{
  if (!validate_non_empty(slope) || !validate_same_shape(slope, aspect)) return;

  if (gx.shape != slope.shape) gx = Array(slope.shape);
  if (gy.shape != slope.shape) gy = Array(slope.shape);

  const int  n = slope.size();
  const bool use_threads = helper_use_threads(slope);

#pragma omp parallel for schedule(static) if (use_threads)
  for (int k = 0; k < n; ++k)
  {
    const float s = slope.vector[k];
    const float a = aspect.vector[k];

    gx.vector[k] = s * std::cos(a);
    gy.vector[k] = s * std::sin(a);
  }
}

Array gradient_talus(const Array &array)
{
  if (!validate_non_empty(array)) return Array();

  Array talus = Array(array.shape);
  gradient_talus(array, talus);
  return talus;
}

void gradient_talus(const Array &array, Array &talus)
{
  if (!validate_non_empty(array)) return;
  if (!validate_same_shape(array, talus)) talus = Array(array.shape);

  const bool use_threads = helper_use_threads(array);

  // the rows are independent
#pragma omp parallel for schedule(static) if (use_threads)
  for (int j = 0; j < talus.shape.y; j++)
    for (int i = 1; i < talus.shape.x - 1; i += 2)
    {
      float d = std::abs(array(i, j) - array(i + 1, j));
      talus(i, j) = std::max(talus(i, j), d);
      talus(i - 1, j) = std::max(talus(i - 1, j), talus(i, j));
      talus(i + 1, j) = d;
    }

  // the columns are independent (a pair of rows depends on the previous
  // pair): blocks of columns, each one walking down the rows
  const int ncol_block = 64;
  const int nblocks = (talus.shape.x + ncol_block - 1) / ncol_block;

#pragma omp parallel for schedule(static) if (use_threads)
  for (int b = 0; b < nblocks; b++)
  {
    const int ib = b * ncol_block;
    const int ie = std::min(talus.shape.x, ib + ncol_block);

    for (int j = 1; j < talus.shape.y - 1; j += 2)
      for (int i = ib; i < ie; i++)
      {
        float d = std::abs(array(i, j) - array(i, j + 1));
        talus(i, j) = std::max(talus(i, j), d);
        talus(i, j - 1) = std::max(talus(i, j - 1), talus(i, j));
        talus(i, j + 1) = d;
      }
  }
}

Array laplacian(const Array &array)
{
  if (!validate_non_empty(array)) return Array();

  Array delta = Array(array.shape);

  for (int j = 1; j < array.shape.y - 1; j++)
    for (int i = 1; i < array.shape.x - 1; i++)
      delta(i, j) = -4.f * array(i, j) + array(i + 1, j) + array(i - 1, j) +
                    array(i, j - 1) + array(i, j + 1);

  extrapolate_borders(delta);
  return delta;
}

Array talus_jump_mask(const Array &z, float threshold, float sigma)
{
  if (!validate_non_empty(z)) return Array();

  const Array talus = gradient_norm(z);
  Array c = sigmoid(talus, sigma, 0.f /* vmin */, 1.f /* vmax */, threshold);
  return c;
}

} // namespace hmap
