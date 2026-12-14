/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/local_metrics.hpp"
#include "highmap/math/array.hpp"
#include "highmap/math/convolve.hpp"
#include "highmap/range.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

namespace
{

// Centered sliding maximum (or minimum) over 2 ir + 1 values of the line of n
// values x[0], x[stride], ..., written to y with the same stride, the line
// being padded with ir values which never win at each end. Van Herk /
// Gil-Werman: the padded line is cut in blocks of 2 ir + 1 values and a
// window, which covers the end of one block and the start of the next, is
// the best of the running extremum to the end of the first block ('to_end')
// and of the one from the start of the next block ('from_start'), about 3
// comparisons per value whatever the radius.
template <bool IS_MAX>
void sliding_extremum_line(const float        *x,
                           float              *y,
                           int                 n,
                           int                 stride,
                           int                 ir,
                           std::vector<float> &from_start,
                           std::vector<float> &to_end)
{
  const float pad = IS_MAX ? -std::numeric_limits<float>::infinity()
                           : std::numeric_limits<float>::infinity();
  const int   w = 2 * ir + 1;
  const int   len = n + 2 * ir;

  auto best = [](float a, float b)
  { return IS_MAX ? std::max(a, b) : std::min(a, b); };

  auto value = [&](int q)
  { return (q >= ir && q < ir + n) ? x[(size_t)(q - ir) * stride] : pad; };

  for (int q = 0; q < len; q++)
    from_start[q] = q % w == 0 ? value(q) : best(from_start[q - 1], value(q));

  for (int q = len - 1; q >= 0; q--)
    to_end[q] = (q == len - 1 || (q + 1) % w == 0)
                    ? value(q)
                    : best(to_end[q + 1], value(q));

  // output p is the window [p, p + 2 ir] of the padded line
  for (int p = 0; p < n; p++)
    y[(size_t)p * stride] = best(to_end[p], from_start[p + 2 * ir]);
}

template <bool IS_MAX> Array sliding_extremum(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();
  if (ir < 0) return Array(array.shape);

  const int  nx = array.shape.x;
  const int  ny = array.shape.y;
  const bool use_threads = !in_concurrent_tile_worker();

  Array array_tmp = Array(array.shape);
  Array array_out = Array(array.shape);

#pragma omp parallel if (use_threads)
  {
    std::vector<float> from_start(std::max(nx, ny) + 2 * ir);
    std::vector<float> to_end(std::max(nx, ny) + 2 * ir);

    // --- Pass 1: along rows

#pragma omp for schedule(static)
    for (int j = 0; j < ny; ++j)
      sliding_extremum_line<IS_MAX>(&array(0, j),
                                    &array_tmp(0, j),
                                    nx,
                                    1,
                                    ir,
                                    from_start,
                                    to_end);

    // --- Pass 2: along columns

#pragma omp for schedule(static)
    for (int i = 0; i < nx; ++i)
      sliding_extremum_line<IS_MAX>(&array_tmp(i, 0),
                                    &array_out(i, 0),
                                    ny,
                                    nx,
                                    ir,
                                    from_start,
                                    to_end);
  }

  return array_out;
}

} // namespace

Array local_max(const Array &array, int ir)
{
  return sliding_extremum<true>(array, ir);
}

Array local_mean(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();

  Array array_out = Array(array.shape);

  std::vector<float> k1d(2 * ir + 1);
  for (auto &v : k1d)
    v = 1.f / (float)(2 * ir + 1);

  array_out = convolve1d_i(array, k1d);
  array_out = convolve1d_j(array_out, k1d);

  return array_out;
}

Array local_min(const Array &array, int ir)
{
  return sliding_extremum<false>(array, ir);
}

Array local_median_deviation(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();

  Array mean = local_mean(array, ir);
  Array med = median_pseudo(array, ir); // TODO exact
  return abs(mean - med);
}

Array relative_elevation(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();

  Array amin = local_min(array, ir);
  Array amax = local_max(array, ir);

  return (array - amin) / (amax - amin + std::numeric_limits<float>::min());
}

Array roughness(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();

  Array smoothed = array;
  smooth_cpulse(smoothed, ir);
  Array out = abs(array - smoothed);

  out = local_mean(out, ir);
  smooth_cpulse(out, ir);

  extrapolate_borders(out, ir / 2, /* sigma */ 0.f, /* vmin */ 0.f);

  return out;
}

Array ruggedness(const Array &array, int ir)
{
  if (!validate_non_empty(array)) return Array();

  Array rg(array.shape);

  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
    {
      int i1 = std::max(i - ir, 0);
      int i2 = std::min(i + ir + 1, array.shape.x);
      int j1 = std::max(j - ir, 0);
      int j2 = std::min(j + ir + 1, array.shape.y);

      for (int p = i1; p < i2; p++)
        for (int q = j1; q < j2; q++)
        {
          float delta = array(i, j) - array(p, q);
          rg(i, j) += delta * delta;
        }
    }

  for (int j = 0; j < array.shape.y; j++)
    for (int i = 0; i < array.shape.x; i++)
      rg(i, j) = std::sqrt(rg(i, j));

  return rg;
}

Array rugosity(const Array &z, int ir, bool convex)
{
  if (!validate_non_empty(z)) return Array();

  hmap::Array z_avg = Array(z.shape);
  hmap::Array z_std = Array(z.shape);
  hmap::Array z_skw = Array(z.shape);

  // pre high-pass filter to remove low wavenumbers
  Array zf = z;
  smooth_cpulse(zf, 2 * ir);
  zf = z - zf;

  // use Gaussian windowing instead of a real arithmetic averaging to
  // limit boundary artifacts
  z_avg = zf;
  smooth_cpulse(z_avg, ir);

  z_std = (zf - z_avg) * (zf - z_avg);
  smooth_cpulse(z_std, ir);

  // Fisher-Pearson coefficient of skewness
  z_skw = (zf - z_avg) * (zf - z_avg) * (zf - z_avg);

  // do not filter, surprisingly yields much better results
  // smooth_cpulse(z_skw, ir);

  float tol = 1e-30f * z.ptp();

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
      if (z_std(i, j) > tol)
        z_skw(i, j) /= std::pow(z_std(i, j), 1.5f);
      else
        z_skw(i, j) = 0.f;

  // keep only "bumpy" rugosities
  if (convex)
    clamp_min(z_skw, 0.f);
  else
    clamp_max(z_skw, 0.f);

  return z_skw;
}

Array topographic_residual(const Array &z, int ir, bool normalize_output)
{
  if (!validate_non_empty(z)) return Array();

  Array b = z;
  smooth_cpulse(b, std::max(1, ir));

  Array residual = z - b;
  if (normalize_output) normalize_and_clip(residual);

  return residual;
}

} // namespace hmap
