/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Levels of the snowpack solver and transfers between them. A level is the
 * mean of the finer one over cells twice as large (box filter) and goes back
 * to it by bilinear interpolation, both through the resampling methods of
 * Array: the cells being pixel-centered on the same domain, the two transfers
 * keep the volume of snow without shifting it. */
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "highmap/array.hpp"

#include "snowpack_solver.hpp"

namespace hmap
{

namespace
{

// Downhill gradient magnitude times the cell size (Rouy-Tourin upwinding),
// the slope measure of the relaxation: monotone, and it sees the cell-to-cell
// steps a centered difference misses. Cells beyond the border repeat the
// border.
float downhill_drop(const Array &z, int i, int j)
{
  const int im = std::max(i - 1, 0);
  const int ip = std::min(i + 1, z.shape.x - 1);
  const int jm = std::max(j - 1, 0);
  const int jp = std::min(j + 1, z.shape.y - 1);

  const float hc = z(i, j);
  const float gx = std::max(std::max(hc - z(ip, j), hc - z(im, j)), 0.f);
  const float gy = std::max(std::max(hc - z(i, jp), hc - z(i, jm)), 0.f);
  return std::sqrt(gx * gx + gy * gy);
}

} // namespace

std::vector<Array> snowpack_pyramid(Array array, int n_levels)
{
  std::vector<Array> pyramid;
  pyramid.reserve(std::max(n_levels, 1));
  pyramid.push_back(std::move(array));

  for (int l = 1; l < n_levels; ++l)
  {
    const Array &fine = pyramid.back();
    pyramid.push_back(fine.resample_to_shape_mean((fine.shape + 1) / 2));
  }

  return pyramid;
}

int snowpack_level_fitting(const std::vector<Array> &pyramid, int dim)
{
  const int n = int(pyramid.size());
  int       l = 0;

  while (l < n - 1 && std::max(pyramid[l].shape.x, pyramid[l].shape.y) > dim)
    ++l;

  return l;
}

Array snowpack_upsample(const Array              &array,
                        const std::vector<Array> &pyramid,
                        int                       from,
                        int                       to)
{
  Array out = array;

  for (int l = from - 1; l >= to; --l)
    out = out.resample_to_shape_bilinear(pyramid[l].shape);

  return out;
}

// A coarse cell that shed its snow because it is steep says nothing about the
// ledges it contains, and a coarse cell that kept its snow nothing about the
// small cliffs: the snow input of the fine level is therefore put back where
// the fine terrain can hold it, and the coarse solution only contributes what
// it moved (deposits, thinning near the edges).
void snowpack_upsample_state(const Array  &z_coarse,
                             const Array  &snowfall_coarse,
                             const Array  &z_fine,
                             const Array  &snowfall_fine,
                             const Array  &s_coarse,
                             const Array  &r_coarse,
                             Array        &s_fine,
                             Array        &r_fine,
                             float         mu0,
                             float         c0,
                             const UvRect &uv_rect)
{
  const glm::ivec2 sc = z_coarse.shape;
  const glm::ivec2 sf = z_fine.shape;

  Array shed(sc);  // loss explained by the steepness of the coarse cell
  Array moved(sc); // everything else: deposits minus other losses

  {
    const float inv_mu_h = snowpack_domain_width(sc, uv_rect) / mu0;

#pragma omp parallel for schedule(static)
    for (int j = 0; j < sc.y; ++j)
      for (int i = 0; i < sc.x; ++i)
      {
        const float x = downhill_drop(z_coarse, i, j) * inv_mu_h;
        const float a = snowfall_coarse(i, j);
        const float s = s_coarse(i + 1, j + 1);
        const float loss = std::max(a - s, 0.f);
        const float steep = std::max(a - snowpack_holding_depth(x, c0), 0.f);

        shed(i, j) = std::min(loss, steep);
        moved(i, j) = (s - a) + shed(i, j);
      }
  }

  const Array shed_f = shed.resample_to_shape_bilinear(sf);
  const Array moved_f = moved.resample_to_shape_bilinear(sf);
  const Array r_f = r_coarse.extract_slice(1, sc.x + 1, 1, sc.y + 1)
                        .resample_to_shape_bilinear(sf);

  s_fine = Array(sf + 2);
  r_fine = Array(sf + 2);

  const float mu_h = mu0 / snowpack_domain_width(sf, uv_rect);
  const float inv_mu_h = 1.f / mu_h;

  // The snow put back on the ledges was carried away by the coarse level and
  // sits in its deposits: these are scaled down by as much, so that the
  // transfer between two levels neither makes nor loses snow. The sums are
  // taken row by row to keep the result independent of the threading.
  std::vector<double> row_ledge(sf.y, 0.0), row_deposit(sf.y, 0.0);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < sf.y; ++j)
  {
    double sum_ledge = 0.0;
    double sum_deposit = 0.0;

    for (int i = 0; i < sf.x; ++i)
    {
      // what the coarse cell kept, plus what a ledge of the size of a fine
      // cell can carry at the repose slope if this cell is one
      const float x = downhill_drop(z_fine, i, j) * inv_mu_h;
      const float a = snowfall_fine(i, j);
      const float kept_coarse = a - shed_f(i, j);
      const float ledge = std::min(std::min(a, snowpack_holding_depth(x, c0)),
                                   kept_coarse + mu_h);
      const float kept = std::max(ledge, kept_coarse);

      s_fine(i + 1, j + 1) = kept;
      r_fine(i + 1, j + 1) = std::max(r_f(i, j), 0.f);

      sum_ledge += double(kept - kept_coarse);
      sum_deposit += double(std::max(moved_f(i, j), 0.f));
    }

    row_ledge[j] = sum_ledge;
    row_deposit[j] = sum_deposit;
  }

  double total_ledge = 0.0;
  double total_deposit = 0.0;

  for (int j = 0; j < sf.y; ++j)
  {
    total_ledge += row_ledge[j];
    total_deposit += row_deposit[j];
  }

  const float scale = total_deposit > 0.0
                          ? float(std::max(1.0 - total_ledge / total_deposit,
                                           0.0))
                          : 1.f;

#pragma omp parallel for schedule(static)
  for (int j = 0; j < sf.y; ++j)
    for (int i = 0; i < sf.x; ++i)
    {
      const float m = moved_f(i, j);
      float      &v = s_fine(i + 1, j + 1);
      v = std::max(v + (m > 0.f ? scale * m : m), 0.f);
    }
}

} // namespace hmap
