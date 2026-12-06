/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Transfers between the levels of the snowpack pyramid. A coarse cell covers
 * 2x2 fine cells, the two grids sharing their origin. */
#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/internal/snowpack_solver.hpp"
#include "highmap/interpolate/interpolate_array.hpp"

namespace hmap
{

namespace
{

// downhill gradient magnitude times the cell size (Rouy-Tourin upwinding):
// monotone, and it sees the cell-to-cell steps a centered difference misses.
// Cells beyond the border repeat the border.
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

int snowpack_level_fitting(const std::vector<SnowpackLevel> &levels, int dim)
{
  const int n = int(levels.size());
  int       l = 0;

  while (l < n - 1 && std::max(levels[l].z.shape.x, levels[l].z.shape.y) > dim)
    ++l;

  return l;
}

Array snowpack_restrict(const Array &array)
{
  const glm::ivec2 sf = array.shape;
  const glm::ivec2 sc = {(sf.x + 1) / 2, (sf.y + 1) / 2};
  Array            coarse(sc);

#pragma omp parallel for schedule(static)
  for (int j = 0; j < sc.y; ++j)
  {
    const int j0 = 2 * j;
    const int j1 = std::min(2 * j + 1, sf.y - 1);

    for (int i = 0; i < sc.x; ++i)
    {
      const int i0 = 2 * i;
      const int i1 = std::min(2 * i + 1, sf.x - 1);

      coarse(i, j) = 0.25f * (array(i0, j0) + array(i1, j0) + array(i0, j1) +
                              array(i1, j1));
    }
  }

  return coarse;
}

Array snowpack_prolong_ring(const Array &coarse_ring,
                            glm::ivec2   shape,
                            int          ratio)
{
  // The coarse level with a border ring repeating its border cells, so that
  // the interpolation never leaves the samples.
  Array padded = coarse_ring;
  fill_borders(padded);

  // Sample positions in the unit of the domain along each axis: the fine cell
  // k is centered on (k + 1/2) / n and the coarse cell m of the padded array
  // (border ring included) on (m - 1/2) ratio / n. The interpolation places
  // the k-th sample of an array at u_min + k (u_max - u_min) / n when it is
  // not pixel-centered.
  const glm::vec2 nf = glm::vec2(shape);
  const glm::vec2 np = glm::vec2(padded.shape);
  const float     r = float(ratio);

  const UvRect uv_coarse = {-0.5f * r / nf.x,
                            (np.x - 0.5f) * r / nf.x,
                            -0.5f * r / nf.y,
                            (np.y - 0.5f) * r / nf.y};
  const UvRect uv_fine = {0.5f / nf.x,
                          1.f + 0.5f / nf.x,
                          0.5f / nf.y,
                          1.f + 0.5f / nf.y};

  Array fine(shape);
  interpolate_array_bilinear(padded,
                             fine,
                             uv_coarse,
                             uv_fine,
                             false, // endpoint
                             false  // pixel_centered
  );

  return fine;
}

Array snowpack_prolong(const Array &coarse, glm::ivec2 shape, int ratio)
{
  return snowpack_prolong_ring(
      generate_buffered_array(coarse, {1, 1, 1, 1}, true),
      shape,
      ratio);
}

Array snowpack_prolong_to(const Array                      &array,
                          const std::vector<SnowpackLevel> &levels,
                          int                               from,
                          int                               to)
{
  Array out = array;

  for (int l = from - 1; l >= to; --l)
    out = snowpack_prolong(out, levels[l].z.shape);

  return out;
}

// A coarse cell that shed its snow because it is steep says nothing about the
// ledges it contains, and a coarse cell that kept its snow nothing about the
// small cliffs: the snow input of the fine level is therefore put back where
// the fine terrain can hold it, and the coarse solution only contributes what
// it moved (deposits, thinning near the edges).
void snowpack_prolong_state(const SnowpackLevel &coarse,
                            const SnowpackLevel &fine,
                            const Array         &s_coarse,
                            const Array         &r_coarse,
                            Array               &s_fine,
                            Array               &r_fine,
                            float                mu0,
                            float                c0)
{
  const glm::ivec2 sc = coarse.z.shape;
  const glm::ivec2 sf = fine.z.shape;

  // with a border ring, for the interpolation
  Array shed(sc + 2);  // loss explained by the steepness of the coarse cell
  Array moved(sc + 2); // everything else: deposits minus other losses

  {
    const float inv_mu_h = 1.f / (mu0 * coarse.h);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < sc.y; ++j)
      for (int i = 0; i < sc.x; ++i)
      {
        const float x = downhill_drop(coarse.z, i, j) * inv_mu_h;
        const float a = coarse.a(i, j);
        const float s = s_coarse(i + 1, j + 1);
        const float loss = std::max(a - s, 0.f);
        const float steep = std::max(a - snowpack_holding_depth(x, c0), 0.f);

        shed(i + 1, j + 1) = std::min(loss, steep);
        moved(i + 1, j + 1) = (s - a) + shed(i + 1, j + 1);
      }
  }

  const Array shed_f = snowpack_prolong_ring(shed, sf);
  const Array moved_f = snowpack_prolong_ring(moved, sf);
  const Array r_f = snowpack_prolong_ring(r_coarse, sf);

  s_fine = Array(sf + 2);
  r_fine = Array(sf + 2);

  const float inv_mu_h = 1.f / (mu0 * fine.h);
  const float ledge_depth = mu0 * fine.h;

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
      const float x = downhill_drop(fine.z, i, j) * inv_mu_h;
      const float a = fine.a(i, j);
      const float kept_coarse = a - shed_f(i, j);
      const float ledge = std::min(std::min(a, snowpack_holding_depth(x, c0)),
                                   kept_coarse + ledge_depth);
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
