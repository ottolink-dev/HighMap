/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap
{

glm::ivec2 pick_boundary_cell(const Array   &z,
                              DomainBoundary boundary,
                              std::uint32_t  seed,
                              bool           favor_boundary_center,
                              bool           favor_lower_elevation,
                              bool           favor_sinks)
{
  if (!validate_non_empty(z)) return glm::ivec2(0, 0);

  const int nx = z.shape.x;
  const int ny = z.shape.y;

  // --- candidate cells

  std::vector<glm::ivec2> cells;

  switch (boundary)
  {
  case BOUNDARY_LEFT:
  {
    int i = 0;
    cells.reserve(ny);
    for (int j = 0; j < ny; ++j)
      cells.emplace_back(i, j);
  }
  break;

  case BOUNDARY_RIGHT:
  {
    int i = nx - 1;
    cells.reserve(ny);
    for (int j = 0; j < ny; ++j)
      cells.emplace_back(i, j);
  }
  break;

  case BOUNDARY_BOTTOM:
  {
    int j = 0;
    cells.reserve(nx);
    for (int i = 0; i < nx; ++i)
      cells.emplace_back(i, j);
  }
  break;

  case BOUNDARY_TOP:
  {
    int j = ny - 1;
    cells.reserve(nx);
    for (int i = 0; i < nx; ++i)
      cells.emplace_back(i, j);
  }
  break;
  }

  const size_t ncells = cells.size();
  if (ncells == 0) return glm::ivec2(0, 0);
  if (ncells == 1) return cells[0];

  // --- boundary-local elevation range

  float min_z = z(cells[0]);
  float max_z = min_z;

  for (size_t k = 1; k < ncells; ++k)
  {
    float v = z(cells[k]);
    min_z = std::min(min_z, v);
    max_z = std::max(max_z, v);
  }

  const float delta = max_z - min_z;

  // --- compute weights

  std::vector<float> weights(ncells, 1.f);

  for (size_t k = 0; k < ncells; ++k)
  {
    if (favor_boundary_center)
    {
      float t = float(k) / float(ncells - 1);
      weights[k] *= 4.f * t * (1.f - t);
    }

    if (favor_lower_elevation && delta > 1e-7f)
    {
      float z_norm = (z(cells[k]) - min_z) / delta;
      weights[k] *= std::exp(-6.f * z_norm);
    }

    if (favor_sinks)
    {
      float center = z(cells[k]);
      float left = (k > 0) ? z(cells[k - 1]) : center;
      float right = (k + 1 < ncells) ? z(cells[k + 1]) : center;

      if (center <= left && center <= right) weights[k] *= 4.f;
    }
  }

  // --- fallback if all weights vanished

  float sum_w = 0.f;
  for (float w : weights)
    sum_w += w;

  if (sum_w <= 1e-7f) return cells[ncells / 2];

  // --- pick the cell

  std::mt19937                    gen(seed);
  std::discrete_distribution<int> dist(weights.begin(), weights.end());
  int                             idx = dist(gen);

  return cells[idx];
}

} // namespace hmap
