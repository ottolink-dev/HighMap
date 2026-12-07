/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap
{

void expand_talus(Array        &z,
                  const Array  &mask,
                  float         talus,
                  std::uint32_t seed,
                  int           ir,
                  float         noise_ratio)
{
  if (!validate_non_empty(z)) return;
  if (!validate_same_shape(z, mask)) return;

  // heap queue structure, the cell as its index in the array (a smaller
  // node for the heap, the order of the cells being unchanged)
  struct HeapNode
  {
    float         h;
    std::uint32_t k;

    bool operator<(const HeapNode &other) const
    {
      return h > other.h; // min-heap
    }
  };

  // params
  std::mt19937     gen(seed);
  const glm::ivec2 shape = z.shape;

  // ---  expand the talus upward

  // queue
  Array                 mask_copy = mask;
  std::vector<HeapNode> queue;
  queue.reserve(shape.x * shape.y / 8); // heuristic

  // initialize heap
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      if (mask_copy(i, j) != 0.f)
        queue.push_back({z(i, j), (std::uint32_t)(i + j * shape.x)});
    }

  std::make_heap(queue.begin(), queue.end());

  // distances to the neighbors, computed once
  const int          nw = 2 * ir + 1;
  std::vector<float> dist(nw * nw);

  for (int s = -ir; s <= ir; ++s)
    for (int r = -ir; r <= ir; ++r)
      dist[(s + ir) * nw + r + ir] = (float)std::hypot(r, s);

  // fill
  while (!queue.empty())
  {
    std::pop_heap(queue.begin(), queue.end());
    HeapNode current = queue.back();
    queue.pop_back();

    const int   i0 = current.k % shape.x;
    const int   j0 = current.k / shape.x;
    const float z0 = z(i0, j0);

    for (int s = -ir; s <= ir; ++s)
      for (int r = -ir; r <= ir; ++r)
      {
        if (r == 0 && s == 0) continue;

        const int ni = i0 + r;
        const int nj = j0 + s;

        if (ni < 0 || nj < 0 || ni >= shape.x - 1 || nj >= shape.y - 1)
          continue;

        const float rd = 2.f * std::generate_canonical<float, 16>(gen) - 1.f;
        const float h = z0 + dist[(s + ir) * nw + r + ir] * talus *
                                 (1.f + noise_ratio * rd);

        if (mask_copy(ni, nj))
        {
          z(ni, nj) = std::min(z(ni, nj), h);
        }
        else
        {
          z(ni, nj) = h;

          mask_copy(ni, nj) = 1.f;
          queue.push_back({h, (std::uint32_t)(ni + nj * shape.x)});
          std::push_heap(queue.begin(), queue.end());
        }
      }
  }

  extrapolate_borders(z, 1);
}

} // namespace hmap
