/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap
{

void fill_talus(Array        &z,
                const Array  &talus,
                std::uint32_t seed,
                int           ir,
                float         noise_ratio,
                const Array  *p_seed_mask)
{
  if (!validate_non_empty(z)) return;
  if (!validate_same_shape(z, talus)) return;
  if (p_seed_mask && !validate_same_shape(z, *p_seed_mask)) return;

  std::mt19937                          gen(seed);
  std::uniform_real_distribution<float> dis(1.f - noise_ratio,
                                            1.f + noise_ratio);
  // local node type, the cell as its index in the array (a smaller node for
  // the heap, the order of the cells being unchanged)
  struct Node
  {
    float         h;
    std::uint32_t k;

    bool operator<(const Node &other) const
    {
      return h < other.h; // max-heap
    }
  };

  const int nx = z.shape.x;
  const int ny = z.shape.y;

  std::vector<Node> queue;
  queue.reserve(nx * ny);

  // build initial heap
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      if (!p_seed_mask || (*p_seed_mask)(i, j))
        queue.push_back({z(i, j), (std::uint32_t)(i + j * nx)});

  std::make_heap(queue.begin(), queue.end());

  // distances to the neighbors, computed once
  const int          nw = 2 * ir + 1;
  std::vector<float> dist(nw * nw);

  for (int s = -ir; s <= ir; ++s)
    for (int r = -ir; r <= ir; ++r)
      dist[(s + ir) * nw + r + ir] = (float)std::hypot(r, s);

  // talus propagation
  while (!queue.empty())
  {
    std::pop_heap(queue.begin(), queue.end());
    const Node current = queue.back();
    queue.pop_back();

    const int   ci = current.k % nx;
    const int   cj = current.k / nx;
    const float base = z(ci, cj);
    const float talus_ref = talus(ci, cj);

    for (int s = -ir; s <= ir; ++s)
      for (int r = -ir; r <= ir; ++r)
      {
        if (r == 0 && s == 0) continue;

        const int p = ci + r;
        const int q = cj + s;

        if (p < 0 || p > nx - 1 || q < 0 || q > ny - 1) continue;

        const float rd = dis(gen);
        const float h = base - dist[(s + ir) * nw + r + ir] * talus_ref * rd;

        if (h > z(p, q))
        {
          z(p, q) = h;
          queue.push_back({h, (std::uint32_t)(p + q * nx)});
          std::push_heap(queue.begin(), queue.end());
        }
      }
  }
}

void fill_talus(Array        &z,
                float         talus,
                std::uint32_t seed,
                int           ir,
                float         noise_ratio,
                const Array  *p_seed_mask)
{
  if (!validate_non_empty(z)) return;
  if (p_seed_mask && !validate_same_shape(z, *p_seed_mask)) return;

  fill_talus(z, Array(z.shape, talus), seed, ir, noise_ratio, p_seed_mask);
}

} // namespace hmap
