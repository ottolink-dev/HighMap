/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/radix_heap.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap
{

namespace
{

inline std::uint32_t float_key_clean(float f)
{
  return float_key((f == 0.f) ? 0.f : f);
}

} // namespace

void expand_talus(Array        &z,
                  const Array  &mask,
                  float         talus,
                  std::uint32_t seed,
                  int           ir,
                  float         noise_ratio)
{
  if (!validate_non_empty(z)) return;
  if (!validate_same_shape(z, mask)) return;

  const int   nx = z.shape.x;
  const int   ny = z.shape.y;
  const int   n = nx * ny;
  const bool  use_noise = (noise_ratio != 0.f);
  const float eff_talus = std::max(talus, 0.f);

  std::mt19937 gen(seed);

  // --- Expand the talus upward using a monotone radix heap

  std::vector<std::uint8_t> seeded(n, 0);
  RadixHeap<int>            heap;

  auto       &z_vec = z.vector;
  const auto &mask_vec = mask.vector;

  for (int idx = 0; idx < n; ++idx)
  {
    if (mask_vec[idx] != 0.f)
    {
      seeded[idx] = 1;
      heap.push(float_key_clean(z_vec[idx]), idx);
    }
  }

  // distances to the neighbors, computed once
  const int          nw = 2 * ir + 1;
  std::vector<float> dist(nw * nw);

  for (int s = -ir; s <= ir; ++s)
    for (int r = -ir; r <= ir; ++r)
      dist[(s + ir) * nw + r + ir] = static_cast<float>(std::hypot(r, s));

  while (!heap.empty())
  {
    const auto [key, idx0] = heap.pop();
    const float z0 = z_vec[idx0];

    if (key != float_key_clean(z0)) continue;

    const int j0 = idx0 / nx;
    const int i0 = idx0 - j0 * nx;

    for (int s = -ir; s <= ir; ++s)
    {
      const int nj = j0 + s;
      if (nj < 0 || nj >= ny) continue;

      const int row_off = nj * nx;
      const int dist_row = (s + ir) * nw + ir;

      for (int r = -ir; r <= ir; ++r)
      {
        if (r == 0 && s == 0) continue;

        const int ni = i0 + r;
        if (ni < 0 || ni >= nx) continue;

        const int idx_n = row_off + ni;

        float step = dist[dist_row + r] * eff_talus;

        if (use_noise)
        {
          const float rd = 2.f * std::generate_canonical<float, 16>(gen) - 1.f;
          step *= std::max(0.f, 1.f + noise_ratio * rd);
        }

        const float h = z0 + step;

        if (!seeded[idx_n] || h < z_vec[idx_n])
        {
          z_vec[idx_n] = h;
          seeded[idx_n] = 1;
          heap.push(float_key_clean(h), idx_n);
        }
      }
    }
  }
}

} // namespace hmap
