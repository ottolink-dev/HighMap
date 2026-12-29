/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/carving.hpp"
#include "highmap/internal/radix_heap.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/constants.hpp"

namespace hmap
{

namespace
{

inline std::uint32_t float_key_clean(float f)
{
  return float_key((f == 0.f) ? 0.f : f);
}

// normal-only float stepping so -Ofast / FTZ-DAZ cannot collapse neighbors
inline float next_above_normal(float f)
{
  const float flt_min = std::numeric_limits<float>::min();

  if (std::fabs(f) < flt_min) return flt_min;
  if (f == -flt_min) return 0.f;

  return key_float(float_key(f) + 1u);
}

} // namespace

void relax_river_banks_monotonic(Array                    &z,
                                 const std::vector<int>   &seed_indices,
                                 float                     min_talus,
                                 float                     bank_talus,
                                 float                     shoulder_height,
                                 const Array              *p_noise_r,
                                 const std::vector<float> *p_seed_half_width,
                                 Array                    *p_river_mask)
{
  if (!validate_non_empty(z)) return;
  if (p_noise_r && !validate_same_shape(z, *p_noise_r)) return;
  if (seed_indices.empty())
  {
    if (p_river_mask) *p_river_mask = Array(z.shape, 0.f);
    return;
  }

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  const float eff_min_talus = std::max(min_talus, 0.f);
  const float eff_bank_talus = std::max(bank_talus, eff_min_talus);
  const float shoulder = std::max(shoulder_height, 0.f);
  const bool  use_shoulder = (shoulder > 0.f);
  const bool  use_width = (p_seed_half_width != nullptr &&
                          p_seed_half_width->size() == seed_indices.size());

  // only copy z_base when shoulder tapering or mask output needs it
  std::vector<float> z_base;
  if (use_shoulder || p_river_mask) z_base = z.vector;

  // pre-clamp spatial noise once instead of per neighbor visit
  std::vector<float> noise_scale;
  const float       *p_noise_scale = nullptr;

  if (p_noise_r)
  {
    const float *raw = p_noise_r->vector.data();
    noise_scale.resize(n);

    for (int i = 0; i < n; ++i)
      noise_scale[i] = std::clamp(1.f + raw[i], 0.25f, 2.f);

    p_noise_scale = noise_scale.data();
  }

  std::vector<float> dist_from_seed;
  std::vector<float> cell_half_width;

  if (use_width)
  {
    dist_from_seed.assign(n, std::numeric_limits<float>::max());
    cell_half_width.assign(n, 0.f);
  }

  auto          &z_wide = z.vector;
  RadixHeap<int> bank_heap;

  for (size_t s = 0; s < seed_indices.size(); ++s)
  {
    const int idx = seed_indices[s];
    bank_heap.push(float_key_clean(z_wide[idx]), idx);

    if (use_width)
    {
      dist_from_seed[idx] = 0.f;
      cell_half_width[idx] = std::max(0.f, (*p_seed_half_width)[s]);
    }
  }

  constexpr int   dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int   dy8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  constexpr float d8[8] = {1.f,
                           cte::sqrt2,
                           1.f,
                           cte::sqrt2,
                           1.f,
                           cte::sqrt2,
                           1.f,
                           cte::sqrt2};
  const int       off8[8] = {1,
                             nx + 1,
                             nx,
                             nx - 1,
                             -1,
                             -nx - 1,
                             -nx,
                             -nx + 1};

  auto relax_neighbor = [&](int j, float z_j, int i, float d)
  {
    if (z_wide[i] <= z_j) return;

    float local_bank = eff_bank_talus;

    if (use_shoulder)
    {
      const float u = std::max(0.f, z_base[i] - z_j);
      local_bank *= u / (u + shoulder);
    }

    if (p_noise_scale) local_bank *= p_noise_scale[i];

    float slope = local_bank;
    float dist_i = 0.f;
    float w_j = 0.f;

    if (use_width)
    {
      dist_i = dist_from_seed[j] + d;
      w_j = cell_half_width[j];

      if (w_j > 0.f && dist_i < w_j)
      {
        const float t = dist_i / w_j;
        slope = eff_min_talus + (local_bank - eff_min_talus) * (t * t);
      }
    }

    slope = std::max(slope, eff_min_talus);

    float cand = z_j + slope * d;
    if (cand <= z_j) cand = next_above_normal(z_j);

    if (cand < z_wide[i])
    {
      z_wide[i] = cand;

      if (use_width)
      {
        dist_from_seed[i] = dist_i;
        cell_half_width[i] = w_j;
      }

      bank_heap.push(float_key_clean(cand), i);
    }
  };

  while (!bank_heap.empty())
  {
    const auto [key, j] = bank_heap.pop();
    const float z_j = z_wide[j];

    if (key != float_key_clean(z_j)) continue;

    const int jy = j / nx;
    const int jx = j - jy * nx;

    if (jx > 0 && jx < nx - 1 && jy > 0 && jy < ny - 1)
    {
      for (int k = 0; k < 8; ++k)
        relax_neighbor(j, z_j, j + off8[k], d8[k]);
    }
    else
    {
      for (int k = 0; k < 8; ++k)
      {
        const int xx = jx + dx8[k];
        const int yy = jy + dy8[k];

        if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

        relax_neighbor(j, z_j, yy * nx + xx, d8[k]);
      }
    }
  }

  if (p_river_mask)
  {
    Array mask(z.shape, 0.f);
    float max_diff = 0.f;

    for (int i = 0; i < n; ++i)
    {
      const float diff = std::max(0.f, z_base[i] - z_wide[i]);
      mask.vector[i] = diff;
      if (diff > max_diff) max_diff = diff;
    }

    if (max_diff > 1e-6f)
    {
      const float inv = 1.f / max_diff;
      for (int i = 0; i < n; ++i)
        mask.vector[i] *= inv;
    }

    *p_river_mask = std::move(mask);
  }
}

} // namespace hmap
