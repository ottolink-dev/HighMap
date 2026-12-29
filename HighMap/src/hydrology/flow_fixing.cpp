/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <queue>
#include <vector>

#include "highmap/algebra.hpp"
#include "highmap/array.hpp"
#include "highmap/carving.hpp"
#include "highmap/filters.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/geometry/point.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/radix_heap.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/constants.hpp"
#include "highmap/math/profiles.hpp"

#include <unordered_map>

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

inline float next_below_normal(float f)
{
  const float flt_min = std::numeric_limits<float>::min();

  if (std::fabs(f) < flt_min) return -flt_min;
  if (f == flt_min) return 0.f;

  return key_float(float_key(f) - 1u);
}

inline float neighbor_distance(int i, int p, int nx)
{
  const int diff = (p > i) ? (p - i) : (i - p);
  return (diff == 1 || diff == nx) ? 1.f : cte::sqrt2;
}

} // namespace

Array flow_fixing_priority_flood(const Array        &z,
                                 float               riverbed_talus,
                                 float               carve_ratio,
                                 bool                order_depressions,
                                 bool                carve_riverbed,
                                 float               talus_riverbank,
                                 float               shoulder_height,
                                 const Array        *p_noise_r,
                                 const std::uint8_t *p_outlets,
                                 float               outlet_width,
                                 float               width_exponent)
{
  if (!validate_non_empty(z)) return Array();
  if (p_noise_r && !validate_same_shape(z, *p_noise_r)) return Array();

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  const float talus = std::max(riverbed_talus, 0.f);
  const float mix_carve = std::clamp(carve_ratio, 0.f, 1.f);

  // --- Build spanning forest rooted at boundary outlets

  constexpr int dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int dy8[8] = {0, 1, 1, 1, 0, -1, -1, -1};

  struct PitNode
  {
    float z;
    int   idx;

    bool operator>(const PitNode &other) const
    {
      return z > other.z;
    }
  };

  const auto &z_vec = z.vector;

  std::vector<std::uint8_t> closed(n, 0);
  std::vector<int>          parent(n, -1);
  std::vector<int>          order;
  order.reserve(n);

  RadixHeap<int>   outer_heap;
  std::vector<int> pit_fifo;
  size_t           pit_head = 0;

  std::priority_queue<PitNode, std::vector<PitNode>, std::greater<PitNode>>
      pit_heap;

  if (!order_depressions) pit_fifo.reserve(n);

  int seeded_count = 0;

  auto seed_outlet = [&](int idx)
  {
    if (closed[idx]) return;

    closed[idx] = 1;
    parent[idx] = idx;
    outer_heap.push(float_key_clean(z_vec[idx]), idx);
    ++seeded_count;
  };

  if (p_outlets)
  {
    for (int idx = 0; idx < n; ++idx)
      if (p_outlets[idx]) seed_outlet(idx);
  }
  else
  {
    for (int x = 0; x < nx; ++x)
    {
      seed_outlet(x);
      seed_outlet((ny - 1) * nx + x);
    }

    for (int y = 1; y < ny - 1; ++y)
    {
      seed_outlet(y * nx);
      seed_outlet(y * nx + nx - 1);
    }
  }

  if (seeded_count == 0) return z;

  float cur_spill = 0.f;
  bool  has_spill = false;

  while (true)
  {
    int c = -1;

    if (order_depressions)
    {
      if (!pit_heap.empty())
      {
        c = pit_heap.top().idx;
        pit_heap.pop();
      }
      else if (!outer_heap.empty())
      {
        c = outer_heap.pop().second;
        cur_spill = z_vec[c];
        has_spill = true;
      }
      else
      {
        break;
      }
    }
    else
    {
      if (pit_head < pit_fifo.size())
      {
        c = pit_fifo[pit_head++];
      }
      else if (!outer_heap.empty())
      {
        c = outer_heap.pop().second;
        cur_spill = z_vec[c];
        has_spill = true;
      }
      else
      {
        break;
      }
    }

    order.push_back(c);

    const int cx = c % nx;
    const int cy = c / nx;

    for (int k = 0; k < 8; ++k)
    {
      const int xx = cx + dx8[k];
      const int yy = cy + dy8[k];

      if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

      const int j = yy * nx + xx;

      if (closed[j]) continue;

      closed[j] = 1;
      parent[j] = c;

      const float z_j = z_vec[j];

      if (has_spill && z_j <= cur_spill)
      {
        if (order_depressions)
          pit_heap.push({z_j, j});
        else
          pit_fifo.push_back(j);
      }
      else
      {
        outer_heap.push(float_key_clean(z_j), j);
      }
    }
  }

  const int visited_count = static_cast<int>(order.size());

  // --- Enforce strict downstream monotonicity along the spanning forest

  Array zb = z;

  if (mix_carve >= 1.f)
  {
    // pure breach carving: leaf-to-root pass
    auto &zb_vec = zb.vector;

    for (int o = visited_count - 1; o >= 0; --o)
    {
      const int i = order[o];
      const int p = parent[i];

      if (p == i) continue;

      const float d = neighbor_distance(i, p, nx);
      const float z_i = zb_vec[i];
      const float max_z = std::min(z_i - talus * d, next_below_normal(z_i));

      if (zb_vec[p] > max_z) zb_vec[p] = max_z;
    }
  }
  else if (mix_carve <= 0.f)
  {
    // pure priority-flood filling: root-to-leaf pass
    auto &zb_vec = zb.vector;

    for (int o = 0; o < visited_count; ++o)
    {
      const int i = order[o];
      const int p = parent[i];

      if (p == i) continue;

      const float d = neighbor_distance(i, p, nx);
      const float z_p = zb_vec[p];
      const float min_z = std::max(z_p + talus * d, next_above_normal(z_p));

      if (zb_vec[i] < min_z) zb_vec[i] = min_z;
    }
  }
  else
  {
    // convex blend of fill and carve solutions on the same tree
    std::vector<float> z_fill = z_vec;
    std::vector<float> z_carve = z_vec;

    for (int o = 0; o < visited_count; ++o)
    {
      const int i = order[o];
      const int p = parent[i];

      if (p == i) continue;

      const float d = neighbor_distance(i, p, nx);
      const float z_p = z_fill[p];
      const float min_z = std::max(z_p + talus * d, next_above_normal(z_p));

      if (z_fill[i] < min_z) z_fill[i] = min_z;
    }

    for (int o = visited_count - 1; o >= 0; --o)
    {
      const int i = order[o];
      const int p = parent[i];

      if (p == i) continue;

      const float d = neighbor_distance(i, p, nx);
      const float z_i = z_carve[i];
      const float max_z = std::min(z_i - talus * d, next_below_normal(z_i));

      if (z_carve[p] > max_z) z_carve[p] = max_z;
    }

    auto       &zb_vec = zb.vector;
    const float mix_fill = 1.f - mix_carve;

    for (int i = 0; i < n; ++i)
      zb_vec[i] = mix_fill * z_fill[i] + mix_carve * z_carve[i];

    // final guard against float rounding creating ties between parent and child
    for (int o = 0; o < visited_count; ++o)
    {
      const int i = order[o];
      const int p = parent[i];

      if (p == i) continue;

      const float z_p = zb_vec[p];
      const float min_z = next_above_normal(z_p);

      if (zb_vec[i] < min_z) zb_vec[i] = min_z;
    }
  }

  // --- Optional monotonic bank widening

  if (carve_riverbed)
  {
    std::vector<int> seed_indices;
    const auto      &zb_vec = zb.vector;

    for (int idx = 0; idx < n; ++idx)
    {
      if (zb_vec[idx] < z_vec[idx]) seed_indices.push_back(idx);
    }

    std::vector<float> seed_half_width;

    if (outlet_width > 0.f && !seed_indices.empty())
    {
      // compute flow accumulation (drainage area) along the spanning tree
      std::vector<float> accum(n, 1.f);

      for (int o = visited_count - 1; o >= 0; --o)
      {
        const int i = order[o];
        const int p = parent[i];

        if (p != i) accum[p] += accum[i];
      }

      float max_accum = 0.f;
      for (int idx : seed_indices)
        if (accum[idx] > max_accum) max_accum = accum[idx];

      seed_half_width.resize(seed_indices.size(), 0.f);

      if (max_accum > 1e-6f)
      {
        const float inv_max_accum = 1.f / max_accum;
        const float w_exp = std::max(width_exponent, 0.f);

        for (size_t s = 0; s < seed_indices.size(); ++s)
        {
          const float norm = std::clamp(accum[seed_indices[s]] * inv_max_accum,
                                        0.f,
                                        1.f);
          seed_half_width[s] = outlet_width * std::pow(norm, w_exp);
        }
      }
    }

    relax_river_banks_monotonic(zb,
                                seed_indices,
                                talus,
                                talus_riverbank,
                                shoulder_height,
                                p_noise_r,
                                seed_half_width.empty() ? nullptr
                                                        : &seed_half_width);
  }

  return zb;
}

} // namespace hmap
