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
#include "highmap/geometry/graph.hpp"
#include "highmap/internal/radix_heap.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/constants.hpp"
#include "highmap/math/core.hpp"
#include "highmap/math/profiles.hpp"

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

// fast deterministic per-cell hash in [-1, 1] for talus roughness
inline float cell_noise_signed(int idx, std::uint32_t seed)
{
  std::uint32_t h = static_cast<std::uint32_t>(idx) * 747796405u +
                    seed * 2891336453u + 277803737u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;

  constexpr float inv = 1.f / 8388607.5f;
  return static_cast<float>(h >> 8u) * inv - 1.f;
}

void carve_river_bounded_talus(Array                    &z,
                               const std::vector<int>   &seed_indices,
                               const std::vector<float> &seed_z,
                               const std::vector<float> &seed_radius,
                               float                     talus,
                               std::uint32_t             seed,
                               float                     talus_noise_ratio,
                               const RadialProfileLut   &profile_lut,
                               Array                    *p_river_mask)
{
  if (seed_indices.empty()) return;

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  const float bank_talus = std::max(talus, 0.f);
  const bool  use_noise = (talus_noise_ratio > 0.f);

  constexpr float flt_max = std::numeric_limits<float>::max();

  std::vector<float>        z_bed(n, flt_max);
  std::vector<float>        dist_from_seed(n, flt_max);
  std::vector<float>        cell_radius(n, 0.f);
  std::vector<std::uint8_t> is_seeded(n, 0);

  RadixHeap<int> heap;

  std::vector<int> unique_seeds;
  unique_seeds.reserve(seed_indices.size());

  for (size_t s = 0; s < seed_indices.size(); ++s)
  {
    const int   idx = seed_indices[s];
    const float zs = seed_z[s];
    const float rad = std::max(0.f, seed_radius[s]);

    if (!is_seeded[idx])
    {
      is_seeded[idx] = 1;
      unique_seeds.push_back(idx);
      z_bed[idx] = zs;
      dist_from_seed[idx] = 0.f;
      cell_radius[idx] = rad;
    }
    else
    {
      if (zs < z_bed[idx]) z_bed[idx] = zs;
      if (rad > cell_radius[idx]) cell_radius[idx] = rad;
    }
  }

  for (int idx : unique_seeds)
    heap.push(float_key_clean(z_bed[idx]), idx);

  std::vector<std::uint8_t> visited(n, 0);

  constexpr int   dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int   dy8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  constexpr float d8[8] =
      {1.f, cte::sqrt2, 1.f, cte::sqrt2, 1.f, cte::sqrt2, 1.f, cte::sqrt2};
  const int off8[8] = {1, nx + 1, nx, nx - 1, -1, -nx - 1, -nx, -nx + 1};

  auto &z_vec = z.vector;

  Array  river_mask;
  float *p_mask_vec = nullptr;

  if (p_river_mask)
  {
    river_mask = Array(z.shape, 0.f);
    p_mask_vec = river_mask.vector.data();
  }

  auto relax_neighbor = [&](int j, float z_j, int i, float d)
  {
    const float rad_j = cell_radius[j];
    const float dist_i = dist_from_seed[j] + d;

    if (rad_j <= 0.f || dist_i >= rad_j) return;

    float slope = bank_talus;

    if (use_noise)
    {
      const float rd = cell_noise_signed(i, seed);
      slope *= std::max(0.1f, 1.f + talus_noise_ratio * rd);
    }

    float cand = z_j + slope * d;
    if (cand <= z_j) cand = next_above_normal(z_j);

    if (cand < z_bed[i])
    {
      z_bed[i] = cand;
      dist_from_seed[i] = dist_i;
      cell_radius[i] = rad_j;
      heap.push(float_key_clean(cand), i);
    }
    else if (dist_i < dist_from_seed[i] && rad_j >= cell_radius[i])
    {
      dist_from_seed[i] = dist_i;
      cell_radius[i] = rad_j;
    }
  };

  while (!heap.empty())
  {
    const auto [key, j] = heap.pop();
    const float z_j = z_bed[j];

    if (visited[j] || key != float_key_clean(z_j)) continue;
    visited[j] = 1;

    const float rad_j = cell_radius[j];

    if (rad_j > 0.f)
    {
      const float r = dist_from_seed[j] / rad_j;

      if (r < 1.f)
      {
        const float profile_t = profile_lut.eval(r);
        const float orig_z = z_vec[j];
        const float candidate_z = lerp(z_j, orig_z, profile_t);

        if (candidate_z < orig_z) z_vec[j] = candidate_z;

        if (p_mask_vec)
        {
          const float weight = 1.f - profile_t;
          if (weight > p_mask_vec[j]) p_mask_vec[j] = weight;
        }
      }
    }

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

  if (p_river_mask) *p_river_mask = std::move(river_mask);
}

} // namespace

void carve_river(Array        &z,
                 const Graph  &graph,
                 float         talus,
                 float         outlet_width,
                 float         headwater_width,
                 float         width_exponent,
                 float         depth,
                 float         depth_exponent,
                 std::uint32_t seed,
                 float         talus_noise_ratio,
                 RadialProfile radial_profile,
                 float         radial_profile_parameter,
                 Array        *p_river_mask,
                 const UvRect &uv_rect)
{
  if (!validate_non_empty(z)) return;
  if (graph.empty() || graph.num_edges() == 0) return;

  const size_t n = graph.size();
  const auto  &edges = graph.get_edges();

  // --- Compute flow accumulation and per-node widths / depths

  std::vector<float> accum = graph.compute_flow_accumulation();

  float max_accum = 0.f;
  for (float a : accum)
    if (a > max_accum) max_accum = a;

  const float min_w = std::max(0.f, headwater_width);
  const float max_w = std::max(min_w, outlet_width);

  if (max_w <= 0.f) return;

  std::vector<float> node_widths(n, min_w);
  std::vector<float> node_depths(n, depth);

  for (size_t i = 0; i < n; ++i)
  {
    float norm = (max_accum > 1e-6f) ? (accum[i] / max_accum) : 0.f;
    norm = std::clamp(norm, 0.f, 1.f);

    const float w_factor = std::pow(norm, width_exponent);
    node_widths[i] = min_w + (max_w - min_w) * w_factor;

    const float d_factor = (depth_exponent > 0.f)
                               ? std::pow(norm, depth_exponent)
                               : 1.f;
    node_depths[i] = depth * std::max(0.1f, d_factor);
  }

  // --- Rasterize graph segments into riverbed seeds

  const glm::ivec2 &shape = z.shape;
  const int         nx = shape.x;
  const int         ny = shape.y;

  const float lx = uv_rect.u_max - uv_rect.u_min;
  const float ly = uv_rect.v_max - uv_rect.v_min;
  const float ppu = std::max(static_cast<float>(nx) / lx,
                             static_cast<float>(ny) / ly);

  const float ai = static_cast<float>(nx - 1) / lx;
  const float bi = -uv_rect.u_min * ai;
  const float aj = static_cast<float>(ny - 1) / ly;
  const float bj = -uv_rect.v_min * aj;

  std::vector<int>   seed_indices;
  std::vector<float> seed_z;
  std::vector<float> seed_radius;

  for (const auto &edge : edges)
  {
    const int u = edge.u;
    const int v = edge.v;

    if (u < 0 || static_cast<size_t>(u) >= n || v < 0 ||
        static_cast<size_t>(v) >= n || u == v)
      continue;

    const float vu = graph[u].v;
    const float vv = graph[v].v;

    int from = u;
    int to = v;

    if (vu < vv || (vu == vv && u > v))
    {
      from = v;
      to = u;
    }

    const auto &p0 = graph[from];
    const auto &p1 = graph[to];

    const float dx_seg = p1.x - p0.x;
    const float dy_seg = p1.y - p0.y;
    const float seg_len = std::hypot(dx_seg, dy_seg);
    const int   npixels = static_cast<int>(std::ceil(seg_len * ppu)) + 1;

    const float v0 = p0.v - node_depths[from];
    const float v1 = p1.v - node_depths[to];
    const float r0 = node_widths[from] * ppu;
    const float r1 = node_widths[to] * ppu;

    for (int k = 0; k < npixels; ++k)
    {
      const float t = (npixels > 1) ? (static_cast<float>(k) /
                                       static_cast<float>(npixels - 1))
                                    : 0.f;

      const float px = p0.x + t * dx_seg;
      const float py = p0.y + t * dy_seg;
      const float pz = (1.f - t) * v0 + t * v1;
      const float pr = (1.f - t) * r0 + t * r1;

      const int pi = static_cast<int>(std::round(ai * px + bi));
      const int pj = static_cast<int>(std::round(aj * py + bj));

      if (pi >= 0 && pi < nx && pj >= 0 && pj < ny)
      {
        seed_indices.push_back(pj * nx + pi);
        seed_z.push_back(pz);
        seed_radius.push_back(pr);
      }
    }
  }

  if (seed_indices.empty())
  {
    if (p_river_mask) *p_river_mask = Array(shape, 0.f);
    return;
  }

  // --- Bounded RadixHeap talus expansion and radial-profile blending

  RadialProfileLut profile_lut;
  profile_lut.init(
      get_radial_profile_function(radial_profile, radial_profile_parameter));

  carve_river_bounded_talus(z,
                            seed_indices,
                            seed_z,
                            seed_radius,
                            talus,
                            seed,
                            talus_noise_ratio,
                            profile_lut,
                            p_river_mask);
}

} // namespace hmap
