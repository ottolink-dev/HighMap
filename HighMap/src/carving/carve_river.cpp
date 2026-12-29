/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/carving.hpp"
#include "highmap/geometry/graph.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap
{

void carve_river(Array        &z,
                 const Graph  &graph,
                 float         talus,
                 float         outlet_width,
                 float         headwater_width,
                 float         width_exponent,
                 float         depth,
                 float         depth_exponent,
                 float         shoulder_height,
                 const Array  *p_noise_r,
                 Array        *p_river_mask,
                 const UvRect &uv_rect)
{
  if (!validate_non_empty(z)) return;
  if (p_noise_r && !validate_same_shape(z, *p_noise_r)) return;
  if (graph.empty() || graph.num_edges() == 0)
  {
    if (p_river_mask) *p_river_mask = Array(z.shape, 0.f);
    return;
  }

  const size_t n = graph.size();
  const auto  &edges = graph.get_edges();

  // --- Compute flow accumulation and per-node widths / depths

  std::vector<float> accum = graph.compute_flow_accumulation();

  float max_accum = 0.f;
  for (float a : accum)
    if (a > max_accum) max_accum = a;

  const float min_w = std::max(0.f, headwater_width);
  const float max_w = std::max(min_w, outlet_width);

  if (max_w <= 0.f)
  {
    if (p_river_mask) *p_river_mask = Array(z.shape, 0.f);
    return;
  }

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
  const int         num_cells = nx * ny;

  const float lx = uv_rect.u_max - uv_rect.u_min;
  const float ly = uv_rect.v_max - uv_rect.v_min;
  const float ppu = std::max(static_cast<float>(nx) / lx,
                             static_cast<float>(ny) / ly);

  const float ai = static_cast<float>(nx - 1) / lx;
  const float bi = -uv_rect.u_min * ai;
  const float aj = static_cast<float>(ny - 1) / ly;
  const float bj = -uv_rect.v_min * aj;

  auto &z_vec = z.vector;

  std::vector<std::uint8_t> is_seeded(num_cells, 0);
  std::vector<float>        seed_width_map(num_cells, 0.f);
  std::vector<int>          seed_indices;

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
    const float w0 = node_widths[from] * ppu;
    const float w1 = node_widths[to] * ppu;

    for (int k = 0; k < npixels; ++k)
    {
      const float t = (npixels > 1) ? (static_cast<float>(k) /
                                       static_cast<float>(npixels - 1))
                                    : 0.f;

      const float px = p0.x + t * dx_seg;
      const float py = p0.y + t * dy_seg;
      const float pz = (1.f - t) * v0 + t * v1;
      const float pw = (1.f - t) * w0 + t * w1;

      const int pi = static_cast<int>(std::round(ai * px + bi));
      const int pj = static_cast<int>(std::round(aj * py + bj));

      if (pi >= 0 && pi < nx && pj >= 0 && pj < ny)
      {
        const int idx = pj * nx + pi;

        if (!is_seeded[idx])
        {
          is_seeded[idx] = 1;
          seed_indices.push_back(idx);
          seed_width_map[idx] = pw;
        }
        else if (pw > seed_width_map[idx])
        {
          seed_width_map[idx] = pw;
        }

        if (pz < z_vec[idx]) z_vec[idx] = pz;
      }
    }
  }

  if (seed_indices.empty())
  {
    if (p_river_mask) *p_river_mask = Array(shape, 0.f);
    return;
  }

  std::vector<float> seed_half_width(seed_indices.size(), 0.f);
  for (size_t s = 0; s < seed_indices.size(); ++s)
    seed_half_width[s] = seed_width_map[seed_indices[s]];

  // --- Monotonic bank widening from riverbed seeds

  relax_river_banks_monotonic(z,
                              seed_indices,
                              0.f,
                              talus,
                              shoulder_height,
                              p_noise_r,
                              &seed_half_width,
                              p_river_mask);
}

} // namespace hmap
