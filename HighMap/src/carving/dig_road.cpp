/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/carving.hpp"
#include "highmap/geometry/bvh.hpp"
#include "highmap/geometry/graph.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/core.hpp"
#include "highmap/math/profiles.hpp"

namespace hmap
{

namespace
{

Segment2D make_road_segment(const Point &p0,
                            const Point &p1,
                            float        half_width_0,
                            float        half_width_1,
                            float        elevation_shift,
                            uint32_t     id)
{
  Segment2D seg;

  seg.p0 = glm::vec2(p0.x, p0.y);
  seg.p1 = glm::vec2(p1.x, p1.y);
  seg.v0 = p0.v + elevation_shift;
  seg.v1 = p1.v + elevation_shift;
  seg.s0 = half_width_0;
  seg.s1 = half_width_1;
  seg.id = id;
  seg.d = seg.p1 - seg.p0;

  const float len_sq = seg.d.x * seg.d.x + seg.d.y * seg.d.y;
  seg.inv_len_sq = (len_sq > 1e-12f) ? (1.f / len_sq) : 0.f;

  return seg;
}

void dig_road_segments(Array                        &z,
                       const std::vector<Segment2D> &segments,
                       float                         max_half_width,
                       float                         falloff_width,
                       RadialProfile                 radial_profile,
                       float                         radial_profile_parameter,
                       const Array                  *p_noise_r,
                       Array                        *p_mask,
                       int                           tile_size,
                       const UvRect                 &uv_rect)
{
  if (segments.empty())
  {
    if (p_mask) *p_mask = Array(z.shape, 0.f);
    return;
  }

  const float safe_falloff = std::max(0.f, falloff_width);
  float       max_falloff = safe_falloff;

  if (p_noise_r)
    max_falloff = std::max(0.f, safe_falloff * (1.f + p_noise_r->max()));

  const float max_extent = std::max(0.f, max_half_width) + max_falloff;

  if (max_extent <= 0.f)
  {
    if (p_mask) *p_mask = Array(z.shape, 0.f);
    return;
  }

  // --- Build 2D Bounding Volume Hierarchy (BVH) over road segments

  BVH2D bvh(segments, max_extent);

  AABB2D domain_aabb(uv_rect.u_min,
                     uv_rect.v_min,
                     uv_rect.u_max,
                     uv_rect.v_max);

  if (!bvh.root_bbox().overlaps(domain_aabb))
  {
    if (p_mask) *p_mask = Array(z.shape, 0.f);
    return;
  }

  // --- Tile spatial partitioning using BVH2D queries

  const glm::ivec2 &shape = z.shape;
  const float       dx = (uv_rect.u_max - uv_rect.u_min) / float(shape.x);
  const float       dy = (uv_rect.v_max - uv_rect.v_min) / float(shape.y);

  const int actual_tile_size = std::max(1, tile_size);
  const int num_tiles_x = (shape.x + actual_tile_size - 1) / actual_tile_size;
  const int num_tiles_y = (shape.y + actual_tile_size - 1) / actual_tile_size;
  const int total_tiles = num_tiles_x * num_tiles_y;

  std::vector<std::vector<uint32_t>> tile_segments(total_tiles);

#pragma omp parallel for schedule(static)
  for (int tile_idx = 0; tile_idx < total_tiles; ++tile_idx)
  {
    const int tx = tile_idx % num_tiles_x;
    const int ty = tile_idx / num_tiles_x;

    const float tile_xmin = uv_rect.u_min + float(tx * actual_tile_size) * dx;
    const float tile_xmax = uv_rect.u_min +
                            float(std::min((tx + 1) * actual_tile_size,
                                           shape.x)) *
                                dx;
    const float tile_ymin = uv_rect.v_min + float(ty * actual_tile_size) * dy;
    const float tile_ymax = uv_rect.v_min +
                            float(std::min((ty + 1) * actual_tile_size,
                                           shape.y)) *
                                dy;

    AABB2D tile_box(tile_xmin, tile_ymin, tile_xmax, tile_ymax);
    bvh.query_box(tile_box, tile_segments[tile_idx]);
  }

  // --- Carve flat roadbed and smooth embankment transition per tile

  auto profile_fct = get_radial_profile_function(radial_profile,
                                                 radial_profile_parameter);

  std::vector<float> xg, yg;
  grid_xy_vector(xg, yg, shape, uv_rect, false);

  Array mask;
  if (p_mask) mask = Array(shape, 0.f);

#pragma omp parallel for schedule(dynamic, 8)
  for (int tile_idx = 0; tile_idx < total_tiles; ++tile_idx)
  {
    const auto &segs = tile_segments[tile_idx];
    if (segs.empty()) continue;

    const int tx = tile_idx % num_tiles_x;
    const int ty = tile_idx / num_tiles_x;

    const int i_start = tx * actual_tile_size;
    const int i_end = std::min(i_start + actual_tile_size, shape.x);
    const int j_start = ty * actual_tile_size;
    const int j_end = std::min(j_start + actual_tile_size, shape.y);

    for (int j = j_start; j < j_end; ++j)
    {
      const float y = yg[j];

      for (int i = i_start; i < i_end; ++i)
      {
        const float x = xg[i];
        const float dr = p_noise_r ? (*p_noise_r)(i, j) : 0.f;
        const float eff_falloff = std::max(0.f, safe_falloff * (1.f + dr));

        float best_blend = 0.f;
        float z_w_sum = 0.f;
        float z_val_sum = 0.f;

        for (uint32_t seg_idx : segs)
        {
          const auto &seg = segments[seg_idx];
          const float qx = x - seg.p0.x;
          const float qy = y - seg.p0.y;

          const float t = std::clamp((qx * seg.d.x + qy * seg.d.y) *
                                         seg.inv_len_sq,
                                     0.f,
                                     1.f);

          const float proj_x = seg.p0.x + t * seg.d.x;
          const float proj_y = seg.p0.y + t * seg.d.y;

          const float dist = std::hypot(x - proj_x, y - proj_y);
          const float half_w = std::max(0.f, (1.f - t) * seg.s0 + t * seg.s1);
          const float total_extent = half_w + eff_falloff;

          if (total_extent <= 0.f || dist > total_extent) continue;

          float blend = 1.f;

          if (dist > half_w)
          {
            if (eff_falloff <= 1e-12f) continue;

            const float r = std::clamp((dist - half_w) / eff_falloff, 0.f, 1.f);
            blend = 1.f - profile_fct(r);
          }

          if (blend <= 0.f) continue;

          // smooth distance-weighted blending avoids abrupt seams at crossings
          // while preserving exact flat elevation along non-overlapping roads
          const float z_cand = (1.f - t) * seg.v0 + t * seg.v1;
          const float s = std::clamp(1.f - dist / total_extent, 0.f, 1.f);
          const float weight = blend * (s * s + 1e-4f);

          z_w_sum += weight;
          z_val_sum += weight * z_cand;

          if (blend > best_blend) best_blend = blend;
        }

        if (best_blend > 0.f && z_w_sum > 0.f)
        {
          const float z_ref = z_val_sum / z_w_sum;

          if (best_blend >= 1.f)
            z(i, j) = z_ref;
          else
            z(i, j) = lerp(z(i, j), z_ref, best_blend);

          if (p_mask) mask(i, j) = best_blend;
        }
      }
    }
  }

  if (p_mask) *p_mask = std::move(mask);
}

} // namespace

void dig_road(Array        &z,
              const Path   &path,
              float         width,
              float         falloff_width,
              float         elevation_shift,
              RadialProfile radial_profile,
              float         radial_profile_parameter,
              const Array  *p_noise_r,
              Array        *p_mask,
              int           tile_size,
              const UvRect &uv_rect)
{
  if (!validate_non_empty(z)) return;
  if (p_noise_r && !validate_same_shape(z, *p_noise_r)) return;

  if (path.empty())
  {
    if (p_mask) *p_mask = Array(z.shape, 0.f);
    return;
  }

  const float half_w = 0.5f * std::max(0.f, width);

  // --- Build road segments with constant width

  std::vector<Segment2D> segments;
  const size_t           npts = path.size();

  if (npts == 1)
  {
    segments.push_back(make_road_segment(path[0],
                                         path[0],
                                         half_w,
                                         half_w,
                                         elevation_shift,
                                         0));
  }
  else
  {
    segments.reserve(path.is_closed() ? npts : (npts - 1));

    for (size_t k = 0; k + 1 < npts; ++k)
    {
      segments.push_back(
          make_road_segment(path[k],
                            path[k + 1],
                            half_w,
                            half_w,
                            elevation_shift,
                            static_cast<uint32_t>(segments.size())));
    }

    if (path.is_closed())
    {
      segments.push_back(
          make_road_segment(path.back(),
                            path.front(),
                            half_w,
                            half_w,
                            elevation_shift,
                            static_cast<uint32_t>(segments.size())));
    }
  }

  dig_road_segments(z,
                    segments,
                    half_w,
                    falloff_width,
                    radial_profile,
                    radial_profile_parameter,
                    p_noise_r,
                    p_mask,
                    tile_size,
                    uv_rect);
}

void dig_road(Array        &z,
              const Graph  &graph,
              float         width,
              float         falloff_width,
              bool          scale_width_with_edge_weight,
              float         min_width_ratio,
              float         elevation_shift,
              RadialProfile radial_profile,
              float         radial_profile_parameter,
              const Array  *p_noise_r,
              Array        *p_mask,
              int           tile_size,
              const UvRect &uv_rect)
{
  if (!validate_non_empty(z)) return;
  if (p_noise_r && !validate_same_shape(z, *p_noise_r)) return;

  if (graph.empty() || graph.num_edges() == 0)
  {
    if (p_mask) *p_mask = Array(z.shape, 0.f);
    return;
  }

  const size_t n = graph.size();
  const auto  &edges = graph.get_edges();
  const float  base_width = std::max(0.f, width);

  // --- Compute continuous per-node road widths

  std::vector<float> node_widths(n, base_width);

  if (scale_width_with_edge_weight)
  {
    const float ratio_min = std::clamp(min_width_ratio, 0.f, 1.f);

    float w_min = std::numeric_limits<float>::infinity();
    float w_max = -std::numeric_limits<float>::infinity();

    for (const auto &edge : edges)
    {
      if (edge.u < 0 || static_cast<size_t>(edge.u) >= n || edge.v < 0 ||
          static_cast<size_t>(edge.v) >= n || edge.u == edge.v)
        continue;

      const float w = std::max(0.f, edge.weight);
      w_min = std::min(w_min, w);
      w_max = std::max(w_max, w);
    }

    const float w_range = w_max - w_min;

    std::vector<float>  width_sum(n, 0.f);
    std::vector<size_t> incident_count(n, 0);

    for (const auto &edge : edges)
    {
      if (edge.u < 0 || static_cast<size_t>(edge.u) >= n || edge.v < 0 ||
          static_cast<size_t>(edge.v) >= n || edge.u == edge.v)
        continue;

      const float w = std::max(0.f, edge.weight);
      const float t_w = (w_range > 1e-6f) ? ((w - w_min) / w_range) : 1.f;
      const float edge_width = base_width *
                               (ratio_min + (1.f - ratio_min) * t_w);

      width_sum[edge.u] += edge_width;
      incident_count[edge.u] += 1;

      width_sum[edge.v] += edge_width;
      incident_count[edge.v] += 1;
    }

    for (size_t i = 0; i < n; ++i)
    {
      if (incident_count[i] > 0)
        node_widths[i] = width_sum[i] / static_cast<float>(incident_count[i]);
      else
        node_widths[i] = 0.f;
    }
  }

  // --- Build road segments with interpolated endpoint half-widths

  std::vector<Segment2D> segments;
  segments.reserve(edges.size());

  float max_half_width = 0.f;

  for (const auto &edge : edges)
  {
    const int u = edge.u;
    const int v = edge.v;

    if (u < 0 || static_cast<size_t>(u) >= n || v < 0 ||
        static_cast<size_t>(v) >= n || u == v)
      continue;

    const float half_w0 = 0.5f * node_widths[u];
    const float half_w1 = 0.5f * node_widths[v];

    max_half_width = std::max({max_half_width, half_w0, half_w1});

    segments.push_back(
        make_road_segment(graph[u],
                          graph[v],
                          half_w0,
                          half_w1,
                          elevation_shift,
                          static_cast<uint32_t>(segments.size())));
  }

  dig_road_segments(z,
                    segments,
                    max_half_width,
                    falloff_width,
                    radial_profile,
                    radial_profile_parameter,
                    p_noise_r,
                    p_mask,
                    tile_size,
                    uv_rect);
}

} // namespace hmap
