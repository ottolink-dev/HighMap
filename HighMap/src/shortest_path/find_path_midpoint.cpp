/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/geometry/point.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/multiscale/pyramid.hpp"

namespace hmap
{

namespace
{

// Sample array at level-0 continuous coordinates (x, y) via bilinear lookup on
// pyramid level `z_lvl`.
float sample_pyramid_level(const Array     &z_lvl,
                           const glm::ivec2 base_shape,
                           float            x,
                           float            y)
{
  const float u = (base_shape.x > 1)
                      ? std::clamp(x / float(base_shape.x - 1), 0.f, 1.f)
                      : 0.f;
  const float v = (base_shape.y > 1)
                      ? std::clamp(y / float(base_shape.y - 1), 0.f, 1.f)
                      : 0.f;

  const float gx = u * float(std::max(0, z_lvl.shape.x - 1));
  const float gy = v * float(std::max(0, z_lvl.shape.y - 1));

  const int i0 = std::clamp(int(std::floor(gx)), 0, z_lvl.shape.x - 1);
  const int j0 = std::clamp(int(std::floor(gy)), 0, z_lvl.shape.y - 1);
  const int i1 = std::min(i0 + 1, z_lvl.shape.x - 1);
  const int j1 = std::min(j0 + 1, z_lvl.shape.y - 1);

  const float fx = gx - float(i0);
  const float fy = gy - float(j0);

  const float v00 = z_lvl(i0, j0);
  const float v10 = z_lvl(i1, j0);
  const float v01 = z_lvl(i0, j1);
  const float v11 = z_lvl(i1, j1);

  const float v0 = v00 + fx * (v10 - v00);
  const float v1 = v01 + fx * (v11 - v01);
  return v0 + fy * (v1 - v0);
}

// Score candidate midpoint `p` between `pa` and `pb` using midpoint elevation
// plus integrated mean and max elevation along both half-segments (penalizing
// ridge crossings).
float score_candidate_midpoint(const Array     &z_lvl,
                               const glm::ivec2 base_shape,
                               const Point     &pa,
                               const Point     &pb,
                               const Point     &p)
{
  const float zp = sample_pyramid_level(z_lvl, base_shape, p.x, p.y);

  constexpr int n_seg_samples = 3;
  float         sum_seg = 0.f;
  float         max_seg = zp;

  for (int s = 1; s <= n_seg_samples; ++s)
  {
    const float t = float(s) / float(n_seg_samples + 1);

    const float v1 = sample_pyramid_level(z_lvl,
                                          base_shape,
                                          pa.x + t * (p.x - pa.x),
                                          pa.y + t * (p.y - pa.y));
    const float v2 = sample_pyramid_level(z_lvl,
                                          base_shape,
                                          p.x + t * (pb.x - p.x),
                                          p.y + t * (pb.y - p.y));

    sum_seg += v1 + v2;
    max_seg = std::max(max_seg, std::max(v1, v2));
  }

  const float mean_seg = sum_seg / float(2 * n_seg_samples);
  return 0.4f * zp + 0.4f * mean_seg + 0.2f * max_seg;
}

// Elastic snake relaxation: allow interior control points to slide transversely
// toward lower terrain while regularized by segment smoothness.
void helper_relax_midpoint_path(std::vector<glm::ivec2> &idx,
                                const Array             &z_lvl,
                                const glm::ivec2         base_shape,
                                float                    z_span,
                                int                      passes = 2)
{
  if (idx.size() < 3) return;

  const float inv_span = (z_span > 1e-7f) ? (1.f / z_span) : 0.f;

  for (int pass = 0; pass < passes; ++pass)
  {
    for (size_t k = 1; k + 1 < idx.size(); ++k)
    {
      const glm::vec2 prev(float(idx[k - 1].x), float(idx[k - 1].y));
      const glm::vec2 curr(float(idx[k].x), float(idx[k].y));
      const glm::vec2 next(float(idx[k + 1].x), float(idx[k + 1].y));

      const glm::vec2 chord = next - prev;
      const float     chord_len = glm::length(chord);
      if (chord_len < 2.f) continue;

      const glm::vec2 normal(-chord.y / chord_len, chord.x / chord_len);
      const glm::vec2 mid = 0.5f * (prev + next);
      const float     search_rad = std::max(1.f, 0.15f * chord_len);

      glm::vec2 best_pt = curr;
      float     best_cost = std::numeric_limits<float>::infinity();

      constexpr int n_samples = 7;
      for (int s = 0; s < n_samples; ++s)
      {
        const float u = -1.f + 2.f * (float(s) / float(n_samples - 1));
        glm::vec2   cand = curr + normal * (u * search_rad);
        cand.x = std::clamp(cand.x, 0.f, float(base_shape.x - 1));
        cand.y = std::clamp(cand.y, 0.f, float(base_shape.y - 1));

        const float val = sample_pyramid_level(z_lvl,
                                               base_shape,
                                               cand.x,
                                               cand.y) *
                          inv_span;
        const float disp = glm::length(cand - mid) / chord_len;
        const float cost = val + 0.15f * disp * disp;

        if (cost < best_cost)
        {
          best_cost = cost;
          best_pt = cand;
        }
      }

      glm::ivec2 snapped(int(std::round(best_pt.x)),
                         int(std::round(best_pt.y)));
      snapped.x = std::clamp(snapped.x, 0, base_shape.x - 1);
      snapped.y = std::clamp(snapped.y, 0, base_shape.y - 1);

      if (snapped != idx[k - 1] && snapped != idx[k + 1]) idx[k] = snapped;
    }
  }
}

Point helper_pick_lowest(const Point     &pa,
                         const Point     &pb,
                         const Array     &z_lvl,
                         const glm::ivec2 base_shape,
                         float            max_offset,
                         int              steps)
{
  // midpoint
  Point pm(0.5f * (pa.x + pb.x), 0.5f * (pa.y + pb.y));

  // direction
  float dx = pb.x - pa.x;
  float dy = pb.y - pa.y;
  float len = std::sqrt(dx * dx + dy * dy);

  if (len < 1e-5f) return pm;

  // normalized perpendicular
  float px = -dy / len;
  float py = dx / len;

  // initialize with midpoint
  Point best_pt = pm;
  float best_val = score_candidate_midpoint(z_lvl, base_shape, pa, pb, pm);

  // ensure valid steps
  steps = std::max(steps, 1);

  // sample along perpendicular
  for (int s = 0; s <= steps; ++s)
  {
    float t = -max_offset + (2.f * max_offset) * (float(s) / float(steps));

    Point p(std::clamp(pm.x + px * t, 0.f, float(base_shape.x - 1)),
            std::clamp(pm.y + py * t, 0.f, float(base_shape.y - 1)));

    float val = score_candidate_midpoint(z_lvl, base_shape, pa, pb, p);

    if (val < best_val)
    {
      best_val = val;
      best_pt = p;
    }
  }

  return best_pt;
}

} // namespace

std::vector<glm::ivec2> find_path_midpoint(const Array &z,
                                           glm::ivec2   ij_start,
                                           glm::ivec2   ij_end,
                                           float        offset_ratio,
                                           int          max_it,
                                           int          steps)
{
  if (!validate_non_empty(z)) return {};

  const glm::ivec2 &shape = z.shape;
  const glm::vec2   z_range = z.range();
  const float       z_span = z_range.y - z_range.x;

  // --- build smoothed pyramid for coarse-to-fine scale-matched sampling

  const ArrayPyramid z_pyr = ArrayPyramid::build(z, 16, PyramidMode::MEAN, 8);
  const int          max_lvl = std::max(0, z_pyr.size() - 1);

  // --- adaptive number of iterations if not provided

  float dist = glm::length(glm::vec2(ij_end - ij_start));

  if (max_it == 0) max_it = int(std::ceil(std::log2(std::max(dist, 1.f))));

  int iterations = std::clamp(max_it, 2, 14);

  // --- midpoint subdivision with scale-matched scoring and relaxation

  std::vector<glm::ivec2> idx;
  idx.push_back(ij_start);
  idx.push_back(ij_end);

  for (int it = 0; it < iterations; ++it)
  {
    std::vector<glm::ivec2> new_idx;
    new_idx.reserve(idx.size() * 2);

    bool  any_subdivided = false;
    float mean_seg_len = 0.f;
    int   seg_count = 0;

    for (size_t k = 0; k < idx.size() - 1; ++k)
    {
      const glm::ivec2 &a = idx[k];
      const glm::ivec2 &b = idx[k + 1];

      new_idx.push_back(a);

      // skip if already adjacent pixels (8-neighborhood)
      if (std::max(std::abs(a.x - b.x), std::abs(a.y - b.y)) <= 1) continue;

      Point pa(float(a.x), float(a.y));
      Point pb(float(b.x), float(b.y));

      // adaptive offset and pyramid level based on segment length
      float seg_len = glm::length(glm::vec2(b - a));
      float max_offset = offset_ratio * seg_len;
      mean_seg_len += seg_len;
      ++seg_count;

      int lvl = std::clamp(
          int(std::floor(std::log2(std::max(1.f, seg_len / 8.f)))),
          0,
          max_lvl);

      Point best = helper_pick_lowest(pa,
                                      pb,
                                      z_pyr[lvl],
                                      shape,
                                      max_offset,
                                      steps);

      // convert to grid
      glm::ivec2 ij(int(std::round(best.x)), int(std::round(best.y)));

      ij.x = std::clamp(ij.x, 0, shape.x - 1);
      ij.y = std::clamp(ij.y, 0, shape.y - 1);

      // avoid duplicates
      if (ij != new_idx.back() && ij != b)
      {
        new_idx.push_back(ij);
        any_subdivided = true;
      }
    }

    new_idx.push_back(idx.back());

    // early exit if stabilized or no segment needed subdivision
    if (!any_subdivided || new_idx.size() == idx.size()) break;

    idx = std::move(new_idx);

    // relax interior points at matching pyramid scale
    if (seg_count > 0)
    {
      float avg_len = mean_seg_len / float(seg_count);
      int   relax_lvl = std::clamp(
          int(std::floor(std::log2(std::max(1.f, avg_len / 8.f)))),
          0,
          max_lvl);
      helper_relax_midpoint_path(idx, z_pyr[relax_lvl], shape, z_span, 2);
    }
  }

  return idx;
}

void find_path_midpoint(const Array      &z,
                        glm::ivec2        ij_start,
                        glm::ivec2        ij_end,
                        std::vector<int> &i_path,
                        std::vector<int> &j_path,
                        float             offset_ratio,
                        int               max_it,
                        int               steps)
{
  std::vector<glm::ivec2> indices = find_path_midpoint(z,
                                                       ij_start,
                                                       ij_end,
                                                       offset_ratio,
                                                       max_it,
                                                       steps);

  i_path.clear();
  j_path.clear();
  i_path.reserve(indices.size());
  j_path.reserve(indices.size());

  for (const auto &p : indices)
  {
    i_path.push_back(p.x);
    j_path.push_back(p.y);
  }
}

Path find_path_midpoint(const Array  &z,
                        glm::ivec2    ij_start,
                        glm::ivec2    ij_end,
                        const UvRect &uv_rect,
                        float         offset_ratio,
                        int           max_it,
                        int           steps)
{
  if (!validate_non_empty(z)) return Path();

  std::vector<glm::ivec2> indices = find_path_midpoint(z,
                                                       ij_start,
                                                       ij_end,
                                                       offset_ratio,
                                                       max_it,
                                                       steps);

  std::vector<Point> points;
  points.reserve(indices.size());

  const float lx = uv_rect.u_max - uv_rect.u_min;
  const float ly = uv_rect.v_max - uv_rect.v_min;
  const float denom_x = (z.shape.x > 1) ? float(z.shape.x - 1) : 1.f;
  const float denom_y = (z.shape.y > 1) ? float(z.shape.y - 1) : 1.f;

  for (const auto &p : indices)
  {
    float px = (float(p.x) / denom_x) * lx + uv_rect.u_min;
    float py = (float(p.y) / denom_y) * ly + uv_rect.v_min;
    float pv = z(p);

    points.emplace_back(px, py, pv);
  }

  return Path(points);
}

} // namespace hmap
