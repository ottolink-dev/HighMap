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

#include "highmap/hydrology/river_network.hpp"
#include "highmap/internal/validation.hpp"

#include <unordered_map>

namespace hmap
{

namespace
{

struct ReachVertex
{
  float x = 0.f;
  float y = 0.f;
  float z = 0.f;
  float area = 0.f;
};

inline glm::vec2 cell_to_uv(int cell_idx, int nx, int ny, const UvRect &uv_rect)
{
  const int   i = cell_idx % nx;
  const int   j = cell_idx / nx;
  const float fx = (nx > 1) ? static_cast<float>(i) / static_cast<float>(nx - 1)
                            : 0.f;
  const float fy = (ny > 1) ? static_cast<float>(j) / static_cast<float>(ny - 1)
                            : 0.f;

  return {uv_rect.u_min + (uv_rect.u_max - uv_rect.u_min) * fx,
          uv_rect.v_min + (uv_rect.v_max - uv_rect.v_min) * fy};
}

inline glm::ivec2 uv_to_cell(glm::vec2     xy,
                             int           nx,
                             int           ny,
                             const UvRect &uv_rect)
{
  const float lx = uv_rect.u_max - uv_rect.u_min;
  const float ly = uv_rect.v_max - uv_rect.v_min;

  const float u = (lx > 0.f) ? (xy.x - uv_rect.u_min) / lx : 0.f;
  const float v = (ly > 0.f) ? (xy.y - uv_rect.v_min) / ly : 0.f;

  const int i = std::clamp(static_cast<int>(std::round(u * (nx - 1))),
                           0,
                           nx - 1);
  const int j = std::clamp(static_cast<int>(std::round(v * (ny - 1))),
                           0,
                           ny - 1);

  return {i, j};
}

void douglas_peucker_mark(const std::vector<ReachVertex> &pts,
                          size_t                          first,
                          size_t                          last,
                          float                           tol2,
                          const Array                    &z,
                          const UvRect                   &uv_rect,
                          float                           z_tol,
                          std::vector<std::uint8_t>      &keep)
{
  if (last <= first + 1) return;

  const glm::vec2 a(pts[first].x, pts[first].y);
  const glm::vec2 b(pts[last].x, pts[last].y);
  const glm::vec2 ab = b - a;
  const float     len2 = ab.x * ab.x + ab.y * ab.y;
  const float     za = pts[first].z;
  const float     zb = pts[last].z;

  size_t best_idx = first;
  float  max_d2 = -1.f;

  size_t best_z_idx = first;
  float  max_z_excess = -1.f;

  for (size_t k = first + 1; k < last; ++k)
  {
    const glm::vec2 p(pts[k].x, pts[k].y);
    const float     t = (len2 > 1e-18f)
                            ? std::clamp(((p.x - a.x) * ab.x +
                                          (p.y - a.y) * ab.y) /
                                             len2,
                                         0.f,
                                         1.f)
                            : 0.f;

    const glm::vec2 proj = a + t * ab;
    const glm::vec2 diff = p - proj;
    const float     d2 = diff.x * diff.x + diff.y * diff.y;

    if (d2 > max_d2)
    {
      max_d2 = d2;
      best_idx = k;
    }

    if (z_tol > 0.f)
    {
      const float z_seg = z.get_value_bilinear(proj.x, proj.y, uv_rect);
      const float z_interp = za + t * (zb - za);
      const float excess = std::max(z_seg - z_interp, z_seg - pts[k].z);

      if (excess > max_z_excess)
      {
        max_z_excess = excess;
        best_z_idx = k;
      }
    }
  }

  size_t split_idx = first;

  if (max_d2 > tol2)
    split_idx = best_idx;
  else if (z_tol > 0.f && max_z_excess > z_tol)
    split_idx = best_z_idx;

  if (split_idx > first)
  {
    keep[split_idx] = 1;
    douglas_peucker_mark(pts, first, split_idx, tol2, z, uv_rect, z_tol, keep);
    douglas_peucker_mark(pts, split_idx, last, tol2, z, uv_rect, z_tol, keep);
  }
}

std::vector<ReachVertex> simplify_reach(const std::vector<ReachVertex> &pts,
                                        float                           tolerance,
                                        const Array                    &z,
                                        const UvRect                   &uv_rect,
                                        float                           z_tol)
{
  if (pts.size() <= 2 || tolerance <= 0.f) return pts;

  std::vector<std::uint8_t> keep(pts.size(), 0);
  keep.front() = 1;
  keep.back() = 1;

  douglas_peucker_mark(pts,
                       0,
                       pts.size() - 1,
                       tolerance * tolerance,
                       z,
                       uv_rect,
                       z_tol,
                       keep);

  std::vector<ReachVertex> out;
  out.reserve(pts.size());

  for (size_t k = 0; k < pts.size(); ++k)
    if (keep[k]) out.push_back(pts[k]);

  return out;
}

float sample_local_slope(const Array  &z,
                         float         x,
                         float         y,
                         const UvRect &uv_rect)
{
  constexpr int   dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int   dy8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  constexpr float inv_d8[8] =
      {1.f, 0.70710678f, 1.f, 0.70710678f, 1.f, 0.70710678f, 1.f, 0.70710678f};

  const int        nx = z.shape.x;
  const int        ny = z.shape.y;
  const glm::ivec2 ij = uv_to_cell({x, y}, nx, ny, uv_rect);
  const float      zc = z(ij.x, ij.y);

  float max_slope = 0.f;

  for (int k = 0; k < 8; ++k)
  {
    const int xx = ij.x + dx8[k];
    const int yy = ij.y + dy8[k];

    if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

    const float s = std::abs(z(xx, yy) - zc) * inv_d8[k];
    if (s > max_slope) max_slope = s;
  }

  return max_slope;
}

float sample_valley_elevation(const Array  &z,
                              float         x,
                              float         y,
                              const UvRect &uv_rect,
                              int           radius)
{
  const int        nx = z.shape.x;
  const int        ny = z.shape.y;
  const glm::ivec2 ij = uv_to_cell({x, y}, nx, ny, uv_rect);

  if (radius <= 0) return z(ij.x, ij.y);

  const int i0 = std::max(0, ij.x - radius);
  const int i1 = std::min(nx - 1, ij.x + radius);
  const int j0 = std::max(0, ij.y - radius);
  const int j1 = std::min(ny - 1, ij.y + radius);

  float z_min = z(ij.x, ij.y);

  for (int j = j0; j <= j1; ++j)
    for (int i = i0; i <= i1; ++i)
      z_min = std::min(z_min, z(i, j));

  return z_min;
}

void smooth_reach(std::vector<ReachVertex> &pts,
                  const Array              &z,
                  const RiverNetworkConfig &config)
{
  if (pts.size() <= 2 || config.smooth_iterations <= 0) return;

  const float strength = std::clamp(config.smooth_strength, 0.f, 1.f);
  if (strength <= 0.f) return;

  std::vector<ReachVertex> next = pts;

  for (int iter = 0; iter < config.smooth_iterations; ++iter)
  {
    for (size_t k = 1; k + 1 < pts.size(); ++k)
    {
      float w = strength;

      if (config.slope_pin_factor > 0.f)
      {
        const float s = sample_local_slope(z,
                                           pts[k].x,
                                           pts[k].y,
                                           config.uv_rect);
        w /= (1.f + config.slope_pin_factor * s);
      }

      const float mx = 0.5f * (pts[k - 1].x + pts[k + 1].x);
      const float my = 0.5f * (pts[k - 1].y + pts[k + 1].y);

      const float z_cur = z.get_value_bilinear(pts[k].x,
                                               pts[k].y,
                                               config.uv_rect);
      const float z_mid = 0.5f * (pts[k - 1].z + pts[k + 1].z);
      const float z_allow = std::max(z_cur, z_mid) +
                            0.25f * std::abs(pts[k - 1].z - pts[k + 1].z);

      float step = w;
      float cand_x = pts[k].x;
      float cand_y = pts[k].y;
      float cand_z = pts[k].z;

      for (int attempt = 0; attempt < 4; ++attempt)
      {
        const float tx = pts[k].x + step * (mx - pts[k].x);
        const float ty = pts[k].y + step * (my - pts[k].y);
        const float z_cand = z.get_value_bilinear(tx, ty, config.uv_rect);

        if (z_cand <= z_allow)
        {
          cand_x = tx;
          cand_y = ty;
          cand_z = z_cand;
          break;
        }

        step *= 0.5f;
      }

      next[k].x = cand_x;
      next[k].y = cand_y;
      next[k].z = cand_z;
    }

    pts.swap(next);
  }
}

float compute_reach_length(const std::vector<ReachVertex> &pts)
{
  float len = 0.f;

  for (size_t k = 1; k < pts.size(); ++k)
  {
    const float dx = pts[k].x - pts[k - 1].x;
    const float dy = pts[k].y - pts[k - 1].y;
    len += std::sqrt(dx * dx + dy * dy);
  }

  return len;
}

std::vector<int> get_nodes_by_kind(const std::vector<RiverNodeKind> &node_kind,
                                   RiverNodeKind                     kind)
{
  std::vector<int> out;

  for (size_t i = 0; i < node_kind.size(); ++i)
    if (node_kind[i] == kind) out.push_back(static_cast<int>(i));

  return out;
}

} // namespace

// --- RiverNetwork helpers

bool RiverNetwork::empty() const noexcept
{
  return reaches.empty() || graph.empty();
}

std::vector<int> RiverNetwork::get_confluences() const
{
  return get_nodes_by_kind(node_kind, RiverNodeKind::CONFLUENCE);
}

std::vector<int> RiverNetwork::get_headwaters() const
{
  return get_nodes_by_kind(node_kind, RiverNodeKind::HEADWATER);
}

std::vector<int> RiverNetwork::get_lake_inlets() const
{
  return get_nodes_by_kind(node_kind, RiverNodeKind::LAKE_INLET);
}

std::vector<int> RiverNetwork::get_outlets() const
{
  return get_nodes_by_kind(node_kind, RiverNodeKind::OUTLET);
}

std::vector<Path> RiverNetwork::get_paths() const
{
  std::vector<Path> paths;
  paths.reserve(reaches.size());

  for (const auto &reach : reaches)
    paths.push_back(reach.path);

  return paths;
}

// --- River network extraction

RiverNetwork extract_river_network(const Array              &z,
                                   const RiverNetworkConfig &config,
                                   const Array              *p_rain,
                                   const std::uint8_t       *p_outlets)
{
  if (!validate_non_empty(z)) return RiverNetwork();
  if (p_rain && !validate_same_shape(z, *p_rain)) return RiverNetwork();

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  // --- Build combined outlet mask if sea-level or custom outlets are requested

  std::vector<std::uint8_t> outlet_mask;
  const std::uint8_t       *outlet_ptr = p_outlets;

  if (config.use_sea_level)
  {
    outlet_mask.assign(n, 0);

    for (int i = 0; i < n; ++i)
    {
      if ((p_outlets && p_outlets[i]) || z.vector[i] <= config.sea_level)
        outlet_mask[i] = 1;
    }

    outlet_ptr = outlet_mask.data();
  }

  // --- Build FlowGraph

  FlowGraph fg;
  fg.resize(nx, ny);
  fg.flood(z,
           outlet_ptr,
           config.fast_flood,
           config.seed_borders,
           config.order_depressions);

  if (config.stochastic_exponent > 0.f)
    fg.receivers(config.stochastic_exponent, config.seed);
  else
    fg.receivers_steepest();

  fg.accumulate(z, p_rain, 1.f);

  return extract_river_network(z, fg, config);
}

RiverNetwork extract_river_network(const Array              &z,
                                   const FlowGraph          &fg,
                                   const RiverNetworkConfig &config)
{
  RiverNetwork net;

  if (!validate_non_empty(z)) return net;
  if (fg.nx != z.shape.x || fg.ny != z.shape.y || fg.n != z.shape.x * z.shape.y)
    return net;

  const int nx = fg.nx;
  const int ny = fg.ny;
  const int n = fg.n;

  // --- Identify significant lakes when STOP_AT_LAKE is active

  const bool                stop_at_lake = (config.lake_handling ==
                             LakeHandling::STOP_AT_LAKE);
  std::vector<std::uint8_t> is_sig_lake_cell(n, 0);

  if (stop_at_lake && !fg.lake_outlet.empty())
  {
    const size_t     n_lakes = fg.lake_outlet.size();
    std::vector<int> lake_counts(n_lakes, 0);

    for (int i = 0; i < n; ++i)
    {
      const int lid = fg.lake[i];

      if (lid >= 0 && fg.submerged(i, z) &&
          (fg.zf.vector[i] - z.vector[i]) >= config.min_lake_depth)
      {
        ++lake_counts[lid];
      }
    }

    for (int i = 0; i < n; ++i)
    {
      const int lid = fg.lake[i];

      if (lid >= 0 && lake_counts[lid] >= config.min_lake_cells &&
          fg.submerged(i, z) &&
          (fg.zf.vector[i] - z.vector[i]) >= config.min_lake_depth)
      {
        is_sig_lake_cell[i] = 1;
      }
    }
  }

  // helper: next downstream cell respecting STOP_AT_LAKE (-1 if terminal)
  auto next_cell = [&](int i) -> int
  {
    const int r = fg.rcv[i];
    if (r == i) return -1;
    if (stop_at_lake && is_sig_lake_cell[r]) return -1;
    return r;
  };

  // --- Step 1: Select active channel cells (automatic and/or manual sources)

  std::vector<std::uint8_t> active(n, 0);
  std::vector<std::uint8_t> is_manual(n, 0);

  if (config.auto_extract)
  {
    const float area_thresh = (config.area_threshold <= 1.f)
                                  ? config.area_threshold *
                                        static_cast<float>(n)
                                  : config.area_threshold;

    float slope_ref = 1.f;

    if (config.slope_exponent > 0.f)
    {
      double slope_sum = 0.0;
      int    slope_cnt = 0;

      for (int i = 0; i < n; ++i)
      {
        const int r = fg.rcv[i];
        if (r == i || is_sig_lake_cell[i]) continue;

        const float dz = z.vector[i] - z.vector[r];

        if (dz > 0.f)
        {
          slope_sum += static_cast<double>(dz / fg.dist(i));
          ++slope_cnt;
        }
      }

      if (slope_cnt > 0)
        slope_ref = std::max(
            1e-6f,
            static_cast<float>(slope_sum / static_cast<double>(slope_cnt)));
    }

    for (int i = 0; i < n; ++i)
    {
      if (is_sig_lake_cell[i]) continue;

      float metric = fg.area.vector[i];

      if (config.slope_exponent > 0.f)
      {
        const int   r = fg.rcv[i];
        const float s = (r != i)
                            ? std::max(0.f,
                                       (z.vector[i] - z.vector[r]) / fg.dist(i))
                            : 0.f;
        const float s_norm = std::max(s / slope_ref, 0.05f);
        metric *= std::pow(s_norm, config.slope_exponent);
      }

      if (metric >= area_thresh) active[i] = 1;
    }
  }

  // trace optional user sources (snapped to local max drainage area)
  if (!config.sources.empty())
  {
    const float lx = config.uv_rect.u_max - config.uv_rect.u_min;
    const float ly = config.uv_rect.v_max - config.uv_rect.v_min;
    const int   rx = (lx > 0.f && config.source_snap_radius > 0.f)
                         ? static_cast<int>(
                             std::ceil(config.source_snap_radius / lx *
                                       static_cast<float>(nx - 1)))
                         : 0;
    const int   ry = (ly > 0.f && config.source_snap_radius > 0.f)
                         ? static_cast<int>(
                             std::ceil(config.source_snap_radius / ly *
                                       static_cast<float>(ny - 1)))
                         : 0;

    for (const glm::vec2 &src : config.sources)
    {
      const glm::ivec2 ij = uv_to_cell(src, nx, ny, config.uv_rect);
      int              best_idx = ij.y * nx + ij.x;
      float            best_area = is_sig_lake_cell[best_idx] ? -1.f
                                                              : fg.area.vector[best_idx];

      if (rx > 0 || ry > 0)
      {
        const float r2_uv = config.source_snap_radius *
                            config.source_snap_radius;
        const int i0 = std::max(0, ij.x - rx);
        const int i1 = std::min(nx - 1, ij.x + rx);
        const int j0 = std::max(0, ij.y - ry);
        const int j1 = std::min(ny - 1, ij.y + ry);

        for (int j = j0; j <= j1; ++j)
        {
          for (int i = i0; i <= i1; ++i)
          {
            const int idx = j * nx + i;
            if (is_sig_lake_cell[idx]) continue;

            const glm::vec2 p = cell_to_uv(idx, nx, ny, config.uv_rect);
            const float     dx = p.x - src.x;
            const float     dy = p.y - src.y;

            if (dx * dx + dy * dy <= r2_uv && fg.area.vector[idx] > best_area)
            {
              best_area = fg.area.vector[idx];
              best_idx = idx;
            }
          }
        }
      }

      if (best_area < 0.f) continue;

      int curr = best_idx;

      while (curr >= 0 && !is_sig_lake_cell[curr])
      {
        active[curr] = 1;
        is_manual[curr] = 1;
        curr = next_cell(curr);
      }
    }
  }

  // ensure downstream closure of all active cells (upstream -> downstream)
  for (int o = n - 1; o >= 0; --o)
  {
    const int i = fg.order[o];
    if (!active[i]) continue;

    const int r = next_cell(i);

    if (r >= 0)
    {
      active[r] = 1;
      if (is_manual[i]) is_manual[r] = 1;
    }
  }

  // --- Step 2: Compute Strahler order and apply optional pruning

  auto compute_cell_strahler = [&](std::vector<int> &cell_strahler)
  {
    cell_strahler.assign(n, 0);
    std::vector<int> max_in(n, 0);
    std::vector<int> max_cnt(n, 0);

    for (int o = n - 1; o >= 0; --o)
    {
      const int i = fg.order[o];
      if (!active[i]) continue;

      int s = 1;

      if (max_in[i] > 0) s = (max_cnt[i] >= 2) ? (max_in[i] + 1) : max_in[i];

      cell_strahler[i] = s;

      const int r = next_cell(i);

      if (r >= 0 && active[r])
      {
        if (s > max_in[r])
        {
          max_in[r] = s;
          max_cnt[r] = 1;
        }
        else if (s == max_in[r])
        {
          ++max_cnt[r];
        }
      }
    }
  };

  std::vector<int> cell_strahler;
  compute_cell_strahler(cell_strahler);

  // prune by minimum Strahler order (preserving manual sources)
  if (config.min_strahler_order > 1)
  {
    for (int i = 0; i < n; ++i)
    {
      if (active[i] && !is_manual[i] &&
          cell_strahler[i] < config.min_strahler_order)
      {
        active[i] = 0;
      }
    }
  }

  // prune by top-K basins (preserving basins with manual sources)
  if (config.max_basins > 0)
  {
    // propagate terminal outlet cell top-down (downstream -> upstream)
    std::vector<int> cell_term(n, -1);

    for (int o = 0; o < n; ++o)
    {
      const int i = fg.order[o];
      if (!active[i]) continue;

      const int r = next_cell(i);
      cell_term[i] = (r >= 0 && active[r]) ? cell_term[r] : i;
    }

    // collect unique active terminals and their drainage area
    std::vector<std::pair<float, int>> terminals;
    std::vector<std::uint8_t>          term_has_manual(n, 0);

    for (int i = 0; i < n; ++i)
    {
      if (!active[i]) continue;

      const int t = cell_term[i];
      if (is_manual[i]) term_has_manual[t] = 1;
      if (t == i) terminals.push_back({fg.area.vector[i], i});
    }

    std::sort(terminals.begin(),
              terminals.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });

    std::vector<std::uint8_t> keep_term(n, 0);
    const int limit = std::min(static_cast<int>(terminals.size()),
                               config.max_basins);

    for (int k = 0; k < limit; ++k)
      keep_term[terminals[k].second] = 1;

    for (const auto &kv : terminals)
      if (term_has_manual[kv.second]) keep_term[kv.second] = 1;

    for (int i = 0; i < n; ++i)
      if (active[i] && !keep_term[cell_term[i]]) active[i] = 0;
  }

  // prune short automatic headwater stubs
  if (config.min_reach_length > 0.f)
  {
    bool pruned_any = true;

    while (pruned_any)
    {
      pruned_any = false;

      std::vector<int> in_deg(n, 0);

      for (int i = 0; i < n; ++i)
      {
        if (!active[i]) continue;
        const int r = next_cell(i);
        if (r >= 0 && active[r]) ++in_deg[r];
      }

      for (int i = 0; i < n; ++i)
      {
        if (!active[i] || in_deg[i] != 0 || is_manual[i]) continue;

        std::vector<int> chain;
        int              curr = i;
        float            len = 0.f;
        bool             has_manual = false;
        glm::vec2        prev_uv = cell_to_uv(curr, nx, ny, config.uv_rect);

        while (true)
        {
          if (is_manual[curr])
          {
            has_manual = true;
            break;
          }

          chain.push_back(curr);
          const int r = next_cell(curr);

          if (r < 0 || !active[r]) break;

          const glm::vec2 next_uv = cell_to_uv(r, nx, ny, config.uv_rect);
          const float     dx = next_uv.x - prev_uv.x;
          const float     dy = next_uv.y - prev_uv.y;
          len += std::sqrt(dx * dx + dy * dy);
          prev_uv = next_uv;

          if (in_deg[r] >= 2) break;

          curr = r;
        }

        if (!has_manual && len < config.min_reach_length)
        {
          for (int c : chain)
            active[c] = 0;

          pruned_any = true;
        }
      }
    }
  }

  // recompute Strahler order and terminal outlet IDs on final active mask
  compute_cell_strahler(cell_strahler);

  std::vector<int> in_deg(n, 0);

  for (int i = 0; i < n; ++i)
  {
    if (!active[i]) continue;
    const int r = next_cell(i);
    if (r >= 0 && active[r]) ++in_deg[r];
  }

  // assign compact basin/outlet group IDs (downstream -> upstream)
  std::vector<int> cell_outlet_id(n, -1);
  int              next_outlet_id = 0;

  for (int o = 0; o < n; ++o)
  {
    const int i = fg.order[o];
    if (!active[i]) continue;

    const int r = next_cell(i);

    if (r >= 0 && active[r])
      cell_outlet_id[i] = cell_outlet_id[r];
    else
      cell_outlet_id[i] = next_outlet_id++;
  }

  // --- Step 3: Decompose active forest into reaches & refine geometry

  auto classify_terminal = [&](int cell_idx) -> RiverNodeKind
  {
    const int r = fg.rcv[cell_idx];
    if (r != cell_idx && stop_at_lake && is_sig_lake_cell[r])
      return RiverNodeKind::LAKE_INLET;
    return RiverNodeKind::OUTLET;
  };

  auto terminal_lake_id = [&](int cell_idx) -> int
  {
    const int r = fg.rcv[cell_idx];
    if (r != cell_idx && stop_at_lake && is_sig_lake_cell[r]) return fg.lake[r];
    return -1;
  };

  struct RawReach
  {
    int                      start_cell = -1;
    int                      end_cell = -1;
    int                      strahler_order = 1;
    int                      outlet_id = -1;
    int                      lake_id = -1;
    std::vector<ReachVertex> vertices;
  };

  std::vector<RawReach> raw_reaches;

  for (int i = 0; i < n; ++i)
  {
    if (!active[i]) continue;

    const int r0 = next_cell(i);
    if (r0 < 0 || !active[r0]) continue;

    // a reach starts at every headwater (in_deg == 0) or confluence (in_deg >=
    // 2)
    if (in_deg[i] == 1) continue;

    RawReach rr;
    rr.start_cell = i;
    rr.strahler_order = cell_strahler[i];
    rr.outlet_id = cell_outlet_id[i];

    int curr = i;

    while (true)
    {
      const glm::vec2 uv = cell_to_uv(curr, nx, ny, config.uv_rect);
      rr.vertices.push_back({uv.x, uv.y, z.vector[curr], fg.area.vector[curr]});

      const int nxt = next_cell(curr);

      if (nxt < 0 || !active[nxt])
      {
        rr.end_cell = curr;
        rr.lake_id = terminal_lake_id(curr);
        break;
      }

      if (in_deg[nxt] >= 2)
      {
        const glm::vec2 uv_nxt = cell_to_uv(nxt, nx, ny, config.uv_rect);
        rr.vertices.push_back(
            {uv_nxt.x, uv_nxt.y, z.vector[nxt], fg.area.vector[nxt]});
        rr.end_cell = nxt;
        rr.lake_id = -1;
        break;
      }

      curr = nxt;
    }

    if (rr.vertices.size() >= 2) raw_reaches.push_back(std::move(rr));
  }

  if (raw_reaches.empty()) return net;

  // refine geometry of each reach while keeping topological endpoints pinned:
  // smooth on the dense grid polyline first (elevation-constrained), then
  // simplify with terrain-elevation awareness so segments cannot cut across
  // canyon walls or narrow carved breaches
  const float z_range = z.max() - z.min();
  const float simplify_z_tol = std::max(0.005f * z_range, 1e-5f);

  for (auto &rr : raw_reaches)
  {
    if (config.smooth_iterations > 0 && config.smooth_strength > 0.f)
      smooth_reach(rr.vertices, z, config);

    if (config.simplify_tolerance > 0.f)
      rr.vertices = simplify_reach(rr.vertices,
                                   config.simplify_tolerance,
                                   z,
                                   config.uv_rect,
                                   simplify_z_tol);

    // resample interior elevations from z
    for (size_t k = 1; k + 1 < rr.vertices.size(); ++k)
    {
      rr.vertices[k].z = sample_valley_elevation(
          z,
          rr.vertices[k].x,
          rr.vertices[k].y,
          config.uv_rect,
          config.elevation_sample_radius);
    }
  }

  // --- Step 4: Assemble connected Graph and RiverNetwork metadata

  std::unordered_map<int, int> cell_to_node;
  std::vector<Point>           graph_points;

  auto get_or_create_topo_node = [&](int cell_idx, RiverNodeKind kind) -> int
  {
    auto it = cell_to_node.find(cell_idx);
    if (it != cell_to_node.end()) return it->second;

    const int       node_idx = static_cast<int>(graph_points.size());
    const glm::vec2 uv = cell_to_uv(cell_idx, nx, ny, config.uv_rect);

    graph_points.emplace_back(uv.x, uv.y, z.vector[cell_idx]);
    net.node_kind.push_back(kind);
    net.drainage_area.push_back(fg.area.vector[cell_idx]);
    net.strahler.push_back(cell_strahler[cell_idx]);
    net.outlet_id.push_back(cell_outlet_id[cell_idx]);
    net.lake_id.push_back((kind == RiverNodeKind::LAKE_INLET)
                              ? terminal_lake_id(cell_idx)
                              : fg.lake[cell_idx]);

    cell_to_node[cell_idx] = node_idx;
    return node_idx;
  };

  std::vector<std::pair<int, int>> graph_edges;
  net.reaches.reserve(raw_reaches.size());

  for (const auto &rr : raw_reaches)
  {
    const RiverNodeKind start_kind = (in_deg[rr.start_cell] == 0)
                                         ? RiverNodeKind::HEADWATER
                                         : RiverNodeKind::CONFLUENCE;
    const int           end_next = next_cell(rr.end_cell);
    const RiverNodeKind end_kind = (end_next < 0 || !active[end_next])
                                       ? classify_terminal(rr.end_cell)
                                       : RiverNodeKind::CONFLUENCE;

    const int start_node = get_or_create_topo_node(rr.start_cell, start_kind);
    const int end_node = get_or_create_topo_node(rr.end_cell, end_kind);

    RiverReach reach;
    reach.start_node = start_node;
    reach.end_node = end_node;
    reach.strahler_order = rr.strahler_order;
    reach.drainage_area_start = rr.vertices.front().area;
    reach.drainage_area_end = rr.vertices.back().area;
    reach.length = compute_reach_length(rr.vertices);
    reach.outlet_id = rr.outlet_id;
    reach.lake_id = rr.lake_id;
    reach.node_indices.reserve(rr.vertices.size());

    reach.node_indices.push_back(start_node);
    int prev_node = start_node;

    for (size_t k = 1; k + 1 < rr.vertices.size(); ++k)
    {
      const int node_idx = static_cast<int>(graph_points.size());

      graph_points.emplace_back(rr.vertices[k].x,
                                rr.vertices[k].y,
                                rr.vertices[k].z);
      net.node_kind.push_back(RiverNodeKind::INTERIOR);
      net.drainage_area.push_back(rr.vertices[k].area);
      net.strahler.push_back(rr.strahler_order);
      net.outlet_id.push_back(rr.outlet_id);
      net.lake_id.push_back(-1);

      graph_edges.push_back({prev_node, node_idx});
      reach.node_indices.push_back(node_idx);
      prev_node = node_idx;
    }

    graph_edges.push_back({prev_node, end_node});
    reach.node_indices.push_back(end_node);

    net.reaches.push_back(std::move(reach));
  }

  // enforce monotonic downhill elevation along the known FlowGraph-directed
  // edges (upstream -> downstream) so downstream consumers (e.g. carve_river)
  // always infer the exact FlowGraph flow direction, even across breached rims
  {
    const size_t                  num_nodes = graph_points.size();
    std::vector<std::vector<int>> out_edges(num_nodes);
    std::vector<int>              node_in_deg(num_nodes, 0);

    for (const auto &e : graph_edges)
    {
      out_edges[e.first].push_back(e.second);
      ++node_in_deg[e.second];
    }

    std::vector<int> queue;
    queue.reserve(num_nodes);

    for (size_t u = 0; u < num_nodes; ++u)
      if (node_in_deg[u] == 0) queue.push_back(static_cast<int>(u));

    const float min_slope = std::max(config.min_downhill_slope, 0.f);
    size_t      q_head = 0;

    while (q_head < queue.size())
    {
      const int u = queue[q_head++];

      for (int v : out_edges[u])
      {
        const float dx = graph_points[v].x - graph_points[u].x;
        const float dy = graph_points[v].y - graph_points[u].y;
        const float dist = std::sqrt(dx * dx + dy * dy);
        const float max_v = graph_points[u].v -
                            std::max(min_slope * dist, 1e-7f);

        if (graph_points[v].v > max_v) graph_points[v].v = max_v;

        --node_in_deg[v];
        if (node_in_deg[v] == 0) queue.push_back(v);
      }
    }
  }

  net.graph = Graph(std::move(graph_points));

  for (const auto &e : graph_edges)
    net.graph.add_edge(e.first, e.second);

  // populate reach Path objects from the final graph node
  // coordinates/elevations
  for (auto &reach : net.reaches)
  {
    std::vector<Point> pts;
    pts.reserve(reach.node_indices.size());

    for (int node_idx : reach.node_indices)
      pts.push_back(net.graph[node_idx]);

    reach.path = Path(std::move(pts));
  }

  return net;
}

} // namespace hmap
