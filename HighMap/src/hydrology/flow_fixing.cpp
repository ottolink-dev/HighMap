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

void relax_river_banks_monotonic(Array                    &zb,
                                 const std::vector<int>   &seed_indices,
                                 float                     min_talus,
                                 float                     bank_talus,
                                 float                     shoulder_height,
                                 const Array              *p_noise_r,
                                 const std::vector<float> *p_seed_half_width)
{
  if (seed_indices.empty()) return;

  const int nx = zb.shape.x;
  const int ny = zb.shape.y;
  const int n = nx * ny;

  const float eff_min_talus = std::max(min_talus, 0.f);
  const float eff_bank_talus = std::max(bank_talus, eff_min_talus);
  const float shoulder = std::max(shoulder_height, 0.f);
  const bool  use_shoulder = (shoulder > 0.f);
  const bool  use_width = (p_seed_half_width != nullptr &&
                          p_seed_half_width->size() == seed_indices.size());

  // only copy zb_base when shoulder tapering needs the untouched reference
  std::vector<float> zb_base;
  if (use_shoulder) zb_base = zb.vector;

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

  auto          &zb_wide = zb.vector;
  RadixHeap<int> bank_heap;

  for (size_t s = 0; s < seed_indices.size(); ++s)
  {
    const int idx = seed_indices[s];
    bank_heap.push(float_key_clean(zb_wide[idx]), idx);

    if (use_width)
    {
      dist_from_seed[idx] = 0.f;
      cell_half_width[idx] = std::max(0.f, (*p_seed_half_width)[s]);
    }
  }

  constexpr int   dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int   dy8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  constexpr float d8[8] =
      {1.f, cte::sqrt2, 1.f, cte::sqrt2, 1.f, cte::sqrt2, 1.f, cte::sqrt2};
  const int off8[8] = {1, nx + 1, nx, nx - 1, -1, -nx - 1, -nx, -nx + 1};

  auto relax_neighbor = [&](int j, float z_j, int i, float d)
  {
    if (zb_wide[i] <= z_j) return;

    float local_bank = eff_bank_talus;

    if (use_shoulder)
    {
      const float u = std::max(0.f, zb_base[i] - z_j);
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

    if (cand < zb_wide[i])
    {
      zb_wide[i] = cand;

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
    const float z_j = zb_wide[j];

    if (key != float_key_clean(z_j)) continue;

    const int jy = j / nx;
    const int jx = j - jy * nx;

    if (jx > 0 && jx < nx - 1 && jy > 0 && jy < ny - 1)
    {
      // fast interior path without per-neighbor bounds checks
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
}

} // namespace

Array flow_fixing(const Array &z,
                  float        riverbed_talus,
                  int          iterations,
                  int          prefilter_ir,
                  bool         carve_riverbed,
                  float        merging_distance,
                  const Array *p_noise_r)
{
  if (!validate_non_empty(z)) return Array();
  if (p_noise_r && !validate_same_shape(z, *p_noise_r)) return Array();

  // local node type for heap queues
  struct Node
  {
    float h;
    int   i;
    int   j;

    bool operator<(const Node &other) const
    {
      return h > other.h; // min-heap
    }
  };

  struct NodePath
  {
    float      h;  // elevation at end point
    glm::ivec2 p0; // start
    glm::ivec2 p1; // end

    bool operator<(const NodePath &other) const
    {
      return h < other.h; // max-heap
    }
  };

  //
  const glm::ivec2 shape = z.shape;
  Array            zb = z;
  size_t           n_sinks = 0;

  // neighbor search
  const int di[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  const int dj[8] = {0, 1, 1, 1, 0, -1, -1, -1};

  auto is_inside = [&shape](int i, int j)
  { return i >= 0 && i < shape.x && j >= 0 && j < shape.y; };

  std::unordered_map<glm::ivec4, std::vector<glm::ivec2>, IVec4Hash, IVec4Eq>
      breach_history;

  // --- main loop

  for (int it = 0; it < iterations; ++it)
  {
    Array zf = zb;
    smooth_cpulse(zf, prefilter_ir);

    std::vector<glm::ivec2> sinks = find_flow_sinks(zf);
    Mat<int>                is_sink(shape, 0);

    for (const auto &p : sinks)
      is_sink(p) = 1;

    if (sinks.size() == n_sinks)
      break;
    else
      n_sinks = sinks.size();

    // --- flow breaching: 1st pass

    std::vector<Node> queue;
    queue.reserve(shape.x * shape.y);

    Mat<int>        visited(shape, 0);
    Mat<glm::ivec2> flow_map(shape, {0, 0});

    // --- initialize heap queue with the lowest cell of each border

    for (int i : {0, shape.x - 1})
    {
      float vmin = 1e30f;
      int   jmin = 0;
      for (int j = 0; j < shape.y; ++j)
      {
        if (zb(i, j) < vmin)
        {
          vmin = zb(i, j);
          jmin = j;
        }
      }
      queue.push_back({vmin, i, jmin});
    }

    for (int j : {0, shape.y - 1})
    {
      float vmin = 1e30f;
      int   imin = 0;
      for (int i = 0; i < shape.x; ++i)
      {
        if (zb(i, j) < vmin)
        {
          vmin = zb(i, j);
          imin = i;
        }
      }
      queue.push_back({vmin, imin, j});
    }

    // --- traverse the queue

    std::make_heap(queue.begin(), queue.end());

    while (!queue.empty())
    {
      std::pop_heap(queue.begin(), queue.end());
      const Node c = queue.back();
      queue.pop_back();

      for (int k = 0; k < 8; ++k)
      {
        int ni = c.i + di[k];
        int nj = c.j + dj[k];

        if (is_inside(ni, nj) && visited(ni, nj) == 0)
        {
          // store flow direction
          flow_map(ni, nj) = {c.i, c.j};
          visited(ni, nj) = 1;
          // queue.push_back({zb(ni, nj), ni, nj});
          queue.push_back({zb(ni, nj) + 1.f, ni, nj});
          // queue.push_back({std::abs(zb(ni, nj) - zb(c.i, c.j)) + c.h, ni,
          // nj});
          std::push_heap(queue.begin(), queue.end());

          // if the current cell is a sink, "breach" the
          // heightmap by following the reverse flow direction
          // in order to connect this sink to another sink, or
          // to connect this connect to the domain border
          if (is_sink(ni, nj))
          {
            int bi = ni;
            int bj = nj;

            bool                    keep_breaching = true;
            std::vector<glm::ivec2> path = {{bi, bj}};

            // stop on a boundary or at a sink
            while (keep_breaching &&
                   (bi > 0 && bi < shape.x - 1 && bj > 0 && bj < shape.y - 1))
            {
              glm::ivec2 tmp = flow_map(bi, bj);
              bi = tmp.x;
              bj = tmp.y;
              path.push_back({bi, bj});
              if (is_sink(bi, bj)) keep_breaching = false;
            }

            // after the breaching path has been identifier,
            // follow the this path and make sure the
            // elevation is monotonic along this path
            if (path.size() > 2)
            {
              glm::ivec2 p0 = path.front();
              glm::ivec2 p1 = path.back();
              if (p0 != p1)
              {
                // store the breaching path for the second
                // pass of the algorithm
                glm::ivec4 key = {p0.x, p0.y, p1.x, p1.y};
                breach_history[key] = path;

                for (size_t r = 0; r < path.size() - 1; ++r)
                {
                  if (zb(path[r + 1]) > zb(path[r]))
                    zb(path[r + 1]) = zb(path[r]) - riverbed_talus;
                  else
                    zb(path[r + 1]) -= riverbed_talus;
                }
              }
            }
          }
        } // if visited
      } // neighbors k-loop
    } // queue

    // --- 2nd pass

    // breach again from top to bottom (hence the -z in the cost) to
    // ensure overall elevations are coherent between the sinks
    std::vector<NodePath> queue_path;
    queue.reserve(breach_history.size());

    for (const auto &[key, path] : breach_history)
    {
      glm::ivec2 p0 = {key.x, key.y};
      glm::ivec2 p1 = {key.z, key.w};
      queue_path.push_back({z(p1), p0, p1});
    }
    std::make_heap(queue_path.begin(), queue_path.end());

    while (!queue.empty())
    {
      std::pop_heap(queue_path.begin(), queue_path.end());
      const NodePath current = queue_path.back();
      queue_path.pop_back();

      glm::ivec4 key = {current.p0.x, current.p0.y, current.p1.x, current.p1.y};
      const std::vector<glm::ivec2> &path = breach_history[key];

      // breach again
      for (size_t r = 0; r < path.size() - 1; ++r)
      {
        if (zb(path[r + 1]) > zb(path[r]))
          zb(path[r + 1]) = zb(path[r]) - riverbed_talus;
        else
          zb(path[r + 1]) -= riverbed_talus;
      }
    }

  } // main it

  // --- carve the river

  if (carve_riverbed)
  {
    float trench_width = merging_distance / float(shape.x);
    for (const auto &[key, path_cells] : breach_history)
    {
      if (path_cells.size() < 2) continue;
      std::vector<Point> pts;
      pts.reserve(path_cells.size());
      for (const auto &p : path_cells)
      {
        float x = (float(p.x) + 0.5f) / float(shape.x);
        float y = (float(p.y) + 0.5f) / float(shape.y);
        pts.push_back(Point(x, y, zb(p)));
      }
      Path river_path(pts);
      trench(zb,
             river_path,
             trench_width,
             /* enable_width_depth_scaling */ true,
             /* enable_width_distance_scaling */ false,
             /* enable_width_curvature_scaling */ false,
             /* curvature_radius_min */ 1.f,
             /* curv_width_ratio_min */ 0.5f,
             /* curv_width_ratio_max */ 2.f,
             RadialProfile::RP_SMOOTHSTEP_UPPER,
             /* radial_profile_parameter */ 2.f,
             ElevationLongitudinalProfile::ELP_DECREASING,
             /* elevation_shift */ 0.f,
             /* shift_ramp_start_ratio */ 0.f,
             /* shift_ramp_end_ratio */ 0.f,
             /* min_slope */ std::max(riverbed_talus, 1e-4f),
             /* k_neighbors */ 4,
             /* p_noise_r */ p_noise_r);
    }
  }

  return zb;
}

Array flow_fixing_drainage_basin(const Array  &z,
                                 bool          fast_approx,
                                 float         riverbed_talus,
                                 int           iterations,
                                 bool          carve_riverbed,
                                 float         talus_riverbank,
                                 float         merging_distance,
                                 std::uint32_t seed,
                                 float         noise_strength,
                                 const Array  *p_noise_x,
                                 const Array  *p_noise_y)
{
  if (!validate_non_empty(z)) return Array();
  if (p_noise_x && !validate_same_shape(z, *p_noise_x)) return Array();
  if (p_noise_y && !validate_same_shape(z, *p_noise_y)) return Array();

  Array     zb = z;
  FlowGraph fg;
  fg.resize(zb.shape.x, zb.shape.y);

  for (int it = 0; it < iterations; ++it)
  {
    fg.flood(zb, nullptr, fast_approx);
    fg.receivers(1.f, seed + it);

    // Correct upslopes by moving downstream from the highest headwater cells to
    // the outlets. Since fg.order stores receivers before donors, iterating in
    // reverse visits every cell before its downstream receiver.
    for (int o = fg.n - 1; o >= 0; --o)
    {
      const int i = fg.order[o];
      const int j = fg.rcv[i];
      if (j == i) continue; // outlet cell

      float dist = fg.dist(i);
      float max_receiver_z = zb.vector[i] - riverbed_talus * dist;

      // If the downstream receiver is higher than the current node, carve the
      // receiver down
      if (zb.vector[j] > max_receiver_z) zb.vector[j] = max_receiver_z;
    }
  }

  // --- optional riverbed carving
  if (carve_riverbed)
  {
    return hmap::carve_riverbed(z,
                                zb,
                                talus_riverbank,
                                true, // smooth_river_bottom
                                merging_distance,
                                seed,
                                0.f, // riverbank_noise_ratio
                                p_noise_x,
                                p_noise_y);
  }
  else
  {
    return zb;
  }
}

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
      // compute longest upstream distance from headwater sources along tree
      std::vector<float> dist_from_source(n, 0.f);

      for (int o = visited_count - 1; o >= 0; --o)
      {
        const int i = order[o];
        const int p = parent[i];

        if (p == i) continue;

        const float d = neighbor_distance(i, p, nx);
        const float cand = dist_from_source[i] + d;

        if (cand > dist_from_source[p]) dist_from_source[p] = cand;
      }

      float max_dist = 0.f;
      for (int idx : seed_indices)
        if (dist_from_source[idx] > max_dist) max_dist = dist_from_source[idx];

      seed_half_width.resize(seed_indices.size(), 0.f);

      if (max_dist > 1e-6f)
      {
        const float inv_max_dist = 1.f / max_dist;
        const float w_exp = std::max(width_exponent, 0.f);

        for (size_t s = 0; s < seed_indices.size(); ++s)
        {
          const float norm = std::clamp(dist_from_source[seed_indices[s]] *
                                            inv_max_dist,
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
