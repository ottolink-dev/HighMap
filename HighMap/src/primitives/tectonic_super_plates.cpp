/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Ported and adapted from planet_heightmap_generation
 * (https://github.com/raguilar011095/planet_heightmap_generation),
 * Copyright (C) raguilar011095, GNU General Public License v3.0. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/radix_heap.hpp"
#include "highmap/primitives/coherent_noise.hpp"
#include "highmap/primitives/geo.hpp"

#include <unordered_map>

namespace hmap
{

namespace
{

// --- Data structures

struct PlateMotion
{
  glm::vec2 vel = {0.0f, 0.0f};
  glm::vec2 centroid = {0.5f, 0.5f};
  float     omega = 0.0f;
  bool      is_ocean = true;
  float     density = 3.0f;
};

struct MantleCell
{
  glm::vec2 pos = {0.5f, 0.5f};
  float     radial_sign = 1.0f; // +1 upwelling, -1 downwelling
  float     rot_sign = 1.0f;
  float     strength = 1.0f;
};

struct CollisionResult
{
  std::set<int>          mountain_r;
  std::set<int>          coastline_r;
  std::set<int>          ocean_r;
  std::vector<float>     r_stress;
  std::vector<glm::vec2> r_stress_dir;
  std::vector<float>     r_subduct_factor;
  std::vector<int8_t>    r_boundary_type;
  std::vector<uint8_t>   r_both_ocean;
  std::vector<uint8_t>   r_has_ocean;
};

// --- Helpers

std::vector<glm::vec2> build_coarse_positions(glm::ivec2 shape)
{
  std::vector<glm::vec2> pos(shape.x * shape.y);

  for (int j = 0; j < shape.y; ++j)
  {
    float v = (static_cast<float>(j) + 0.5f) / static_cast<float>(shape.y);

    for (int i = 0; i < shape.x; ++i)
    {
      float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(shape.x);
      pos[j * shape.x + i] = glm::vec2(u, v);
    }
  }

  return pos;
}

std::vector<int> get_neighbors(glm::ivec2 shape, int r)
{
  int              i = r % shape.x;
  int              j = r / shape.x;
  std::vector<int> nbs;
  nbs.reserve(4);

  if (i > 0) nbs.push_back(j * shape.x + (i - 1));
  if (i + 1 < shape.x) nbs.push_back(j * shape.x + (i + 1));
  if (j > 0) nbs.push_back((j - 1) * shape.x + i);
  if (j + 1 < shape.y) nbs.push_back((j + 1) * shape.x + i);

  return nbs;
}

glm::vec2 velocity_at(const PlateMotion &pm, glm::vec2 p)
{
  glm::vec2 d = p - pm.centroid;
  return pm.vel + pm.omega * glm::vec2(-d.y, d.x);
}

float pair_intensity(int a, int b)
{
  uint32_t lo = static_cast<uint32_t>(std::min(a, b));
  uint32_t hi = static_cast<uint32_t>(std::max(a, b));
  uint32_t h = (lo * 16807u) ^ (hi * 48271u);
  h = ((h >> 16) ^ h) * 0x45d9f3bu;
  return 0.5f + static_cast<float>(h % 10001u) / 10000.0f;
}

void smooth_scalar_field(glm::ivec2          shape,
                         std::vector<float> &field,
                         float               sigma)
{
  if (sigma <= 0.0f) return;

  int nx = shape.x;
  int ny = shape.y;
  int radius = std::max(1, static_cast<int>(std::ceil(3.0f * sigma)));
  std::vector<float> kernel(2 * radius + 1);
  float              k_sum = 0.0f;

  for (int k = -radius; k <= radius; ++k)
  {
    float w = std::exp(-0.5f * static_cast<float>(k * k) / (sigma * sigma));
    kernel[k + radius] = w;
    k_sum += w;
  }
  for (float &w : kernel)
    w /= k_sum;

  std::vector<float> temp(nx * ny, 0.0f);

  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k)
      {
        int x = std::clamp(i + k, 0, nx - 1);
        acc += field[j * nx + x] * kernel[k + radius];
      }
      temp[j * nx + i] = acc;
    }
  }

  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      float acc = 0.0f;
      for (int k = -radius; k <= radius; ++k)
      {
        int y = std::clamp(j + k, 0, ny - 1);
        acc += temp[y * nx + i] * kernel[k + radius];
      }
      field[j * nx + i] = acc;
    }
  }
}

// 8-neighbor RadixHeap distance field with stop barriers (in cell units)
std::vector<float> assign_distance_field(glm::ivec2           shape,
                                         const std::set<int> &seeds,
                                         const std::set<int> &stops)
{
  int                  n = shape.x * shape.y;
  const float          inf = std::numeric_limits<float>::infinity();
  std::vector<float>   r_dist(n, inf);
  std::vector<uint8_t> is_stop(n, 0);

  for (int r : stops)
    if (r >= 0 && r < n) is_stop[r] = 1;

  RadixHeap<int> pq;
  for (int r : seeds)
  {
    if (r >= 0 && r < n)
    {
      r_dist[r] = 0.0f;
      pq.push(float_key(0.0f), r);
    }
  }

  const int   dx8[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
  const int   dy8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
  const float step8[8] = {1.0f,
                          1.0f,
                          1.0f,
                          1.0f,
                          1.41421356f,
                          1.41421356f,
                          1.41421356f,
                          1.41421356f};

  while (!pq.empty())
  {
    auto [k_cur, cur] = pq.pop();
    float d_cur = key_float(k_cur);
    if (d_cur > r_dist[cur]) continue;

    int i = cur % shape.x;
    int j = cur / shape.x;

    for (int k = 0; k < 8; ++k)
    {
      int ni = i + dx8[k];
      int nj = j + dy8[k];
      if (ni < 0 || ni >= shape.x || nj < 0 || nj >= shape.y) continue;

      int nb = nj * shape.x + ni;
      if (is_stop[nb]) continue;

      float nd = d_cur + step8[k];
      if (nd < r_dist[nb])
      {
        r_dist[nb] = nd;
        pq.push(float_key(nd), nb);
      }
    }
  }

  return r_dist;
}

// --- Stage 1: Plate generation (plates.js)

void smooth_and_reconnect_plates(glm::ivec2              coarse_shape,
                                 std::vector<int>       &r_plate,
                                 const std::vector<int> &plate_seeds,
                                 int                     num_passes)
{
  int                  n = coarse_shape.x * coarse_shape.y;
  std::vector<uint8_t> is_seed(n, 0);

  for (int pid : plate_seeds)
    if (pid >= 0 && pid < n && r_plate[pid] == pid) is_seed[pid] = 1;

  for (int pass = 0; pass < num_passes; ++pass)
  {
    float            threshold = (pass == 0) ? 0.4f : 0.5f;
    std::vector<int> next_plate = r_plate;

    for (int r = 0; r < n; ++r)
    {
      if (is_seed[r]) continue;

      std::vector<int> nbs = get_neighbors(coarse_shape, r);
      int              deg = static_cast<int>(nbs.size());
      if (deg == 0) continue;

      std::vector<std::pair<int, int>> counts;
      for (int nb : nbs)
      {
        int  p = r_plate[nb];
        bool found = false;
        for (auto &kv : counts)
        {
          if (kv.first == p)
          {
            kv.second++;
            found = true;
            break;
          }
        }
        if (!found) counts.emplace_back(p, 1);
      }

      int best_plate = r_plate[r];
      int best_count = 0;
      for (const auto &kv : counts)
      {
        if (kv.second > best_count)
        {
          best_count = kv.second;
          best_plate = kv.first;
        }
      }

      if (static_cast<float>(best_count) > static_cast<float>(deg) * threshold)
        next_plate[r] = best_plate;
    }

    r_plate.swap(next_plate);
  }

  // reconnect: keep largest connected component per plate
  std::vector<uint8_t>                      visited(n, 0);
  std::unordered_map<int, std::vector<int>> best_comp;

  for (int r = 0; r < n; ++r)
  {
    if (visited[r]) continue;

    int              pid = r_plate[r];
    std::vector<int> bfs = {r};
    visited[r] = 1;

    for (size_t qi = 0; qi < bfs.size(); ++qi)
    {
      for (int nb : get_neighbors(coarse_shape, bfs[qi]))
      {
        if (!visited[nb] && r_plate[nb] == pid)
        {
          visited[nb] = 1;
          bfs.push_back(nb);
        }
      }
    }

    auto it = best_comp.find(pid);
    if (it == best_comp.end() || bfs.size() > it->second.size())
      best_comp[pid] = std::move(bfs);
  }

  std::vector<uint8_t> in_main(n, 0);
  for (const auto &kv : best_comp)
    for (int r : kv.second)
      in_main[r] = 1;

  std::queue<int> q;
  for (int r = 0; r < n; ++r)
  {
    if (!in_main[r])
    {
      for (int nb : get_neighbors(coarse_shape, r))
      {
        if (in_main[nb])
        {
          r_plate[r] = r_plate[nb];
          in_main[r] = 1;
          q.push(r);
          break;
        }
      }
    }
  }

  while (!q.empty())
  {
    int r = q.front();
    q.pop();

    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (!in_main[nb])
      {
        r_plate[nb] = r_plate[r];
        in_main[nb] = 1;
        q.push(nb);
      }
    }
  }
}

void generate_plates(glm::ivec2                            coarse_shape,
                     const std::vector<glm::vec2>         &coarse_pos,
                     int                                   num_plates,
                     uint                                  seed,
                     int                                   smoothing_passes,
                     std::vector<int>                     &r_plate,
                     std::vector<int>                     &plate_seeds,
                     std::unordered_map<int, PlateMotion> &plate_vec)
{
  int n = coarse_shape.x * coarse_shape.y;
  r_plate.assign(n, -1);
  plate_seeds.clear();
  plate_vec.clear();

  std::mt19937                          rng(seed + 17u);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  // farthest-point seeding with top-3 jitter
  std::vector<uint8_t> is_seed(n, 0);
  std::vector<float>   min_dist(n, std::numeric_limits<float>::max());

  int first_seed = static_cast<int>(rng() % static_cast<uint>(n));
  plate_seeds.push_back(first_seed);
  is_seed[first_seed] = 1;

  for (int r = 0; r < n; ++r)
  {
    glm::vec2 d = coarse_pos[r] - coarse_pos[first_seed];
    min_dist[r] = glm::dot(d, d);
  }
  min_dist[first_seed] = 0.0f;

  while (static_cast<int>(plate_seeds.size()) < num_plates &&
         static_cast<int>(plate_seeds.size()) < n)
  {
    int   t_r[3] = {-1, -1, -1};
    float t_d[3] = {-1.0f, -1.0f, -1.0f};

    for (int r = 0; r < n; ++r)
    {
      if (is_seed[r]) continue;
      float d = min_dist[r];

      if (d > t_d[2])
      {
        if (d > t_d[0])
        {
          t_r[2] = t_r[1];
          t_d[2] = t_d[1];
          t_r[1] = t_r[0];
          t_d[1] = t_d[0];
          t_r[0] = r;
          t_d[0] = d;
        }
        else if (d > t_d[1])
        {
          t_r[2] = t_r[1];
          t_d[2] = t_d[1];
          t_r[1] = r;
          t_d[1] = d;
        }
        else
        {
          t_r[2] = r;
          t_d[2] = d;
        }
      }
    }

    int valid_count = (t_r[0] != -1) + (t_r[1] != -1) + (t_r[2] != -1);
    if (valid_count == 0) break;

    int new_seed = t_r[rng() % static_cast<uint>(valid_count)];
    plate_seeds.push_back(new_seed);
    is_seed[new_seed] = 1;

    for (int r = 0; r < n; ++r)
    {
      glm::vec2 d = coarse_pos[r] - coarse_pos[new_seed];
      float     dist = glm::dot(d, d);
      if (dist < min_dist[r]) min_dist[r] = dist;
    }
  }

  float low_plate_t = std::clamp((80.0f - static_cast<float>(num_plates)) /
                                     60.0f,
                                 0.0f,
                                 1.0f);
  float rate_min = 0.7f - 0.4f * low_plate_t;
  float rate_range = 2.3f + 2.4f * low_plate_t;
  float dir_base = 0.15f + 0.25f * low_plate_t;
  float dir_scale = 0.25f + 0.25f * low_plate_t;

  std::unordered_map<int, float>            growth_rate;
  std::unordered_map<int, glm::vec2>        growth_dir;
  std::unordered_map<int, float>            dir_strength;
  std::unordered_map<int, std::vector<int>> frontiers;
  std::unordered_map<int, int>              plate_area;

  for (int pid : plate_seeds)
  {
    float r1 = u01(rng);
    float r2 = u01(rng);
    growth_rate[pid] = rate_min + r1 * r2 * rate_range;

    float angle = u01(rng) * 6.2831853f;
    growth_dir[pid] = glm::vec2(std::cos(angle), std::sin(angle));
    dir_strength[pid] = std::min(0.85f,
                                 u01(rng) *
                                     (dir_base + dir_scale / growth_rate[pid]));

    r_plate[pid] = pid;
    frontiers[pid] = {pid};
    plate_area[pid] = 1;
  }

  int   remaining = n - static_cast<int>(plate_seeds.size());
  float compact_weight = 0.3f - 0.22f * low_plate_t;
  float expected_area = std::max(1.0f,
                                 static_cast<float>(remaining) /
                                     static_cast<float>(plate_seeds.size()));
  float area_gov_mult = 2.0f + 2.0f * low_plate_t;
  float inv_n = 1.0f / static_cast<float>(n);

  while (remaining > 0)
  {
    bool any_progress = false;

    for (int pid : plate_seeds)
    {
      auto &frontier = frontiers[pid];
      if (frontier.empty()) continue;

      float     rate = growth_rate[pid];
      glm::vec2 dir = growth_dir[pid];
      float     dstr = dir_strength[pid];
      float     dstr_half = dstr * 0.5f;

      int steps = std::max(
          1,
          static_cast<int>(std::ceil(rate * (0.5f + u01(rng)))));

      if (static_cast<float>(plate_area[pid]) > expected_area * area_gov_mult)
        steps = std::max(1, static_cast<int>(std::ceil(steps * 0.5f)));

      float expected_radius = std::sqrt(
          static_cast<float>(std::max(1, plate_area[pid])) * inv_n /
          3.1415926f);
      float compact_thresh = expected_radius * 1.8f;

      for (int s = 0; s < steps && !frontier.empty(); ++s)
      {
        size_t best_idx = 0;
        float  best_score = -std::numeric_limits<float>::max();
        int    samples = std::min(static_cast<int>(frontier.size()),
                               3 + static_cast<int>(dstr * 5.0f));

        for (int k = 0; k < samples; ++k)
        {
          size_t    idx = static_cast<size_t>(rng() % frontier.size());
          int       cell = frontier[idx];
          glm::vec2 d = coarse_pos[cell] - coarse_pos[pid];
          float     d_len = glm::length(d);
          float alignment = (d_len > 1e-6f) ? glm::dot(d, dir) / d_len : 0.0f;
          float excess = std::max(0.0f, d_len - compact_thresh);
          float penalty = excess * (compact_weight * 4.0f);
          float score = alignment * dstr + u01(rng) * (1.0f - dstr_half) -
                        penalty;

          if (score > best_score)
          {
            best_score = score;
            best_idx = idx;
          }
        }

        int current = frontier[best_idx];
        frontier[best_idx] = frontier.back();
        frontier.pop_back();

        for (int nb : get_neighbors(coarse_shape, current))
        {
          if (r_plate[nb] == -1)
          {
            r_plate[nb] = pid;
            frontier.push_back(nb);
            plate_area[pid]++;
            remaining--;
            any_progress = true;
          }
        }
      }
    }

    if (!any_progress) break;
  }

  bool orphans = true;
  while (orphans)
  {
    orphans = false;
    for (int r = 0; r < n; ++r)
    {
      if (r_plate[r] == -1)
      {
        for (int nb : get_neighbors(coarse_shape, r))
        {
          if (r_plate[nb] != -1)
          {
            r_plate[r] = r_plate[nb];
            orphans = true;
            break;
          }
        }
      }
    }
  }

  smooth_and_reconnect_plates(coarse_shape,
                              r_plate,
                              plate_seeds,
                              smoothing_passes);

  for (int pid : plate_seeds)
  {
    PlateMotion pm;
    float       ang = u01(rng) * 6.2831853f;
    float       spd = 0.5f + u01(rng) * 1.5f;
    pm.vel = glm::vec2(std::cos(ang), std::sin(ang)) * spd;
    pm.omega = (0.5f + u01(rng) * 1.5f) * (u01(rng) < 0.5f ? -1.0f : 1.0f);
    plate_vec[pid] = pm;
  }
}

// --- Stage 1b: Ocean / Land assignment (ocean-land.js)

void assign_ocean_land(glm::ivec2                            coarse_shape,
                       const std::vector<glm::vec2>         &coarse_pos,
                       const std::vector<int>               &r_plate,
                       const std::vector<int>               &plate_seeds,
                       uint                                  seed,
                       float                                 land_coverage,
                       std::unordered_map<int, PlateMotion> &plate_vec)
{
  int          n = coarse_shape.x * coarse_shape.y;
  int          num_plates = static_cast<int>(plate_seeds.size());
  std::mt19937 rng(seed + 42u);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  std::unordered_map<int, int>           plate_area;
  std::unordered_map<int, glm::vec2>     plate_centroid;
  std::unordered_map<int, std::set<int>> plate_adj;
  std::unordered_map<int, int>           plate_perim;

  for (int pid : plate_seeds)
  {
    plate_area[pid] = 0;
    plate_centroid[pid] = glm::vec2(0.0f);
    plate_adj[pid] = {};
    plate_perim[pid] = 0;
  }

  for (int r = 0; r < n; ++r)
  {
    int p = r_plate[r];
    plate_area[p]++;
    plate_centroid[p] += coarse_pos[r];

    bool is_bdry = false;
    for (int nb : get_neighbors(coarse_shape, r))
    {
      int nb_p = r_plate[nb];
      if (nb_p != p)
      {
        plate_adj[p].insert(nb_p);
        is_bdry = true;
      }
    }
    if (is_bdry) plate_perim[p]++;
  }

  std::unordered_map<int, float> plate_compact;
  float                          max_compact = 0.0f;

  for (int pid : plate_seeds)
  {
    float a = static_cast<float>(std::max(1, plate_area[pid]));
    plate_centroid[pid] /= a;
    plate_vec[pid].centroid = plate_centroid[pid];

    float c = std::sqrt(a) / static_cast<float>(std::max(1, plate_perim[pid]));
    plate_compact[pid] = c;
    if (c > max_compact) max_compact = c;
  }

  if (max_compact > 0.0f)
    for (int pid : plate_seeds)
      plate_compact[pid] /= max_compact;

  float target_land_area = std::clamp(land_coverage, 0.0f, 0.95f) *
                           static_cast<float>(n);
  int num_continents = std::clamp(num_plates / 6,
                                  2,
                                  std::max(2, std::min(6, num_plates)));

  std::vector<int> continent_seeds;
  std::set<int>    chosen;

  int first = plate_seeds[rng() % static_cast<uint>(num_plates)];
  continent_seeds.push_back(first);
  chosen.insert(first);

  for (int s = 1; s < num_continents; ++s)
  {
    std::vector<std::pair<float, int>> candidates;

    for (int pid : plate_seeds)
    {
      if (chosen.count(pid)) continue;
      glm::vec2 cx = plate_centroid[pid];
      float     min_d = std::numeric_limits<float>::max();

      for (int ex_pid : continent_seeds)
      {
        glm::vec2 d = cx - plate_centroid[ex_pid];
        min_d = std::min(min_d, glm::dot(d, d));
      }

      float area_factor = std::sqrt(static_cast<float>(n) /
                                    static_cast<float>(num_plates)) /
                          std::sqrt(
                              static_cast<float>(std::max(1, plate_area[pid])));
      float compact = 0.3f + 0.7f * plate_compact[pid];
      candidates.emplace_back(min_d * area_factor * compact, pid);
    }

    if (candidates.empty()) break;
    std::sort(candidates.begin(),
              candidates.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });

    int top_k = std::min(static_cast<int>(candidates.size()), 3);
    int pick_pid = candidates[rng() % static_cast<uint>(top_k)].second;
    continent_seeds.push_back(pick_pid);
    chosen.insert(pick_pid);
  }

  float seed_area = 0.0f;
  for (int pid : continent_seeds)
    seed_area += static_cast<float>(plate_area[pid]);

  while (continent_seeds.size() > 1 && seed_area > target_land_area)
  {
    size_t max_idx = 0;
    for (size_t i = 1; i < continent_seeds.size(); ++i)
      if (plate_area[continent_seeds[i]] > plate_area[continent_seeds[max_idx]])
        max_idx = i;

    seed_area -= static_cast<float>(plate_area[continent_seeds[max_idx]]);
    chosen.erase(continent_seeds[max_idx]);
    continent_seeds.erase(continent_seeds.begin() +
                          static_cast<ptrdiff_t>(max_idx));
  }

  std::unordered_map<int, int> plate_continent;
  int                          num_c = static_cast<int>(continent_seeds.size());
  std::vector<float>           continent_area(num_c, 0.0f);
  float                        grow_target = target_land_area * 0.9f;
  float equal_target = grow_target / static_cast<float>(std::max(1, num_c));

  for (int c = 0; c < num_c; ++c)
  {
    plate_continent[continent_seeds[c]] = c;
    continent_area[c] = static_cast<float>(plate_area[continent_seeds[c]]);
  }

  float land_area = seed_area;
  bool  progress = true;

  while (progress && land_area < grow_target)
  {
    progress = false;
    for (int c = 0; c < num_c && land_area < grow_target; ++c)
    {
      if (continent_area[c] >= equal_target) continue;

      std::vector<std::pair<float, int>> candidates;
      for (int pid : plate_seeds)
      {
        if (plate_continent.count(pid)) continue;
        bool touches_self = false;
        bool touches_other = false;
        int  same_count = 0;

        for (int adj : plate_adj[pid])
        {
          auto it = plate_continent.find(adj);
          if (it != plate_continent.end())
          {
            if (it->second == c)
            {
              touches_self = true;
              same_count++;
            }
            else
            {
              touches_other = true;
              break;
            }
          }
        }

        if (touches_self && !touches_other)
        {
          float score = static_cast<float>(same_count) +
                        plate_compact[pid] * 3.0f + u01(rng) * 0.5f;
          candidates.emplace_back(score, pid);
        }
      }

      if (candidates.empty()) continue;
      std::sort(candidates.begin(),
                candidates.end(),
                [](const auto &a, const auto &b) { return a.first > b.first; });

      int top_k = std::min(static_cast<int>(candidates.size()), 3);
      int pick_pid = candidates[rng() % static_cast<uint>(top_k)].second;

      plate_continent[pick_pid] = c;
      continent_area[c] += static_cast<float>(plate_area[pick_pid]);
      land_area += static_cast<float>(plate_area[pick_pid]);
      progress = true;
    }
  }

  // absorb trapped interior seas
  std::vector<std::vector<int>> ocean_comps;
  std::set<int>                 visited;

  for (int pid : plate_seeds)
  {
    if (plate_continent.count(pid) || visited.count(pid)) continue;
    std::vector<int> comp = {pid};
    visited.insert(pid);

    for (size_t qi = 0; qi < comp.size(); ++qi)
    {
      for (int adj : plate_adj[comp[qi]])
      {
        if (!plate_continent.count(adj) && !visited.count(adj))
        {
          visited.insert(adj);
          comp.push_back(adj);
        }
      }
    }
    ocean_comps.push_back(std::move(comp));
  }

  if (!ocean_comps.empty())
  {
    size_t main_idx = 0;
    float  main_area = 0.0f;

    for (size_t i = 0; i < ocean_comps.size(); ++i)
    {
      float a = 0.0f;
      for (int p : ocean_comps[i])
        a += static_cast<float>(plate_area[p]);
      if (a > main_area)
      {
        main_area = a;
        main_idx = i;
      }
    }

    float absorb_cap = target_land_area * 1.1f;
    for (size_t i = 0; i < ocean_comps.size(); ++i)
    {
      if (i == main_idx) continue;
      std::set<int> bordering;
      float         comp_area = 0.0f;

      for (int op : ocean_comps[i])
      {
        comp_area += static_cast<float>(plate_area[op]);
        for (int adj : plate_adj[op])
          if (plate_continent.count(adj))
            bordering.insert(plate_continent[adj]);
      }

      if (bordering.size() == 1 && land_area + comp_area <= absorb_cap)
      {
        int c = *bordering.begin();
        for (int op : ocean_comps[i])
          plate_continent[op] = c;
        land_area += comp_area;
      }
    }
  }

  for (int pid : plate_seeds)
  {
    bool is_ocean = (plate_continent.find(pid) == plate_continent.end());
    plate_vec[pid].is_ocean = is_ocean;
    plate_vec[pid].density = is_ocean ? (2.95f + u01(rng) * 0.15f)
                                      : (2.65f + u01(rng) * 0.10f);
  }
}

// --- Stage 2: Super-plate clustering (super-plates.js)

void build_super_plates(glm::ivec2              coarse_shape,
                        const std::vector<int> &r_plate,
                        const std::vector<int> &plate_seeds,
                        const std::unordered_map<int, PlateMotion> &plate_vec,
                        std::vector<int>                     &r_super_plate,
                        std::unordered_map<int, PlateMotion> &super_plate_vec,
                        int                                  &num_super_plates)
{
  int n = coarse_shape.x * coarse_shape.y;
  int num_plates = static_cast<int>(plate_seeds.size());

  std::unordered_map<int, int>           plate_area;
  std::unordered_map<int, std::set<int>> plate_neighbors;

  for (int pid : plate_seeds)
  {
    plate_area[pid] = 0;
    plate_neighbors[pid] = {};
  }

  for (int r = 0; r < n; ++r)
  {
    int my_p = r_plate[r];
    plate_area[my_p]++;

    for (int nb : get_neighbors(coarse_shape, r))
    {
      int nb_p = r_plate[nb];
      if (nb_p != my_p) plate_neighbors[my_p].insert(nb_p);
    }
  }

  std::set<int>                 visited;
  std::vector<std::vector<int>> components;

  for (int pid : plate_seeds)
  {
    if (visited.count(pid)) continue;

    bool             is_ocean = plate_vec.at(pid).is_ocean;
    std::vector<int> comp;
    std::queue<int>  q;
    q.push(pid);
    visited.insert(pid);

    while (!q.empty())
    {
      int cur = q.front();
      q.pop();
      comp.push_back(cur);

      for (int nb : plate_neighbors[cur])
      {
        if (!visited.count(nb) && plate_vec.at(nb).is_ocean == is_ocean)
        {
          visited.insert(nb);
          q.push(nb);
        }
      }
    }

    components.push_back(std::move(comp));
  }

  int target = std::max(2, std::min(20, (num_plates + 2) / 4));
  std::unordered_map<int, int> plate_to_sp;
  int                          next_sp = 0;

  for (const auto &comp : components)
  {
    int k = std::max(
        1,
        static_cast<int>(std::round(
            static_cast<float>(target * static_cast<int>(comp.size())) /
            static_cast<float>(std::max(1, num_plates)))));

    if (k <= 1 || static_cast<int>(comp.size()) <= 1)
    {
      int sp_id = next_sp++;
      for (int pid : comp)
        plate_to_sp[pid] = sp_id;
      continue;
    }

    k = std::min(k, static_cast<int>(comp.size()));
    std::set<int>                  comp_set(comp.begin(), comp.end());
    std::unordered_map<int, float> edge_w;
    for (int pid : comp)
      edge_w[pid] = std::sqrt(static_cast<float>(std::max(1, plate_area[pid])));

    auto dijkstra_from = [&](const std::vector<int>         &starts,
                             std::unordered_map<int, float> &dist,
                             std::unordered_map<int, int>   &assign)
    {
      for (int pid : comp)
      {
        dist[pid] = std::numeric_limits<float>::max();
        assign[pid] = -1;
      }

      std::set<int> vis;
      for (size_t si = 0; si < starts.size(); ++si)
      {
        dist[starts[si]] = 0.0f;
        assign[starts[si]] = next_sp + static_cast<int>(si);
      }

      for (size_t iter = 0; iter < comp.size(); ++iter)
      {
        int   cur = -1;
        float min_d = std::numeric_limits<float>::max();

        for (int pid : comp)
        {
          if (!vis.count(pid) && dist[pid] < min_d)
          {
            min_d = dist[pid];
            cur = pid;
          }
        }

        if (cur == -1) break;
        vis.insert(cur);

        for (int nb : plate_neighbors[cur])
        {
          if (!comp_set.count(nb)) continue;
          float nd = dist[cur] + edge_w[nb];
          if (nd < dist[nb])
          {
            dist[nb] = nd;
            assign[nb] = assign[cur];
          }
        }
      }
    };

    std::vector<int>               seeds = {comp[0]};
    std::unordered_map<int, float> dist;
    std::unordered_map<int, int>   assign;
    dijkstra_from(seeds, dist, assign);

    for (int si = 1; si < k; ++si)
    {
      int   farthest = comp[0];
      float max_d = -1.0f;

      for (int pid : comp)
      {
        if (dist[pid] > max_d)
        {
          max_d = dist[pid];
          farthest = pid;
        }
      }

      seeds.push_back(farthest);
      dijkstra_from(seeds, dist, assign);
    }

    for (int pid : comp)
      plate_to_sp[pid] = assign[pid];
    next_sp += static_cast<int>(seeds.size());
  }

  num_super_plates = next_sp;
  r_super_plate.resize(n);
  for (int r = 0; r < n; ++r)
    r_super_plate[r] = plate_to_sp[r_plate[r]];

  super_plate_vec.clear();
  std::vector<glm::vec2> sp_vel_sum(num_super_plates, glm::vec2(0.0f));
  std::vector<float>     sp_omega_sum(num_super_plates, 0.0f);
  std::vector<float>     sp_ocean_area(num_super_plates, 0.0f);
  std::vector<float>     sp_density_sum(num_super_plates, 0.0f);
  std::vector<float>     sp_area_sum(num_super_plates, 0.0f);

  for (int pid : plate_seeds)
  {
    int                sp_id = plate_to_sp[pid];
    float              area = static_cast<float>(plate_area[pid]);
    const PlateMotion &pm = plate_vec.at(pid);

    sp_vel_sum[sp_id] += area * pm.vel;
    sp_omega_sum[sp_id] += area * pm.omega;
    if (pm.is_ocean) sp_ocean_area[sp_id] += area;
    sp_density_sum[sp_id] += area * pm.density;
    sp_area_sum[sp_id] += area;
  }

  for (int sp = 0; sp < num_super_plates; ++sp)
  {
    float       a = std::max(1.0f, sp_area_sum[sp]);
    PlateMotion sp_pm;
    sp_pm.vel = sp_vel_sum[sp] / a;
    sp_pm.omega = sp_omega_sum[sp] / a;
    sp_pm.is_ocean = (sp_ocean_area[sp] > a * 0.5f);
    sp_pm.density = sp_density_sum[sp] / a;
    super_plate_vec[sp] = sp_pm;
  }
}

// --- Stage 3: 2D plate physics biasing (plate-physics.js)

std::vector<float> apply_plate_physics_2d(
    glm::ivec2                            coarse_shape,
    const std::vector<glm::vec2>         &coarse_pos,
    const std::vector<int>               &r_plate,
    const std::vector<int>               &plate_ids,
    std::unordered_map<int, PlateMotion> &plate_vec,
    uint                                  seed,
    float                                 blend_mult = 1.0f)
{
  int                n = coarse_shape.x * coarse_shape.y;
  std::vector<float> mantle_field(n, 0.0f);
  int                num_plates = static_cast<int>(plate_ids.size());
  if (num_plates == 0) return mantle_field;

  std::unordered_map<int, int>       plate_area;
  std::unordered_map<int, glm::vec2> plate_centroid;

  for (int pid : plate_ids)
  {
    plate_area[pid] = 0;
    plate_centroid[pid] = glm::vec2(0.0f);
  }

  for (int r = 0; r < n; ++r)
  {
    int pid = r_plate[r];
    plate_area[pid]++;
    plate_centroid[pid] += coarse_pos[r];
  }

  for (int pid : plate_ids)
  {
    float a = static_cast<float>(std::max(1, plate_area[pid]));
    plate_centroid[pid] /= a;
    plate_vec[pid].centroid = plate_centroid[pid];
  }

  float avg_area = static_cast<float>(n) / static_cast<float>(num_plates);

  // continental drag + size-velocity scaling
  std::vector<float> land_areas;
  for (int pid : plate_ids)
    if (!plate_vec[pid].is_ocean)
      land_areas.push_back(static_cast<float>(plate_area[pid]));

  float land_mean = 0.0f;
  float land_stddev = 1.0f;

  if (!land_areas.empty())
  {
    for (float a : land_areas)
      land_mean += a;
    land_mean /= static_cast<float>(land_areas.size());

    float var = 0.0f;
    for (float a : land_areas)
      var += (a - land_mean) * (a - land_mean);
    land_stddev = std::max(
        1.0f,
        std::sqrt(var / static_cast<float>(land_areas.size())));
  }

  const float cont_drag = 0.35f;
  const float ocean_drag = 1.0f;

  for (int pid : plate_ids)
  {
    float drag_factor = ocean_drag;

    if (!plate_vec[pid].is_ocean)
    {
      float sigmas_below = std::max(
          0.0f,
          (land_mean - static_cast<float>(plate_area[pid])) / land_stddev);
      float t = std::min(1.0f, sigmas_below * 0.5f);
      drag_factor = cont_drag + (ocean_drag - cont_drag) * t;
    }

    float rel_area = static_cast<float>(std::max(1, plate_area[pid])) /
                     avg_area;
    float size_factor = std::clamp(1.0f / std::pow(rel_area, 0.5f), 0.4f, 2.5f);

    plate_vec[pid].vel *= drag_factor * size_factor;
    plate_vec[pid].omega *= drag_factor * size_factor;
  }

  // boundary catalog
  std::map<std::pair<int, int>, std::vector<glm::vec2>> boundary_pts;

  for (int r = 0; r < n; ++r)
  {
    int pid_a = r_plate[r];

    for (int nb : get_neighbors(coarse_shape, r))
    {
      int pid_b = r_plate[nb];
      if (pid_a >= pid_b) continue;
      boundary_pts[{pid_a, pid_b}].push_back(0.5f *
                                             (coarse_pos[r] + coarse_pos[nb]));
    }
  }

  // mantle convection cells
  std::mt19937                          rng(seed + 9999u);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::vector<glm::vec2>                conv_points;

  for (const auto &kv : boundary_pts)
  {
    int         pid_a = kv.first.first;
    int         pid_b = kv.first.second;
    const auto &pts = kv.second;
    glm::vec2   ab = plate_centroid[pid_b] - plate_centroid[pid_a];
    float       ab_len = glm::length(ab);
    glm::vec2   normal = (ab_len > 1e-6f) ? ab / ab_len : glm::vec2(1.0f, 0.0f);
    int         conv_count = 0;

    for (const glm::vec2 &pt : pts)
    {
      glm::vec2 v_rel = velocity_at(plate_vec[pid_a], pt) -
                        velocity_at(plate_vec[pid_b], pt);
      if (glm::dot(v_rel, normal) > 0.05f) conv_count++;
    }

    if (static_cast<float>(conv_count) > static_cast<float>(pts.size()) * 0.4f)
      conv_points.insert(conv_points.end(), pts.begin(), pts.end());
  }

  const int               mantle_cells = 5;
  std::vector<MantleCell> cells;

  if (!conv_points.empty())
  {
    int num_down = std::min(3, static_cast<int>(conv_points.size()));
    cells.push_back({conv_points[rng() % conv_points.size()],
                     -1.0f,
                     (u01(rng) < 0.5f ? 1.0f : -1.0f),
                     2.0f});

    for (int i = 1; i < num_down; ++i)
    {
      float     best_d = -1.0f;
      glm::vec2 best_pt = conv_points[0];

      for (const glm::vec2 &pt : conv_points)
      {
        float min_d = std::numeric_limits<float>::max();
        for (const auto &c : cells)
        {
          glm::vec2 dv = pt - c.pos;
          min_d = std::min(min_d, glm::dot(dv, dv));
        }
        if (min_d > best_d)
        {
          best_d = min_d;
          best_pt = pt;
        }
      }

      cells.push_back({best_pt, -1.0f, (u01(rng) < 0.5f ? 1.0f : -1.0f), 0.7f});
    }
  }

  bool first_up = true;
  while (static_cast<int>(cells.size()) < mantle_cells)
  {
    glm::vec2 p(u01(rng), u01(rng));
    cells.push_back(
        {p, 1.0f, (u01(rng) < 0.5f ? 1.0f : -1.0f), first_up ? 2.0f : 0.7f});
    first_up = false;
  }

  std::unordered_map<int, glm::vec2> plate_flow;
  for (int pid : plate_ids)
    plate_flow[pid] = glm::vec2(0.0f);

  for (int r = 0; r < n; ++r)
  {
    glm::vec2 pos = coarse_pos[r];
    glm::vec2 flow(0.0f);
    float     radial_sum = 0.0f;

    for (const auto &c : cells)
    {
      glm::vec2 d = pos - c.pos;
      float     dist = glm::length(d);
      if (dist < 1e-5f) continue;

      glm::vec2 radial = d / dist;
      glm::vec2 tang(-radial.y, radial.x);
      float     str = c.strength / (0.15f + dist * dist);

      flow += radial * (c.radial_sign * str) + tang * (c.rot_sign * 0.6f * str);
      radial_sum += c.radial_sign * str;
    }

    mantle_field[r] = glm::length(flow) * (radial_sum >= 0.0f ? 1.0f : -1.0f);
    plate_flow[r_plate[r]] += flow;
  }

  float mantle_blend = std::min(0.9f, 0.45f * blend_mult);
  for (int pid : plate_ids)
  {
    glm::vec2 f = plate_flow[pid];
    float     flen = glm::length(f);
    if (flen < 1e-6f) continue;

    glm::vec2 fdir = f / flen;
    float     vlen = glm::length(plate_vec[pid].vel);
    plate_vec[pid].vel = glm::mix(plate_vec[pid].vel,
                                  fdir * std::max(0.1f, vlen),
                                  mantle_blend);

    float align = (vlen > 1e-6f) ? glm::dot(plate_vec[pid].vel / vlen, fdir)
                                 : 0.0f;
    float speed_mult = 1.0f + 0.35f * std::max(0.0f, align);
    plate_vec[pid].vel *= speed_mult;
    plate_vec[pid].omega *= speed_mult;
  }

  // slab pull & ridge push
  std::unordered_map<int, std::vector<glm::vec2>> conv_bdry;
  std::unordered_map<int, std::vector<glm::vec2>> div_bdry;

  for (const auto &kv : boundary_pts)
  {
    int         pid_a = kv.first.first;
    int         pid_b = kv.first.second;
    const auto &pts = kv.second;
    glm::vec2   ab = plate_centroid[pid_b] - plate_centroid[pid_a];
    float       ab_len = glm::length(ab);
    glm::vec2   normal = (ab_len > 1e-6f) ? ab / ab_len : glm::vec2(1.0f, 0.0f);

    int       conv_cnt = 0;
    int       div_cnt = 0;
    glm::vec2 conv_c(0.0f);
    glm::vec2 div_c(0.0f);

    for (const glm::vec2 &pt : pts)
    {
      glm::vec2 v_rel = velocity_at(plate_vec[pid_a], pt) -
                        velocity_at(plate_vec[pid_b], pt);
      float conv = glm::dot(v_rel, normal);

      if (conv > 0.05f)
      {
        conv_cnt++;
        conv_c += pt;
      }
      else if (conv < -0.05f)
      {
        div_cnt++;
        div_c += pt;
      }
    }

    if (static_cast<float>(conv_cnt) > static_cast<float>(pts.size()) * 0.3f)
    {
      glm::vec2 c = conv_c / static_cast<float>(conv_cnt);
      if (plate_vec[pid_a].is_ocean) conv_bdry[pid_a].push_back(c);
      if (plate_vec[pid_b].is_ocean) conv_bdry[pid_b].push_back(c);
    }

    if (static_cast<float>(div_cnt) > static_cast<float>(pts.size()) * 0.3f)
    {
      glm::vec2 c = div_c / static_cast<float>(div_cnt);
      div_bdry[pid_a].push_back(c);
      div_bdry[pid_b].push_back(c);
    }
  }

  float slab_blend = std::min(0.9f, 0.65f * blend_mult);
  float ridge_blend = std::min(0.9f, 0.40f * blend_mult);

  for (int pid : plate_ids)
  {
    if (plate_vec[pid].is_ocean && !conv_bdry[pid].empty())
    {
      glm::vec2 avg_c(0.0f);
      for (const glm::vec2 &p : conv_bdry[pid])
        avg_c += p;
      avg_c /= static_cast<float>(conv_bdry[pid].size());

      glm::vec2 pull = avg_c - plate_centroid[pid];
      float     plen = glm::length(pull);
      if (plen > 1e-6f)
      {
        float vlen = glm::length(plate_vec[pid].vel);
        plate_vec[pid].vel = glm::mix(plate_vec[pid].vel,
                                      (pull / plen) * std::max(0.1f, vlen),
                                      slab_blend);
      }
    }

    if (!div_bdry[pid].empty())
    {
      glm::vec2 avg_d(0.0f);
      for (const glm::vec2 &p : div_bdry[pid])
        avg_d += p;
      avg_d /= static_cast<float>(div_bdry[pid].size());

      glm::vec2 push = plate_centroid[pid] - avg_d;
      float     plen = glm::length(push);
      if (plen > 1e-6f)
      {
        float vlen = glm::length(plate_vec[pid].vel);
        plate_vec[pid].vel = glm::mix(plate_vec[pid].vel,
                                      (push / plen) * std::max(0.1f, vlen),
                                      ridge_blend);
      }
    }
  }

  return mantle_field;
}

// --- Stage 4: Collisions & Stress Propagation (elevation.js)

CollisionResult find_collisions(
    glm::ivec2                                  coarse_shape,
    const std::vector<glm::vec2>               &coarse_pos,
    const std::vector<int>                     &r_plate,
    const std::unordered_map<int, PlateMotion> &plate_vec)
{
  int   n = coarse_shape.x * coarse_shape.y;
  float dt = 1e-2f /
             std::max(1.0f, std::sqrt(static_cast<float>(n) / 10000.0f));

  CollisionResult res;
  res.r_stress.assign(n, 0.0f);
  res.r_stress_dir.assign(n, glm::vec2(0.0f));
  res.r_subduct_factor.assign(n, 0.5f);
  res.r_boundary_type.assign(n, 0);
  res.r_both_ocean.assign(n, 0);
  res.r_has_ocean.assign(n, 0);

  for (int r = 0; r < n; ++r)
  {
    int       my_plate = r_plate[r];
    int       ri = r % coarse_shape.x;
    int       rj = r / coarse_shape.x;
    float     best_comp = -std::numeric_limits<float>::infinity();
    int       best_nb = -1;
    float     best_normal_comp = 0.0f;
    glm::vec2 best_inward_dir(0.0f);

    // check 4-neighbors to detect boundary cells, but estimate boundary normal
    // from a 5x5 local window + plate centroid vector to avoid 90-degree
    // staircase quantization of the normal and stress direction
    for (int nb : get_neighbors(coarse_shape, r))
    {
      int nb_plate = r_plate[nb];
      if (my_plate != nb_plate)
      {
        glm::vec2 local_offset(0.0f);
        for (int dy = -2; dy <= 2; ++dy)
        {
          int ny = rj + dy;
          if (ny < 0 || ny >= coarse_shape.y) continue;
          for (int dx = -2; dx <= 2; ++dx)
          {
            int nx = ri + dx;
            if (nx < 0 || nx >= coarse_shape.x) continue;
            int w_idx = ny * coarse_shape.x + nx;
            if (r_plate[w_idx] == nb_plate)
            {
              glm::vec2 diff = coarse_pos[r] - coarse_pos[w_idx];
              float     dl = glm::length(diff);
              if (dl > 1e-8f) local_offset += diff / (dl * dl);
            }
          }
        }

        glm::vec2 c_diff = plate_vec.at(my_plate).centroid -
                           plate_vec.at(nb_plate).centroid;
        float     c_len = glm::length(c_diff);
        glm::vec2 c_dir = (c_len > 1e-6f) ? (c_diff / c_len)
                                          : glm::vec2(1.0f, 0.0f);
        float     loc_len = glm::length(local_offset);
        glm::vec2 loc_dir = (loc_len > 1e-6f) ? (local_offset / loc_len)
                                              : c_dir;
        glm::vec2 inward_dir = glm::normalize(0.65f * loc_dir + 0.35f * c_dir);

        glm::vec2 v1 = velocity_at(plate_vec.at(my_plate), coarse_pos[r]);
        glm::vec2 v2 = velocity_at(plate_vec.at(nb_plate), coarse_pos[nb]);
        glm::vec2 rv = v1 - v2;
        float     normal_comp = -glm::dot(rv, inward_dir);
        float     comp = normal_comp * dt;

        if (comp > best_comp)
        {
          best_comp = comp;
          best_nb = nb;
          best_normal_comp = normal_comp;
          best_inward_dir = inward_dir;
        }
      }
    }

    if (best_nb != -1)
    {
      int  nb_plate = r_plate[best_nb];
      bool collided = (best_comp > 0.25f * dt);
      bool r_ocean = plate_vec.at(my_plate).is_ocean;
      bool n_ocean = plate_vec.at(nb_plate).is_ocean;

      res.r_both_ocean[r] = (r_ocean && n_ocean) ? 1 : 0;
      res.r_has_ocean[r] = (r_ocean || n_ocean) ? 1 : 0;

      float thresh = 0.1f;
      if (best_normal_comp > thresh)
        res.r_boundary_type[r] = 1; // convergent
      else if (best_normal_comp < -thresh)
        res.r_boundary_type[r] = 2; // divergent
      else
        res.r_boundary_type[r] = 3; // transform

      if (collided)
      {
        res.r_stress[r] = (best_comp / dt) * pair_intensity(my_plate, nb_plate);
        res.r_stress_dir[r] = best_inward_dir;
      }

      float my_dens = plate_vec.at(my_plate).density;
      float nb_dens = plate_vec.at(nb_plate).density;
      float dens_diff = my_dens - nb_dens;
      res.r_subduct_factor[r] = std::clamp(
          0.5f + 0.5f * std::tanh(dens_diff * 8.0f),
          0.0f,
          1.0f);

      if (r_ocean && n_ocean)
      {
        if (collided)
          res.coastline_r.insert(r);
        else
          res.ocean_r.insert(r);
      }
      else if (!r_ocean && !n_ocean)
      {
        if (collided)
        {
          if (res.r_subduct_factor[r] < 0.55f)
            res.mountain_r.insert(r);
          else
            res.coastline_r.insert(r);
        }
      }
      else
      {
        if (collided)
          res.mountain_r.insert(r);
        else
          res.coastline_r.insert(r);
      }
    }
  }

  return res;
}

void propagate_stress(glm::ivec2                                  coarse_shape,
                      const std::vector<glm::vec2>               &coarse_pos,
                      const std::vector<int>                     &r_plate,
                      const std::unordered_map<int, PlateMotion> &plate_vec,
                      std::vector<float>                         &r_stress,
                      std::vector<glm::vec2>                     &r_stress_dir,
                      std::vector<float> &r_subduct_factor,
                      float               base_decay,
                      float               subduct_base_decay,
                      float               scale_factor,
                      int                 num_passes)
{
  int              n = coarse_shape.x * coarse_shape.y;
  std::vector<int> frontier;

  for (int r = 0; r < n; ++r)
    if (r_stress[r] > 0.01f) frontier.push_back(r);

  const int   dx8[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
  const int   dy8[8] = {0, 0, -1, 1, -1, -1, 1, 1};
  const float step8[8] = {1.0f,
                          1.0f,
                          1.0f,
                          1.0f,
                          1.41421356f,
                          1.41421356f,
                          1.41421356f,
                          1.41421356f};

  for (int pass = 0; pass < num_passes && !frontier.empty(); ++pass)
  {
    std::vector<int> next_frontier;

    for (int r : frontier)
    {
      int plate = r_plate[r];
      if (plate_vec.at(plate).is_ocean) continue;

      float sf = r_subduct_factor[r];
      float raw_decay = (sf > 0.5f) ? subduct_base_decay : base_decay;

      glm::vec2 sd = r_stress_dir[r];
      bool      has_dir = (glm::dot(sd, sd) > 1e-8f);
      int       ri = r % coarse_shape.x;
      int       rj = r / coarse_shape.x;

      for (int k = 0; k < 8; ++k)
      {
        int ni = ri + dx8[k];
        int nj = rj + dy8[k];
        if (ni < 0 || ni >= coarse_shape.x || nj < 0 || nj >= coarse_shape.y)
          continue;

        int nb = nj * coarse_shape.x + ni;
        if (plate_vec.at(r_plate[nb]).is_ocean) continue;

        glm::vec2 td = coarse_pos[nb] - coarse_pos[r];
        float     t_len = glm::length(td);
        float     dir_base = 1.0f;

        if (has_dir && t_len > 1e-8f)
        {
          float alignment = glm::dot(sd, td / t_len);
          dir_base = std::max(0.55f, 0.75f + 0.25f * alignment);
        }

        // resolution-invariant decay per physical distance unit
        float step_decay = std::pow(raw_decay * dir_base,
                                    step8[k] / std::max(1e-3f, scale_factor));
        float propagated = r_stress[r] * step_decay;
        if (propagated < 0.005f) continue;

        if (propagated > r_stress[nb])
        {
          r_stress[nb] = propagated;
          r_subduct_factor[nb] = sf;
          next_frontier.push_back(nb);

          if (has_dir && t_len > 1e-8f)
          {
            glm::vec2 b = sd * 0.8f + (td / t_len) * 0.2f;
            float     b_len = glm::length(b);
            if (b_len > 1e-8f) r_stress_dir[nb] = b / b_len;
          }
        }
      }
    }

    frontier.swap(next_frontier);
  }

  // smooth propagated stress & subduction factor to remove directional ray
  // seams
  smooth_scalar_field(coarse_shape, r_stress, 2.5f * scale_factor);
  smooth_scalar_field(coarse_shape, r_subduct_factor, 3.0f * scale_factor);
}

// Bilateral-weighted Laplacian smoothing locking coastline cells
// (terrain-post.js)
void smooth_elevation(glm::ivec2                  coarse_shape,
                      std::vector<float>         &r_elevation,
                      const std::vector<uint8_t> &r_is_ocean,
                      int                         iterations,
                      float                       strength)
{
  int                  n = coarse_shape.x * coarse_shape.y;
  std::vector<float>   tmp(n, 0.0f);
  std::vector<uint8_t> locked(n, 0);

  for (int r = 0; r < n; ++r)
  {
    if (r_is_ocean[r])
    {
      if (r_elevation[r] > 0.0f) locked[r] = 1;
      continue;
    }

    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (r_is_ocean[nb])
      {
        locked[r] = 1;
        break;
      }
    }
  }

  for (int iter = 0; iter < iterations; ++iter)
  {
    for (int r = 0; r < n; ++r)
    {
      if (locked[r])
      {
        tmp[r] = r_elevation[r];
        continue;
      }

      float h = r_elevation[r];
      float w_sum = 0.0f;
      float h_sum = 0.0f;

      for (int nb : get_neighbors(coarse_shape, r))
      {
        float nh = r_elevation[nb];
        float diff = std::abs(nh - h);
        float w = 1.0f / (1.0f + diff * 12.0f);
        w_sum += w;
        h_sum += nh * w;
      }

      if (w_sum > 0.0f)
      {
        float avg = h_sum / w_sum;
        tmp[r] = h + (avg - h) * strength;
      }
      else
      {
        tmp[r] = h;
      }
    }

    r_elevation.swap(tmp);
  }
}

} // namespace

// --- Public API

Array tectonic_super_plates(glm::ivec2   shape,
                            int          plate_count,
                            uint         seed,
                            float        continental_ratio,
                            int          smoothing_passes,
                            float        relief_amp,
                            float        boundary_width,
                            const Array *p_dx,
                            const Array *p_dy,
                            Array       *p_continental_mask,
                            Array       *p_ranges,
                            Array       *p_faults,
                            Array       *p_super_plate_id)
{
  Array height(shape);

  if (p_continental_mask) *p_continental_mask = Array(shape);
  if (p_ranges) *p_ranges = Array(shape);
  if (p_faults) *p_faults = Array(shape);
  if (p_super_plate_id) *p_super_plate_id = Array(shape);

  if (plate_count <= 0) return height;

  // coarse reference grid (~40K regions, resolution-independent topology)
  const int              coarse_res = 256;
  const glm::ivec2       coarse_shape(coarse_res, coarse_res);
  const int              n = coarse_shape.x * coarse_shape.y;
  std::vector<glm::vec2> coarse_pos = build_coarse_positions(coarse_shape);

  // 1. generate fine plates & assign ocean/land continents
  float scale_factor = std::sqrt(static_cast<float>(n) / 10000.0f);
  int   eff_smooth = std::max(
      smoothing_passes,
      static_cast<int>(
          std::round(static_cast<float>(smoothing_passes) * scale_factor)));
  std::vector<int>                     r_plate;
  std::vector<int>                     plate_seeds;
  std::unordered_map<int, PlateMotion> plate_vec;
  generate_plates(coarse_shape,
                  coarse_pos,
                  plate_count,
                  seed,
                  eff_smooth,
                  r_plate,
                  plate_seeds,
                  plate_vec);

  assign_ocean_land(coarse_shape,
                    coarse_pos,
                    r_plate,
                    plate_seeds,
                    seed,
                    continental_ratio,
                    plate_vec);

  // 2. apply plate physics on fine plates and build super-plates
  std::vector<float> mantle_field = apply_plate_physics_2d(coarse_shape,
                                                           coarse_pos,
                                                           r_plate,
                                                           plate_seeds,
                                                           plate_vec,
                                                           seed,
                                                           1.0f);

  std::vector<int>                     r_super_plate;
  std::unordered_map<int, PlateMotion> super_plate_vec;
  int                                  num_super_plates = 0;
  build_super_plates(coarse_shape,
                     r_plate,
                     plate_seeds,
                     plate_vec,
                     r_super_plate,
                     super_plate_vec,
                     num_super_plates);

  std::vector<int> sp_ids;
  sp_ids.reserve(num_super_plates);
  for (int sp = 0; sp < num_super_plates; ++sp)
    sp_ids.push_back(sp);

  apply_plate_physics_2d(coarse_shape,
                         coarse_pos,
                         r_super_plate,
                         sp_ids,
                         super_plate_vec,
                         seed + 77u,
                         1.6f);

  // 3. Stage 1 of elevation.js: computeTectonicState (small + super collisions
  // & stress)
  CollisionResult small_col = find_collisions(coarse_shape,
                                              coarse_pos,
                                              r_plate,
                                              plate_vec);
  CollisionResult super_col = find_collisions(coarse_shape,
                                              coarse_pos,
                                              r_super_plate,
                                              super_plate_vec);

  std::set<int> mountain_r = super_col.mountain_r;
  std::set<int> ocean_r = super_col.ocean_r;
  std::set<int> coastline_r;
  for (int r : super_col.coastline_r)
    if (!mountain_r.count(r)) coastline_r.insert(r);

  std::vector<int8_t>  r_boundary_type = super_col.r_boundary_type;
  std::vector<uint8_t> r_both_ocean = super_col.r_both_ocean;
  std::vector<uint8_t> r_has_ocean = super_col.r_has_ocean;

  float spread = std::max(2.0f, boundary_width * 100.0f);
  float base_decay = std::clamp(0.5f + spread * 0.04f, 0.5f, 0.92f);
  float subduct_base_decay = base_decay * 0.45f;
  int   num_stress_passes = std::max(
      1,
      static_cast<int>(std::round(spread * 3.0f * scale_factor)));

  propagate_stress(coarse_shape,
                   coarse_pos,
                   r_plate,
                   plate_vec,
                   small_col.r_stress,
                   small_col.r_stress_dir,
                   small_col.r_subduct_factor,
                   base_decay,
                   subduct_base_decay,
                   scale_factor,
                   num_stress_passes);

  propagate_stress(coarse_shape,
                   coarse_pos,
                   r_super_plate,
                   super_plate_vec,
                   super_col.r_stress,
                   super_col.r_stress_dir,
                   super_col.r_subduct_factor,
                   base_decay,
                   subduct_base_decay,
                   scale_factor,
                   num_stress_passes);

  const float        small_w = 0.58f;
  const float        super_w = 0.88f;
  std::vector<float> r_stress(n, 0.0f);
  std::vector<float> r_subduct_factor(n, 0.5f);

  float mantle_max = 0.0f;
  for (int r = 0; r < n; ++r)
    mantle_max = std::max(mantle_max, std::abs(mantle_field[r]));

  for (int r = 0; r < n; ++r)
  {
    float ws = small_w * small_col.r_stress[r];
    float wp = super_w * super_col.r_stress[r];
    float tot = ws + wp;
    r_stress[r] = tot;

    if (tot > 1e-6f)
      r_subduct_factor[r] = (ws * small_col.r_subduct_factor[r] +
                             wp * super_col.r_subduct_factor[r]) /
                            tot;
    else
      r_subduct_factor[r] = 0.5f * (small_col.r_subduct_factor[r] +
                                    super_col.r_subduct_factor[r]);

    if (mantle_max > 1e-6f && r_stress[r] > 1e-6f)
    {
      float m_norm = mantle_field[r] / mantle_max;
      r_stress[r] *= (1.0f + 0.40f * std::max(-0.5f, m_norm));
    }
  }

  smooth_scalar_field(coarse_shape, r_stress, 2.0f * scale_factor);
  smooth_scalar_field(coarse_shape, r_subduct_factor, 2.5f * scale_factor);

  std::set<int> stress_mountain_r;
  for (int r : mountain_r)
    if (r_subduct_factor[r] < 0.55f) stress_mountain_r.insert(r);

  // 97th-percentile maxStress
  std::vector<float> stress_vals;
  float              max_stress = 0.0f;
  for (int r = 0; r < n; ++r)
  {
    if (r_stress[r] > 0.01f) stress_vals.push_back(r_stress[r]);
    if (r_stress[r] > max_stress) max_stress = r_stress[r];
  }
  if (!stress_vals.empty())
  {
    std::sort(stress_vals.begin(), stress_vals.end());
    size_t idx = std::min(stress_vals.size() - 1,
                          static_cast<size_t>(stress_vals.size() * 0.97f));
    max_stress = stress_vals[idx];
  }
  if (max_stress < 0.01f) max_stress = 1.0f;

  // 4. Stage 2 of elevation.js: computeSpatialFields (watertight barriers, no
  //    single-pixel point seeds that cast directional shadow cones)
  std::vector<uint8_t> r_is_ocean(n, 0);
  for (int r = 0; r < n; ++r)
    if (plate_vec.at(r_plate[r]).is_ocean) r_is_ocean[r] = 1;

  std::set<int> coast_seeds;
  std::set<int> land_coast_seeds;
  std::set<int> ocean_barriers;

  for (int r = 0; r < n; ++r)
  {
    if (r_is_ocean[r])
    {
      ocean_barriers.insert(r);
    }
    else
    {
      for (int nb : get_neighbors(coarse_shape, r))
      {
        if (r_is_ocean[nb])
        {
          coast_seeds.insert(nb);
          land_coast_seeds.insert(r);
        }
      }
    }
  }

  std::vector<float> dist_mountain = assign_distance_field(coarse_shape,
                                                           stress_mountain_r,
                                                           ocean_barriers);
  std::vector<float> dist_coast = assign_distance_field(coarse_shape,
                                                        coast_seeds,
                                                        {});
  std::vector<float> dist_coast_land = assign_distance_field(coarse_shape,
                                                             land_coast_seeds,
                                                             ocean_barriers);

  // coast boundary BFS
  int max_cd = std::max(8, static_cast<int>(std::round(8.0f * scale_factor)));
  std::vector<float>   d_bdry(n, static_cast<float>(max_cd + 1));
  std::vector<uint8_t> coast_convergent(n, 0);
  std::vector<int>     coast_q;

  for (int r = 0; r < n; ++r)
  {
    uint8_t r_oc = r_is_ocean[r];
    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (r_is_ocean[nb] != r_oc)
      {
        d_bdry[r] = 0.0f;
        coast_convergent[r] = (r_boundary_type[r] == 1) ? 1 : 0;
        coast_q.push_back(r);
        break;
      }
    }
  }

  for (size_t qi = 0; qi < coast_q.size(); ++qi)
  {
    int   r = coast_q[qi];
    float nd = d_bdry[r] + 1.0f;
    if (nd > static_cast<float>(max_cd)) continue;

    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (nd < d_bdry[nb])
      {
        d_bdry[nb] = nd;
        coast_convergent[nb] = coast_convergent[r];
        coast_q.push_back(nb);
      }
    }
  }

  // rift, mid-ocean ridge, and fracture zone BFS
  float       rift_hw = std::max(2.0f, std::round(3.2f * scale_factor));
  float       ridge_hw = std::max(2.0f, std::round(4.0f * scale_factor));
  float       fracture_hw = std::max(2.0f, std::round(3.0f * scale_factor));
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> rift_dist(n, inf);
  std::vector<float> ridge_dist(n, inf);
  std::vector<float> fracture_dist(n, inf);
  std::vector<int>   rift_q;
  std::vector<int>   ridge_q;
  std::vector<int>   fracture_q;

  for (int r = 0; r < n; ++r)
  {
    if (r_boundary_type[r] == 2 && !r_has_ocean[r])
    {
      rift_dist[r] = 0.0f;
      rift_q.push_back(r);
    }
    if (r_boundary_type[r] == 2 && r_both_ocean[r])
    {
      ridge_dist[r] = 0.0f;
      ridge_q.push_back(r);
    }
    if (r_boundary_type[r] == 3 && r_both_ocean[r])
    {
      fracture_dist[r] = 0.0f;
      fracture_q.push_back(r);
    }
  }

  for (size_t qi = 0; qi < rift_q.size(); ++qi)
  {
    int   r = rift_q[qi];
    float nd = rift_dist[r] + 1.0f;
    if (nd > rift_hw) continue;
    int sp = r_super_plate[r];

    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (nd < rift_dist[nb] && r_super_plate[nb] == sp && !r_is_ocean[nb])
      {
        rift_dist[nb] = nd;
        rift_q.push_back(nb);
      }
    }
  }

  for (size_t qi = 0; qi < ridge_q.size(); ++qi)
  {
    int   r = ridge_q[qi];
    float nd = ridge_dist[r] + 1.0f;
    if (nd > ridge_hw) continue;

    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (nd < ridge_dist[nb] && r_is_ocean[nb])
      {
        ridge_dist[nb] = nd;
        ridge_q.push_back(nb);
      }
    }
  }

  for (size_t qi = 0; qi < fracture_q.size(); ++qi)
  {
    int   r = fracture_q[qi];
    float nd = fracture_dist[r] + 1.0f;
    if (nd > fracture_hw) continue;

    for (int nb : get_neighbors(coarse_shape, r))
    {
      if (nd < fracture_dist[nb] && r_is_ocean[nb])
      {
        fracture_dist[nb] = nd;
        fracture_q.push_back(nb);
      }
    }
  }

  // 5. Stage 3 & 4 of elevation.js: classifyTerrain & buildSkeleton
  float interior_band = std::max(4.0f, std::round(16.0f * scale_factor));
  float tectonic_reach = std::max(6.0f, std::round(20.0f * scale_factor));
  float plateau_start = std::max(2.0f, std::round(3.0f * scale_factor));
  float ridge_sigma_base = std::max(2.0f, std::round(5.0f * scale_factor));
  float ridge_peak_shift = std::max(1.0f, std::round(2.0f * scale_factor));
  float ridge_extent = std::max(4.0f, std::round(10.0f * scale_factor));

  std::unordered_map<int, float> plate_base_height;
  {
    std::mt19937                    rng_bh(seed + 777u);
    std::normal_distribution<float> norm_bh(-0.15f, 0.025f);
    for (int pid : plate_seeds)
      if (!plate_vec.at(pid).is_ocean) plate_base_height[pid] = norm_bh(rng_bh);
  }

  // smooth per-plate base height across internal plate sutures
  std::vector<float> r_plate_bh(n, 0.0f);
  for (int r = 0; r < n; ++r)
  {
    auto it_bh = plate_base_height.find(r_plate[r]);
    if (it_bh != plate_base_height.end()) r_plate_bh[r] = it_bh->second;
  }
  smooth_scalar_field(coarse_shape, r_plate_bh, 3.0f * scale_factor);

  std::vector<float> r_elevation(n, 0.0f);
  Array              cont_field(coarse_shape);
  Array              range_field(coarse_shape);
  Array              fault_field(coarse_shape);

  const float eps = 1e-3f;
  for (int r = 0; r < n; ++r)
  {
    int    ci = r % coarse_res;
    int    cj = r / coarse_res;
    bool   is_ocean_plate = (r_is_ocean[r] != 0);
    float  sf_r = r_subduct_factor[r];
    float  stress_norm = std::min(1.0f, r_stress[r] / max_stress);
    int8_t btype = r_boundary_type[r];

    cont_field(ci, cj) = is_ocean_plate ? 0.0f : 1.0f;
    range_field(ci, cj) = stress_norm;

    // watertight harmonic distance-ratio base (0 at coast, +0.45 at mountain)
    float asymmetry = 1.0f + (sf_r - 0.5f) * 0.8f;
    float a = dist_mountain[r] * asymmetry + eps;
    float c = (is_ocean_plate ? dist_coast[r] : dist_coast_land[r]) + eps;
    float base_elev = 0.0f;

    if (!is_ocean_plate)
    {
      if (!std::isinf(a) && !std::isinf(c))
      {
        float inv_a = 1.0f / a;
        float inv_c = 1.0f / c;
        base_elev = (inv_a / (inv_a + inv_c)) * 0.45f;
      }
      else
      {
        base_elev = 0.15f;
      }
    }

    float elev = base_elev;
    float d_mtn = dist_mountain[r];
    float eff_reach = (sf_r > 0.5f)
                          ? tectonic_reach * (0.35f + 0.3f * (1.0f - sf_r))
                          : tectonic_reach;
    float raw_prox = (std::isinf(d_mtn) || d_mtn >= eff_reach)
                         ? 0.0f
                         : (1.0f - d_mtn / eff_reach);
    float tec_activity = std::max(stress_norm, raw_prox * raw_prox * raw_prox);

    if (!is_ocean_plate)
    {
      // --- LAND (elevation.js lines 931-1151)
      elev += r_plate_bh[r];

      if (sf_r > 0.5f && elev > 0.0f)
      {
        float supp = (sf_r - 0.5f) * 2.0f;
        elev *= (1.0f - supp * 0.42f);
      }

      // stress uplift / depression
      if (stress_norm > 0.01f)
      {
        float stress_mag = stress_norm * stress_norm * 0.32f * relief_amp;
        float uplift = stress_mag * (1.0f - sf_r);
        float depress = stress_mag * 0.4f * sf_r;
        elev += (uplift - depress);
      }

      // foreland basin
      if (!std::isinf(d_mtn) && stress_norm < 0.15f && sf_r < 0.50f)
      {
        float foreland_w = std::max(2.0f, std::round(interior_band * 0.3f));
        if (d_mtn < foreland_w)
        {
          float t = d_mtn / foreland_w;
          float profile = 0.0f;
          if (t < 0.2f)
          {
            float s = t / 0.2f;
            profile = s * s * (3.0f - 2.0f * s);
          }
          else
          {
            float s = (t - 0.2f) / 0.8f;
            profile = 1.0f - s * s * (3.0f - 2.0f * s);
          }
          float stress_fade = 1.0f - std::min(1.0f, stress_norm / 0.15f);
          elev -= 0.05f * profile * stress_fade * 0.75f;
        }
      }

      // rift valley graben
      float rd = rift_dist[r];
      if (!std::isinf(rd))
      {
        float floor_end = 0.35f * scale_factor;
        float shoulder_end = floor_end + 0.5f * scale_factor;
        float local_hw = floor_end + 2.75f * scale_factor;

        if (rd <= local_hw + 0.5f)
        {
          float rift_eff = 0.0f;
          if (rd <= 0.5f)
          {
            rift_eff = -0.12f;
          }
          else if (rd <= floor_end)
          {
            float t = (floor_end > 0.0f) ? (rd / floor_end) : 1.0f;
            rift_eff = -0.08f * (1.0f - t * 0.3f);
          }
          else if (rd <= shoulder_end)
          {
            rift_eff = 0.25f * relief_amp;
          }
          else if (local_hw > shoulder_end)
          {
            float t = std::clamp((rd - shoulder_end) /
                                     (local_hw - shoulder_end),
                                 0.0f,
                                 1.0f);
            float fade = t * t * (3.0f - 2.0f * t);
            rift_eff = 0.25f * relief_amp * (1.0f - fade);
          }
          elev += rift_eff;
          fault_field(ci, cj) = std::max(
              fault_field(ci, cj),
              1.0f - std::min(1.0f, rd / std::max(1.0f, local_hw)));
        }
      }

      // convergent ridgeline (smoothly varying signed distance across sf_r =
      // 0.5)
      if (!std::isinf(d_mtn) && d_mtn < ridge_extent && stress_norm > 0.01f)
      {
        float sf_asym = std::abs(sf_r - 0.5f) * 2.0f;
        float signed_d = std::tanh((sf_r - 0.5f) * 6.0f) * d_mtn;
        float peak_pos = -sf_asym * ridge_peak_shift;
        float d_from_peak = signed_d - peak_pos;
        float local_sigma = ridge_sigma_base * (0.75f + 0.5f * stress_norm);
        float sigma = (d_from_peak > 0.0f)
                          ? local_sigma * (1.0f - sf_asym * 0.6f)
                          : local_sigma * (1.0f + sf_asym * 0.5f);
        float safe_sigma = std::max(0.5f, sigma);
        float gauss = std::exp(-0.5f * (d_from_peak * d_from_peak) /
                               (safe_sigma * safe_sigma));
        elev += gauss * stress_norm * 0.18f * relief_amp;
      }

      // continental interior uplift
      float lcd = dist_coast_land[r];
      if (!std::isinf(lcd))
      {
        float mtn_boost = 0.0f;
        if (!std::isinf(d_mtn) && sf_r < 0.50f && d_mtn < lcd)
        {
          float prox = std::max(0.0f,
                                1.0f - d_mtn / std::max(1.0f, tectonic_reach));
          mtn_boost = prox * interior_band * 0.3f;
        }
        float eff_lcd = lcd + mtn_boost;
        float t_down = std::min(eff_lcd / interior_band, 1.0f);
        float s_down = t_down * t_down * (3.0f - 2.0f * t_down);
        float t_up = std::min(eff_lcd / (interior_band * 0.4f), 1.0f);
        float s_up = t_up * t_up * (3.0f - 2.0f * t_up);

        float interior_base = 0.09f;
        float interior_uplift = interior_base + tec_activity * 0.16f;
        float coastal_dep = -0.064f;
        elev += coastal_dep * (1.0f - s_down) + interior_uplift * s_up;

        // plateau uplift boost
        if (sf_r < 0.45f && !std::isinf(d_mtn) && d_mtn > plateau_start &&
            tec_activity > 0.1f)
          elev += 0.04f * tec_activity * (1.0f - sf_r);

        // passive margin coastal plain suppression
        float coast_plain_w = std::max(6.0f, std::round(18.0f * scale_factor));
        if (lcd < coast_plain_w && d_bdry[r] <= static_cast<float>(max_cd) &&
            !coast_convergent[r])
        {
          float t = lcd / coast_plain_w;
          float fade = t * t * (3.0f - 2.0f * t);
          float supp_str = 0.6f * (1.0f - fade);
          if (elev > 0.02f) elev -= (elev - 0.02f) * supp_str;
        }

        // soft interior floor & smooth shoreline ramp to sea level (z = 0)
        float shore_t = std::clamp((lcd + 0.5f) / (3.0f * scale_factor),
                                   0.0f,
                                   1.0f);
        float shore_ramp = shore_t * (2.0f - shore_t);
        elev *= shore_ramp;

        bool in_rift_floor = (!std::isinf(rd) &&
                              rd <= 0.35f * scale_factor + 0.5f);
        if (!in_rift_floor)
        {
          float floor_ramp = std::min(1.0f,
                                      (lcd + 0.5f) / (5.0f * scale_factor));
          float min_elev = 0.008f * floor_ramp;
          if (elev < min_elev) elev = min_elev;
        }
      }
    }
    else
    {
      // --- OCEAN (elevation.js lines 1152-1229)
      float dc = dist_coast[r];
      bool  active_margin = (coast_convergent[r] == 1);
      float shelf_w = active_margin
                          ? std::max(2.0f, std::round(4.0f * scale_factor))
                          : std::max(4.0f, std::round(12.0f * scale_factor));
      float slope_w = std::max(3.0f, std::round(7.0f * scale_factor));
      float total_margin = shelf_w + slope_w;

      // continuous shelf -> slope -> abyss profile starting near sea level at
      // dc = 0
      float ocean_base = -0.35f;
      if (dc < shelf_w)
      {
        float t = dc / shelf_w;
        ocean_base = -0.005f - 0.135f * (t * (2.0f - t));
      }
      else if (dc < total_margin)
      {
        float t = (dc - shelf_w) / slope_w;
        float s = t * t * (3.0f - 2.0f * t);
        ocean_base = -0.14f - 0.21f * s;
      }

      elev = std::min(elev, ocean_base);

      // mid-ocean ridge uplift
      float rd = ridge_dist[r];
      if (!std::isinf(rd) && rd <= ridge_hw)
      {
        float t = rd / ridge_hw;
        float ridge_fade = (1.0f - t) * (1.0f - t);
        elev += 0.12f * ridge_fade * relief_amp;
        fault_field(ci, cj) = std::max(fault_field(ci, cj), ridge_fade);
      }

      // fracture zone depression
      float fd = fracture_dist[r];
      if (!std::isinf(fd) && fd <= fracture_hw)
      {
        float ft = fd / fracture_hw;
        elev -= 0.03f * (1.0f - ft) * relief_amp;
        fault_field(ci, cj) = std::max(fault_field(ci, cj), 1.0f - ft);
      }

      // subduction trench at foot of continental slope (not at dc = 0
      // shoreline)
      if (active_margin && dc < total_margin + slope_w)
      {
        float trench_center = 0.85f * total_margin;
        float trench_sigma = std::max(1.5f, 0.35f * slope_w);
        float dt = (dc - trench_center) / trench_sigma;
        float trench_env = std::exp(-0.5f * dt * dt);
        elev -= 0.18f * trench_env * relief_amp;
      }
      else if (btype == 1 && r_both_ocean[r])
      {
        elev -= (0.15f + 0.15f * stress_norm) * relief_amp;
      }

      if (elev > -0.005f) elev = -0.005f;
    }

    r_elevation[r] = elev;
  }

  // Stage 10, 11, 12 of elevation.js: dynamic topography, final shaping & fixup
  if (mantle_max > 1e-6f)
  {
    for (int r = 0; r < n; ++r)
    {
      float mn = mantle_field[r] / mantle_max;
      r_elevation[r] += (mn > 0.0f) ? (mn * 0.035f) : (mn * 0.025f);
    }
  }

  for (int r = 0; r < n; ++r)
  {
    if (r_elevation[r] > 0.0f) r_elevation[r] = std::pow(r_elevation[r], 0.90f);

    float e = r_elevation[r];
    r_elevation[r] = e - std::abs(e) * e * 0.07f;
  }

  // hypsometric curve shaping (elevation.js lines 2446-2477)
  {
    std::vector<int> land_regions;
    for (int r = 0; r < n; ++r)
      if (r_elevation[r] > 0.0f) land_regions.push_back(r);

    size_t nl = land_regions.size();
    if (nl > 1)
    {
      std::sort(land_regions.begin(),
                land_regions.end(),
                [&](int a, int b) { return r_elevation[a] < r_elevation[b]; });

      float min_land = r_elevation[land_regions.front()];
      float max_land = r_elevation[land_regions.back()];
      float range_land = max_land - min_land;

      if (range_land > 0.01f)
      {
        for (size_t idx = 0; idx < nl; ++idx)
        {
          int   r = land_regions[idx];
          float rank = static_cast<float>(idx) / static_cast<float>(nl - 1);
          float target_pct = 0.0f;

          if (rank < 0.60f)
          {
            target_pct = 0.25f * (rank / 0.60f);
          }
          else if (rank < 0.85f)
          {
            target_pct = 0.25f + 0.35f * ((rank - 0.60f) / 0.25f);
          }
          else
          {
            float t = (rank - 0.85f) / 0.15f;
            target_pct = 0.60f + 0.40f * std::pow(t, 0.7f);
          }

          float target_elev = min_land + target_pct * range_land;
          r_elevation[r] = r_elevation[r] * 0.60f + target_elev * 0.40f;
        }
      }
    }
  }

  // 6. Bilateral Laplacian smoothing locking coastline cells (terrain-post.js)
  int smooth_iters = std::max(
      4,
      static_cast<int>(std::round(4.0f * scale_factor)));
  smooth_elevation(coarse_shape, r_elevation, r_is_ocean, smooth_iters, 0.45f);

  Array elev_field(coarse_shape);
  for (int j = 0; j < coarse_res; ++j)
    for (int i = 0; i < coarse_res; ++i)
      elev_field(i, j) = r_elevation[j * coarse_res + i];

  // 7. Upsample onto target Array shape via Array::get_value_bicubic_at
  //    and add full-resolution tectonic & ridged detail
  Array ridge_noise = noise_fbm(NoiseType::PERLIN,
                                shape,
                                {12.0f, 12.0f},
                                seed + 101u,
                                6,
                                0.5f);
  Array detail_noise = noise_fbm(NoiseType::PERLIN,
                                 shape,
                                 {6.0f, 6.0f},
                                 seed + 202u,
                                 6,
                                 0.5f);

  for (int j = 0; j < shape.y; ++j)
  {
    float v = (static_cast<float>(j) + 0.5f) / static_cast<float>(shape.y);

    for (int i = 0; i < shape.x; ++i)
    {
      float u = (static_cast<float>(i) + 0.5f) / static_cast<float>(shape.x);
      float px = std::clamp(u + (p_dx ? (*p_dx)(i, j) : 0.0f), 0.0f, 0.9999f);
      float py = std::clamp(v + (p_dy ? (*p_dy)(i, j) : 0.0f), 0.0f, 0.9999f);

      float gx = std::clamp(px * static_cast<float>(coarse_res) - 0.5f,
                            0.0f,
                            static_cast<float>(coarse_res - 1));
      float gy = std::clamp(py * static_cast<float>(coarse_res) - 0.5f,
                            0.0f,
                            static_cast<float>(coarse_res - 1));
      int ix = std::clamp(static_cast<int>(std::floor(gx)), 0, coarse_res - 2);
      int iy = std::clamp(static_cast<int>(std::floor(gy)), 0, coarse_res - 2);
      float tx = gx - static_cast<float>(ix);
      float ty = gy - static_cast<float>(iy);

      int ci = std::clamp(static_cast<int>(px * coarse_res), 0, coarse_res - 1);
      int cj = std::clamp(static_cast<int>(py * coarse_res), 0, coarse_res - 1);
      int sp_a = r_super_plate[cj * coarse_res + ci];

      float h = elev_field.get_value_bicubic_at(ix, iy, tx, ty);
      float cont = std::clamp(cont_field.get_value_bicubic_at(ix, iy, tx, ty),
                              0.0f,
                              1.0f);
      float range_val = std::clamp(
          range_field.get_value_bicubic_at(ix, iy, tx, ty),
          0.0f,
          1.0f);
      float fault_val = std::clamp(
          fault_field.get_value_bicubic_at(ix, iy, tx, ty),
          0.0f,
          1.0f);

      // ridged mountain detail + continental/oceanic surface texture at full
      // res
      float ridged = 1.0f - std::abs(ridge_noise(i, j));
      ridged = ridged * ridged;
      float d_tex = detail_noise(i, j);

      h += relief_amp * range_val * (0.28f * ridged + 0.08f * d_tex);
      h += cont * (0.06f * d_tex) + (1.0f - cont) * (0.03f * d_tex);

      height(i, j) = h;

      if (p_continental_mask) (*p_continental_mask)(i, j) = cont;
      if (p_ranges) (*p_ranges)(i, j) = range_val;
      if (p_faults) (*p_faults)(i, j) = fault_val;
      if (p_super_plate_id)
        (*p_super_plate_id)(i, j) = static_cast<float>(sp_a);
    }
  }

  return height;
}

} // namespace hmap
