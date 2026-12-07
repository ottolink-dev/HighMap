/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>

#include "highmap/core/communicator_interface.hpp"
#include "highmap/geometry/cloud.hpp"
#include "highmap/geometry/kd_tree.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/terrain_tri_mesh.hpp"
#include "highmap/world/biome/biome_lut.hpp"

namespace hmap
{

namespace
{

int find_nearest_entry(const std::vector<BiomeLUTEntry> &entries,
                       const std::vector<float>         &clamped_coords)
{
  if (entries.empty()) return -1;

  int   best_id = 0;
  float best_dist_sq = std::numeric_limits<float>::max();

  for (size_t k = 0; k < entries.size(); ++k)
  {
    float dist_sq = 0.0f;

    for (size_t d = 0; d < clamped_coords.size(); ++d)
    {
      float diff = clamped_coords[d] - entries[k].centroid[d];
      dist_sq += diff * diff;
    }

    const float w = std::max(entries[k].weight, 1e-6f);
    const float weighted_dist_sq = dist_sq / (w * w);

    if (weighted_dist_sq < best_dist_sq)
    {
      best_dist_sq = weighted_dist_sq;
      best_id = static_cast<int>(k);
    }
  }

  return best_id;
}

void compute_softmax_weights(const std::vector<BiomeLUTEntry> &entries,
                             const std::vector<float>         &clamped_coords,
                             float                             inv_temp,
                             std::vector<float>               &out_weights)
{
  const size_t n = entries.size();
  out_weights.resize(n);

  float max_logit = -std::numeric_limits<float>::max();

  for (size_t k = 0; k < n; ++k)
  {
    float dist_sq = 0.0f;

    for (size_t d = 0; d < clamped_coords.size(); ++d)
    {
      float diff = clamped_coords[d] - entries[k].centroid[d];
      dist_sq += diff * diff;
    }

    const float w = std::max(entries[k].weight, 1e-6f);
    const float logit = -(std::sqrt(dist_sq) / w) * inv_temp;
    out_weights[k] = logit;
    max_logit = std::max(max_logit, logit);
  }

  float sum_exp = 0.0f;

  for (size_t k = 0; k < n; ++k)
  {
    out_weights[k] = std::exp(out_weights[k] - max_logit);
    sum_exp += out_weights[k];
  }

  const float inv_sum = 1.0f / std::max(sum_exp, 1e-12f);

  for (size_t k = 0; k < n; ++k)
    out_weights[k] *= inv_sum;
}

} // namespace

BiomeLUT::BiomeLUT(size_t dim) : dim_(dim)
{
  if (dim == 0)
  {
    hmap::log::error("BiomeLUT: dimension must be >= 1, defaulting to 1");
    this->dim_ = 1;
  }
}

void BiomeLUT::add(const Biome              &biome,
                   const std::vector<float> &centroid,
                   float                     weight)
{
  if (centroid.size() != this->dim_)
  {
    hmap::log::error(
        "BiomeLUT::add: centroid size ({}) does not match LUT dimension ({})",
        centroid.size(),
        this->dim_);
    return;
  }

  if (weight <= 0.0f)
  {
    hmap::log::warn("BiomeLUT::add: weight ({}) must be > 0, clamping to 1e-6",
                    weight);
    weight = 1e-6f;
  }

  std::vector<float> clamped(this->dim_);

  for (size_t d = 0; d < this->dim_; ++d)
    clamped[d] = std::clamp(centroid[d], 0.0f, 1.0f);

  this->entries_.push_back({biome, std::move(clamped), weight});
}

void BiomeLUT::add(const Biome &biome, float x, float y, float weight)
{
  this->add(biome, std::vector<float>{x, y}, weight);
}

BiomeField BiomeLUT::bake(const std::vector<const Array *> &fields,
                          float                             temperature) const
{
  BiomeField               out;
  const std::vector<Array> w_maps = this->eval_weights(fields, temperature);

  if (w_maps.empty()) return out;

  const glm::ivec2 shape = w_maps[0].shape;
  const size_t     n_biomes = this->entries_.size();

  out.colors.base = Texture(shape, 3);
  out.colors.dry = Texture(shape, 3);
  out.colors.subsoil = Texture(shape, 3);
  out.colors.sediment = Texture(shape, 3);
  out.colors.cliff = Texture(shape, 3);
  out.colors.ridge = Texture(shape, 3);
  out.colors.cover = Texture(shape, 3);

  for (size_t k = 0; k < n_biomes; ++k)
  {
    for (const auto &[name, _] : this->entries_[k].biome.scalars)
      if (out.scalars.find(name) == out.scalars.end())
        out.scalars.emplace(name, Array(shape, 0.0f));
  }

  auto blend_color = [&](Texture &tex, auto member_ptr)
  {
#pragma omp parallel for
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
      {
        glm::vec3 col(0.0f);
        for (size_t k = 0; k < n_biomes; ++k)
          col += w_maps[k](i, j) * (this->entries_[k].biome.colors.*member_ptr);
        tex.set_pixel(i, j, {col.r, col.g, col.b});
      }
  };

  blend_color(out.colors.base, &BiomeColors::base);
  blend_color(out.colors.dry, &BiomeColors::dry);
  blend_color(out.colors.subsoil, &BiomeColors::subsoil);
  blend_color(out.colors.sediment, &BiomeColors::sediment);
  blend_color(out.colors.cliff, &BiomeColors::cliff);
  blend_color(out.colors.ridge, &BiomeColors::ridge);
  blend_color(out.colors.cover, &BiomeColors::cover);

  for (auto &[name, arr] : out.scalars)
  {
#pragma omp parallel for
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
      {
        float val = 0.0f;

        for (size_t k = 0; k < n_biomes; ++k)
        {
          auto it = this->entries_[k].biome.scalars.find(name);
          if (it != this->entries_[k].biome.scalars.end())
            val += w_maps[k](i, j) * it->second;
        }

        arr(i, j) = val;
      }
  }

  return out;
}

BiomeField BiomeLUT::bake(const Array &field_x,
                          const Array &field_y,
                          float        temperature) const
{
  return this->bake({&field_x, &field_y}, temperature);
}

BiomeField BiomeLUT::bake_delaunay(const std::vector<const Array *> &fields,
                                   int            control_points_count,
                                   std::uint32_t  seed,
                                   float          seed_ratio,
                                   int            max_iterations,
                                   float          seed_random_proba,
                                   float          propagate_random_proba,
                                   float          temperature,
                                   const UvTile  &region,
                                   ICommunicator *p_comm) const
{
  BiomeField out;

  if (this->entries_.empty()) return out;

  if (fields.size() != this->dim_)
  {
    hmap::log::error("BiomeLUT::bake_delaunay: number of fields ({}) does not "
                     "match LUT dimension ({})",
                     fields.size(),
                     this->dim_);
    return out;
  }

  for (const Array *p_f : fields)
  {
    if (!p_f || !validate_non_empty(*p_f))
    {
      hmap::log::error("BiomeLUT::bake_delaunay: null or empty field");
      return out;
    }
  }

  const glm::ivec2 shape = fields[0]->shape;

  for (size_t d = 1; d < fields.size(); ++d)
  {
    if (fields[d]->shape != shape)
    {
      hmap::log::error("BiomeLUT::bake_delaunay: all input fields must have "
                       "the same shape");
      return out;
    }
  }

  if (control_points_count <= 0)
  {
    hmap::log::error("BiomeLUT::bake_delaunay: control_points_count must be "
                     "> 0");
    return out;
  }

  SingleArrayComm default_comm;
  ICommunicator  &comm = p_comm ? *p_comm : default_comm;

  // --- Generate shared control points and sample all feature fields

  const BBox2D bbox = BBox2D::unit();
  Cloud        cloud = random_cloud_jittered(control_points_count,
                                             {0.5f, 0.5f},
                                             {0.0f, 0.0f},
                                      seed,
                                      bbox);
  cloud.snap_points_to_bounding_box(bbox);

  const size_t n_pts = cloud.size();
  const BBox2D core_bbox = region.core_uv_rect().to_bbox2d();
  const BBox2D tile_bbox = region.uv_rect.to_bbox2d();
  const bool   is_single = (comm.size() == 1);

  std::vector<bool>            owned(n_pts, is_single);
  const std::vector<glm::vec3> pts = cloud.to_vec3();

  if (!is_single)
  {
    for (size_t i = 0; i < n_pts; ++i)
    {
      const glm::vec3 &pt = pts[i];
      const bool       in_x = (region.is_left_border()
                                   ? pt.x >= core_bbox.min.x - 1e-6f
                                   : pt.x >= core_bbox.min.x) &&
                        (region.is_right_border()
                             ? pt.x <= core_bbox.max.x + 1e-6f
                             : pt.x < core_bbox.max.x);
      const bool in_y = (region.is_bottom_border()
                             ? pt.y >= core_bbox.min.y - 1e-6f
                             : pt.y >= core_bbox.min.y) &&
                        (region.is_top_border()
                             ? pt.y <= core_bbox.max.y + 1e-6f
                             : pt.y < core_bbox.max.y);
      owned[i] = in_x && in_y;
    }
  }

  // sample each feature field at control points
  std::vector<std::vector<float>> point_features(
      n_pts,
      std::vector<float>(this->dim_, 0.0f));

  for (size_t d = 0; d < this->dim_; ++d)
  {
    Cloud tile_cloud = cloud;
    tile_cloud.set_values_from_array(*fields[d], tile_bbox);
    const std::vector<glm::vec3> tile_xyz = tile_cloud.to_vec3();

    for (size_t i = 0; i < n_pts; ++i)
    {
      const float local_val = owned[i] ? tile_xyz[i].z : 0.0f;
      point_features[i][d] = comm.all_reduce(local_val, ReduceOp::Sum);
    }
  }

  // --- Triangulate, seed ~10%, and propagate soft weights on rank 0

  const size_t                    n_biomes = this->entries_.size();
  std::vector<std::vector<float>> vertex_weights(
      n_pts,
      std::vector<float>(n_biomes, 0.0f));

  if (comm.rank() == 0)
  {
    std::vector<bool> assigned(n_pts, false);

    std::vector<glm::vec3> xyz(n_pts);
    for (size_t i = 0; i < n_pts; ++i)
      xyz[i] = {pts[i].x, pts[i].y, 0.0f};

    TerrainTriMesh mesh(xyz);
    mesh.compute_neighbors();
    const auto &adj = mesh.get_neighbors().adjacency;

    // select seed control points deterministically
    const float  clamped_ratio = std::clamp(seed_ratio, 0.0f, 1.0f);
    const float  clamped_seed_proba = std::clamp(seed_random_proba, 0.0f, 1.0f);
    const float  clamped_prop_proba = std::clamp(propagate_random_proba,
                                                0.0f,
                                                1.0f);
    const size_t n_seed = std::max<size_t>(
        1,
        static_cast<size_t>(std::round(clamped_ratio * n_pts)));

    std::vector<size_t> indices(n_pts);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist_unit(0.0f, 1.0f);
    std::shuffle(indices.begin(), indices.end(), rng);

    auto pick_biased_biome = [&](size_t vertex_idx) -> int
    {
      const std::vector<float> w = this->weights(point_features[vertex_idx],
                                                 temperature);
      std::discrete_distribution<size_t> dist_biome(w.begin(), w.end());
      return static_cast<int>(dist_biome(rng));
    };

    for (size_t s = 0; s < n_seed; ++s)
    {
      const size_t idx = indices[s];
      if (dist_unit(rng) < clamped_seed_proba)
      {
        const int b = pick_biased_biome(idx);
        vertex_weights[idx][b] = 1.0f;
      }
      else
      {
        vertex_weights[idx] = this->weights(point_features[idx], temperature);
      }
      assigned[idx] = true;
    }

    // iterative synchronous propagation of soft weights along Delaunay edges
    int iter = 0;

    while (max_iterations <= 0 || iter < max_iterations)
    {
      std::vector<std::vector<float>> next_weights = vertex_weights;
      std::vector<bool>               next_assigned = assigned;
      bool                            changed = false;

      for (size_t v = 0; v < n_pts; ++v)
      {
        if (assigned[v]) continue;

        std::vector<float> w_accum(n_biomes, 0.0f);
        float              inv_dist_sum = 0.0f;
        bool               has_assigned_neighbor = false;

        for (const auto &nb : adj[v])
        {
          if (assigned[nb.index])
          {
            has_assigned_neighbor = true;
            const float inv_d = 1.0f / std::max(nb.distance2d, 1e-6f);
            inv_dist_sum += inv_d;

            for (size_t b = 0; b < n_biomes; ++b)
              w_accum[b] += inv_d * vertex_weights[nb.index][b];
          }
        }

        if (has_assigned_neighbor)
        {
          if (inv_dist_sum > 0.0f)
          {
            for (size_t b = 0; b < n_biomes; ++b)
              w_accum[b] /= inv_dist_sum;
          }

          int   best_biome = 0;
          float best_score = -1.0f;
          for (size_t b = 0; b < n_biomes; ++b)
          {
            if (w_accum[b] > best_score)
            {
              best_score = w_accum[b];
              best_biome = static_cast<int>(b);
            }
          }

          // scale random picking probability by normalized distance to the
          // best-fit biome centroid (less randomness when close to centroid)
          float       dist_sq = 0.0f;
          const auto &centroid = this->entries_[best_biome].centroid;

          for (size_t d = 0; d < this->dim_; ++d)
          {
            const float c = std::clamp(point_features[v][d], 0.0f, 1.0f);
            const float diff = c - centroid[d];
            dist_sq += diff * diff;
          }

          const float norm_dist = std::sqrt(dist_sq /
                                            static_cast<float>(this->dim_));
          const float scaled_proba = clamped_prop_proba * norm_dist;

          if (dist_unit(rng) < scaled_proba)
          {
            const int b = pick_biased_biome(v);
            std::fill(next_weights[v].begin(), next_weights[v].end(), 0.0f);
            next_weights[v][b] = 1.0f;
          }
          else
          {
            next_weights[v] = std::move(w_accum);
          }

          next_assigned[v] = true;
          changed = true;
        }
      }

      vertex_weights.swap(next_weights);
      assigned.swap(next_assigned);
      if (!changed) break;
      ++iter;
    }

    // Laplacian smoothing of soft weights on the Delaunay mesh
    const int   smooth_iters = 2;
    const float smooth_alpha = 0.5f;

    for (int s = 0; s < smooth_iters; ++s)
    {
      std::vector<std::vector<float>> next_weights = vertex_weights;

      for (size_t v = 0; v < n_pts; ++v)
      {
        if (adj[v].empty()) continue;

        std::vector<float> avg(n_biomes, 0.0f);
        for (const auto &nb : adj[v])
          for (size_t b = 0; b < n_biomes; ++b)
            avg[b] += vertex_weights[nb.index][b];

        const float inv_deg = 1.0f / static_cast<float>(adj[v].size());
        for (size_t b = 0; b < n_biomes; ++b)
          next_weights[v][b] = (1.0f - smooth_alpha) * vertex_weights[v][b] +
                               smooth_alpha * (avg[b] * inv_deg);
      }

      vertex_weights.swap(next_weights);
    }
  }

  // broadcast vertex_weights from rank 0
  if (!is_single)
  {
    for (size_t i = 0; i < n_pts; ++i)
      for (size_t b = 0; b < n_biomes; ++b)
      {
        const float local_w = (comm.rank() == 0) ? vertex_weights[i][b] : 0.0f;
        vertex_weights[i][b] = comm.all_reduce(local_w, ReduceOp::Sum);
      }
  }

  // --- Rasterize propagated soft weights onto this tile BiomeField

  // --- Triangulate, seed ~10%, and propagate on rank 0

  std::vector<int> vertex_biomes(n_pts, 0);

  if (comm.rank() == 0)
  {
    std::fill(vertex_biomes.begin(), vertex_biomes.end(), -1);

    std::vector<glm::vec3> xyz(n_pts);
    for (size_t i = 0; i < n_pts; ++i)
      xyz[i] = {pts[i].x, pts[i].y, 0.0f};

    TerrainTriMesh mesh(xyz);
    mesh.compute_neighbors();
    const auto &adj = mesh.get_neighbors().adjacency;

    // select seed control points deterministically
    const float  clamped_ratio = std::clamp(seed_ratio, 0.0f, 1.0f);
    const float  clamped_seed_proba = std::clamp(seed_random_proba, 0.0f, 1.0f);
    const float  clamped_prop_proba = std::clamp(propagate_random_proba,
                                                0.0f,
                                                1.0f);
    const size_t n_seed = std::max<size_t>(
        1,
        static_cast<size_t>(std::round(clamped_ratio * n_pts)));

    std::vector<size_t> indices(n_pts);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist_unit(0.0f, 1.0f);
    std::shuffle(indices.begin(), indices.end(), rng);

    auto pick_biased_biome = [&](size_t vertex_idx) -> int
    {
      const std::vector<float> w = this->weights(point_features[vertex_idx]);
      std::discrete_distribution<size_t> dist_biome(w.begin(), w.end());
      return static_cast<int>(dist_biome(rng));
    };

    for (size_t s = 0; s < n_seed; ++s)
    {
      const size_t idx = indices[s];
      if (dist_unit(rng) < clamped_seed_proba)
        vertex_biomes[idx] = pick_biased_biome(idx);
      else
        vertex_biomes[idx] = this->nearest_id(point_features[idx]);
    }

    // iterative synchronous propagation along Delaunay edges
    const size_t n_biomes = this->entries_.size();
    int          iter = 0;

    while (max_iterations <= 0 || iter < max_iterations)
    {
      std::vector<int> next_biomes = vertex_biomes;
      bool             changed = false;

      for (size_t v = 0; v < n_pts; ++v)
      {
        if (vertex_biomes[v] != -1) continue;

        std::vector<float> scores(n_biomes, 0.0f);
        bool               has_assigned_neighbor = false;

        for (const auto &nb : adj[v])
        {
          const int nb_biome = vertex_biomes[nb.index];
          if (nb_biome >= 0)
          {
            has_assigned_neighbor = true;
            scores[nb_biome] += 1.0f / std::max(nb.distance2d, 1e-6f);
          }
        }

        if (has_assigned_neighbor)
        {
          int   best_biome = -1;
          float best_score = -1.0f;

          for (size_t b = 0; b < n_biomes; ++b)
          {
            if (scores[b] > best_score)
            {
              best_score = scores[b];
              best_biome = static_cast<int>(b);
            }
          }

          // scale random picking probability by normalized distance to the
          // best-fit biome's centroid (less randomness when close to centroid)
          float       dist_sq = 0.0f;
          const auto &centroid = this->entries_[best_biome].centroid;

          for (size_t d = 0; d < this->dim_; ++d)
          {
            const float c = std::clamp(point_features[v][d], 0.0f, 1.0f);
            const float diff = c - centroid[d];
            dist_sq += diff * diff;
          }

          const float norm_dist = std::sqrt(dist_sq /
                                            static_cast<float>(this->dim_));
          const float scaled_proba = clamped_prop_proba * norm_dist;

          if (dist_unit(rng) < scaled_proba)
            next_biomes[v] = pick_biased_biome(v);
          else
            next_biomes[v] = best_biome;

          changed = true;
        }
      }

      vertex_biomes.swap(next_biomes);
      if (!changed) break;
      ++iter;
    }
  }

  // broadcast vertex_biomes from rank 0
  if (!is_single)
  {
    for (size_t i = 0; i < n_pts; ++i)
    {
      const int local_id = (comm.rank() == 0) ? vertex_biomes[i] : 0;
      vertex_biomes[i] = comm.all_reduce(local_id, ReduceOp::Sum);
    }
  }

  // --- Rasterize propagated biomes onto this tile's BiomeField using KDTree
  //     and softmax weights

  out.colors.base = Texture(shape, 3);
  out.colors.dry = Texture(shape, 3);
  out.colors.subsoil = Texture(shape, 3);
  out.colors.sediment = Texture(shape, 3);
  out.colors.cliff = Texture(shape, 3);
  out.colors.ridge = Texture(shape, 3);
  out.colors.cover = Texture(shape, 3);

  for (size_t k = 0; k < n_biomes; ++k)
  {
    for (const auto &[name, _] : this->entries_[k].biome.scalars)
      if (out.scalars.find(name) == out.scalars.end())
        out.scalars.emplace(name, Array(shape, 0.0f));
  }

  std::vector<glm::vec3> raster_xyz(n_pts);
  for (size_t i = 0; i < n_pts; ++i)
    raster_xyz[i] = {pts[i].x, pts[i].y, 0.0f};

  TerrainTriMesh     raster_mesh(raster_xyz);
  std::vector<Array> w_maps(n_biomes);

  for (size_t b = 0; b < n_biomes; ++b)
  {
    std::vector<float> vals(n_pts);
    for (size_t i = 0; i < n_pts; ++i)
      vals[i] = vertex_weights[i][b];

    w_maps[b] = raster_mesh.to_array(shape, vals, tile_bbox);
  }

  auto blend_color = [&](Texture &tex, auto member_ptr)
  {
#pragma omp parallel for
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
      {
        glm::vec3 col(0.0f);
        for (size_t k = 0; k < n_biomes; ++k)
          col += w_maps[k](i, j) * (this->entries_[k].biome.colors.*member_ptr);
        tex.set_pixel(i, j, {col.r, col.g, col.b});
      }
  };

  blend_color(out.colors.base, &BiomeColors::base);
  blend_color(out.colors.dry, &BiomeColors::dry);
  blend_color(out.colors.subsoil, &BiomeColors::subsoil);
  blend_color(out.colors.sediment, &BiomeColors::sediment);
  blend_color(out.colors.cliff, &BiomeColors::cliff);
  blend_color(out.colors.ridge, &BiomeColors::ridge);
  blend_color(out.colors.cover, &BiomeColors::cover);

  for (auto &[name, arr] : out.scalars)
  {
#pragma omp parallel for
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
      {
        float val = 0.0f;

        for (size_t k = 0; k < n_biomes; ++k)
        {
          auto it = this->entries_[k].biome.scalars.find(name);
          if (it != this->entries_[k].biome.scalars.end())
            val += w_maps[k](i, j) * it->second;
        }

        arr(i, j) = val;
      }
  }

  return out;
}

BiomeField BiomeLUT::bake_delaunay(const Array   &field_x,
                                   const Array   &field_y,
                                   int            control_points_count,
                                   std::uint32_t  seed,
                                   float          seed_ratio,
                                   int            max_iterations,
                                   float          seed_random_proba,
                                   float          propagate_random_proba,
                                   float          temperature,
                                   const UvTile  &region,
                                   ICommunicator *p_comm) const
{
  return this->bake_delaunay({&field_x, &field_y},
                             control_points_count,
                             seed,
                             seed_ratio,
                             max_iterations,
                             seed_random_proba,
                             propagate_random_proba,
                             temperature,
                             region,
                             p_comm);
}

Array BiomeLUT::eval(const std::vector<const Array *> &fields) const
{
  if (fields.size() != this->dim_)
  {
    hmap::log::error("BiomeLUT::eval: number of fields ({}) does not match LUT "
                     "dimension ({})",
                     fields.size(),
                     this->dim_);
    return Array();
  }

  for (const Array *f : fields)
  {
    if (!f)
    {
      hmap::log::error("BiomeLUT::eval: null field pointer");
      return Array();
    }
  }

  const glm::ivec2 shape = fields[0]->shape;

  for (size_t d = 1; d < this->dim_; ++d)
  {
    if (fields[d]->shape != shape)
    {
      hmap::log::error(
          "BiomeLUT::eval: all input fields must have the same shape");
      return Array();
    }
  }

  Array out(shape, -1.0f);

  if (this->entries_.empty()) return out;

#pragma omp parallel for
  for (int j = 0; j < shape.y; ++j)
  {
    std::vector<float> coords(this->dim_);

    for (int i = 0; i < shape.x; ++i)
    {
      for (size_t d = 0; d < this->dim_; ++d)
        coords[d] = std::clamp((*fields[d])(i, j), 0.0f, 1.0f);

      out(i,
          j) = static_cast<float>(find_nearest_entry(this->entries_, coords));
    }
  }

  return out;
}

Array BiomeLUT::eval(const Array &field_x, const Array &field_y) const
{
  return this->eval({&field_x, &field_y});
}

std::vector<Array> BiomeLUT::eval_weights(
    const std::vector<const Array *> &fields,
    float                             temperature) const
{
  if (fields.size() != this->dim_)
  {
    hmap::log::error(
        "BiomeLUT::eval_weights: number of fields ({}) does not match LUT "
        "dimension ({})",
        fields.size(),
        this->dim_);
    return {};
  }

  for (const Array *f : fields)
  {
    if (!f)
    {
      hmap::log::error("BiomeLUT::eval_weights: null field pointer");
      return {};
    }
  }

  const glm::ivec2 shape = fields[0]->shape;

  for (size_t d = 1; d < this->dim_; ++d)
  {
    if (fields[d]->shape != shape)
    {
      hmap::log::error(
          "BiomeLUT::eval_weights: all input fields must have the same shape");
      return {};
    }
  }

  if (this->entries_.empty()) return {};

  const size_t       n_biomes = this->entries_.size();
  const float        inv_temp = 1.0f / std::max(temperature, 1e-6f);
  std::vector<Array> out(n_biomes, Array(shape, 0.0f));

#pragma omp parallel for
  for (int j = 0; j < shape.y; ++j)
  {
    std::vector<float> coords(this->dim_);
    std::vector<float> w_buf(n_biomes);

    for (int i = 0; i < shape.x; ++i)
    {
      for (size_t d = 0; d < this->dim_; ++d)
        coords[d] = std::clamp((*fields[d])(i, j), 0.0f, 1.0f);

      compute_softmax_weights(this->entries_, coords, inv_temp, w_buf);

      for (size_t k = 0; k < n_biomes; ++k)
        out[k](i, j) = w_buf[k];
    }
  }

  return out;
}

std::vector<Array> BiomeLUT::eval_weights(const Array &field_x,
                                          const Array &field_y,
                                          float        temperature) const
{
  return this->eval_weights({&field_x, &field_y}, temperature);
}

int BiomeLUT::nearest_id(const std::vector<float> &coords) const
{
  if (coords.size() != this->dim_)
  {
    hmap::log::error("BiomeLUT::nearest_id: coords size ({}) does not match "
                     "LUT dimension ({})",
                     coords.size(),
                     this->dim_);
    return -1;
  }

  std::vector<float> clamped(this->dim_);

  for (size_t d = 0; d < this->dim_; ++d)
    clamped[d] = std::clamp(coords[d], 0.0f, 1.0f);

  return find_nearest_entry(this->entries_, clamped);
}

int BiomeLUT::nearest_id(float x, float y) const
{
  return this->nearest_id(std::vector<float>{x, y});
}

std::vector<float> BiomeLUT::weights(const std::vector<float> &coords,
                                     float temperature) const
{
  if (coords.size() != this->dim_)
  {
    hmap::log::error(
        "BiomeLUT::weights: coords size ({}) does not match LUT dimension ({})",
        coords.size(),
        this->dim_);
    return {};
  }

  if (this->entries_.empty()) return {};

  std::vector<float> clamped(this->dim_);

  for (size_t d = 0; d < this->dim_; ++d)
    clamped[d] = std::clamp(coords[d], 0.0f, 1.0f);

  std::vector<float> out;
  const float        inv_temp = 1.0f / std::max(temperature, 1e-6f);
  compute_softmax_weights(this->entries_, clamped, inv_temp, out);
  return out;
}

std::vector<float> BiomeLUT::weights(float x, float y, float temperature) const
{
  return this->weights(std::vector<float>{x, y}, temperature);
}

} // namespace hmap
