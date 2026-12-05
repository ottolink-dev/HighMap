/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <algorithm>
#include <cmath>
#include <limits>

#include "highmap/internal/validation.hpp"
#include "highmap/world/biome_lut.hpp"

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

  // collect all unique color and scalar keys
  for (size_t k = 0; k < n_biomes; ++k)
  {
    for (const auto &[name, _] : this->entries_[k].biome.colors)
      if (out.colors.find(name) == out.colors.end())
        out.colors.emplace(name, Texture(shape, 3));

    for (const auto &[name, _] : this->entries_[k].biome.scalars)
      if (out.scalars.find(name) == out.scalars.end())
        out.scalars.emplace(name, Array(shape, 0.0f));
  }

  for (auto &[name, tex] : out.colors)
  {
#pragma omp parallel for
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
      {
        glm::vec3 col(0.0f);

        for (size_t k = 0; k < n_biomes; ++k)
        {
          auto it = this->entries_[k].biome.colors.find(name);
          if (it != this->entries_[k].biome.colors.end())
            col += w_maps[k](i, j) * it->second;
        }

        tex.set_pixel(i, j, {col.r, col.g, col.b});
      }
  }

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
