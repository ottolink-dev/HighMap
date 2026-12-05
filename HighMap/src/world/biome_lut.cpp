/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <algorithm>
#include <limits>
#include <stdexcept>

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

} // namespace

BiomeLUT::BiomeLUT(size_t dim) : dim_(dim)
{
  if (dim == 0)
    throw std::invalid_argument("BiomeLUT: dimension must be >= 1.");
}

void BiomeLUT::add(const Biome              &biome,
                   const std::vector<float> &centroid,
                   float                     weight)
{
  if (centroid.size() != this->dim_)
    throw std::invalid_argument(
        "BiomeLUT::add: centroid size does not match LUT dimension.");

  if (weight <= 0.0f)
    throw std::invalid_argument("BiomeLUT::add: weight must be > 0.");

  std::vector<float> clamped(this->dim_);

  for (size_t d = 0; d < this->dim_; ++d)
    clamped[d] = std::clamp(centroid[d], 0.0f, 1.0f);

  this->entries_.push_back({biome, std::move(clamped), weight});
}

void BiomeLUT::add(const Biome &biome, float x, float y, float weight)
{
  this->add(biome, std::vector<float>{x, y}, weight);
}

Array BiomeLUT::eval(const std::vector<const Array *> &fields) const
{
  if (fields.size() != this->dim_)
    throw std::invalid_argument(
        "BiomeLUT::eval: number of fields does not match LUT dimension.");

  for (const Array *f : fields)
  {
    if (!f) throw std::invalid_argument("BiomeLUT::eval: null field pointer.");
  }

  const glm::ivec2 shape = fields[0]->shape;

  for (size_t d = 1; d < this->dim_; ++d)
  {
    if (fields[d]->shape != shape)
      throw std::invalid_argument(
          "BiomeLUT::eval: all input fields must have the same shape.");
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

int BiomeLUT::nearest_id(const std::vector<float> &coords) const
{
  if (coords.size() != this->dim_)
    throw std::invalid_argument(
        "BiomeLUT::nearest_id: coords size does not match LUT dimension.");

  std::vector<float> clamped(this->dim_);

  for (size_t d = 0; d < this->dim_; ++d)
    clamped[d] = std::clamp(coords[d], 0.0f, 1.0f);

  return find_nearest_entry(this->entries_, clamped);
}

int BiomeLUT::nearest_id(float x, float y) const
{
  return this->nearest_id(std::vector<float>{x, y});
}

} // namespace hmap
