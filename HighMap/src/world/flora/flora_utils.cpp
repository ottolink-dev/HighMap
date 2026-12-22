/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <limits>

#include "highmap/internal/validation.hpp"
#include "highmap/math.hpp"
#include "highmap/spatial/uv_rect.hpp"
#include "highmap/world/flora/forest_growth.hpp"

namespace hmap
{

ForestScaleSampler::ForestScaleSampler(const Array  &array,
                                       float         strength_factor,
                                       const BBox2D &bounds)
    : scale_array(&array),
      bbox(bounds),
      strength(std::clamp(strength_factor, 0.0f, 1.0f)),
      bbox_dx(bounds.max.x - bounds.min.x),
      bbox_dy(bounds.max.y - bounds.min.y)
{
  const bool has_data = !array.vector.empty() && validate_non_empty(array);
  const bool valid_bbox = (std::abs(bbox_dx) > 1e-7f &&
                           std::abs(bbox_dy) > 1e-7f);

  active = (has_data && valid_bbox && strength > 0.0f);
}

float ForestScaleSampler::sample(float x, float y) const
{
  if (!active || !scale_array) return 1.0f;

  const float raw_sample = scale_array->get_value_bilinear(
      x,
      y,
      UvRect::from_bbox2d(bbox));
  const float s_raw = std::clamp(raw_sample, 0.0f, 1.0f);

  return lerp(1.f, s_raw, strength);
}

SpeciesLookup::SpeciesLookup(const std::vector<Species> &species)
{
  for (size_t i = 0; i < species.size(); ++i)
  {
    const auto &sp = species[i];
    map[sp.id] = sp;
    id_to_index[sp.id] = i;
  }
}

Species SpeciesLookup::get(const Tree &tree) const
{
  const auto it = map.find(tree.class_id);
  if (it != map.end()) return it->second;

  return Species(tree.class_id, tree.radius);
}

float SpeciesLookup::get_alpha(const Species           &sp_i,
                               uint32_t                 other_id,
                               const InteractionMatrix &matrix) const
{
  if (matrix.size > 0)
  {
    const size_t i = matrix_index(sp_i.id);
    const size_t j = matrix_index(other_id);

    if (i < matrix.size && j < matrix.size)
    {
      const float mat_val = matrix.get(i, j);
      if (mat_val > 0.0f) return mat_val;
    }
  }

  return sp_i.competition_factor;
}

size_t SpeciesLookup::matrix_index(uint32_t class_id) const
{
  const auto it = id_to_index.find(class_id);
  if (it != id_to_index.end()) return it->second;

  return id_to_index.empty() ? static_cast<size_t>(class_id)
                             : std::numeric_limits<size_t>::max();
}

} // namespace hmap
