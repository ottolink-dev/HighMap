/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <utility>
#include <vector>

#include "highmap/internal/validation.hpp"
#include "highmap/interpolate/interpolate_array.hpp"
#include "highmap/multiscale/pyramid.hpp"
#include "highmap/range.hpp"

namespace hmap
{

namespace
{

Array resample_level(const Array &src, glm::ivec2 dst_shape, PyramidMode mode)
{
  switch (mode)
  {
  case PyramidMode::MEAN:
    if (dst_shape == (src.shape + 1) / 2) return downsample_mean_2x2(src);
    return src.resample_to_shape_mean(dst_shape);

  case PyramidMode::BILINEAR: return src.resample_to_shape_bilinear(dst_shape);

  case PyramidMode::BICUBIC: return src.resample_to_shape_bicubic(dst_shape);

  case PyramidMode::NEAREST: return src.resample_to_shape_nearest(dst_shape);
  }

  return src.resample_to_shape_bilinear(dst_shape);
}

} // namespace

// --- ArrayPyramid

ArrayPyramid ArrayPyramid::build(Array       base,
                                 int         coarsest_dim,
                                 PyramidMode mode,
                                 int         min_side)
{
  if (!validate_non_empty(base)) return {};

  const std::vector<glm::ivec2> level_shapes = halving_shapes(base.shape,
                                                              coarsest_dim,
                                                              min_side);
  return ArrayPyramid::build_matching(std::move(base), level_shapes, mode);
}

ArrayPyramid ArrayPyramid::build_matching(Array                          base,
                                          const std::vector<glm::ivec2> &shapes,
                                          PyramidMode                    mode)
{
  ArrayPyramid pyramid;
  if (!validate_non_empty(base) || shapes.empty()) return pyramid;

  pyramid.levels.reserve(shapes.size());
  pyramid.levels.push_back(std::move(base));

  for (size_t l = 1; l < shapes.size(); ++l)
  {
    const Array &src = (mode == PyramidMode::MEAN) ? pyramid.levels.back()
                                                   : pyramid.levels.front();
    pyramid.levels.push_back(resample_level(src, shapes[l], mode));
  }

  return pyramid;
}

ArrayPyramid ArrayPyramid::build_n_levels(Array       base,
                                          int         n_levels,
                                          PyramidMode mode,
                                          int         min_side)
{
  if (!validate_non_empty(base)) return {};

  const std::vector<glm::ivec2> level_shapes = halving_shapes_n(base.shape,
                                                                n_levels,
                                                                min_side,
                                                                false);
  return ArrayPyramid::build_matching(std::move(base), level_shapes, mode);
}

const Array &ArrayPyramid::coarsest() const
{
  return this->levels.back();
}

bool ArrayPyramid::empty() const
{
  return this->levels.empty();
}

const Array &ArrayPyramid::finest() const
{
  return this->levels.front();
}

int ArrayPyramid::level_fitting(int max_dim) const
{
  const int n = this->size();
  int       l = 0;

  while (l < n - 1 &&
         std::max(this->levels[l].shape.x, this->levels[l].shape.y) > max_dim)
    ++l;

  return l;
}

Array &ArrayPyramid::operator[](int level)
{
  return this->levels[level];
}

const Array &ArrayPyramid::operator[](int level) const
{
  return this->levels[level];
}

glm::ivec2 ArrayPyramid::shape(int level) const
{
  return this->levels[level].shape;
}

std::vector<glm::ivec2> ArrayPyramid::shapes() const
{
  std::vector<glm::ivec2> out;
  out.reserve(this->levels.size());

  for (const auto &lvl : this->levels)
    out.push_back(lvl.shape);

  return out;
}

int ArrayPyramid::size() const
{
  return static_cast<int>(this->levels.size());
}

Array ArrayPyramid::upsample_to(const Array &array, int from, int to) const
{
  Array out = array;

  for (int l = from - 1; l >= to; --l)
    out = out.resample_to_shape_bilinear(this->levels[l].shape);

  return out;
}

// --- Free helpers (alphabetical)

Array downsample_mean_2x2(const Array &array)
{
  if (!validate_non_empty(array)) return Array();

  const glm::ivec2 sf = array.shape;
  const glm::ivec2 sc = (sf + 1) / 2;

  if (sc == sf) return array;

  // fast exact 2x2 block average when both dimensions are even
  if ((sf.x & 1) == 0 && (sf.y & 1) == 0)
  {
    Array out(sc);

#pragma omp parallel for schedule(static)
    for (int j = 0; j < sc.y; ++j)
    {
      const int j0 = 2 * j;
      const int j1 = j0 + 1;

      for (int i = 0; i < sc.x; ++i)
      {
        const int i0 = 2 * i;
        const int i1 = i0 + 1;

        out(i, j) = 0.25f * (array(i0, j0) + array(i1, j0) + array(i0, j1) +
                             array(i1, j1));
      }
    }

    return out;
  }

  // odd dimensions: area-weighted box filter preserves global mean
  return array.resample_to_shape_mean(sc);
}

const Array *downsample_optional(const Array *p_src,
                                 glm::ivec2   shape,
                                 Array       &storage)
{
  if (!p_src) return nullptr;
  if (p_src->shape == shape) return p_src;

  storage = p_src->resample_to_shape(shape);
  return &storage;
}

std::vector<glm::ivec2> halving_shapes(glm::ivec2 base_shape,
                                       int        coarsest_dim,
                                       int        min_side)
{
  std::vector<glm::ivec2> shapes;
  if (base_shape.x <= 0 || base_shape.y <= 0) return shapes;

  glm::ivec2 shape = base_shape;
  shapes.push_back(shape);

  while (std::max(shape.x, shape.y) > coarsest_dim &&
         std::min(shape.x, shape.y) >= min_side)
  {
    const glm::ivec2 next = (shape + 1) / 2;
    if (next == shape) break;
    shape = next;
    shapes.push_back(shape);
  }

  return shapes;
}

std::vector<glm::ivec2> halving_shapes_n(glm::ivec2 base_shape,
                                         int        n_levels,
                                         int        min_side,
                                         bool       coarsest_first)
{
  std::vector<glm::ivec2> shapes;
  if (base_shape.x <= 0 || base_shape.y <= 0) return shapes;

  const int n = std::max(1, n_levels);
  shapes.reserve(n);
  shapes.push_back(base_shape);

  for (int l = 1; l < n; ++l)
  {
    const glm::ivec2 &prev = shapes.back();
    const glm::ivec2  next = {std::max(min_side, (prev.x + 1) / 2),
                              std::max(min_side, (prev.y + 1) / 2)};
    if (next == prev) break;
    shapes.push_back(next);
  }

  if (coarsest_first) std::reverse(shapes.begin(), shapes.end());

  return shapes;
}

Array upsample_bilinear_centered(const Array &coarse,
                                 glm::ivec2   fine_shape,
                                 bool         has_border_ring)
{
  if (!validate_non_empty(coarse) || !validate_shape(fine_shape))
    return Array();

  if (has_border_ring)
  {
    if (coarse.shape.x < 3 || coarse.shape.y < 3) return Array();

    return coarse.extract_slice(1, coarse.shape.x - 1, 1, coarse.shape.y - 1)
        .resample_to_shape_bilinear(fine_shape);
  }

  return coarse.resample_to_shape_bilinear(fine_shape);
}

Array upsample_delta_warp(const Array  &before,
                          const Array  &after,
                          glm::ivec2    target_shape,
                          float         warp,
                          std::uint32_t seed,
                          bool          clamp_positive)
{
  Array delta = before - after;
  if (clamp_positive) clamp_min(delta, 0.f);

  Array delta_full = resample_bicubic_warp(delta, target_shape, warp, seed);
  if (clamp_positive) clamp_min(delta_full, 0.f);

  return delta_full;
}

Array upsample_to_shapes(const Array                   &array,
                         const std::vector<glm::ivec2> &shapes,
                         int                            from,
                         int                            to)
{
  Array out = array;

  for (int l = from - 1; l >= to; --l)
    out = out.resample_to_shape_bilinear(shapes[l]);

  return out;
}

} // namespace hmap
