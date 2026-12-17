/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/array/execution.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/core.hpp"
#include "highmap/operator.hpp"
#include "highmap/transform.hpp"

#include <format>

namespace hmap
{

namespace
{

// Share the exact overlap calculation with wrappers choosing crop coverage.
glm::ivec2 quilting_patch_shape(const std::vector<const Array *> &sources,
                                glm::ivec2                        base,
                                float                             overlap)
{
  overlap = std::max(0.f, overlap);
  glm::ivec2 patch = {int(base.x * (1.f + overlap)), int(base.y * (1.f + overlap))};
  for (const auto *source : sources)
    patch = glm::min(patch, source->shape);
  return glm::max(patch, base);
}

glm::ivec2 tiling_for_crop(const std::vector<const Array *> &sources,
                           glm::ivec2                        shape,
                           glm::ivec2                        base,
                           float                             overlap)
{
  const auto extra = quilting_patch_shape(sources, base, overlap) - base;
  auto       tiling = shape / base;
  // Keep the historical count and RNG sequence whenever the overlap already
  // covers the remainder. Only incomplete crops need one additional tile.
  if (tiling.x * base.x + extra.x < shape.x)
    ++tiling.x;
  if (tiling.y * base.y + extra.y < shape.y)
    ++tiling.y;
  return glm::max(tiling, glm::ivec2(1));
}

// A patch of get_random_patch kept as a map to the cells of its source array
// instead of a copy: the cell (i, j) of the patch is the cell (i0 + ai i + bi
// j, j0 + aj i + bj j) of the array
struct PatchMap
{
  int i0 = 0, ai = 1, bi = 0;
  int j0 = 0, aj = 0, bj = 1;

  // the patch P becomes P'(i, j) = P(u0 + ui i + uj j, v0 + vi i + vj j)
  void compose(int u0, int ui, int uj, int v0, int vi, int vj)
  {
    const PatchMap m = *this;

    this->i0 = m.i0 + m.ai * u0 + m.bi * v0;
    this->ai = m.ai * ui + m.bi * vi;
    this->bi = m.ai * uj + m.bi * vj;
    this->j0 = m.j0 + m.aj * u0 + m.bj * v0;
    this->aj = m.aj * ui + m.bj * vi;
    this->bj = m.aj * uj + m.bj * vj;
  }

  float operator()(const Array &array, int i, int j) const
  {
    return array(this->i0 + this->ai * i + this->bi * j,
                 this->j0 + this->aj * i + this->bj * j);
  }
};

// get_random_patch without the copies: the same random draws in the same
// order and the same transformations
PatchMap draw_random_patch(const Array  &array,
                           glm::ivec2    patch_shape,
                           std::mt19937 &gen,
                           bool          patch_flip,
                           bool          patch_rotate,
                           bool          patch_transpose)
{
  int pw = std::min(patch_shape.x, array.shape.x);
  int ph = std::min(patch_shape.y, array.shape.y);

  std::uniform_int_distribution<int> dis_i(0, std::max(0, array.shape.x - pw));
  std::uniform_int_distribution<int> dis_j(0, std::max(0, array.shape.y - ph));
  std::uniform_int_distribution<int> dis_rot(0, 3);
  std::bernoulli_distribution        dis_bool(0.5);

  PatchMap m;
  m.i0 = dis_i(gen);
  m.j0 = dis_j(gen);

  bool do_flip = patch_flip && dis_bool(gen);
  int  rot_steps = patch_rotate ? dis_rot(gen) : 0;

  // drawn but not applied, as in helper_flip_rot_transpose (transpose
  // returns a new array there)
  if (patch_transpose) (void)dis_bool(gen);

  // flip_lr, then for a square patch rot90 (transpose then flip_ud), rot180
  // (flip_lr then flip_ud) or rot270 (transpose then flip_lr)
  if (do_flip) m.compose(pw - 1, -1, 0, 0, 0, 1);

  if (pw == ph)
  {
    if (rot_steps == 1)
      m.compose(pw - 1, 0, -1, 0, 1, 0);
    else if (rot_steps == 2)
      m.compose(pw - 1, -1, 0, pw - 1, 0, -1);
    else if (rot_steps == 3)
      m.compose(0, 0, 1, pw - 1, -1, 0);
  }

  return m;
}

// patch written to the columns i1 to i1 + patch_shape.x - 1 of the strip, its
// first columns blended with the strip using the mask when there is one
void write_patch(Array          &strip,
                 const Array    &src,
                 const PatchMap &patch,
                 int             i1,
                 glm::ivec2      patch_shape,
                 const Array    *p_mask)
{
  const int  noverlap = p_mask ? p_mask->shape.x : 0;
  const bool use_threads = transform_use_threads((std::ptrdiff_t)patch_shape.x *
                                                 patch_shape.y);

#pragma omp parallel for if (use_threads)
  for (int j = 0; j < patch_shape.y; j++)
  {
    for (int i = 0; i < noverlap; i++)
    {
      float &v = strip(i1 + i, j);
      v = lerp(v, patch(src, i, j), (*p_mask)(i, j));
    }

    for (int i = noverlap; i < patch_shape.x; i++)
      strip(i1 + i, j) = patch(src, i, j);
  }
}

// strip written to the rows j1 to j1 + strip.shape.y - 1 of the output, its
// first rows blended with the output using the mask when there is one
void write_strip(Array       &output,
                 const Array &strip,
                 int          j1,
                 const Array *p_row_mask)
{
  const int  noverlap = p_row_mask ? p_row_mask->shape.y : 0;
  const bool use_threads = transform_use_threads(strip.size());

#pragma omp parallel for if (use_threads)
  for (int j = 0; j < strip.shape.y; j++)
    for (int i = 0; i < strip.shape.x; i++)
      output(i, j1 + j) = j < noverlap ? lerp(output(i, j1 + j),
                                              strip(i, j),
                                              (*p_row_mask)(i, j))
                                       : strip(i, j);
}

} // namespace

Array quilting(const std::vector<const Array *> &p_arrays,
               glm::ivec2                        patch_base_shape,
               glm::ivec2                        tiling,
               float                             overlap,
               std::uint32_t                     seed,
               std::vector<Array *>              secondary_arrays,
               bool                              patch_flip,
               bool                              patch_rotate,
               bool                              patch_transpose,
               float                             filter_width_ratio)
{
  if (p_arrays.empty() || !validate_shape(patch_base_shape) ||
      !validate_shape(tiling))
    return Array();

  for (const auto *p : p_arrays)
    if (!p || !validate_non_empty(*p)) return Array();

  for (const auto *p : secondary_arrays)
    if (!p || !validate_non_empty(*p)) return Array();

  // Replaying the guide's random extraction requires identical source bounds.
  // Validate before allocating outputs or modifying any aliased destinations.
  for (const auto *secondary : secondary_arrays)
    for (const auto *guide : p_arrays)
      if (!validate_same_shape(*guide, *secondary)) return Array();

  std::mt19937 gen(seed);

  std::uniform_int_distribution<int> dis_a(0, (int)p_arrays.size() - 1);

  const glm::ivec2 patch_shape = quilting_patch_shape(p_arrays,
                                                       patch_base_shape,
                                                       overlap);

  glm::ivec2 noverlap = {patch_shape.x - patch_base_shape.x,
                         patch_shape.y - patch_base_shape.y};

  glm::ivec2 shape_output = {tiling.x * patch_base_shape.x + noverlap.x,
                             tiling.y * patch_base_shape.y + noverlap.y};

  Array array_out = Array(shape_output);

  // reserve outputs for secondary arrays transformed using primary
  // array(s) as guide(s)
  std::vector<Array> secondary_arrays_output(secondary_arrays.size(),
                                             shape_output);

  // smoothing radius for the patch transitions
  int ir = (int)(noverlap.x * filter_width_ratio);

  for (int jt = 0; jt < tiling.y; jt++)
  {
    int   j1 = jt * patch_base_shape.y; // tile start
    Array array_strip = Array(glm::ivec2(array_out.shape.x, patch_shape.y));

    // Retain only this guide row's decisions. Secondary channels replay the
    // random extraction from these states without advancing the guide RNG.
    // This keeps one secondary strip/patch live instead of one per channel.
    std::vector<std::mt19937> patch_generators;
    std::vector<Array>        patch_masks;
    if (!secondary_arrays.empty())
    {
      patch_generators.reserve(tiling.x);
      patch_masks.resize(tiling.x);
    }

    // build up the guide's domain-wide horizontal strip
    for (int it = 0; it < tiling.x; it++)
    {
      int i1 = it * patch_base_shape.x;
      int array_idx = dis_a(gen);
      if (!secondary_arrays.empty()) patch_generators.push_back(gen);

      const Array   &src = *p_arrays[array_idx];
      const PatchMap patch = draw_random_patch(src,
                                               patch_shape,
                                               gen,
                                               patch_flip,
                                               patch_rotate,
                                               patch_transpose);

      if (it > 0 && noverlap.x > 0)
      {
        Array error = Array(glm::ivec2(noverlap.x, patch_shape.y));
        for (int j = 0; j < patch_shape.y; j++)
          for (int i = 0; i < noverlap.x; i++)
            error(i, j) = std::abs(array_strip(i1 + i, j) - patch(src, i, j));

        std::vector<int> cut_path_i;
        find_vertical_cut_path(error, cut_path_i);
        Array mask = generate_mask(error.shape, cut_path_i, ir);

        write_patch(array_strip, src, patch, i1, patch_shape, &mask);

        if (!secondary_arrays.empty()) patch_masks[it] = std::move(mask);
      }
      else
        write_patch(array_strip, src, patch, i1, patch_shape, nullptr);
    }

    Array        row_mask;
    const Array *p_row_mask = nullptr;
    // patch the horizontal stripes
    if (jt > 0 && noverlap.y > 0)
    {
      Array error = Array(glm::ivec2(shape_output.x, noverlap.y));

      for (int j = 0; j < noverlap.y; j++)
        for (int i = 0; i < shape_output.x; i++)
          error(i, j) = std::abs(array_strip(i, j) - array_out(i, j1 + j));

      row_mask = Array(error.shape);
      {
        Array            error_t = transpose(error);
        std::vector<int> cut_path_i;
        find_vertical_cut_path(error_t, cut_path_i);
        Array mask_t = generate_mask(error_t.shape,
                                     cut_path_i,
                                     (int)(noverlap.y * filter_width_ratio));
        row_mask = transpose(mask_t);
        p_row_mask = &row_mask;
      }
    }

    // primary array
    write_strip(array_out, array_strip, j1, p_row_mask);

    for (size_t k = 0; k < secondary_arrays_output.size(); k++)
    {
      const Array &src = *secondary_arrays[k];
      Array        strip(array_strip.shape);

      for (int it = 0; it < tiling.x; it++)
      {
        int            i1 = it * patch_base_shape.x;
        std::mt19937   patch_gen = patch_generators[it];
        const PatchMap patch = draw_random_patch(src,
                                                 patch_shape,
                                                 patch_gen,
                                                 patch_flip,
                                                 patch_rotate,
                                                 patch_transpose);

        write_patch(strip,
                    src,
                    patch,
                    i1,
                    patch_shape,
                    (it > 0 && noverlap.x > 0) ? &patch_masks[it] : nullptr);
      }

      write_strip(secondary_arrays_output[k], strip, j1, p_row_mask);
    }
  }

  // Defer writes until every source has been consumed: secondary pointers
  // may repeat or alias a guide. Repeated destinations retain last-write wins.
  for (size_t k = 0; k < secondary_arrays_output.size(); k++)
    *secondary_arrays[k] = std::move(secondary_arrays_output[k]);

  return array_out;
}

Array quilting_blend(const std::vector<const Array *> &p_arrays,
                     glm::ivec2                        patch_base_shape,
                     float                             overlap,
                     std::uint32_t                     seed,
                     bool                              patch_flip,
                     bool                              patch_rotate,
                     bool                              patch_transpose,
                     float                             filter_width_ratio)
{
  if (p_arrays.empty() || !validate_shape(patch_base_shape)) return Array();

  for (const auto *p : p_arrays)
    if (!p || !validate_non_empty(*p)) return Array();

  glm::ivec2 shape = p_arrays.back()->shape;

  const auto tiling = tiling_for_crop(p_arrays, shape,
                                       patch_base_shape, overlap);

  Array array_out = quilting(p_arrays,
                             patch_base_shape,
                             tiling,
                             overlap,
                             seed,
                             {}, // no secondary arrays
                             patch_flip,
                             patch_rotate,
                             patch_transpose,
                             filter_width_ratio);

  // return an array with the same shape as the input
  return array_out.extract_slice(glm::ivec4(0, shape.x, 0, shape.y));
}

Array quilting_expand(const Array         &array,
                      float                expansion_ratio,
                      glm::ivec2           patch_base_shape,
                      float                overlap,
                      std::uint32_t        seed,
                      std::vector<Array *> secondary_arrays,
                      bool                 keep_input_shape,
                      bool                 patch_flip,
                      bool                 patch_rotate,
                      bool                 patch_transpose,
                      float                filter_width_ratio)
{
  if (!validate_non_empty(array) || !validate_shape(patch_base_shape))
    return Array();

  for (const auto *p : secondary_arrays)
    if (!p || !validate_non_empty(*p)) return Array();

  expansion_ratio = std::max(1.f, expansion_ratio);

  if (keep_input_shape)
  {
    // output shape is the same as the output
    glm::ivec2 work_shape = glm::ivec2(
        std::max(4, (int)(array.shape.x / expansion_ratio)),
        std::max(4, (int)(array.shape.y / expansion_ratio)));

    Array array_work = array.resample_to_shape(work_shape);

    // secondary arrays
    std::vector<Array>   secondary_arrays_storage = {};
    std::vector<Array *> secondary_arrays_work = {};

    for (auto v : secondary_arrays)
      secondary_arrays_storage.push_back(v->resample_to_shape(work_shape));

    for (auto &v : secondary_arrays_storage)
      secondary_arrays_work.push_back(&v);

    // apply
    glm::ivec2 patch_base_shape_work = glm::ivec2(
        std::max(2, (int)(patch_base_shape.x / expansion_ratio)),
        std::max(2, (int)(patch_base_shape.y / expansion_ratio)));

    // ensure patch base shape does not exceed work shape
    patch_base_shape_work.x = std::min(patch_base_shape_work.x, work_shape.x);
    patch_base_shape_work.y = std::min(patch_base_shape_work.y, work_shape.y);

    glm::ivec2 tiling = glm::ivec2(
        (int)(std::ceil((float)array.shape.x / patch_base_shape_work.x)),
        (int)(std::ceil((float)array.shape.y / patch_base_shape_work.y)));

    Array array_out = quilting({&array_work},
                               patch_base_shape_work,
                               tiling,
                               overlap,
                               seed,
                               secondary_arrays_work,
                               patch_flip,
                               patch_rotate,
                               patch_transpose,
                               filter_width_ratio);

    // override p_secondary_arrays content with output
    for (size_t k = 0; k < secondary_arrays.size(); k++)
      *secondary_arrays[k] = secondary_arrays_work[k]->extract_slice(
          glm::ivec4(0, array.shape.x, 0, array.shape.y));

    // return an array with the same shape as the input
    return array_out.extract_slice(
        glm::ivec4(0, array.shape.x, 0, array.shape.y));
  }
  else
  {
    // output shape is also expanded according to expansion factor
    glm::ivec2 expanded_shape = glm::ivec2(
        (int)(array.shape.x * expansion_ratio),
        (int)(array.shape.y * expansion_ratio));

    const auto tiling = tiling_for_crop({&array}, expanded_shape,
                                         patch_base_shape, overlap);

    std::vector<const Array *> input = {&array};

    Array array_out = quilting(input,
                               patch_base_shape,
                               tiling,
                               overlap,
                               seed,
                               secondary_arrays,
                               patch_flip,
                               patch_rotate,
                               patch_transpose,
                               filter_width_ratio);

    // override p_secondary_arrays content with output
    for (auto v : secondary_arrays)
      *v = v->extract_slice(
          glm::ivec4(0, expanded_shape.x, 0, expanded_shape.y));

    // return an array with the expanded shape
    return array_out.extract_slice(
        glm::ivec4(0, expanded_shape.x, 0, expanded_shape.y));
  }
}

Array quilting_shuffle(const Array         &array,
                       glm::ivec2           patch_base_shape,
                       float                overlap,
                       std::uint32_t        seed,
                       std::vector<Array *> secondary_arrays,
                       bool                 patch_flip,
                       bool                 patch_rotate,
                       bool                 patch_transpose,
                       float                filter_width_ratio)
{
  if (!validate_non_empty(array) || !validate_shape(patch_base_shape))
    return Array();

  for (const auto *p : secondary_arrays)
    if (!p || !validate_non_empty(*p)) return Array();

  const auto tiling = tiling_for_crop({&array}, array.shape,
                                       patch_base_shape, overlap);

  std::vector<const Array *> input = {&array};

  Array array_out = quilting(input,
                             patch_base_shape,
                             tiling,
                             overlap,
                             seed,
                             secondary_arrays,
                             patch_flip,
                             patch_rotate,
                             patch_transpose,
                             filter_width_ratio);

  // override p_secondary_arrays content with output
  for (auto v : secondary_arrays)
    *v = v->extract_slice(glm::ivec4(0, array.shape.x, 0, array.shape.y));

  // return an array with the same shape as the input
  return array_out.extract_slice(
      glm::ivec4(0, array.shape.x, 0, array.shape.y));
}

} // namespace hmap
