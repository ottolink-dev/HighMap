/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file pyramid.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Multiresolution array pyramid decomposition and resampling utilities.
 *
 * @copyright Copyright (c) 2026
 */
#pragma once

#include <cstdint>
#include <vector>

#include <glm/vec2.hpp>

#include "highmap/array.hpp"

namespace hmap
{

/**
 * @enum PyramidMode
 * @brief Resampling mode used when building an @ref ArrayPyramid.
 */
// clang-format off
enum class PyramidMode : int
{
	MEAN,     ///< Progressive area-weighted box average (mass-conserving).
	BILINEAR, ///< Bilinear resampling.
	BICUBIC,  ///< Bicubic resampling.
	NEAREST   ///< Nearest-neighbor resampling.
};
// clang-format on

/**
 * @brief Multiresolution pyramid of @ref Array levels, ordered finest-first.
 *
 * Level `0` holds the finest (base) array, and each subsequent level halves the
 * resolution down to the coarsest level at `size() - 1`.
 */
struct ArrayPyramid
{
  std::vector<Array> levels;

  /// @brief Build a pyramid by halving until `coarsest_dim` or
  // `min_side`.
  static ArrayPyramid build(Array       base,
                            int         coarsest_dim,
                            PyramidMode mode = PyramidMode::MEAN,
                            int         min_side = 16);

  /// @brief Build a pyramid matching an explicit sequence of level
  // shapes.
  static ArrayPyramid build_matching(Array                          base,
                                     const std::vector<glm::ivec2> &shapes,
                                     PyramidMode mode = PyramidMode::MEAN);

  /// @brief Build a pyramid with up to `n_levels` halving levels.
  static ArrayPyramid build_n_levels(Array       base,
                                     int         n_levels,
                                     PyramidMode mode = PyramidMode::MEAN,
                                     int         min_side = 2);

  /// @brief Return true if the pyramid has no levels.
  bool empty() const;

  /// @brief Return the number of levels in the pyramid.
  int size() const;

  /// @brief Return a const reference to level `level` (0 = finest).
  const Array &operator[](int level) const;

  /// @brief Return a mutable reference to level `level` (0 = finest).
  Array &operator[](int level);

  /// @brief Return the finest (level 0) array.
  const Array &finest() const;

  /// @brief Return the coarsest (last) array.
  const Array &coarsest() const;

  /// @brief Return the shape of level `level`.
  glm::ivec2 shape(int level) const;

  /// @brief Return the shapes of all levels, finest-first.
  std::vector<glm::ivec2> shapes() const;

  /// @brief Return the first level index whose largest dimension fits in
  // `max_dim`.
  int level_fitting(int max_dim) const;

  /// @brief Upsample `array` step-by-step from level `from` to level
  // `to`.
  Array upsample_to(const Array &array, int from, int to) const;
};

/**
 * @brief Downsample an array by a factor of 2 using a mass-conserving box
 * average.
 *
 * Uses a fast 2x2 block average when both dimensions are even, and falls back
 * to @ref Array::resample_to_shape_mean on odd dimensions to preserve the
 * global mean across the domain.
 */
Array downsample_mean_2x2(const Array &array);

/**
 * @brief Resample an optional source array to `shape` if non-null and not
 * already matching `shape`.
 *
 * Returns `nullptr` when `p_src` is null, `p_src` directly when its shape
 * already matches `shape`, or `&storage` after resampling into `storage`.
 */
const Array *downsample_optional(const Array *p_src,
                                 glm::ivec2   shape,
                                 Array       &storage);

/**
 * @brief Generate a finest-first sequence of halving shapes stopping when the
 * largest dimension fits in `coarsest_dim` or the smallest drops below
 * `min_side`.
 */
std::vector<glm::ivec2> halving_shapes(glm::ivec2 base_shape,
                                       int        coarsest_dim,
                                       int        min_side = 16);

/**
 * @brief Generate a sequence of `n_levels` halving shapes, clamped to
 * `min_side`.
 */
std::vector<glm::ivec2> halving_shapes_n(glm::ivec2 base_shape,
                                         int        n_levels,
                                         int        min_side = 2,
                                         bool       coarsest_first = false);

/**
 * @brief Cell-centered bilinear upsampling from `coarse` to `fine_shape`.
 *
 * @param coarse          Coarse source array.
 * @param fine_shape      Target fine shape.
 * @param has_border_ring If true, strips a 1-cell border ring from `coarse`
 *                        before upsampling.
 */
Array upsample_bilinear_centered(const Array &coarse,
                                 glm::ivec2   fine_shape,
                                 bool         has_border_ring = false);

/**
 * @brief Compute a coarse-level change `before - after` and upsample it to
 * `target_shape` with optional bicubic domain warping.
 */
Array upsample_delta_warp(const Array  &before,
                          const Array  &after,
                          glm::ivec2    target_shape,
                          float         warp,
                          std::uint32_t seed,
                          bool          clamp_positive = true);

/**
 * @brief Step-by-step bilinear upsampling of `array` from level `from` to level
 * `to` along `shapes` (finest-first).
 */
Array upsample_to_shapes(const Array                   &array,
                         const std::vector<glm::ivec2> &shapes,
                         int                            from,
                         int                            to);

} // namespace hmap
