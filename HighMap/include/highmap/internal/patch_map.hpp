/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#pragma once
#include <random>

#include "highmap/array.hpp"

namespace hmap
{

// A patch kept as an affine index map to the cells of its source array
// instead of a copy: cell (i, j) of the patch is cell
// (i0 + ai * i + bi * j, j0 + aj * i + bj * j) of the source array.
struct PatchMap
{
  int i0 = 0, ai = 1, bi = 0;
  int j0 = 0, aj = 0, bj = 1;

  // compose with P'(i, j) = P(u0 + ui * i + uj * j, v0 + vi * i + vj * j)
  void compose(int u0, int ui, int uj, int v0, int vi, int vj);

  float operator()(const Array &array, int i, int j) const
  {
    return array(this->i0 + this->ai * i + this->bi * j,
                 this->j0 + this->aj * i + this->bj * j);
  }

  Array extract(const Array &array, glm::ivec2 patch_shape) const;
};

PatchMap draw_random_patch(const Array  &array,
                           glm::ivec2    patch_shape,
                           std::mt19937 &gen,
                           bool          patch_flip = false,
                           bool          patch_rotate = false,
                           bool          patch_transpose = false,
                           bool          apply_transpose = true);

} // namespace hmap
