/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>

#include "highmap/internal/patch_map.hpp"

namespace hmap
{

void PatchMap::compose(int u0, int ui, int uj, int v0, int vi, int vj)
{
  const PatchMap m = *this;

  this->i0 = m.i0 + m.ai * u0 + m.bi * v0;
  this->ai = m.ai * ui + m.bi * vi;
  this->bi = m.ai * uj + m.bi * vj;
  this->j0 = m.j0 + m.aj * u0 + m.bj * v0;
  this->aj = m.aj * ui + m.bj * vi;
  this->bj = m.aj * uj + m.bj * vj;
}

Array PatchMap::extract(const Array &array, glm::ivec2 patch_shape) const
{
  int pw = std::min(patch_shape.x, array.shape.x);
  int ph = std::min(patch_shape.y, array.shape.y);

  Array out(glm::ivec2(pw, ph));

  for (int j = 0; j < ph; ++j)
    for (int i = 0; i < pw; ++i)
      out(i, j) = (*this)(array, i, j);

  return out;
}

PatchMap draw_random_patch(const Array  &array,
                           glm::ivec2    patch_shape,
                           std::mt19937 &gen,
                           bool          patch_flip,
                           bool          patch_rotate,
                           bool          patch_transpose,
                           bool          apply_transpose)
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
  bool do_transpose = patch_transpose && dis_bool(gen);

  if (do_flip) m.compose(pw - 1, -1, 0, 0, 0, 1);

  if (pw == ph)
  {
    if (rot_steps == 1)
      m.compose(pw - 1, 0, -1, 0, 1, 0);
    else if (rot_steps == 2)
      m.compose(pw - 1, -1, 0, pw - 1, 0, -1);
    else if (rot_steps == 3)
      m.compose(0, 0, 1, pw - 1, -1, 0);

    if (apply_transpose && do_transpose) m.compose(0, 0, 1, 0, 1, 0);
  }

  return m;
}

} // namespace hmap
