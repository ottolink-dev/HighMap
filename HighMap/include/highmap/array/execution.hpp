/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file execution.hpp
 * @brief Parallel execution helpers over the elements of an array, by blocks
 * on several threads.
 *
 * Each block runs on a range starting at a multiple of TRANSFORM_BLOCK elements,
 * so that the vectorized and scalar parts of the loop are split as in a single
 * pass.
 */
#pragma once
#include <algorithm>
#include <cstddef>

#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap
{

constexpr std::ptrdiff_t TRANSFORM_BLOCK = 1 << 15;

/**
 * @brief Whether a pass over n elements is worth a team of threads: large
 * enough, and not already in one of the concurrent tile workers.
 */
inline bool transform_use_threads(std::ptrdiff_t n)
{
  return n > 0 && should_parallelize(static_cast<std::size_t>(n),
                                     static_cast<std::size_t>(2 * TRANSFORM_BLOCK));
}

/**
 * @brief Runs fn(s, e) over [0, n) in blocks of TRANSFORM_BLOCK elements,
 * parallelized across threads when n is large enough and not inside a tile
 * worker.
 */
template <class Fn>
void parallel_for_blocks(std::ptrdiff_t n, Fn fn)
{
  const int nblocks = static_cast<int>((n + TRANSFORM_BLOCK - 1) /
                                       TRANSFORM_BLOCK);

#pragma omp parallel for schedule(static) if (transform_use_threads(n))
  for (int b = 0; b < nblocks; ++b)
  {
    const std::ptrdiff_t s = static_cast<std::ptrdiff_t>(b) * TRANSFORM_BLOCK;
    const std::ptrdiff_t e = std::min(n, s + TRANSFORM_BLOCK);
    fn(s, e);
  }
}

/**
 * @brief Same as std::transform(first, last, d_first, op), op being a pure
 * function of the element.
 */
template <class InIt, class OutIt, class Op>
void parallel_transform(InIt first, InIt last, OutIt d_first, Op op)
{
  const std::ptrdiff_t n = last - first;
  parallel_for_blocks(n,
                      [&](std::ptrdiff_t s, std::ptrdiff_t e)
                      { std::transform(first + s, first + e, d_first + s, op); });
}

/**
 * @brief Same as std::transform(first1, last1, first2, d_first, op), op being
 * a pure function of the two elements.
 */
template <class InIt1, class InIt2, class OutIt, class Op>
void parallel_transform(InIt1 first1,
                        InIt1 last1,
                        InIt2 first2,
                        OutIt d_first,
                        Op    op)
{
  const std::ptrdiff_t n = last1 - first1;
  parallel_for_blocks(
      n,
      [&](std::ptrdiff_t s, std::ptrdiff_t e)
      { std::transform(first1 + s, first1 + e, first2 + s, d_first + s, op); });
}

} // namespace hmap
