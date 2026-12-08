/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file tile_worker.hpp
 * @brief Tells whether the current thread is one of the workers computing the
 * tiles of an array side by side.
 *
 * An algorithm called on a whole array can use every core for itself. When it
 * is called on a tile, the other tiles are already keeping the other cores
 * busy: starting a team of threads from each of these workers only makes them
 * fight for the processor.
 */
#pragma once
#include <cstddef>

namespace hmap
{

inline thread_local int concurrent_tile_depth = 0;

/**
 * @brief Marks the current thread as a worker of a concurrent tile loop for
 * the lifetime of the object.
 */
struct ConcurrentTileScope
{
  ConcurrentTileScope()
  {
    ++concurrent_tile_depth;
  }

  ~ConcurrentTileScope()
  {
    --concurrent_tile_depth;
  }

  ConcurrentTileScope(const ConcurrentTileScope &) = delete;
  ConcurrentTileScope &operator=(const ConcurrentTileScope &) = delete;
};

/**
 * @brief True when the current thread is computing a tile while other threads
 * compute the other tiles.
 */
inline bool in_concurrent_tile_worker()
{
  return concurrent_tile_depth > 0;
}

inline constexpr std::size_t DEFAULT_PARALLEL_THRESHOLD = 65536;

/**
 * @brief True when a pass over n elements is large enough to justify
 * multi-threading and the current thread is not already inside a concurrent
 * tile loop.
 */
inline bool should_parallelize(std::size_t n,
                               std::size_t threshold = DEFAULT_PARALLEL_THRESHOLD)
{
  return n >= threshold && !in_concurrent_tile_worker();
}

} // namespace hmap
