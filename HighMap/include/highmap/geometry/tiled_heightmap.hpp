/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include <glm/glm.hpp>

namespace hmap
{
class Array;
struct VirtualArray;

/** @brief Controls error-driven triangulation of overlapping heightmap tiles.
 */
struct TiledMeshOptions
{
  int      tile_cells = 128;  ///< Cells per tile axis, in [1,4096].
  float    max_error = 5e-4f; ///< Nonnegative sample-height residual.
  unsigned workers = 1;       ///< Concurrent tiles, in [1,256].
};

/** @brief A source-grid vertex with a stable, sparse global sample identifier.
 */
struct TiledMeshVertex
{
  int           x, y; ///< Integer source indices, without axis flips.
  float         z;    ///< Original source height.
  std::uint64_t id;   ///< y * source_width + x, shared by adjacent tiles.
};

/** @brief One tile of a heightmap triangulation. */
struct HeightmapTileMesh
{
  std::uint64_t tile_index;     ///< Row-major tile index.
  int           x0, y0, x1, y1; ///< Inclusive source-grid bounds.
  std::vector<TiledMeshVertex> vertices;
  /// Local vertex indices, independent of delivery order.
  std::vector<std::array<std::uint32_t, 3>> triangles;
  float reported_error; ///< Largest border/interior residual from the mesher.
};

using HeightmapSample = std::function<float(int, int)>;
using HeightmapTileSink = std::function<void(const HeightmapTileMesh &)>;

/**
 * @brief Triangulate a heightmap with shared borders and bounded working
 * memory.
 *
 * Shapes must have at least two samples on each axis. Samples must be finite,
 * normalized heights in [-1,1]. The sampler must return the same value on every
 * read and support concurrent reads when workers > 1. Shared edges are
 * simplified in a canonical direction using vertical Douglas-Peucker residuals.
 * Their fixed vertices have identical ids and heights in both adjacent tiles.
 * Gatherers can index by vertex id without coordinate-based welding; triangle
 * indices are local to each callback. A single tile uses the original hmm
 * triangulator.
 *
 * Error is measured at source-grid samples, with a 1e-6 floating-point
 * allowance. It is not an error guarantee after conversion to normalized/world
 * float coordinates or serialization. Integer x/y coordinates preserve source
 * locations.
 *
 * Callbacks are serialized; workers == 1 delivers row-major order on the
 * calling thread, while parallel delivery order is unspecified. Tile references
 * expire when the callback returns. Consuming and releasing each tile uses
 * O(workers * tile_cells^2) mesher memory, independent of full heightmap area.
 * Source storage and any output retained by the sink are additional.
 *
 * Invalid arguments/samples throw std::invalid_argument. Source/sink exceptions
 * stop new delivery and propagate after all workers join. Already delivered
 * tiles remain delivered; the sink owns rollback or file cleanup.
 */
void triangulate_tiled(glm::ivec2               shape,
                       const HeightmapSample   &sample,
                       const HeightmapTileSink &sink,
                       const TiledMeshOptions  &options = {});

/** @brief Read samples directly from an Array without copying the whole input.
 */
void triangulate_tiled(const Array             &source,
                       const HeightmapTileSink &sink,
                       const TiledMeshOptions  &options = {});

/**
 * @brief Read VirtualArray tiles without a whole-image gather.
 *
 * Each worker pins at most one storage tile while copying its intersection into
 * the current meshing tile. All pins are released before
 * triangulation/delivery, including on failure. The source must be initialized
 * and remain unchanged for the call. Its existing RAM/disk/cache policy still
 * governs source residency.
 */
void triangulate_tiled(const VirtualArray      &source,
                       const HeightmapTileSink &sink,
                       const TiledMeshOptions  &options = {});
} // namespace hmap
