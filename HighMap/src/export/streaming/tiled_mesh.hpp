#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace hmap::streaming_detail
{
struct Options
{
  int      width = 0, height = 0;
  int      tile_cells = 128;  // Tile has up to tile_cells+1 samples per axis.
  float    epsilon = 0.0005f; // Vertical error in source-height units.
  unsigned workers = 1;
};
struct Vertex
{
  int           x, y;
  float         z;
  std::uint64_t id;
};
struct TileMesh
{
  std::uint64_t       tile_index;
  int                 x0, y0, x1, y1; // Inclusive global sample bounds.
  std::vector<Vertex> vertices;
  std::vector<std::array<std::uint32_t, 3>> triangles;
  float                                     reported_error = 0;
};
using Sample = std::function<float(int, int)>;
using Sink = std::function<void(const TileMesh &)>;
// Source heights must be finite and normalized to [-1,1]. The original float
// candidate arithmetic is retained; tests allow 1e-6 reconstruction roundoff.
// Source must be deterministic and thread-safe for workers>1. Callback is
// serialized; delivery order is unspecified for workers>1. Retaining results is
// sink-owned memory. Throws on invalid options, nonfinite/out-of-range heights,
// source/sink exceptions. Previously delivered tiles are not rolled back on
// failure; sink owns cleanup.
void triangulate_tiled(const Options &, const Sample &, const Sink &);
// Original corner-seeded hmm run, for whole-map comparison. Ignores
// tile_cells/workers.
TileMesh triangulate_legacy(const Options &, const Sample &);
} // namespace hmap::streaming_detail
