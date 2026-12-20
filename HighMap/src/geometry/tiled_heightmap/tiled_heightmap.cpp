/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "hmm/src/heightmap.h"
#include "hmm/src/triangulator.h"

#include "highmap/array.hpp"
#include "highmap/geometry/tiled_heightmap.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

#include "heightmap.hpp"
#include "triangulator.hpp"

namespace hmap
{
namespace
{
constexpr int max_local_cells = 4096;
using TileLoader = std::function<std::vector<float>(int, int, int, int)>;
void validate(glm::ivec2 shape, const TiledMeshOptions &o)
{
  if (shape.x < 2 || shape.y < 2)
    throw std::invalid_argument("width and height must each be at least 2");
  if (o.tile_cells < 1 || o.tile_cells > max_local_cells)
    throw std::invalid_argument("tile_cells must be in [1,4096]");
  if (!std::isfinite(o.max_error) || o.max_error < 0)
    throw std::invalid_argument("max_error must be finite and nonnegative");
  if (o.workers < 1 || o.workers > 256)
    throw std::invalid_argument("workers must be in [1,256]");
}
// Edge coordinates always increase, independent of which adjacent tile requests
// it. Recomputing an edge deterministically avoids an image-sized edge
// registry.
std::vector<glm::ivec2> simplify_edge(const detail::tiled::Heightmap &h,
                                      glm::ivec2                      a,
                                      glm::ivec2                      b,
                                      double                          eps,
                                      double                         &max_error)
{
  const int                  n = std::max(b.x - a.x, b.y - a.y);
  const glm::ivec2           step((b.x - a.x) / n, (b.y - a.y) / n);
  std::vector<unsigned char> keep(n + 1, 0);
  keep[0] = keep[n] = 1;
  std::vector<std::pair<int, int>> pending{{0, n}};
  while (!pending.empty())
  {
    const auto [lo, hi] = pending.back();
    pending.pop_back();
    const double z0 = h.At(a + lo * step), z1 = h.At(a + hi * step);
    double       worst = 0;
    int          split = -1;
    for (int i = lo + 1; i < hi; ++i)
    {
      const double z = z0 + (z1 - z0) * (double(i - lo) / (hi - lo));
      const double error = std::abs(z - double(h.At(a + i * step)));
      if (error > worst)
      {
        worst = error;
        split = i;
      }
    }
    if (worst > eps)
    {
      keep[split] = 1;
      pending.emplace_back(split, hi);
      pending.emplace_back(lo, split);
    }
    else
      max_error = std::max(max_error, worst);
  }
  std::vector<glm::ivec2> vertices;
  for (int i = 0; i <= n; ++i)
    if (keep[i]) vertices.push_back(a + i * step);
  return vertices;
}

HeightmapTileMesh build_tile(glm::ivec2              shape,
                             const TiledMeshOptions &o,
                             const TileLoader       &load,
                             int                     x0,
                             int                     y0,
                             int                     x1,
                             int                     y1,
                             std::uint64_t           index,
                             bool                    legacy)
{
  const int w = x1 - x0 + 1, h = y1 - y0 + 1;
  auto      data = load(x0, y0, x1, y1);
  for (float z : data)
  {
    if (!std::isfinite(z) || z < -1.f || z > 1.f)
      throw std::invalid_argument(
          "height samples must be finite and normalized to [-1,1]");
  }
  std::vector<glm::vec3>  vertices;
  std::vector<glm::ivec3> faces;
  float                   error = 0;
  if (legacy)
  {
    // Use the actual upstream implementation (including its build flags) so
    // a single tile has exactly the original vertex and triangle sequence.
    auto height = std::make_shared<::Heightmap>(w, h, data);
    std::vector<float>().swap(data);
    ::Triangulator tri(height);
    tri.Run(o.max_error, 0, 0);
    vertices = tri.Points(1.f);
    faces = tri.Triangles();
    error = tri.Error();
  }
  else
  {
    auto height = std::make_shared<detail::tiled::Heightmap>(w, h, data);
    std::vector<float>().swap(data);
    detail::tiled::Triangulator                            tri(height);
    double                                                 border_error = 0;
    std::vector<glm::ivec2>                                border;
    const std::array<std::pair<glm::ivec2, glm::ivec2>, 4> edges{
        {{{0, 0}, {w - 1, 0}},
         {{0, h - 1}, {w - 1, h - 1}},
         {{0, 0}, {0, h - 1}},
         {{w - 1, 0}, {w - 1, h - 1}}}};
    for (const auto &[a, b] : edges)
    {
      auto points = simplify_edge(*height, a, b, o.max_error, border_error);
      border.insert(border.end(), points.begin(), points.end());
    }
    tri.RunFixedBoundary(o.max_error, border);
    vertices = tri.Points(1.f);
    faces = tri.Triangles();
    error = float(std::max(double(tri.Error()), border_error));
  }
  HeightmapTileMesh result{index, x0, y0, x1, y1, {}, {}, error};
  result.vertices.reserve(vertices.size());
  for (const auto &p : vertices)
  {
    // hmm flips y in Points(); return exact integer source-grid coordinates.
    const int gx = x0 + int(p.x), gy = y0 + h - 1 - int(p.y);
    result.vertices.push_back(
        {gx,
         gy,
         p.z,
         std::uint64_t(gy) * std::uint64_t(shape.x) + std::uint64_t(gx)});
  }
  result.triangles.reserve(faces.size());
  for (const auto &t : faces)
    result.triangles.push_back(
        {std::uint32_t(t.x), std::uint32_t(t.y), std::uint32_t(t.z)});
  return result;
}
void run_tiles(glm::ivec2               shape,
               const TileLoader        &load,
               const HeightmapTileSink &sink,
               const TiledMeshOptions  &o)
{
  validate(shape, o);
  if (!sink) throw std::invalid_argument("sink callback is required");
  const std::uint64_t nx = (shape.x - 2) / o.tile_cells + 1;
  const std::uint64_t ny = (shape.y - 2) / o.tile_cells + 1;
  const std::uint64_t count = nx * ny;
  const unsigned workers = unsigned(std::min(std::uint64_t(o.workers), count));
  std::atomic<std::uint64_t> next{0};
  std::atomic<bool>          stop{false};
  std::mutex                 sink_mutex, error_mutex;
  std::exception_ptr         error;
  auto                       worker = [&]
  {
    try
    {
      while (!stop.load())
      {
        const auto index = next.fetch_add(1);
        if (index >= count) break;
        const int x0 = int((index % nx) * std::uint64_t(o.tile_cells));
        const int y0 = int((index / nx) * std::uint64_t(o.tile_cells));
        const int x1 = x0 + std::min(o.tile_cells, shape.x - 1 - x0);
        const int y1 = y0 + std::min(o.tile_cells, shape.y - 1 - y0);
        auto      mesh =
            build_tile(shape, o, load, x0, y0, x1, y1, index, count == 1);
        std::lock_guard<std::mutex> guard(sink_mutex);
        if (!stop.load())
        {
          try
          {
            sink(mesh);
          }
          catch (...)
          {
            stop.store(true);
            throw;
          }
        }
      }
    }
    catch (...)
    {
      stop.store(true);
      std::lock_guard<std::mutex> guard(error_mutex);
      if (!error) error = std::current_exception();
    }
  };
  if (workers == 1)
    worker();
  else
  {
    std::vector<std::thread> threads;
    threads.reserve(workers);
    try
    {
      for (unsigned i = 0; i < workers; ++i)
        threads.emplace_back(worker);
    }
    catch (...)
    {
      stop.store(true);
      for (auto &thread : threads)
        thread.join();
      throw;
    }
    for (auto &thread : threads)
      thread.join();
  }
  if (error) std::rethrow_exception(error);
}
} // namespace

void triangulate_tiled(glm::ivec2               shape,
                       const HeightmapSample   &sample,
                       const HeightmapTileSink &sink,
                       const TiledMeshOptions  &options)
{
  if (!sample) throw std::invalid_argument("sample callback is required");
  run_tiles(
      shape,
      [&](int x0, int y0, int x1, int y1)
      {
        const int          w = x1 - x0 + 1, h = y1 - y0 + 1;
        std::vector<float> data(std::size_t(w) * h);
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x)
            data[std::size_t(y) * w + x] = sample(x0 + x, y0 + y);
        return data;
      },
      sink,
      options);
}

void triangulate_tiled(const Array             &source,
                       const HeightmapTileSink &sink,
                       const TiledMeshOptions  &options)
{
  validate(source.shape, options);
  if (std::uint64_t(source.shape.x) * source.shape.y != source.vector.size())
    throw std::invalid_argument("Array sample count does not match its shape");
  triangulate_tiled(
      source.shape,
      [&](int x, int y)
      { return source.vector[std::size_t(y) * source.shape.x + x]; },
      sink,
      options);
}

void triangulate_tiled(const VirtualArray      &source,
                       const HeightmapTileSink &sink,
                       const TiledMeshOptions  &options)
{
  if (!source.storage || source.tile_shape.x < 1 || source.tile_shape.y < 1 ||
      source.halo < 0)
    throw std::invalid_argument("initialized VirtualArray with positive "
                                "storage tile dimensions required");
  validate(source.shape, options);
  run_tiles(
      source.shape,
      [&](int x0, int y0, int x1, int y1)
      {
        const int          w = x1 - x0 + 1, h = y1 - y0 + 1;
        std::vector<float> data(std::size_t(w) * h);
        for (int ty = y0 / source.tile_shape.y; ty <= y1 / source.tile_shape.y;
             ++ty)
          for (int tx = x0 / source.tile_shape.x;
               tx <= x1 / source.tile_shape.x;
               ++tx)
          {
            const auto  region = source.tile_region_from_tile_coords(tx, ty);
            const auto &tile = source.storage->get_tile_readonly(region);
            try
            {
              const int sx = tx * source.tile_shape.x,
                        sy = ty * source.tile_shape.y;
              const int ex = sx +
                             std::min(source.tile_shape.x,
                                      source.shape.x - sx) -
                             1;
              const int ey = sy +
                             std::min(source.tile_shape.y,
                                      source.shape.y - sy) -
                             1;
              for (int y = std::max(y0, sy); y <= std::min(y1, ey); ++y)
                for (int x = std::max(x0, sx); x <= std::min(x1, ex); ++x)
                {
                  const auto local = source.local_indices(region, x, y);
                  if (local.x < 0 || local.y < 0 || local.x >= tile.shape.x ||
                      local.y >= tile.shape.y)
                    throw std::runtime_error(
                        "storage tile does not cover requested source sample");
                  data[std::size_t(y - y0) * w + x - x0] = tile(local);
                }
            }
            catch (...)
            {
              // Preserve the original failure if cleanup also fails.
              try
              {
                source.storage->release_tile(region);
              }
              catch (...)
              {
              }
              throw;
            }
            source.storage->release_tile(region);
          }
        return data;
      },
      sink,
      options);
}
} // namespace hmap
