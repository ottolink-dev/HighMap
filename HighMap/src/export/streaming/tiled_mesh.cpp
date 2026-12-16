#include "tiled_mesh.hpp"
#include "heightmap.h"
#include "triangulator.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace hmap::streaming_detail
{
namespace
{
constexpr int max_local_cells = 4096;
void          validate(const Options &o, const Sample &sample)
{
  if (o.width < 2 || o.height < 2)
    throw std::invalid_argument("width and height must each be at least 2");
  if (o.tile_cells < 1 || o.tile_cells > max_local_cells)
    throw std::invalid_argument("tile_cells must be in [1,4096]");
  if (!std::isfinite(o.epsilon) || o.epsilon < 0)
    throw std::invalid_argument("epsilon must be finite and nonnegative");
  if (o.workers < 1 || o.workers > 256)
    throw std::invalid_argument("workers must be in [1,256]");
  if (!sample)
    throw std::invalid_argument("sample callback is required");
}
// Edge coordinates always increase, independent of which adjacent tile requests it.
// Recomputing an edge deterministically avoids an image-sized edge registry.
std::vector<glm::ivec2> simplify_edge(const Heightmap &h,
                                      glm::ivec2       a,
                                      glm::ivec2       b,
                                      double           eps,
                                      double          &max_error)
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
    if (keep[i])
      vertices.push_back(a + i * step);
  return vertices;
}
TileMesh build_tile(const Options &o,
                    const Sample  &sample,
                    int            x0,
                    int            y0,
                    int            x1,
                    int            y1,
                    std::uint64_t  index,
                    bool           legacy)
{
  const int          w = x1 - x0 + 1, h = y1 - y0 + 1;
  std::vector<float> data(std::size_t(w) * h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
    {
      const float z = sample(x0 + x, y0 + y);
      if (!std::isfinite(z))
        throw std::invalid_argument("height samples must be finite");
      if (z < -1.f || z > 1.f)
        throw std::invalid_argument(
            "prototype height samples must be normalized to [-1,1]");
      data[std::size_t(y) * w + x] = z;
    }
  auto height = std::make_shared<Heightmap>(w, h, data);
  // Drop the input copy before triangulation; Heightmap owns the tile samples.
  std::vector<float>().swap(data);
  Triangulator tri(height);
  double       border_error = 0;
  if (legacy)
    tri.Run(o.epsilon, 0, 0);
  else
  {
    std::vector<glm::ivec2>                                border;
    const std::array<std::pair<glm::ivec2, glm::ivec2>, 4> edges{
        {{{0, 0}, {w - 1, 0}},
         {{0, h - 1}, {w - 1, h - 1}},
         {{0, 0}, {0, h - 1}},
         {{w - 1, 0}, {w - 1, h - 1}}}};
    for (const auto &[a, b] : edges)
    {
      auto vertices = simplify_edge(*height, a, b, o.epsilon, border_error);
      border.insert(border.end(), vertices.begin(), vertices.end());
    }
    tri.RunFixedBoundary(o.epsilon, border);
  }
  TileMesh   result{index,
                  x0,
                  y0,
                  x1,
                  y1,
                    {},
                    {},
                  float(std::max(double(tri.Error()), border_error))};
  const auto vertices = tri.Points(1.f);
  result.vertices.reserve(vertices.size());
  for (const auto &p : vertices)
  {
    // hmm's external Points flips y; convert to the source-grid convention.
    const int gx = x0 + int(p.x), gy = y0 + h - 1 - int(p.y);
    result.vertices.push_back(
        {gx, gy, p.z, std::uint64_t(gy) * std::uint64_t(o.width) + std::uint64_t(gx)});
  }
  const auto faces = tri.Triangles();
  result.triangles.reserve(faces.size());
  for (const auto &t : faces)
    result.triangles.push_back(
        {std::uint32_t(t.x), std::uint32_t(t.y), std::uint32_t(t.z)});
  return result;
}
} // namespace

TileMesh triangulate_legacy(const Options &o, const Sample &sample)
{
  validate(o, sample);
  if (o.width > max_local_cells + 1 || o.height > max_local_cells + 1)
    throw std::invalid_argument(
        "legacy whole-map dimensions must not exceed 4097 samples per axis");
  return build_tile(o, sample, 0, 0, o.width - 1, o.height - 1, 0, true);
}

void triangulate_tiled(const Options &o, const Sample &sample, const Sink &sink)
{
  validate(o, sample);
  if (!sink)
    throw std::invalid_argument("sink callback is required");
  const std::uint64_t nx = (o.width - 2) / o.tile_cells + 1;
  const std::uint64_t ny = (o.height - 2) / o.tile_cells + 1;
  const std::uint64_t count = nx * ny;
  const unsigned      workers = unsigned(std::min(std::uint64_t(o.workers), count));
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
        if (index >= count)
          break;
        const int x0 = int((index % nx) * std::uint64_t(o.tile_cells));
        const int y0 = int((index / nx) * std::uint64_t(o.tile_cells));
        const int x1 = x0 + std::min(o.tile_cells, o.width - 1 - x0);
        const int y1 = y0 + std::min(o.tile_cells, o.height - 1 - y0);
        auto      mesh = build_tile(o, sample, x0, y0, x1, y1, index, count == 1);
        std::lock_guard<std::mutex> guard(sink_mutex);
        if (!stop.load())
          sink(mesh);
      }
    }
    catch (...)
    {
      stop.store(true);
      std::lock_guard<std::mutex> guard(error_mutex);
      if (!error)
        error = std::current_exception();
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
  if (error)
    std::rethrow_exception(error);
}
} // namespace hmap::streaming_detail
