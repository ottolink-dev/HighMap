#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "hmm/src/heightmap.h"
#include "hmm/src/triangulator.h"

#include "highmap/array.hpp"
#include "highmap/geometry/tiled_heightmap.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

#include <bit>
#include <gtest/gtest.h>

namespace
{
using Sample = hmap::HeightmapSample;
using Sink = hmap::HeightmapTileSink;
using Vertex = hmap::TiledMeshVertex;
using TileMesh = hmap::HeightmapTileMesh;
struct Options
{
  int      width, height, tile_cells;
  float    epsilon;
  unsigned workers;
};
void triangulate_tiled(const Options &o, const Sample &sample, const Sink &sink)
{
  hmap::triangulate_tiled({o.width, o.height},
                          sample,
                          sink,
                          {o.tile_cells, o.epsilon, o.workers});
}
void require(bool ok, const std::string &what)
{
  if (!ok) throw std::runtime_error(what);
}
struct Validation
{
  double      max_error = 0;
  std::size_t triangles = 0, vertices = 0, samples = 0;
};
using Mesh = std::vector<TileMesh>;
Mesh collect(const Options &o, const Sample &source)
{
  Mesh m;
  triangulate_tiled(o, source, [&](const TileMesh &t) { m.push_back(t); });
  std::sort(m.begin(),
            m.end(),
            [](const auto &a, const auto &b)
            { return a.tile_index < b.tile_index; });
  return m;
}
Sample terrain(std::string name, int w, int h, int tile)
{
  return [=](int x, int y) -> float
  {
    double u = double(x) / (w - 1), v = double(y) / (h - 1);
    if (name == "plane") return float(0.125 + 0.25 * u + 0.5 * v);
    if (name == "hill")
      return float(0.9 *
                   std::exp(-12 * ((u - .5) * (u - .5) + (v - .5) * (v - .5))));
    if (name == "ridge")
      return float(.8 * std::max(0., 1. - 4. * std::abs(u - .5)));
    if (name == "saddle") return float(.2 + .6 * u * v);
    if (name == "edge_spike")
      return (x == std::min(tile, w - 1) && y == std::min(3, h - 1)) ? 1.f
                                                                     : 0.f;
    if (name == "step") return x < std::min(tile, w - 1) ? 0.f : 1.f;
    if (name == "seam_spike")
      return (x == std::min(tile, w - 1) && y == std::min(tile, h - 1)) ? 1.f
                                                                        : 0.f;
    std::uint32_t z = std::uint32_t(x) * 747796405u +
                      std::uint32_t(y) * 2891336453u + 599u;
    z = ((z >> ((z >> 28) + 4)) ^ z) * 277803737u;
    z = (z >> 22) ^ z;
    return float(double(z) / double(std::numeric_limits<std::uint32_t>::max()));
  };
}
Validation validate(const Options &o, const Sample &source, const Mesh &tiles)
{
  const int nx = (o.width - 2) / o.tile_cells + 1,
            ny = (o.height - 2) / o.tile_cells + 1;
  require(tiles.size() == std::size_t(nx) * ny, "tile count");
  std::map<std::uint64_t, Vertex>                             verts;
  std::map<std::pair<std::uint64_t, std::uint64_t>, unsigned> edges;
  std::set<std::array<std::uint64_t, 3>>                      faces;
  std::vector<unsigned char> covered(std::size_t(o.width) * o.height, 0);
  Validation                 val;
  int                        winding = 0;
  std::int64_t               total_area2 = 0;
  for (std::size_t ti = 0; ti < tiles.size(); ++ti)
  {
    const auto &t = tiles[ti];
    require(t.tile_index == ti, "tile index is unique/contiguous");
    int tx = int(ti) % nx, ty = int(ti) / nx;
    require(t.x0 == tx * o.tile_cells && t.y0 == ty * o.tile_cells &&
                t.x1 == std::min(o.width - 1, t.x0 + o.tile_cells) &&
                t.y1 == std::min(o.height - 1, t.y0 + o.tile_cells),
            "tile bounds");
    std::vector<bool> used(t.vertices.size(), false);
    for (const auto &v : t.vertices)
    {
      require(v.x >= t.x0 && v.x <= t.x1 && v.y >= t.y0 && v.y <= t.y1,
              "vertex outside tile");
      require(v.id == std::uint64_t(v.y) * o.width + v.x, "global sample id");
      require(std::isfinite(v.z) && v.z == source(v.x, v.y),
              "vertex retains source height");
      auto [it, inserted] = verts.emplace(v.id, v);
      if (!inserted)
        require(it->second.x == v.x && it->second.y == v.y &&
                    std::bit_cast<std::uint32_t>(it->second.z) ==
                        std::bit_cast<std::uint32_t>(v.z),
                "shared vertex exact match");
    }
    for (const auto &f : t.triangles)
    {
      for (auto ix : f)
      {
        require(ix < t.vertices.size(), "face vertex index");
        used[ix] = true;
      }
      const auto  &a = t.vertices[f[0]];
      const auto  &b = t.vertices[f[1]];
      const auto  &c = t.vertices[f[2]];
      std::int64_t det = std::int64_t(b.x - a.x) * (c.y - a.y) -
                         std::int64_t(b.y - a.y) * (c.x - a.x);
      require(det != 0, "degenerate face");
      int sign = det > 0 ? 1 : -1;
      if (!winding) winding = sign;
      require(winding == sign, "consistent winding");
      total_area2 += std::abs(det);
      auto ids = std::array<std::uint64_t, 3>{a.id, b.id, c.id};
      auto sorted = ids;
      std::sort(sorted.begin(), sorted.end());
      require(faces.insert(sorted).second, "duplicate face");
      for (int k = 0; k < 3; k++)
      {
        auto e = std::minmax(ids[k], ids[(k + 1) % 3]);
        ++edges[{e.first, e.second}];
      }
      int x0 = std::min({a.x, b.x, c.x}), x1 = std::max({a.x, b.x, c.x});
      int y0 = std::min({a.y, b.y, c.y}), y1 = std::max({a.y, b.y, c.y});
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x)
        {
          double wa = (double(b.y - c.y) * (x - c.x) +
                       double(c.x - b.x) * (y - c.y)) /
                      double(det);
          double wb = (double(c.y - a.y) * (x - c.x) +
                       double(a.x - c.x) * (y - c.y)) /
                      double(det);
          double wc = 1 - wa - wb;
          if (wa < -1e-12 || wb < -1e-12 || wc < -1e-12) continue;
          covered[std::size_t(y) * o.width + x] = 1;
          val.max_error = std::max(
              val.max_error,
              std::abs(wa * a.z + wb * b.z + wc * c.z - double(source(x, y))));
        }
    }
    require(std::all_of(used.begin(), used.end(), [](bool v) { return v; }),
            "unused vertex");
  }
  require(total_area2 == std::int64_t(2) * (o.width - 1) * (o.height - 1),
          "total projected area");
  for (const auto &[edge, count] : edges)
  {
    const auto &a = verts.at(edge.first);
    const auto &b = verts.at(edge.second);
    bool        outer = (a.x == 0 && b.x == 0) || (a.y == 0 && b.y == 0) ||
                 (a.x == o.width - 1 && b.x == o.width - 1) ||
                 (a.y == o.height - 1 && b.y == o.height - 1);
    require(count == (outer ? 1u : 2u),
            "edge incidence: crack/T-junction/nonmanifold edge");
  }
  require(std::all_of(covered.begin(),
                      covered.end(),
                      [](auto x) { return x != 0; }),
          "uncovered source sample");
  require(val.max_error <= double(o.epsilon) + 1e-6,
          "independent height residual exceeds tolerance: " +
              std::to_string(val.max_error));
  val.triangles = faces.size();
  val.vertices = verts.size();
  val.samples = covered.size();
  return val;
}
std::string fingerprint(const Mesh &m)
{
  std::ostringstream s;
  for (const auto &t : m)
  {
    s << t.tile_index << ':' << t.x0 << ',' << t.y0 << ',' << t.x1 << ','
      << t.y1 << ';';
    for (const auto &v : t.vertices)
      s << v.x << ',' << v.y << ',' << std::bit_cast<std::uint32_t>(v.z) << ','
        << v.id << ';';
    s << '|';
    for (auto f : t.triangles)
      s << f[0] << ',' << f[1] << ',' << f[2] << ';';
    s << '\n';
  }
  return s.str();
}

class TiledHeightmapSurface
    : public testing::TestWithParam<std::tuple<std::string, int, float>>
{
};
TEST_P(TiledHeightmapSurface, ReconstructsEverySampleWithoutCracks)
{
  const auto [name, dimensions, epsilon] = GetParam();
  const std::array<int, 3> dims[] = {{17, 17, 8},
                                     {29, 23, 8},
                                     {2, 2, 8},
                                     {2, 9, 3},
                                     {9, 2, 3}};
  const auto               d = dims[dimensions];
  Options                  o{d[0], d[1], d[2], epsilon, 3};
  auto source = terrain(name, o.width, o.height, o.tile_cells);
  EXPECT_NO_THROW(validate(o, source, collect(o, source)));
}
INSTANTIATE_TEST_SUITE_P(Terrains,
                         TiledHeightmapSurface,
                         testing::Combine(testing::Values("plane",
                                                          "hill",
                                                          "ridge",
                                                          "saddle",
                                                          "noise",
                                                          "seam_spike"),
                                          testing::Range(0, 5),
                                          testing::Values(.0005f, .005f)));

class TiledHeightmapRandom : public testing::TestWithParam<int>
{
};
TEST_P(TiledHeightmapRandom, HandlesPartialAndOneCellTiles)
{
  const int n = GetParam();
  Options   o{2 + (n * 13) % 30,
            2 + (n * 17) % 28,
            std::array<int, 4>{1, 2, 7, 16}[n % 4],
            std::array<float, 3>{.0005f, .005f, .05f}[n % 3],
            unsigned(1 + n % 4)};
  auto      base = terrain("noise", o.width, o.height, o.tile_cells);
  Sample    source = [=](int x, int y) { return base(x + n * 31, y + n * 19); };
  EXPECT_NO_THROW(validate(o, source, collect(o, source)));
}
INSTANTIATE_TEST_SUITE_P(Rectangles,
                         TiledHeightmapRandom,
                         testing::Range(0, 32));

class TiledHeightmapLegacy
    : public testing::TestWithParam<std::tuple<std::string, int>>
{
};
TEST_P(TiledHeightmapLegacy, SingleTileMatchesOriginalHmmExactly)
{
  const auto [kind, index] = GetParam();
  const glm::ivec2   shapes[] = {{29, 23}, {23, 29}, {33, 33}};
  const auto         shape = shapes[index];
  Options            o{shape.x, shape.y, 64, .0005f, 4};
  auto               source = terrain(kind, o.width, o.height, o.tile_cells);
  std::vector<float> data;
  for (int y = 0; y < shape.y; ++y)
    for (int x = 0; x < shape.x; ++x)
      data.push_back(source(x, y));
  auto         height = std::make_shared<Heightmap>(shape.x, shape.y, data);
  Triangulator original(height);
  original.Run(o.epsilon, 0, 0);
  auto points = original.Points(1.f);
  auto faces = original.Triangles();
  auto tiles = collect(o, source);
  ASSERT_EQ(tiles.size(), 1u);
  const auto &tile = tiles[0];
  ASSERT_EQ(tile.vertices.size(), points.size());
  ASSERT_EQ(tile.triangles.size(), faces.size());
  for (size_t i = 0; i < points.size(); ++i)
  {
    EXPECT_EQ(tile.vertices[i].x, int(points[i].x));
    EXPECT_EQ(tile.vertices[i].y, shape.y - 1 - int(points[i].y));
    EXPECT_EQ(std::bit_cast<uint32_t>(tile.vertices[i].z),
              std::bit_cast<uint32_t>(points[i].z));
  }
  for (size_t i = 0; i < faces.size(); ++i)
    for (int k = 0; k < 3; ++k)
      EXPECT_EQ(tile.triangles[i][k], faces[i][k]);
  EXPECT_NO_THROW(validate(o, source, tiles));
}
INSTANTIATE_TEST_SUITE_P(Original,
                         TiledHeightmapLegacy,
                         testing::Combine(testing::Values("plane",
                                                          "hill",
                                                          "ridge",
                                                          "saddle",
                                                          "noise",
                                                          "seam_spike"),
                                          testing::Range(0, 3)));

TEST(TiledHeightmap, BorderFeaturesAndVerticalResidual)
{
  for (auto name : {"edge_spike", "step"})
    for (int cells : {2, 7, 16})
    {
      SCOPED_TRACE(std::string(name) + "_" + std::to_string(cells));
      Options o{37, 29, cells, .005f, 3};
      auto    s = terrain(name, o.width, o.height, cells);
      EXPECT_NO_THROW(validate(o, s, collect(o, s)));
    }
  Options o{5, 3, 2, .095f, 1};
  Sample  s = [](int x, int) { return x == 0 ? 0.f : x == 1 ? .6f : 1.f; };
  auto    meshes = collect(o, s);
  bool    retained = false;
  for (const auto &t : meshes)
    for (const auto &v : t.vertices)
      if (v.x == 1 && v.y == 0) retained = true;
  EXPECT_TRUE(retained);
  EXPECT_NO_THROW(validate(o, s, meshes));
}

TEST(TiledHeightmap, WorkersPreserveGeometryAndSerializeDelivery)
{
  Options o{37, 29, 8, .005f, 1};
  auto    s = terrain("hill", o.width, o.height, 8);
  auto    expected = fingerprint(collect(o, s));
  for (unsigned workers : {2u, 4u})
  {
    o.workers = workers;
    std::atomic<int> active = 0;
    Mesh             m;
    triangulate_tiled(o,
                      s,
                      [&](const TileMesh &t)
                      {
                        EXPECT_EQ(active.fetch_add(1), 0);
                        m.push_back(t);
                        EXPECT_EQ(active.fetch_sub(1), 1);
                      });
    std::sort(m.begin(),
              m.end(),
              [](const auto &a, const auto &b)
              { return a.tile_index < b.tile_index; });
    EXPECT_EQ(fingerprint(m), expected);
    EXPECT_NO_THROW(validate(o, s, m));
  }
}

TEST(TiledHeightmap, SequentialDeliveryIsRowMajorOnCallingThread)
{
  const auto caller = std::this_thread::get_id();
  size_t     index = 0;
  triangulate_tiled(
      {29, 23, 8, .005f, 1},
      [](int, int) { return 0.f; },
      [&](const auto &t)
      {
        EXPECT_EQ(std::this_thread::get_id(), caller);
        EXPECT_EQ(t.tile_index, index++);
      });
  EXPECT_EQ(index, 12u);
}

TEST(TiledHeightmap, RejectsInvalidOptionsBeforeReading)
{
  const Options good{17, 17, 8, .005f, 1};
  int           reads = 0;
  const Sample  sample = [&](int, int)
  {
    ++reads;
    return 0.f;
  };
  for (int i = 0; i < 11; ++i)
  {
    SCOPED_TRACE(i);
    auto o = good;
    switch (i)
    {
    case 0: o.width = 0; break;
    case 1: o.width = 1; break;
    case 2: o.height = 1; break;
    case 3: o.tile_cells = 0; break;
    case 4: o.tile_cells = -1; break;
    case 5: o.tile_cells = 4097; break;
    case 6: o.workers = 257; break;
    case 7: o.workers = 0; break;
    case 8: o.epsilon = -1; break;
    case 9: o.epsilon = std::numeric_limits<float>::quiet_NaN(); break;
    case 10: o.epsilon = std::numeric_limits<float>::infinity(); break;
    }
    EXPECT_THROW(triangulate_tiled(o, sample, [](const auto &) {}),
                 std::invalid_argument);
  }
  EXPECT_EQ(reads, 0);
  EXPECT_THROW(triangulate_tiled(good, Sample{}, [](const auto &) {}),
               std::invalid_argument);
  EXPECT_THROW(triangulate_tiled(good, sample, Sink{}), std::invalid_argument);
}

TEST(TiledHeightmap, RejectsNonfiniteAndUnnormalizedSamples)
{
  for (unsigned workers : {1u, 3u})
    for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      -1.0001f,
                      1.0001f,
                      1e6f})
    {
      const Options o{17, 17, 8, .005f, workers};
      EXPECT_THROW(triangulate_tiled(
                       o,
                       [=](int x, int y)
                       { return x == 9 && y == 9 ? bad : 0.f; },
                       [](const auto &) {}),
                   std::invalid_argument);
    }
}

TEST(TiledHeightmap, NormalizedEndpointsAndZeroTolerance)
{
  for (auto kind : {"hill", "step"})
  {
    Options o{29, 23, 8, .005f, 3};
    auto    base = terrain(kind, o.width, o.height, 8);
    Sample  s = [=](int x, int y) { return 2 * base(x, y) - 1.f; };
    EXPECT_NO_THROW(validate(o, s, collect(o, s)));
  }
  Options o{17, 17, 8, 0.f, 1};
  auto    s = terrain("plane", 17, 17, 8);
  EXPECT_NO_THROW(validate(o, s, collect(o, s)));
}

TEST(TiledHeightmap, PropagatesExceptionsAndJoinsWorkers)
{
  for (unsigned workers : {1u, 3u})
  {
    Options o{17, 17, 8, .005f, workers};
    try
    {
      triangulate_tiled(
          o,
          [](int x, int y) -> float
          {
            if (x == 9 && y == 9) throw std::runtime_error("source sentinel");
            return 0;
          },
          [](const auto &) {});
      FAIL();
    }
    catch (const std::runtime_error &e)
    {
      EXPECT_STREQ(e.what(), "source sentinel");
    }
    std::atomic<int> callbacks = 0;
    try
    {
      triangulate_tiled(
          o,
          [](int, int) { return 0.f; },
          [&](const auto &)
          {
            ++callbacks;
            throw std::runtime_error("sink sentinel");
          });
      FAIL();
    }
    catch (const std::runtime_error &e)
    {
      EXPECT_STREQ(e.what(), "sink sentinel");
    }
    EXPECT_EQ(callbacks, 1);
  }
}

TEST(TiledHeightmap, LargerTileReconstruction)
{
  for (auto kind : {"hill", "noise"})
  {
    Options o{257, 193, 128, .0005f, 4};
    auto    s = terrain(kind, o.width, o.height, 128);
    EXPECT_NO_THROW(validate(o, s, collect(o, s)));
  }
}

TEST(TiledHeightmap, ArrayAndVirtualArrayMatchSampler)
{
  const Options o{73, 49, 16, .0005f, 3};
  const auto    sample = terrain("hill", o.width, o.height, 16);
  hmap::Array   source(glm::ivec2{o.width, o.height});
  for (int y = 0; y < o.height; ++y)
    for (int x = 0; x < o.width; ++x)
      source(x, y) = sample(x, y);
  auto expected = fingerprint(collect(o, sample));
  auto check = [&](const auto &input)
  {
    Mesh m;
    hmap::triangulate_tiled(input,
                            [&](const auto &t) { m.push_back(t); },
                            {o.tile_cells, o.epsilon, o.workers});
    std::sort(m.begin(),
              m.end(),
              [](const auto &a, const auto &b)
              { return a.tile_index < b.tile_index; });
    EXPECT_EQ(fingerprint(m), expected);
    EXPECT_NO_THROW(validate(o, sample, m));
  };
  check(source);
  for (auto mode : {hmap::VA_RAM, hmap::VA_DISK_LRU_STREAM})
    for (int halo : {0, 2})
    {
      SCOPED_TRACE(std::to_string(mode) + " halo=" + std::to_string(halo));
      hmap::VirtualArray      va(source.shape, {11, 7}, halo, mode);
      const hmap::ComputeMode cm{hmap::VA_SEQUENTIAL, true, 1};
      va.from_array(source, cm);
      va.trim_storage();
      check(va);
      va.trim_storage();
      if (mode == hmap::VA_DISK_LRU_STREAM)
      {
        EXPECT_EQ(va.live_tile_count(), 0u);
      }
      auto after = va.to_array(cm);
      EXPECT_EQ(after.get_vector(), source.get_vector());
    }
}

TEST(TiledHeightmap, VirtualArrayReleasesPinsOnFailure)
{
  hmap::Array        source({33, 29}, .5f);
  hmap::VirtualArray va(source.shape, {8, 8}, 2, hmap::VA_DISK_LRU_STREAM);
  va.from_array(source, {hmap::VA_SEQUENTIAL, true, 1});
  EXPECT_THROW(
      hmap::triangulate_tiled(va,
                              [](const auto &)
                              { throw std::runtime_error("sink failure"); },
                              {8, .005f, 3}),
      std::runtime_error);
  va.trim_storage();
  EXPECT_EQ(va.live_tile_count(), 0u);
  va.set(9, 9, std::numeric_limits<float>::quiet_NaN());
  EXPECT_THROW(hmap::triangulate_tiled(va, [](const auto &) {}, {8, .005f, 3}),
               std::invalid_argument);
  va.trim_storage();
  EXPECT_EQ(va.live_tile_count(), 0u);
}

class TrackingStorage : public hmap::TileStorage
{
  std::unique_ptr<hmap::TileStorage> inner;
  hmap::Array                        missing;

public:
  std::atomic<unsigned> pins{0}, peak{0};
  bool                  invalid_tile = false;
  explicit TrackingStorage(std::unique_ptr<hmap::TileStorage> storage)
      : inner(std::move(storage))
  {
  }
  std::unique_ptr<hmap::TileStorage> clone() const override
  {
    return std::make_unique<TrackingStorage>(inner->clone());
  }
  std::unique_ptr<hmap::TileStorage> clone_empty() const override
  {
    return std::make_unique<TrackingStorage>(inner->clone_empty());
  }
  hmap::Array &get_tile(const hmap::UvTile &region) override
  {
    auto          &tile = inner->get_tile(region);
    const unsigned count = ++pins;
    auto           previous = peak.load();
    while (previous < count && !peak.compare_exchange_weak(previous, count))
    {
    }
    return invalid_tile ? missing : tile;
  }
  const hmap::Array &get_tile_readonly(const hmap::UvTile &region) override
  {
    const auto    &tile = inner->get_tile_readonly(region);
    const unsigned count = ++pins;
    auto           previous = peak.load();
    while (previous < count && !peak.compare_exchange_weak(previous, count))
    {
    }
    return invalid_tile ? missing : tile;
  }
  void put_tile(const hmap::UvTile &region, hmap::Array &&tile) override
  {
    inner->put_tile(region, std::move(tile));
  }
  void release_tile(const hmap::UvTile &region) override
  {
    inner->release_tile(region);
    --pins;
  }
  std::string info_string() const override
  {
    return inner->info_string();
  }
  size_t live_tile_count() const override
  {
    return inner->live_tile_count();
  }
  size_t live_memory_bytes() const override
  {
    return inner->live_memory_bytes();
  }
  size_t max_live_tiles() const override
  {
    return inner->max_live_tiles();
  }
  void trim() override
  {
    inner->trim();
  }
};

TEST(TiledHeightmap, BoundsStoragePinsAndReleasesFailedCopies)
{
  hmap::Array        source(glm::ivec2{73, 49}, .5f);
  hmap::VirtualArray va(source.shape, {7, 5}, 2, hmap::VA_DISK_LRU_STREAM);
  va.from_array(source, {hmap::VA_SEQUENTIAL, true, 1});
  auto  storage = std::make_unique<TrackingStorage>(std::move(va.storage));
  auto *tracking = storage.get();
  va.storage = std::move(storage);
  for (unsigned workers : {1u, 4u})
  {
    tracking->peak = 0;
    hmap::triangulate_tiled(va, [](const auto &) {}, {16, .0005f, workers});
    EXPECT_EQ(tracking->pins, 0u);
    EXPECT_GT(tracking->peak, 0u);
    EXPECT_LE(tracking->peak, workers);
  }
  tracking->invalid_tile = true;
  EXPECT_THROW(
      hmap::triangulate_tiled(va, [](const auto &) {}, {16, .0005f, 4}),
      std::runtime_error);
  EXPECT_EQ(tracking->pins, 0u);
  va.trim_storage();
  EXPECT_EQ(va.live_tile_count(), 0u);
}

TEST(TiledHeightmap, StreamsHugeDomainWithoutAnImageSizedRegistry)
{
  // Stop after the first tile. Even tile metadata must not be allocated for
  // the full domain, and sample IDs must not be truncated to 32 bits.
  const int extent = std::numeric_limits<int>::max();
  unsigned  reads = 0, deliveries = 0;
  EXPECT_THROW(hmap::triangulate_tiled(
                   {extent, extent},
                   [&](int, int)
                   {
                     ++reads;
                     return .5f;
                   },
                   [&](const auto &tile)
                   {
                     ++deliveries;
                     EXPECT_EQ(tile.tile_index, 0u);
                     EXPECT_EQ(reads, 129u * 129u);
                     EXPECT_GT(tile.vertices.back().id,
                               std::numeric_limits<uint32_t>::max());
                     throw std::runtime_error("stop after first tile");
                   }),
               std::runtime_error);
  EXPECT_EQ(deliveries, 1u);
  EXPECT_EQ(reads, 129u * 129u);
}

TEST(TiledHeightmap, RejectsInvalidArrayStorage)
{
  hmap::Array array(glm::ivec2{3, 3});
  array.vector.clear();
  EXPECT_THROW(hmap::triangulate_tiled(array, [](const auto &) {}),
               std::invalid_argument);
  hmap::VirtualArray empty;
  EXPECT_THROW(hmap::triangulate_tiled(empty, [](const auto &) {}),
               std::invalid_argument);
}
} // namespace
