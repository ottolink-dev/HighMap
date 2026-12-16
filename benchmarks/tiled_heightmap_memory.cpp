#include <sys/resource.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "highmap/geometry/tiled_heightmap.hpp"

#include <bit>
#include <unordered_map>

namespace
{
struct Options
{
  int      width, height, tile_cells;
  float    epsilon;
  unsigned workers;
};
std::uint64_t mix(std::uint64_t x)
{
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
long rusage_peak()
{
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
  return r.ru_maxrss;
}
long status_memory(const std::string &field)
{
  std::ifstream f("/proc/self/status");
  std::string   key;
  while (f >> key)
  {
    if (key == field)
    {
      long n;
      f >> n;
      return n;
    }
    std::string rest;
    std::getline(f, rest);
  }
  return -1;
}
long rss_peak()
{
  return status_memory("VmHWM:");
}
long current_rss()
{
  return status_memory("VmRSS:");
}
struct Stats
{
  std::uint64_t tiles = 0, emitted_vertices = 0, unique_vertices = 0,
                triangles = 0;
  std::uint64_t vertex_sum = 0, triangle_sum = 0, triangle_xor = 0;
  float         reported_error = 0;
};
} // namespace

int main(int argc, char **argv)
try
{
  if (argc != 8)
    throw std::invalid_argument("usage: mesh_bench MODE TERRAIN WIDTH HEIGHT "
                                "TILE_CELLS EPSILON WORKERS");
  const std::string mode = argv[1], terrain = argv[2];
  if (mode != "gather" && mode != "stream")
    throw std::invalid_argument("unknown mode");
  if (terrain != "hill" && terrain != "ridge" && terrain != "noise")
    throw std::invalid_argument("unknown terrain");
  Options                    o{std::stoi(argv[3]),
            std::stoi(argv[4]),
            std::stoi(argv[5]),
            std::stof(argv[6]),
            static_cast<unsigned>(std::stoul(argv[7]))};
  std::atomic<std::uint64_t> reads = 0;
  hmap::HeightmapSample      source = [&](int x, int y)
  {
    reads.fetch_add(1, std::memory_order_relaxed);
    const double u = double(x) / (o.width - 1), v = double(y) / (o.height - 1);
    if (terrain == "hill")
      return float(.9 *
                   std::exp(-12 * ((u - .5) * (u - .5) + (v - .5) * (v - .5))));
    if (terrain == "ridge")
      return float(.8 * std::max(0., 1. - 4. * std::abs(u - .5)));
    return float(
        double(mix(std::uint64_t(y) * std::uint64_t(o.width) + x + 599) >> 40) /
        16777215.);
  };
  Stats                                            s;
  std::vector<hmap::TiledMeshVertex>               gathered_vertices;
  std::vector<std::array<std::uint64_t, 3>>        gathered_faces;
  std::unordered_map<std::uint64_t, std::uint64_t> remap;
  auto consume = [&](const hmap::HeightmapTileMesh &t)
  {
    ++s.tiles;
    s.emitted_vertices += t.vertices.size();
    s.triangles += t.triangles.size();
    s.reported_error = std::max(s.reported_error, t.reported_error);
    for (const auto &v : t.vertices)
    {
      // Canonical ownership: a shared edge belongs to the tile to its
      // left/above.
      if ((t.x0 == 0 || v.x != t.x0) && (t.y0 == 0 || v.y != t.y0))
      {
        ++s.unique_vertices;
        s.vertex_sum += mix(
            v.id ^ (std::uint64_t(std::bit_cast<std::uint32_t>(v.z)) << 32));
      }
      if (mode == "gather")
      {
        auto [it, inserted] = remap.emplace(v.id, gathered_vertices.size());
        if (inserted) gathered_vertices.push_back(v);
      }
    }
    for (const auto &f : t.triangles)
    {
      std::array<std::uint64_t, 3> ids{t.vertices[f[0]].id,
                                       t.vertices[f[1]].id,
                                       t.vertices[f[2]].id};
      if (mode == "gather")
        gathered_faces.push_back(
            {remap.at(ids[0]), remap.at(ids[1]), remap.at(ids[2])});
      std::sort(ids.begin(), ids.end());
      auto h = mix(ids[0]) ^ std::rotl(mix(ids[1]), 21) ^
               std::rotl(mix(ids[2]), 42);
      s.triangle_sum += h;
      s.triangle_xor ^= h;
    }
  };
  const long before_peak = rss_peak(), before_rss = current_rss();
  auto       start = std::chrono::steady_clock::now();
  hmap::triangulate_tiled({o.width, o.height},
                          source,
                          consume,
                          {o.tile_cells, o.epsilon, o.workers});
  const double seconds = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  if (mode == "gather" && gathered_vertices.size() != s.unique_vertices)
    throw std::runtime_error(
        "ownership count differs from gathered unique count");
  std::cout << std::setprecision(12) << "{\"mode\":\"" << mode
            << "\",\"terrain\":\"" << terrain << "\",\"width\":" << o.width
            << ",\"height\":" << o.height << ",\"tile_cells\":" << o.tile_cells
            << ",\"epsilon\":" << o.epsilon << ",\"workers\":" << o.workers
            << ",\"tiles\":" << s.tiles
            << ",\"emitted_vertices\":" << s.emitted_vertices
            << ",\"unique_vertices\":" << s.unique_vertices
            << ",\"triangles\":" << s.triangles << ",\"regular_triangles\":"
            << 2ULL * (o.width - 1) * (o.height - 1)
            << ",\"vertex_checksum\":\"" << s.vertex_sum
            << "\",\"triangle_checksum_sum\":\"" << s.triangle_sum
            << "\",\"triangle_checksum_xor\":\"" << s.triangle_xor
            << "\",\"reported_max_error\":" << s.reported_error
            << ",\"source_reads\":" << reads.load()
            << ",\"elapsed_seconds\":" << seconds
            << ",\"rss_peak_kib\":" << rss_peak()
            << ",\"pre_run_peak_kib\":" << before_peak
            << ",\"pre_run_rss_kib\":" << before_rss
            << ",\"raw_getrusage_peak_kib\":" << rusage_peak()
            << ",\"post_run_rss_kib\":" << current_rss()
            << ",\"gathered_vertex_capacity\":" << gathered_vertices.capacity()
            << ",\"gathered_triangle_capacity\":" << gathered_faces.capacity()
            << "}\n";
  return 0;
}
catch (const std::exception &e)
{
  std::cerr << e.what() << '\n';
  return 1;
}
