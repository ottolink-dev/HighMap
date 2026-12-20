#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <list>
#include <stdexcept>
#include <system_error>
#include <vector>

#include "highmap/export/stream_asset.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

#include "streaming/tiled_mesh.hpp"
#include "streaming/workspace.hpp"

#include <bit>
#include <nlohmann/json.hpp>

namespace hmap
{
namespace
{
using namespace streaming_detail;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
// Public epsilon is checked against final serialized positions, with a small
// explicit allowance for float height quantization. It is not merely an hmm
// stop threshold.
constexpr double height_roundoff = 2e-6;
struct SurfacePoint
{
  double x, y, z;
};
float outward_extent(double extent)
{
  float f = static_cast<float>(extent);
  if (double(f) < extent)
    f = std::nextafter(f, std::numeric_limits<float>::infinity());
  return f;
}
std::array<float, 3> position(const Vertex &v,
                              int           width,
                              int           height,
                              double        xmax,
                              double        ymax,
                              float         scale)
{
  // Compute each coordinate once in double. In particular, do not subtract two
  // rounded floats at the decreasing axis. Round outer edges outward so the
  // mathematical source domain is contained even with fit_boundaries=false.
  return {v.y == 0 ? outward_extent(ymax)
                   : float(ymax * double(height - 1 - v.y) / (height - 1)),
          float(double(scale) * v.z),
          v.x == width - 1 ? outward_extent(xmax)
                           : float(xmax * double(v.x) / (width - 1))};
}
constexpr std::uint64_t max_glb = std::numeric_limits<std::uint32_t>::max();
long                    peak_rss()
{
  std::ifstream f("/proc/self/status");
  std::string   key, rest;
  while (f >> key)
  {
    if (key == "VmHWM:")
    {
      long n;
      f >> n;
      return n;
    }
    std::getline(f, rest);
  }
  return -1;
}
double seconds(Clock::time_point start)
{
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::ofstream open_output(const fs::path &path)
{
  std::ofstream result;
  result.exceptions(std::ios::badbit | std::ios::failbit);
  result.open(path, std::ios::binary | std::ios::trunc);
  return result;
}
void u32(std::ostream &out, std::uint32_t value)
{
  const char data[4] = {char(value & 255u),
                        char((value >> 8) & 255u),
                        char((value >> 16) & 255u),
                        char(value >> 24)};
  out.write(data, 4);
}
void f32(std::ostream &out, float value)
{
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  if (!std::isfinite(value))
    throw std::overflow_error("nonfinite output coordinate");
  u32(out, std::bit_cast<std::uint32_t>(value));
}
// Only one source cache exists: triangulate_tiled uses a single worker and
// calls this reader sequentially. Keep source pins bounded independently of
// image size.
class Reader
{
  struct Entry
  {
    hmap::UvTile       region;
    const hmap::Array *tile;
  };
  const hmap::VirtualArray &source;
  const StreamAssetOptions &options;
  StreamExportStats        &stats;
  std::list<Entry>          entries;

public:
  Reader(const hmap::VirtualArray &s,
         const StreamAssetOptions &o,
         StreamExportStats        &st)
      : source(s), options(o), stats(st)
  {
  }
  ~Reader()
  {
    try
    {
      close();
    }
    catch (...)
    {
    }
  }
  void close()
  {
    std::exception_ptr error;
    while (!entries.empty())
    {
      try
      {
        source.storage->release_tile(entries.back().region);
      }
      catch (...)
      {
        if (!error) error = std::current_exception();
      }
      entries.pop_back();
    }
    if (error) std::rethrow_exception(error);
  }
  float operator()(int x, int y)
  {
    if (options.flip_x) x = source.shape.x - 1 - x;
    if (options.flip_y) y = source.shape.y - 1 - y;
    if (x < 0 || y < 0 || x >= source.shape.x || y >= source.shape.y)
      throw std::out_of_range("source sample index");
    const int tx = x / source.tile_shape.x, ty = y / source.tile_shape.y;
    auto      it = std::find_if(
        entries.begin(),
        entries.end(),
        [&](const Entry &e)
        { return e.region.key.tx == tx && e.region.key.ty == ty; });
    if (it == entries.end())
    {
      if (entries.size() >= options.source_cache_tiles_per_worker)
      {
        source.storage->release_tile(entries.back().region);
        entries.pop_back();
      }
      auto        region = source.tile_region_from_tile_coords(tx, ty);
      const auto &tile = source.storage->get_tile_readonly(region);
      try
      {
        entries.push_front({region, &tile});
      }
      catch (...)
      {
        source.storage->release_tile(region);
        throw;
      }
      ++stats.source_tile_acquisitions;
      stats.peak_pinned_source_tiles = std::max(stats.peak_pinned_source_tiles,
                                                entries.size());
      stats.peak_source_storage_bytes = std::max(
          stats.peak_source_storage_bytes,
          source.live_memory_bytes());
      it = entries.begin();
    }
    else if (it != entries.begin())
    {
      entries.splice(entries.begin(), entries, it);
      it = entries.begin();
    }
    const auto local = source.local_indices(it->region, x, y);
    if (local.x < 0 || local.y < 0 || local.x >= it->tile->shape.x ||
        local.y >= it->tile->shape.y)
      throw std::runtime_error(
          "VirtualArray region does not cover requested sample");
    ++stats.source_reads;
    return (*it->tile)(local);
  }
};
std::string texture_uri(const std::string &filename, const fs::path &output)
{
  const auto relative = fs::absolute(filename)
                            .lexically_normal()
                            .lexically_relative(output.parent_path());
  if (relative.empty() || relative.is_absolute())
    throw std::invalid_argument(
        "texture cannot be expressed as a relative path");
  std::string    uri;
  constexpr char hex[] = "0123456789ABCDEF";
  for (unsigned char c : relative.generic_string())
  {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' ||
        c == '~' || c == '/')
      uri += char(c);
    else
    {
      uri += '%';
      uri += hex[c >> 4];
      uri += hex[c & 15];
    }
  }
  return uri;
}
void copy_spool(const fs::path    &path,
                std::ostream      &out,
                std::uint64_t      expected,
                std::vector<char> &buffer)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot reopen geometry spool");
  while (expected)
  {
    const auto count = static_cast<std::streamsize>(
        std::min<std::uint64_t>(expected, buffer.size()));
    in.read(buffer.data(), count);
    if (in.gcount() != count)
      throw std::runtime_error("short geometry spool read");
    out.write(buffer.data(), count);
    expected -= count;
  }
  if (in.peek() != std::char_traits<char>::eof())
    throw std::runtime_error("geometry spool length mismatch");
}
} // namespace

StreamExportStats export_asset_streamed(const hmap::VirtualArray &source,
                                        const fs::path           &output_glb,
                                        const StreamAssetOptions &options)
{
  if (!source.storage || source.shape.x < 2 || source.shape.y < 2 ||
      source.tile_shape.x < 1 || source.tile_shape.y < 1 || source.halo < 0)
    throw std::invalid_argument("initialized VirtualArray with dimensions >=2 "
                                "and positive tile shape required");
  if (options.workers != 1)
    throw std::invalid_argument(
        "streaming prototype requires exactly one meshing worker");
  if (!std::isfinite(options.elevation_scale) || options.elevation_scale < 0)
    throw std::invalid_argument(
        "elevation_scale must be finite and nonnegative");
  if (options.source_cache_tiles_per_worker < 1 ||
      options.source_cache_tiles_per_worker > 64)
    throw std::invalid_argument(
        "source cache tiles per worker must be in [1,64]");
  if (output_glb.empty() || output_glb.filename().empty())
    throw std::invalid_argument("output filename required");
  const fs::path output = fs::absolute(output_glb).lexically_normal();
  Workspace      workspace(output.parent_path());
  const fs::path positions = workspace.path / "positions.bin",
                 uvs = workspace.path / "uvs.bin",
                 indices = workspace.path / "indices.bin";
  StreamExportStats stats;
  const auto        start = Clock::now();
  const double xmax = options.fit_boundaries ? 1. : 1. - 1. / source.shape.x;
  const double ymax = options.fit_boundaries ? 1. : 1. - 1. / source.shape.y;
  std::array<float, 3> minimum{INFINITY, INFINITY, INFINITY},
      maximum{-INFINITY, -INFINITY, -INFINITY};
  {
    auto pos = open_output(positions), uv = open_output(uvs),
         idx = open_output(indices);
    // Sparse, disk-backed border index table. Interior vertices are never
    // entered. A zero slot means unseen; stored values are global index + 1.
    // This welds shared edges without a terrain-sized in-memory map.
    const auto border_path = workspace.path / "border-indices.bin";
    {
      auto file = open_output(border_path);
    }
    fs::resize_file(border_path,
                    std::uint64_t(source.shape.x) * source.shape.y * 4);
    std::fstream borders(border_path,
                         std::ios::binary | std::ios::in | std::ios::out);
    borders.exceptions(std::ios::badbit | std::ios::failbit);
    Reader                          reader(source, options, stats);
    const streaming_detail::Options mesh_options{source.shape.x,
                                                 source.shape.y,
                                                 options.tile_cells,
                                                 options.epsilon * 0.5f,
                                                 1};
    streaming_detail::triangulate_tiled(
        mesh_options,
        [&](int x, int y) { return reader(x, y); },
        [&](const streaming_detail::TileMesh &tile)
        {
          // Reserve UINT32_MAX, forbidden as a glTF index (primitive restart).
          if (tile.vertices.size() > max_glb - stats.vertices)
            throw std::overflow_error("glTF vertex index range exceeded");
          const auto nv = stats.vertices + tile.vertices.size(),
                     nt = stats.triangles + tile.triangles.size();
          // Bound before any per-tile serialization. This leaves the small
          // header check until JSON is known; all multiplications are checked
          // by division.
          if (nv > max_glb / 20 || nt > (max_glb - nv * 20) / 12)
            throw std::overflow_error("GLB exceeds 32-bit file-size limit");
          std::vector<std::uint32_t> remap;
          remap.reserve(tile.vertices.size());
          std::vector<SurfacePoint> points;
          points.reserve(tile.vertices.size());
          for (const auto &v : tile.vertices)
          {
            const float u = float(xmax * double(v.x) /
                                  double(source.shape.x - 1));
            const float t = float(ymax * double(v.y) /
                                  double(source.shape.y - 1));
            const auto  p = position(v,
                                    source.shape.x,
                                    source.shape.y,
                                    xmax,
                                    ymax,
                                    options.elevation_scale);
            points.push_back(
                {double(p[2]) / xmax * (source.shape.x - 1),
                 (ymax - double(p[0])) / ymax * (source.shape.y - 1),
                 options.elevation_scale == 0
                     ? 0.
                     : double(p[1]) / options.elevation_scale});
            std::uint32_t stored = 0;
            const bool    border = v.x == tile.x0 || v.x == tile.x1 ||
                                v.y == tile.y0 || v.y == tile.y1;
            const auto offset = std::streamoff(v.id * 4);
            if (border)
            {
              char bytes[4];
              borders.seekg(offset);
              borders.read(bytes, 4);
              for (unsigned k = 0; k < 4; ++k)
                stored |= std::uint32_t(static_cast<unsigned char>(bytes[k]))
                          << (8 * k);
            }
            if (stored)
            {
              remap.push_back(stored - 1);
            }
            else
            {
              remap.push_back(static_cast<std::uint32_t>(stats.vertices++));
              if (border)
              {
                borders.seekp(offset);
                u32(borders, static_cast<std::uint32_t>(stats.vertices));
              }
              for (unsigned k = 0; k < 3; ++k)
              {
                f32(pos, p[k]);
                minimum[k] = std::min(minimum[k], p[k]);
                maximum[k] = std::max(maximum[k], p[k]);
              }
              // Assimp flips aiMesh V to the glTF image origin when exporting.
              f32(uv, u);
              f32(uv, 1.f - t);
            }
          }
          // Rasterize only this tile's serialized triangles. Coverage storage
          // is bounded by tile dimensions, independent of the total terrain
          // area.
          const auto a = position(
              streaming_detail::Vertex{tile.x0, tile.y0, 0, 0},
              source.shape.x,
              source.shape.y,
              xmax,
              ymax,
              options.elevation_scale);
          const auto b = position(
              streaming_detail::Vertex{tile.x1, tile.y1, 0, 0},
              source.shape.x,
              source.shape.y,
              xmax,
              ymax,
              options.elevation_scale);
          const int lo_x = std::max(
              0,
              int(std::ceil(double(a[2]) / xmax * (source.shape.x - 1))));
          const int hi_x = std::min(
              source.shape.x - 1,
              int(std::floor(double(b[2]) / xmax * (source.shape.x - 1))));
          const int lo_y = std::max(0,
                                    int(std::ceil((ymax - double(a[0])) / ymax *
                                                  (source.shape.y - 1))));
          const int hi_y = std::min(
              source.shape.y - 1,
              int(std::floor((ymax - double(b[0])) / ymax *
                             (source.shape.y - 1))));
          const int                  span = hi_x - lo_x + 1;
          std::vector<unsigned char> covered(std::size_t(span) *
                                                 (hi_y - lo_y + 1),
                                             0);
          for (const auto &tri : tile.triangles)
          {
            const auto &a = points.at(tri[0]), &b = points.at(tri[1]),
                       &c = points.at(tri[2]);
            const double det = (b.y - c.y) * (a.x - c.x) +
                               (c.x - b.x) * (a.y - c.y);
            if (!std::isfinite(det) || det == 0)
              throw std::runtime_error("degenerate serialized triangle");
            const int x0 = std::max(lo_x,
                                    int(std::floor(std::min({a.x, b.x, c.x}))));
            const int x1 = std::min(hi_x,
                                    int(std::ceil(std::max({a.x, b.x, c.x}))));
            const int y0 = std::max(lo_y,
                                    int(std::floor(std::min({a.y, b.y, c.y}))));
            const int y1 = std::min(hi_y,
                                    int(std::ceil(std::max({a.y, b.y, c.y}))));
            for (int y = y0; y <= y1; ++y)
              for (int x = x0; x <= x1; ++x)
              {
                const double wa = ((b.y - c.y) * (x - c.x) +
                                   (c.x - b.x) * (y - c.y)) /
                                  det;
                const double wb = ((c.y - a.y) * (x - c.x) +
                                   (a.x - c.x) * (y - c.y)) /
                                  det,
                             wc = 1. - wa - wb;
                if (wa < -1e-10 || wb < -1e-10 || wc < -1e-10) continue;
                covered[std::size_t(y - lo_y) * span + x - lo_x] = 1;
                if (options.elevation_scale != 0)
                {
                  const double error = std::abs(wa * a.z + wb * b.z + wc * c.z -
                                                double(reader(x, y)));
                  stats.max_surface_error = std::max(stats.max_surface_error,
                                                     error);
                  if (error > double(options.epsilon) + height_roundoff)
                    throw std::runtime_error(
                        "serialized mesh exceeds requested height error at (" +
                        std::to_string(x) + "," + std::to_string(y) +
                        "): " + std::to_string(error) +
                        "; float coordinates cannot satisfy this export");
                }
              }
          }
          if (std::find(covered.begin(), covered.end(), 0) != covered.end())
            throw std::runtime_error(
                "serialized mesh leaves source samples uncovered");
          stats.samples_checked += covered.size();
          for (const auto &tri : tile.triangles)
            for (auto i : tri)
            {
              if (i >= tile.vertices.size())
                throw std::runtime_error("tile index out of bounds");
              u32(idx, remap[i]);
            }
          stats.triangles = nt;
          ++stats.tiles;
          stats.peak_tile_vertices = std::max(stats.peak_tile_vertices,
                                              tile.vertices.size());
          stats.peak_tile_triangles = std::max(stats.peak_tile_triangles,
                                               tile.triangles.size());
        });
    reader.close();
    pos.close();
    uv.close();
    idx.close();
  }
  stats.mesh_seconds = seconds(start);
  stats.mesh_peak_rss_kib = peak_rss();
  if (stats.vertices == 0 || stats.triangles == 0)
    throw std::runtime_error("empty triangulated mesh");
  const auto          write_start = Clock::now();
  const std::uint64_t pos_bytes = stats.vertices * 12,
                      uv_bytes = stats.vertices * 8,
                      idx_bytes = stats.triangles * 12;
  stats.spool_bytes = pos_bytes + uv_bytes + idx_bytes;
  Json doc = {
      {"asset",
       {{"version", "2.0"}, {"generator", "HighMap streaming export"}}},
      {"scene", 0},
      {"scenes", Json::array({{{"nodes", {0}}}})},
      {"nodes", Json::array({{{"mesh", 0}}})},
      {"buffers", Json::array({{{"byteLength", stats.spool_bytes}}})},
      {"bufferViews",
       Json::array({{{"buffer", 0},
                     {"byteOffset", 0},
                     {"byteLength", pos_bytes},
                     {"target", 34962}},
                    {{"buffer", 0},
                     {"byteOffset", pos_bytes},
                     {"byteLength", uv_bytes},
                     {"target", 34962}},
                    {{"buffer", 0},
                     {"byteOffset", pos_bytes + uv_bytes},
                     {"byteLength", idx_bytes},
                     {"target", 34963}}})},
      {"accessors",
       Json::array({{{"bufferView", 0},
                     {"componentType", 5126},
                     {"count", stats.vertices},
                     {"type", "VEC3"},
                     {"min", minimum},
                     {"max", maximum}},
                    {{"bufferView", 1},
                     {"componentType", 5126},
                     {"count", stats.vertices},
                     {"type", "VEC2"}},
                    {{"bufferView", 2},
                     {"componentType", 5125},
                     {"count", stats.triangles * 3},
                     {"type", "SCALAR"}}})},
      {"meshes",
       Json::array({{{"primitives",
                      Json::array({{{"attributes",
                                     {{"POSITION", 0}, {"TEXCOORD_0", 1}}},
                                    {"indices", 2},
                                    {"mode", 4},
                                    {"material", 0}}})}}})}};
  Json material = {{"pbrMetallicRoughness", {{"metallicFactor", 0.0}}}};
  auto add_texture = [&](const std::string &filename)
  {
    if (!doc.contains("images"))
    {
      doc["images"] = Json::array();
      doc["textures"] = Json::array();
    }
    const auto i = doc["images"].size();
    doc["images"].push_back({{"uri", texture_uri(filename, output)}});
    doc["textures"].push_back({{"source", i}});
    return Json{{"index", i}};
  };
  if (!options.texture_filename.empty())
    material["pbrMetallicRoughness"]["baseColorTexture"] = add_texture(
        options.texture_filename);
  if (!options.normal_filename.empty())
    material["normalTexture"] = add_texture(options.normal_filename);
  doc["materials"] = Json::array({material});
  std::string json = doc.dump();
  while (json.size() % 4)
    json += ' ';
  const std::uint64_t total = 12 + 8 + std::uint64_t(json.size()) + 8 +
                              stats.spool_bytes;
  if (total > max_glb || json.size() > max_glb)
    throw std::overflow_error("GLB exceeds 32-bit file-size limit");
  const auto final_path = workspace.path / "complete.glb";
  auto       out = open_output(final_path);
  u32(out, 0x46546c67);
  u32(out, 2);
  u32(out, static_cast<std::uint32_t>(total));
  u32(out, static_cast<std::uint32_t>(json.size()));
  u32(out, 0x4e4f534a);
  out.write(json.data(), json.size());
  u32(out, static_cast<std::uint32_t>(stats.spool_bytes));
  u32(out, 0x004e4942);
  std::vector<char> copy_buffer(stats.copy_buffer_bytes);
  copy_spool(positions, out, pos_bytes, copy_buffer);
  copy_spool(uvs, out, uv_bytes, copy_buffer);
  copy_spool(indices, out, idx_bytes, copy_buffer);
  out.close();
  if (fs::file_size(final_path) != total)
    throw std::runtime_error("GLB output length mismatch");
  // Finish potentially allocating diagnostics before publishing. Once rename
  // succeeds, returning the plain statistics cannot fail and contradict the
  // failure-preserves-destination contract.
  stats.output_bytes = total;
  stats.export_peak_rss_kib = peak_rss();
  streaming_detail::publish(final_path, output);
  stats.write_seconds = seconds(write_start);
  return stats;
}
} // namespace hmap
