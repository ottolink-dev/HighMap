#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/export/asset.hpp"

#include <bit>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace
{
constexpr float elevation_scale = 0.375f;
constexpr float meshing_error = 0.0005f;
// Allow float32 position serialization and barycentric interpolation roundoff.
constexpr double roundoff = 2e-6;

// Read the serialized buffers directly: importing through another mesh library
// could change coordinates, UV conventions, or topology before we check them.
hmap::HeightmapMesh read_glb(const std::filesystem::path &path)
{
  std::ifstream              file(path, std::ios::binary);
  std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(file), {}};
  auto                       uint_at = [&](size_t offset, size_t size)
  {
    uint32_t value = 0;
    for (size_t b = 0; b < size; ++b)
      value |= uint32_t(bytes.at(offset + b)) << (8 * b);
    return value;
  };
  if (uint_at(0, 4) != 0x46546c67 || uint_at(4, 4) != 2 ||
      uint_at(8, 4) != bytes.size())
    throw std::runtime_error("Invalid GLB header");

  nlohmann::json doc;
  size_t         binary = 0;
  for (size_t pos = 12; pos < bytes.size();)
  {
    const size_t length = uint_at(pos, 4);
    const auto   type = uint_at(pos + 4, 4);
    pos += 8;
    if (pos + length > bytes.size())
      throw std::runtime_error("Invalid GLB chunk");
    if (type == 0x4e4f534a)
      doc = nlohmann::json::parse(bytes.begin() + pos,
                                  bytes.begin() + pos + length);
    if (type == 0x004e4942) binary = pos;
    pos += length;
  }
  if (!binary) throw std::runtime_error("Missing GLB binary buffer");

  const auto &primitive = doc.at("meshes").at(0).at("primitives").at(0);
  auto        read_accessor = [&](size_t id, int components, auto &values)
  {
    const auto &accessor = doc.at("accessors").at(id);
    const auto &view = doc.at("bufferViews")
                           .at(accessor.at("bufferView").get<size_t>());
    const int type = accessor.at("componentType");
    if (type != 5121 && type != 5123 && type != 5125 && type != 5126)
      throw std::runtime_error("Unsupported GLB component type");
    const size_t size = type == 5121 ? 1 : type == 5123 ? 2 : 4;
    const size_t start = binary + view.value("byteOffset", size_t(0)) +
                         accessor.value("byteOffset", size_t(0));
    const size_t stride = view.value("byteStride", components * size);
    for (size_t i = 0; i < accessor.at("count").get<size_t>(); ++i)
      for (int c = 0; c < components; ++c)
      {
        const auto bits = uint_at(start + i * stride + c * size, size);
        if (type == 5126)
          values.push_back(std::bit_cast<float>(bits));
        else
          values.push_back(bits);
      }
  };

  hmap::HeightmapMesh mesh;
  read_accessor(primitive.at("attributes").at("POSITION"), 3, mesh.vertices);
  read_accessor(primitive.at("attributes").at("TEXCOORD_0"), 2, mesh.uvs);
  read_accessor(primitive.at("indices"), 1, mesh.indices);
  return mesh;
}

void check_mesh(const hmap::HeightmapMesh &mesh,
                const hmap::Array         &source,
                bool                       fit_boundaries,
                double                     height_tolerance,
                bool                       gltf_uvs)
{
  const int    width = source.shape.x, height = source.shape.y;
  const double dx = fit_boundaries ? width - 1 : width;
  const double dy = fit_boundaries ? height - 1 : height;
  const double ymax = (height - 1) / dy;
  ASSERT_FALSE(mesh.vertices.empty());
  ASSERT_EQ(mesh.vertices.size() % 3, 0u);
  ASSERT_EQ(mesh.uvs.size(), mesh.vertices.size() / 3 * 2);
  ASSERT_FALSE(mesh.indices.empty());
  ASSERT_EQ(mesh.indices.size() % 3, 0u);

  for (size_t k = 0; k < mesh.vertices.size() / 3; ++k)
  {
    ASSERT_TRUE(std::isfinite(mesh.vertices[3 * k + 1]));
    const double x = mesh.vertices[3 * k];
    const double z = mesh.vertices[3 * k + 2];
    // glTF flips V relative to the in-memory Assimp texture coordinates.
    const double v = ymax - x;
    ASSERT_NEAR(mesh.uvs[2 * k], z, roundoff);
    ASSERT_NEAR(mesh.uvs[2 * k + 1], gltf_uvs ? 1.0 - v : v, roundoff);
  }

  // Corners must survive exactly, even when simplification is permitted.
  for (int j : {0, height - 1})
    for (int i : {0, width - 1})
    {
      bool found = false;
      for (size_t k = 0; k < mesh.vertices.size() / 3; ++k)
        if (std::abs(mesh.vertices[3 * k] - (height - 1 - j) / dy) < roundoff &&
            std::abs(mesh.vertices[3 * k + 2] - i / dx) < roundoff)
        {
          ASSERT_NEAR(mesh.vertices[3 * k + 1] / elevation_scale,
                      source(i, j),
                      roundoff);
          found = true;
        }
      ASSERT_TRUE(found) << "Missing source corner " << i << ", " << j;
    }

  // Rasterize actual exported triangles onto source-grid positions. No vertex
  // snapping: barycentric weights use the serialized float32 coordinates.
  std::vector<bool> covered(source.size(), false);
  double            max_error = 0.0;
  for (size_t face = 0; face < mesh.indices.size(); face += 3)
  {
    double x[3], y[3], h[3];
    for (int c = 0; c < 3; ++c)
    {
      const size_t k = mesh.indices[face + c];
      ASSERT_LT(k, mesh.vertices.size() / 3);
      x[c] = mesh.vertices[3 * k + 2] * dx;
      y[c] = (ymax - mesh.vertices[3 * k]) * dy;
      h[c] = mesh.vertices[3 * k + 1] / elevation_scale;
    }
    const double det = (y[1] - y[2]) * (x[0] - x[2]) +
                       (x[2] - x[1]) * (y[0] - y[2]);
    ASSERT_LT(det, 0.0) << "Degenerate or downward-facing triangle";
    const int xmin = std::max(0, int(std::floor(std::min({x[0], x[1], x[2]}))));
    const int xmax = std::min(width - 1,
                              int(std::ceil(std::max({x[0], x[1], x[2]}))));
    const int ymin = std::max(0, int(std::floor(std::min({y[0], y[1], y[2]}))));
    const int ymax_grid = std::min(
        height - 1,
        int(std::ceil(std::max({y[0], y[1], y[2]}))));
    for (int j = ymin; j <= ymax_grid; ++j)
      for (int i = xmin; i <= xmax; ++i)
      {
        const double a = ((y[1] - y[2]) * (i - x[2]) +
                          (x[2] - x[1]) * (j - y[2])) /
                         det;
        const double b = ((y[2] - y[0]) * (i - x[2]) +
                          (x[0] - x[2]) * (j - y[2])) /
                         det;
        const double c = 1.0 - a - b;
        // Permit float32 edge-coordinate error at shared triangle boundaries.
        if (std::min({a, b, c}) < -1e-5) continue;
        covered[j * width + i] = true;
        max_error = std::max(
            max_error,
            std::abs(a * h[0] + b * h[1] + c * h[2] - source(i, j)));
      }
  }
  EXPECT_TRUE(
      std::all_of(covered.begin(), covered.end(), [](bool v) { return v; }));
  EXPECT_LE(max_error, height_tolerance);
}

using Parameters = std::tuple<int, bool, bool>;
class ExportAssetGeometry : public testing::TestWithParam<Parameters>
{
};

TEST_P(ExportAssetGeometry, PreservesHeightsOrientationAndUVs)
{
  const auto [shape_index, fit_boundaries, curved] = GetParam();
  const glm::ivec2 shapes[] = {{73, 49}, {49, 73}, {49, 49}};
  hmap::Array      source(shapes[shape_index]);
  for (int j = 0; j < source.shape.y; ++j)
    for (int i = 0; i < source.shape.x; ++i)
    {
      const double u = double(i) / (source.shape.x - 1);
      const double v = double(j) / (source.shape.y - 1);
      source(i, j) = 0.1 + 0.3 * u + 0.5 * v +
                     (curved ? 0.07 * std::sin(9 * u + 2 * v) * std::cos(5 * v)
                             : 0.0);
    }

  for (auto type : {hmap::TRI, hmap::TRI_OPTIMIZED})
  {
    SCOPED_TRACE(type == hmap::TRI ? "regular" : "optimized");
    const auto path = std::filesystem::temp_directory_path() /
                      ("highmap_export_geometry_" +
                       std::to_string(shape_index) + "_" +
                       std::to_string(fit_boundaries) + "_" +
                       std::to_string(curved) + "_" + std::to_string(type));
    ASSERT_TRUE(hmap::export_asset(path.string(),
                                   source,
                                   type,
                                   hmap::GLB2,
                                   elevation_scale,
                                   "",
                                   "",
                                   meshing_error,
                                   fit_boundaries));
    const auto mesh = read_glb(path.string() + ".glb");
    std::filesystem::remove(path.string() + ".glb");
    const double tolerance = (type == hmap::TRI_OPTIMIZED && curved
                                  ? meshing_error
                                  : 0.0) +
                             roundoff;
    check_mesh(mesh, source, fit_boundaries, tolerance, true);
  }

  // The shared builder also serves callers requesting centered or Z-up meshes.
  for (bool z_up : {false, true})
    for (bool centered : {false, true})
    {
      auto mesh = hmap::build_mesh(source,
                                   hmap::TRI_OPTIMIZED,
                                   elevation_scale,
                                   meshing_error,
                                   fit_boundaries,
                                   z_up,
                                   centered);
      for (size_t k = 0; k < mesh.vertices.size(); k += 3)
      {
        if (z_up)
        {
          const float x = mesh.vertices[k], y = mesh.vertices[k + 1],
                      z = mesh.vertices[k + 2];
          mesh.vertices[k] = -y;
          mesh.vertices[k + 1] = z;
          mesh.vertices[k + 2] = x;
        }
        if (centered)
        {
          mesh.vertices[k] += 0.5f;
          mesh.vertices[k + 2] += 0.5f;
        }
      }
      check_mesh(mesh,
                 source,
                 fit_boundaries,
                 (curved ? meshing_error : 0.0) + roundoff,
                 false);
    }
}

INSTANTIATE_TEST_SUITE_P(RectangularAndSquare,
                         ExportAssetGeometry,
                         testing::Combine(testing::Values(0, 1, 2),
                                          testing::Bool(),
                                          testing::Bool()));
} // namespace
