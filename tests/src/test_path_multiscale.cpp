#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap.hpp"

#include <gtest/gtest.h>

TEST(PathMultiscale, ConnectsStartToEnd)
{
  glm::ivec2  shape = {128, 128};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  42);

  glm::ivec2 start = {10, 10};
  glm::ivec2 end = {115, 115};

  std::vector<int> ip, jp;
  hmap::find_path_multiscale(z,
                             start,
                             end,
                             ip,
                             jp,
                             3,
                             4,
                             1.f,
                             0.1f,
                             2.f,
                             1.f,
                             nullptr,
                             true);

  ASSERT_FALSE(ip.empty());
  ASSERT_EQ(ip.size(), jp.size());

  // check start and end points
  EXPECT_EQ(ip.front(), start.x);
  EXPECT_EQ(jp.front(), start.y);
  EXPECT_EQ(ip.back(), end.x);
  EXPECT_EQ(jp.back(), end.y);

  // check 8-connectivity
  for (size_t k = 1; k < ip.size(); ++k)
  {
    int di = std::abs(ip[k] - ip[k - 1]);
    int dj = std::abs(jp[k] - jp[k - 1]);
    EXPECT_LE(di, 1);
    EXPECT_LE(dj, 1);
    EXPECT_GT(di + dj, 0);
  }
}

TEST(PathMultiscale, VectorOverloadReturnsSameEndpoints)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z(shape, 0.5f);

  glm::ivec2 start = {5, 5};
  glm::ivec2 end = {58, 58};

  std::vector<glm::ivec2> path = hmap::find_path_multiscale(z,
                                                            start,
                                                            end,
                                                            3,
                                                            3);

  ASSERT_FALSE(path.empty());
  EXPECT_EQ(path.front(), start);
  EXPECT_EQ(path.back(), end);
}

TEST(PathMultiscale, IdenticalStartAndEnd)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z(shape, 1.f);

  glm::ivec2       start = {20, 20};
  std::vector<int> ip, jp;
  hmap::find_path_multiscale(z, start, start, ip, jp);

  ASSERT_EQ(ip.size(), 1u);
  ASSERT_EQ(jp.size(), 1u);
  EXPECT_EQ(ip[0], start.x);
  EXPECT_EQ(jp[0], start.y);
}

TEST(PathMultiscale, AvoidsObstaclesWithNogoMask)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z(shape, 0.f);

  // create a vertical wall in the middle with a single opening at the top
  hmap::Array mask(shape, 0.f);
  for (int j = 0; j < 50; ++j)
  {
    mask(32, j) = 1.f;
  }

  glm::ivec2 start = {10, 25};
  glm::ivec2 end = {50, 25};

  std::vector<glm::ivec2> path = hmap::find_path_multiscale(z,
                                                            start,
                                                            end,
                                                            2,
                                                            8,
                                                            1.f,
                                                            0.1f,
                                                            2.f,
                                                            1.f,
                                                            &mask,
                                                            true);

  ASSERT_FALSE(path.empty());
  EXPECT_EQ(path.front(), start);
  EXPECT_EQ(path.back(), end);

  // path must not cross the wall
  for (const auto &p : path)
  {
    if (p.x == 32)
    {
      EXPECT_GE(p.y, 50);
    }
  }
}

TEST(PathMultiscale, DijkstraVsAStar)
{
  glm::ivec2  shape = {128, 128};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {3.f, 3.f},
                                  123);

  glm::ivec2 start = {15, 15};
  glm::ivec2 end = {110, 110};

  // test both astar and dijkstra modes
  std::vector<glm::ivec2> path_astar = hmap::find_path_multiscale(z,
                                                                  start,
                                                                  end,
                                                                  3,
                                                                  4,
                                                                  1.f,
                                                                  0.1f,
                                                                  2.f,
                                                                  1.f,
                                                                  nullptr,
                                                                  true);
  std::vector<glm::ivec2> path_dijkstra = hmap::find_path_multiscale(z,
                                                                     start,
                                                                     end,
                                                                     3,
                                                                     4,
                                                                     1.f,
                                                                     0.1f,
                                                                     2.f,
                                                                     1.f,
                                                                     nullptr,
                                                                     false);

  ASSERT_FALSE(path_astar.empty());
  ASSERT_FALSE(path_dijkstra.empty());

  EXPECT_EQ(path_astar.front(), start);
  EXPECT_EQ(path_astar.back(), end);
  EXPECT_EQ(path_dijkstra.front(), start);
  EXPECT_EQ(path_dijkstra.back(), end);
}

TEST(PathMultiscale, OptionalPathSmoothing)
{
  glm::ivec2  shape = {128, 128};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  7);

  glm::ivec2 start = {10, 10};
  glm::ivec2 end = {110, 110};

  std::vector<glm::ivec2> path_smooth = hmap::find_path_multiscale(z,
                                                                   start,
                                                                   end,
                                                                   3,
                                                                   4,
                                                                   1.f,
                                                                   0.1f,
                                                                   2.f,
                                                                   1.f,
                                                                   nullptr,
                                                                   true,
                                                                   true);

  ASSERT_FALSE(path_smooth.empty());
  EXPECT_EQ(path_smooth.front(), start);
  EXPECT_EQ(path_smooth.back(), end);
}

TEST(PathMultiscale, PathOverloadAndToArray)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  99);

  glm::ivec2   start = {8, 8};
  glm::ivec2   end = {55, 55};
  hmap::BBox2D bbox(0.f, 1.f, 0.f, 1.f);

  hmap::Path path = hmap::find_path_multiscale(z,
                                               start,
                                               end,
                                               hmap::UvRect::from_bbox2d(bbox),
                                               3,
                                               4);

  ASSERT_FALSE(path.empty());

  // verify point values hold actual elevations from z
  for (const auto &p : path)
  {
    int i = int(std::round(p.x * float(shape.x - 1)));
    int j = int(std::round(p.y * float(shape.y - 1)));
    i = std::clamp(i, 0, shape.x - 1);
    j = std::clamp(j, 0, shape.y - 1);
    EXPECT_NEAR(p.v, z(i, j), 1e-4f);
  }

  // verify exact elevation on path endpoints
  EXPECT_NEAR(path.front().v, z(start.x, start.y), 1e-5f);
  EXPECT_NEAR(path.back().v, z(end.x, end.y), 1e-5f);

  // test built-in to_array
  hmap::Array arr = path.to_array(shape, bbox);
  EXPECT_EQ(arr.shape, shape);

  // verify start and end cells are rasterized in exported array
  EXPECT_NEAR(arr(start.x, start.y), z(start.x, start.y), 0.05f);
  EXPECT_NEAR(arr(end.x, end.y), z(end.x, end.y), 0.05f);
}

TEST(PathMultiscale, FindCutPathMultiscale)
{
  glm::ivec2  shape = {128, 128};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  42);

  hmap::Path path = hmap::find_cut_path_multiscale(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      3,
      6);

  ASSERT_FALSE(path.empty());
  EXPECT_NEAR(path.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path.back().x, 1.f, 1e-4f);
}

TEST(PathMultiscale, FindPathDijkstraHarmonized)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  10);

  glm::ivec2   start = {5, 5};
  glm::ivec2   end = {58, 58};
  hmap::BBox2D bbox(0.f, 1.f, 0.f, 1.f);

  // vector overload
  std::vector<glm::ivec2> vec_path = hmap::find_path_dijkstra(z, start, end);
  ASSERT_FALSE(vec_path.empty());
  EXPECT_EQ(vec_path.front(), start);
  EXPECT_EQ(vec_path.back(), end);

  // Path overload
  hmap::Path path = hmap::find_path_dijkstra(z,
                                             start,
                                             end,
                                             hmap::UvRect::from_bbox2d(bbox));
  ASSERT_FALSE(path.empty());
  EXPECT_NEAR(path.front().v, z(start.x, start.y), 1e-5f);
  EXPECT_NEAR(path.back().v, z(end.x, end.y), 1e-5f);
}

TEST(PathMultiscale, FindPathMidpointHarmonized)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  20);

  glm::ivec2   start = {5, 5};
  glm::ivec2   end = {58, 58};
  hmap::BBox2D bbox(0.f, 1.f, 0.f, 1.f);

  // void (i_path, j_path) overload
  std::vector<int> ip, jp;
  hmap::find_path_midpoint(z, start, end, ip, jp);
  ASSERT_FALSE(ip.empty());
  EXPECT_EQ(ip.front(), start.x);
  EXPECT_EQ(jp.front(), start.y);
  EXPECT_EQ(ip.back(), end.x);
  EXPECT_EQ(jp.back(), end.y);

  // Path overload
  hmap::Path path = hmap::find_path_midpoint(z,
                                             start,
                                             end,
                                             hmap::UvRect::from_bbox2d(bbox));
  ASSERT_FALSE(path.empty());
  EXPECT_NEAR(path.front().v, z(start.x, start.y), 1e-5f);
  EXPECT_NEAR(path.back().v, z(end.x, end.y), 1e-5f);
}

TEST(PathMultiscale, VAFindCutPathDijkstra)
{
  glm::ivec2 shape = {128, 128};
  glm::ivec2 tile_shape = {64, 64};
  int        halo = 0;

  hmap::ComputeMode  cm;
  hmap::VirtualArray vz(shape, tile_shape, halo, hmap::StorageMode::VA_RAM);

  hmap::Array z_arr = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      {2.f, 2.f},
                                      42);
  vz.from_array(z_arr, cm);

  hmap::Path path_tiled;
  hmap::for_each_tile(
      {&vz},
      {},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>,
          const hmap::UvTile  &region,
          hmap::ICommunicator &comm)
      {
        auto [pa_z] = hmap::unpack<1>(p_arrays_in);
        hmap::Path tile_path = hmap::find_cut_path_dijkstra(
            *pa_z,
            hmap::DomainBoundary::BOUNDARY_LEFT,
            hmap::DomainBoundary::BOUNDARY_RIGHT,
            42,
            256,
            true,
            true,
            true,
            false,
            region,
            comm);
        if (comm.rank() == 0) path_tiled = std::move(tile_path);
      },
      cm);

  hmap::Path path_nontiled = hmap::find_cut_path_dijkstra(
      z_arr,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      42u,
      size_t(256));

  ASSERT_FALSE(path_tiled.empty());
  ASSERT_EQ(path_tiled.size(), path_nontiled.size());
  for (size_t i = 0; i < path_tiled.size(); ++i)
  {
    EXPECT_NEAR(path_tiled[i].x, path_nontiled[i].x, 0.1f);
    EXPECT_NEAR(path_tiled[i].y, path_nontiled[i].y, 0.1f);
    EXPECT_NEAR(path_tiled[i].v, path_nontiled[i].v, 0.05f);
  }
  EXPECT_NEAR(path_tiled.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_tiled.back().x, 1.f, 1e-4f);

  // test with favor_domain_center enabled
  hmap::Path path_center;
  hmap::for_each_tile(
      {&vz},
      {},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>,
          const hmap::UvTile  &region,
          hmap::ICommunicator &comm)
      {
        auto [pa_z] = hmap::unpack<1>(p_arrays_in);
        hmap::Path tile_path = hmap::find_cut_path_dijkstra(
            *pa_z,
            hmap::DomainBoundary::BOUNDARY_LEFT,
            hmap::DomainBoundary::BOUNDARY_RIGHT,
            42,
            256,
            true,
            true,
            true,
            true,
            region,
            comm);
        if (comm.rank() == 0) path_center = std::move(tile_path);
      },
      cm);

  ASSERT_FALSE(path_center.empty());
  EXPECT_NEAR(path_center.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_center.back().x, 1.f, 1e-4f);
}

TEST(PathMultiscale, FindCutPathDijkstraFavorDomainCenter)
{
  glm::ivec2  shape = {128, 128};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  42);

  hmap::Path path_default = hmap::find_cut_path_dijkstra(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      0.9f,
      2.f,
      100.f,
      true,
      true,
      true,
      false);

  hmap::Path path_center = hmap::find_cut_path_dijkstra(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      0.9f,
      2.f,
      100.f,
      true,
      true,
      true,
      true);

  ASSERT_FALSE(path_default.empty());
  ASSERT_FALSE(path_center.empty());
  EXPECT_NEAR(path_default.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_default.back().x, 1.f, 1e-4f);
  EXPECT_NEAR(path_center.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_center.back().x, 1.f, 1e-4f);
}

TEST(PathMultiscale, FindCutPathFollowsNaturalValley)
{
  // Build a heightmap with a clear sinusoidal valley crossing from left to
  // right around y = 0.5 + 0.15 * sin(2 * pi * x), plus a deep dead-end pit
  // near the top-left corner walled off by high terrain.
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z(shape, 1.f);

  for (int j = 0; j < shape.y; ++j)
  {
    float y = float(j) / float(shape.y - 1);
    for (int i = 0; i < shape.x; ++i)
    {
      float x = float(i) / float(shape.x - 1);
      float y_valley = 0.5f + 0.15f * std::sin(2.f * 3.14159265f * x);
      float d = std::abs(y - y_valley);
      z(i, j) = std::min(1.f, 0.1f + 4.f * d * d);

      // dead-end pit at (0, 0.9) that is even lower than the valley
      float dp = std::hypot(x, y - 0.9f);
      if (dp < 0.05f) z(i, j) = 0.f;
    }
  }

  // Grid multi-source Dijkstra
  hmap::Path path_dijk = hmap::find_cut_path_dijkstra(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      0.9f,
      2.f,
      100.f,
      false,
      true,
      true,
      false);

  ASSERT_FALSE(path_dijk.empty());
  EXPECT_NEAR(path_dijk.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_dijk.back().x, 1.f, 1e-4f);
  EXPECT_NEAR(path_dijk.front().y, 0.5f, 0.05f);
  EXPECT_NEAR(path_dijk.back().y, 0.5f, 0.05f);

  // Multiscale multi-source Dijkstra
  hmap::Path path_multi = hmap::find_cut_path_multiscale(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      3,
      6,
      1.f,
      0.9f,
      2.f,
      100.f,
      false,
      true,
      true,
      false,
      false);

  ASSERT_FALSE(path_multi.empty());
  EXPECT_NEAR(path_multi.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_multi.back().x, 1.f, 1e-4f);
  EXPECT_NEAR(path_multi.front().y, 0.5f, 0.06f);
  EXPECT_NEAR(path_multi.back().y, 0.5f, 0.06f);

  // Mesh multi-source Dijkstra
  hmap::Path path_mesh = hmap::find_cut_path_dijkstra(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      42u,
      size_t(512),
      false,
      true,
      true,
      false);

  ASSERT_FALSE(path_mesh.empty());
  EXPECT_NEAR(path_mesh.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_mesh.back().x, 1.f, 1e-4f);
  EXPECT_NEAR(path_mesh.front().y, 0.5f, 0.08f);
  EXPECT_NEAR(path_mesh.back().y, 0.5f, 0.08f);

  // Check average deviation from valley centerline for grid and multiscale
  auto mean_valley_err = [](const hmap::Path &p)
  {
    float sum = 0.f;
    for (const auto &pt : p)
    {
      float y_val = 0.5f + 0.15f * std::sin(2.f * 3.14159265f * pt.x);
      sum += std::abs(pt.y - y_val);
    }
    return sum / float(p.size());
  };

  EXPECT_LT(mean_valley_err(path_dijk), 0.03f);
  EXPECT_LT(mean_valley_err(path_multi), 0.04f);
  EXPECT_LT(mean_valley_err(path_mesh), 0.06f);

  // DP seam carving
  hmap::Path path_seam = hmap::find_cut_path_seam(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      1,
      0.9f,
      2.f,
      100.f,
      false,
      true,
      true,
      false,
      false,
      0.f);

  ASSERT_FALSE(path_seam.empty());
  EXPECT_NEAR(path_seam.front().x, 0.f, 1e-4f);
  EXPECT_NEAR(path_seam.back().x, 1.f, 1e-4f);
  EXPECT_LT(mean_valley_err(path_seam), 0.03f);
}

TEST(PathMultiscale, FindCutPathDetrendedValleyOnTiltedTerrain)
{
  // Globally tilted plane z = y with a subtle valley along y = 0.5.
  // Without detrending, raw z hugs y = 0; with detrend_weight = 1.f (TPI),
  // the cut follows the relative valley at y = 0.5.
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z(shape, 0.f);

  for (int j = 0; j < shape.y; ++j)
  {
    float y = float(j) / float(shape.y - 1);
    for (int i = 0; i < shape.x; ++i)
    {
      float d = y - 0.5f;
      float valley = -0.15f * std::exp(-d * d / (2.f * 0.04f * 0.04f));
      z(i, j) = y + valley;
    }
  }

  hmap::Path path_tpi = hmap::find_cut_path_seam(
      z,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      1,
      0.9f,
      2.f,
      100.f,
      false,
      true,
      true,
      false,
      false,
      1.f);

  ASSERT_FALSE(path_tpi.empty());
  float mean_y = 0.f;
  for (const auto &pt : path_tpi)
    mean_y += pt.y;
  mean_y /= float(path_tpi.size());

  EXPECT_NEAR(mean_y, 0.5f, 0.08f);
}

TEST(PathMultiscale, VAFindPathDijkstra)
{
  glm::ivec2 shape = {128, 128};
  glm::ivec2 tile_shape = {64, 64};
  int        halo = 0;

  hmap::ComputeMode  cm;
  hmap::VirtualArray vz(shape, tile_shape, halo, hmap::StorageMode::VA_RAM);

  hmap::Array z_arr = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      {2.f, 2.f},
                                      42);
  vz.from_array(z_arr, cm);

  glm::vec2 start = {0.1f, 0.1f};
  glm::vec2 end = {0.9f, 0.9f};

  hmap::Path path_tiled;
  hmap::for_each_tile(
      {&vz},
      {},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>,
          const hmap::UvTile  &region,
          hmap::ICommunicator &comm)
      {
        auto [pa_z] = hmap::unpack<1>(p_arrays_in);
        hmap::Path tile_path = hmap::find_path_dijkstra(*pa_z,
                                                        start,
                                                        end,
                                                        42,
                                                        256,
                                                        false,
                                                        region,
                                                        comm);
        if (comm.rank() == 0) path_tiled = std::move(tile_path);
      },
      cm);

  hmap::Path path_nontiled = hmap::find_path_dijkstra(z_arr,
                                                      start,
                                                      end,
                                                      42,
                                                      256);

  ASSERT_FALSE(path_tiled.empty());
  ASSERT_EQ(path_tiled.size(), path_nontiled.size());
  for (size_t i = 0; i < path_tiled.size(); ++i)
  {
    EXPECT_NEAR(path_tiled[i].x, path_nontiled[i].x, 0.1f);
    EXPECT_NEAR(path_tiled[i].y, path_nontiled[i].y, 0.1f);
    EXPECT_NEAR(path_tiled[i].v, path_nontiled[i].v, 0.05f);
  }
  EXPECT_NEAR(path_tiled.front().x, start.x, 0.2f);
  EXPECT_NEAR(path_tiled.front().y, start.y, 0.2f);
  EXPECT_NEAR(path_tiled.back().x, end.x, 0.2f);
  EXPECT_NEAR(path_tiled.back().y, end.y, 0.2f);

  // test with favor_domain_center enabled
  hmap::Path path_center;
  hmap::for_each_tile(
      {&vz},
      {},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>,
          const hmap::UvTile  &region,
          hmap::ICommunicator &comm)
      {
        auto [pa_z] = hmap::unpack<1>(p_arrays_in);
        hmap::Path tile_path = hmap::find_path_dijkstra(*pa_z,
                                                        start,
                                                        end,
                                                        42,
                                                        256,
                                                        true,
                                                        region,
                                                        comm);
        if (comm.rank() == 0) path_center = std::move(tile_path);
      },
      cm);

  ASSERT_FALSE(path_center.empty());
  EXPECT_NEAR(path_center.front().x, start.x, 0.2f);
  EXPECT_NEAR(path_center.front().y, start.y, 0.2f);
  EXPECT_NEAR(path_center.back().x, end.x, 0.2f);
  EXPECT_NEAR(path_center.back().y, end.y, 0.2f);
}

TEST(PathMultiscale, FindCutPathMidpointTiled)
{
  glm::ivec2 shape = {128, 128};
  glm::ivec2 tile_shape = {64, 64};
  int        halo = 0;

  hmap::ComputeMode  cm;
  hmap::VirtualArray vz(shape, tile_shape, halo, hmap::StorageMode::VA_RAM);

  hmap::Array z_arr = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      {2.f, 2.f},
                                      42);
  vz.from_array(z_arr, cm);

  hmap::Path path_tiled;
  hmap::for_each_tile(
      {&vz},
      {},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>,
          const hmap::UvTile  &region,
          hmap::ICommunicator &comm)
      {
        auto [pa_z] = hmap::unpack<1>(p_arrays_in);
        hmap::Path tile_path = hmap::find_cut_path_midpoint(
            *pa_z,
            hmap::DomainBoundary::BOUNDARY_LEFT,
            hmap::DomainBoundary::BOUNDARY_RIGHT,
            42,
            0.2f,
            16,
            true,
            true,
            true,
            region,
            comm);
        if (comm.rank() == 0) path_tiled = std::move(tile_path);
      },
      cm);

  hmap::Path path_nontiled = hmap::find_cut_path_midpoint(
      z_arr,
      hmap::DomainBoundary::BOUNDARY_LEFT,
      hmap::DomainBoundary::BOUNDARY_RIGHT,
      42);

  ASSERT_FALSE(path_tiled.empty());
  ASSERT_FALSE(path_nontiled.empty());
}
