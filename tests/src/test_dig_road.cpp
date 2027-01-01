#include <cmath>
#include <vector>

#include "highmap.hpp"

#include <gtest/gtest.h>

TEST(DigRoad, EmptyInputsHandledGracefully)
{
  hmap::Array z_empty;
  hmap::Path  path;
  path.emplace_back(0.2f, 0.5f, 0.5f);
  path.emplace_back(0.8f, 0.5f, 0.5f);

  hmap::dig_road(z_empty, path, 0.05f, 0.05f);
  EXPECT_TRUE(z_empty.vector.empty());

  hmap::Array z({32, 32}, 1.f);
  hmap::Array mask({32, 32}, 1.f);

  hmap::Path empty_path;
  hmap::dig_road(z,
                 empty_path,
                 0.05f,
                 0.05f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);
  EXPECT_FLOAT_EQ(mask.max(), 0.f);
  EXPECT_FLOAT_EQ(z(16, 16), 1.f);

  hmap::Graph empty_graph;
  mask = hmap::Array({32, 32}, 1.f);
  hmap::dig_road(z,
                 empty_graph,
                 0.05f,
                 0.05f,
                 true,
                 0.25f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);
  EXPECT_FLOAT_EQ(mask.max(), 0.f);

  // zero width and zero falloff
  mask = hmap::Array({32, 32}, 1.f);
  hmap::dig_road(z,
                 path,
                 0.f,
                 0.f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);
  EXPECT_FLOAT_EQ(mask.max(), 0.f);
  EXPECT_FLOAT_EQ(z(16, 16), 1.f);
}

TEST(DigRoad, PathPerpendicularFlatness)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z(shape);

  // tilted plane along y so perpendicular cross-section has a steep slope
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      z(i, j) = float(j) / float(shape.y);

  const hmap::Array z_orig = z;

  hmap::Path path;
  path.emplace_back(0.1f, 0.5f, 0.5f);
  path.emplace_back(0.9f, 0.5f, 0.5f);

  const float width = 0.1f; // full width => half-width = 0.05
  const float falloff = 0.05f;
  hmap::Array mask;

  hmap::dig_road(z,
                 path,
                 width,
                 falloff,
                 0.f,
                 hmap::RadialProfile::RP_LINEAR,
                 1.f,
                 nullptr,
                 &mask);

  const int i_mid = 64; // x = 0.5

  for (int j = 0; j < shape.y; ++j)
  {
    const float y = float(j) / float(shape.y);
    const float dy = std::abs(y - 0.5f);

    if (dy <= 0.05f - 1e-4f)
    {
      // strictly flat across the entire road width
      EXPECT_NEAR(z(i_mid, j), 0.5f, 1e-5f);
      EXPECT_FLOAT_EQ(mask(i_mid, j), 1.f);
    }
    else if (dy >= 0.05f + 0.01f && dy <= 0.10f - 0.01f)
    {
      // smoothly transitioning embankment
      EXPECT_GT(mask(i_mid, j), 0.f);
      EXPECT_LT(mask(i_mid, j), 1.f);
      EXPECT_LT(std::abs(z(i_mid, j) - 0.5f),
                std::abs(z_orig(i_mid, j) - 0.5f));
    }
    else if (dy >= 0.10f + 1e-4f)
    {
      // outside road + falloff: untouched
      EXPECT_FLOAT_EQ(z(i_mid, j), z_orig(i_mid, j));
      EXPECT_FLOAT_EQ(mask(i_mid, j), 0.f);
    }
  }
}

TEST(DigRoad, PathLongitudinalSlopeAndFlatCrossSection)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z(shape);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      z(i, j) = float(j) / float(shape.y);

  hmap::Path path;
  path.emplace_back(0.1f, 0.5f, 0.2f);
  path.emplace_back(0.9f, 0.5f, 0.8f);

  const float width = 0.08f; // half-width = 0.04
  const float falloff = 0.04f;
  hmap::Array mask;

  hmap::dig_road(z,
                 path,
                 width,
                 falloff,
                 0.f,
                 hmap::RadialProfile::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);

  // check several stations along the road
  for (int i : {32, 64, 96})
  {
    const float x = float(i) / float(shape.x);
    const float t = (x - 0.1f) / 0.8f;
    const float expected_z = 0.2f + t * 0.6f;

    for (int j = 0; j < shape.y; ++j)
    {
      const float y = float(j) / float(shape.y);

      if (std::abs(y - 0.5f) <= 0.035f)
      {
        EXPECT_NEAR(z(i, j), expected_z, 1e-5f);
        EXPECT_FLOAT_EQ(mask(i, j), 1.f);
      }
    }
  }
}

TEST(DigRoad, PathClosedLoopCarvesClosingSegment)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z(shape, 1.f);

  hmap::Path path;
  path.emplace_back(0.25f, 0.25f, 0.3f);
  path.emplace_back(0.75f, 0.25f, 0.3f);
  path.emplace_back(0.75f, 0.75f, 0.3f);
  path.emplace_back(0.25f, 0.75f, 0.3f);
  path.set_closed(true);

  hmap::Array mask;
  hmap::dig_road(z,
                 path,
                 0.06f,
                 0.04f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);

  // midpoint of closing edge (0.25, 0.75) -> (0.25, 0.25) is (0.25, 0.5)
  EXPECT_NEAR(z(32, 64), 0.3f, 1e-5f);
  EXPECT_FLOAT_EQ(mask(32, 64), 1.f);

  // center of square should remain untouched
  EXPECT_FLOAT_EQ(z(64, 64), 1.f);
  EXPECT_FLOAT_EQ(mask(64, 64), 0.f);
}

TEST(DigRoad, GraphConstantWidthIgnoresEdgeWeights)
{
  const glm::ivec2 shape = {256, 256};
  hmap::Array      z(shape, 1.f);

  hmap::Graph graph;
  graph.emplace_back(0.1f, 0.5f, 0.4f);
  graph.emplace_back(0.5f, 0.5f, 0.4f);
  graph.emplace_back(0.9f, 0.5f, 0.4f);
  graph.add_edge(0, 1, 1.f);
  graph.add_edge(1, 2, 10.f);

  hmap::Array mask;
  hmap::dig_road(z,
                 graph,
                 0.1f,
                 0.04f,
                 /* scale_width_with_edge_weight */ false,
                 0.25f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);

  // count flat roadbed pixels (mask == 1) at midpoint of edge 0-1 and edge 1-2
  auto count_roadbed_pixels = [&](int i)
  {
    int count = 0;
    for (int j = 0; j < shape.y; ++j)
      if (mask(i, j) >= 1.f - 1e-5f) ++count;
    return count;
  };

  const int w_left = count_roadbed_pixels(77);   // x ~ 0.3
  const int w_right = count_roadbed_pixels(179); // x ~ 0.7

  EXPECT_GT(w_left, 0);
  EXPECT_EQ(w_left, w_right);
}

TEST(DigRoad, GraphEdgeWeightScalingContinuousAtNode)
{
  const glm::ivec2 shape = {256, 256};
  hmap::Array      z(shape, 1.f);

  hmap::Graph graph;
  graph.emplace_back(0.1f, 0.5f, 0.4f);
  graph.emplace_back(0.5f, 0.5f, 0.4f);
  graph.emplace_back(0.9f, 0.5f, 0.4f);
  graph.add_edge(0, 1, 1.f);
  graph.add_edge(1, 2, 4.f);

  // width = 0.2, min_width_ratio = 0.25:
  // edge (0,1) target width = 0.05
  // edge (1,2) target width = 0.20
  // node widths: w[0] = 0.05, w[1] = (0.05 + 0.20) / 2 = 0.125, w[2] = 0.20
  const float width = 0.2f;
  const float falloff = 0.04f;
  hmap::Array mask;

  hmap::dig_road(z,
                 graph,
                 width,
                 falloff,
                 /* scale_width_with_edge_weight */ true,
                 /* min_width_ratio */ 0.25f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);

  auto measure_roadbed_width = [&](int i)
  {
    int count = 0;
    for (int j = 0; j < shape.y; ++j)
      if (mask(i, j) >= 1.f - 1e-5f) ++count;
    return float(count) / float(shape.y);
  };

  const float dx = 1.f / float(shape.x);

  const float w_start = measure_roadbed_width(26);      // x ~ 0.10
  const float w_mid_left = measure_roadbed_width(77);   // x ~ 0.30
  const float w_node_l = measure_roadbed_width(127);    // x ~ 0.50 - dx
  const float w_node = measure_roadbed_width(128);      // x = 0.50
  const float w_node_r = measure_roadbed_width(129);    // x ~ 0.50 + dx
  const float w_mid_right = measure_roadbed_width(179); // x ~ 0.70
  const float w_end = measure_roadbed_width(230);       // x ~ 0.90

  // expected widths: 0.05, 0.0875, 0.125, 0.1625, 0.20
  EXPECT_NEAR(w_start, 0.05f, 2.f * dx);
  EXPECT_NEAR(w_mid_left, 0.0875f, 2.f * dx);
  EXPECT_NEAR(w_node, 0.125f, 2.f * dx);
  EXPECT_NEAR(w_mid_right, 0.1625f, 2.f * dx);
  EXPECT_NEAR(w_end, 0.20f, 2.f * dx);

  // continuity across the junction node (no sudden step)
  EXPECT_NEAR(w_node_l, w_node, 2.f * dx);
  EXPECT_NEAR(w_node_r, w_node, 2.f * dx);
  EXPECT_LT(w_start, w_node);
  EXPECT_LT(w_node, w_end);
}

TEST(DigRoad, ElevationShiftNoiseAndNonUnitUvRect)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z(shape, 1.f);
  hmap::Array      noise(shape, 0.5f);

  const hmap::UvRect uv_rect(1.f, 3.f, -1.f, 1.f);

  hmap::Path path;
  path.emplace_back(1.2f, 0.f, 0.4f);
  path.emplace_back(2.8f, 0.f, 0.4f);

  hmap::Array mask;
  hmap::dig_road(z,
                 path,
                 0.2f,  // half-width = 0.1 in uv_rect units
                 0.1f,  // falloff = 0.1, perturbed by noise to 0.15
                 -0.1f, // elevation_shift => target z = 0.3
                 hmap::RP_LINEAR,
                 1.f,
                 &noise,
                 &mask,
                 32,
                 uv_rect);

  // center pixel (64, 64) maps to (2.0, 0.0) on the flat roadbed
  EXPECT_NEAR(z(64, 64), 0.3f, 1e-5f);
  EXPECT_FLOAT_EQ(mask(64, 64), 1.f);

  // far corner (0, 0) maps to (1.0, -1.0), untouched
  EXPECT_FLOAT_EQ(z(0, 0), 1.f);
  EXPECT_FLOAT_EQ(mask(0, 0), 0.f);
}

TEST(DigRoad, GraphCrossingHasNoElevationSeam)
{
  const glm::ivec2 shape = {256, 256};
  hmap::Array      z(shape, 0.5f);

  hmap::Graph graph;
  graph.emplace_back(0.10f, 0.50f, 0.70f);
  graph.emplace_back(0.50f, 0.50f, 0.40f);
  graph.emplace_back(0.90f, 0.50f, 0.70f);
  graph.emplace_back(0.50f, 0.90f, 0.10f);
  graph.emplace_back(0.50f, 0.10f, 0.55f);

  graph.add_edge(0, 1, 4.f);
  graph.add_edge(1, 2, 4.f);
  graph.add_edge(1, 3, 1.f);
  graph.add_edge(1, 4, 2.f);

  hmap::Array mask;
  hmap::dig_road(z,
                 graph,
                 0.08f,
                 0.06f,
                 true,
                 0.25f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);

  // verify no abrupt 1-pixel cliff on the roadbed inside the crossing region
  float max_jump = 0.f;
  for (int j = 108; j < 148; ++j)
    for (int i = 108; i < 148; ++i)
    {
      if (mask(i, j) >= 1.f - 1e-5f && mask(i + 1, j) >= 1.f - 1e-5f)
        max_jump = std::max(max_jump, std::abs(z(i + 1, j) - z(i, j)));
      if (mask(i, j) >= 1.f - 1e-5f && mask(i, j + 1) >= 1.f - 1e-5f)
        max_jump = std::max(max_jump, std::abs(z(i, j + 1) - z(i, j)));
    }

  EXPECT_LT(max_jump, 0.01f);
}

TEST(DigRoad, NonSquareArrayAndSinglePointPath)
{
  const glm::ivec2 shape = {128, 64};
  hmap::Array      z(shape, 1.f);

  hmap::Path single;
  single.emplace_back(0.5f, 0.5f, 0.2f);

  hmap::Array mask;
  hmap::dig_road(z,
                 single,
                 0.2f,
                 0.1f,
                 0.f,
                 hmap::RP_SMOOTHSTEP,
                 2.f,
                 nullptr,
                 &mask);

  // center pixel (64, 32) lies on the single-point flat roadbed
  EXPECT_NEAR(z(64, 32), 0.2f, 1e-5f);
  EXPECT_FLOAT_EQ(mask(64, 32), 1.f);

  // corner pixel (0, 0) remains untouched
  EXPECT_FLOAT_EQ(z(0, 0), 1.f);
  EXPECT_FLOAT_EQ(mask(0, 0), 0.f);
}
