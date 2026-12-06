#include "highmap/world/biome_lut.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(BiomeLUT, EmptyLutReturnsMinusOne)
{
  BiomeLUT lut(2);
  EXPECT_EQ(lut.nearest_id(0.5f, 0.5f), -1);

  Array fx(glm::ivec2(2, 2), 0.5f);
  Array fy(glm::ivec2(2, 2), 0.5f);
  Array out = lut.eval(fx, fy);

  EXPECT_FLOAT_EQ(out(0, 0), -1.0f);
  EXPECT_FLOAT_EQ(out(1, 1), -1.0f);
}

TEST(BiomeLUT, NearestIdAndClamping2D)
{
  BiomeLUT lut(2);
  lut.add(Biome("Desert"), 0.1f, 0.1f);
  lut.add(Biome("Forest"), 0.9f, 0.9f);
  lut.add(Biome("Tundra"), 0.1f, 0.9f);

  EXPECT_EQ(lut.nearest_id(0.1f, 0.1f), 0);
  EXPECT_EQ(lut.nearest_id(0.9f, 0.9f), 1);
  EXPECT_EQ(lut.nearest_id(0.1f, 0.9f), 2);

  // out-of-range inputs are clamped to [0, 1]
  EXPECT_EQ(lut.nearest_id(-5.0f, -2.0f), 0);
  EXPECT_EQ(lut.nearest_id(3.0f, 4.0f), 1);
  EXPECT_EQ(lut.nearest_id(-1.0f, 2.0f), 2);
}

TEST(BiomeLUT, Eval2DFields)
{
  BiomeLUT lut(2);
  lut.add(Biome("Low"), 0.0f, 0.0f);
  lut.add(Biome("High"), 1.0f, 1.0f);

  Array fx(glm::ivec2(2, 1));
  fx(0, 0) = -0.5f;
  fx(1, 0) = 1.5f;

  Array fy(glm::ivec2(2, 1));
  fy(0, 0) = 0.2f;
  fy(1, 0) = 0.8f;

  Array out = lut.eval(fx, fy);
  EXPECT_FLOAT_EQ(out(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(out(1, 0), 1.0f);
}

TEST(BiomeLUT, WeightedNearestSearch)
{
  BiomeLUT lut(2);
  lut.add(Biome("A"), 0.0f, 0.5f, 1.0f);
  lut.add(Biome("B"), 1.0f, 0.5f, 3.0f);

  // midpoint (0.5, 0.5) is equidistant, so higher weight wins
  EXPECT_EQ(lut.nearest_id(0.5f, 0.5f), 1);
  // even closer to A (0.3, 0.5): dist_A = 0.3, dist_B/3 = 0.7/3 = 0.233 -> B
  // wins
  EXPECT_EQ(lut.nearest_id(0.3f, 0.5f), 1);
  // very close to A (0.1, 0.5): dist_A = 0.1, dist_B/3 = 0.9/3 = 0.3 -> A wins
  EXPECT_EQ(lut.nearest_id(0.1f, 0.5f), 0);
}

TEST(BiomeLUT, SoftmaxWeightsPointwiseAndArray)
{
  BiomeLUT lut(2);
  lut.add(Biome("A"), 0.0f, 0.5f, 1.0f);
  lut.add(Biome("B"), 1.0f, 0.5f, 1.0f);

  // equidistant midpoint -> equal weights (0.5, 0.5)
  auto w_mid = lut.weights(0.5f, 0.5f, 0.1f);
  ASSERT_EQ(w_mid.size(), 2u);
  EXPECT_NEAR(w_mid[0], 0.5f, 1e-5f);
  EXPECT_NEAR(w_mid[1], 0.5f, 1e-5f);

  // at centroid A -> weight[0] > weight[1], sum == 1
  auto w_a = lut.weights(0.0f, 0.5f, 0.1f);
  EXPECT_GT(w_a[0], w_a[1]);
  EXPECT_NEAR(w_a[0] + w_a[1], 1.0f, 1e-5f);

  // Array version matches pointwise
  Array fx(glm::ivec2(2, 1));
  fx(0, 0) = 0.5f;
  fx(1, 0) = 0.0f;
  Array fy(glm::ivec2(2, 1), 0.5f);

  auto w_arr = lut.eval_weights(fx, fy, 0.1f);
  ASSERT_EQ(w_arr.size(), 2u);
  EXPECT_NEAR(w_arr[0](0, 0), w_mid[0], 1e-5f);
  EXPECT_NEAR(w_arr[1](0, 0), w_mid[1], 1e-5f);
  EXPECT_NEAR(w_arr[0](1, 0), w_a[0], 1e-5f);
  EXPECT_NEAR(w_arr[1](1, 0), w_a[1], 1e-5f);
}

TEST(BiomeLUT, BakeDelaunay)
{
  BiomeLUT lut(2);
  Biome    a("A");
  a.scalars["elev"] = 0.0f;
  a.colors["albedo"] = {1.0f, 0.0f, 0.0f};

  Biome b("B");
  b.scalars["elev"] = 1.0f;
  b.colors["albedo"] = {0.0f, 0.0f, 1.0f};

  lut.add(a, 0.0f, 0.5f, 1.0f);
  lut.add(b, 1.0f, 0.5f, 1.0f);

  const glm::ivec2 shape(32, 32);
  Array            fx(shape);
  Array            fy(shape, 0.5f);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      fx(i, j) = static_cast<float>(i) / static_cast<float>(shape.x - 1);

  BiomeField bf = lut.bake_delaunay(fx, fy, 64, 42u, 0.1f, 0);

  ASSERT_TRUE(bf.scalars.count("elev") > 0);
  ASSERT_TRUE(bf.colors.count("albedo") > 0);
  EXPECT_EQ(bf.scalars["elev"].shape, shape);
  EXPECT_EQ(bf.colors["albedo"].shape, shape);

  // left side should be predominantly biome A (0.0f), right side biome B (1.0f)
  EXPECT_NEAR(bf.scalars["elev"](0, 16), 0.0f, 0.05f);
  EXPECT_NEAR(bf.scalars["elev"](31, 16), 1.0f, 0.05f);
}
