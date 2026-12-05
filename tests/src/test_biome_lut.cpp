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
