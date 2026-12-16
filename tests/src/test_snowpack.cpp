#include <algorithm>
#include <cmath>

#include "highmap.hpp"

#include <gtest/gtest.h>

using namespace hmap;

namespace
{

const ComputeMode cm = {.mode = ForEachMode::VA_DISTRIBUTED};

Array test_terrain(glm::ivec2 shape)
{
  Array z = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 2);
  remap(z);
  return z;
}

float mean_abs_difference(const Array &a, const Array &b)
{
  double sum = 0.0;
  for (int k = 0; k < a.size(); ++k)
    sum += std::abs(a.vector[k] - b.vector[k]);
  return float(sum / double(a.size()));
}

} // namespace

TEST(Snowpack, VirtualArrayMeanMatchesArray)
{
  // shapes that do not divide each other nor the tiles
  for (glm::ivec2 shape : {glm::ivec2(256, 256), glm::ivec2(250, 190)})
    for (glm::ivec2 coarse : {glm::ivec2(64, 64), glm::ivec2(37, 23)})
    {
      const Array  z = test_terrain(shape);
      VirtualArray va(shape, {64, 64}, 8);
      va.from_array(z, cm);

      const Array expected = z.resample_to_shape_mean(coarse);
      const Array mean = va.to_array_mean(coarse, cm);

      ASSERT_EQ(mean.shape, expected.shape);
      for (int k = 0; k < mean.size(); ++k)
        ASSERT_NEAR(mean.vector[k], expected.vector[k], 1e-5f);
    }
}

TEST(Snowpack, BelowCutoffMatchesArray)
{
  const glm::ivec2 shape = {256, 256};
  const Array      z = test_terrain(shape);

  VirtualArray va(shape, {128, 128}, 32);
  VirtualArray va_coverage;
  va.from_array(z, cm);

  Array              coverage;
  const Array        snow = snowpack(z, {}, nullptr, nullptr, &coverage);
  const VirtualArray va_snow =
      va::snowpack(cm, va, 256, {}, nullptr, nullptr, &va_coverage);

  EXPECT_EQ(va_snow.to_array(cm).vector, snow.vector);
  EXPECT_EQ(va_coverage.to_array(cm).vector, coverage.vector);
}

TEST(Snowpack, TiledIsCloseToWholeDomain)
{
  const glm::ivec2 shape = {1024, 1024};
  const Array      z = test_terrain(shape);

  SnowpackParams params;
  const Array    snow = snowpack(z, params);

  VirtualArray va(shape, {256, 256}, 64);
  va.from_array(z, cm);

  for (int cutoff : {512, 256})
    for (ForEachMode mode : {ForEachMode::VA_DISTRIBUTED,
                             ForEachMode::VA_SEQUENTIAL,
                             ForEachMode::VA_SINGLE_ARRAY})
    {
      const ComputeMode cm_run = {.mode = mode};
      const Array tiled = va::snowpack(cm_run, va, cutoff, params).to_array(cm);

      EXPECT_GE(tiled.min(), 0.f);
      EXPECT_NEAR(tiled.mean(), snow.mean(), 0.03f * snow.mean());
      EXPECT_LT(mean_abs_difference(tiled, snow), 0.05f * params.snow_depth);
    }
}
