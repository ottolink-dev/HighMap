#include <cmath>

#include "highmap/erosion.hpp"
#include "highmap/internal/assert.hpp"
#include "highmap/math/array.hpp"
#include "highmap/primitives.hpp"
#include "highmap/range.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(BasinUplift, EmptyAndMismatchedInput)
{
  const Array empty;
  EXPECT_EQ(basin_uplift(empty).shape, glm::ivec2(0, 0));

  const Array z(glm::ivec2(32, 32));
  const Array bad_mask(glm::ivec2(16, 16));

  EXPECT_EQ(basin_uplift(z, &bad_mask).shape, glm::ivec2(0, 0));
  EXPECT_EQ(
      basin_uplift(z, 0.1f, 0, 4, 2, 0.f, 0.25f, false, false, &bad_mask).shape,
      glm::ivec2(0, 0));
}

TEST(BasinUplift, ZeroAmplitudeIsIdentity)
{
  Array z = noise_fbm(NoiseType::PERLIN, {64, 64}, {4.f, 4.f}, 1);
  remap(z);

  Array       uplift;
  const Array out = basin_uplift(z,
                                 0.f,
                                 1,
                                 4,
                                 2,
                                 0.f,
                                 0.25f,
                                 false,
                                 false,
                                 nullptr,
                                 nullptr,
                                 &uplift);

  EXPECT_TRUE(assert_almost_equal(out, z));
  EXPECT_FLOAT_EQ(uplift.min(), 0.f);
  EXPECT_FLOAT_EQ(uplift.max(), 0.f);
}

TEST(BasinUplift, DeterministicAndSignedUplift)
{
  Array z = noise_fbm(NoiseType::PERLIN, {64, 64}, {4.f, 4.f}, 2);
  remap(z);

  Array       u1;
  Array       ids1;
  const Array out1 = basin_uplift(z,
                                  0.15f,
                                  7,
                                  4,
                                  2,
                                  0.05f,
                                  0.25f,
                                  false,
                                  false,
                                  nullptr,
                                  nullptr,
                                  &u1,
                                  &ids1);

  const Array out2 = basin_uplift(z, 0.15f, 7, 4, 2, 0.05f, 0.25f, false);
  const Array out3 = basin_uplift(z, 0.15f, 8, 4, 2, 0.05f, 0.25f, false);

  EXPECT_TRUE(assert_almost_equal(out1, out2));
  EXPECT_TRUE(assert_almost_equal(out1, z + u1));
  EXPECT_FALSE(assert_almost_equal(out1, out3));
  EXPECT_LT(u1.min(), 0.f);
  EXPECT_GT(u1.max(), 0.f);
  EXPECT_GT(ids1.max(), 0.f);
}

TEST(BasinUplift, MaskedAndInvertedBehavior)
{
  Array z = noise_fbm(NoiseType::PERLIN, {64, 64}, {4.f, 4.f}, 3);
  remap(z);

  Array mask(z.shape, 0.f);
  for (int j = 0; j < z.shape.y; ++j)
    for (int i = 0; i < z.shape.x / 2; ++i)
      mask(i, j) = 1.f;

  Array       u_masked;
  const Array out_masked = basin_uplift(z,
                                        &mask,
                                        0.15f,
                                        3,
                                        4,
                                        2,
                                        0.f,
                                        0.25f,
                                        false,
                                        false,
                                        nullptr,
                                        nullptr,
                                        &u_masked);

  EXPECT_TRUE(assert_almost_equal(out_masked, z + u_masked));

  for (int j = 0; j < z.shape.y; ++j)
    for (int i = z.shape.x / 2; i < z.shape.x; ++i)
      EXPECT_FLOAT_EQ(out_masked(i, j), z(i, j));

  Array ids_pos;
  Array ids_inv;
  basin_uplift(z,
               0.1f,
               3,
               4,
               2,
               0.f,
               0.25f,
               false,
               false,
               nullptr,
               nullptr,
               nullptr,
               &ids_pos);
  basin_uplift(z,
               0.1f,
               3,
               4,
               2,
               0.f,
               0.25f,
               true,
               false,
               nullptr,
               nullptr,
               nullptr,
               &ids_inv);

  EXPECT_FALSE(assert_almost_equal(ids_pos, ids_inv));
}

TEST(BasinUplift, FlatTerrainFallbackFinite)
{
  const Array flat(glm::ivec2(32, 32), 0.5f);
  Array       ids;

  const Array out = basin_uplift(flat,
                                 0.1f,
                                 1,
                                 4,
                                 2,
                                 0.05f,
                                 0.25f,
                                 false,
                                 false,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 &ids);

  ASSERT_EQ(out.shape, flat.shape);
  EXPECT_FLOAT_EQ(ids.max(), 0.f);

  for (float v : out.vector)
    EXPECT_TRUE(std::isfinite(v));
}
