#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(Pyramid, HalvingShapes)
{
  const std::vector<glm::ivec2> s_pow2 = halving_shapes({256, 256}, 64, 16);
  ASSERT_EQ(s_pow2.size(), 3u);
  EXPECT_EQ(s_pow2[0], glm::ivec2(256, 256));
  EXPECT_EQ(s_pow2[1], glm::ivec2(128, 128));
  EXPECT_EQ(s_pow2[2], glm::ivec2(64, 64));

  // stops when smallest side drops below min_side
  const std::vector<glm::ivec2> s_rect = halving_shapes({512, 32}, 64, 16);
  ASSERT_EQ(s_rect.size(), 3u);
  EXPECT_EQ(s_rect[0], glm::ivec2(512, 32));
  EXPECT_EQ(s_rect[1], glm::ivec2(256, 16));
  EXPECT_EQ(s_rect[2], glm::ivec2(128, 8));

  // already fits in coarsest_dim
  const std::vector<glm::ivec2> s_small = halving_shapes({32, 32}, 64, 16);
  ASSERT_EQ(s_small.size(), 1u);
  EXPECT_EQ(s_small[0], glm::ivec2(32, 32));
}

TEST(Pyramid, HalvingShapesN)
{
  const std::vector<glm::ivec2> s_fine = halving_shapes_n({128, 64},
                                                          4,
                                                          2,
                                                          false);
  ASSERT_EQ(s_fine.size(), 4u);
  EXPECT_EQ(s_fine[0], glm::ivec2(128, 64));
  EXPECT_EQ(s_fine[3], glm::ivec2(16, 8));

  const std::vector<glm::ivec2> s_coarse = halving_shapes_n({128, 64},
                                                            4,
                                                            2,
                                                            true);
  ASSERT_EQ(s_coarse.size(), 4u);
  EXPECT_EQ(s_coarse[0], glm::ivec2(16, 8));
  EXPECT_EQ(s_coarse[3], glm::ivec2(128, 64));
}

TEST(Pyramid, DownsampleMean2x2ConservesMass)
{
  for (glm::ivec2 shape : {glm::ivec2(64, 64), glm::ivec2(63, 45)})
  {
    Array a = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 7);
    remap(a);

    const Array down = downsample_mean_2x2(a);
    EXPECT_EQ(down.shape, (shape + 1) / 2);
    EXPECT_NEAR(down.mean(), a.mean(), 1e-5f);

    const Array ref = a.resample_to_shape_mean((shape + 1) / 2);
    for (int k = 0; k < down.size(); ++k)
      EXPECT_NEAR(down.vector[k], ref.vector[k], 1e-6f);
  }
}

TEST(Pyramid, UpsampleBilinearCenteredNoDrift)
{
  // symmetric impulse on an even grid must stay symmetric after upsampling
  Array coarse(glm::ivec2(16, 16));
  coarse(7, 7) = 1.f;
  coarse(8, 7) = 1.f;
  coarse(7, 8) = 1.f;
  coarse(8, 8) = 1.f;

  const Array fine = upsample_bilinear_centered(coarse, {32, 32});
  ASSERT_EQ(fine.shape, glm::ivec2(32, 32));

  for (int j = 0; j < 32; ++j)
    for (int i = 0; i < 32; ++i)
    {
      EXPECT_NEAR(fine(i, j), fine(31 - i, j), 1e-6f);
      EXPECT_NEAR(fine(i, j), fine(i, 31 - j), 1e-6f);
    }

  // border-ring stripping matches interior upsampling
  Array ringed(glm::ivec2(18, 18));
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 16; ++i)
      ringed(i + 1, j + 1) = coarse(i, j);

  const Array fine_ringed = upsample_bilinear_centered(ringed, {32, 32}, true);
  EXPECT_EQ(fine_ringed.vector, fine.vector);
}

TEST(Pyramid, BuildLevelFittingAndUpsampleTo)
{
  const Array base = noise_fbm(NoiseType::PERLIN, {256, 256}, {4.f, 4.f}, 1);
  const ArrayPyramid pyr = ArrayPyramid::build(base, 32, PyramidMode::MEAN, 16);

  ASSERT_EQ(pyr.size(), 4);
  EXPECT_EQ(pyr.finest().shape, glm::ivec2(256, 256));
  EXPECT_EQ(pyr.coarsest().shape, glm::ivec2(32, 32));

  EXPECT_EQ(pyr.level_fitting(256), 0);
  EXPECT_EQ(pyr.level_fitting(128), 1);
  EXPECT_EQ(pyr.level_fitting(64), 2);
  EXPECT_EQ(pyr.level_fitting(32), 3);
  EXPECT_EQ(pyr.level_fitting(8), 3);

  const Array up = pyr.upsample_to(pyr.coarsest(), 3, 0);
  EXPECT_EQ(up.shape, glm::ivec2(256, 256));
  EXPECT_NEAR(up.mean(), pyr.coarsest().mean(), 1e-3f);
}

TEST(Pyramid, DownsampleOptionalAndUpsampleDeltaWarp)
{
  const Array src = noise_fbm(NoiseType::PERLIN, {64, 64}, {4.f, 4.f}, 3);
  Array       storage;

  EXPECT_EQ(downsample_optional(nullptr, {32, 32}, storage), nullptr);
  EXPECT_EQ(downsample_optional(&src, {64, 64}, storage), &src);

  const Array *p_half = downsample_optional(&src, {32, 32}, storage);
  ASSERT_EQ(p_half, &storage);
  EXPECT_EQ(p_half->shape, glm::ivec2(32, 32));

  // clamp_positive = true zeroes negative changes
  Array before(glm::ivec2(16, 16), 1.f);
  Array after(glm::ivec2(16, 16), 0.5f);
  after(0, 0) = 2.f;

  const Array delta_pos = upsample_delta_warp(before,
                                              after,
                                              {32, 32},
                                              0.f,
                                              0,
                                              true);
  EXPECT_EQ(delta_pos.shape, glm::ivec2(32, 32));
  EXPECT_GE(delta_pos.min(), 0.f);

  const Array delta_signed = upsample_delta_warp(before,
                                                 after,
                                                 {32, 32},
                                                 0.f,
                                                 0,
                                                 false);
  EXPECT_LT(delta_signed.min(), 0.f);
}
