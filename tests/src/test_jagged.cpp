#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/assert.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/primitives.hpp"
#include "highmap/range.hpp"

#include <gtest/gtest.h>

using namespace hmap;

class JaggedTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    gpu::init_opencl();
  }
};

TEST_F(JaggedTest, AmpZeroReturnsInput)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  // amp = 0.0 means no bubble dome elevation added
  Array out_a0 =
      gpu::jagged(input, glm::vec2(4.f, 4.f), 0.f, 1, {0.5f, 0.5f}, 1.f, 0.f);

  EXPECT_EQ(out_a0.shape, shape);
  EXPECT_TRUE(assert_almost_equal(out_a0, input, 1e-5f));
}

TEST_F(JaggedTest, AmpNonZeroModifies)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out = gpu::jagged(input, glm::vec2(4.f, 4.f), 0.2f);

  EXPECT_FALSE(assert_almost_equal(out, input, 1e-3f));
}

TEST_F(JaggedTest, GammaModulatesDomeShape)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_g05 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 0.5f);
  Array out_g10 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.0f);
  Array out_g20 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 2.0f);

  EXPECT_FALSE(assert_almost_equal(out_g05, out_g10, 1e-3f));
  EXPECT_FALSE(assert_almost_equal(out_g10, out_g20, 1e-3f));
}

TEST_F(JaggedTest, MaskPreservesUnmaskedArea)
{
  const int  nx = 64;
  const int  ny = 64;
  glm::ivec2 shape = {nx, ny};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 10);
  Array      mask(shape, 0.f);

  // Mask top half only
  for (int j = ny / 2; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      mask(i, j) = 1.f;

  Array out = gpu::jagged(input,
                          glm::vec2(6.f, 6.f),
                          0.2f,
                          1,
                          {0.5f, 0.5f},
                          1.f,
                          0.f,
                          1.f,
                          &mask);

  // Bottom half (mask = 0) should remain unchanged
  for (int j = 0; j < ny / 2; ++j)
    for (int i = 0; i < nx; ++i)
      EXPECT_NEAR(out(i, j), input(i, j), 1e-5f);
}

TEST_F(JaggedTest, ScalarKwOverloadEquivalence)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 123);

  Array out1 = gpu::jagged(input, 5.f, 0.15f, 7, {0.6f, 0.6f}, 1.5f, 30.f);
  Array out2 = gpu::jagged(input,
                           glm::vec2(5.f, 5.f),
                           0.15f,
                           7,
                           {0.6f, 0.6f},
                           1.5f,
                           30.f);

  EXPECT_TRUE(assert_almost_equal(out1, out2, 1e-5f));
}

TEST_F(JaggedTest, AngleRotatesPattern)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_a0 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.f, 0.f);
  Array out_a45 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.f, 45.f);

  EXPECT_FALSE(assert_almost_equal(out_a0, out_a45, 1e-3f));
}

TEST_F(JaggedTest, EmptyArrayReturnsEmpty)
{
  Array input;
  Array out = gpu::jagged(input, 4.f);
  EXPECT_TRUE(out.vector.empty());
}

TEST_F(JaggedTest, FbmAmpZeroReturnsInput)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out = gpu::jagged_fbm(input, glm::vec2(4.f, 4.f), 0.f, 1, 4, 0.5f, 2.f);

  EXPECT_EQ(out.shape, shape);
  EXPECT_TRUE(assert_almost_equal(out, input, 1e-5f));
}

TEST_F(JaggedTest, FbmOctavesZeroReturnsInput)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out = gpu::jagged_fbm(input, glm::vec2(4.f, 4.f), 0.2f, 1, 0);

  EXPECT_EQ(out.shape, shape);
  EXPECT_TRUE(assert_almost_equal(out, input, 1e-5f));
}

TEST_F(JaggedTest, FbmSingleOctaveMatchesJagged)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_single = gpu::jagged(input,
                                 glm::vec2(4.f, 4.f),
                                 0.2f,
                                 7,
                                 {0.6f, 0.6f},
                                 1.5f,
                                 25.f);
  Array out_fbm = gpu::jagged_fbm(input,
                                  glm::vec2(4.f, 4.f),
                                  0.2f,
                                  7,
                                  1,
                                  0.5f,
                                  2.f,
                                  false,
                                  {0.6f, 0.6f},
                                  1.5f,
                                  25.f);

  EXPECT_TRUE(assert_almost_equal(out_single, out_fbm, 1e-5f));
}

TEST_F(JaggedTest, FbmMultipleOctavesAddsDetail)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_1 = gpu::jagged_fbm(input, 4.f, 0.2f, 1, 1);
  Array out_3 = gpu::jagged_fbm(input, 4.f, 0.2f, 1, 3);

  EXPECT_FALSE(assert_almost_equal(out_1, out_3, 1e-3f));
  EXPECT_FALSE(assert_almost_equal(out_3, input, 1e-3f));
}

TEST_F(JaggedTest, FbmPersistenceAndLacunarityEffect)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_p03 = gpu::jagged_fbm(input, 4.f, 0.2f, 1, 3, 0.3f, 2.f);
  Array out_p08 = gpu::jagged_fbm(input, 4.f, 0.2f, 1, 3, 0.8f, 2.f);
  Array out_lac3 = gpu::jagged_fbm(input, 4.f, 0.2f, 1, 3, 0.5f, 3.f);

  EXPECT_FALSE(assert_almost_equal(out_p03, out_p08, 1e-3f));
  EXPECT_FALSE(assert_almost_equal(out_p03, out_lac3, 1e-3f));
}

TEST_F(JaggedTest, FbmMaskPreservesUnmaskedArea)
{
  const int  nx = 64;
  const int  ny = 64;
  glm::ivec2 shape = {nx, ny};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 10);
  Array      mask(shape, 0.f);

  // Mask top half only
  for (int j = ny / 2; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      mask(i, j) = 1.f;

  Array out = gpu::jagged_fbm(input,
                              glm::vec2(4.f, 4.f),
                              0.2f,
                              1,
                              3,
                              0.5f,
                              2.f,
                              false,
                              {0.5f, 0.5f},
                              1.f,
                              0.f,
                              1.f,
                              0.f,
                              &mask);

  // Bottom half (mask = 0) should remain unchanged
  for (int j = 0; j < ny / 2; ++j)
    for (int i = 0; i < nx; ++i)
      EXPECT_NEAR(out(i, j), input(i, j), 1e-5f);
}

TEST_F(JaggedTest, FbmScalarKwOverloadEquivalence)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 123);

  Array out1 = gpu::jagged_fbm(input,
                               5.f,
                               0.15f,
                               7,
                               3,
                               0.6f,
                               2.2f,
                               false,
                               {0.6f, 0.6f},
                               1.5f,
                               30.f);
  Array out2 = gpu::jagged_fbm(input,
                               glm::vec2(5.f, 5.f),
                               0.15f,
                               7,
                               3,
                               0.6f,
                               2.2f,
                               false,
                               {0.6f, 0.6f},
                               1.5f,
                               30.f);

  EXPECT_TRUE(assert_almost_equal(out1, out2, 1e-5f));
}

TEST_F(JaggedTest, FbmEmptyArrayReturnsEmpty)
{
  Array input;
  Array out = gpu::jagged_fbm(input, 4.f);
  EXPECT_TRUE(out.vector.empty());
}

TEST_F(JaggedTest, FbmSwitchKxKyAlternatesComponents)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  // Anisotropic kw: {8.f, 2.f}
  glm::vec2 kw_aniso = {8.f, 2.f};
  Array     out_no_switch = gpu::jagged_fbm(input,
                                        kw_aniso,
                                        0.2f,
                                        1,
                                        3,
                                        0.5f,
                                        2.f,
                                        /* switch_kx_ky */ false);
  Array     out_with_switch = gpu::jagged_fbm(input,
                                          kw_aniso,
                                          0.2f,
                                          1,
                                          3,
                                          0.5f,
                                          2.f,
                                          /* switch_kx_ky */ true);

  // Switching kx and ky at each octave should produce a distinct result
  EXPECT_FALSE(assert_almost_equal(out_no_switch, out_with_switch, 1e-3f));

  // Octave 1 with switch_kx_ky=true is equivalent to octave 1 with
  // switch_kx_ky=false
  Array out_oct1_no_switch = gpu::jagged_fbm(input,
                                             kw_aniso,
                                             0.2f,
                                             1,
                                             1,
                                             0.5f,
                                             2.f,
                                             /* switch_kx_ky */ false);
  Array out_oct1_with_switch = gpu::jagged_fbm(input,
                                               kw_aniso,
                                               0.2f,
                                               1,
                                               1,
                                               0.5f,
                                               2.f,
                                               /* switch_kx_ky */ true);
  EXPECT_TRUE(
      assert_almost_equal(out_oct1_no_switch, out_oct1_with_switch, 1e-5f));
}

TEST_F(JaggedTest, StretchModifiesPattern)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_s1 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.f, 25.f, 1.f);
  Array out_s2 = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.f, 25.f, 2.f);
  Array out_s05 =
      gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.f, 25.f, 0.5f);

  EXPECT_FALSE(assert_almost_equal(out_s1, out_s2, 1e-3f));
  EXPECT_FALSE(assert_almost_equal(out_s1, out_s05, 1e-3f));
  EXPECT_FALSE(assert_almost_equal(out_s2, out_s05, 1e-3f));
}

TEST_F(JaggedTest, StretchClampsNonPositive)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out = gpu::jagged(input, 6.f, 0.2f, 1, {0.5f, 0.5f}, 1.f, 0.f, 0.f);

  for (float v : out.vector)
  {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST_F(JaggedTest, FbmStretchAndDecayModulatePattern)
{
  glm::ivec2 shape = {64, 64};
  Array      input = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);

  Array out_s1 = gpu::jagged_fbm(input,
                                 6.f,
                                 0.2f,
                                 1,
                                 4,
                                 0.5f,
                                 2.f,
                                 false,
                                 {0.5f, 0.5f},
                                 1.f,
                                 20.f,
                                 1.f,
                                 0.f);
  Array out_s2_no_decay = gpu::jagged_fbm(input,
                                          6.f,
                                          0.2f,
                                          1,
                                          4,
                                          0.5f,
                                          2.f,
                                          false,
                                          {0.5f, 0.5f},
                                          1.f,
                                          20.f,
                                          2.5f,
                                          0.f);
  Array out_s2_decay = gpu::jagged_fbm(input,
                                       6.f,
                                       0.2f,
                                       1,
                                       4,
                                       0.5f,
                                       2.f,
                                       false,
                                       {0.5f, 0.5f},
                                       1.f,
                                       20.f,
                                       2.5f,
                                       0.5f);

  EXPECT_FALSE(assert_almost_equal(out_s1, out_s2_no_decay, 1e-3f));
  EXPECT_FALSE(assert_almost_equal(out_s2_no_decay, out_s2_decay, 1e-3f));
}
