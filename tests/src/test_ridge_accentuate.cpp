#include <cmath>
#include <limits>
#include <random>

#include "highmap/filters.hpp"
#include "highmap/internal/assert.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/primitives.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(RidgeAccentuate, ConstantFieldPreserved)
{
  Array input = Array({{2, 2, 2}, {2, 2, 2}, {2, 2, 2}});

  Array cpu = input;
  ridge_accentuate(cpu, 0.1f, 1);

  EXPECT_TRUE(assert_almost_equal(cpu, input));
}

TEST(RidgeAccentuate, IdentityWhenStrengthZero)
{
  Array input = Array({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});

  Array cpu = input;
  ridge_accentuate(cpu, 0.f, 1);

  EXPECT_TRUE(assert_almost_equal(cpu, input));
}

TEST(RidgeAccentuate, SmallGridUntouched)
{
  Array input = Array({{1.f, 2.f}, {3.f, 4.f}});

  Array cpu = input;
  ridge_accentuate(cpu, 0.1f, 0);

  EXPECT_TRUE(assert_almost_equal(cpu, input));
}

TEST(RidgeAccentuate, PlanarSlopeUntouched)
{
  const int nx = 33;
  const int ny = 33;
  Array     input(glm::ivec2(nx, ny));

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float y = static_cast<float>(j) / static_cast<float>(ny - 1);
      input(i, j) = 0.6f * x + 0.4f * y;
    }

  Array fwd = input;
  Array rev = input;

  ridge_accentuate(fwd, 0.1f, 0, false);
  ridge_accentuate(rev, 0.1f, 0, true);

  EXPECT_TRUE(assert_almost_equal(fwd, input, 1e-6f));
  EXPECT_TRUE(assert_almost_equal(rev, input, 1e-6f));
}

TEST(RidgeAccentuate, RidgeSharpeningOnGaussianPeak)
{
  // smooth 1D convex ridge along X (constant in Y)
  const int nx = 33;
  const int ny = 33;
  Array     input(glm::ivec2(nx, ny));

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float dx = (x - 0.5f) / 0.2f;
      input(i, j) = std::exp(-0.5f * dx * dx);
    }

  Array res = input;
  ridge_accentuate(res, 0.1f, 0);

  // peak at center should remain pinned at max height (1.0)
  EXPECT_NEAR(res(nx / 2, ny / 2), 1.f, 1e-5f);

  // convex shoulders drop downward toward planar facets
  int left_slope = nx / 2 - 4;
  EXPECT_LT(res(left_slope, ny / 2), input(left_slope, ny / 2));

  // sharper negative second derivative at the crest
  float lap_in = input(nx / 2 + 1, ny / 2) - 2.f * input(nx / 2, ny / 2) +
                 input(nx / 2 - 1, ny / 2);
  float lap_res = res(nx / 2 + 1, ny / 2) - 2.f * res(nx / 2, ny / 2) +
                  res(nx / 2 - 1, ny / 2);
  EXPECT_LT(lap_res, lap_in);

  // monotone downward pinching everywhere (discrete maximum principle)
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      EXPECT_FALSE(std::isnan(res(i, j)));
      EXPECT_LE(res(i, j), input(i, j) + 1e-6f);
    }
}

TEST(RidgeAccentuate, MeshSizeIndependence)
{
  // applying the filter at different grid resolutions (65x65 vs 257x257)
  // should produce consistent sharpened elevations at matching normalized
  // coordinates
  auto make_ridge = [](int n)
  {
    Array z(glm::ivec2(n, n));
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
      {
        float dx = (static_cast<float>(i) / static_cast<float>(n - 1) - 0.5f) /
                   0.22f;
        z(i, j) = std::exp(-0.5f * dx * dx);
      }
    return z;
  };

  const int n_low = 65;
  const int n_high = 257;

  Array z_low_in = make_ridge(n_low);
  Array z_low = z_low_in;
  Array z_high = make_ridge(n_high);

  float strength = 0.05f;

  ridge_accentuate(z_low, strength, 0);
  ridge_accentuate(z_high, strength, 0);

  // ensure the filter actually sharpened the convex ridge shoulders
  int shoulder_low = static_cast<int>(std::round(0.375f * (n_low - 1)));
  EXPECT_LT(z_low(shoulder_low, n_low / 2),
            z_low_in(shoulder_low, n_low / 2) - 1e-2f);

  // sample at exact matching normalized points across the ridge
  for (float u : {0.25f, 0.375f, 0.5f, 0.625f, 0.75f})
  {
    int i_low = static_cast<int>(std::round(u * (n_low - 1)));
    int i_high = static_cast<int>(std::round(u * (n_high - 1)));

    float val_low = z_low(i_low, n_low / 2);
    float val_high = z_high(i_high, n_high / 2);

    EXPECT_NEAR(val_low, val_high, 0.02f);
  }
}

TEST(RidgeAccentuate, MaskSupport)
{
  const int nx = 33;
  const int ny = 33;
  Array     input(glm::ivec2(nx, ny));
  Array     mask(glm::ivec2(nx, ny), 0.f);

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float dx = x - 0.5f;
      input(i, j) = std::max(0.f, 1.f - 4.f * dx * dx);
      if (j >= ny / 2) mask(i, j) = 1.f;
    }

  Array res = input;
  ridge_accentuate(res, &mask, 0.1f, 0);

  // unmasked half (j < ny / 2) should remain unchanged
  for (int j = 0; j < ny / 4; ++j)
    for (int i = 0; i < nx; ++i)
      EXPECT_NEAR(res(i, j), input(i, j), 1e-5f);

  // masked half should be sharpened on convex slopes
  int left_slope = nx / 2 - 4;
  EXPECT_LT(res(left_slope, 3 * ny / 4), input(left_slope, 3 * ny / 4));
}

TEST(RidgeAccentuate, ReverseFormsValleys)
{
  const int nx = 33;
  const int ny = 33;
  Array     input(glm::ivec2(nx, ny));

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float dx = (x - 0.5f) / 0.2f;
      input(i, j) = 1.f - std::exp(-0.5f * dx * dx);
    }

  Array res = input;
  ridge_accentuate(res, 0.1f, 0, true); // reverse = true

  // valley thalweg at center remains pinned at minimum height (0.0)
  EXPECT_NEAR(res(nx / 2, ny / 2), 0.f, 1e-5f);

  // concave valley shoulders pinch upward into sharper V walls
  int left_slope = nx / 2 - 4;
  EXPECT_GT(res(left_slope, ny / 2), input(left_slope, ny / 2));

  // monotone upward pinching everywhere (discrete minimum principle)
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      EXPECT_FALSE(std::isnan(res(i, j)));
      EXPECT_GE(res(i, j), input(i, j) - 1e-6f);
    }
}

TEST(RidgeAccentuate, NegativeStrengthMatchesReverse)
{
  const int nx = 33;
  const int ny = 33;
  Array     input(glm::ivec2(nx, ny));

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float dx = (x - 0.5f) / 0.2f;
      input(i, j) = 1.f - std::exp(-0.5f * dx * dx);
    }

  Array a = input;
  Array b = input;

  ridge_accentuate(a, -0.05f, 0, false);
  ridge_accentuate(b, 0.05f, 0, true);

  EXPECT_TRUE(assert_almost_equal(a, b, 1e-6f));
}

TEST(RidgeAccentuate, LargeIrPreservesFineDetail)
{
  const int nx = 128;
  const int ny = 128;
  Array     input(glm::ivec2(nx, ny));

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float dx = (x - 0.5f) / 0.22f;
      float m = std::exp(-0.5f * dx * dx);
      float fine = 0.03f * std::sin(2.f * 3.14159265f * 16.f * x);
      input(i, j) = m + fine;
    }

  Array res = input;
  ridge_accentuate(res, 0.05f, 16);

  // macro ridge shoulders should sharpen downward while preserving fine ripples
  auto local_hf_energy = [&](const Array &a)
  {
    float e = 0.f;
    for (int i = 2; i < nx - 2; ++i)
    {
      float d2 = a(i + 1, ny / 2) - 2.f * a(i, ny / 2) + a(i - 1, ny / 2);
      e += d2 * d2;
    }
    return e;
  };

  float hf_in = local_hf_energy(input);
  float hf_res = local_hf_energy(res);

  // fine high-frequency detail must not be wiped out by large ir
  EXPECT_GT(hf_res, 0.8f * hf_in);

  // macro shoulder should still drop downward
  int shoulder = static_cast<int>(std::round(0.35f * (nx - 1)));
  EXPECT_LT(res(shoulder, ny / 2), input(shoulder, ny / 2) - 1e-3f);
}

TEST(RidgeAccentuate, SmallIrSharpensMacroRidgeDespiteNoise)
{
  std::mt19937                          rng(123);
  std::uniform_real_distribution<float> dist(-0.015f, 0.015f);
  const int                             nx = 128;
  const int                             ny = 128;
  Array                                 input(glm::ivec2(nx, ny));

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      float dx = (x - 0.5f) / 0.22f;
      input(i, j) = std::exp(-0.5f * dx * dx) + dist(rng);
    }

  Array res = input;
  ridge_accentuate(res, 0.05f, 0);

  // average along Y on the shoulder to measure macro ridge pinching
  int   shoulder = static_cast<int>(std::round(0.35f * (nx - 1)));
  float mean_in = 0.f;
  float mean_res = 0.f;
  for (int j = 8; j < ny - 8; ++j)
  {
    mean_in += input(shoulder, j);
    mean_res += res(shoulder, j);
  }
  mean_in /= static_cast<float>(ny - 16);
  mean_res /= static_cast<float>(ny - 16);

  EXPECT_LT(mean_res, mean_in - 1e-2f);
}

TEST(RidgeAccentuate_CPU_GPU, RandomFieldsEquivalence)
{
  hmap::gpu::init_opencl();

  std::mt19937                          rng(42);
  std::uniform_real_distribution<float> dist(0.f, 1.f);

  const int nx = 64;
  const int ny = 64;

  for (int test = 0; test < 4; ++test)
  {
    Array input(glm::ivec2(nx, ny));

    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        input(i, j) = dist(rng);

    Array cpu = input;
    Array gpu = input;

    float strength = 0.05f + 0.05f * dist(rng);
    int   ir = (test % 2 == 0) ? 0 : 4;
    bool  reverse = (test >= 2);

    ridge_accentuate(cpu, strength, ir, reverse);
    gpu::ridge_accentuate(gpu, strength, ir, reverse);

    EXPECT_TRUE(assert_almost_equal(cpu, gpu, 1e-2f));
  }
}

TEST(RidgeAccentuate_CPU_GPU, NonSquareAndEdgeCases)
{
  hmap::gpu::init_opencl();

  const glm::ivec2 shape = {96, 48};
  Array            input = noise_fbm(NoiseType::PERLIN, shape, {3.f, 2.f}, 9);

  // non-finite strength leaves terrain untouched
  Array nan_arr = input;
  Array inf_arr = input;
  ridge_accentuate(nan_arr, std::numeric_limits<float>::quiet_NaN(), 0);
  gpu::ridge_accentuate(inf_arr, std::numeric_limits<float>::infinity(), 0);
  EXPECT_TRUE(assert_almost_equal(nan_arr, input, 1e-6f));
  EXPECT_TRUE(assert_almost_equal(inf_arr, input, 1e-6f));

  // negative ir treated identically to ir = 0
  Array neg_ir = input;
  Array zero_ir = input;
  ridge_accentuate(neg_ir, 0.1f, -5);
  ridge_accentuate(zero_ir, 0.1f, 0);
  EXPECT_TRUE(assert_almost_equal(neg_ir, zero_ir, 1e-6f));

  // non-square CPU/GPU equivalence with mask
  Array mask(shape, 0.f);
  for (int j = 0; j < shape.y; ++j)
    for (int i = shape.x / 2; i < shape.x; ++i)
      mask(i, j) = 1.f;

  Array cpu = input;
  Array gpu = input;
  ridge_accentuate(cpu, &mask, 0.2f, 2, false);
  gpu::ridge_accentuate(gpu, &mask, 0.2f, 2, false);

  EXPECT_TRUE(assert_almost_equal(cpu, gpu, 1e-2f));

  // unmasked left half remains unchanged
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x / 2; ++i)
      EXPECT_NEAR(gpu(i, j), input(i, j), 1e-5f);
}
