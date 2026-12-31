/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <cmath>

#include "highmap.hpp"

#include <gtest/gtest.h>

using namespace hmap;

namespace
{

float compute_rmse(const Array &a, const Array &b)
{
  double    sum_sq = 0.0;
  const int n = a.size();

  for (int k = 0; k < n; ++k)
  {
    const double d = static_cast<double>(a.vector[k]) -
                     static_cast<double>(b.vector[k]);
    sum_sq += d * d;
  }

  return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(n)));
}

float compute_fv_laplacian_at(const Array &h, int i, int j)
{
  const int   nx = h.shape.x;
  const int   ny = h.shape.y;
  const float c = h(i, j);
  float       lap = 0.f;

  if (i + 1 < nx) lap += h(i + 1, j) - c;
  if (i > 0) lap += h(i - 1, j) - c;
  if (j + 1 < ny) lap += h(i, j + 1) - c;
  if (j > 0) lap += h(i, j - 1) - c;

  return lap;
}

float compute_screened_residual_rms(const Array &h,
                                    const Array &rhs,
                                    const Array *p_elev,
                                    const Array *p_mask,
                                    float        stiffness,
                                    bool         fix_borders)
{
  const int nx = h.shape.x;
  const int ny = h.shape.y;
  double    sum_sq = 0.0;

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const bool is_border = fix_borders &&
                             (i == 0 || i == nx - 1 || j == 0 || j == ny - 1);
      const float m = p_mask ? std::clamp((*p_mask)(i, j), 0.f, 1.f) : 0.f;

      if (is_border || m >= 1.f - 1e-4f) continue;

      const float lap = compute_fv_laplacian_at(h, i, j);
      float       screen = 0.f;

      if (m > 0.f && stiffness > 0.f)
      {
        const float sigma = stiffness * (m / (1.f - m));
        const float e = p_elev ? (*p_elev)(i, j) : 0.f;
        screen = sigma * (h(i, j) - e);
      }

      const double r = static_cast<double>(rhs(i, j)) -
                       static_cast<double>(lap - screen);
      sum_sq += r * r;
    }

  return static_cast<float>(std::sqrt(sum_sq / static_cast<double>(nx * ny)));
}

} // namespace

TEST(GradientReconstruction, LinearRampPureNeumann)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const float      a = 0.015f;
  const float      b = -0.025f;

  Array gx(shape, a);
  Array gy(shape, b);

  Array h = gpu::reconstruct_from_gradients(gx, gy);

  Array expected(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      expected(i, j) = a * static_cast<float>(i) + b * static_cast<float>(j);

  expected -= expected.mean();

  EXPECT_EQ(h.shape, shape);
  EXPECT_NEAR(h.mean(), 0.f, 1e-4f);
  EXPECT_LT(compute_rmse(h, expected), 1e-3f);
}

TEST(GradientReconstruction, RoundTripSmoothTerrainBorderDirichlet)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  Array            z(shape);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float x = static_cast<float>(i) / static_cast<float>(shape.x - 1);
      const float y = static_cast<float>(j) / static_cast<float>(shape.y - 1);
      z(i, j) = 0.5f * std::sin(2.f * static_cast<float>(M_PI) * x) *
                    std::cos(2.f * static_cast<float>(M_PI) * y) +
                0.3f * x - 0.2f * y;
    }

  Array gx = gradient_x(z);
  Array gy = gradient_y(z);

  Array h = gpu::reconstruct_from_gradients(gx,
                                            gy,
                                            &z,
                                            nullptr,
                                            nullptr,
                                            1.f,
                                            1.f,
                                            true);

  // exact Dirichlet border preservation
  for (int i = 0; i < shape.x; ++i)
  {
    EXPECT_NEAR(h(i, 0), z(i, 0), 1e-5f);
    EXPECT_NEAR(h(i, shape.y - 1), z(i, shape.y - 1), 1e-5f);
  }
  for (int j = 0; j < shape.y; ++j)
  {
    EXPECT_NEAR(h(0, j), z(0, j), 1e-5f);
    EXPECT_NEAR(h(shape.x - 1, j), z(shape.x - 1, j), 1e-5f);
  }

  EXPECT_LT(compute_rmse(h, z), 5e-3f);
}

TEST(GradientReconstruction, SparseDirichletCurvesAndGradients)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  Array            z_src = noise_fbm(NoiseType::PERLIN, shape, {3.f, 3.f}, 42);
  Array            gx = gradient_x(z_src);
  Array            gy = gradient_y(z_src);

  Array elev(shape, 0.f);
  Array mask(shape, 0.f);

  // 1-pixel ridge constraint along row 64 and coastline along row 16
  for (int i = 16; i < 112; ++i)
  {
    elev(i, 64) = 1.0f;
    mask(i, 64) = 1.0f;
    elev(i, 16) = 0.0f;
    mask(i, 16) = 1.0f;
  }

  Array h = gpu::reconstruct_from_gradients(gx, gy, &elev, &mask);

  for (int i = 16; i < 112; ++i)
  {
    EXPECT_NEAR(h(i, 64), 1.0f, 1e-5f);
    EXPECT_NEAR(h(i, 16), 0.0f, 1e-5f);
  }

  for (float v : h.vector)
    EXPECT_TRUE(std::isfinite(v));
}

TEST(GradientReconstruction, SoftElevationMaskAndStiffness)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            gx(shape, 0.02f);
  Array            gy(shape, 0.f);

  Array elev(shape, 0.f);
  Array mask(shape, 0.f);

  // pin left border hard, apply soft attraction to 0.0 in center patch
  for (int j = 0; j < shape.y; ++j)
  {
    elev(0, j) = 0.f;
    mask(0, j) = 1.f;
  }

  for (int j = 20; j < 44; ++j)
    for (int i = 20; i < 44; ++i)
    {
      elev(i, j) = 0.f;
      mask(i, j) = 0.5f;
    }

  Array h_weak = gpu::reconstruct_from_gradients(gx,
                                                 gy,
                                                 &elev,
                                                 &mask,
                                                 nullptr,
                                                 1.f,
                                                 0.01f);
  Array h_med =
      gpu::reconstruct_from_gradients(gx, gy, &elev, &mask, nullptr, 1.f, 0.5f);
  Array h_strong =
      gpu::reconstruct_from_gradients(gx, gy, &elev, &mask, nullptr, 1.f, 10.f);

  // stronger stiffness pulls center closer to target elevation 0
  EXPECT_GT(std::abs(h_weak(32, 32)), std::abs(h_med(32, 32)));
  EXPECT_GT(std::abs(h_med(32, 32)), std::abs(h_strong(32, 32)));

  // hard border stays exact in all cases
  EXPECT_NEAR(h_weak(0, 32), 0.f, 1e-5f);
  EXPECT_NEAR(h_strong(0, 32), 0.f, 1e-5f);
}

TEST(GradientReconstruction, GradientMaskHarmonicOutside)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            gx(shape, 0.05f);
  Array            gy(shape, 0.f);
  Array            gmask(shape, 0.f);

  // localized gradient stamp in center box
  for (int j = 24; j < 40; ++j)
    for (int i = 24; i < 40; ++i)
      gmask(i, j) = 1.f;

  Array elev(shape, 0.f);

  Array h = gpu::reconstruct_from_gradients(gx,
                                            gy,
                                            &elev,
                                            nullptr,
                                            &gmask,
                                            1.f,
                                            1.f,
                                            true);

  // outside the stamp (well away from box boundary), Laplacian is ~0
  EXPECT_NEAR(compute_fv_laplacian_at(h, 10, 10), 0.f, 1e-4f);
  EXPECT_NEAR(compute_fv_laplacian_at(h, 54, 54), 0.f, 1e-4f);

  // inside the stamp, terrain ramps up in +x direction
  EXPECT_GT(h(36, 32), h(28, 32));
}

TEST(GradientReconstruction, NullGradientsPureHarmonicAndSingleAxis)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            elev(shape, 0.f);
  Array            mask(shape, 0.f);

  // left border = 0, right border = 1 -> harmonic solution is linear ramp in x
  for (int j = 0; j < shape.y; ++j)
  {
    elev(0, j) = 0.f;
    mask(0, j) = 1.f;
    elev(shape.x - 1, j) = 1.f;
    mask(shape.x - 1, j) = 1.f;
  }

  Array h_harm = gpu::reconstruct_from_gradients(nullptr,
                                                 nullptr,
                                                 &elev,
                                                 &mask);

  for (int i = 0; i < shape.x; ++i)
  {
    const float expected = static_cast<float>(i) /
                           static_cast<float>(shape.x - 1);
    EXPECT_NEAR(h_harm(i, 32), expected, 2e-3f);
  }

  // single-axis gradient (p_gx only, p_gy == nullptr)
  Array gx(shape, 0.01f);
  Array h_x = gpu::reconstruct_from_gradients(&gx, nullptr);

  EXPECT_GT(h_x(shape.x - 1, 32), h_x(0, 32));
  EXPECT_NEAR(h_x(32, 0), h_x(32, shape.y - 1), 1e-4f);
}

TEST(GradientReconstruction, ResolutionIndependentScaleAndSlopeAspect)
{
  gpu::init_opencl();

  // world-space constant slope = 1.0 over [0, 1] -> height span = 1.0
  Array slope64({64, 64}, 1.f);
  Array aspect64({64, 64}, 0.f);
  Array gx64, gy64;
  gradients_from_slope_aspect(slope64, aspect64, gx64, gy64);

  Array h64 = gpu::reconstruct_from_gradients(gx64,
                                              gy64,
                                              nullptr,
                                              nullptr,
                                              nullptr,
                                              1.f / 64.f);

  Array slope128({128, 128}, 1.f);
  Array aspect128({128, 128}, 0.f);
  Array gx128, gy128;
  gradients_from_slope_aspect(slope128, aspect128, gx128, gy128);

  Array h128 = gpu::reconstruct_from_gradients(gx128,
                                               gy128,
                                               nullptr,
                                               nullptr,
                                               nullptr,
                                               1.f / 128.f);

  const float span64 = h64.max() - h64.min();
  const float span128 = h128.max() - h128.min();

  EXPECT_NEAR(span64, 63.f / 64.f, 2e-3f);
  EXPECT_NEAR(span128, 127.f / 128.f, 2e-3f);
}

TEST(GradientReconstruction, ArbitraryGridShapes)
{
  gpu::init_opencl();

  const std::vector<glm::ivec2> shapes = {{65, 65},
                                          {128, 64},
                                          {97, 53},
                                          {128, 128}};

  for (const auto &shape : shapes)
  {
    const float a = 0.02f;
    const float b = -0.01f;

    Array gx(shape, a);
    Array gy(shape, b);
    Array h = gpu::reconstruct_from_gradients(gx, gy);

    Array expected(shape);
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
        expected(i, j) = a * static_cast<float>(i) + b * static_cast<float>(j);

    expected -= expected.mean();

    EXPECT_EQ(h.shape, shape);
    EXPECT_LT(compute_rmse(h, expected), 2e-3f);
  }
}

TEST(GradientReconstruction, MultigridResidualConvergesRapidly)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {256, 256};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 101);
  Array            gx = gradient_x(z);
  Array            gy = gradient_y(z);
  Array            rhs = divergence_from_gradients_fv(gx, gy);

  Array elev(shape, 0.f);
  Array mask(shape, 0.f);

  // mixed hard Dirichlet + soft screened constraints
  for (int i = 32; i < 224; ++i)
  {
    elev(i, 128) = z(i, 128);
    mask(i, 128) = 1.f;
  }
  for (int j = 40; j < 80; ++j)
    for (int i = 40; i < 80; ++i)
    {
      elev(i, j) = z(i, j);
      mask(i, j) = 0.4f;
    }

  Array       h_zero(shape, 0.f);
  const float res_init = compute_screened_residual_rms(h_zero,
                                                       rhs,
                                                       &elev,
                                                       &mask,
                                                       1.f,
                                                       true);

  Array h(shape, 0.f);
  gpu::solve_poisson_multigrid(rhs, h, &elev, &mask, 1.f, true, 6, 3, 3, 1.2f);

  const float res_final = compute_screened_residual_rms(h,
                                                        rhs,
                                                        &elev,
                                                        &mask,
                                                        1.f,
                                                        true);

  EXPECT_LT(res_final, 1e-3f * res_init);
}

TEST(GradientReconstruction, BlendPoissonMultigridMaskedAndUnmasked)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  Array            z1 = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 11);
  Array            z2 = noise_fbm(NoiseType::PERLIN, shape, {6.f, 6.f}, 22);

  // 1. Identity test (unmasked): blending z1 with itself recovers z1
  Array z_id = gpu::blend_poisson_multigrid(z1, z1);
  EXPECT_LT(compute_rmse(z_id, z1), 1e-3f);

  // 2. Binary disk mask: exact z1 outside, matching L_fv[z2] inside
  Array mask(shape, 0.f);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float dx = static_cast<float>(i - 64);
      const float dy = static_cast<float>(j - 64);
      if (dx * dx + dy * dy <= 24.f * 24.f) mask(i, j) = 1.f;
    }

  Array blended = gpu::blend_poisson_multigrid(z1, z2, &mask);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      if (mask(i, j) == 0.f)
      {
        EXPECT_NEAR(blended(i, j), z1(i, j), 1e-5f);
      }
    }

  // interior of disk preserves z2's discrete Laplacian
  EXPECT_NEAR(compute_fv_laplacian_at(blended, 64, 64),
              compute_fv_laplacian_at(z2, 64, 64),
              1e-3f);

  // 3. Texture overload
  Texture t1(std::vector<Array>{z1, z2, z1});
  Texture t2(std::vector<Array>{z2, z1, z2});
  Texture tb = gpu::blend_poisson_multigrid(t1, t2, &mask);

  EXPECT_EQ(tb.num_channels(), 3);
  EXPECT_EQ(tb.shape, shape);
  EXPECT_NEAR(tb.channels[0](5, 5), z1(5, 5), 1e-5f);
}

TEST(GradientReconstruction, ValidationAndEdgeCases)
{
  gpu::init_opencl();

  // all null inputs -> empty
  EXPECT_EQ(gpu::reconstruct_from_gradients(nullptr, nullptr).size(), 0);

  // mismatched shapes -> empty
  Array a({32, 32}, 1.f);
  Array b({32, 16}, 1.f);
  EXPECT_EQ(gpu::reconstruct_from_gradients(a, b).size(), 0);
  EXPECT_EQ(gpu::blend_poisson_multigrid(a, b).size(), 0);

  // 1x1 degenerate array
  Array one({1, 1}, 0.f);
  Array elev_one({1, 1}, 3.5f);
  Array mask_one({1, 1}, 1.f);
  Array h_one = gpu::reconstruct_from_gradients(one, one, &elev_one, &mask_one);
  EXPECT_EQ(h_one.shape, glm::ivec2(1, 1));
  EXPECT_NEAR(h_one(0, 0), 3.5f, 1e-5f);
}
