/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include "highmap/array.hpp"
#include "highmap/primitives.hpp"

#include <gtest/gtest.h>

namespace hmap
{

TEST(NoiseStretch, CpuIsotropicPreserved)
{
  const glm::ivec2 shape = {64, 64};
  const glm::vec2  kw = {4.f, 4.f};
  const uint       seed = 42;

  Array z0 = noise(NoiseType::PERLIN, shape, kw, seed);
  Array z1 = noise(NoiseType::PERLIN,
                   shape,
                   kw,
                   seed,
                   nullptr,
                   nullptr,
                   {0.f, 1.f, 0.f, 1.f},
                   37.f,
                   1.f);
  EXPECT_EQ(z0.vector, z1.vector);

  Array f0 = noise_fbm(NoiseType::PERLIN, shape, kw, seed);
  Array f1 = noise_fbm(NoiseType::PERLIN,
                       shape,
                       kw,
                       seed,
                       8,
                       0.7f,
                       0.5f,
                       2.f,
                       nullptr,
                       nullptr,
                       nullptr,
                       {0.f, 1.f, 0.f, 1.f},
                       37.f,
                       1.f,
                       0.5f);
  EXPECT_EQ(f0.vector, f1.vector);
}

TEST(NoiseStretch, CpuDirectionalMatchesAxisScaling)
{
  const glm::ivec2 shape = {64, 64};
  const glm::vec2  kw = {4.f, 4.f};
  const uint       seed = 42;

  // stretch = 2 along angle = 0 deg should match halving kw.x
  Array z_ref_x = noise(NoiseType::PERLIN, shape, {2.f, 4.f}, seed);
  Array z_str_x = noise(NoiseType::PERLIN,
                        shape,
                        kw,
                        seed,
                        nullptr,
                        nullptr,
                        {0.f, 1.f, 0.f, 1.f},
                        0.f,
                        2.f);

  for (size_t i = 0; i < z_ref_x.vector.size(); ++i)
    EXPECT_NEAR(z_ref_x.vector[i], z_str_x.vector[i], 1e-5f);

  // stretch = 2 along angle = 90 deg should match halving kw.y
  Array z_ref_y = noise(NoiseType::PERLIN, shape, {4.f, 2.f}, seed);
  Array z_str_y = noise(NoiseType::PERLIN,
                        shape,
                        kw,
                        seed,
                        nullptr,
                        nullptr,
                        {0.f, 1.f, 0.f, 1.f},
                        90.f,
                        2.f);

  for (size_t i = 0; i < z_ref_y.vector.size(); ++i)
    EXPECT_NEAR(z_ref_y.vector[i], z_str_y.vector[i], 1e-5f);
}

TEST(NoiseStretch, CpuOctaveDecay)
{
  const glm::ivec2 shape = {64, 64};
  const glm::vec2  kw = {4.f, 4.f};
  const uint       seed = 42;

  Array f_no_decay = noise_fbm(NoiseType::PERLIN,
                               shape,
                               kw,
                               seed,
                               4,
                               0.7f,
                               0.5f,
                               2.f,
                               nullptr,
                               nullptr,
                               nullptr,
                               {0.f, 1.f, 0.f, 1.f},
                               45.f,
                               3.f,
                               0.f);
  Array f_with_decay = noise_fbm(NoiseType::PERLIN,
                                 shape,
                                 kw,
                                 seed,
                                 4,
                                 0.7f,
                                 0.5f,
                                 2.f,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 {0.f, 1.f, 0.f, 1.f},
                                 45.f,
                                 3.f,
                                 0.5f);

  EXPECT_NE(f_no_decay.vector, f_with_decay.vector);

  // also verify other fractal noise variants compile and run with stretch
  Array iq = noise_iq(NoiseType::PERLIN,
                      shape,
                      kw,
                      seed,
                      4,
                      0.7f,
                      0.5f,
                      2.f,
                      0.05f,
                      nullptr,
                      nullptr,
                      nullptr,
                      {0.f, 1.f, 0.f, 1.f},
                      30.f,
                      2.f,
                      0.5f);
  EXPECT_EQ(iq.shape, shape);
}

TEST(NoiseStretch, GpuIsotropicAndDirectional)
{
  const glm::ivec2 shape = {64, 64};
  const glm::vec2  kw = {4.f, 4.f};
  const uint       seed = 42;

  Array g0 = gpu::noise(NoiseType::PERLIN, shape, kw, seed);
  Array g1 = gpu::noise(NoiseType::PERLIN,
                        shape,
                        kw,
                        seed,
                        nullptr,
                        nullptr,
                        {0.f, 1.f, 0.f, 1.f},
                        {0, 0},
                        37.f,
                        1.f);
  EXPECT_EQ(g0.vector, g1.vector);

  Array g_ref_x = gpu::noise(NoiseType::PERLIN, shape, {2.f, 4.f}, seed);
  Array g_str_x = gpu::noise(NoiseType::PERLIN,
                             shape,
                             kw,
                             seed,
                             nullptr,
                             nullptr,
                             {0.f, 1.f, 0.f, 1.f},
                             {0, 0},
                             0.f,
                             2.f);
  for (size_t i = 0; i < g_ref_x.vector.size(); ++i)
    EXPECT_NEAR(g_ref_x.vector[i], g_str_x.vector[i], 1e-5f);

  Array gf0 = gpu::noise_fbm(NoiseType::PERLIN, shape, kw, seed);
  Array gf1 = gpu::noise_fbm(NoiseType::PERLIN,
                             shape,
                             kw,
                             seed,
                             8,
                             0.7f,
                             0.5f,
                             2.f,
                             nullptr,
                             nullptr,
                             nullptr,
                             {0.f, 1.f, 0.f, 1.f},
                             {0, 0},
                             37.f,
                             1.f,
                             0.5f);
  EXPECT_EQ(gf0.vector, gf1.vector);

  Array gf_decay = gpu::noise_fbm(NoiseType::PERLIN,
                                  shape,
                                  kw,
                                  seed,
                                  4,
                                  0.7f,
                                  0.5f,
                                  2.f,
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  {0.f, 1.f, 0.f, 1.f},
                                  {0, 0},
                                  45.f,
                                  3.f,
                                  0.5f);
  EXPECT_NE(gf0.vector, gf_decay.vector);
}

TEST(NoiseStretch, AllNoiseTypesCpuAndGpu)
{
  const glm::ivec2             shape = {32, 32};
  const glm::vec2              kw = {4.f, 4.f};
  const uint                   seed = 42;
  const std::vector<NoiseType> types = {NoiseType::PERLIN,
                                        NoiseType::PERLIN_BILLOW,
                                        NoiseType::PERLIN_HALF,
                                        NoiseType::SIMPLEX2,
                                        NoiseType::SIMPLEX2S,
                                        NoiseType::VALUE,
                                        NoiseType::VALUE_CUBIC,
                                        NoiseType::VALUE_LINEAR,
                                        NoiseType::WORLEY,
                                        NoiseType::WORLEY_DOUBLE,
                                        NoiseType::WORLEY_VALUE};

  for (NoiseType nt : types)
  {
    Array c_n = noise(nt,
                      shape,
                      kw,
                      seed,
                      nullptr,
                      nullptr,
                      {0.f, 1.f, 0.f, 1.f},
                      30.f,
                      2.f);
    Array c_f = noise_fbm(nt,
                          shape,
                          kw,
                          seed,
                          4,
                          0.7f,
                          0.5f,
                          2.f,
                          nullptr,
                          nullptr,
                          nullptr,
                          {0.f, 1.f, 0.f, 1.f},
                          30.f,
                          2.f,
                          0.5f);
    Array g_n = gpu::noise(nt,
                           shape,
                           kw,
                           seed,
                           nullptr,
                           nullptr,
                           {0.f, 1.f, 0.f, 1.f},
                           {0, 0},
                           30.f,
                           2.f);
    Array g_f = gpu::noise_fbm(nt,
                               shape,
                               kw,
                               seed,
                               4,
                               0.7f,
                               0.5f,
                               2.f,
                               nullptr,
                               nullptr,
                               nullptr,
                               {0.f, 1.f, 0.f, 1.f},
                               {0, 0},
                               30.f,
                               2.f,
                               0.5f);

    EXPECT_EQ(c_n.shape, shape);
    EXPECT_EQ(c_f.shape, shape);
    EXPECT_EQ(g_n.shape, shape);
    EXPECT_EQ(g_f.shape, shape);
  }
}

TEST(NoiseStretch, CpuCellWiseAngle)
{
  const glm::ivec2 shape = {64, 64};
  const glm::vec2  kw = {4.f, 4.f};
  const uint       seed = 42;

  // stretch == 1.f with p_angle must remain isotropic
  Array angle_map(shape, 45.f);
  Array z0 = noise(NoiseType::PERLIN, shape, kw, seed);
  Array z_iso = noise(NoiseType::PERLIN,
                      shape,
                      kw,
                      seed,
                      nullptr,
                      nullptr,
                      UvRect::unit(),
                      0.f,
                      1.f,
                      &angle_map);
  EXPECT_EQ(z0.vector, z_iso.vector);

  // uniform canonical bin angle via p_angle matches scalar angle
  Array z_scalar = noise(NoiseType::PERLIN,
                         shape,
                         kw,
                         seed,
                         nullptr,
                         nullptr,
                         UvRect::unit(),
                         45.f,
                         2.f);
  Array z_cell = noise(NoiseType::PERLIN,
                       shape,
                       kw,
                       seed,
                       nullptr,
                       nullptr,
                       UvRect::unit(),
                       0.f,
                       2.f,
                       &angle_map);
  for (size_t i = 0; i < z_scalar.vector.size(); ++i)
    EXPECT_NEAR(z_scalar.vector[i], z_cell.vector[i], 1e-5f);

  // additive angle + p_angle semantics
  Array angle_30(shape, 30.f);
  Array angle_45(shape, 45.f);
  Array f_add1 = noise_fbm(NoiseType::PERLIN,
                           shape,
                           kw,
                           seed,
                           4,
                           0.7f,
                           0.5f,
                           2.f,
                           nullptr,
                           nullptr,
                           nullptr,
                           UvRect::unit(),
                           15.f,
                           2.f,
                           0.f,
                           &angle_30);
  Array f_add2 = noise_fbm(NoiseType::PERLIN,
                           shape,
                           kw,
                           seed,
                           4,
                           0.7f,
                           0.5f,
                           2.f,
                           nullptr,
                           nullptr,
                           nullptr,
                           UvRect::unit(),
                           0.f,
                           2.f,
                           0.f,
                           &angle_45);
  for (size_t i = 0; i < f_add1.vector.size(); ++i)
    EXPECT_NEAR(f_add1.vector[i], f_add2.vector[i], 1e-5f);

  // spatially varying angle field
  Array angle_grad(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      angle_grad(i, j) = 180.f * static_cast<float>(i) /
                         static_cast<float>(shape.x - 1);

  Array f_var = noise_fbm(NoiseType::PERLIN,
                          shape,
                          kw,
                          seed,
                          4,
                          0.7f,
                          0.5f,
                          2.f,
                          nullptr,
                          nullptr,
                          nullptr,
                          UvRect::unit(),
                          0.f,
                          2.5f,
                          0.f,
                          &angle_grad);
  EXPECT_NE(f_var.vector, f_add2.vector);

  // shape mismatch safety check
  Array bad_angle({16, 16}, 45.f);
  Array z_bad = noise(NoiseType::PERLIN,
                      shape,
                      kw,
                      seed,
                      nullptr,
                      nullptr,
                      UvRect::unit(),
                      0.f,
                      2.f,
                      &bad_angle);
  EXPECT_EQ(z_bad.shape, shape);

  // non-canonical midpoint angle (33.75 deg) exercises cos/sin blending
  Array angle_mid(shape, 33.75f);
  Array angle_225(shape, 22.5f);
  Array z_mid = noise(NoiseType::PERLIN,
                      shape,
                      kw,
                      seed,
                      nullptr,
                      nullptr,
                      UvRect::unit(),
                      0.f,
                      2.f,
                      &angle_mid);
  Array z_b1 = noise(NoiseType::PERLIN,
                     shape,
                     kw,
                     seed,
                     nullptr,
                     nullptr,
                     UvRect::unit(),
                     0.f,
                     2.f,
                     &angle_225);
  EXPECT_NE(z_mid.vector, z_b1.vector);
  EXPECT_NE(z_mid.vector, z_cell.vector);

  // negative and >= 180 deg angles wrap mod 180
  Array angle_neg(shape, -135.f);
  Array angle_wrap(shape, 225.f);
  Array z_neg = noise(NoiseType::PERLIN,
                      shape,
                      kw,
                      seed,
                      nullptr,
                      nullptr,
                      UvRect::unit(),
                      0.f,
                      2.f,
                      &angle_neg);
  Array z_wrap = noise(NoiseType::PERLIN,
                       shape,
                       kw,
                       seed,
                       nullptr,
                       nullptr,
                       UvRect::unit(),
                       0.f,
                       2.f,
                       &angle_wrap);
  for (size_t i = 0; i < z_cell.vector.size(); ++i)
  {
    EXPECT_NEAR(z_cell.vector[i], z_neg.vector[i], 1e-5f);
    EXPECT_NEAR(z_cell.vector[i], z_wrap.vector[i], 1e-5f);
  }

  // non-square shape
  const glm::ivec2 rect_shape = {64, 48};
  Array            rect_angle(rect_shape, 33.75f);
  Array            z_rect = noise(NoiseType::PERLIN,
                       rect_shape,
                       kw,
                       seed,
                       nullptr,
                       nullptr,
                       UvRect::unit(),
                       0.f,
                       2.f,
                       &rect_angle);
  EXPECT_EQ(z_rect.shape, rect_shape);
}

TEST(NoiseStretch, GpuCellWiseAngle)
{
  const glm::ivec2 shape = {64, 64};
  const glm::vec2  kw = {4.f, 4.f};
  const uint       seed = 42;

  Array angle_map(shape, 45.f);
  Array g_scalar = gpu::noise(NoiseType::PERLIN,
                              shape,
                              kw,
                              seed,
                              nullptr,
                              nullptr,
                              UvRect::unit(),
                              {0, 0},
                              45.f,
                              2.f);
  Array g_cell = gpu::noise(NoiseType::PERLIN,
                            shape,
                            kw,
                            seed,
                            nullptr,
                            nullptr,
                            UvRect::unit(),
                            {0, 0},
                            0.f,
                            2.f,
                            &angle_map);
  for (size_t i = 0; i < g_scalar.vector.size(); ++i)
    EXPECT_NEAR(g_scalar.vector[i], g_cell.vector[i], 1e-5f);

  // additive angle + p_angle semantics on GPU
  Array angle_30(shape, 30.f);
  Array gf_add1 = gpu::noise_fbm(NoiseType::PERLIN,
                                 shape,
                                 kw,
                                 seed,
                                 4,
                                 0.7f,
                                 0.5f,
                                 2.f,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 UvRect::unit(),
                                 {0, 0},
                                 15.f,
                                 2.f,
                                 0.f,
                                 &angle_30);
  Array gf_add2 = gpu::noise_fbm(NoiseType::PERLIN,
                                 shape,
                                 kw,
                                 seed,
                                 4,
                                 0.7f,
                                 0.5f,
                                 2.f,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 UvRect::unit(),
                                 {0, 0},
                                 0.f,
                                 2.f,
                                 0.f,
                                 &angle_map);
  for (size_t i = 0; i < gf_add1.vector.size(); ++i)
    EXPECT_NEAR(gf_add1.vector[i], gf_add2.vector[i], 1e-5f);

  // spatially varying angle field on GPU noise_fbm and noise_slope
  Array angle_grad(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      angle_grad(i, j) = 180.f * static_cast<float>(i) /
                         static_cast<float>(shape.x - 1);

  Array gf_var = gpu::noise_fbm(NoiseType::PERLIN,
                                shape,
                                kw,
                                seed,
                                4,
                                0.7f,
                                0.5f,
                                2.f,
                                nullptr,
                                nullptr,
                                nullptr,
                                UvRect::unit(),
                                {0, 0},
                                0.f,
                                2.5f,
                                0.f,
                                &angle_grad);
  EXPECT_NE(gf_var.vector, gf_add2.vector);

  Array gs_var = gpu::noise_slope(NoiseType::PERLIN,
                                  shape,
                                  kw,
                                  seed,
                                  4,
                                  0.7f,
                                  0.5f,
                                  2.f,
                                  0.5f,
                                  2.f,
                                  0.5f,
                                  0.f,
                                  0.f,
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  UvRect::unit(),
                                  {0, 0},
                                  0.f,
                                  2.5f,
                                  0.f,
                                  &angle_grad);
  Array gs_iso = gpu::noise_slope(NoiseType::PERLIN,
                                  shape,
                                  kw,
                                  seed,
                                  4,
                                  0.7f,
                                  0.5f,
                                  2.f,
                                  0.5f,
                                  2.f,
                                  0.5f,
                                  0.f,
                                  0.f,
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  UvRect::unit(),
                                  {0, 0},
                                  0.f,
                                  1.f,
                                  0.f,
                                  &angle_grad);
  EXPECT_EQ(gs_var.shape, shape);
  EXPECT_NE(gs_var.vector, gs_iso.vector);
}

} // namespace hmap
