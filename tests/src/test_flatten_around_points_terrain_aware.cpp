#include "highmap.hpp"

#include <gtest/gtest.h>

TEST(FlattenAroundPointsTerrainAware, FlatTerrainPlateau)
{
  hmap::Array z({65, 65}, 0.f);

  hmap::flatten_around_points_terrain_aware(z,
                                            {0.5f},
                                            {0.5f},
                                            {1.f},
                                            0.2f,
                                            1.f,
                                            2.f,
                                            -1.f,
                                            0.f);

  EXPECT_NEAR(z(32, 32), 1.f, 1e-5f);
  EXPECT_NEAR(z(0, 0), 0.f, 1e-6f);
}

TEST(FlattenAroundPointsTerrainAware, FollowsValley)
{
  // valley along y (low at x = 0.5), walls rising with |x - 0.5|
  const int   n = 65;
  hmap::Array z({n, n}, 0.f);

  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      z(i, j) = 4.f * std::abs(float(i) / float(n - 1) - 0.5f);

  hmap::Array mask;
  hmap::flatten_around_points_terrain_aware(z,
                                            {0.5f},
                                            {0.5f},
                                            {0.f},
                                            0.3f,
                                            5.f,
                                            20.f,
                                            -1.f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_SMOOTHSTEP,
                                            1.f,
                                            &mask);

  // reaches further along the valley than across it
  EXPECT_GT(mask(32, 32 + 12), mask(32 + 12, 32));
}

TEST(FlattenAroundPointsTerrainAware, OutsideBboxSeedIgnored)
{
  hmap::Array z({33, 33}, 2.f);

  hmap::flatten_around_points_terrain_aware(z, {2.f}, {2.f}, {0.f}, 0.2f);

  EXPECT_NEAR(z(16, 16), 2.f, 1e-6f);
}

TEST(FlattenAroundPointsTerrainAware, IsotropyOnFlatTerrain)
{
  const int   n = 129;
  hmap::Array z({n, n}, 0.f);
  hmap::Array mask;

  hmap::flatten_around_points_terrain_aware(z,
                                            {0.5f},
                                            {0.5f},
                                            {1.f},
                                            0.35f,
                                            1.f,
                                            2.f,
                                            -1.f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_LINEAR,
                                            1.f,
                                            &mask);

  const int   c = 64;
  const int   d_axis = 20;
  const int   d_diag = 14; // hypot(14, 14) ~= 19.80
  const float w_axis = mask(c + d_axis, c);
  const float w_diag = mask(c + d_diag, c + d_diag);

  EXPECT_NEAR(w_axis, w_diag, 0.025f);
}

TEST(FlattenAroundPointsTerrainAware, MaxHeightAboveIsContinuous)
{
  const int   n = 65;
  hmap::Array z({n, n}, 0.f);

  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      z(i, j) = float(i) / float(n - 1);

  hmap::Array mask;
  hmap::flatten_around_points_terrain_aware(z,
                                            {0.35f},
                                            {0.5f},
                                            {0.35f},
                                            0.3f,
                                            1.f,
                                            2.f,
                                            0.15f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_SMOOTHSTEP,
                                            1.f,
                                            &mask);

  float max_jump = 0.f;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n - 1; ++i)
      max_jump = std::max(max_jump, std::abs(mask(i + 1, j) - mask(i, j)));

  EXPECT_LT(max_jump, 0.2f);
}

TEST(FlattenAroundPointsTerrainAware, SubPixelSeedSymmetry)
{
  const int   n = 64;
  hmap::Array z({n, n}, 0.f);
  hmap::Array mask;

  // exact cell center between (31, 31) and (32, 32)
  const float s = 31.5f / float(n - 1);

  hmap::flatten_around_points_terrain_aware(z,
                                            {s},
                                            {s},
                                            {1.f},
                                            0.25f,
                                            1.f,
                                            2.f,
                                            -1.f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_SMOOTHSTEP,
                                            1.f,
                                            &mask);

  EXPECT_NEAR(mask(31, 31), mask(32, 31), 1e-5f);
  EXPECT_NEAR(mask(31, 31), mask(31, 32), 1e-5f);
  EXPECT_NEAR(mask(31, 31), mask(32, 32), 1e-5f);
}

TEST(FlattenAroundPointsTerrainAware, MultiSeedOverlapSmooth)
{
  const int   n = 65;
  hmap::Array z({n, n}, 0.f);
  hmap::Array mask;

  hmap::flatten_around_points_terrain_aware(z,
                                            {0.4f, 0.6f},
                                            {0.5f, 0.5f},
                                            {0.5f, 1.f},
                                            0.25f,
                                            1.f,
                                            2.f,
                                            -1.f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_SMOOTHSTEP,
                                            1.f,
                                            &mask);

  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
    {
      EXPECT_GE(mask(i, j), 0.f);
      EXPECT_LE(mask(i, j), 1.f);
    }

  float max_d2 = 0.f;
  for (int i = 1; i < n - 1; ++i)
  {
    const float d2 = std::abs(mask(i + 1, 32) - 2.f * mask(i, 32) +
                              mask(i - 1, 32));
    max_d2 = std::max(max_d2, d2);
  }

  EXPECT_LT(max_d2, 0.1f);
}

TEST(FlattenAroundPointsTerrainAware, AreaComparableToIsotropicOnSlopedTerrain)
{
  const int   n = 129;
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  {n, n},
                                  {4.f, 4.f},
                                  1);

  const float radius = 0.2f;
  const float sx = 0.5f;
  const float sy = 0.5f;
  const float zp = z(64, 64);

  hmap::Array z_iso = z;
  hmap::Array mask_iso;
  hmap::flatten_around_points(z_iso,
                              {sx},
                              {sy},
                              {zp},
                              radius,
                              1.f,
                              hmap::RadialProfile::RP_SMOOTHSTEP,
                              1.f,
                              &mask_iso);

  hmap::Array z_ta = z;
  hmap::Array mask_ta;
  hmap::flatten_around_points_terrain_aware(z_ta,
                                            {sx},
                                            {sy},
                                            {zp},
                                            radius,
                                            1.f,
                                            2.f,
                                            -1.f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_SMOOTHSTEP,
                                            1.f,
                                            &mask_ta);

  int iso_support = 0;
  int ta_support = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
    {
      if (mask_iso(i, j) > 0.01f) ++iso_support;
      if (mask_ta(i, j) > 0.01f) ++ta_support;
    }

  EXPECT_GT(ta_support, int(0.75f * float(iso_support)));
}

TEST(FlattenAroundPointsTerrainAware, ExtendsBeyondRadiusAlongValley)
{
  // narrow valley along y at x = 0.5, steep walls on both sides
  const int   n = 129;
  hmap::Array z({n, n}, 0.f);

  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      z(i, j) = 4.f * std::abs(float(i) / float(n - 1) - 0.5f);

  const float radius = 0.15f;
  hmap::Array mask;
  hmap::flatten_around_points_terrain_aware(z,
                                            {0.5f},
                                            {0.5f},
                                            {0.f},
                                            radius,
                                            5.f,
                                            20.f,
                                            -1.f,
                                            0.f,
                                            1.f,
                                            hmap::RadialProfile::RP_SMOOTHSTEP,
                                            1.f,
                                            &mask);

  // at d = 0.20 > radius (0.15), valley floor is still flattened while walls
  // are untouched
  const int d_px = int(std::round(0.20f * float(n - 1)));
  EXPECT_GT(mask(64, 64 + d_px), 0.1f);
  EXPECT_NEAR(mask(64 + d_px, 64), 0.f, 1e-4f);
}
