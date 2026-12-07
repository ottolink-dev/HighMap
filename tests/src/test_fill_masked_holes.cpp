#include "highmap/internal/assert.hpp"
#include "highmap/math/array.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/primitives.hpp"
#include "highmap/range.hpp"
#include "highmap/synthesis.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(FillMaskedHoles, PreservesExteriorAndNoBorderZeroing)
{
  gpu::init_opencl();

  const glm::ivec2 shape{64, 64};

  // Elevated terrain far from 0.f so any border-zeroing bug is immediately
  // caught
  Array z_orig = 10.f + noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 1);
  Array z = z_orig;

  // Mask extending to the right and bottom domain borders
  Array mask(shape, 0.f);
  for (int j = 0; j < 20; ++j)
    for (int i = 44; i < shape.x; ++i)
      mask(i, j) = 1.f;

  // Zero out masked region
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask(i, j) > 0.f) z(i, j) = 0.f;

  gpu::fill_masked_holes(z, mask, 500, 1e-5f);

  // 1. Exterior terrain is strictly preserved
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask(i, j) <= 0.f)
      {
        EXPECT_FLOAT_EQ(z(i, j), z_orig(i, j));
      }

  // 2. Border cells inside the hole must not be pinned to 0.f
  EXPECT_GT(z(shape.x - 1, 0), 5.f);
  EXPECT_GT(z(shape.x - 1, 10), 5.f);
  EXPECT_GT(z(50, 0), 5.f);
}

TEST(FillMaskedHoles, TiledMatchesMonolithicWithBorderMask)
{
  gpu::init_opencl();

  const glm::ivec2 shape{64, 64};
  const glm::ivec2 tile_shape{32, 32};
  const int        halo = 8;

  Array z_orig = 5.f + noise_fbm(NoiseType::PERLIN, shape, {3.f, 3.f}, 7);
  Array mask(shape, 0.f);

  // Mask touching both tile seams (i=32, j=32) and domain border (i=63)
  for (int j = 20; j < 44; ++j)
    for (int i = 24; i < shape.x; ++i)
      mask(i, j) = 1.f;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask(i, j) > 0.f) z_orig(i, j) = 0.f;

  Array z_mono = z_orig;
  gpu::fill_masked_holes(z_mono, mask, 500, 1e-5f);

  for (auto mode : {ForEachMode::VA_DISTRIBUTED})
  {
    VirtualArray va_z(shape, tile_shape, halo, StorageMode::VA_RAM);
    VirtualArray va_mask(shape, tile_shape, halo, StorageMode::VA_RAM);
    ComputeMode  cm{.mode = mode};

    va_z.from_array(z_orig, cm);
    va_mask.from_array(mask, cm);

    for_each_tile(
        {&va_mask},
        {&va_z},
        [](const std::vector<const Array *> &inputs,
           const std::vector<Array *>       &outputs,
           const UvTile                     &region,
           ICommunicator                    &comm)
        {
          gpu::fill_masked_holes(*outputs[0],
                                 *inputs[0],
                                 500,
                                 1e-5f,
                                 0.f,
                                 1.f,
                                 16,
                                 0,
                                 1,
                                 region,
                                 comm);
        },
        cm);

    Array z_tiled = va_z.to_array(cm);
    Array diff = abs(z_tiled - z_mono);

    EXPECT_GT(z_tiled(shape.x - 1, 32), 2.5f);
    EXPECT_LT(diff.mean(), 0.25f);
  }
}

TEST(FillMaskedHoles, GradientPatchesAddDetailInsideHole)
{
  gpu::init_opencl();

  const glm::ivec2 shape{128, 128};
  Array            z_orig = noise_fbm(NoiseType::PERLIN, shape, {8.f, 8.f}, 42);
  Array            mask(shape, 0.f);

  for (int j = 44; j < 84; ++j)
    for (int i = 44; i < 84; ++i)
      mask(i, j) = 1.f;

  Array z = z_orig;
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask(i, j) > 0.f) z(i, j) = 0.f;

  Array z_smooth = z;
  gpu::fill_masked_holes(z_smooth, mask, 500, 1e-5f, 0.f, 0.f);

  Array z_detailed = z;
  gpu::fill_masked_holes(z_detailed, mask, 500, 1e-5f, 0.f, 1.f, 16, 1);

  double diff_sum = 0.0;
  for (int j = 50; j < 78; ++j)
    for (int i = 50; i < 78; ++i)
      diff_sum += std::abs(z_detailed(i, j) - z_smooth(i, j));

  EXPECT_GT(diff_sum / (28.0 * 28.0), 1e-3);
}

TEST(FillMaskedHoles, CenterRectangleBorderC0AndC1Continuity)
{
  gpu::init_opencl();

  const glm::ivec2 shape{128, 128};
  Array            z_true = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 1) +
                 0.8f * gaussian_pulse(shape, 0.1f);
  remap(z_true);

  Array mask(shape, 1.f);
  for (int j = shape.y / 4; j < 3 * shape.y / 4; ++j)
    for (int i = shape.x / 4; i < 3 * shape.x / 4; ++i)
      mask(i, j) = 0.f;

  float z_min_preserved = 1e9f;
  float z_max_preserved = -1e9f;
  Array z_in = z_true;

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      if (mask(i, j) <= 0.f)
      {
        z_min_preserved = std::min(z_min_preserved, z_true(i, j));
        z_max_preserved = std::max(z_max_preserved, z_true(i, j));
      }
      else
      {
        // large sentinel inside masked region must not pollute clamping bounds
        z_in(i, j) = -50.f;
      }
    }

  Array z_out = z_in;
  gpu::fill_masked_holes(z_out, mask, 500, 1e-5f, 0.f, 0.f);

  float max_c0_step = 0.f;
  float max_c1_kink = 0.f;

  const int dirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

  for (int j = 2; j < shape.y - 2; ++j)
    for (int i = 2; i < shape.x - 2; ++i)
      if (mask(i, j) <= 0.f)
        for (const auto &d : dirs)
        {
          if (mask(i + d[0], j + d[1]) > 0.f && mask(i - d[0], j - d[1]) <= 0.f)
          {
            const float step = std::abs(z_out(i + d[0], j + d[1]) -
                                        z_out(i, j));
            const float kink = std::abs(z_out(i + d[0], j + d[1]) -
                                        2.f * z_out(i, j) +
                                        z_out(i - d[0], j - d[1]));
            max_c0_step = std::max(max_c0_step, step);
            max_c1_kink = std::max(max_c1_kink, kink);
          }
        }

  const float ptp = z_max_preserved - z_min_preserved;
  EXPECT_GE(z_out.min(), z_min_preserved - 0.06f * ptp);
  EXPECT_LE(z_out.max(), z_max_preserved + 0.06f * ptp);
  EXPECT_LT(max_c0_step, 0.05f);
  EXPECT_LT(max_c1_kink, 1e-3f);
}

TEST(FillMaskedHoles, LocalAmplitudeControlPreventsValleyOvershoot)
{
  gpu::init_opencl();

  const glm::ivec2 shape{128, 128};
  Array            z(shape, 0.f);

  // tall distant peak on the left (global z_max ~= 10.f)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      const float dx = static_cast<float>(i - 20) / 8.f;
      const float dy = static_cast<float>(j - 64) / 8.f;
      z(i, j) = 10.f * std::exp(-(dx * dx + dy * dy));
    }

  // low valley on the right with a steep-walled feature to remove
  Array mask(shape, 0.f);
  for (int j = 48; j < 80; ++j)
    for (int i = 80; i < 112; ++i)
    {
      const float dx = static_cast<float>(i - 96);
      const float dy = static_cast<float>(j - 64);
      const float r = std::sqrt(dx * dx + dy * dy);
      if (r < 12.f)
      {
        mask(i, j) = 1.f;
        z(i, j) = 5.f; // feature inside mask
      }
      else if (r < 15.f)
      {
        // steep transition right outside the mask border
        z(i, j) += 0.2f * std::max(0.f, 15.f - r) / 3.f;
      }
    }

  gpu::fill_masked_holes(z, mask, 500, 1e-5f, 0.f, 0.f);

  float hole_max = -1e9f;
  float hole_min = 1e9f;
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      if (mask(i, j) > 0.f)
      {
        hole_max = std::max(hole_max, z(i, j));
        hole_min = std::min(hole_min, z(i, j));
      }

  // local valley relief around the hole is ~0.2f; must not overshoot anywhere
  // near global z_max (10.f)
  EXPECT_GE(hole_min, -0.05f);
  EXPECT_LE(hole_max, 0.35f);
}
