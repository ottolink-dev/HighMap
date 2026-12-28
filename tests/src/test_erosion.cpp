#include <algorithm>
#include <cmath>

#include "highmap/colormaps.hpp"
#include "highmap/erosion.hpp"
#include "highmap/export/image.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/assert.hpp"
#include "highmap/math/array.hpp"
#include "highmap/morphology.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/primitives.hpp"
#include "highmap/range.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(Erosion, IdentityWhenRadiusZero)
{
  Array input = Array({{1, 2}, {3, 4}});
  Array cpu = erosion(input, 0);
  Array gpu = gpu::erosion(input, 0);

  EXPECT_TRUE(assert_almost_equal(cpu, input));
  EXPECT_TRUE(assert_almost_equal(gpu, input));
}

TEST(Erosion, SingleMinimumPropagation)
{
  Array input = Array({{5, 5, 5}, {5, 1, 5}, {5, 5, 5}});

  // square kernel for GPU
  Array cpu = erosion(input, 1);
  Array expected_cpu = Array({{1, 1, 1}, {1, 1, 1}, {1, 1, 1}});

  // disk kernel for GPU
  Array gpu = gpu::erosion(input, 1);
  Array expected_gpu = Array({{5, 1, 5}, {1, 1, 1}, {5, 1, 5}});

  EXPECT_TRUE(assert_almost_equal(cpu, expected_cpu));
  EXPECT_TRUE(assert_almost_equal(gpu, expected_gpu));
}

TEST(Erosion, EdgeHandling)
{
  Array input = Array({{3, 3, 3}, {3, 1, 3}, {3, 3, 3}});

  Array cpu = erosion(input, 1);
  Array gpu = gpu::erosion(input, 1);

  EXPECT_EQ(cpu(0, 0), 1);
  EXPECT_EQ(cpu(2, 2), 1);

  EXPECT_EQ(gpu(0, 0), 3);
  EXPECT_EQ(gpu(2, 2), 3);
}

TEST(Erosion, LargerRadius)
{
  Array input = Array({{9, 8, 7, 6}, {8, 5, 4, 7}, {7, 4, 3, 8}, {6, 7, 8, 9}});
  Array expected = Array(
      {{3, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 3}, {3, 3, 3, 3}});

  Array cpu = erosion(input, 3);
  Array gpu = gpu::erosion(input, 3);

  EXPECT_TRUE(assert_almost_equal(cpu, expected));
  EXPECT_TRUE(assert_almost_equal(gpu, expected));
}

TEST(Erosion, MonotonicDecrease)
{
  Array input = Array({{5, 6}, {7, 8}});

  Array cpu = erosion(input, 1);
  Array gpu = gpu::erosion(input, 1);

  for (int i = 0; i < input.shape.x; ++i)
    for (int j = 0; j < input.shape.y; ++j)
    {
      EXPECT_LE(cpu(i, j), input(i, j));
      EXPECT_LE(gpu(i, j), input(i, j));
    }
}

TEST(Erosion, FlatRegionUnchanged)
{
  Array input = Array({{2, 2, 2}, {2, 2, 2}, {2, 2, 2}});

  Array cpu = erosion(input, 1);
  Array gpu = gpu::erosion(input, 1);

  EXPECT_TRUE(assert_almost_equal(cpu, input));
  EXPECT_TRUE(assert_almost_equal(gpu, input));
}

TEST(Erosion, NonSquareArray)
{
  Array input = Array({{5, 4, 3, 2}});
  Array expected = Array({{4, 3, 2, 2}});

  Array cpu = erosion(input, 1);
  Array gpu = gpu::erosion(input, 1);

  EXPECT_TRUE(assert_almost_equal(cpu, expected));
  EXPECT_TRUE(assert_almost_equal(gpu, expected));
}

TEST(ThermalConserve, MassPreserved)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);

  Array z = z0;
  gpu::thermal_conserve(z, 0.1f / shape.x, 100);

  EXPECT_NEAR(z.sum(), z0.sum(), 1e-2f);
}

TEST(ThermalGPU, VariantsRunAndModify)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  float      talus = 0.5f / shape.x;
  Array      talus_map(shape, talus);

  // thermal
  {
    Array z = z0;
    Array dep(shape);
    gpu::thermal(z, talus_map, 5, nullptr, &dep);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_auto_bedrock
  {
    Array z = z0;
    Array dep(shape);
    gpu::thermal_auto_bedrock(z, talus_map, 5, &dep);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_flatten
  {
    Array z = z0;
    gpu::thermal_flatten(z, talus_map, 5);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_inflate
  {
    Array z = z0;
    gpu::thermal_inflate(z, talus_map, 5);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_olsen
  {
    Array z = z0;
    gpu::thermal_olsen(z, talus_map, 5);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_rib
  {
    Array z = z0;
    gpu::thermal_rib(z, 5);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_ridge
  {
    Array z = z0;
    Array dep(shape);
    gpu::thermal_ridge(z, talus_map, 5, &dep);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_schott
  {
    Array z = z0;
    Array dep(shape);
    gpu::thermal_schott(z, talus_map, 5, 0.2f, &dep);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }

  // thermal_scree
  {
    Array z = z0;
    Array zmax(shape, 1.f);
    Array dep(shape);
    gpu::thermal_scree(z, talus_map, zmax, 5, &dep);
    EXPECT_FALSE(assert_almost_equal(z, z0));
  }
}

TEST(DepressionFilling, BoundaryConditions)
{
  // A 5x5 bowl with a pit in the center and high borders
  Array z({{5.f, 5.f, 5.f, 5.f, 5.f},
           {5.f, 1.f, 1.f, 1.f, 5.f},
           {5.f, 1.f, 0.f, 1.f, 5.f},
           {5.f, 1.f, 1.f, 1.f, 5.f},
           {5.f, 5.f, 5.f, 5.f, 5.f}});

  // Create an outlet on the right boundary (i = 4, j = 2) and lower the lip at
  // (3, 2)
  z(3, 2) = 0.2f;
  z(4, 2) = 0.1f;

  // Case 1: outflow allowed on all boundaries
  {
    Array z_test = z;
    depression_filling(z_test, 100, 1e-4f, true, true, true, true);
    // Pit (2, 2) fills up to the outlet level (approx 0.2f)
    EXPECT_NEAR(z_test(2, 2), 0.2f, 0.01f);
  }

  // Case 2: outflow closed on the right boundary (where the outlet is)
  {
    Array z_test = z;
    depression_filling(z_test, 100, 1e-4f, true, false, true, true);
    // Since right boundary is closed and all other boundaries are 5.0f, the pit
    // fills up to 5.0f
    EXPECT_NEAR(z_test(2, 2), 5.0f, 0.01f);
  }
}

TEST(DepressionFillingPriorityFlood, BoundaryConditions)
{
  // A 5x5 bowl with a pit in the center and high borders
  Array z({{5.f, 5.f, 5.f, 5.f, 5.f},
           {5.f, 1.f, 1.f, 1.f, 5.f},
           {5.f, 1.f, 0.f, 1.f, 5.f},
           {5.f, 1.f, 1.f, 1.f, 5.f},
           {5.f, 5.f, 5.f, 5.f, 5.f}});

  // Create an outlet on the right boundary (i = 4, j = 2) and lower the lip at
  // (3, 2)
  z(3, 2) = 0.2f;
  z(4, 2) = 0.1f;

  // Case 1: outflow allowed on all boundaries
  {
    Array z_test = z;
    depression_filling_priority_flood(z_test, false, true, true, true, true);
    // Pit (2, 2) fills up to the outlet level (approx 0.2f)
    EXPECT_NEAR(z_test(2, 2), 0.2f, 0.01f);
  }

  // Case 2: outflow closed on the right boundary (where the outlet is)
  {
    Array z_test = z;
    depression_filling_priority_flood(z_test, false, true, false, true, true);
    // Since right boundary is closed and all other boundaries are 5.0f, the pit
    // fills up to 5.0f
    EXPECT_NEAR(z_test(2, 2), 5.0f, 0.01f);
  }
}

TEST(HydraulicMusgrave, BasicExecution)
{
  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;

  hydraulic_musgrave(z, 20);

  EXPECT_EQ(z.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z, z0));

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
    }
}

TEST(HydraulicMusgrave, FlatRegionUnchanged)
{
  Array z = constant(glm::ivec2(16, 16), 5.f);
  Array z0 = z;

  hydraulic_musgrave(z, 10);

  EXPECT_TRUE(assert_almost_equal(z, z0));
}

TEST(HydraulicMusgraveGPU, BasicExecution)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;

  gpu::hydraulic_musgrave(z, 20);

  EXPECT_EQ(z.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z, z0));

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
    }
}

TEST(HydraulicMusgraveGPU, FlatRegionUnchanged)
{
  hmap::gpu::init_opencl();

  Array z = constant(glm::ivec2(16, 16), 5.f);
  Array z0 = z;

  gpu::hydraulic_musgrave(z, 10);

  EXPECT_TRUE(assert_almost_equal(z, z0));
}

TEST(HydraulicMise, BasicExecution)
{
  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;
  Array      sediment;
  Array      flow;
  Array      erosion_map;
  Array      deposition_map;

  MiseParams params;
  params.base_res = 32;

  hydraulic_mise(z,
                 params,
                 nullptr,
                 nullptr,
                 nullptr,
                 nullptr,
                 &sediment,
                 &flow,
                 &erosion_map,
                 &deposition_map);

  EXPECT_EQ(z.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z, z0));
  EXPECT_EQ(sediment.shape, shape);
  EXPECT_EQ(flow.shape, shape);
  EXPECT_EQ(erosion_map.shape, shape);
  EXPECT_EQ(deposition_map.shape, shape);

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_GE(sediment(i, j), 0.f);
      EXPECT_GE(flow(i, j), 0.f);
      EXPECT_LE(flow(i, j), 1.f);
      EXPECT_GE(erosion_map(i, j), 0.f);
      EXPECT_GE(deposition_map(i, j), 0.f);
    }
}

TEST(HydraulicMise, MaskedExecution)
{
  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;
  Array      mask = constant(shape, 0.f);

  // mask is zero everywhere, so result should be identical to z0
  MiseParams params;
  params.base_res = 32;
  hydraulic_mise(z, &mask, params);

  EXPECT_TRUE(assert_almost_equal(z, z0));
}

TEST(HydraulicMise, BedrockConstraint)
{
  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;
  Array      bedrock = z0 - 0.05f;

  MiseParams params;
  params.base_res = 32;
  params.strength = 1.0f;

  hydraulic_mise(z, params, &bedrock);

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_GE(z(i, j), bedrock(i, j) - 1e-5f);
    }
}

TEST(HydraulicMise, Determinism)
{
  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z1 = z0;
  Array      z2 = z0;

  MiseParams params;
  params.base_res = 32;
  params.seed = 12345;

  hydraulic_mise(z1, params);
  hydraulic_mise(z2, params);

  EXPECT_TRUE(assert_almost_equal(z1, z2));
}

TEST(HydraulicMise, RegressionOptions)
{
  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42).remapped();
  Array      z1 = z0;
  Array      z2 = z0;

  Array bedrock = z0 - 0.1f;
  Array erodibility = constant(shape, 0.8f);
  Array moisture = constant(shape, 1.2f);
  Array outlet = constant(shape, 0.f);
  for (int i = 0; i < shape.x; ++i)
    outlet(i, 0) = 1.f;

  Array sediment1, flow1, erosion1, deposition1;
  Array sediment2, flow2, erosion2, deposition2;

  MiseParams params;
  params.base_res = 16;
  params.strength = 0.6f;
  params.antialias = 0.5f;
  params.warp = 0.25f;
  params.seed = 777;

  hydraulic_mise(z1,
                 params,
                 &bedrock,
                 &erodibility,
                 &moisture,
                 &outlet,
                 &sediment1,
                 &flow1,
                 &erosion1,
                 &deposition1);

  hydraulic_mise(z2,
                 params,
                 &bedrock,
                 &erodibility,
                 &moisture,
                 &outlet,
                 &sediment2,
                 &flow2,
                 &erosion2,
                 &deposition2);

  EXPECT_TRUE(assert_almost_equal(z1, z2));
  EXPECT_TRUE(assert_almost_equal(sediment1, sediment2));
  EXPECT_TRUE(assert_almost_equal(flow1, flow2));
  EXPECT_TRUE(assert_almost_equal(erosion1, erosion2));
  EXPECT_TRUE(assert_almost_equal(deposition1, deposition2));
}

TEST(HydraulicMise, VirtualArrayComparison)
{
  glm::ivec2 shape = {128, 128};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 42;

  Array z0 = noise_fbm(NoiseType::PERLIN, shape, kw, seed).remapped();

  MiseParams params;
  params.base_res = 32;
  params.strength = 0.5f;
  params.seed = seed;

  // Direct CPU calculation without VA
  Array z_direct = z0;
  hydraulic_mise(z_direct, params);

  // Virtual Array calculation
  const glm::vec4  bbox{0.f, 1.f, 0.f, 1.f};
  const glm::ivec2 tile_shape{64, 64};
  const size_t     halo = 16;

  const ComputeMode cm{
      .mode = ForEachMode::VA_DISTRIBUTED,
      .trim_storage = true,
      .stride = 1,
  };

  VirtualArray z_va(shape, tile_shape, halo, StorageMode::VA_RAM);
  z_va.from_array(z0, cm);

  // Cut-off resolution set to 64 so that tileable computation path is triggered
  int          cutoff_resolution = 64;
  VirtualArray ze_va = va::hydraulic_mise(cm, z_va, cutoff_resolution, params);
  Array        z_from_va = ze_va.to_array(cm);

  EXPECT_EQ(z_from_va.shape, shape);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      EXPECT_FALSE(std::isnan(z_from_va(i, j)));
      EXPECT_FALSE(std::isinf(z_from_va(i, j)));
    }

  // Visual comparison: export initial, direct (no VA), and VA results as PNG
  export_banner_png("test_hydraulic_mise_va_comparison.png",
                    {z0, z_direct, z_from_va},
                    Cmap::TERRAIN,
                    true);
}

TEST(HydraulicSchottGPU, BasicExecution)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;
  float      talus = 0.5f / shape.x;
  Array      talus_map(shape, talus);
  Array      flow(shape);

  gpu::hydraulic_schott(z,
                        20,
                        talus_map,
                        1.f,
                        0.1f,
                        0.2f,
                        0.8f,
                        0.8f,
                        1.3f,
                        1.5f,
                        2.5f,
                        &flow);

  EXPECT_EQ(z.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z, z0));

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_FALSE(std::isnan(flow(i, j)));
      EXPECT_FALSE(std::isinf(flow(i, j)));
      EXPECT_GE(flow(i, j), 1.f);
    }
}

TEST(HydraulicSchottErosionGPU, BasicExecution)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z = z0;
  Array      flow(shape);

  gpu::hydraulic_schott_erosion(z, 20, 1.f, 0.8f, 1.3f, nullptr, &flow);

  EXPECT_EQ(z.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z, z0));

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_FALSE(std::isnan(flow(i, j)));
      EXPECT_FALSE(std::isinf(flow(i, j)));
      EXPECT_GE(flow(i, j), 1.f);
    }
}

TEST(HydraulicParticleGPU, ErodibilityInput)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);

  // Spatially varying erodibility (left half 0, right half 1)
  Array z_half = z0;
  Array erodibility_half(shape, 0.f);
  for (int j = 0; j < shape.y; ++j)
    for (int i = shape.x / 2; i < shape.x; ++i)
      erodibility_half(i, j) = 1.f;

  gpu::hydraulic_particle(z_half,
                          4000,
                          1234,
                          /* p_bedrock */ nullptr,
                          &erodibility_half);

  // The erodible right half should experience significantly more erosion than
  // the non-erodible left half
  float erosion_left = 0.f;
  float erosion_right = 0.f;

  for (int j = 2; j < shape.y - 2; ++j)
  {
    for (int i = 2; i < shape.x / 2 - 2; ++i)
      erosion_left += std::max(0.f, z0(i, j) - z_half(i, j));

    for (int i = shape.x / 2 + 2; i < shape.x - 2; ++i)
      erosion_right += std::max(0.f, z0(i, j) - z_half(i, j));
  }

  EXPECT_GT(erosion_right, 0.f);
  EXPECT_GT(erosion_right, erosion_left * 5.f);
}

TEST(HydraulicParticleGPU, FlatTerrainUnchangedWithNoiseAndSharpening)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  Array      z0(shape, 0.5f);
  Array      z = z0;

  gpu::hydraulic_particle(z,
                          2000,
                          42,
                          /* p_bedrock */ nullptr,
                          /* p_erodibility */ nullptr,
                          /* p_moisture_map */ nullptr,
                          /* p_elevation_shift */ nullptr,
                          /* p_erosion_map */ nullptr,
                          /* p_deposition_map */ nullptr,
                          /* c_capacity */ 10.f,
                          /* c_erosion */ 0.05f,
                          /* c_deposition */ 0.05f,
                          /* c_inertia */ 0.01f,
                          /* c_gravity */ 1.f,
                          /* drag_rate */ 0.001f,
                          /* evap_rate */ 0.001f,
                          /* talus_slope */ 2.f,
                          /* collapse_rate */ 0.1f,
                          /* iterations */ 2,
                          /* ridge_sharpening */ 0.8f,
                          /* flow_noise */ 0.8f);

  EXPECT_TRUE(assert_almost_equal(z, z0, 1e-5f));
}

TEST(HydraulicParticleGPU, RidgeSharpeningMaximumPrincipleAndFinite)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);
  Array      z_base = z0;
  Array      z_sharp = z0;

  gpu::hydraulic_particle(z_base,
                          3000,
                          123,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          10.f,
                          0.05f,
                          0.05f,
                          0.01f,
                          1.f,
                          0.001f,
                          0.001f,
                          2.f,
                          0.1f,
                          2,
                          /* ridge_sharpening */ 0.f,
                          /* flow_noise */ 0.f);

  gpu::hydraulic_particle(z_sharp,
                          3000,
                          123,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          10.f,
                          0.05f,
                          0.05f,
                          0.01f,
                          1.f,
                          0.001f,
                          0.001f,
                          2.f,
                          0.1f,
                          2,
                          /* ridge_sharpening */ 0.6f,
                          /* flow_noise */ 0.35f);

  const float z0_max = z0.max();
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      EXPECT_FALSE(std::isnan(z_sharp(i, j)));
      EXPECT_FALSE(std::isinf(z_sharp(i, j)));
      EXPECT_LE(z_sharp(i, j), z0_max + 1e-4f);
    }

  EXPECT_FALSE(assert_almost_equal(z_base, z_sharp, 1e-5f));
}

TEST(HydraulicParticleGPU, MultiscaleFiniteAndRespectsBedrock)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 7);
  Array      bedrock = z0 - 0.1f;
  Array      z = z0;

  gpu::hydraulic_particle_multiscale(z, 7, {2, 1}, &bedrock);

  EXPECT_EQ(z.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z, z0));

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_GE(z(i, j), bedrock(i, j) - 1e-5f);
    }
}

TEST(HydraulicParticleGPU, RidgeSharpeningSharpensSmoothRidgeAndRespectsMax)
{
  hmap::gpu::init_opencl();

  // smooth 1D Gaussian ridge along x (uniform along y)
  glm::ivec2 shape = {64, 64};
  Array      z0(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float dx = (static_cast<float>(i) - 31.5f) / 10.f;
      z0(i, j) = std::exp(-0.5f * dx * dx);
    }

  Array z_base = z0;
  Array z_sharp = z0;
  Array erodibility_high(shape, 3.f); // test CFL/max-principle safety when > 1

  gpu::hydraulic_particle(z_base,
                          2000,
                          42,
                          nullptr,
                          &erodibility_high,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          10.f,
                          0.05f,
                          0.05f,
                          0.01f,
                          1.f,
                          0.001f,
                          0.001f,
                          2.f,
                          0.1f,
                          2,
                          /* ridge_sharpening */ 0.f,
                          /* flow_noise */ 0.f);

  gpu::hydraulic_particle(z_sharp,
                          2000,
                          42,
                          nullptr,
                          &erodibility_high,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          10.f,
                          0.05f,
                          0.05f,
                          0.01f,
                          1.f,
                          0.001f,
                          0.001f,
                          2.f,
                          0.1f,
                          2,
                          /* ridge_sharpening */ 0.8f,
                          /* flow_noise */ 0.35f);

  // discrete maximum principle (interior, excluding linear border
  // extrapolation) & finite values everywhere even with erodibility = 3.f
  const float z0_max = z0.max();
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      EXPECT_FALSE(std::isnan(z_sharp(i, j)));
      EXPECT_FALSE(std::isinf(z_sharp(i, j)));
      if (i > 0 && i < shape.x - 1 && j > 0 && j < shape.y - 1)
      {
        EXPECT_LE(z_sharp(i, j), z0_max + 1e-4f);
      }
    }

  // ridge crest should have stronger negative second derivative (sharper V
  // crest) when ridge_sharpening > 0
  auto mean_crest_laplacian = [&](const Array &a)
  {
    float sum = 0.f;
    int   cnt = 0;
    for (int j = 8; j < shape.y - 8; ++j)
    {
      for (int i = 30; i <= 33; ++i)
      {
        sum += -(a(i + 1, j) - 2.f * a(i, j) + a(i - 1, j));
        ++cnt;
      }
    }
    return sum / static_cast<float>(cnt);
  };

  EXPECT_GT(mean_crest_laplacian(z_sharp), mean_crest_laplacian(z_base));
}

TEST(HydraulicParticleGPU, NonSquareAndEdgeCases)
{
  hmap::gpu::init_opencl();

  // non-square array + zero-erodibility region stays untouched
  glm::ivec2 shape = {96, 48};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, {4.f, 2.f}, 11);
  Array      z = z0;
  Array      erodibility(shape, 0.f);

  gpu::hydraulic_particle(z, 2000, 11, nullptr, &erodibility);
  for (int j = 1; j < shape.y - 1; ++j)
    for (int i = 1; i < shape.x - 1; ++i)
      EXPECT_NEAR(z(i, j), z0(i, j), 1e-6f);

  // non-square multiscale execution produces finite output
  Array z_ms = z0;
  gpu::hydraulic_particle_multiscale(z_ms, 11, {2, 1});
  EXPECT_EQ(z_ms.shape, shape);
  EXPECT_FALSE(assert_almost_equal(z_ms, z0, 1e-5f));

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      EXPECT_FALSE(std::isnan(z_ms(i, j)));
      EXPECT_FALSE(std::isinf(z_ms(i, j)));
    }

  // tiny 2x2 array and zero particles return cleanly without crashing
  Array z_tiny(glm::ivec2{2, 2}, 0.5f);
  Array z_tiny_ref = z_tiny;
  gpu::hydraulic_particle(z_tiny, 100, 1);
  EXPECT_TRUE(assert_almost_equal(z_tiny, z_tiny_ref, 1e-6f));

  Array z_zero = z0;
  gpu::hydraulic_particle(z_zero, 0, 1);
  EXPECT_TRUE(assert_almost_equal(z_zero, z0, 1e-6f));
}

TEST(HydraulicStreamLogGPU, ErodibilityInput)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  glm::vec2  kw = {4.f, 4.f};
  Array      z0 = noise_fbm(NoiseType::PERLIN, shape, kw, 42);

  // 1. Uniform erodibility of 1.f should match nullptr
  Array z_null = z0;
  gpu::hydraulic_stream_log(z_null,
                            0.1f,
                            0.1f,
                            /* deposition_ir */ 8,
                            /* deposition_scale_ratio */ 0.f,
                            /* gradient_power */ 0.8f,
                            /* gradient_scaling_ratio */ 1.f,
                            /* gradient_prefilter_ir */ 16,
                            /* saturation_ratio */ 1.f,
                            /* p_bedrock */ nullptr,
                            /* p_erodibility */ nullptr);

  Array z_ones = z0;
  Array erodibility_ones(shape, 1.f);
  gpu::hydraulic_stream_log(z_ones,
                            0.1f,
                            0.1f,
                            /* deposition_ir */ 8,
                            /* deposition_scale_ratio */ 0.f,
                            /* gradient_power */ 0.8f,
                            /* gradient_scaling_ratio */ 1.f,
                            /* gradient_prefilter_ir */ 16,
                            /* saturation_ratio */ 1.f,
                            /* p_bedrock */ nullptr,
                            &erodibility_ones);

  float max_diff_stream = 0.f;
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      max_diff_stream = std::max(max_diff_stream,
                                 std::abs(z_null(i, j) - z_ones(i, j)));
  EXPECT_TRUE(assert_almost_equal(z_null, z_ones, 1e-5f));

  // 2. Zero erodibility should prevent incision
  Array z_zero = z0;
  Array erodibility_zero(shape, 0.f);
  gpu::hydraulic_stream_log(z_zero,
                            0.1f,
                            0.1f,
                            /* deposition_ir */ 8,
                            /* deposition_scale_ratio */ 0.f,
                            /* gradient_power */ 0.8f,
                            /* gradient_scaling_ratio */ 1.f,
                            /* gradient_prefilter_ir */ 16,
                            /* saturation_ratio */ 1.f,
                            /* p_bedrock */ nullptr,
                            &erodibility_zero);

  float max_diff_zero = 0.f;
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      max_diff_zero = std::max(max_diff_zero,
                               std::abs(z0(i, j) - z_zero(i, j)));
  EXPECT_TRUE(assert_almost_equal(z0, z_zero, 1e-5f));
}

TEST(AeolianErosionGPU, BasicExecutionAndConservation)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  Array      z0(shape, 2.f);
  Array      z = z0;
  Array      sed(shape);
  Array      bed(shape);

  // Initial sediment uniform layer on flat bedrock (0.f)
  // Without abrasion, total sand volume should be conserved under transport
  aeolian_erosion(z,
                  50,
                  1234u,
                  {3.f, 0.f},
                  nullptr,
                  nullptr,
                  nullptr,
                  &sed,
                  &bed,
                  /* cell_size */ 1.f / shape.x,
                  /* matter_to_move */ 0.001f,
                  shape.x * shape.y,
                  33.f,
                  5.f,
                  15.f,
                  10.f,
                  0.f,
                  0.35f);

  EXPECT_EQ(z.shape, shape);
  EXPECT_EQ(sed.shape, shape);
  EXPECT_EQ(bed.shape, shape);

  // Total volume before and after should be almost equal (no abrasion)
  float sum_init = z0.sum();
  float sum_final = z.sum();
  EXPECT_NEAR(sum_init, sum_final, sum_init * 0.01f);

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_GE(sed(i, j), 0.f);
    }
}

TEST(AeolianErosionGPU, AbrasionDepthIsBounded)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {64, 64};
  Array      bed0(shape, 0.5f);
  Array      z = bed0 + Array(shape, 0.005f);
  Array      sed(shape);
  Array      bed(shape);

  const float max_abrasion_depth = 0.02f;

  aeolian_erosion(z,
                  80,
                  42u,
                  {4.f, 0.f},
                  &bed0,
                  nullptr,
                  nullptr,
                  &sed,
                  &bed,
                  /* cell_size */ 1.f / shape.x,
                  /* matter_to_move */ 0.001f,
                  shape.x * shape.y,
                  33.f,
                  5.f,
                  15.f,
                  10.f,
                  /* abrasion_rate */ 0.05f,
                  /* repose_rate */ 0.35f,
                  /* sync_interval */ 0,
                  UvTile::dummy(),
                  SingleArrayComm::instance(),
                  /* shadow_map_interval */ 1,
                  /* repose_interval */ 2,
                  max_abrasion_depth);

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_GE(sed(i, j), 0.f);
      EXPECT_GE(bed(i, j), bed0(i, j) - max_abrasion_depth - 1e-6f);
      EXPECT_LE(bed(i, j), bed0(i, j) + 1e-6f);
    }
}

TEST(AeolianErosionGPU, TiledDistributedExecution)
{
  hmap::gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {32, 32};
  const int        halo = 8;

  Array z_arr(shape, 0.05f);

  for (auto [mode, storage_mode] :
       {std::pair{ForEachMode::VA_SEQUENTIAL, StorageMode::VA_DISK_LRU_STREAM},
        std::pair{ForEachMode::VA_DISTRIBUTED, StorageMode::VA_DISK_LRU_FULL},
        std::pair{ForEachMode::VA_DISTRIBUTED,
                  StorageMode::VA_DISK_LRU_STREAM}})
  {
    ComputeMode cm{.mode = mode, .trim_storage = true};

    VirtualArray z(shape, tile_shape, halo, storage_mode);
    VirtualArray z_out(shape, tile_shape, halo, storage_mode);

    z.from_array(z_arr, cm);

    for_each_tile(
        {&z},
        {&z_out},
        [&](std::vector<const Array *> p_arrays_in,
            std::vector<Array *>       p_arrays_out,
            const UvTile              &region,
            ICommunicator             &comm)
        {
          auto [pa_z] = unpack<1>(p_arrays_in);
          auto [pa_out] = unpack<1>(p_arrays_out);

          if (mode == ForEachMode::VA_SEQUENTIAL)
          {
            EXPECT_LE(z.live_tile_count(), 2u);
            EXPECT_LE(z_out.live_tile_count(), 2u);
          }

          *pa_out = *pa_z;
          aeolian_erosion(*pa_out,
                          40,
                          1337u,
                          {2.f, 0.f},
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          nullptr,
                          /* cell_size */ -1.f,
                          /* matter_to_move */ 0.001f,
                          pa_out->shape.x * pa_out->shape.y,
                          33.f,
                          5.f,
                          15.f,
                          12.f,
                          0.f,
                          0.35f,
                          10,
                          region,
                          comm);
        },
        cm);

    Array res = z_out.to_array(cm);

    EXPECT_GT(res.sum(), 0.f);
    EXPECT_GE(res.min(), 0.f);

    if (mode == ForEachMode::VA_SEQUENTIAL)
    {
      EXPECT_LE(z_out.live_tile_count(), 2u);
    }
  }
}

TEST(AeolianErosionGPU, MultiscaleExecution)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  Array      z0(shape, 2.f);
  Array      z = z0;
  Array      sed(shape);
  Array      bed(shape);

  aeolian_erosion_multiscale(z,
                             60,
                             1234u,
                             {3.f, 0.f},
                             nullptr,
                             nullptr,
                             nullptr,
                             &sed,
                             &bed);

  EXPECT_EQ(z.shape, shape);
  EXPECT_EQ(sed.shape, shape);
  EXPECT_EQ(bed.shape, shape);

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 0; i < z.shape.x; i++)
    {
      EXPECT_FALSE(std::isnan(z(i, j)));
      EXPECT_FALSE(std::isinf(z(i, j)));
      EXPECT_GE(sed(i, j), 0.f);
    }
}

TEST(Strata, NoNaNAtHighResolution)
{
  gpu::init_opencl();

  Array z({1024, 1024}, 0.5f);

  // Test across multiple gamma values including gamma around 1.0
  std::vector<float> gammas = {0.7f, 1.0f, 1.00001f, 0.99999f, 2.0f};

  for (float gamma : gammas)
  {
    Array z_test = z;
    gpu::strata(z_test, 30.f, 2.f, gamma, 42u);

    for (float v : z_test.vector)
    {
      ASSERT_FALSE(std::isnan(v));
      ASSERT_FALSE(std::isinf(v));
    }
  }
}

// --- GPU versions against the CPU versions

namespace
{

Array gpu_test_terrain(const glm::ivec2 &shape)
{
  Array z = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 1);
  remap(z);
  return z;
}

float rms(const Array &a)
{
  double sum = 0.0;
  for (const float v : a.vector)
    sum += double(v) * double(v);
  return float(std::sqrt(sum / double(a.vector.size())));
}

} // namespace

TEST(CoastalErosionDiffusionGPU, MatchesCpuOnRoughTerrain)
{
  // white noise: the water runs down into pits deeper than the additional depth
  const Array z0 = white({96, 70}, 0.f, 1.f, 1);
  Array       depth0(z0.shape);
  for (size_t i = 0; i < z0.vector.size(); ++i)
    depth0.vector[i] = std::max(0.f, 0.35f - z0.vector[i]);

  Array cpu = z0;
  Array gpu = z0;
  Array depth_cpu = depth0;
  Array depth_gpu = depth0;
  coastal_erosion_diffusion(cpu, depth_cpu, 0.02f, 10);
  gpu::coastal_erosion_diffusion(gpu, depth_gpu, 0.02f, 10);

  EXPECT_GT(rms(cpu - z0), 0.f);
  EXPECT_LT(rms(gpu - cpu), 0.01f * rms(cpu - z0));
  EXPECT_LT(rms(depth_gpu - depth_cpu), 0.001f);
}

TEST(DepressionFillingGPU, MatchesPriorityFlood)
{
  // not square, with a side which is not a multiple of the work group size
  const Array z = gpu_test_terrain({201, 134});

  for (const bool post_filter : {false, true})
  {
    Array cpu = z;
    Array gpu = z;
    depression_filling_priority_flood(cpu, post_filter);
    gpu::depression_filling(gpu, post_filter);
    EXPECT_LT(rms(gpu - z), 1.f);
    EXPECT_GT(rms(gpu - z), 0.f);
    EXPECT_TRUE(assert_almost_equal(cpu, gpu, 1e-4f));
  }

  // a single open border
  Array cpu = z;
  Array gpu = z;
  depression_filling_priority_flood(cpu, false, true, false, false, false);
  gpu::depression_filling(gpu, false, true, false, false, false);
  EXPECT_TRUE(assert_almost_equal(cpu, gpu, 1e-4f));
}

TEST(DepressionFillingGPU, FlatRegionUnchanged)
{
  const Array z({64, 64}, 0.5f);
  Array       filled = z;
  gpu::depression_filling(filled);
  EXPECT_TRUE(assert_almost_equal(filled, z, 1e-4f));
}

TEST(BasinUpliftGPU, SameBasinsAsCpu)
{
  const Array z = gpu_test_terrain({192, 160});
  Array       uplift_cpu, uplift_gpu, ids_cpu, ids_gpu;

  basin_uplift(z,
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
               &uplift_cpu,
               &ids_cpu);
  gpu::basin_uplift(z,
                    nullptr,
                    0.1f,
                    1,
                    4,
                    2,
                    0.05f,
                    0.25f,
                    false,
                    nullptr,
                    nullptr,
                    &uplift_gpu,
                    &ids_gpu);

  EXPECT_GT(ids_cpu.max(), 0.f);
  EXPECT_EQ(ids_cpu.vector, ids_gpu.vector);
  EXPECT_TRUE(assert_almost_equal(uplift_cpu, uplift_gpu, 1e-4f));
}

TEST(HydraulicMiseGPU, CloseToCpu)
{
  const Array z0 = gpu_test_terrain({256, 192});
  MiseParams  params;
  Array       cpu = z0;
  Array       gpu = z0;
  Array       sediment, flow, erosion_map, deposition_map;

  hydraulic_mise(cpu, params);
  gpu::hydraulic_mise(gpu,
                      params,
                      nullptr,
                      nullptr,
                      nullptr,
                      nullptr,
                      &sediment,
                      &flow,
                      &erosion_map,
                      &deposition_map);

  const float change = rms(cpu - z0);
  EXPECT_GT(change, 0.f);
  EXPECT_LT(rms(gpu - cpu), 0.15f * change);
  EXPECT_GE(sediment.min(), 0.f);
  EXPECT_GT(flow.min(), 0.f);
  EXPECT_GT(erosion_map.max(), 0.f);
}

TEST(HydraulicMiseGPU, Determinism)
{
  const Array z0 = gpu_test_terrain({256, 256});
  Array       a = z0;
  Array       b = z0;
  gpu::hydraulic_mise(a);
  gpu::hydraulic_mise(b);
  EXPECT_EQ(a.vector, b.vector);
}

TEST(HydraulicMiseGPU, BedrockConstraint)
{
  const Array z0 = gpu_test_terrain({128, 128});
  const Array bedrock = z0 - 0.01f;
  Array       z = z0;
  gpu::hydraulic_mise(z, MiseParams(), &bedrock);

  for (size_t i = 0; i < z.vector.size(); ++i)
    EXPECT_GE(z.vector[i], bedrock.vector[i] - 1e-5f);
}

TEST(HydraulicMiseGPU, FlatRegion)
{
  Array z({128, 128}, 0.5f);
  gpu::hydraulic_mise(z);
  EXPECT_NEAR(z.min(), 0.5f, 1e-4f);
  EXPECT_NEAR(z.max(), 0.5f, 1e-4f);
}
