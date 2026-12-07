#include <cmath>

#include "highmap.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(MoistureTest, MonolithicMatchesWindPlusMoisture)
{
  const glm::ivec2 shape = {64, 64};
  const uint       seed = 42;

  Array z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, seed);
  remap(z);

  Array t = 1.f - 0.5f * z;

  const float angle = 25.f;
  const float speed = 1.f;
  const float sat_scale = 2.f;
  const float evap_rate = 0.25f;
  const float precip_rate = 0.5f;
  const int   n_iter = 32;
  const float dt = 1.f;
  const float uplift_scale = 1.f;

  Array u;
  Array v;
  Array w;

  gpu::wind_simulation_3d(z,
                          angle,
                          speed,
                          6,     // nz
                          0.25f, // layer_depth
                          0.05f, // stability
                          0.f,   // blocking
                          0.75f, // channeling
                          3,     // v_cycles
                          nullptr,
                          &u,
                          &v,
                          &w);

  Array p_ref;
  Array q_ref = moisture(t,
                         u,
                         v,
                         sat_scale,
                         evap_rate,
                         precip_rate,
                         n_iter,
                         dt,
                         nullptr,
                         &w,
                         uplift_scale,
                         &p_ref,
                         true);

  Array p_gpu;
  Array q_gpu = gpu::moisture(z,
                              t,
                              angle,
                              speed,
                              sat_scale,
                              evap_rate,
                              precip_rate,
                              n_iter,
                              dt,
                              nullptr,
                              uplift_scale,
                              &p_gpu,
                              true);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      EXPECT_NEAR(q_gpu(i, j), q_ref(i, j), 1e-5f);
      EXPECT_NEAR(p_gpu(i, j), p_ref(i, j), 1e-5f);
    }
}

TEST(MoistureTest, TiledMoistureIsNormalizedAndContinuous)
{
  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {64, 64};
  const int        halo = 16;
  const uint       seed = 123;

  Array z_mono = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, seed);
  remap(z_mono);
  Array t_mono = 1.f - 0.5f * z_mono;

  VirtualArray z_va(shape, tile_shape, halo, StorageMode::VA_RAM);
  VirtualArray t_va(shape, tile_shape, halo, StorageMode::VA_RAM);
  VirtualArray q_va(shape, tile_shape, halo, StorageMode::VA_RAM);
  VirtualArray p_va(shape, tile_shape, halo, StorageMode::VA_RAM);

  ComputeMode cm{.mode = ForEachMode::VA_DISTRIBUTED};

  z_va.from_array(z_mono, cm);
  t_va.from_array(t_mono, cm);

  for_each_tile(
      {&z_va, &t_va},
      {&q_va, &p_va},
      [](const std::vector<const Array *> &in,
         std::vector<Array *>             &out,
         const UvTile                     &region,
         ICommunicator                    &comm)
      {
        const Array &z = *in[0];
        const Array &t = *in[1];
        Array       &q = *out[0];
        Array       &p = *out[1];

        q = gpu::moisture(z,
                          t,
                          0.f,
                          1.f,
                          2.f,
                          0.25f,
                          0.5f,
                          32,
                          1.f,
                          nullptr,
                          1.f,
                          &p,
                          true,
                          0.75f,
                          region,
                          comm);
      },
      cm);

  Array q_tiled = q_va.to_array(cm);
  Array p_tiled = p_va.to_array(cm);

  EXPECT_GE(q_tiled.min(), 0.f);
  EXPECT_LE(q_tiled.max(), 1.f);
  EXPECT_GT(q_tiled.max(), 0.9f);
  EXPECT_GE(p_tiled.min(), 0.f);
  EXPECT_LE(p_tiled.max(), 1.f);
  EXPECT_GT(p_tiled.max(), 0.9f);

  // check continuity across tile boundaries at x = 63/64 and y = 63/64
  float max_jump_q = 0.f;
  for (int j = 0; j < shape.y; ++j)
    max_jump_q = std::max(max_jump_q,
                          std::abs(q_tiled(63, j) - q_tiled(64, j)));
  for (int i = 0; i < shape.x; ++i)
    max_jump_q = std::max(max_jump_q,
                          std::abs(q_tiled(i, 63) - q_tiled(i, 64)));

  EXPECT_LT(max_jump_q, 0.1f);
}
