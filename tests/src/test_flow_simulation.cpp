#include "highmap.hpp"
#include "highmap/internal/assert.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(FlowSimulation, NonNegativity)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z);

  Array depth_map(shape, 1.f);
  Array water_depth = gpu::flow_simulation(z, 0.05f, depth_map, 50);

  // water depth must remain non-negative everywhere
  EXPECT_GE(water_depth.min(), 0.f);
}

TEST(FlowSimulationViscous, MassConservationFlatDomain)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f); // flat terrain

  // localized water droplet in center
  Array depth_map =
      disk(shape, 0.2f, 8.f, nullptr, nullptr, nullptr, {0.5f, 0.5f});
  float water_height = 0.1f;
  Array d_init = water_height * depth_map;
  float initial_volume = d_init.sum();

  Array water_depth = gpu::flow_simulation_viscous(z,
                                                   water_height,
                                                   depth_map,
                                                   100,
                                                   0.1f,
                                                   0.f, // no dry-out
                                                   1.f,
                                                   2.5f);

  // non-negativity
  EXPECT_GE(water_depth.min(), 0.f);

  // mass conservation on flat domain with central droplet away from boundaries
  float final_volume = water_depth.sum();
  EXPECT_NEAR(initial_volume, final_volume, initial_volume * 1e-2f);
}

TEST(FlowSimulationViscous, NoSpuriousMassFromDryRidge)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  // tall dry ridge on left half
  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x / 2; ++i)
    {
      z(i, j) = 10.f;
    }
  }

  // water pool only on right half (depression/valley)
  Array depth_map(shape, 0.f);
  for (int j = 16; j < 48; ++j)
  {
    for (int i = 36; i < 60; ++i)
    {
      depth_map(i, j) = 1.f;
    }
  }

  float water_height = 0.05f;
  Array d_init = water_height * depth_map;
  float initial_volume = d_init.sum();

  Array water_depth = gpu::flow_simulation_viscous(z,
                                                   water_height,
                                                   depth_map,
                                                   100,
                                                   0.1f,
                                                   0.f,
                                                   1.f,
                                                   2.5f);

  // dry ridge on left must not have gained phantom fluid or caused total volume
  // explosion
  float final_volume = water_depth.sum();
  EXPECT_LE(final_volume, initial_volume * 1.05f);
  EXPECT_GE(water_depth.min(), 0.f);
}

TEST(FlowSimulationViscous, IterationParityAndDeterminism)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z);

  Array       depth_map(shape, 1.f);
  const float water_height = 0.05f;

  Array d_even = gpu::flow_simulation_viscous(z, water_height, depth_map, 50);
  Array d_odd = gpu::flow_simulation_viscous(z, water_height, depth_map, 51);
  Array d_even_again = gpu::flow_simulation_viscous(z,
                                                    water_height,
                                                    depth_map,
                                                    50);

  // deterministic
  EXPECT_EQ(d_even.vector, d_even_again.vector);

  // evolution check
  const float s_even = d_even.sum();
  const float s_odd = d_odd.sum();
  EXPECT_GT(s_even, 0.f);
  EXPECT_NEAR(s_odd, s_even, 0.05f * s_even);
  EXPECT_NE(d_even.vector, (water_height * depth_map).vector);
  EXPECT_GE(d_odd.min(), 0.f);
}

TEST(FlowSimulationViscous, ZeroIterationsReturnsInitialState)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {32, 48};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 3);
  remap(z);

  Array depth_map = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 5);
  remap(depth_map);

  Array d = gpu::flow_simulation_viscous(z, 0.1f, depth_map, 0);

  EXPECT_EQ(d.vector, (0.1f * depth_map).vector);
}

TEST(FlowSimulationViscous, OutflowBoundaries)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  // tilt terrain down towards right (+x)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      z(i, j) = 1.f - (float)i / (float)shape.x;

  Array depth_map(shape, 1.f);
  float water_height = 0.05f;

  Array d_closed = gpu::flow_simulation_viscous(z,
                                                water_height,
                                                depth_map,
                                                100,
                                                0.1f,
                                                0.f,
                                                1.f,
                                                2.5f,
                                                0.f,
                                                false);

  Array d_outflow = gpu::flow_simulation_viscous(z,
                                                 water_height,
                                                 depth_map,
                                                 100,
                                                 0.1f,
                                                 0.f,
                                                 1.f,
                                                 2.5f,
                                                 0.f,
                                                 true);

  EXPECT_LT(d_outflow.sum(), d_closed.sum());
}

TEST(FlowSimulationViscous, Evaporation)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);
  Array            depth_map(shape, 1.f);
  float            water_height = 0.1f;

  Array d_no_evap = gpu::flow_simulation_viscous(z,
                                                 water_height,
                                                 depth_map,
                                                 50,
                                                 0.1f,
                                                 0.f,
                                                 1.f,
                                                 2.5f,
                                                 0.f);

  Array d_evap = gpu::flow_simulation_viscous(z,
                                              water_height,
                                              depth_map,
                                              50,
                                              0.1f,
                                              0.f,
                                              1.f,
                                              2.5f,
                                              0.1f);

  EXPECT_LT(d_evap.sum(), d_no_evap.sum());
}

TEST(FlowSimulation, VelocityExport)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z);

  Array depth_map(shape, 1.f);
  Array u(shape);
  Array v(shape);

  Array water_depth = gpu::flow_simulation(z,
                                           0.05f,
                                           depth_map,
                                           20,
                                           0.5f,
                                           true,
                                           0.01f,
                                           0.f,
                                           nullptr,
                                           0.f,
                                           0.f,
                                           false,
                                           &u,
                                           &v);

  EXPECT_EQ(u.shape, shape);
  EXPECT_EQ(v.shape, shape);
  EXPECT_GE(water_depth.min(), 0.f);
}

TEST(FlowSimulation, OutflowBoundaries)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  // tilt terrain down towards right (+x)
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      z(i, j) = 1.f - (float)i / (float)shape.x;

  Array depth_map(shape, 1.f);
  float water_height = 0.05f;

  // run with closed boundaries
  Array d_closed = gpu::flow_simulation(z,
                                        water_height,
                                        depth_map,
                                        100,
                                        0.5f,
                                        true,
                                        0.01f,
                                        0.f,
                                        nullptr,
                                        0.f,
                                        0.f,
                                        false);

  // run with outflow boundaries
  Array d_outflow = gpu::flow_simulation(z,
                                         water_height,
                                         depth_map,
                                         100,
                                         0.5f,
                                         true,
                                         0.01f,
                                         0.f,
                                         nullptr,
                                         0.f,
                                         0.f,
                                         true);

  // outflow boundaries must allow water to leave the domain
  EXPECT_LT(d_outflow.sum(), d_closed.sum());
}

TEST(FlowSimulation, RainAndEvaporation)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);
  Array            depth_map(shape, 0.f); // start dry

  // simulation with rain
  Array d_rain = gpu::flow_simulation(z,
                                      1.f,
                                      depth_map,
                                      50,
                                      0.1f,
                                      false,
                                      0.f,
                                      0.f,
                                      nullptr,
                                      0.01f, // rain rate
                                      0.f);

  EXPECT_GT(d_rain.sum(), 0.f);

  // simulation with evaporation on wet terrain
  Array d_wet(shape, 1.f);
  Array d_evap = gpu::flow_simulation(z,
                                      0.1f,
                                      d_wet,
                                      50,
                                      0.1f,
                                      false,
                                      0.f,
                                      0.f,
                                      nullptr,
                                      0.f,
                                      0.1f); // evap rate

  EXPECT_LT(d_evap.sum(), (0.1f * d_wet).sum());
}

TEST(FlowSimulation, IterationParityAndDeterminism)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z);

  Array       depth_map(shape, 1.f);
  const float water_height = 0.05f;

  Array d_even = gpu::flow_simulation(z, water_height, depth_map, 50);
  Array d_odd = gpu::flow_simulation(z, water_height, depth_map, 51);
  Array d_even_again = gpu::flow_simulation(z, water_height, depth_map, 50);

  // deterministic
  EXPECT_EQ(d_even.vector, d_even_again.vector);

  // one more step changes little, but the field must have evolved
  const float s_even = d_even.sum();
  const float s_odd = d_odd.sum();
  EXPECT_GT(s_even, 0.f);
  EXPECT_NEAR(s_odd, s_even, 0.05f * s_even);
  EXPECT_NE(d_even.vector, (water_height * depth_map).vector);
  EXPECT_GE(d_odd.min(), 0.f);
}

TEST(FlowSimulation, ZeroIterationsReturnsInitialState)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {32, 48};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 3);
  remap(z);

  Array depth_map = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 5);
  remap(depth_map);

  Array u(shape, 1.f);
  Array v(shape, 1.f);

  Array d = gpu::flow_simulation(z,
                                 0.1f,
                                 depth_map,
                                 0,
                                 0.5f,
                                 true,
                                 0.01f,
                                 0.f,
                                 nullptr,
                                 0.f,
                                 0.f,
                                 false,
                                 &u,
                                 &v);

  EXPECT_EQ(d.vector, (0.1f * depth_map).vector);
  EXPECT_EQ(u.shape, shape);
  EXPECT_EQ(v.shape, shape);
  EXPECT_FLOAT_EQ(u.max(), 0.f);
  EXPECT_FLOAT_EQ(v.max(), 0.f);
}

TEST(FlowSimulation, RainMapOfOnesEqualsUniformRain)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z);

  Array depth_map(shape, 0.f); // start dry
  Array ones(shape, 1.f);

  Array d_map = gpu::flow_simulation(z,
                                     1.f,
                                     depth_map,
                                     30,
                                     0.1f,
                                     false,
                                     0.f,
                                     0.f,
                                     &ones,
                                     0.02f,
                                     0.f,
                                     false);
  Array d_uniform = gpu::flow_simulation(z,
                                         1.f,
                                         depth_map,
                                         30,
                                         0.1f,
                                         false,
                                         0.f,
                                         0.f,
                                         nullptr,
                                         0.02f,
                                         0.f,
                                         false);

  EXPECT_GT(d_map.sum(), 0.f);
  EXPECT_EQ(d_map.vector, d_uniform.vector);
}

TEST(FlowSimulation, TiledDistributedExecution)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {32, 32};
  const int        halo = 8;

  Array z_arr = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z_arr);

  Array depth_map_arr(shape, 1.f);

  for (auto [mode, storage_mode] :
       {std::pair{ForEachMode::VA_SEQUENTIAL, StorageMode::VA_DISK_LRU_STREAM},
        std::pair{ForEachMode::VA_DISTRIBUTED, StorageMode::VA_DISK_LRU_FULL},
        std::pair{ForEachMode::VA_DISTRIBUTED,
                  StorageMode::VA_DISK_LRU_STREAM}})
  {
    ComputeMode cm{.mode = mode, .trim_storage = true};

    VirtualArray z(shape, tile_shape, halo, storage_mode);
    VirtualArray depth_map(shape, tile_shape, halo, storage_mode);
    VirtualArray water_out(shape, tile_shape, halo, storage_mode);

    z.from_array(z_arr, cm);
    depth_map.from_array(depth_map_arr, cm);

    for_each_tile(
        {&z, &depth_map},
        {&water_out},
        [&](std::vector<const Array *> p_arrays_in,
            std::vector<Array *>       p_arrays_out,
            const UvTile              &region,
            ICommunicator             &comm)
        {
          auto [pa_z, pa_depth] = unpack<2>(p_arrays_in);
          auto [pa_water] = unpack<1>(p_arrays_out);

          if (mode == ForEachMode::VA_SEQUENTIAL)
          {
            EXPECT_LE(z.live_tile_count(), 2u);
            EXPECT_LE(water_out.live_tile_count(), 2u);
          }

          *pa_water = gpu::flow_simulation(*pa_z,
                                           0.05f,
                                           *pa_depth,
                                           40,
                                           0.5f,
                                           true,
                                           0.01f,
                                           0.f,
                                           nullptr,
                                           0.f,
                                           0.f,
                                           false,
                                           nullptr,
                                           nullptr,
                                           10,
                                           region,
                                           comm);
        },
        cm);

    Array res = water_out.to_array(cm);

    EXPECT_GT(res.sum(), 0.f);
    EXPECT_GE(res.min(), 0.f);

    if (mode == ForEachMode::VA_SEQUENTIAL)
    {
      EXPECT_LE(water_out.live_tile_count(), 2u);
    }
  }
}

TEST(FlowSimulationViscous, TiledDistributedExecution)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {32, 32};
  const int        halo = 8;

  Array z_arr = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z_arr);

  Array depth_map_arr(shape, 1.f);

  for (auto [mode, storage_mode] :
       {std::pair{ForEachMode::VA_SEQUENTIAL, StorageMode::VA_DISK_LRU_STREAM},
        std::pair{ForEachMode::VA_DISTRIBUTED, StorageMode::VA_DISK_LRU_FULL},
        std::pair{ForEachMode::VA_DISTRIBUTED,
                  StorageMode::VA_DISK_LRU_STREAM}})
  {
    ComputeMode cm{.mode = mode, .trim_storage = true};

    VirtualArray z(shape, tile_shape, halo, storage_mode);
    VirtualArray depth_map(shape, tile_shape, halo, storage_mode);
    VirtualArray water_out(shape, tile_shape, halo, storage_mode);

    z.from_array(z_arr, cm);
    depth_map.from_array(depth_map_arr, cm);

    for_each_tile(
        {&z, &depth_map},
        {&water_out},
        [&](std::vector<const Array *> p_arrays_in,
            std::vector<Array *>       p_arrays_out,
            const UvTile              &region,
            ICommunicator             &comm)
        {
          auto [pa_z, pa_depth] = unpack<2>(p_arrays_in);
          auto [pa_water] = unpack<1>(p_arrays_out);

          if (mode == ForEachMode::VA_SEQUENTIAL)
          {
            EXPECT_LE(z.live_tile_count(), 2u);
            EXPECT_LE(water_out.live_tile_count(), 2u);
          }

          *pa_water = gpu::flow_simulation_viscous(*pa_z,
                                                   0.05f,
                                                   *pa_depth,
                                                   40,
                                                   0.1f,
                                                   0.f,
                                                   1.f,
                                                   2.5f,
                                                   0.f,
                                                   false,
                                                   0.f,
                                                   0.f,
                                                   0.f,
                                                   0.f,
                                                   10,
                                                   region,
                                                   comm);
        },
        cm);

    Array res = water_out.to_array(cm);

    EXPECT_GT(res.sum(), 0.f);
    EXPECT_GE(res.min(), 0.f);

    if (mode == ForEachMode::VA_SEQUENTIAL)
    {
      EXPECT_LE(water_out.live_tile_count(), 2u);
    }
  }
}

TEST(FlowSimulationViscous, SteepCliffStabilityAndLargeDt)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  // steep cliff on left half
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x / 2; ++i)
      z(i, j) = 5.f;

  Array depth_map =
      disk(shape, 0.15f, 8.f, nullptr, nullptr, nullptr, {0.35f, 0.5f});
  const float water_height = 0.2f;
  const float initial_vol = (water_height * depth_map).sum();

  // deliberately large dt that would blow up an explicit PDE solver
  Array res = gpu::flow_simulation_viscous(z,
                                           water_height,
                                           depth_map,
                                           80,
                                           /* dt */ 10.f,
                                           /* dry_out_ratio */ 0.f,
                                           /* viscosity */ 1.f,
                                           /* power */ 2.5f);

  EXPECT_GE(res.min(), 0.f);
  EXPECT_TRUE(std::isfinite(res.sum()));
  EXPECT_NEAR(res.sum(), initial_vol, initial_vol * 1e-3f);
}

TEST(FlowSimulationViscous, YieldStressArrestsFlow)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  Array depth_map =
      disk(shape, 0.12f, 8.f, nullptr, nullptr, nullptr, {0.5f, 0.5f});
  const float water_height = 0.1f;

  Array d_free = gpu::flow_simulation_viscous(z,
                                              water_height,
                                              depth_map,
                                              60,
                                              0.1f,
                                              0.f,
                                              1.f,
                                              2.5f,
                                              0.f,
                                              false,
                                              /* yield_stress */ 0.f,
                                              /* friction_slope */ 0.f);

  Array d_yield = gpu::flow_simulation_viscous(z,
                                               water_height,
                                               depth_map,
                                               60,
                                               0.1f,
                                               0.f,
                                               1.f,
                                               2.5f,
                                               0.f,
                                               false,
                                               /* yield_stress */ 0.5f,
                                               /* friction_slope */ 0.5f);

  // yield stress + friction should keep peak depth higher (less spreading)
  EXPECT_GT(d_yield.max(), d_free.max());
  EXPECT_GE(d_yield.min(), 0.f);
}

TEST(FlowSimulationViscous, SolidificationConservesTotalMass)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  Array depth_map =
      disk(shape, 0.15f, 8.f, nullptr, nullptr, nullptr, {0.5f, 0.5f});
  const float water_height = 0.1f;
  const float initial_vol = (water_height * depth_map).sum();

  Array res = gpu::flow_simulation_viscous(z,
                                           water_height,
                                           depth_map,
                                           60,
                                           0.05f,
                                           0.f,
                                           1.f,
                                           2.5f,
                                           0.f,
                                           false,
                                           /* yield_stress */ 0.f,
                                           /* friction_slope */ 0.f,
                                           /* solidification_rate */ 0.5f,
                                           /* inflow_ratio */ 0.f);

  EXPECT_GE(res.min(), 0.f);
  EXPECT_NEAR(res.sum(), initial_vol, initial_vol * 1e-3f);
}

TEST(FlowSimulationViscous, ProgressiveInflow)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {64, 64};
  Array            z(shape, 0.f);

  Array depth_map =
      disk(shape, 0.1f, 8.f, nullptr, nullptr, nullptr, {0.5f, 0.5f});
  const float water_height = 0.1f;
  const float expected_vol = (water_height * depth_map).sum();

  Array res = gpu::flow_simulation_viscous(z,
                                           water_height,
                                           depth_map,
                                           40,
                                           0.05f,
                                           0.f,
                                           1.f,
                                           2.5f,
                                           0.f,
                                           false,
                                           /* yield_stress */ 0.f,
                                           /* friction_slope */ 0.f,
                                           /* solidification_rate */ 0.f,
                                           /* inflow_ratio */ 0.5f);

  EXPECT_GE(res.min(), 0.f);
  EXPECT_NEAR(res.sum(), expected_vol, expected_vol * 1e-2f);
}

TEST(FlowSimulationViscous, MultiscaleVirtualArray)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {64, 64};
  const int        halo = 8;

  Array z_arr = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z_arr);

  Array depth_map_arr =
      disk(shape, 0.15f, 8.f, nullptr, nullptr, nullptr, {0.5f, 0.5f});
  const float water_height = 0.1f;
  const float initial_vol = (water_height * depth_map_arr).sum();

  ComputeMode cm{.mode = ForEachMode::VA_SEQUENTIAL, .trim_storage = false};

  VirtualArray z(shape, tile_shape, halo, StorageMode::VA_DISK_LRU_FULL);
  VirtualArray dmap(shape, tile_shape, halo, StorageMode::VA_DISK_LRU_FULL);
  z.from_array(z_arr, cm);
  dmap.from_array(depth_map_arr, cm);

  VirtualArray out = va::flow_simulation_viscous(cm,
                                                 z,
                                                 water_height,
                                                 dmap,
                                                 60,
                                                 /* cutoff_resolution */ 64,
                                                 0.05f,
                                                 0.f,
                                                 1.f,
                                                 2.5f,
                                                 0.f,
                                                 false,
                                                 0.05f,
                                                 0.05f,
                                                 0.f,
                                                 0.f);

  Array res = out.to_array(cm);

  EXPECT_GE(res.min(), 0.f);
  EXPECT_TRUE(std::isfinite(res.sum()));
  EXPECT_NEAR(res.sum(), initial_vol, initial_vol * 0.05f);
}

TEST(FlowSimulation, MultiscaleVirtualArray)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {64, 64};
  const int        halo = 8;

  Array z_arr = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z_arr);

  Array depth_map_arr(shape, 1.f);

  ComputeMode cm{.mode = ForEachMode::VA_SEQUENTIAL, .trim_storage = false};

  VirtualArray z(shape, tile_shape, halo, StorageMode::VA_DISK_LRU_FULL);
  VirtualArray dmap(shape, tile_shape, halo, StorageMode::VA_DISK_LRU_FULL);
  VirtualArray vel_u;
  VirtualArray vel_v;
  z.from_array(z_arr, cm);
  dmap.from_array(depth_map_arr, cm);

  VirtualArray out = va::flow_simulation(cm,
                                         z,
                                         0.05f,
                                         dmap,
                                         60,
                                         /* cutoff_resolution */ 64,
                                         0.5f,
                                         true,
                                         0.01f,
                                         0.f,
                                         nullptr,
                                         0.f,
                                         0.f,
                                         false,
                                         &vel_u,
                                         &vel_v);

  Array res = out.to_array(cm);
  Array u = vel_u.to_array(cm);
  Array v = vel_v.to_array(cm);

  EXPECT_GT(res.sum(), 0.f);
  EXPECT_GE(res.min(), 0.f);
  EXPECT_TRUE(std::isfinite(res.sum()));
  EXPECT_EQ(u.shape, shape);
  EXPECT_EQ(v.shape, shape);
}
