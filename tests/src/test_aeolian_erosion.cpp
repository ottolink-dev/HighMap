#include <cmath>

#include "highmap.hpp"
#include "highmap/erosion/aeolian_erosion.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(AeolianErosion, VaMatchesDistributedSanity)
{
  gpu::init_opencl();

  const glm::ivec2 shape = {128, 128};
  const glm::ivec2 tile_shape = {64, 64};
  const int        halo = 8;
  const int        steps = 40;
  const glm::vec2  wind = {3.f, 0.f};

  Array z_arr = noise_fbm(NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  remap(z_arr);

  ComputeMode cm{.mode = ForEachMode::VA_SEQUENTIAL, .trim_storage = false};

  // --- va::aeolian_erosion (multiscale with cutoff_resolution < shape.x)

  VirtualArray z_va(shape, tile_shape, halo, StorageMode::VA_DISK_LRU_FULL);
  VirtualArray sed_va;
  z_va.from_array(z_arr, cm);

  va::aeolian_erosion(cm,
                      z_va,
                      steps,
                      /* cutoff_resolution */ 64,
                      1337u,
                      wind,
                      nullptr,
                      nullptr,
                      nullptr,
                      &sed_va);

  Array res_va = z_va.to_array(cm);
  Array sed_res = sed_va.to_array(cm);

  // --- distributed for_each_tile + hmap::aeolian_erosion

  VirtualArray z_dist(shape, tile_shape, halo, StorageMode::VA_DISK_LRU_FULL);
  z_dist.from_array(z_arr, cm);

  for_each_tile(
      {&z_dist},
      {&z_dist},
      [&](std::vector<const Array *> /* p_arrays_in */,
          std::vector<Array *> p_arrays_out,
          const UvTile        &region,
          ICommunicator       &comm)
      {
        Array *pa_z = p_arrays_out[0];

        hmap::aeolian_erosion(*pa_z,
                              steps,
                              1337u,
                              wind,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr,
                              -1.f,
                              0.001f,
                              0,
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

  Array res_dist = z_dist.to_array(cm);

  // --- sanity and comparison checks

  EXPECT_TRUE(std::isfinite(res_va.sum()));
  EXPECT_TRUE(std::isfinite(res_dist.sum()));
  EXPECT_GE(sed_res.min(), 0.f);
  EXPECT_NEAR(res_va.sum(), res_dist.sum(), std::abs(res_dist.sum()) * 0.05f);
  EXPECT_NEAR(res_va.mean(), res_dist.mean(), 0.05f);
}
