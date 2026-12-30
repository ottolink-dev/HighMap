#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "highmap.hpp"

#include <gtest/gtest.h>

TEST(FlowFixingMST, DijkstraModePreservesShapeAndNonEmpty)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  42);
  hmap::remap(z);

  float       riverbed_talus = 0.01f / shape.x;
  hmap::Array z_fixed = hmap::flow_fixing_mst(
      z,
      riverbed_talus,
      0.95f,
      2.f,
      10.f,
      0.5f,
      4,
      1e-4f,
      true,
      4.f,
      hmap::RadialProfile::RP_SMOOTHSTEP_UPPER,
      2.f,
      nullptr,
      false);

  EXPECT_EQ(z_fixed.shape.x, shape.x);
  EXPECT_EQ(z_fixed.shape.y, shape.y);
}

TEST(FlowFixingMST, MidpointModePreservesShapeAndNonEmpty)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  42);
  hmap::remap(z);

  float       riverbed_talus = 0.01f / shape.x;
  hmap::Array z_fixed = hmap::flow_fixing_mst(
      z,
      riverbed_talus,
      0.95f,
      2.f,
      10.f,
      0.5f,
      4,
      1e-4f,
      true,
      4.f,
      hmap::RadialProfile::RP_SMOOTHSTEP_UPPER,
      2.f,
      nullptr,
      true);

  EXPECT_EQ(z_fixed.shape.x, shape.x);
  EXPECT_EQ(z_fixed.shape.y, shape.y);
}

TEST(FlowFixingMST, MidpointReducesSinks)
{
  glm::ivec2  shape = {128, 128};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {3.f, 3.f},
                                  123);
  hmap::remap(z);

  std::vector<glm::ivec2> sinks_before = hmap::find_flow_sinks(z);

  float       riverbed_talus = 0.01f / shape.x;
  hmap::Array z_fixed = hmap::flow_fixing_mst(
      z,
      riverbed_talus,
      0.95f,
      2.f,
      50.f,
      0.5f,
      4,
      1e-4f,
      true,
      4.f,
      hmap::RadialProfile::RP_SMOOTHSTEP_UPPER,
      2.f,
      nullptr,
      true);

  std::vector<glm::ivec2> sinks_after = hmap::find_flow_sinks(z_fixed);

  // sink count should be significantly reduced or equal
  EXPECT_LE(sinks_after.size(), sinks_before.size());
}

TEST(FlowFixingMST, TriangulatedPathsAndCarving)
{
  glm::ivec2  shape = {64, 64};
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                  {2.f, 2.f},
                                  42);
  hmap::remap(z);

  // generate paths via triangulated mesh
  std::vector<hmap::Path> paths = hmap::flow_fixing_mst_paths(z,
                                                              512,
                                                              42,
                                                              0.001f);

  // verify paths structure
  for (const auto &path : paths)
  {
    EXPECT_GE(path.size(), 2);
    // verify coordinates are within [0, 1] bounding box
    for (size_t i = 0; i < path.size(); ++i)
    {
      const auto &pt = path[i];
      EXPECT_GE(pt.x, 0.f);
      EXPECT_LE(pt.x, 1.f);
      EXPECT_GE(pt.y, 0.f);
      EXPECT_LE(pt.y, 1.f);
    }
  }

  // test carving via triangulated flow fixing
  hmap::Array z_tri_fixed = hmap::flow_fixing_mst_triangulated(z,
                                                               512,
                                                               42,
                                                               0.001f,
                                                               0.95f,
                                                               2.f,
                                                               10.f,
                                                               1e-4f,
                                                               4.f);

  EXPECT_EQ(z_tri_fixed.shape.x, shape.x);
  EXPECT_EQ(z_tri_fixed.shape.y, shape.y);
}

TEST(FlowFixingMST, VirtualArrayTriangulatedExecution)
{
  glm::ivec2        shape = {128, 128};
  glm::ivec2        tile_shape = {64, 64};
  int               halo = 16;
  hmap::ComputeMode cm;

  hmap::Array z_arr = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      {2.f, 2.f},
                                      42,
                                      8,
                                      2.f,
                                      0.5f,
                                      1.f,
                                      nullptr,
                                      nullptr,
                                      nullptr,
                                      {0.f, 1.f, 0.f, 1.f});

  hmap::VirtualArray z_va(shape, tile_shape, halo, hmap::StorageMode::VA_RAM);
  z_va.from_array(z_arr, cm);

  hmap::VirtualArray z_fixed_va = hmap::va::flow_fixing_mst_triangulated(
      cm,
      z_va,
      512,                                      // control_points_count
      42,                                       // seed
      0.001f,                                   // riverbed_talus
      0.95f,                                    // elevation_ratio
      2.f,                                      // distance_exponent
      10.f,                                     // upward_penalization
      1e-4f,                                    // minimum_depth
      4.f,                                      // merging_distance
      hmap::RadialProfile::RP_SMOOTHSTEP_UPPER, // radial_profile
      2.f);

  hmap::Array z_fixed_arr = hmap::flow_fixing_mst_triangulated(
      z_arr,
      512,
      42,
      0.001f,
      0.95f,
      2.f,
      10.f,
      1e-4f,
      4.f,
      hmap::RadialProfile::RP_SMOOTHSTEP_UPPER,
      2.f);

  hmap::Array z_va_to_arr = z_fixed_va.to_array(cm);

  float max_diff = 0.f;
  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      float d = std::abs(z_fixed_arr(i, j) - z_va_to_arr(i, j));
      max_diff = std::max(max_diff, d);
    }
  }

  EXPECT_NEAR(max_diff, 0.f, 0.1f);
}

TEST(FlowAccumulationDinf, StandaloneVsTiledCommunicator)
{
  glm::ivec2 shape = {64, 64};
  glm::ivec2 tile_shape = {32, 32};
  const int  halo = 4;
  glm::vec4  bbox = {0.f, 1.f, 0.f, 1.f};

  // Generate test terrain: inclined plane with some perlin noise
  hmap::Array z = hmap::noise(hmap::NoiseType::PERLIN, shape, {2.f, 2.f}, 42);
  hmap::remap(z, 0.f, 0.5f);

  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      // Sloping from (0,0) down to (63,63)
      z(i, j) += 2.0f - float(i + j) / float(shape.x + shape.y);
    }
  }

  // 1. Monolithic standalone reference
  hmap::Array facc_ref = hmap::flow_accumulation_dinf(z, 0.1f);

  EXPECT_EQ(facc_ref.shape.x, shape.x);
  EXPECT_EQ(facc_ref.shape.y, shape.y);
  EXPECT_GT(facc_ref.max(), 1.f);
  EXPECT_GE(facc_ref.min(), 1.f);

  // 2. Distributed execution across tiles using for_each_tile with
  // ICommunicator
  hmap::VirtualArray z_va(shape, tile_shape, halo, hmap::StorageMode::VA_RAM);
  hmap::VirtualArray facc_va(shape,
                             tile_shape,
                             halo,
                             hmap::StorageMode::VA_RAM);

  hmap::ComputeMode cm{.mode = hmap::ForEachMode::VA_DISTRIBUTED};
  z_va.from_array(z, cm);

  hmap::for_each_tile(
      {&z_va},
      {&facc_va},
      [&](std::vector<const hmap::Array *> p_arrays_in,
          std::vector<hmap::Array *>       p_arrays_out,
          const hmap::UvTile              &region,
          hmap::ICommunicator             &comm)
      {
        auto [pa_z] = hmap::unpack<1>(p_arrays_in);
        auto [pa_facc] = hmap::unpack<1>(p_arrays_out);

        *pa_facc = hmap::flow_accumulation_dinf(*pa_z, 0.1f, 0, region, comm);
      },
      cm);

  hmap::Array facc_tiled = facc_va.to_array(cm);

  EXPECT_EQ(facc_tiled.shape.x, shape.x);
  EXPECT_EQ(facc_tiled.shape.y, shape.y);
  EXPECT_GE(facc_tiled.min(), 1.f);

  // Flow accumulation should have accumulated significantly in downstream
  // regions
  EXPECT_GT(facc_tiled.max(), 10.f);

  // Mean flow accumulation between monolithic and tiled should correlate well
  EXPECT_NEAR(facc_tiled.mean(), facc_ref.mean(), facc_ref.mean() * 0.35f);
}

namespace
{

void expect_all_cells_drain(const hmap::Array &z)
{
  const std::vector<glm::ivec2> sinks = hmap::find_flow_sinks(z);
  EXPECT_TRUE(sinks.empty()) << "remaining interior sinks: " << sinks.size();

  const hmap::Array lengths = hmap::path_length_to_outlet(z);

  int trapped_cells = 0;

  for (int j = 0; j < z.shape.y; ++j)
  {
    for (int i = 0; i < z.shape.x; ++i)
    {
      if (lengths(i, j) < 1.f) ++trapped_cells;
    }
  }

  EXPECT_EQ(trapped_cells, 0);
}

void expect_all_non_outlets_descend(const hmap::Array  &z,
                                    const std::uint8_t *p_outlets)
{
  constexpr int dx8[8] = {1, 1, 0, -1, -1, -1, 0, 1};
  constexpr int dy8[8] = {0, 1, 1, 1, 0, -1, -1, -1};

  const int nx = z.shape.x;
  const int ny = z.shape.y;

  int stuck_cells = 0;

  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      if (p_outlets[j * nx + i]) continue;

      bool has_lower = false;

      for (int k = 0; k < 8; ++k)
      {
        const int xx = i + dx8[k];
        const int yy = j + dy8[k];

        if (xx < 0 || yy < 0 || xx >= nx || yy >= ny) continue;

        if (z(xx, yy) < z(i, j))
        {
          has_lower = true;
          break;
        }
      }

      if (!has_lower) ++stuck_cells;
    }
  }

  EXPECT_EQ(stuck_cells, 0);
}

} // namespace

TEST(FlowFixingPriorityFlood, FbmModesGuaranteeFullDrainage)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                       {4.f, 4.f},
                                  42);
  hmap::remap(z);

  const float talus = 1e-4f;

  // pure carve with FIFO depression order
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z, talus, 1.f, false, false));

  // pure carve with min-heap depression order
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z, talus, 1.f, true, false));

  // pure fill
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z, talus, 0.f, true, false));

  // hybrid blend of fill and carve
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z, talus, 0.5f, true, false));
}

TEST(FlowFixingPriorityFlood, BankWideningAndNoisePreserveDrainage)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                       {4.f, 4.f},
                                  7);
  hmap::remap(z);

  hmap::Array noise_r = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                        shape,
                                        {8.f, 8.f},
                                        99);
  hmap::remap(noise_r, -0.8f, 0.8f);

  // linear talus widening (shoulder_height = 0)
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z, 1e-4f, 1.f, false, true, 0.05f, 0.f));

  // feathered shoulder widening with noise modulation
  const hmap::Array z_carved = hmap::flow_fixing_priority_flood(z,
                                                                1e-4f,
                                                                1.f,
                                                                true,
                                                                true,
                                                                0.05f,
                                                                0.02f,
                                                                &noise_r);
  expect_all_cells_drain(z_carved);

  // hybrid blend plus bank widening
  expect_all_cells_drain(hmap::flow_fixing_priority_flood(z,
                                                          1e-4f,
                                                          0.5f,
                                                          true,
                                                          true,
                                                          0.05f,
                                                          0.02f,
                                                          &noise_r));

  // downstream distance-to-source channel widening preserves drainage and
  // carves wider valleys than constant-width bank relaxation
  const hmap::Array z_narrow = hmap::flow_fixing_priority_flood(z,
                                                                1e-4f,
                                                                1.f,
                                                                true,
                                                                true,
                                                                0.05f,
                                                                0.02f,
                                                                nullptr,
                                                                nullptr,
                                                                0.f);
  const hmap::Array z_wide = hmap::flow_fixing_priority_flood(z,
                                                              1e-4f,
                                                              1.f,
                                                              true,
                                                              true,
                                                              0.05f,
                                                              0.02f,
                                                              nullptr,
                                                              nullptr,
                                                              8.f,
                                                              0.5f);
  expect_all_cells_drain(z_wide);

  int carved_narrow = 0;
  int carved_wide = 0;

  for (int idx = 0; idx < shape.x * shape.y; ++idx)
  {
    EXPECT_LE(z_wide.vector[idx], z_narrow.vector[idx] + 1e-6f);

    if (z_narrow.vector[idx] < z.vector[idx] - 1e-5f) ++carved_narrow;
    if (z_wide.vector[idx] < z.vector[idx] - 1e-5f) ++carved_wide;
  }

  EXPECT_GT(carved_wide, carved_narrow);
}

TEST(FlowFixingPriorityFlood, AdversarialPlateausPrecisionAndSignCrossing)
{
  const glm::ivec2 shape = {64, 64};

  // flat zero terrain with zero talus (tests normal stepping under -Ofast)
  hmap::Array z_zero(shape, 0.f);
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_zero, 0.f, 1.f, false, false));
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_zero, 0.f, 0.f, false, false));
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_zero, 0.f, 0.5f, true, true));

  // high offset plateau where tiny talus underflows float32 subtraction
  hmap::Array z_high(shape, 100.f);
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_high, 1e-9f, 1.f, false, false));
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_high, 1e-9f, 0.f, false, false));

  // negative elevations crossing zero
  hmap::Array z_neg = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                      shape,
                                      {3.f, 3.f},
                                      13);
  hmap::remap(z_neg, -1.f, 0.5f);
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_neg, 0.f, 1.f, true, true));
  expect_all_cells_drain(
      hmap::flow_fixing_priority_flood(z_neg, 0.f, 0.f, true, false));
}

TEST(FlowFixingPriorityFlood, CraterFillCarveAndHybridBehavior)
{
  const glm::ivec2 shape = {65, 65};
  const int        cx = 32;
  const int        cy = 32;

  hmap::Array z(shape, 0.2f);

  // closed ring rim surrounding a deep central pit
  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      const float r = std::hypot(float(i - cx), float(j - cy));

      if (r < 10.f)
        z(i, j) = 0.2f;
      else if (r < 14.f)
        z(i, j) = 0.8f;
      else
        z(i, j) = 0.1f;
    }
  }

  const hmap::Array z_carve = hmap::flow_fixing_priority_flood(z,
                                                               1e-4f,
                                                               1.f,
                                                               true,
                                                               false);
  const hmap::Array z_fill = hmap::flow_fixing_priority_flood(z,
                                                              1e-4f,
                                                              0.f,
                                                              true,
                                                              false);
  const hmap::Array z_mix = hmap::flow_fixing_priority_flood(z,
                                                             1e-4f,
                                                             0.5f,
                                                             true,
                                                             false);

  expect_all_cells_drain(z_carve);
  expect_all_cells_drain(z_fill);
  expect_all_cells_drain(z_mix);

  // pure carve keeps pit bottom untouched; pure fill raises it to the rim
  EXPECT_FLOAT_EQ(z_carve(cx, cy), 0.2f);
  EXPECT_GT(z_fill(cx, cy), 0.79f);

  // hybrid stays strictly between pure carve and pure fill inside the pit
  EXPECT_GT(z_mix(cx, cy), z_carve(cx, cy) + 0.1f);
  EXPECT_LT(z_mix(cx, cy), z_fill(cx, cy) - 0.1f);
}

TEST(FlowFixingPriorityFlood, CustomOutletMaskAndEdgeCases)
{
  const glm::ivec2 shape = {64, 64};
  hmap::Array      z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                       {3.f, 3.f},
                                  21);
  hmap::remap(z);

  // single corner outlet
  std::vector<std::uint8_t> outlets(shape.x * shape.y, 0);
  outlets[0] = 1;

  const hmap::Array z_out = hmap::flow_fixing_priority_flood(z,
                                                             1e-4f,
                                                             1.f,
                                                             true,
                                                             true,
                                                             0.05f,
                                                             0.02f,
                                                             nullptr,
                                                             outlets.data());
  expect_all_non_outlets_descend(z_out, outlets.data());

  // empty array and mismatched noise return empty
  EXPECT_TRUE(hmap::flow_fixing_priority_flood(hmap::Array()).shape ==
              glm::ivec2(0, 0));

  hmap::Array bad_noise(glm::ivec2(8, 8), 0.f);
  EXPECT_TRUE(hmap::flow_fixing_priority_flood(z,
                                               1e-4f,
                                               1.f,
                                               false,
                                               true,
                                               0.05f,
                                               0.02f,
                                               &bad_noise)
                  .shape == glm::ivec2(0, 0));

  // degenerate 1x1 grid
  hmap::Array z_one(glm::ivec2(1, 1), 0.5f);
  EXPECT_FLOAT_EQ(hmap::flow_fixing_priority_flood(z_one)(0, 0), 0.5f);
}
