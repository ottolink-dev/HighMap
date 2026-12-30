#include <cmath>

#include "highmap/carving.hpp"
#include "highmap/hydrology/river_network.hpp"
#include "highmap/primitives.hpp"
#include "highmap/range.hpp"

#include <gtest/gtest.h>

namespace
{

// Helper: verify that every reach is strictly downhill and has consistent graph
// node references.
void verify_network_invariants(const hmap::RiverNetwork &net)
{
  ASSERT_EQ(net.node_kind.size(), net.graph.size());
  ASSERT_EQ(net.drainage_area.size(), net.graph.size());
  ASSERT_EQ(net.strahler.size(), net.graph.size());
  ASSERT_EQ(net.outlet_id.size(), net.graph.size());
  ASSERT_EQ(net.lake_id.size(), net.graph.size());

  for (const auto &reach : net.reaches)
  {
    ASSERT_GE(reach.node_indices.size(), 2u);
    ASSERT_EQ(reach.path.size(), reach.node_indices.size());
    ASSERT_EQ(reach.start_node, reach.node_indices.front());
    ASSERT_EQ(reach.end_node, reach.node_indices.back());
    EXPECT_GE(reach.strahler_order, 1);
    EXPECT_GT(reach.length, 0.f);

    for (size_t k = 1; k < reach.node_indices.size(); ++k)
    {
      const int u = reach.node_indices[k - 1];
      const int v = reach.node_indices[k];
      EXPECT_GT(net.graph[u].v, net.graph[v].v);
      EXPECT_FLOAT_EQ(reach.path[k - 1].v, net.graph[u].v);
      EXPECT_FLOAT_EQ(reach.path[k].v, net.graph[v].v);
    }
  }
}

// Helper: create a tilted valley terrain with a central bowl/lake depression.
hmap::Array make_terrain_with_lake(int nx, int ny)
{
  hmap::Array z({nx, ny}, 0.f);

  for (int j = 0; j < ny; ++j)
  {
    const float y = static_cast<float>(j) / static_cast<float>(ny - 1);

    for (int i = 0; i < nx; ++i)
    {
      const float x = static_cast<float>(i) / static_cast<float>(nx - 1);

      // tilted V-shaped valley draining toward y = 0
      float h = 0.2f + 0.6f * y + 0.35f * std::abs(x - 0.5f);

      // deep circular closed depression centered at (0.5, 0.45)
      const float dx = x - 0.5f;
      const float dy = y - 0.45f;
      const float r2 = dx * dx + dy * dy;

      if (r2 < 0.14f * 0.14f)
      {
        const float t = 1.f - r2 / (0.14f * 0.14f);
        h -= 0.35f * t * t;
      }

      z(i, j) = h;
    }
  }

  return z;
}

} // namespace

TEST(RiverNetwork, EmptyInput)
{
  hmap::Array        empty;
  hmap::RiverNetwork net = hmap::extract_river_network(empty);
  EXPECT_TRUE(net.empty());
  EXPECT_TRUE(net.reaches.empty());
  EXPECT_EQ(net.graph.size(), 0u);
}

TEST(RiverNetwork, AutomaticExtractionAndCarveCompatibility)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                       {4.f, 4.f},
                                  42);
  hmap::remap(z);

  hmap::RiverNetworkConfig cfg;
  cfg.area_threshold = 0.005f;
  cfg.lake_handling = hmap::LakeHandling::BREACH_THROUGH;

  hmap::RiverNetwork net = hmap::extract_river_network(z, cfg);

  ASSERT_FALSE(net.empty());
  EXPECT_FALSE(net.get_headwaters().empty());
  EXPECT_FALSE(net.get_outlets().empty());
  EXPECT_EQ(net.get_paths().size(), net.reaches.size());
  verify_network_invariants(net);

  // verify direct compatibility with carve_river
  hmap::Array z_carved = z;
  hmap::Array mask;
  hmap::carve_river(z_carved,
                    net.graph,
                    0.05f,
                    0.03f,
                    0.002f,
                    0.5f,
                    0.05f,
                    0.3f,
                    0.02f,
                    nullptr,
                    &mask);

  EXPECT_GT(mask.max(), 0.f);
}

TEST(RiverNetwork, StopAtLakeVsBreachThrough)
{
  hmap::Array z = make_terrain_with_lake(128, 128);

  // default: STOP_AT_LAKE
  hmap::RiverNetworkConfig cfg_stop;
  cfg_stop.area_threshold = 0.01f;
  cfg_stop.min_lake_cells = 16;
  cfg_stop.lake_handling = hmap::LakeHandling::STOP_AT_LAKE;

  hmap::RiverNetwork net_stop = hmap::extract_river_network(z, cfg_stop);
  ASSERT_FALSE(net_stop.empty());
  verify_network_invariants(net_stop);

  const auto lake_inlets = net_stop.get_lake_inlets();
  EXPECT_FALSE(lake_inlets.empty());

  for (int idx : lake_inlets)
    EXPECT_GE(net_stop.lake_id[idx], 0);

  // BREACH_THROUGH: continuous routing across the depression
  hmap::RiverNetworkConfig cfg_breach = cfg_stop;
  cfg_breach.lake_handling = hmap::LakeHandling::BREACH_THROUGH;

  hmap::RiverNetwork net_breach = hmap::extract_river_network(z, cfg_breach);
  ASSERT_FALSE(net_breach.empty());
  verify_network_invariants(net_breach);
  EXPECT_TRUE(net_breach.get_lake_inlets().empty());
  EXPECT_FALSE(net_breach.get_outlets().empty());
}

TEST(RiverNetwork, SeaLevelOutlets)
{
  const int   nx = 96;
  const int   ny = 96;
  hmap::Array z({nx, ny}, 0.f);

  for (int j = 0; j < ny; ++j)
  {
    const float y = static_cast<float>(j) / static_cast<float>(ny - 1);

    for (int i = 0; i < nx; ++i)
    {
      const float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      z(i, j) = 0.5f * y + 0.6f * std::abs(x - 0.5f);
    }
  }

  hmap::RiverNetworkConfig cfg;
  cfg.use_sea_level = true;
  cfg.sea_level = 0.2f;
  cfg.area_threshold = 0.01f;

  hmap::RiverNetwork net = hmap::extract_river_network(z, cfg);
  ASSERT_FALSE(net.empty());
  verify_network_invariants(net);

  // every outlet should stop near sea level (y ~ 0.4) instead of y = 0
  for (int idx : net.get_outlets())
    EXPECT_GT(net.graph[idx].y, 0.25f);
}

TEST(RiverNetwork, ManualSourcesAndHybridMode)
{
  const int   nx = 97;
  const int   ny = 97;
  hmap::Array z({nx, ny}, 0.f);

  for (int j = 0; j < ny; ++j)
  {
    const float y = static_cast<float>(j) / static_cast<float>(ny - 1);

    for (int i = 0; i < nx; ++i)
    {
      const float x = static_cast<float>(i) / static_cast<float>(nx - 1);
      z(i, j) = 0.4f * y + 0.6f * std::abs(x - 0.5f);
    }
  }

  // manual-only mode with two sources on opposite flanks of the valley
  hmap::RiverNetworkConfig cfg_manual;
  cfg_manual.auto_extract = false;
  cfg_manual.sources = {{0.25f, 0.85f}, {0.75f, 0.85f}};
  cfg_manual.source_snap_radius = 0.02f;

  hmap::RiverNetwork net_manual = hmap::extract_river_network(z, cfg_manual);
  ASSERT_FALSE(net_manual.empty());
  verify_network_invariants(net_manual);
  EXPECT_EQ(net_manual.get_headwaters().size(), 2u);
  EXPECT_GE(net_manual.get_confluences().size(), 1u);
  EXPECT_EQ(net_manual.get_outlets().size(), 1u);

  // hybrid mode: automatic main stem + manual flank tributary
  hmap::RiverNetworkConfig cfg_hybrid;
  cfg_hybrid.auto_extract = true;
  cfg_hybrid.area_threshold = 0.05f;
  cfg_hybrid.sources = {{0.2f, 0.7f}};

  hmap::RiverNetwork net_hybrid = hmap::extract_river_network(z, cfg_hybrid);
  ASSERT_FALSE(net_hybrid.empty());
  verify_network_invariants(net_hybrid);
  EXPECT_GE(net_hybrid.get_confluences().size(), 1u);
}

TEST(RiverNetwork, MaxBasinsAndPrecomputedFlowGraph)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                       {4.f, 4.f},
                                  7);
  hmap::remap(z);

  hmap::FlowGraph fg;
  fg.resize(shape.x, shape.y);
  fg.flood(z, nullptr, false, true, true);
  fg.receivers_steepest();
  fg.accumulate(z, nullptr, 1.f);

  hmap::RiverNetworkConfig cfg;
  cfg.area_threshold = 0.005f;
  cfg.lake_handling = hmap::LakeHandling::BREACH_THROUGH;
  cfg.max_basins = 2;

  hmap::RiverNetwork net = hmap::extract_river_network(z, fg, cfg);
  ASSERT_FALSE(net.empty());
  verify_network_invariants(net);
  EXPECT_LE(net.get_outlets().size(), 2u);
}

TEST(RiverNetwork, MeanderizeBeforeCarve)
{
  const glm::ivec2 shape = {128, 128};
  hmap::Array      z = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                  shape,
                                       {4.f, 4.f},
                                  42);
  hmap::remap(z);

  hmap::RiverNetworkConfig cfg;
  cfg.area_threshold = 0.005f;
  cfg.lake_handling = hmap::LakeHandling::BREACH_THROUGH;

  hmap::RiverNetwork net = hmap::extract_river_network(z, cfg);
  ASSERT_FALSE(net.empty());

  hmap::Graph gm = hmap::meanderize(net.graph, 0.15f, 0.1f, 1, 1, 4);
  EXPECT_GT(gm.size(), net.graph.size());

  hmap::Array z_carved = z;
  hmap::Array mask;
  hmap::carve_river(z_carved,
                    gm,
                    0.05f,
                    0.03f,
                    0.002f,
                    0.5f,
                    0.05f,
                    0.3f,
                    0.02f,
                    nullptr,
                    &mask);

  EXPECT_GT(mask.max(), 0.f);
}
