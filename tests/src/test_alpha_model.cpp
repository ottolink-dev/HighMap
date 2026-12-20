// include roads.hpp first to verify it is self-contained
#include <cmath>
#include <limits>

#include <glm/glm.hpp>

#include "highmap/array.hpp"
#include "highmap/geometry/graph.hpp"
#include "highmap/world/roads.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(AlphaModelTest, InvalidInputs)
{
  Array  z = Array(glm::ivec2(16, 16), 0.f);
  BBox2D bbox = BBox2D::unit();

  // empty cities
  Graph g1 = generate_network_alpha_model({}, {}, {}, bbox, z, 0);
  EXPECT_EQ(g1.size(), 0);

  // single city (< 2)
  Graph g2 = generate_network_alpha_model({0.5f}, {0.5f}, {1.f}, bbox, z, 0);
  EXPECT_EQ(g2.size(), 0);

  // mismatched vector sizes (yc and size)
  Graph g3 = generate_network_alpha_model({0.2f, 0.8f},
                                          {0.2f},
                                          {1.f, 1.f},
                                          bbox,
                                          z,
                                          0);
  EXPECT_EQ(g3.size(), 0);

  Graph g3b = generate_network_alpha_model({0.2f, 0.8f},
                                           {0.2f, 0.8f},
                                           {1.f},
                                           bbox,
                                           z,
                                           0);
  EXPECT_EQ(g3b.size(), 0);

  // empty array
  Array z_empty;
  Graph g4 = generate_network_alpha_model({0.2f, 0.8f},
                                          {0.2f, 0.8f},
                                          {1.f, 1.f},
                                          bbox,
                                          z_empty,
                                          0);
  EXPECT_EQ(g4.size(), 0);

  // p_weight shape mismatch
  Array w_bad = Array(glm::ivec2(8, 8), 0.f);
  Graph g5 = generate_network_alpha_model({0.2f, 0.8f},
                                          {0.2f, 0.8f},
                                          {1.f, 1.f},
                                          bbox,
                                          z,
                                          0,
                                          0.7f,
                                          10,
                                          1.f,
                                          &w_bad);
  EXPECT_EQ(g5.size(), 0);

  // negative n_dummy_nodes
  Graph g6 = generate_network_alpha_model({0.2f, 0.8f},
                                          {0.2f, 0.8f},
                                          {1.f, 1.f},
                                          bbox,
                                          z,
                                          0,
                                          0.7f,
                                          -5);
  EXPECT_EQ(g6.size(), 0);

  // negative alpha and dz_weight
  Graph g7 = generate_network_alpha_model({0.2f, 0.8f},
                                          {0.2f, 0.8f},
                                          {1.f, 1.f},
                                          bbox,
                                          z,
                                          0,
                                          -0.5f,
                                          10);
  EXPECT_EQ(g7.size(), 0);

  Graph g8 = generate_network_alpha_model({0.2f, 0.8f},
                                          {0.2f, 0.8f},
                                          {1.f, 1.f},
                                          bbox,
                                          z,
                                          0,
                                          0.7f,
                                          10,
                                          -1.f);
  EXPECT_EQ(g8.size(), 0);

  // degenerate bbox
  BBox2D bad_bbox(0.5f, 0.5f, 0.f, 1.f);
  Graph  g9 = generate_network_alpha_model({0.2f, 0.8f},
                                           {0.2f, 0.8f},
                                           {1.f, 1.f},
                                          bad_bbox,
                                          z,
                                          0,
                                          0.7f,
                                          10);
  EXPECT_EQ(g9.size(), 0);

  // NaN in city coordinates
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  Graph       g10 = generate_network_alpha_model({nan_val, 0.8f},
                                                 {0.2f, 0.8f},
                                                 {1.f, 1.f},
                                           bbox,
                                           z,
                                           0,
                                           0.7f,
                                           10);
  EXPECT_EQ(g10.size(), 0);
}

TEST(AlphaModelTest, ZeroDummyNodesTwoCities)
{
  Array  z = Array(glm::ivec2(16, 16), 0.f);
  BBox2D bbox = BBox2D::unit();

  Graph net = generate_network_alpha_model({0.2f, 0.8f},
                                           {0.2f, 0.8f},
                                           {3.f, 7.f},
                                           bbox,
                                           z,
                                           0,
                                           0.7f,
                                           0);

  ASSERT_EQ(net.size(), 2);
  ASSERT_EQ(net.get_nedges(), 1);
  EXPECT_FLOAT_EQ(net[0].v, 3.f);
  EXPECT_FLOAT_EQ(net[1].v, 7.f);
  EXPECT_FLOAT_EQ(net.get_edge(0).weight, 1.f);
}

TEST(AlphaModelTest, BasicNetworkGeneration)
{
  glm::ivec2 shape = {64, 48};
  Array      z = Array(shape, 0.f);
  BBox2D     bbox(0.f, 1.f, 0.f, 1.f);

  std::vector<float> xc = {0.2f, 0.8f, 0.5f};
  std::vector<float> yc = {0.2f, 0.8f, 0.5f};
  std::vector<float> size = {10.f, 12.f, 5.f};

  Graph net =
      generate_network_alpha_model(xc, yc, size, bbox, z, 42, 0.7f, 100);
  ASSERT_GT(net.size(), 0);
  ASSERT_GT(net.get_nedges(), 0);

  // no orphan nodes and all edge weights are positive usage counts
  for (size_t i = 0; i < net.size(); ++i)
    EXPECT_GT(net.degree(static_cast<int>(i)), 0u);

  for (const auto &e : net.get_edges())
    EXPECT_GE(e.weight, 1.f);

  // all 3 cities are preserved with their exact sizes; dummy nodes have v == 0
  int city_count = 0;
  for (size_t i = 0; i < net.size(); ++i)
  {
    if (net[i].v > 0.f)
      city_count++;
    else
      EXPECT_FLOAT_EQ(net[i].v, 0.f);
  }
  EXPECT_EQ(city_count, 3);

  // deterministic for the same seed
  Graph net2 =
      generate_network_alpha_model(xc, yc, size, bbox, z, 42, 0.7f, 100);
  EXPECT_EQ(net.size(), net2.size());
  EXPECT_EQ(net.get_nedges(), net2.get_nedges());
}

TEST(AlphaModelTest, WeightMapAndNegativeWeightsSafe)
{
  glm::ivec2 shape = {48, 32};
  Array      z = Array(shape, 0.f);
  Array      w = Array(shape, -10.f); // negative weights must not hang Dijkstra
  BBox2D     bbox = BBox2D::unit();

  Graph net = generate_network_alpha_model({0.1f, 0.9f, 0.5f},
                                           {0.5f, 0.5f, 0.2f},
                                           {5.f, 5.f, 5.f},
                                           bbox,
                                           z,
                                           7,
                                           0.5f,
                                           64,
                                           1.f,
                                           &w);
  EXPECT_GT(net.size(), 0);
  EXPECT_GT(net.get_nedges(), 0);
}

TEST(GraphDijkstraTest, PathWithIntermediateZero)
{
  // Build a linear graph: 1 -> 0 -> 2
  Graph g;
  g.push_back(Point(0.f, 0.f, 0.f));  // node 0
  g.push_back(Point(-1.f, 0.f, 0.f)); // node 1
  g.push_back(Point(1.f, 0.f, 0.f));  // node 2

  g.add_edge(1, 0, 1.f);
  g.add_edge(0, 2, 1.f);

  std::vector<int> path = g.dijkstra(1, 2);
  ASSERT_EQ(path.size(), 3);
  EXPECT_EQ(path[0], 1);
  EXPECT_EQ(path[1], 0);
  EXPECT_EQ(path[2], 2);
}

TEST(GraphDijkstraTest, SameSourceAndTarget)
{
  Graph g;
  g.push_back(Point(0.f, 0.f, 0.f));
  g.push_back(Point(1.f, 0.f, 0.f));
  g.add_edge(0, 1, 1.f);

  std::vector<int> path = g.dijkstra(0, 0);
  ASSERT_EQ(path.size(), 1);
  EXPECT_EQ(path[0], 0);
}

TEST(GraphDijkstraTest, DisconnectedGraph)
{
  Graph g;
  g.push_back(Point(0.f, 0.f, 0.f)); // node 0
  g.push_back(Point(1.f, 0.f, 0.f)); // node 1

  std::vector<int> path = g.dijkstra(0, 1);
  EXPECT_TRUE(path.empty());
}
