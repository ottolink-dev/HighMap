#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

#include <glm/glm.hpp>

#include "highmap/array.hpp"
#include "highmap/geometry/cloud.hpp"
#include "highmap/world/flora.hpp"

#include <gtest/gtest.h>

using namespace hmap;

// --- Helper Functions

static constexpr float eps = 1e-5f;

static bool float_eq(float a, float b, float tol = eps)
{
  return std::abs(a - b) < tol;
}

// --- Tree Unit Tests

TEST(TreeTest, DefaultConstructor)
{
  Tree tree;
  EXPECT_TRUE(float_eq(tree.position.x, 0.f));
  EXPECT_TRUE(float_eq(tree.position.y, 0.f));
  EXPECT_TRUE(float_eq(tree.position.z, 0.f));
  EXPECT_EQ(tree.class_id, 0u);
  EXPECT_TRUE(float_eq(tree.radius, HMAP_DEFAULT_TREE_RADIUS));
}

TEST(TreeTest, ParameterizedConstructors)
{
  // 3D vector constructor
  Tree t1(glm::vec3(1.f, 2.f, 3.f), 2u, 4.5f);
  EXPECT_TRUE(float_eq(t1.position.x, 1.f));
  EXPECT_TRUE(float_eq(t1.position.y, 2.f));
  EXPECT_TRUE(float_eq(t1.position.z, 3.f));
  EXPECT_EQ(t1.class_id, 2u);
  EXPECT_TRUE(float_eq(t1.radius, 4.5f));

  // 2D vector constructor
  Tree t2(glm::vec2(5.f, 6.f), 1u, 2.0f);
  EXPECT_TRUE(float_eq(t2.position.x, 5.f));
  EXPECT_TRUE(float_eq(t2.position.y, 6.f));
  EXPECT_TRUE(float_eq(t2.position.z, 0.f));
  EXPECT_EQ(t2.class_id, 1u);

  // Component constructor
  Tree t3(7.f, 8.f, 9.f, 3u, 1.5f);
  EXPECT_TRUE(float_eq(t3.position.x, 7.f));
  EXPECT_TRUE(float_eq(t3.position.y, 8.f));
  EXPECT_TRUE(float_eq(t3.position.z, 9.f));
  EXPECT_EQ(t3.class_id, 3u);
}

TEST(TreeTest, ConversionsAndOperators)
{
  Tree t(1.f, 2.f, 3.f, 1u, 2.5f);

  Point p = t.to_point();
  EXPECT_TRUE(float_eq(p.x, 1.f));
  EXPECT_TRUE(float_eq(p.y, 2.f));
  EXPECT_TRUE(float_eq(p.v, 2.5f));

  glm::vec2 v2 = t.to_vec2();
  EXPECT_TRUE(float_eq(v2.x, 1.f));
  EXPECT_TRUE(float_eq(v2.y, 2.f));

  glm::vec3 v3 = t.to_vec3();
  EXPECT_TRUE(float_eq(v3.x, 1.f));
  EXPECT_TRUE(float_eq(v3.y, 2.f));
  EXPECT_TRUE(float_eq(v3.z, 3.f));

  std::string s = t.to_string();
  EXPECT_FALSE(s.empty());
  EXPECT_NE(s.find("pos="), std::string::npos);
  EXPECT_NE(s.find("class_id=1"), std::string::npos);

  Tree same(1.f, 2.f, 3.f, 1u, 2.5f);
  Tree diff(1.f, 2.f, 3.f, 2u, 2.5f);

  EXPECT_TRUE(t == same);
  EXPECT_FALSE(t == diff);
  EXPECT_TRUE(t != diff);
}

TEST(ForestTest, ToString)
{
  Forest forest;
  forest.push_back(Tree(1.f, 2.f, 0.f, 0u, 0.005f));
  forest.push_back(Tree(3.f, 4.f, 0.f, 1u, 0.003f));
  forest.push_back(Tree(5.f, 6.f, 0.f, 0u, 0.005f));

  std::string str = forest.to_string();
  EXPECT_FALSE(str.empty());
  EXPECT_NE(str.find("Forest Infos"), std::string::npos);
  EXPECT_NE(str.find("total trees : 3"), std::string::npos);
  EXPECT_NE(str.find("species count : 2"), std::string::npos);
  EXPECT_NE(str.find("species 0: 2 trees"), std::string::npos);
  EXPECT_NE(str.find("species 1: 1 trees"), std::string::npos);
}

// --- Forest Unit Tests

TEST(ForestTest, DefaultConstructorEmpty)
{
  Forest forest;
  EXPECT_EQ(forest.size(), 0u);
  EXPECT_TRUE(forest.empty());
}

TEST(ForestTest, ContainerOperations)
{
  Forest forest;
  forest.push_back(Tree(1.f, 2.f, 0.f, 1u, 3.f));
  forest.emplace_back(4.f, 5.f, 0.f, 2u, 4.f);

  EXPECT_EQ(forest.size(), 2u);
  EXPECT_FALSE(forest.empty());

  EXPECT_TRUE(float_eq(forest[0].position.x, 1.f));
  EXPECT_TRUE(float_eq(forest.at(1).position.x, 4.f));
  EXPECT_TRUE(float_eq(forest.front().position.y, 2.f));
  EXPECT_TRUE(float_eq(forest.back().position.y, 5.f));

  EXPECT_THROW(forest.at(10), std::out_of_range);

  forest.clear();
  EXPECT_EQ(forest.size(), 0u);
  EXPECT_TRUE(forest.empty());
}

TEST(ForestTest, FromAndToCloud)
{
  Cloud cloud;
  cloud.push_back(Point(10.f, 20.f, 3.5f));
  cloud.push_back(Point(30.f, 40.f, 0.0f));

  Forest forest(cloud, 4u, 2.0f);
  ASSERT_EQ(forest.size(), 2u);

  EXPECT_TRUE(float_eq(forest[0].position.x, 10.f));
  EXPECT_TRUE(float_eq(forest[0].position.y, 20.f));
  EXPECT_TRUE(float_eq(forest[0].radius, 3.5f));
  EXPECT_EQ(forest[0].class_id, 4u);

  // second point had v = 0.0, so it gets default_radius 2.0
  EXPECT_TRUE(float_eq(forest[1].position.x, 30.f));
  EXPECT_TRUE(float_eq(forest[1].position.y, 40.f));
  EXPECT_TRUE(float_eq(forest[1].radius, 2.0f));
  EXPECT_EQ(forest[1].class_id, 4u);

  Cloud exported = forest.to_cloud();
  ASSERT_EQ(exported.size(), 2u);
  EXPECT_TRUE(float_eq(exported[0].x, 10.f));
  EXPECT_TRUE(float_eq(exported[0].y, 20.f));
  EXPECT_TRUE(float_eq(exported[0].v, 3.5f));
}

TEST(ForestTest, FilterByClassAndClassIds)
{
  Forest forest;
  forest.push_back(Tree(1.f, 1.f, 0.f, 1u, 2.f));
  forest.push_back(Tree(2.f, 2.f, 0.f, 2u, 3.f));
  forest.push_back(Tree(3.f, 3.f, 0.f, 1u, 2.f));
  forest.push_back(Tree(4.f, 4.f, 0.f, 3u, 1.f));

  auto class_ids = forest.get_class_ids();
  ASSERT_EQ(class_ids.size(), 3u);
  EXPECT_EQ(class_ids[0], 1u);
  EXPECT_EQ(class_ids[1], 2u);
  EXPECT_EQ(class_ids[2], 3u);

  Forest sp1 = forest.filter_by_class(1u);
  EXPECT_EQ(sp1.size(), 2u);
  EXPECT_EQ(sp1[0].class_id, 1u);
  EXPECT_EQ(sp1[1].class_id, 1u);

  Forest sp99 = forest.filter_by_class(99u);
  EXPECT_EQ(sp99.size(), 0u);
}

TEST(ForestTest, GetBbox)
{
  Forest    empty_forest;
  glm::vec4 bbox_empty = empty_forest.get_bbox().to_vec4();
  EXPECT_TRUE(float_eq(bbox_empty.x, 0.f));
  EXPECT_TRUE(float_eq(bbox_empty.y, 1.f));

  Forest forest;
  forest.push_back(Tree(10.f, 20.f, 0.f));
  forest.push_back(Tree(50.f, 5.f, 0.f));
  forest.push_back(Tree(30.f, 60.f, 0.f));

  glm::vec4 bbox = forest.get_bbox().to_vec4();
  EXPECT_TRUE(float_eq(bbox.x, 10.f));
  EXPECT_TRUE(float_eq(bbox.y, 50.f));
  EXPECT_TRUE(float_eq(bbox.z, 5.f));
  EXPECT_TRUE(float_eq(bbox.w, 60.f));
}

TEST(ForestTest, SetElevationFromTerrain)
{
  // 3x3 grid with linear slope along x
  Array elevation(glm::ivec2(3, 3), 0.f);
  for (int j = 0; j < 3; ++j)
  {
    for (int i = 0; i < 3; ++i)
    {
      elevation(i, j) = static_cast<float>(i) * 100.f; // 0, 100, 200
    }
  }

  glm::vec4 bbox = {0.f, 10.f, 0.f, 10.f};

  Forest forest;
  forest.push_back(Tree(0.f, 5.f, 0.f)); // at x = 0 -> elevation = 0
  forest.push_back(
      Tree(5.f, 5.f, 0.f)); // at x = 5 (midpoint) -> elevation = 100
  forest.push_back(Tree(10.f, 5.f, 0.f)); // at x = 10 -> elevation = 200

  forest.set_elevation_from_terrain(elevation, bbox);

  EXPECT_TRUE(float_eq(forest[0].position.z, 0.f));
  EXPECT_TRUE(float_eq(forest[1].position.z, 100.f));
  EXPECT_TRUE(float_eq(forest[2].position.z, 200.f));
}

TEST(ForestTest, ToCsv)
{
  Forest forest;
  forest.push_back(Tree(1.5f, 2.5f, 3.5f, 1u, 4.5f));
  forest.push_back(Tree(6.0f, 7.0f, 8.0f, 2u, 0.5f));

  std::string csv_path = "test_forest_output.csv";
  forest.to_csv(csv_path);

  std::ifstream f(csv_path);
  ASSERT_TRUE(f.is_open());

  std::string line1, line2;
  std::getline(f, line1);
  std::getline(f, line2);
  f.close();

  EXPECT_FALSE(line1.empty());
  EXPECT_FALSE(line2.empty());
  EXPECT_NE(line1.find("1.5"), std::string::npos);
  EXPECT_NE(line1.find("2.5"), std::string::npos);
  EXPECT_NE(line2.find("6.0"), std::string::npos);

  std::filesystem::remove(csv_path);
}

TEST(ForestTest, PruneDensity)
{
  Forest forest;
  for (int i = 0; i < 100; ++i)
    forest.push_back(Tree(0.5f, 0.5f, 0.f, 0u, 1.0f));

  // ratio 0.0 -> all pruned
  Array mask(glm::ivec2(10, 10), 0.5f);
  forest.prune_density(mask, 0.0f, 42);
  EXPECT_EQ(forest.size(), 0u);
  EXPECT_TRUE(forest.empty());

  // ratio 1.0 -> all kept
  for (int i = 0; i < 100; ++i)
    forest.push_back(Tree(0.5f, 0.5f, 0.f, 0u, 1.0f));

  forest.prune_density(mask, 1.0f, 42);
  EXPECT_EQ(forest.size(), 100u);

  // ratio 0.5 -> ~50% kept with density modulation
  forest.prune_density(mask, 0.5f, 42);
  EXPECT_GT(forest.size(), 35u);
  EXPECT_LT(forest.size(), 65u);
}

TEST(ForestTest, ToPng)
{
  Forest forest;
  forest.push_back(Tree(0.2f, 0.3f, 0.f, 0u, 0.05f));
  forest.push_back(Tree(0.7f, 0.8f, 0.f, 1u, 0.08f));
  forest.push_back(Tree(0.5f, 0.5f, 0.f, 2u, 0.03f));

  // without background
  std::string png_no_bg = "test_forest_no_bg.png";
  forest.to_png(png_no_bg, {256, 256});

  std::ifstream f1(png_no_bg, std::ios::binary);
  EXPECT_TRUE(f1.is_open());
  f1.close();

  // with background array
  Array       bg(glm::ivec2(128, 128), 0.5f);
  std::string png_with_bg = "test_forest_with_bg.png";
  forest.to_png(png_with_bg, {256, 256}, bg);

  std::ifstream f2(png_with_bg, std::ios::binary);
  EXPECT_TRUE(f2.is_open());
  f2.close();

  std::filesystem::remove(png_no_bg);
  std::filesystem::remove(png_with_bg);
}

TEST(ForestTest, ShuffleClasses)
{
  Forest forest;
  // Create a line of alternating classes: 0 and 1
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 1.0f));
  forest.push_back(Tree(0.1f, 0.0f, 0.0f, 1u, 2.0f));
  forest.push_back(Tree(0.2f, 0.0f, 0.0f, 0u, 1.0f));
  forest.push_back(Tree(0.3f, 0.0f, 0.0f, 1u, 2.0f));

  // Shuffling classes
  forest.shuffle_classes(1.0f, 2, 42);

  // Total class counts should remain invariant
  auto sp0 = forest.filter_by_class(0u);
  auto sp1 = forest.filter_by_class(1u);
  EXPECT_EQ(sp0.size(), 2u);
  EXPECT_EQ(sp1.size(), 2u);

  // Homogeneous forest test: all same class -> should do nothing without
  // looping
  Forest mono_forest;
  mono_forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 1.0f));
  mono_forest.push_back(Tree(0.1f, 0.0f, 0.0f, 0u, 1.0f));
  mono_forest.push_back(Tree(0.2f, 0.0f, 0.0f, 0u, 1.0f));

  mono_forest.shuffle_classes(1.0f, 2, 42);
  EXPECT_EQ(mono_forest[0].class_id, 0u);
  EXPECT_EQ(mono_forest[1].class_id, 0u);
  EXPECT_EQ(mono_forest[2].class_id, 0u);
}

TEST(ForestTest, PruneUnviable)
{
  Forest forest;
  // Two trees very close (dist = 0.05), one tree far (dist = 5.0)
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.5f));
  forest.push_back(Tree(0.05f, 0.0f, 0.0f, 0u, 0.5f));
  forest.push_back(Tree(5.0f, 0.0f, 0.0f, 0u, 0.5f));

  // Species 0: alpha = 0.5, r_min = 0.1
  // For the two close trees: alpha * d_nn = 0.5 * 0.05 = 0.025 < 0.1 -> pruned
  // For the distant tree: d_nn = 4.95, alpha * d_nn = 2.475 >= 0.1 -> retained
  std::vector<Species> species = {
      Species(0u, 0.5f, 1.0f, 0.1f, 1.0f, 0.5f),
  };

  forest.prune_unviable(species, false);
  ASSERT_EQ(forest.size(), 1u);
  EXPECT_TRUE(float_eq(forest[0].position.x, 5.0f));
}

TEST(ForestSeedingTest, SeedForestClustersWithRejection)
{
  Array density(glm::ivec2(64, 64), 1.0f);
  Array exclusion(glm::ivec2(64, 64), 0.0f);

  ForestSeedingOptions options;
  options.seed = 1234;
  options.species = {Species(0, 0.001f, 1.0f), Species(1, 0.001f, 1.0f)};

  size_t tree_count = 200;

  Forest f = seed_forest_clusters(2,
                                  tree_count,
                                  density,
                                  exclusion,
                                  0.05f,
                                  16,
                                  options);

  EXPECT_EQ(f.size(), tree_count);
}

// --- Audit Regression Tests

TEST(SpeciesTest, ConstructorSanitizesInvalidValues)
{
  const Species inverted(7u, 1.0f, -2.0f, 0.8f, 0.4f, 0.5f);
  EXPECT_FLOAT_EQ(inverted.weight, 0.0f);
  EXPECT_FLOAT_EQ(inverted.radius_min, 0.8f);
  EXPECT_FLOAT_EQ(inverted.radius_max, 0.8f);

  const Species negative(8u, -3.0f, 1.0f, -1.0f, -1.0f, 0.4f);
  EXPECT_FLOAT_EQ(negative.radius, 0.0f);
  EXPECT_FLOAT_EQ(negative.radius_min, 0.0f);
  EXPECT_FLOAT_EQ(negative.radius_max, 0.0f);
}

TEST(InteractionMatrixTest, RandomHandlesNegativeOffset)
{
  const InteractionMatrix mat = InteractionMatrix::random(3, 42, -0.25f, true);
  ASSERT_EQ(mat.size, 3u);

  for (size_t i = 0; i < 3; ++i)
  {
    for (size_t j = 0; j < 3; ++j)
    {
      EXPECT_GE(mat.get(i, j), 0.75f);
      EXPECT_LE(mat.get(i, j), 1.25f);
    }
  }
}

TEST(ForestGrowthTest, ScaleSamplerOwnsTemporaryBbox)
{
  Array scale(glm::ivec2(4, 4), 0.0f);
  for (int j = 0; j < 4; ++j)
  {
    for (int i = 0; i < 4; ++i)
    {
      scale(i, j) = static_cast<float>(i) / 3.0f;
    }
  }

  // construct with a temporary BBox2D to verify value storage
  ForestScaleSampler sampler(scale, 1.0f, BBox2D(10.0f, 20.0f, 30.0f, 40.0f));

  EXPECT_TRUE(float_eq(sampler.sample(10.0f, 35.0f), 0.0f, 1e-4f));
  EXPECT_TRUE(float_eq(sampler.sample(20.0f, 35.0f), 1.0f, 1e-4f));
  EXPECT_TRUE(float_eq(sampler.sample(15.0f, 35.0f), 0.5f, 1e-4f));
}

TEST(ForestGrowthTest, SoftCoreRepelsBeyondOneMaxRadius)
{
  // trees sit in old cell_size = max_r cells (0, 0) and (3, 0) at dist = 2.01
  Forest forest;
  forest.push_back(Tree(0.995f, 0.5f, 0.0f, 0u, 0.2f));
  forest.push_back(Tree(3.005f, 0.5f, 0.0f, 0u, 0.2f));

  const std::vector<Species> species = {
      Species(0u, 0.2f, 1.0f, 0.1f, 0.5f, 0.4f)};
  const InteractionMatrix dist = InteractionMatrix::uniform(1, 1.0f);
  const InteractionMatrix strength = InteractionMatrix::uniform(1, 1.0f);
  const BBox2D            bbox(0.0f, 10.0f, 0.0f, 10.0f);

  size_t thinned_count = 0;

  for (uint32_t seed = 0; seed < 600; ++seed)
  {
    const Forest out = grow_forest_soft_core(forest,
                                             species,
                                             dist,
                                             strength,
                                             0,
                                             {},
                                             1.0f,
                                             seed,
                                             bbox);
    if (out.size() < 2u) thinned_count++;
  }

  EXPECT_GT(thinned_count, 0u);
}

TEST(ForestGrowthTest, VoronoiCollinearDoesNotThrow)
{
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.5f));
  forest.push_back(Tree(1.0f, 0.0f, 0.0f, 0u, 0.5f));
  forest.push_back(Tree(2.0f, 0.0f, 0.0f, 0u, 0.5f));

  const std::vector<Species> species = {
      Species(0u, 0.2f, 1.0f, 0.1f, 0.3f, 0.4f)};

  Forest out;
  EXPECT_NO_THROW(out = grow_forest_competition_voronoi(forest, species));
  ASSERT_EQ(out.size(), 3u);

  for (const auto &tree : out)
  {
    EXPECT_TRUE(float_eq(tree.radius, 0.3f));
  }
}

TEST(ForestGrowthTest, VoronoiPreservesViableCloseNeighbors)
{
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(10.0f, 0.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(0.0f, 10.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(10.0f, 10.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(5.0f, 5.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(5.3f, 5.0f, 0.0f, 0u, 0.1f));

  // NN heuristic gives 0.2 * 0.3 = 0.06 < 0.1, whereas Voronoi areas are large
  const std::vector<Species> species = {
      Species(0u, 0.1f, 1.0f, 0.1f, 0.14f, 0.2f)};

  const Forest out = grow_forest_competition_voronoi(forest,
                                                     species,
                                                     {},
                                                     {},
                                                     1.0f,
                                                     true);
  EXPECT_EQ(out.size(), 6u);
}

TEST(ForestGrowthTest, IterativeZeroIterationsConsistent)
{
  const std::vector<Species> species = {
      Species(0u, 0.5f, 1.0f, 0.2f, 0.8f, 0.4f)};

  Forest single;
  single.push_back(Tree(1.0f, 1.0f, 0.0f, 0u, 2.5f));
  const Forest out_single = grow_forest_iterative(single, species, 0, 0.2f);
  ASSERT_EQ(out_single.size(), 1u);
  EXPECT_TRUE(float_eq(out_single[0].radius, 2.5f));

  Forest pair;
  pair.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 2.5f));
  pair.push_back(Tree(0.01f, 0.0f, 0.0f, 0u, 2.5f));
  const Forest out_pair = grow_forest_iterative(pair, species, 0, 0.2f);
  ASSERT_EQ(out_pair.size(), 2u);
  EXPECT_TRUE(float_eq(out_pair[0].radius, 2.5f));
  EXPECT_TRUE(float_eq(out_pair[1].radius, 2.5f));
}

TEST(ForestGrowthTest, NonContiguousSpeciesIds)
{
  const std::vector<Species> species = {
      Species(10u, 0.5f, 1.0f, 0.9f, 1.5f, 0.5f),
      Species(20u, 0.5f, 1.0f, 0.8f, 1.5f, 0.5f),
  };

  // prune_unviable must not fall back to species[0] for unknown class_id 0
  // (species[0] has radius_min=0.9 which would prune trees at dist=0.5, while
  // unknown Species(0u, 0.02f) has radius_min=0.01 and survives)
  Forest prune_forest;
  prune_forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.02f));
  prune_forest.push_back(Tree(0.5f, 0.0f, 0.0f, 0u, 0.02f));
  prune_forest.push_back(Tree(10.0f, 0.0f, 0.0f, 20u, 0.5f));
  prune_forest.prune_unviable(species, false);
  ASSERT_EQ(prune_forest.size(), 3u);
  EXPECT_EQ(prune_forest[0].class_id, 0u);
  EXPECT_EQ(prune_forest[1].class_id, 0u);
  EXPECT_EQ(prune_forest[2].class_id, 20u);

  // grow_forest_competition_nn uses matrix index instead of raw class_id
  InteractionMatrix comp(2, 0.5f);
  comp.set(0, 1, 1.2f);
  Forest nn_forest;
  nn_forest.push_back(Tree(0.0f, 0.0f, 0.0f, 10u, 0.5f));
  nn_forest.push_back(Tree(1.0f, 0.0f, 0.0f, 20u, 0.5f));
  const Forest nn_out = grow_forest_competition_nn(nn_forest,
                                                   species,
                                                   comp,
                                                   {},
                                                   1.0f,
                                                   false);
  ASSERT_EQ(nn_out.size(), 2u);
  EXPECT_TRUE(float_eq(nn_out[0].radius, 1.2f));

  // grow_forest_soft_core uses matrix index instead of raw class_id
  Forest sc_input;
  sc_input.push_back(Tree(0.5f, 0.5f, 0.0f, 10u, 0.5f));
  sc_input.push_back(Tree(0.5f, 0.5f, 0.0f, 20u, 0.5f));
  const InteractionMatrix rep_dist = InteractionMatrix::uniform(2, 10.0f);
  const InteractionMatrix rep_str = InteractionMatrix::uniform(2, 1.0f);
  const Forest            sc_out = grow_forest_soft_core(sc_input,
                                              species,
                                              rep_dist,
                                              rep_str,
                                              0,
                                              {},
                                              1.0f,
                                              42,
                                              BBox2D(0.0f, 2.0f, 0.0f, 2.0f));
  EXPECT_EQ(sc_out.size(), 1u);

  // seed_forest_clusters preserves custom Species::id values
  Array                density(glm::ivec2(32, 32), 1.0f);
  ForestSeedingOptions opts;
  opts.seed = 7;
  opts.species = species;
  const Forest seeded = seed_forest_clusters(2, 20, density, {}, 0.05f, 4, opts);
  ASSERT_EQ(seeded.size(), 20u);

  for (const auto &tree : seeded)
  {
    EXPECT_TRUE(tree.class_id == 10u || tree.class_id == 20u);
  }
}

TEST(ForestSeedingTest, NegativeDensityAndZeroWeightSpecies)
{
  Array density(glm::ivec2(16, 16), -1.0f);
  density(8, 8) = 1.0f;

  // negative cells must not cancel positive density or wrap tree quotas
  ForestSeedingOptions opts;
  opts.seed = 11;
  opts.species = {
      Species(0u, 0.1f, 0.0f),
      Species(1u, 0.1f, 1.0f),
      Species(2u, 0.1f, 1.0f),
  };

  const Forest clustered = seed_forest_clusters(3,
                                                11,
                                                density,
                                                {},
                                                0.05f,
                                                4,
                                                opts);
  ASSERT_EQ(clustered.size(), 11u);
  EXPECT_EQ(clustered.filter_by_class(0u).size(), 0u);

  const Forest kmeans = seed_forest_kmeans(3, 12, density, {}, 0.0f, 3, opts);
  EXPECT_EQ(kmeans.size(), 12u);
}
