#include <cmath>
#include <vector>

#include <glm/glm.hpp>

#include "highmap/array.hpp"
#include "highmap/virtual_array/virtual_array.hpp"
#include "highmap/world/flora.hpp"

#include <gtest/gtest.h>

using namespace hmap;

// --- Helper Functions

static constexpr float eps = 1e-4f;

static bool float_eq(float a, float b, float tol = eps)
{
  return std::abs(a - b) < tol;
}

// --- InteractionMatrix Tests

TEST(InteractionMatrixTest, BasicOperations)
{
  InteractionMatrix mat(3, 1.5f);
  EXPECT_EQ(mat.size, 3u);
  EXPECT_TRUE(float_eq(mat.get(0, 0), 1.5f));
  EXPECT_TRUE(float_eq(mat.get(1, 2), 1.5f));

  mat.set(0, 1, 3.0f);
  EXPECT_TRUE(float_eq(mat.get(0, 1), 3.0f));
  EXPECT_TRUE(float_eq(mat.get(1, 0), 1.5f));

  mat.set_symmetric(1, 2, 4.2f);
  EXPECT_TRUE(float_eq(mat.get(1, 2), 4.2f));
  EXPECT_TRUE(float_eq(mat.get(2, 1), 4.2f));

  mat.fill(0.5f);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      EXPECT_TRUE(float_eq(mat.get(i, j), 0.5f));
}

TEST(InteractionMatrixTest, FactoryMethods)
{
  std::vector<float> diag = {1.0f, 2.0f, 3.0f};
  InteractionMatrix  mat = InteractionMatrix::diagonal(diag, 0.1f);

  EXPECT_EQ(mat.size, 3u);
  EXPECT_TRUE(float_eq(mat.get(0, 0), 1.0f));
  EXPECT_TRUE(float_eq(mat.get(1, 1), 2.0f));
  EXPECT_TRUE(float_eq(mat.get(2, 2), 3.0f));
  EXPECT_TRUE(float_eq(mat.get(0, 1), 0.1f));
  EXPECT_TRUE(float_eq(mat.get(2, 0), 0.1f));

  InteractionMatrix uni = InteractionMatrix::uniform(4, 2.5f);
  EXPECT_EQ(uni.size, 4u);
  EXPECT_TRUE(float_eq(uni.get(3, 3), 2.5f));

  // random matrix with variation around 1.0
  float             offset = 0.2f;
  InteractionMatrix rnd = InteractionMatrix::random(3, 42, offset, true);
  EXPECT_EQ(rnd.size, 3u);
  for (size_t i = 0; i < 3; ++i)
  {
    for (size_t j = 0; j < 3; ++j)
    {
      float val = rnd.get(i, j);
      EXPECT_GE(val, 1.0f - offset);
      EXPECT_LE(val, 1.0f + offset);
      EXPECT_TRUE(float_eq(rnd.get(i, j), rnd.get(j, i))); // symmetric
    }
  }

  // from_radii
  std::vector<float> radii = {1.0f, 2.0f, 0.5f};
  InteractionMatrix  from_r = InteractionMatrix::from_radii(radii, 2.0f);
  EXPECT_EQ(from_r.size, 3u);
  EXPECT_TRUE(float_eq(from_r.get(0, 0), 4.0f)); // 2.0 * (1.0 + 1.0)
  EXPECT_TRUE(float_eq(from_r.get(0, 1), 6.0f)); // 2.0 * (1.0 + 2.0)
  EXPECT_TRUE(float_eq(from_r.get(1, 2), 5.0f)); // 2.0 * (2.0 + 0.5)

  // from_species
  std::vector<Species> spec_list = {Species(0, 1.0f), Species(1, 2.0f)};
  InteractionMatrix from_sp = InteractionMatrix::from_species(spec_list, 1.0f);
  EXPECT_EQ(from_sp.size, 2u);
  EXPECT_TRUE(float_eq(from_sp.get(0, 0), 2.0f));
  EXPECT_TRUE(float_eq(from_sp.get(0, 1), 3.0f));
}

// --- Species Class Tests

TEST(SpeciesTest, DefaultAndCustomConstructors)
{
  Species s0;
  EXPECT_EQ(s0.id, 0u);
  EXPECT_TRUE(float_eq(s0.radius, HMAP_DEFAULT_TREE_RADIUS));
  EXPECT_TRUE(float_eq(s0.weight, 1.0f));
  EXPECT_TRUE(float_eq(s0.radius_min, 0.5f * HMAP_DEFAULT_TREE_RADIUS));
  EXPECT_TRUE(float_eq(s0.radius_max, 1.5f * HMAP_DEFAULT_TREE_RADIUS));
  EXPECT_TRUE(float_eq(s0.competition_factor, 0.4f));

  Species s1(2u, 0.01f, 2.5f, 0.005f, 0.02f, 0.35f, "Oak");
  EXPECT_EQ(s1.id, 2u);
  EXPECT_EQ(s1.name, "Oak");
  EXPECT_TRUE(float_eq(s1.radius, 0.01f));
  EXPECT_TRUE(float_eq(s1.weight, 2.5f));
  EXPECT_TRUE(float_eq(s1.radius_min, 0.005f));
  EXPECT_TRUE(float_eq(s1.radius_max, 0.02f));
  EXPECT_TRUE(float_eq(s1.competition_factor, 0.35f));

  // auto default radius_min / radius_max when negative
  Species s2(1u, 0.02f, 1.0f, -1.0f, -1.0f);
  EXPECT_TRUE(float_eq(s2.radius_min, 0.01f));
  EXPECT_TRUE(float_eq(s2.radius_max, 0.03f));
}

// --- Forest Seeding Tests

TEST(ForestSeedingTest, EmptyAndInvalidInputs)
{
  Array density(glm::ivec2(16, 16), 1.0f);
  Array exclusion(glm::ivec2(16, 16), 0.0f);
  Array empty_array;

  // 0 species
  Forest f1 = seed_forest_clusters(0, 50, density, exclusion);
  EXPECT_EQ(f1.size(), 0u);

  // 0 trees
  Forest f2 = seed_forest_clusters(2, 0, density, exclusion);
  EXPECT_EQ(f2.size(), 0u);

  // empty density
  Forest f3 = seed_forest_clusters(2, 50, empty_array, exclusion);
  EXPECT_EQ(f3.size(), 0u);

  // kmeans seeding 0 species
  Forest f4 = seed_forest_kmeans(0, 50, density, exclusion);
  EXPECT_EQ(f4.size(), 0u);

  // kmeans seeding 0 trees
  Forest f5 = seed_forest_kmeans(2, 0, density, exclusion);
  EXPECT_EQ(f5.size(), 0u);

  // kmeans seeding empty density
  Forest f6 = seed_forest_kmeans(2, 50, empty_array, exclusion);
  EXPECT_EQ(f6.size(), 0u);

  // shape mismatch between density and exclusion
  Array  mismatched_exclusion(glm::ivec2(8, 8), 0.0f);
  Forest f7 = seed_forest_clusters(2, 50, density, mismatched_exclusion);
  EXPECT_EQ(f7.size(), 0u);

  Forest f8 = seed_forest_kmeans(2, 50, density, mismatched_exclusion);
  EXPECT_EQ(f8.size(), 0u);
}

TEST(ForestSeedingTest, BasicClusterSeeding)
{
  Array density(glm::ivec2(32, 32), 1.0f);
  Array exclusion(glm::ivec2(32, 32), 0.0f);

  ForestSeedingOptions options;
  options.seed = 42;
  options.bbox = BBox2D({0.0f, 100.0f, 0.0f, 100.0f});

  size_t species_count = 3;
  size_t tree_count = 60;

  Forest forest = seed_forest_clusters(species_count,
                                       tree_count,
                                       density,
                                       exclusion,
                                       0.05f,
                                       16,
                                       options);
  EXPECT_GT(forest.size(), 0u);
  EXPECT_LE(forest.size(), tree_count);

  for (const auto &tree : forest)
  {
    EXPECT_GE(tree.position.x, 0.0f);
    EXPECT_LE(tree.position.x, 100.0f);
    EXPECT_GE(tree.position.y, 0.0f);
    EXPECT_LE(tree.position.y, 100.0f);
    EXPECT_LT(tree.class_id, species_count);
  }

  auto class_ids = forest.get_class_ids();
  EXPECT_GT(class_ids.size(), 0u);
}

TEST(ForestSeedingTest, BasicKMeansSeeding)
{
  Array density(glm::ivec2(32, 32), 1.0f);
  Array exclusion(glm::ivec2(32, 32), 0.0f);

  ForestSeedingOptions options;
  options.seed = 42;
  options.bbox = BBox2D({0.0f, 100.0f, 0.0f, 100.0f});
  options.species = {Species(0, 0.5f), Species(1, 1.0f), Species(2, 1.5f)};

  size_t species_count = 3;
  size_t tree_count = 100;

  Forest forest = seed_forest_kmeans(species_count,
                                     tree_count,
                                     density,
                                     exclusion,
                                     0.0f,
                                     4,
                                     options);
  EXPECT_EQ(forest.size(), tree_count);

  for (const auto &tree : forest)
  {
    EXPECT_GE(tree.position.x, 0.0f);
    EXPECT_LE(tree.position.x, 100.0f);
    EXPECT_GE(tree.position.y, 0.0f);
    EXPECT_LE(tree.position.y, 100.0f);
    EXPECT_LT(tree.class_id, species_count);
    EXPECT_FLOAT_EQ(tree.radius, options.species[tree.class_id].radius);
  }

  auto class_ids = forest.get_class_ids();
  EXPECT_EQ(class_ids.size(), species_count);

  // test with cluster_randomness > 0
  Forest forest_rand = seed_forest_kmeans(species_count,
                                          tree_count,
                                          density,
                                          exclusion,
                                          0.5f,
                                          4,
                                          options);
  EXPECT_EQ(forest_rand.size(), tree_count);
  EXPECT_EQ(forest_rand.get_class_ids().size(), species_count);

  Forest f0 = seed_forest_kmeans(3, 500, density, exclusion, 0.0f, 4, options);
  Forest f1 = seed_forest_kmeans(3, 500, density, exclusion, 0.5f, 4, options);
  Forest f2 = seed_forest_kmeans(3, 500, density, exclusion, 1.0f, 4, options);

  // test with empty species definitions
  ForestSeedingOptions options_empty_species = options;
  options_empty_species.species = {};
  Forest forest_empty_r = seed_forest_kmeans(species_count,
                                             tree_count,
                                             density,
                                             exclusion,
                                             0.2f,
                                             4,
                                             options_empty_species);
  EXPECT_EQ(forest_empty_r.size(), tree_count);
  for (const auto &tree : forest_empty_r)
  {
    EXPECT_FALSE(std::isnan(tree.position.x));
    EXPECT_FALSE(std::isnan(tree.position.y));
    EXPECT_FALSE(std::isnan(tree.position.z));
    EXPECT_FALSE(std::isnan(tree.radius));
    EXPECT_FLOAT_EQ(tree.radius, 1e-3f);
  }

  // test with custom k_neighbors
  Forest forest_k8 = seed_forest_kmeans(species_count,
                                        tree_count,
                                        density,
                                        exclusion,
                                        0.0f,
                                        8,
                                        options);
  EXPECT_EQ(forest_k8.size(), tree_count);
  EXPECT_EQ(forest_k8.get_class_ids().size(), species_count);
}

TEST(ForestSeedingTest, DensityAdherence)
{
  // Density only on right half (x in [0.5, 1.0])
  Array density(glm::ivec2(32, 32), 0.0f);
  for (int j = 0; j < 32; ++j)
    for (int i = 16; i < 32; ++i)
      density(i, j) = 1.0f;

  Array exclusion(glm::ivec2(32, 32), 0.0f);

  ForestSeedingOptions options;
  options.seed = 123;
  options.bbox = BBox2D::unit();

  Forest forest =
      seed_forest_clusters(2, 40, density, exclusion, 0.03f, 8, options);
  EXPECT_GT(forest.size(), 0u);

  // Most cluster centers and offspring should be on the right half (allowing
  // small cluster spread around 0.5)
  size_t right_count = 0;
  for (const auto &tree : forest)
  {
    if (tree.position.x >= 0.4f) right_count++;
  }

  EXPECT_GT(right_count, forest.size() * 8 / 10);
}

TEST(ForestSeedingTest, ExclusionMapMasking)
{
  Array density(glm::ivec2(32, 32), 1.0f);
  Array exclusion(glm::ivec2(32, 32), 0.0f);

  // Exclude entire top half (y in [0.5, 1.0])
  for (int j = 16; j < 32; ++j)
    for (int i = 0; i < 32; ++i)
      exclusion(i, j) = 1.0f;

  ForestSeedingOptions options;
  options.seed = 999;
  options.bbox = BBox2D::unit();
  options.exclusion_threshold = 0.5f;

  Forest forest =
      seed_forest_clusters(2, 50, density, exclusion, 0.05f, 16, options);
  EXPECT_GT(forest.size(), 0u);

  for (const auto &tree : forest)
  {
    EXPECT_LT(tree.position.y, 0.55f);
  }

  // Also test KMeans seeding with exclusion
  Forest forest_km =
      seed_forest_kmeans(2, 50, density, exclusion, 0.0f, 4, options);
  EXPECT_GT(forest_km.size(), 0u);

  for (const auto &tree : forest_km)
  {
    EXPECT_LT(tree.position.y, 0.55f);
  }
}

TEST(ForestSeedingTest, SpeciesWeights)
{
  Array density(glm::ivec2(32, 32), 1.0f);
  Array exclusion(glm::ivec2(32, 32), 0.0f);

  ForestSeedingOptions options;
  options.seed = 777;
  options.bbox = BBox2D({0.0f, 10.0f, 0.0f, 10.0f});
  // 90% species 0, 10% species 1
  options.species = {Species(0, 0.001f, 9.0f), Species(1, 0.001f, 1.0f)};

  Forest forest =
      seed_forest_clusters(2, 50, density, exclusion, 0.05f, 16, options);
  EXPECT_GT(forest.size(), 0u);

  Forest sp0 = forest.filter_by_class(0);
  Forest sp1 = forest.filter_by_class(1);

  EXPECT_GT(sp0.size(), sp1.size());
}

TEST(ForestGrowthTest, SoftCoreGrowth)
{
  // Create a tight cluster of overlapping trees
  Forest dense_forest;
  for (int i = 0; i < 20; ++i)
  {
    float offset = static_cast<float>(i) * 0.01f;
    dense_forest.push_back(Tree(5.0f + offset, 5.0f + offset, 0.0f, 0u, 1.0f));
  }

  std::vector<Species> species = {
      Species(0u, 0.5f, 1.0f, 0.1f, 1.0f, 0.5f),
  };

  InteractionMatrix dist = InteractionMatrix::uniform(1, 0.5f);
  InteractionMatrix strength = InteractionMatrix::uniform(1, 1.0f);

  Forest thinned = grow_forest_soft_core(dense_forest,
                                         species,
                                         dist,
                                         strength,
                                         20,
                                         {},
                                         1.0f,
                                         42,
                                         BBox2D({0.f, 10.f, 0.f, 10.f}));

  // Since all 20 trees are within 0.2 units of each other and repulsion
  // distance is 0.5 with strength 1.0, thinning should significantly reduce the
  // tree count
  EXPECT_LT(thinned.size(), dense_forest.size());
  EXPECT_GT(thinned.size(), 0u);
  for (const auto &t : thinned)
  {
    EXPECT_GE(t.radius, 0.1f);
    EXPECT_LE(t.radius, 1.0f);
  }
}

// --- Nearest-Neighbor Competition Growth Tests

TEST(ForestGrowthTest, CompetitionNN)
{
  // Create two trees separated by distance = 2.0
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(2.0f, 0.0f, 0.0f, 1u, 0.01f));

  // Species 0: alpha = 0.4, r_min = 0.1, r_max = 2.0 -> r_est = 0.4 * 2.0 = 0.8
  // Species 1: alpha = 0.3, r_min = 0.1, r_max = 0.5 -> r_est = 0.3 * 2.0 = 0.6
  // -> clamped to 0.5
  std::vector<Species> species = {
      Species(0u, 0.8f, 1.0f, 0.1f, 2.0f, 0.4f),
      Species(1u, 0.5f, 1.0f, 0.1f, 0.5f, 0.3f),
  };

  Forest grown = grow_forest_competition_nn(forest, species);
  ASSERT_EQ(grown.size(), 2u);
  EXPECT_TRUE(float_eq(grown[0].radius, 0.8f));
  EXPECT_TRUE(float_eq(grown[1].radius, 0.5f));
}

TEST(ForestGrowthTest, CompetitionNNPruneUnviable)
{
  // 3 trees: tree 0 and tree 1 are very close (dist = 0.02), tree 2 is far
  // (dist = 5.0)
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(0.02f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(5.0f, 0.0f, 0.0f, 0u, 0.01f));

  // Species 0: alpha = 0.5, r_min = 0.1, r_max = 1.0
  // For trees 0 & 1: r_est = 0.5 * 0.02 = 0.01 < r_min (0.1) -> should be
  // culled if prune_unviable = true For tree 2: nearest neighbor is tree 1 at
  // dist ~4.98 -> r_est = 0.5 * 4.98 = 2.49 -> clamped to 1.0
  std::vector<Species> species = {
      Species(0u, 0.5f, 1.0f, 0.1f, 1.0f, 0.5f),
  };

  Forest grown = grow_forest_competition_nn(forest,
                                            species,
                                            {},
                                            {},
                                            1.0f,
                                            true);
  ASSERT_EQ(grown.size(), 1u);
  EXPECT_TRUE(float_eq(grown[0].position.x, 5.0f));
  EXPECT_TRUE(float_eq(grown[0].radius, 1.0f));
}

TEST(ForestGrowthTest, CompetitionNNMaxRadiusScale)
{
  // 2 widely separated trees (dist = 10.0)
  Forest forest;
  forest.push_back(Tree(0.0f, 0.5f, 0.0f, 0u, 0.01f)); // at x = 0.0
  forest.push_back(Tree(1.0f, 0.5f, 0.0f, 0u, 0.01f)); // at x = 1.0

  // Species 0: r_min = 0.1, r_max = 1.0, alpha = 0.5 -> r_est = 0.5 * 1.0 = 0.5
  std::vector<Species> species = {
      Species(0u, 0.5f, 1.0f, 0.1f, 1.0f, 0.5f),
  };

  // Scale map: left (x=0) has value 0.0 => r_max_eff = r_min = 0.1
  //            right (x=1) has value 1.0 => r_max_eff = r_max = 1.0
  Array scale_map({2, 1}, 0.0f);
  scale_map(0, 0) = 0.0f;
  scale_map(1, 0) = 1.0f;

  BBox2D bbox(0.0f, 1.0f, 0.0f, 1.0f);

  // Full strength (1.0)
  Forest grown_full = grow_forest_competition_nn(forest,
                                                 species,
                                                 {},
                                                 scale_map,
                                                 1.0f,
                                                 false,
                                                 bbox);

  ASSERT_EQ(grown_full.size(), 2u);
  // Tree at x = 0.0: r_max_eff = 0.1 + 0.0 * (1.0 - 0.1) = 0.1 -> clamped to
  // 0.1
  EXPECT_TRUE(float_eq(grown_full[0].radius, 0.1f));
  // Tree at x = 1.0: r_max_eff = 0.1 + 1.0 * (1.0 - 0.1) = 1.0 -> r_est = 0.5
  // fits
  EXPECT_TRUE(float_eq(grown_full[1].radius, 0.5f));

  // Zero strength (0.0): scale array ignored -> r_max_eff = r_max = 1.0
  // everywhere
  Forest grown_zero = grow_forest_competition_nn(forest,
                                                 species,
                                                 {},
                                                 scale_map,
                                                 0.0f,
                                                 false,
                                                 bbox);

  ASSERT_EQ(grown_zero.size(), 2u);
  EXPECT_TRUE(float_eq(grown_zero[0].radius, 0.5f));
  EXPECT_TRUE(float_eq(grown_zero[1].radius, 0.5f));

  // Half strength (0.5): at x = 0.0, s_raw = 0.0 -> s_eff = 1.0 + 0.5 * (0 - 1)
  // = 0.5 r_max_eff = 0.1 + 0.5 * (1.0 - 0.1) = 0.55 -> r_est = 0.5 fits
  Forest grown_half = grow_forest_competition_nn(forest,
                                                 species,
                                                 {},
                                                 scale_map,
                                                 0.5f,
                                                 false,
                                                 bbox);
  ASSERT_EQ(grown_half.size(), 2u);
  EXPECT_TRUE(float_eq(grown_half[0].radius, 0.5f));
}

TEST(ForestGrowthTest, CompetitionVoronoiBasic)
{
  // 4 points forming a square [0, 10] x [0, 10] -> total area = 100
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(10.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(10.0f, 10.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(0.0f, 10.0f, 0.0f, 0u, 0.01f));

  // Species 0: alpha = 0.5, r_min = 0.1, r_max = 5.0
  std::vector<Species> species = {
      Species(0u, 1.0f, 1.0f, 0.1f, 5.0f, 0.5f),
  };

  Forest grown = grow_forest_competition_voronoi(forest, species);
  ASSERT_EQ(grown.size(), 4u);

  // Each corner vertex receives non-zero vertex area and positive radius within
  // [r_min, r_max]
  for (const auto &tree : grown)
  {
    EXPECT_GE(tree.radius, 0.1f);
    EXPECT_LE(tree.radius, 5.0f);
  }
}

TEST(ForestGrowthTest, CompetitionVoronoiPrune)
{
  // Dense cluster of 3 points with very small triangle area, plus 1 distant
  // point
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(0.01f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(0.0f, 0.01f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(10.0f, 10.0f, 0.0f, 0u, 0.01f));

  // Species 0: alpha = 1.0, r_min = 0.5, r_max = 5.0
  // Dense cluster points have area ~ 1e-4 / 3, r_raw ~ sqrt(1e-4 / (3*pi)) ~
  // 0.003 < r_min (0.5)
  std::vector<Species> species = {
      Species(0u, 1.0f, 1.0f, 0.5f, 5.0f, 1.0f),
  };

  Forest grown = grow_forest_competition_voronoi(forest,
                                                 species,
                                                 {},
                                                 {},
                                                 1.0f,
                                                 true);
  // Dense points should be pruned
  EXPECT_LT(grown.size(), forest.size());
}

TEST(ForestGrowthTest, CompetitionVoronoiMaxRadiusScale)
{
  // 4 corners of a large square
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(1.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(1.0f, 1.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(0.0f, 1.0f, 0.0f, 0u, 0.01f));

  std::vector<Species> species = {
      Species(0u, 0.5f, 1.0f, 0.1f, 2.0f, 1.0f),
  };

  Array scale_map({2, 1}, 0.0f);
  scale_map(0, 0) = 0.0f; // left side scale = 0 -> r_max_eff = r_min = 0.1
  scale_map(1, 0) = 1.0f; // right side scale = 1 -> r_max_eff = r_max = 2.0

  BBox2D bbox(0.0f, 1.0f, 0.0f, 1.0f);

  Forest grown_full = grow_forest_competition_voronoi(forest,
                                                      species,
                                                      {},
                                                      scale_map,
                                                      1.0f,
                                                      false,
                                                      bbox);
  ASSERT_EQ(grown_full.size(), 4u);

  // Left trees (x=0) must be clamped to r_min = 0.1
  for (const auto &t : grown_full)
  {
    if (t.position.x == 0.0f)
    {
      EXPECT_TRUE(float_eq(t.radius, 0.1f));
    }
  }
}

TEST(ForestGrowthTest, CompetitionVoronoiCollisionPruning)
{
  // 4 trees in a rectangle where two trees are close and their grown radii will
  // overlap
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.01f));
  forest.push_back(
      Tree(1.0f, 0.0f, 0.0f, 1u, 0.01f)); // species 1 will have smaller radius
  forest.push_back(Tree(10.0f, 10.0f, 0.0f, 0u, 0.01f));
  forest.push_back(Tree(0.0f, 10.0f, 0.0f, 0u, 0.01f));

  // Species 0: alpha = 1.0, r_min = 0.5, r_max = 5.0
  // Species 1: alpha = 0.1, r_min = 0.1, r_max = 0.2
  // Distance between (0,0) and (1,0) is 1.0. Tree 0 will grow larger, e.g.
  // radius > 0.9, causing r0 + r1 > 1.0 -> tree 1 (smaller) should be removed
  // due to collision.
  std::vector<Species> species = {
      Species(0u, 1.0f, 1.0f, 0.5f, 5.0f, 1.0f),
      Species(1u, 0.2f, 1.0f, 0.1f, 0.2f, 0.1f),
  };

  Forest grown = grow_forest_competition_voronoi(forest,
                                                 species,
                                                 {},
                                                 {},
                                                 1.0f,
                                                 true);
  // Ensure no colliding pairs remain in grown forest
  for (size_t i = 0; i < grown.size(); ++i)
  {
    for (size_t j = i + 1; j < grown.size(); ++j)
    {
      float dx = grown[i].position.x - grown[j].position.x;
      float dy = grown[i].position.y - grown[j].position.y;
      float dist = std::sqrt(dx * dx + dy * dy);
      EXPECT_GE(dist, grown[i].radius + grown[j].radius - 1e-5f);
    }
  }
}

TEST(ForestGrowthTest, IterativeGrowthBasic)
{
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(10.0f, 10.0f, 0.0f, 0u, 0.1f)); // isolated tree

  std::vector<Species> species = {
      Species(0u, 1.0f, 1.0f, 0.1f, 1.0f, 0.5f),
  };

  // Grow for 20 iterations with rate 0.2
  Forest grown = grow_forest_iterative(forest, species, 20, 0.2f);
  ASSERT_EQ(grown.size(), 2u);

  // Both isolated trees should grow toward r_max (1.0)
  for (const auto &t : grown)
  {
    EXPECT_GT(t.radius, 0.5f);
    EXPECT_LE(t.radius, 1.0f);
  }
}

TEST(ForestGrowthTest, IterativeGrowthCompetitionAndSuppression)
{
  Forest forest;
  // Two close trees: one dominant species 0, one smaller species 1
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.2f));
  forest.push_back(Tree(0.5f, 0.0f, 0.0f, 1u, 0.1f));

  // One isolated tree
  forest.push_back(Tree(10.0f, 10.0f, 0.0f, 0u, 0.2f));

  std::vector<Species> species = {
      Species(0u, 1.0f, 1.0f, 0.2f, 2.0f, 1.0f),
      Species(1u, 0.3f, 1.0f, 0.1f, 0.3f, 1.0f),
  };

  // Grow iteratively with collision and suppression pruning
  Forest grown =
      grow_forest_iterative(forest, species, 30, 0.1f, {}, {}, 1.0f, true);

  // The isolated tree at (10, 10) must survive and grow
  bool found_isolated = false;
  for (const auto &t : grown)
  {
    if (t.position.x > 5.0f)
    {
      found_isolated = true;
      EXPECT_GT(t.radius, 0.2f);
    }
  }
  EXPECT_TRUE(found_isolated);

  // Check no colliding pairs remain in the resulting forest
  for (size_t i = 0; i < grown.size(); ++i)
  {
    for (size_t j = i + 1; j < grown.size(); ++j)
    {
      float dx = grown[i].position.x - grown[j].position.x;
      float dy = grown[i].position.y - grown[j].position.y;
      float dist = std::sqrt(dx * dx + dy * dy);
      EXPECT_GE(dist, grown[i].radius + grown[j].radius - 1e-5f);
    }
  }
}

// --- Forest::densify Tests

TEST(ForestTest, DensifyBasic)
{
  // A single right triangle with vertices at (0, 0), (2, 0), (0, 2)
  // Circumcenter is at (1, 1)
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 1u, 0.5f));
  forest.push_back(Tree(2.0f, 0.0f, 0.0f, 1u, 0.5f));
  forest.push_back(Tree(0.0f, 2.0f, 0.0f, 2u, 0.5f));

  forest.densify(0.05f);

  // Expect 3 original trees + 1 new tree at (1, 1)
  ASSERT_EQ(forest.size(), 4u);

  const Tree &new_tree = forest.back();
  EXPECT_TRUE(float_eq(new_tree.position.x, 1.0f));
  EXPECT_TRUE(float_eq(new_tree.position.y, 1.0f));
  EXPECT_EQ(new_tree.class_id,
            1u); // species 1 has count 2 vs species 2 count 1
  EXPECT_TRUE(float_eq(new_tree.radius, 0.05f));
}

TEST(ForestTest, DensifySmallForest)
{
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(1.0f, 1.0f, 0.0f, 0u, 0.1f));

  // Fewer than 3 trees: densify should be a no-op
  forest.densify();
  EXPECT_EQ(forest.size(), 2u);
}

TEST(ForestTest, DensifyGridSpeciesMajority)
{
  // 4 trees forming a square with species 0, 0, 1, 2
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(1.0f, 0.0f, 0.0f, 0u, 0.1f));
  forest.push_back(Tree(1.0f, 1.0f, 0.0f, 1u, 0.1f));
  forest.push_back(Tree(0.0f, 1.0f, 0.0f, 2u, 0.1f));

  size_t initial_count = forest.size();
  forest.densify(0.02f);

  // Delaunay of 4 points forms 2 triangles -> 2 new trees added
  EXPECT_EQ(forest.size(), initial_count + 2);

  for (size_t i = initial_count; i < forest.size(); ++i)
  {
    EXPECT_TRUE(float_eq(forest[i].radius, 0.02f));
  }
}

// --- Forest::reinforce_class_clusters Tests

TEST(ForestTest, ReinforceClassClustersBasic)
{
  // A center tree surrounded by 4 neighbor trees with class 1
  // Center tree with class 2 should be converted to class 1
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 2u, 0.1f)); // center
  forest.push_back(Tree(1.0f, 0.0f, 0.0f, 1u, 0.1f));
  forest.push_back(Tree(-1.0f, 0.0f, 0.0f, 1u, 0.1f));
  forest.push_back(Tree(0.0f, 1.0f, 0.0f, 1u, 0.1f));
  forest.push_back(Tree(0.0f, -1.0f, 0.0f, 1u, 0.1f));

  forest.reinforce_class_clusters(1, 4, true);

  // Center tree should now have class 1 (4 votes vs 1 vote)
  EXPECT_EQ(forest[0].class_id, 1u);
}

TEST(ForestTest, ReinforceClassClustersMultiIteration)
{
  // Line of trees: [1, 1, 2, 2, 2]
  Forest forest;
  forest.push_back(Tree(0.0f, 0.0f, 0.0f, 1u, 0.1f));
  forest.push_back(Tree(1.0f, 0.0f, 0.0f, 1u, 0.1f));
  forest.push_back(Tree(2.0f, 0.0f, 0.0f, 2u, 0.1f));
  forest.push_back(Tree(3.0f, 0.0f, 0.0f, 2u, 0.1f));
  forest.push_back(Tree(4.0f, 0.0f, 0.0f, 2u, 0.1f));

  // Trivial edge cases
  forest.reinforce_class_clusters(0, 2);
  EXPECT_EQ(forest[0].class_id, 1u);
  EXPECT_EQ(forest[2].class_id, 2u);

  // With k=2 and multiple iterations
  forest.reinforce_class_clusters(3, 2, true);
  // All should have valid class
  for (const auto &t : forest)
  {
    EXPECT_TRUE(t.class_id == 1u || t.class_id == 2u);
  }
}

// --- Forest::to_density_map Tests

TEST(ForestTest, ToDensityMap)
{
  Forest forest;

  // Empty forest test
  Array empty_density = forest.to_density_map({32, 32});
  EXPECT_EQ(empty_density.shape.x, 32);
  EXPECT_EQ(empty_density.shape.y, 32);
  EXPECT_FLOAT_EQ(empty_density.min(), 0.0f);
  EXPECT_FLOAT_EQ(empty_density.max(), 0.0f);

  // Add trees (species 0 and species 1)
  // Cluster around (0.2, 0.2) for species 0
  for (int i = 0; i < 20; ++i)
  {
    float angle = float(i) * 0.314f;
    float r = 0.05f * (float(i % 5) / 5.0f);
    forest.push_back(Tree(0.2f + r * std::cos(angle),
                          0.2f + r * std::sin(angle),
                          0.0f,
                          0u,
                          0.01f));
  }
  // Sparse trees for species 1 around (0.8, 0.8)
  for (int i = 0; i < 5; ++i)
  {
    forest.push_back(Tree(0.75f + 0.05f * float(i),
                          0.75f + 0.05f * float(i),
                          0.0f,
                          1u,
                          0.01f));
  }

  // KDE total density map (auto bandwidth)
  Array density_total = forest.to_density_map({64, 64});
  EXPECT_EQ(density_total.shape.x, 64);
  EXPECT_EQ(density_total.shape.y, 64);
  EXPECT_GT(density_total.max(), 0.0f);

  // Species-filtered density map for species 0
  Array density_sp0 = forest.to_density_map({64, 64}, 0.05f, 0u);
  EXPECT_GT(density_sp0.max(), 0.0f);

  // Species-filtered density map for non-existing species
  Array density_sp99 = forest.to_density_map({64, 64}, 0.05f, 99u);
  EXPECT_FLOAT_EQ(density_sp99.max(), 0.0f);

  // Crown-weighted density map
  Array density_crown = forest.to_density_map({64, 64},
                                              0.05f,
                                              std::nullopt,
                                              true);
  EXPECT_GT(density_crown.max(), 0.0f);
}

// --- build_tree_density Tests

TEST(TreeDensityTest, EmptyAndInvalidInputs)
{
  Array empty_array;
  Array valid_hmap(glm::ivec2(32, 32), 0.5f);
  Array mismatched_array(glm::ivec2(16, 16), 1.0f);

  // Empty heightmap
  Array d1 = build_tree_density(empty_array);
  EXPECT_TRUE(d1.vector.empty());

  // Mismatched secondary density shape
  Array d2 = build_tree_density(valid_hmap,
                                0.0f,
                                1.0f,
                                0.1f,
                                0.003f,
                                0.005f,
                                30.0f,
                                90.0f,
                                1.0f,
                                1.0f,
                                0.8f,
                                0.5f,
                                mismatched_array,
                                1.0f);
  EXPECT_TRUE(d2.vector.empty());

  // Mismatched exclusion mask shape
  Array d3 = build_tree_density(valid_hmap,
                                0.0f,
                                1.0f,
                                0.1f,
                                0.003f,
                                0.005f,
                                30.0f,
                                90.0f,
                                1.0f,
                                1.0f,
                                0.8f,
                                0.5f,
                                {},
                                1.0f,
                                mismatched_array);
  EXPECT_TRUE(d3.vector.empty());
}

TEST(TreeDensityTest, BasicDensityComputation)
{
  glm::ivec2 shape = {64, 64};
  Array      hmap(shape, 0.0f);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      hmap(i, j) = static_cast<float>(j) / static_cast<float>(shape.y);

  Array density = build_tree_density(hmap);
  ASSERT_EQ(density.shape.x, shape.x);
  ASSERT_EQ(density.shape.y, shape.y);

  for (float v : density.vector)
  {
    EXPECT_GE(v, 0.0f);
    EXPECT_LE(v, 1.0f);
  }
}

TEST(TreeDensityTest, ExclusionMask)
{
  glm::ivec2 shape = {32, 32};
  Array      hmap(shape, 0.5f);
  Array      mask(shape, 0.0f);

  // Mask out half the domain with 1.0
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x / 2; ++i)
      mask(i, j) = 1.0f;

  Array density = build_tree_density(hmap,
                                     0.0f,
                                     1.0f,
                                     0.1f,
                                     0.003f,
                                     0.005f,
                                     30.0f,
                                     90.0f,
                                     1.0f,
                                     1.0f,
                                     0.0f, // no angle
                                     0.0f, // no twi
                                     {},
                                     1.0f,
                                     mask);

  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x / 2; ++i)
    {
      EXPECT_FLOAT_EQ(density(i, j), 0.0f);
    }
    for (int i = shape.x / 2; i < shape.x; ++i)
    {
      EXPECT_GT(density(i, j), 0.0f);
    }
  }
}

TEST(TreeDensityTest, SecondaryDensityModulation)
{
  glm::ivec2 shape = {32, 32};
  Array      hmap(shape, 0.5f);
  Array      secondary(shape, 0.0f);

  // Secondary density zero everywhere
  Array density = build_tree_density(hmap,
                                     0.0f,
                                     1.0f,
                                     0.1f,
                                     0.003f,
                                     0.005f,
                                     30.0f,
                                     90.0f,
                                     1.0f,
                                     1.0f,
                                     0.0f,
                                     0.0f,
                                     secondary,
                                     1.0f);

  for (float v : density.vector)
  {
    EXPECT_FLOAT_EQ(v, 0.0f);
  }
}

TEST(TreeDensityTest, ZeroWeightsFailsafe)
{
  glm::ivec2 shape = {32, 32};
  Array      hmap(shape, 0.5f);

  Array density = build_tree_density(hmap,
                                     0.0f,
                                     1.0f,
                                     0.1f,
                                     0.003f,
                                     0.005f,
                                     30.0f,
                                     90.0f,
                                     0.0f, // weight_elev
                                     0.0f, // weight_talus
                                     0.0f, // weight_angle
                                     0.0f, // weight_twi
                                     {},
                                     0.0f); // weight_secondary

  EXPECT_EQ(density.shape, shape);
  ASSERT_EQ(density.vector.size(), 32 * 32);

  for (float v : density.vector)
  {
    EXPECT_FLOAT_EQ(v, 1.0f);
  }
}

TEST(TreeDensityTest, FlatTerrainAndLinearSlope)
{
  // Test flat terrain (zeroed array) and linear slope terrain
  glm::ivec2 shape = {32, 32};
  Array      flat(shape, 0.0f);

  Array density_flat = build_tree_density(flat);
  ASSERT_EQ(density_flat.shape, shape);

  for (float v : density_flat.vector)
  {
    EXPECT_FALSE(std::isnan(v));
    EXPECT_FALSE(std::isinf(v));
    EXPECT_GE(v, 0.0f);
    EXPECT_LE(v, 1.0f);
  }

  // Linear slope along x direction
  Array slope(shape, 0.0f);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      slope(i, j) = static_cast<float>(i) / static_cast<float>(shape.x);

  Array density_slope = build_tree_density(slope);
  ASSERT_EQ(density_slope.shape, shape);

  for (float v : density_slope.vector)
  {
    EXPECT_FALSE(std::isnan(v));
    EXPECT_FALSE(std::isinf(v));
    EXPECT_GE(v, 0.0f);
    EXPECT_LE(v, 1.0f);
  }
}

// --- VirtualArray Seeding Tests

TEST(ForestSeedingTest, VirtualArrayBasicClusterSeeding)
{
  glm::ivec2 shape = {64, 64};
  glm::ivec2 tile_shape = {32, 32};
  int        halo = 4;
  BBox2D     bbox(0.0f, 100.0f, 0.0f, 100.0f);

  VirtualArray density(shape, tile_shape, halo);
  ComputeMode  cm;
  density.fill(1.0f, cm);

  ForestSeedingOptions options;
  options.seed = 42;
  options.bbox = bbox;

  size_t species_count = 3;
  size_t tree_count = 80;

  glm::ivec2                num_tiles = density.get_max_tiles();
  int                       total_tiles = num_tiles.x * num_tiles.y;
  std::vector<ScatterField> tile_fields(total_tiles);
  std::vector<BBox2D>       tile_bboxs(total_tiles);

  for_each_tile(
      {&density},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile  &region,
          ICommunicator &comm)
      {
        int tile_index = region.key.ty * num_tiles.x + region.key.tx;
        tile_bboxs[tile_index] = BBox2D(
            bbox.min.x + region.uv_rect.u_min * (bbox.max.x - bbox.min.x),
            bbox.min.x + region.uv_rect.u_max * (bbox.max.x - bbox.min.x),
            bbox.min.y + region.uv_rect.v_min * (bbox.max.y - bbox.min.y),
            bbox.min.y + region.uv_rect.v_max * (bbox.max.y - bbox.min.y));
        tile_fields[tile_index] = seed_forest_clusters(species_count,
                                                       tree_count,
                                                       *p_arrays_in[0],
                                                       Array(),
                                                       0.05f,
                                                       8,
                                                       options,
                                                       region,
                                                       comm);
      },
      cm);

  Forest forest(merge_scatter_fields(tile_fields, tile_bboxs, true));

  EXPECT_GT(forest.size(), 0u);
  EXPECT_NEAR(static_cast<double>(forest.size()),
              static_cast<double>(tree_count),
              30.0);

  for (const auto &tree : forest)
  {
    EXPECT_GE(tree.position.x, 0.0f);
    EXPECT_LE(tree.position.x, 100.0f);
    EXPECT_GE(tree.position.y, 0.0f);
    EXPECT_LE(tree.position.y, 100.0f);
    EXPECT_LT(tree.class_id, species_count);
  }

  auto class_ids = forest.get_class_ids();
  EXPECT_GT(class_ids.size(), 0u);
}

TEST(ForestSeedingTest, VirtualArrayExclusionMask)
{
  glm::ivec2 shape = {64, 64};
  glm::ivec2 tile_shape = {32, 32};
  int        halo = 4;
  BBox2D     bbox(0.0f, 1.0f, 0.0f, 1.0f);

  VirtualArray density(shape, tile_shape, halo);
  VirtualArray exclusion(shape, tile_shape, halo);
  ComputeMode  cm;
  density.fill(1.0f, cm);
  exclusion.fill(0.0f, cm);

  // Exclude top half (y >= 0.5)
  Array excl_array(shape, 0.0f);
  for (int j = 32; j < 64; ++j)
  {
    for (int i = 0; i < 64; ++i)
    {
      excl_array(i, j) = 1.0f;
    }
  }
  exclusion.from_array(excl_array, cm);

  ForestSeedingOptions options;
  options.seed = 123;
  options.bbox = bbox;
  options.exclusion_threshold = 0.5f;

  glm::ivec2                num_tiles = density.get_max_tiles();
  int                       total_tiles = num_tiles.x * num_tiles.y;
  std::vector<ScatterField> tile_fields(total_tiles);
  std::vector<BBox2D>       tile_bboxs(total_tiles);

  for_each_tile(
      {&density, &exclusion},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile  &region,
          ICommunicator &comm)
      {
        int tile_index = region.key.ty * num_tiles.x + region.key.tx;
        tile_bboxs[tile_index] = region.uv_rect.to_bbox2d();
        tile_fields[tile_index] = seed_forest_clusters(2,
                                                       60,
                                                       *p_arrays_in[0],
                                                       *p_arrays_in[1],
                                                       0.05f,
                                                       8,
                                                       options,
                                                       region,
                                                       comm);
      },
      cm);

  Forest forest(merge_scatter_fields(tile_fields, tile_bboxs, true));

  EXPECT_GT(forest.size(), 0u);

  for (const auto &tree : forest)
  {
    EXPECT_LT(tree.position.y, 0.55f);
  }
}

TEST(ForestSeedingTest, VirtualArrayEmptyAndZeroDensity)
{
  ComputeMode cm;

  glm::ivec2   shape = {32, 32};
  glm::ivec2   tile_shape = {16, 16};
  VirtualArray zero_density(shape, tile_shape, 2);
  zero_density.fill(0.0f, cm);

  glm::ivec2                num_tiles = zero_density.get_max_tiles();
  int                       total_tiles = num_tiles.x * num_tiles.y;
  std::vector<ScatterField> tile_fields(total_tiles);
  std::vector<BBox2D>       tile_bboxs(total_tiles);

  for_each_tile(
      {&zero_density},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile  &region,
          ICommunicator &comm)
      {
        int tile_index = region.key.ty * num_tiles.x + region.key.tx;
        tile_bboxs[tile_index] = region.uv_rect.to_bbox2d();
        tile_fields[tile_index] = seed_forest_clusters(2,
                                                       50,
                                                       *p_arrays_in[0],
                                                       Array(),
                                                       0.05f,
                                                       8,
                                                       {},
                                                       region,
                                                       comm);
      },
      cm);

  Forest f2(merge_scatter_fields(tile_fields, tile_bboxs, true));
  EXPECT_EQ(f2.size(), 0u);
}

TEST(ForestSeedingTest, CompareNonTiledAndTiledSeedForestClusters)
{
  glm::ivec2 shape = {64, 64};
  glm::ivec2 tile_shape = {32, 32};
  int        halo = 0;
  BBox2D     bbox(0.0f, 100.0f, 0.0f, 100.0f);

  Array density_arr(shape, 1.0f);
  Array exclusion_arr(shape, 0.0f);

  // Exclude top-right quadrant
  for (int j = 32; j < 64; ++j)
    for (int i = 32; i < 64; ++i)
      exclusion_arr(i, j) = 1.0f;

  ForestSeedingOptions options;
  options.seed = 42;
  options.bbox = bbox;
  options.exclusion_threshold = 0.5f;

  size_t species_count = 3;
  size_t tree_count = 120;

  // 1. Non-tiled execution
  Forest non_tiled = seed_forest_clusters(species_count,
                                          tree_count,
                                          density_arr,
                                          exclusion_arr,
                                          0.05f,
                                          8,
                                          options);

  // 2. Tiled execution via VirtualArray + for_each_tile + comm
  ComputeMode  cm{.mode = ForEachMode::VA_SEQUENTIAL};
  VirtualArray density_va(shape, tile_shape, halo);
  VirtualArray exclusion_va(shape, tile_shape, halo);
  density_va.from_array(density_arr, cm);
  exclusion_va.from_array(exclusion_arr, cm);

  glm::ivec2                num_tiles = density_va.get_max_tiles();
  int                       total_tiles = num_tiles.x * num_tiles.y;
  std::vector<ScatterField> tile_fields(total_tiles);
  std::vector<BBox2D>       tile_bboxs(total_tiles);

  for_each_tile(
      {&density_va, &exclusion_va},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile  &region,
          ICommunicator &comm)
      {
        int tile_index = region.key.ty * num_tiles.x + region.key.tx;
        tile_bboxs[tile_index] = BBox2D(
            bbox.min.x + region.uv_rect.u_min * (bbox.max.x - bbox.min.x),
            bbox.min.x + region.uv_rect.u_max * (bbox.max.x - bbox.min.x),
            bbox.min.y + region.uv_rect.v_min * (bbox.max.y - bbox.min.y),
            bbox.min.y + region.uv_rect.v_max * (bbox.max.y - bbox.min.y));
        tile_fields[tile_index] = seed_forest_clusters(species_count,
                                                       tree_count,
                                                       *p_arrays_in[0],
                                                       *p_arrays_in[1],
                                                       0.05f,
                                                       8,
                                                       options,
                                                       region,
                                                       comm);
      },
      cm);

  Forest tiled(merge_scatter_fields(tile_fields, tile_bboxs, true));

  EXPECT_GT(non_tiled.size(), 0u);
  EXPECT_GT(tiled.size(), 0u);
  EXPECT_NEAR(static_cast<double>(tiled.size()),
              static_cast<double>(non_tiled.size()),
              20.0);

  for (const auto &tree : tiled)
  {
    EXPECT_GE(tree.position.x, bbox.min.x);
    EXPECT_LE(tree.position.x, bbox.max.x);
    EXPECT_GE(tree.position.y, bbox.min.y);
    EXPECT_LE(tree.position.y, bbox.max.y);
    EXPECT_LT(tree.class_id, species_count);
    // Excluded top-right quadrant (x >= 50, y >= 50)
    EXPECT_FALSE(tree.position.x >= 55.0f && tree.position.y >= 55.0f);
  }
}

TEST(ForestSeedingTest, CompareNonTiledAndTiledSeedForestKmeans)
{
  glm::ivec2 shape = {64, 64};
  glm::ivec2 tile_shape = {32, 32};
  int        halo = 0;
  BBox2D     bbox(0.0f, 100.0f, 0.0f, 100.0f);

  Array density_arr(shape, 1.0f);
  Array exclusion_arr(shape, 0.0f);

  // Exclude top-right quadrant
  for (int j = 32; j < 64; ++j)
    for (int i = 32; i < 64; ++i)
      exclusion_arr(i, j) = 1.0f;

  ForestSeedingOptions options;
  options.seed = 42;
  options.bbox = bbox;
  options.exclusion_threshold = 0.5f;

  size_t species_count = 3;
  size_t tree_count = 120;

  // 1. Non-tiled execution
  Forest non_tiled = seed_forest_kmeans(species_count,
                                        tree_count,
                                        density_arr,
                                        exclusion_arr,
                                        0.1f,
                                        4,
                                        options);

  // 2. Tiled execution via VirtualArray + for_each_tile + comm
  ComputeMode  cm{.mode = ForEachMode::VA_SEQUENTIAL};
  VirtualArray density_va(shape, tile_shape, halo);
  VirtualArray exclusion_va(shape, tile_shape, halo);
  density_va.from_array(density_arr, cm);
  exclusion_va.from_array(exclusion_arr, cm);

  glm::ivec2                num_tiles = density_va.get_max_tiles();
  int                       total_tiles = num_tiles.x * num_tiles.y;
  std::vector<ScatterField> tile_fields(total_tiles);
  std::vector<BBox2D>       tile_bboxs(total_tiles);

  for_each_tile(
      {&density_va, &exclusion_va},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile  &region,
          ICommunicator &comm)
      {
        int tile_index = region.key.ty * num_tiles.x + region.key.tx;
        tile_bboxs[tile_index] = BBox2D(
            bbox.min.x + region.uv_rect.u_min * (bbox.max.x - bbox.min.x),
            bbox.min.x + region.uv_rect.u_max * (bbox.max.x - bbox.min.x),
            bbox.min.y + region.uv_rect.v_min * (bbox.max.y - bbox.min.y),
            bbox.min.y + region.uv_rect.v_max * (bbox.max.y - bbox.min.y));
        tile_fields[tile_index] = seed_forest_kmeans(species_count,
                                                     tree_count,
                                                     *p_arrays_in[0],
                                                     *p_arrays_in[1],
                                                     0.1f,
                                                     4,
                                                     options,
                                                     region,
                                                     comm);
      },
      cm);

  Forest tiled(merge_scatter_fields(tile_fields, tile_bboxs, true));

  EXPECT_GT(non_tiled.size(), 0u);
  EXPECT_GT(tiled.size(), 0u);
  EXPECT_NEAR(static_cast<double>(tiled.size()),
              static_cast<double>(non_tiled.size()),
              20.0);

  for (const auto &tree : tiled)
  {
    EXPECT_GE(tree.position.x, bbox.min.x);
    EXPECT_LE(tree.position.x, bbox.max.x);
    EXPECT_GE(tree.position.y, bbox.min.y);
    EXPECT_LE(tree.position.y, bbox.max.y);
    EXPECT_LT(tree.class_id, species_count);
    EXPECT_FALSE(tree.position.x >= 55.0f && tree.position.y >= 55.0f);
  }
}

TEST(ForestGrowthTest, CompareNonTiledAndTiledGrowForestIterative)
{
  glm::ivec2 shape = {64, 64};
  glm::ivec2 tile_shape = {32, 32};
  int        halo = 0;
  BBox2D     bbox(0.0f, 10.0f, 0.0f, 10.0f);

  std::vector<Species> species = {
      Species(0, 0.2f, 0.1f, 0.8f),
  };

  // Seed a forest with 2 well-separated trees per tile
  std::vector<Tree> trees = {
      Tree(1.5f, 1.5f, 0.0f, 0, 0.2f),
      Tree(3.5f, 3.5f, 0.0f, 0, 0.2f),
      Tree(6.5f, 1.5f, 0.0f, 0, 0.2f),
      Tree(8.5f, 3.5f, 0.0f, 0, 0.2f),
      Tree(1.5f, 6.5f, 0.0f, 0, 0.2f),
      Tree(3.5f, 8.5f, 0.0f, 0, 0.2f),
      Tree(6.5f, 6.5f, 0.0f, 0, 0.2f),
      Tree(8.5f, 8.5f, 0.0f, 0, 0.2f),
  };
  Forest input_forest(trees);

  Array scale_arr(shape, 0.5f);

  // 1. Non-tiled execution
  Forest non_tiled = grow_forest_iterative(input_forest,
                                           species,
                                           5,
                                           0.2f,
                                           {},
                                           scale_arr,
                                           1.0f,
                                           true,
                                           bbox);

  // 2. Tiled execution via VirtualArray + for_each_tile
  ComputeMode  cm{.mode = ForEachMode::VA_SEQUENTIAL};
  VirtualArray scale_va(shape, tile_shape, halo);
  scale_va.from_array(scale_arr, cm);

  glm::ivec2                num_tiles = scale_va.get_max_tiles();
  int                       total_tiles = num_tiles.x * num_tiles.y;
  std::vector<ScatterField> tile_fields(total_tiles);
  std::vector<BBox2D>       tile_bboxs(total_tiles);

  for_each_tile(
      {&scale_va},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile &region)
      {
        int    tile_index = region.key.ty * num_tiles.x + region.key.tx;
        BBox2D tile_bbox(
            bbox.min.x + region.uv_rect.u_min * (bbox.max.x - bbox.min.x),
            bbox.min.x + region.uv_rect.u_max * (bbox.max.x - bbox.min.x),
            bbox.min.y + region.uv_rect.v_min * (bbox.max.y - bbox.min.y),
            bbox.min.y + region.uv_rect.v_max * (bbox.max.y - bbox.min.y));
        tile_bboxs[tile_index] = tile_bbox;

        // Filter input trees belonging to this tile
        std::vector<Tree> tile_trees;
        for (const auto &t : input_forest)
        {
          if (tile_bbox.contains(t.position)) tile_trees.push_back(t);
        }

        tile_fields[tile_index] = grow_forest_iterative(Forest(tile_trees),
                                                        species,
                                                        5,
                                                        0.2f,
                                                        {},
                                                        *p_arrays_in[0],
                                                        1.0f,
                                                        true,
                                                        bbox,
                                                        region);
      },
      cm);

  Forest tiled(merge_scatter_fields(tile_fields, tile_bboxs, true));

  EXPECT_EQ(tiled.size(), non_tiled.size());
  for (size_t i = 0; i < std::min(tiled.size(), non_tiled.size()); ++i)
  {
    EXPECT_NEAR(tiled[i].radius, non_tiled[i].radius, 1e-4f);
  }
}
