#include <cmath>
#include <tuple>

#include "highmap/synthesis.hpp"

#include <gtest/gtest.h>

namespace
{
hmap::Array source(glm::ivec2 shape)
{
  hmap::Array array(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      array(i, j) = std::sin(float(i * 3 + j * 7)) * 0.25f + 0.5f;
  return array;
}

void check_output(const hmap::Array &array, glm::ivec2 shape)
{
  ASSERT_EQ(array.shape, shape);
  ASSERT_EQ(array.vector.size(), size_t(shape.x) * shape.y);
  for (float value : array.vector)
    ASSERT_TRUE(std::isfinite(value));
}

using Parameters = std::tuple<int, float, bool>;
class QuiltingCoverage : public testing::TestWithParam<Parameters>
{
};

TEST_P(QuiltingCoverage, WrappersCoverRequestedCropAndSecondaryChannels)
{
  const auto [index, overlap, transforms] = GetParam();
  const glm::ivec2 shapes[] = {{37, 29}, {29, 37}, {36, 24}, {13, 9}};
  const glm::ivec2 patches[] = {{12, 8}, {8, 12}, {12, 8}, {12, 8}};
  const auto       shape = shapes[index], patch = patches[index];
  const auto       input = source(shape);
  hmap::Array      second = input;
  const auto       shuffled = hmap::quilting_shuffle(input,
                                               patch,
                                               overlap,
                                               123,
                                                     {&second},
                                               transforms,
                                               transforms,
                                               transforms);
  check_output(shuffled, shape);
  check_output(second, shape);
  EXPECT_EQ(shuffled.vector, second.vector);
  EXPECT_EQ(shuffled.vector,
            hmap::quilting_shuffle(input,
                                   patch,
                                   overlap,
                                   123,
                                   {},
                                   transforms,
                                   transforms,
                                   transforms)
                .vector);

  const auto blended = hmap::quilting_blend({&input, &input},
                                            patch,
                                            overlap,
                                            123,
                                            transforms,
                                            transforms,
                                            transforms);
  check_output(blended, shape);

  for (float ratio : {1.f, 1.5f, 2.f})
    for (bool keep_shape : {false, true})
    {
      SCOPED_TRACE(testing::Message()
                   << "ratio=" << ratio << " keep=" << keep_shape);
      second = input;
      const auto       expanded = hmap::quilting_expand(input,
                                                  ratio,
                                                  patch,
                                                  overlap,
                                                  123,
                                                        {&second},
                                                  keep_shape,
                                                  transforms,
                                                  transforms,
                                                  transforms);
      const glm::ivec2 expected = keep_shape ? shape
                                             : glm::ivec2(int(shape.x * ratio),
                                                          int(shape.y * ratio));
      check_output(expanded, expected);
      check_output(second, expected);
      EXPECT_EQ(expanded.vector, second.vector);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Rectangular,
    QuiltingCoverage,
    testing::Combine(testing::Range(0, 4),
                     testing::Values(0.f, 0.01f, 0.2f, 0.5f, 2.f),
                     testing::Bool()));

TEST(QuiltingCoverageCompatibility, RetainsAlreadyCoveringLegacyTileCounts)
{
  // A ceil-only fix would add tiles even when the overlap already covers the
  // remainder, changing subsequent random draws and seam choices. Compare to
  // the old floor-count core quilting call for these previously valid crops.
  for (auto shape : {glm::ivec2(36, 24), glm::ivec2(37, 25)})
    for (float overlap : {0.2f, 0.5f, 2.f})
      for (bool transforms : {false, true})
      {
        const auto       input = source(shape);
        const glm::ivec2 patch(12, 8);
        const auto       crop = glm::ivec4(0, shape.x, 0, shape.y);
        auto             expected = hmap::quilting({&input},
                                       patch,
                                       shape / patch,
                                       overlap,
                                       123,
                                                   {},
                                       transforms,
                                       transforms,
                                       transforms)
                            .extract_slice(crop);
        ASSERT_FALSE(expected.vector.empty());
        EXPECT_EQ(expected.vector,
                  hmap::quilting_shuffle(input,
                                         patch,
                                         overlap,
                                         123,
                                         {},
                                         transforms,
                                         transforms,
                                         transforms)
                      .vector);
        EXPECT_EQ(expected.vector,
                  hmap::quilting_blend({&input},
                                       patch,
                                       overlap,
                                       123,
                                       transforms,
                                       transforms,
                                       transforms)
                      .vector);
        // Ratio one exercises resized Expand with the same old quilt/crop.
        EXPECT_EQ(expected.vector,
                  hmap::quilting_expand(input,
                                        1.f,
                                        patch,
                                        overlap,
                                        123,
                                        {},
                                        false,
                                        transforms,
                                        transforms,
                                        transforms)
                      .vector);
      }
}

TEST(QuiltingCoverage, BlendUsesOverlapClampedToSmallestSource)
{
  const auto small = source({13, 9});
  const auto target = source({37, 29});
  // Nominal overlap is large, but only one cell per axis is available in the
  // small source. Coverage must use that actual overlap, not the requested one.
  const auto result = hmap::quilting_blend({&small, &target},
                                           {12, 8},
                                           2.f,
                                           123);
  check_output(result, target.shape);
}
} // namespace
