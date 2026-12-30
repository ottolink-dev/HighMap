#include <algorithm>
#include <cmath>
#include <vector>

#include "highmap.hpp"

#include <gtest/gtest.h>

using namespace hmap;

namespace
{

// Helper to split an Array into tiles with arbitrary uniform overlap (ox, oy)
// and optional key offset / reversed y indexing
std::vector<Array> slice_with_overlap(const Array            &src,
                                      const glm::ivec2       &tiling,
                                      const glm::ivec2       &overlap,
                                      std::vector<TileInput> &out_inputs,
                                      const TileKey &key_offset = {0, 0},
                                      bool           reverse_y = false)
{
  const int step_x = ceil_div(src.shape.x - overlap.x, tiling.x);
  const int step_y = ceil_div(src.shape.y - overlap.y, tiling.y);

  std::vector<Array> storage;
  storage.reserve(static_cast<size_t>(tiling.x) * tiling.y);

  std::vector<TileKey> keys;
  keys.reserve(static_cast<size_t>(tiling.x) * tiling.y);

  for (int ty = 0; ty < tiling.y; ++ty)
  {
    const int gy_idx = reverse_y ? (tiling.y - 1 - ty) : ty;
    const int y1 = gy_idx * step_y;
    const int y2 = (gy_idx == tiling.y - 1)
                       ? src.shape.y
                       : std::min(src.shape.y,
                                  (gy_idx + 1) * step_y + overlap.y);

    for (int tx = 0; tx < tiling.x; ++tx)
    {
      const int x1 = tx * step_x;
      const int x2 = (tx == tiling.x - 1)
                         ? src.shape.x
                         : std::min(src.shape.x, (tx + 1) * step_x + overlap.x);

      storage.push_back(src.extract_slice(x1, x2, y1, y2));
      keys.push_back(TileKey{tx + key_offset.tx, ty + key_offset.ty});
    }
  }

  out_inputs.clear();
  out_inputs.reserve(storage.size());

  for (size_t i = 0; i < storage.size(); ++i)
    out_inputs.push_back(TileInput{keys[i], &storage[i]});

  return storage;
}

float max_abs_diff(const Array &a, const Array &b)
{
  EXPECT_EQ(a.shape, b.shape);
  if (a.shape != b.shape) return 1e9f;

  float max_d = 0.f;
  for (int j = 0; j < a.shape.y; ++j)
    for (int i = 0; i < a.shape.x; ++i)
      max_d = std::max(max_d, std::abs(a(i, j) - b(i, j)));

  return max_d;
}

} // namespace

TEST(TileStitching, NoOverlapNonDivisibleShape)
{
  const glm::ivec2 shape{197, 131};
  const Array      ref = noise_fbm(NoiseType::PERLIN, shape, {3.f, 2.f}, 42);

  std::vector<TileInput> inputs;
  auto storage = slice_with_overlap(ref, {4, 3}, {0, 0}, inputs);

  glm::ivec2  overlap{-1, -1};
  const Array out = stitch_tiles(inputs, false, 1e-3f, 0.5f, &overlap);

  EXPECT_EQ(overlap, glm::ivec2(0, 0));
  EXPECT_EQ(out.shape, shape);
  EXPECT_LT(max_abs_diff(out, ref), 1e-6f);
}

TEST(TileStitching, SingleCellSharedEdgeOverlap)
{
  const glm::ivec2 shape{161, 129};
  const Array      ref = noise_fbm(NoiseType::PERLIN, shape, {4.f, 3.f}, 101);

  std::vector<TileInput> inputs;
  auto storage = slice_with_overlap(ref, {4, 3}, {1, 1}, inputs);

  glm::ivec2  overlap{-1, -1};
  const Array out = stitch_tiles(inputs, false, 1e-3f, 0.5f, &overlap);

  EXPECT_EQ(overlap, glm::ivec2(1, 1));
  EXPECT_EQ(out.shape, shape);
  EXPECT_LT(max_abs_diff(out, ref), 1e-6f);
}

TEST(TileStitching, AsymmetricMultiCellOverlapAndOffsetKeys)
{
  const glm::ivec2 shape{210, 175};
  const Array      ref = noise_fbm(NoiseType::PERLIN, shape, {3.f, 3.f}, 7);

  std::vector<TileInput> inputs;
  auto                   storage = slice_with_overlap(ref,
                                                      {3, 3},
                                                      {12, 7},
                                    inputs,
                                    TileKey{-2, 5},
                                    true);

  glm::ivec2  overlap{-1, -1};
  const Array out = stitch_tiles(inputs, true, 1e-3f, 0.5f, &overlap);

  EXPECT_EQ(overlap, glm::ivec2(12, 7));
  EXPECT_EQ(out.shape, shape);
  EXPECT_LT(max_abs_diff(out, ref), 1e-6f);
}

TEST(TileStitching, FlatSeamsMixedWithTerrainSeams)
{
  const glm::ivec2 shape{160, 160};
  Array            ref = noise_fbm(NoiseType::PERLIN, shape, {4.f, 4.f}, 99);

  // flatten the bottom half completely so lower seams are non-informative
  for (int j = 0; j < shape.y / 2; ++j)
    for (int i = 0; i < shape.x; ++i)
      ref(i, j) = 0.f;

  std::vector<TileInput> inputs;
  auto storage = slice_with_overlap(ref, {3, 3}, {8, 8}, inputs);

  glm::ivec2  overlap{-1, -1};
  const Array out = stitch_tiles(inputs, false, 1e-3f, 0.5f, &overlap);

  EXPECT_EQ(overlap, glm::ivec2(8, 8));
  EXPECT_EQ(out.shape, shape);
  EXPECT_LT(max_abs_diff(out, ref), 1e-6f);
}

TEST(TileStitching, SingleTilePassThrough)
{
  const Array ref = noise_fbm(NoiseType::PERLIN, {64, 48}, {2.f, 2.f}, 3);
  std::vector<TileInput> inputs = {{TileKey{0, 0}, &ref}};

  const Array out = stitch_tiles(inputs);
  EXPECT_EQ(out.shape, ref.shape);
  EXPECT_LT(max_abs_diff(out, ref), 1e-6f);
}

TEST(TileStitching, ErrorCasesReturnEmptyArray)
{
  const Array ref = noise_fbm(NoiseType::PERLIN, {128, 128}, {3.f, 3.f}, 5);

  // 1. empty input
  EXPECT_EQ(stitch_tiles({}).shape, glm::ivec2(0, 0));

  // 2. null / empty tile
  Array empty_arr;
  EXPECT_EQ(stitch_tiles({{TileKey{0, 0}, nullptr}}).shape, glm::ivec2(0, 0));
  EXPECT_EQ(stitch_tiles({{TileKey{0, 0}, &empty_arr}}).shape,
            glm::ivec2(0, 0));

  // 3. missing tile in 2x2 grid
  std::vector<TileInput> inputs;
  auto storage = slice_with_overlap(ref, {2, 2}, {4, 4}, inputs);
  std::vector<TileInput> missing = {inputs[0], inputs[1], inputs[2]};
  EXPECT_EQ(stitch_tiles(missing).shape, glm::ivec2(0, 0));

  // 4. duplicate tile key
  std::vector<TileInput> dup = inputs;
  dup[3].key = dup[0].key;
  EXPECT_EQ(stitch_tiles(dup).shape, glm::ivec2(0, 0));

  // 5. inconsistent column width
  Array wrong_w(glm::ivec2(storage[2].shape.x - 3, storage[2].shape.y), 0.f);
  std::vector<TileInput> bad_col = inputs;
  bad_col[2].p_array = &wrong_w;
  EXPECT_EQ(stitch_tiles(bad_col).shape, glm::ivec2(0, 0));

  // 6. conflicting non-uniform overlap across rows
  Array                  t00 = ref.extract_slice(0, 70, 0, 64);
  Array                  t10 = ref.extract_slice(62, 124, 0, 64); // ox = 8
  Array                  t01 = ref.extract_slice(0, 70, 64, 128);
  Array                  t11 = ref.extract_slice(66, 128, 64, 128); // ox = 4
  std::vector<TileInput> conflicting = {
      {TileKey{0, 0}, &t00},
      {TileKey{1, 0}, &t10},
      {TileKey{0, 1}, &t01},
      {TileKey{1, 1}, &t11},
  };
  EXPECT_EQ(stitch_tiles(conflicting).shape, glm::ivec2(0, 0));
}

TEST(TileStitching, DistributedVirtualArrayMatchesMonolithic)
{
  const glm::ivec2 shape{192, 160};
  const Array      ref = noise_fbm(NoiseType::PERLIN, shape, {3.f, 2.f}, 55);

  std::vector<TileInput> inputs;
  auto storage = slice_with_overlap(ref, {3, 3}, {6, 10}, inputs);

  const Array monolithic = stitch_tiles(inputs);
  ASSERT_EQ(monolithic.shape, shape);

  const std::vector<ForEachMode> modes = {ForEachMode::VA_SINGLE_ARRAY,
                                          ForEachMode::VA_SEQUENTIAL,
                                          ForEachMode::VA_DISTRIBUTED};

  for (ForEachMode mode : modes)
  {
    for (int halo : {0, 8})
    {
      ComputeMode  cm{.mode = mode, .trim_storage = false};
      glm::ivec2   overlap{-1, -1};
      VirtualArray va = stitch_tiles_virtual(inputs,
                                             {64, 64},
                                             halo,
                                             cm,
                                             StorageMode::VA_RAM,
                                             false,
                                             1e-3f,
                                             0.5f,
                                             &overlap);

      ASSERT_FALSE(va.empty());
      EXPECT_EQ(overlap, glm::ivec2(6, 10));
      EXPECT_EQ(va.shape, shape);

      const Array materialized = va.to_array(cm);
      EXPECT_EQ(materialized.shape, shape);
      EXPECT_LT(max_abs_diff(materialized, monolithic), 1e-6f);
      EXPECT_LT(max_abs_diff(materialized, ref), 1e-6f);
    }
  }

  // invalid input returns empty VirtualArray
  ComputeMode  cm{.mode = ForEachMode::VA_DISTRIBUTED};
  VirtualArray bad_va = stitch_tiles_virtual({}, {64, 64}, 0, cm);
  EXPECT_TRUE(bad_va.empty());
}

TEST(TileStitching, SingleRowAndInvalidParams)
{
  const glm::ivec2 shape{150, 64};
  const Array      ref = noise_fbm(NoiseType::PERLIN, shape, {3.f, 2.f}, 11);

  std::vector<TileInput> inputs;
  auto storage = slice_with_overlap(ref, {3, 1}, {5, 0}, inputs);

  glm::ivec2  overlap{-1, -1};
  const Array out = stitch_tiles(inputs, false, 1e-3f, 0.5f, &overlap);

  EXPECT_EQ(overlap, glm::ivec2(5, 0));
  EXPECT_EQ(out.shape, shape);
  EXPECT_LT(max_abs_diff(out, ref), 1e-6f);

  // invalid tolerance / ratio
  EXPECT_EQ(stitch_tiles(inputs, false, -0.1f, 0.5f).shape, glm::ivec2(0, 0));
  EXPECT_EQ(stitch_tiles(inputs, false, 1e-3f, 0.f).shape, glm::ivec2(0, 0));
}
