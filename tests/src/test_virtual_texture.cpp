#include <filesystem>
#include <utility>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "highmap/colormaps.hpp"
#include "highmap/internal/assert.hpp"
#include "highmap/virtual_array/virtual_texture.hpp"

#include <gtest/gtest.h>

using namespace hmap;

TEST(VirtualTextureTest, ConstructionAndChannels)
{
  glm::ivec2 shape{48, 48};
  glm::ivec2 tile_shape{16, 16};
  int        halo = 2;

  VirtualTexture tex(shape, tile_shape, halo, 4, StorageMode::VA_RAM);

  EXPECT_EQ(tex.shape, shape);
  EXPECT_EQ(tex.tile_shape, tile_shape);
  EXPECT_EQ(tex.halo, halo);
  EXPECT_EQ(tex.channels(), 4);
  EXPECT_EQ(tex.channels_ptr().size(), 4);

  ComputeMode cm{.mode = ForEachMode::VA_SEQUENTIAL};
  tex.fill(1.0f, cm);

  for (int c = 0; c < 4; ++c)
  {
    EXPECT_FLOAT_EQ(tex.channel(c).mean(cm), 1.0f);
  }

  tex.fill(3, 0.5f, cm);
  EXPECT_FLOAT_EQ(tex.channel(3).mean(cm), 0.5f);
}

TEST(VirtualTextureTest, TextureRoundTrip)
{
  glm::ivec2     shape{32, 32};
  VirtualTexture tex(shape, {16, 16}, 2, 3, StorageMode::VA_RAM);
  ComputeMode    cm{.mode = ForEachMode::VA_SEQUENTIAL};

  tex.channel(0).fill(0.1f, cm);
  tex.channel(1).fill(0.5f, cm);
  tex.channel(2).fill(0.9f, cm);

  Texture t = tex.to_texture(shape, cm);
  EXPECT_EQ(t.shape, shape);
  EXPECT_EQ(t.num_channels(), 3);
  EXPECT_NEAR(t[0].mean(), 0.1f, 1e-5f);
  EXPECT_NEAR(t[1].mean(), 0.5f, 1e-5f);
  EXPECT_NEAR(t[2].mean(), 0.9f, 1e-5f);
}

TEST(VirtualTextureTest, ChannelConversion)
{
  glm::ivec2     shape{32, 32};
  VirtualTexture tex3(shape, {16, 16}, 2, 3, StorageMode::VA_RAM);
  ComputeMode    cm{.mode = ForEachMode::VA_SEQUENTIAL};
  tex3.fill(0.25f, cm);

  VirtualTexture tex4 = convert_texture_channels(tex3, 4, 1.0f, cm);
  EXPECT_EQ(tex4.channels(), 4);
  EXPECT_FLOAT_EQ(tex4.channel(0).mean(cm), 0.25f);
  EXPECT_FLOAT_EQ(tex4.channel(1).mean(cm), 0.25f);
  EXPECT_FLOAT_EQ(tex4.channel(2).mean(cm), 0.25f);
  EXPECT_FLOAT_EQ(tex4.channel(3).mean(cm), 1.0f);
}

TEST(VirtualTextureTest, MemoryFootprintAndTrim)
{
  glm::ivec2     shape{32, 32};
  VirtualTexture tex(shape, {16, 16}, 2, 4, StorageMode::VA_DISK_LRU_FULL);
  ComputeMode    cm{.mode = ForEachMode::VA_SEQUENTIAL};

  tex.fill(1.0f, cm);
  EXPECT_GT(tex.live_memory_bytes(), 0);

  tex.trim_storage();
  EXPECT_EQ(tex.live_memory_bytes(), 0);
}

TEST(VirtualTextureTest, SyncOverlapBuffers)
{
  glm::ivec2     shape{32, 16};
  glm::ivec2     tile_shape{16, 16};
  int            halo = 2;
  VirtualTexture tex(shape, tile_shape, halo, 2, StorageMode::VA_RAM);
  ComputeMode    cm{.mode = ForEachMode::VA_SEQUENTIAL};

  // Fill channel 0 tile 0 with 0.0f, tile 1 with 1.0f
  // Fill channel 1 tile 0 with 2.0f, tile 1 with 4.0f
  for_each_tile(
      tex,
      [&](std::vector<Array *> &chs, const UvTile &region)
      {
        if (region.key.tx == 0)
        {
          *chs[0] = 0.0f;
          *chs[1] = 2.0f;
        }
        else
        {
          *chs[0] = 1.0f;
          *chs[1] = 4.0f;
        }
      },
      cm);

  tex.sync_overlap_buffers(SyncOperation::Average);

  for (int c = 0; c < tex.channels(); ++c)
  {
    auto  &va = tex.channel(c);
    UvTile r0 = va.tile_region_from_tile_coords(0, 0);
    UvTile r1 = va.tile_region_from_tile_coords(1, 0);
    Array &t0 = va.storage->get_tile(r0);
    Array &t1 = va.storage->get_tile(r1);

    int   pbuf = t0.shape.x - 2 * halo;
    float expected = (c == 0) ? 0.5f : 3.0f;

    EXPECT_FLOAT_EQ(t0(pbuf, 0), expected);
    EXPECT_FLOAT_EQ(t1(0, 0), expected);

    va.storage->release_tile(r0);
    va.storage->release_tile(r1);
  }
}

TEST(VirtualTextureTest, ColorizeTiledMatchesNonTiled)
{
  const glm::ivec2 shape{64, 64};
  const glm::ivec2 tile_shape{32, 32};
  const int        halo = 4;

  Array level(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      level(i, j) = float(i + j * shape.x) / float(shape.x * shape.y - 1);

  Texture expected =
      colorize(level, 0.f, 1.f, Cmap::VIRIDIS, false, false, nullptr);

  ComputeMode cm{.mode = ForEachMode::VA_DISTRIBUTED};

  VirtualArray va_level(shape, tile_shape, halo, StorageMode::VA_RAM);
  va_level.from_array(level, cm);

  VirtualTexture va_tex(shape, tile_shape, halo, 3, StorageMode::VA_RAM);

  for_each_tile(
      {&va_level},
      {&va_tex.channel(0), &va_tex.channel(1), &va_tex.channel(2)},
      [](std::vector<const Array *> p_in,
         std::vector<Array *>       p_out,
         const UvTile &)
      {
        Texture tile_tex =
            colorize(*p_in[0], 0.f, 1.f, Cmap::VIRIDIS, false, false, nullptr);
        for (int c = 0; c < 3; ++c)
          *p_out[c] = tile_tex.channel(c);
      },
      cm);

  for (int c = 0; c < 3; ++c)
  {
    Array result = va_tex.channel(c).to_array(cm);
    EXPECT_TRUE(assert_almost_equal(result, expected.channel(c), 1e-5f));
  }
}

TEST(VirtualTextureTest, ColorizeBivariateTiledMatchesNonTiled)
{
  const glm::ivec2 shape{64, 64};
  const glm::ivec2 tile_shape{32, 32};
  const int        halo = 4;

  Array a1(shape);
  Array a2(shape);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      a1(i, j) = float(i) / float(shape.x - 1);
      a2(i, j) = float(j) / float(shape.y - 1);
    }

  const std::vector<float>     pos1{0.f, 1.f};
  const std::vector<float>     pos2{0.f, 1.f};
  const std::vector<glm::vec3> col1{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}};
  const std::vector<glm::vec3> col2{{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}};

  Texture expected = colorize_bivariate(a1,
                                        a2,
                                        {0.f, 1.f},
                                        {0.f, 1.f},
                                        pos1,
                                        pos2,
                                        col1,
                                        col2,
                                        MixMethod::MM_SQRT_AVG,
                                        false,
                                        false,
                                        nullptr,
                                        nullptr);

  ComputeMode  cm{.mode = ForEachMode::VA_DISTRIBUTED};
  VirtualArray va_a1(shape, tile_shape, halo, StorageMode::VA_RAM);
  VirtualArray va_a2(shape, tile_shape, halo, StorageMode::VA_RAM);
  va_a1.from_array(a1, cm);
  va_a2.from_array(a2, cm);

  VirtualTexture va_tex(shape, tile_shape, halo, 3, StorageMode::VA_RAM);

  for_each_tile(
      {&va_a1, &va_a2},
      {&va_tex.channel(0), &va_tex.channel(1), &va_tex.channel(2)},
      [&](std::vector<const Array *> p_in,
          std::vector<Array *>       p_out,
          const UvTile &)
      {
        Texture tile_tex = colorize_bivariate(*p_in[0],
                                              *p_in[1],
                                              {0.f, 1.f},
                                              {0.f, 1.f},
                                              pos1,
                                              pos2,
                                              col1,
                                              col2,
                                              MixMethod::MM_SQRT_AVG,
                                              false,
                                              false,
                                              nullptr,
                                              nullptr);
        for (int c = 0; c < 3; ++c)
          *p_out[c] = tile_tex.channel(c);
      },
      cm);

  for (int c = 0; c < 3; ++c)
  {
    Array result = va_tex.channel(c).to_array(cm);
    EXPECT_TRUE(assert_almost_equal(result, expected.channel(c), 1e-5f));
  }
}

TEST(VirtualTextureTest, LuminanceTiledMatchesNonTiled)
{
  const glm::ivec2 shape{64, 64};
  const glm::ivec2 tile_shape{32, 32};
  const int        halo = 4;

  Texture tex(shape, 3);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      tex.channel(0)(i, j) = float(i) / float(shape.x - 1);
      tex.channel(1)(i, j) = float(j) / float(shape.y - 1);
      tex.channel(2)(i, j) = 0.5f;
    }

  Array expected = luminance(tex);

  ComputeMode    cm{.mode = ForEachMode::VA_DISTRIBUTED};
  VirtualTexture va_tex(shape, tile_shape, halo, 3, StorageMode::VA_RAM);
  va_tex.from_arrays({&tex.channel(0), &tex.channel(1), &tex.channel(2)}, cm);

  VirtualArray va_lum(shape, tile_shape, halo, StorageMode::VA_RAM);

  for_each_tile(
      {&va_tex.channel(0), &va_tex.channel(1), &va_tex.channel(2)},
      {&va_lum},
      [](std::vector<const Array *> p_in,
         std::vector<Array *>       p_out,
         const UvTile &)
      {
        Texture tile_tex(p_in[0]->shape, 3);
        for (int c = 0; c < 3; ++c)
          tile_tex.channel(c) = *p_in[c];
        *p_out[0] = luminance(tile_tex);
      },
      cm);

  Array result = va_lum.to_array(cm);
  EXPECT_TRUE(assert_almost_equal(result, expected, 1e-5f));
}

TEST(VirtualTextureTest, MixTiledMatchesNonTiled)
{
  const glm::ivec2 shape{64, 64};
  const glm::ivec2 tile_shape{32, 32};
  const int        halo = 4;

  Texture t1(shape, 4);
  Texture t2(shape, 4);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      float u = float(i) / float(shape.x - 1);
      float v = float(j) / float(shape.y - 1);
      t1.channel(0)(i, j) = u;
      t1.channel(1)(i, j) = 0.2f;
      t1.channel(2)(i, j) = 0.8f;
      t1.channel(3)(i, j) = 1.0f;
      t2.channel(0)(i, j) = 0.3f;
      t2.channel(1)(i, j) = v;
      t2.channel(2)(i, j) = 0.4f;
      t2.channel(3)(i, j) = 1.0f;
    }

  Texture expected = mix(t1, t2, MixMethod::MM_LINEAR);

  ComputeMode    cm{.mode = ForEachMode::VA_DISTRIBUTED};
  VirtualTexture va_t1(shape, tile_shape, halo, 4, StorageMode::VA_RAM);
  VirtualTexture va_t2(shape, tile_shape, halo, 4, StorageMode::VA_RAM);
  va_t1.from_arrays(
      {&t1.channel(0), &t1.channel(1), &t1.channel(2), &t1.channel(3)},
      cm);
  va_t2.from_arrays(
      {&t2.channel(0), &t2.channel(1), &t2.channel(2), &t2.channel(3)},
      cm);

  VirtualTexture va_out(shape, tile_shape, halo, 4, StorageMode::VA_RAM);

  for_each_tile(
      {&va_t1.channel(0),
       &va_t1.channel(1),
       &va_t1.channel(2),
       &va_t1.channel(3),
       &va_t2.channel(0),
       &va_t2.channel(1),
       &va_t2.channel(2),
       &va_t2.channel(3)},
      {&va_out.channel(0),
       &va_out.channel(1),
       &va_out.channel(2),
       &va_out.channel(3)},
      [](std::vector<const Array *> p_in,
         std::vector<Array *>       p_out,
         const UvTile &)
      {
        Texture tile_t1(p_in[0]->shape, 4);
        Texture tile_t2(p_in[0]->shape, 4);
        for (int c = 0; c < 4; ++c)
        {
          tile_t1.channel(c) = *p_in[c];
          tile_t2.channel(c) = *p_in[c + 4];
        }
        Texture tile_out = mix(tile_t1, tile_t2, MixMethod::MM_LINEAR);
        for (int c = 0; c < 4; ++c)
          *p_out[c] = tile_out.channel(c);
      },
      cm);

  for (int c = 0; c < 4; ++c)
  {
    Array result = va_out.channel(c).to_array(cm);
    EXPECT_TRUE(assert_almost_equal(result, expected.channel(c), 1e-5f));
  }
}

TEST(VirtualTextureTest, MixNormalMapTiledMatchesNonTiled)
{
  const glm::ivec2 shape{64, 64};
  const glm::ivec2 tile_shape{32, 32};
  const int        halo = 4;

  Texture n_base(shape, 3);
  Texture n_detail(shape, 3);
  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
    {
      n_base.channel(0)(i, j) = 0.5f;
      n_base.channel(1)(i, j) = 0.5f;
      n_base.channel(2)(i, j) = 1.0f;
      n_detail.channel(0)(i, j) = 0.6f;
      n_detail.channel(1)(i, j) = 0.4f;
      n_detail.channel(2)(i, j) = 0.9f;
    }

  Texture expected = mix_normal_map(n_base,
                                    n_detail,
                                    0.5f,
                                    NormalMapBlendingMethod::NMAP_LINEAR);

  ComputeMode    cm{.mode = ForEachMode::VA_DISTRIBUTED};
  VirtualTexture va_base(shape, tile_shape, halo, 3, StorageMode::VA_RAM);
  VirtualTexture va_detail(shape, tile_shape, halo, 3, StorageMode::VA_RAM);
  va_base.from_arrays(
      {&n_base.channel(0), &n_base.channel(1), &n_base.channel(2)},
      cm);
  va_detail.from_arrays(
      {&n_detail.channel(0), &n_detail.channel(1), &n_detail.channel(2)},
      cm);

  VirtualTexture va_out(shape, tile_shape, halo, 3, StorageMode::VA_RAM);

  for_each_tile(
      {&va_base.channel(0),
       &va_base.channel(1),
       &va_base.channel(2),
       &va_detail.channel(0),
       &va_detail.channel(1),
       &va_detail.channel(2)},
      {&va_out.channel(0), &va_out.channel(1), &va_out.channel(2)},
      [](std::vector<const Array *> p_in,
         std::vector<Array *>       p_out,
         const UvTile &)
      {
        Texture tile_base(p_in[0]->shape, 3);
        Texture tile_detail(p_in[0]->shape, 3);
        for (int c = 0; c < 3; ++c)
        {
          tile_base.channel(c) = *p_in[c];
          tile_detail.channel(c) = *p_in[c + 3];
        }
        Texture tile_out = mix_normal_map(tile_base,
                                          tile_detail,
                                          0.5f,
                                          NormalMapBlendingMethod::NMAP_LINEAR);
        for (int c = 0; c < 3; ++c)
          *p_out[c] = tile_out.channel(c);
      },
      cm);

  for (int c = 0; c < 3; ++c)
  {
    Array result = va_out.channel(c).to_array(cm);
    EXPECT_TRUE(assert_almost_equal(result, expected.channel(c), 1e-5f));
  }
}

TEST(VirtualTextureTest, DefaultAndInvalidConstructionGuards)
{
  ComputeMode cm{.mode = ForEachMode::VA_SEQUENTIAL};

  VirtualTexture empty_vt;
  EXPECT_TRUE(empty_vt.empty());
  EXPECT_EQ(empty_vt.channels(), 0);
  EXPECT_EQ(empty_vt.live_tile_count(), 0u);
  EXPECT_EQ(empty_vt.live_memory_bytes(), 0u);
  EXPECT_TRUE(empty_vt.to_raw(cm).empty());
  EXPECT_TRUE(empty_vt.to_img_8bit({16, 16}, cm).empty());

  int calls = 0;
  for_each_tile(
      empty_vt,
      [&](std::vector<Array *> &, const UvTile &) { ++calls; },
      cm);
  for_each_pixel(
      empty_vt,
      [&](std::vector<float> &, int, int, const UvTile &) { ++calls; },
      cm);
  EXPECT_EQ(calls, 0);

  VirtualTexture zero_ch({16, 16}, {8, 8}, 0, 0, StorageMode::VA_RAM);
  EXPECT_TRUE(zero_ch.empty());

  VirtualTexture neg_ch({16, 16}, {8, 8}, 0, -2, StorageMode::VA_RAM);
  EXPECT_TRUE(neg_ch.empty());

  VirtualTexture null_proto({16, 16}, {8, 8}, 0, 3, nullptr);
  EXPECT_EQ(null_proto.channels(), 3);
  null_proto.fill(0.5f, cm);
  null_proto.fill(-1, 1.f, cm);
  null_proto.fill(99, 1.f, cm);
  EXPECT_FLOAT_EQ(null_proto.channel(0).mean(cm), 0.5f);
  EXPECT_FLOAT_EQ(null_proto.channel(1).mean(cm), 0.5f);
  EXPECT_FLOAT_EQ(null_proto.channel(2).mean(cm), 0.5f);
}

TEST(VirtualTextureTest, CopyFromConstAndEmptyDataFlag)
{
  const glm::ivec2 shape{32, 32};
  const glm::ivec2 tile_shape{16, 16};
  ComputeMode      cm{.mode = ForEachMode::VA_SEQUENTIAL};

  for (auto mode : {StorageMode::VA_RAM, StorageMode::VA_DISK_LRU_STREAM})
  {
    VirtualTexture src(shape, tile_shape, 2, 3, mode);
    src.fill(0.75f, cm);

    VirtualTexture dst_empty;
    dst_empty.copy_from(std::as_const(src), cm, false);
    EXPECT_EQ(dst_empty.live_tile_count(), 0u);
    for (int c = 0; c < 3; ++c)
      EXPECT_FLOAT_EQ(dst_empty.channel(c).mean(cm), 0.f);

    VirtualTexture dst_full;
    dst_full.copy_from(std::as_const(src), cm, true);
    for (int c = 0; c < 3; ++c)
      EXPECT_FLOAT_EQ(dst_full.channel(c).mean(cm), 0.75f);

    src.fill(0.1f, cm);
    for (int c = 0; c < 3; ++c)
      EXPECT_FLOAT_EQ(dst_full.channel(c).mean(cm), 0.75f);
  }
}

TEST(VirtualTextureTest, ToRawMatchesTexture)
{
  const glm::ivec2 shape{32, 24};
  const glm::ivec2 tile_shape{16, 12};

  for (int nch : {3, 4})
  {
    Texture src(shape, nch);
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
        for (int c = 0; c < nch; ++c)
          src.channel(c)(i, j) = float(i + j * 2 + c * 100) / 100.f;

    std::vector<const Array *> ptrs;
    for (int c = 0; c < nch; ++c)
      ptrs.push_back(&src.channel(c));

    for (auto storage : {StorageMode::VA_RAM, StorageMode::VA_DISK_LRU_STREAM})
    {
      VirtualTexture vt(shape, tile_shape, 2, nch, storage);
      vt.from_arrays(ptrs, {.mode = ForEachMode::VA_SEQUENTIAL});

      for (auto mode : {ForEachMode::VA_SEQUENTIAL,
                        ForEachMode::VA_DISTRIBUTED,
                        ForEachMode::VA_SINGLE_ARRAY})
      {
        ComputeMode cm{.mode = mode};
        for (bool flip_y : {false, true})
        {
          std::vector<float> got = vt.to_raw(cm, flip_y);
          ASSERT_EQ(got.size(),
                    static_cast<size_t>(shape.x) * shape.y * nch);

          size_t idx = 0;
          for (int j = 0; j < shape.y; ++j)
          {
            const int sy = flip_y ? (shape.y - 1 - j) : j;
            for (int i = 0; i < shape.x; ++i)
              for (int c = 0; c < nch; ++c)
                EXPECT_FLOAT_EQ(got[idx++], src(i, sy, c));
          }
        }
      }
    }
  }
}

TEST(VirtualTextureTest, ToImg8BitMatchesTexture)
{
  const glm::ivec2 shape{32, 24};
  const glm::ivec2 tile_shape{16, 12};

  for (int nch : {3, 4})
  {
    Texture src(shape, nch);
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
        for (int c = 0; c < nch; ++c)
          src.channel(c)(i, j) = -0.2f +
                                 1.4f * float(i + j + c * 3) /
                                     float(shape.x + shape.y + 12);

    std::vector<const Array *> ptrs;
    for (int c = 0; c < nch; ++c)
      ptrs.push_back(&src.channel(c));

    for (auto storage : {StorageMode::VA_RAM, StorageMode::VA_DISK_LRU_STREAM})
    {
      VirtualTexture vt(shape, tile_shape, 2, nch, storage);
      vt.from_arrays(ptrs, {.mode = ForEachMode::VA_SEQUENTIAL});

      for (glm::ivec2 img_shape : {shape, glm::ivec2{20, 15}, glm::ivec2{50, 40}})
      {
        for (auto mode : {ForEachMode::VA_SEQUENTIAL,
                          ForEachMode::VA_DISTRIBUTED,
                          ForEachMode::VA_SINGLE_ARRAY})
        {
          ComputeMode cm{.mode = mode};
          for (bool flip_y : {false, true})
          {
            std::vector<uint8_t> got = vt.to_img_8bit(img_shape, cm, flip_y);
            std::vector<uint8_t> ref = vt.to_texture(img_shape, cm)
                                           .to_img_8bit(flip_y);
            EXPECT_EQ(got, ref);
          }
        }
      }
    }
  }
}

TEST(VirtualTextureTest, ToPngMatchesTexture)
{
  const glm::ivec2 shape{32, 24};
  const glm::ivec2 tile_shape{16, 12};
  ComputeMode      cm{.mode = ForEachMode::VA_DISTRIBUTED};

  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
  const std::string           path_vt = (tmp_dir / "hm_vt_test_vt.png").string();
  const std::string           path_ref = (tmp_dir / "hm_vt_test_ref.png")
                                   .string();

  for (int nch : {3, 4})
  {
    Texture src(shape, nch);
    for (int j = 0; j < shape.y; ++j)
      for (int i = 0; i < shape.x; ++i)
        for (int c = 0; c < nch; ++c)
          src.channel(c)(i, j) = float((i * 7 + j * 13 + c * 29) % 101) /
                                 100.f;

    std::vector<const Array *> ptrs;
    for (int c = 0; c < nch; ++c)
      ptrs.push_back(&src.channel(c));

    VirtualTexture vt(shape, tile_shape, 2, nch, StorageMode::VA_RAM);
    vt.from_arrays(ptrs, cm);

    for (glm::ivec2 img_shape : {shape, glm::ivec2{20, 15}})
    {
      for (int depth : {CV_8U, CV_16U})
      {
        vt.to_png(img_shape, path_vt, cm, depth);
        vt.to_texture(img_shape, cm).to_png(path_ref, depth);

        cv::Mat img_vt = cv::imread(path_vt, cv::IMREAD_UNCHANGED);
        cv::Mat img_ref = cv::imread(path_ref, cv::IMREAD_UNCHANGED);

        ASSERT_FALSE(img_vt.empty());
        ASSERT_EQ(img_vt.size(), img_ref.size());
        ASSERT_EQ(img_vt.type(), img_ref.type());

        cv::Mat diff;
        cv::absdiff(img_vt, img_ref, diff);
        std::vector<cv::Mat> chs;
        cv::split(diff, chs);
        for (const auto &ch : chs)
          EXPECT_EQ(cv::countNonZero(ch), 0);
      }
    }
  }

  std::filesystem::remove(path_vt);
  std::filesystem::remove(path_ref);
}

TEST(VirtualTextureTest, ConvertTextureChannelsEdgeCases)
{
  const glm::ivec2 shape{32, 32};
  const glm::ivec2 tile_shape{16, 16};
  ComputeMode      cm_seq{.mode = ForEachMode::VA_SEQUENTIAL};

  // 0-channel source -> 3 channels filled
  VirtualTexture empty_src;
  VirtualTexture filled = convert_texture_channels(empty_src, 3, 0.5f, cm_seq);
  EXPECT_EQ(filled.channels(), 3);

  // 3 -> 1 and 4 -> 3
  VirtualTexture vt4(shape, tile_shape, 2, 4, StorageMode::VA_DISK_LRU_STREAM);
  vt4.fill(0, 0.1f, cm_seq);
  vt4.fill(1, 0.2f, cm_seq);
  vt4.fill(2, 0.3f, cm_seq);
  vt4.fill(3, 0.4f, cm_seq);

  ComputeMode    cm_sa{.mode = ForEachMode::VA_SINGLE_ARRAY, .stride = 2};
  VirtualTexture vt3 = convert_texture_channels(vt4, 3, 1.f, cm_sa);
  EXPECT_EQ(vt3.channels(), 3);
  EXPECT_FLOAT_EQ(vt3.channel(0).mean(cm_seq), 0.1f);
  EXPECT_FLOAT_EQ(vt3.channel(1).mean(cm_seq), 0.2f);
  EXPECT_FLOAT_EQ(vt3.channel(2).mean(cm_seq), 0.3f);

  VirtualTexture vt1 = convert_texture_channels(vt3, 1, 1.f, cm_seq);
  EXPECT_EQ(vt1.channels(), 1);
  EXPECT_FLOAT_EQ(vt1.channel(0).mean(cm_seq), 0.1f);
}

TEST(VirtualTextureTest, ForEachTileConstCommunicatorAndForEachPixel)
{
  const glm::ivec2 shape{32, 32};
  const glm::ivec2 tile_shape{16, 16};
  VirtualTexture   vt(shape, tile_shape, 0, 3, StorageMode::VA_RAM);
  ComputeMode      cm_init{.mode = ForEachMode::VA_SEQUENTIAL};
  vt.fill(1.0f, cm_init);

  for_each_pixel(
      vt,
      [](std::vector<float> &px, int, int, const UvTile &)
      {
        px[0] *= 2.0f;
        px[1] *= 3.0f;
        px[2] *= 4.0f;
      },
      cm_init);

  double check_sum = 0.0;
  for_each_pixel(
      std::as_const(vt),
      [&](const std::vector<float> &px, int, int, const UvTile &)
      { check_sum += px[0] + px[1] + px[2]; },
      cm_init);
  EXPECT_DOUBLE_EQ(check_sum, 9.0 * 32.0 * 32.0);

  for (auto mode : {ForEachMode::VA_SEQUENTIAL, ForEachMode::VA_DISTRIBUTED})
  {
    ComputeMode cm{.mode = mode};
    float       global_sum = 0.f;
    for_each_tile(
        std::as_const(vt),
        [&](const std::vector<const Array *> &in,
            const UvTile &,
            ICommunicator &comm)
        {
          float local_s = in[0]->sum();
          float total_s = comm.all_reduce(local_s, ReduceOp::Sum);
          if (comm.rank() == 0) global_sum = total_s;
        },
        cm);
    EXPECT_FLOAT_EQ(global_sum, 2.0f * 32.f * 32.f);
  }
}
