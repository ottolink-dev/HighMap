/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#pragma once

template <typename Func>
void for_each_tile(VirtualTexture &tex, Func &&func, const ComputeMode &cm)
{
  if (tex.empty()) return;

  std::vector<VirtualArray *> p_vas = tex.channels_ptr();

  constexpr bool uses_comm = std::is_invocable_v<Func,
                                                 std::vector<Array *> &,
                                                 const UvTile &,
                                                 ICommunicator &>;

  if constexpr (uses_comm)
  {
    for_each_tile(
        {},
        p_vas,
        [&](const std::vector<const Array *> &,
            std::vector<Array *> &out,
            const UvTile         &region,
            ICommunicator        &comm) { func(out, region, comm); },
        cm);
  }
  else
  {
    for_each_tile(
        {},
        p_vas,
        [&](const std::vector<const Array *> &,
            std::vector<Array *> &out,
            const UvTile         &region) { func(out, region); },
        cm);
  }
}

template <typename Func>
void for_each_tile(const VirtualTexture &tex,
                   Func                &&func,
                   const ComputeMode    &cm)
{
  if (tex.empty()) return;

  std::vector<const VirtualArray *> p_vas = tex.channels_ptr();

  constexpr bool uses_comm =
      std::is_invocable_v<Func,
                          const std::vector<const Array *> &,
                          const UvTile &,
                          ICommunicator &>;

  if constexpr (uses_comm)
  {
    for_each_tile(
        p_vas,
        {},
        [&](const std::vector<const Array *> &in,
            std::vector<Array *> &,
            const UvTile  &region,
            ICommunicator &comm) { func(in, region, comm); },
        cm);
  }
  else
  {
    for_each_tile(
        p_vas,
        {},
        [&](const std::vector<const Array *> &in,
            std::vector<Array *> &,
            const UvTile &region) { func(in, region); },
        cm);
  }
}

template <typename Func>
void for_each_pixel(VirtualTexture &tex, Func &&func, const ComputeMode &cm)
{
  if (tex.empty()) return;

  for_each_tile(
      tex,
      [&](std::vector<Array *> &chs, const UvTile &region)
      {
        const int w = region.shape.x;
        const int h = region.shape.y;
        const int c = static_cast<int>(chs.size());

        std::vector<float>   px(static_cast<size_t>(c));
        std::vector<float *> rows(static_cast<size_t>(c));

        for (int y = 0; y < h; ++y)
        {
          for (int k = 0; k < c; ++k)
            rows[k] = &(*chs[k])(0, y);

          for (int x = 0; x < w; ++x)
          {
            for (int k = 0; k < c; ++k)
              px[k] = rows[k][x];

            func(px, x, y, region);

            for (int k = 0; k < c; ++k)
              rows[k][x] = px[k];
          }
        }
      },
      cm);
}

template <typename Func>
void for_each_pixel(const VirtualTexture &tex,
                    Func                &&func,
                    const ComputeMode    &cm)
{
  if (tex.empty()) return;

  for_each_tile(
      tex,
      [&](const std::vector<const Array *> &chs, const UvTile &region)
      {
        const int w = region.shape.x;
        const int h = region.shape.y;
        const int c = static_cast<int>(chs.size());

        std::vector<float>         px(static_cast<size_t>(c));
        std::vector<const float *> rows(static_cast<size_t>(c));

        for (int y = 0; y < h; ++y)
        {
          for (int k = 0; k < c; ++k)
            rows[k] = &(*chs[k])(0, y);

          for (int x = 0; x < w; ++x)
          {
            for (int k = 0; k < c; ++k)
              px[k] = rows[k][x];

            func(px, x, y, region);
          }
        }
      },
      cm);
}
