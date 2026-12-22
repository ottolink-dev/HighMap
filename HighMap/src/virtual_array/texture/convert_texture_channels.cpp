/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <memory>
#include <stdexcept>

#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/virtual_array.hpp"
#include "highmap/virtual_array/virtual_texture.hpp"

namespace hmap
{

VirtualTexture convert_texture_channels(const VirtualTexture &src,
                                        int                   dst_channels,
                                        float                 fill_value,
                                        const ComputeMode    &cm)
{
  if (dst_channels <= 0)
    throw std::runtime_error("convert_texture_channels: invalid channel count");

  const int src_channels = src.channels();
  const int copy_channels = std::min(src_channels, dst_channels);

  std::unique_ptr<TileStorage> proto;
  if (src_channels > 0 && src.channel(0).storage)
    proto = src.channel(0).storage->clone_empty();
  else
    proto = make_storage(src.shape, src.tile_shape, StorageMode::VA_RAM);

  VirtualTexture dst(src.shape,
                     src.tile_shape,
                     src.halo,
                     dst_channels,
                     std::move(proto));

  for (int c = 0; c < copy_channels; ++c)
    dst.channel(c).copy_from(src.channel(c), cm, true);

  for (int c = copy_channels; c < dst_channels; ++c)
    dst.channel(c).fill(fill_value, cm);

  return dst;
}

} // namespace hmap
