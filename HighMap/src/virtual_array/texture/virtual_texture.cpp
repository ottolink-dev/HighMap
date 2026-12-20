/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "highmap/array.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/profiling.hpp"
#include "highmap/texture.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/virtual_array.hpp"
#include "highmap/virtual_array/virtual_texture.hpp"

namespace hmap
{

namespace
{

ComputeMode texture_tiled_compute_mode(const VirtualTexture &vt,
                                       const ComputeMode    &cm)
{
  if (cm.mode != ForEachMode::VA_SINGLE_ARRAY) return cm;

  ComputeMode out = cm;
  bool        low_mem = false;

  for (int c = 0; c < vt.channels(); ++c)
  {
    const auto  &va = vt.channel(c);
    const size_t n_tiles = static_cast<size_t>(va.get_ntiles());
    if (va.storage && va.storage->max_live_tiles() < n_tiles)
    {
      low_mem = true;
      break;
    }
  }

  out.mode = low_mem ? ForEachMode::VA_SEQUENTIAL : ForEachMode::VA_DISTRIBUTED;
  out.stride = 1;
  return out;
}

template <typename DstT, typename QuantizeFn, size_t MaxCh>
void rasterize_tiles_interleaved(const VirtualTexture          &vt,
                                 const glm::ivec2              &dst_shape,
                                 const ComputeMode             &cm,
                                 bool                           flip_y,
                                 const std::array<int, MaxCh>  &ch_map,
                                 DstT                          *out_data,
                                 QuantizeFn                   &&quantize)
{
  const int    nch = vt.channels();
  const size_t nch_u = static_cast<size_t>(nch);
  const size_t dst_nx = static_cast<size_t>(dst_shape.x);
  const bool   same_shape = (dst_shape == vt.shape);

  auto lambda = [&](const std::vector<const Array *> &tiles,
                    const UvTile                     &region)
  {
    const glm::ivec2  ij0 = region.global_offset();
    const glm::ivec4 &b = region.halo;

    if (same_shape)
    {
      const int ni = region.shape.x - b.x - b.y;
      const int j_start = b.z;
      const int j_end = region.shape.y - b.w;

      if (ni <= 0 || j_end <= j_start) return;

      const int gx0 = ij0.x + b.x;

      for (int j = j_start; j < j_end; ++j)
      {
        const int   gy = ij0.y + j;
        const int   dst_y = flip_y ? (dst_shape.y - 1 - gy) : gy;
        DstT       *dst = out_data +
                    (static_cast<size_t>(dst_y) * dst_nx +
                     static_cast<size_t>(gx0)) *
                        nch_u;

        if (nch == 4)
        {
          const float *c0 = &(*tiles[ch_map[0]])(b.x, j);
          const float *c1 = &(*tiles[ch_map[1]])(b.x, j);
          const float *c2 = &(*tiles[ch_map[2]])(b.x, j);
          const float *c3 = &(*tiles[ch_map[3]])(b.x, j);

          for (int i = 0; i < ni; ++i)
          {
            dst[4 * i + 0] = quantize(c0[i]);
            dst[4 * i + 1] = quantize(c1[i]);
            dst[4 * i + 2] = quantize(c2[i]);
            dst[4 * i + 3] = quantize(c3[i]);
          }
        }
        else if (nch == 3)
        {
          const float *c0 = &(*tiles[ch_map[0]])(b.x, j);
          const float *c1 = &(*tiles[ch_map[1]])(b.x, j);
          const float *c2 = &(*tiles[ch_map[2]])(b.x, j);

          for (int i = 0; i < ni; ++i)
          {
            dst[3 * i + 0] = quantize(c0[i]);
            dst[3 * i + 1] = quantize(c1[i]);
            dst[3 * i + 2] = quantize(c2[i]);
          }
        }
        else
        {
          std::vector<const float *> rows(nch_u);
          for (int c = 0; c < nch; ++c)
            rows[static_cast<size_t>(c)] = &(*tiles[ch_map[c]])(b.x, j);

          for (int i = 0; i < ni; ++i)
            for (int c = 0; c < nch; ++c)
              dst[static_cast<size_t>(i) * nch_u + static_cast<size_t>(c)] =
                  quantize(rows[static_cast<size_t>(c)][i]);
        }
      }
      return;
    }

    // Resized branch: compute interpolation tables once per tile and share
    // across all channels
    const int x0 = ij0.x + b.x;
    const int x1 = ij0.x + region.shape.x - b.y;
    const int y0 = ij0.y + b.z;
    const int y1 = ij0.y + region.shape.y - b.w;

    const float rx = (dst_shape.x > 1)
                         ? float(vt.shape.x - 1) / float(dst_shape.x - 1)
                         : 0.f;
    const float ry = (dst_shape.y > 1)
                         ? float(vt.shape.y - 1) / float(dst_shape.y - 1)
                         : 0.f;

    int ig0 = 0;
    int ig1 = 0;
    if (rx > 0.f)
    {
      ig0 = int(std::ceil(float(x0) / rx));
      ig1 = int(std::ceil(float(x1) / rx));
    }
    else if (region.key.tx == 0)
    {
      ig0 = 0;
      ig1 = dst_shape.x;
    }

    int jg0 = 0;
    int jg1 = 0;
    if (ry > 0.f)
    {
      jg0 = int(std::ceil(float(y0) / ry));
      jg1 = int(std::ceil(float(y1) / ry));
    }
    else if (region.key.ty == 0)
    {
      jg0 = 0;
      jg1 = dst_shape.y;
    }

    ig0 = std::clamp(ig0, 0, dst_shape.x);
    ig1 = std::clamp(ig1, 0, dst_shape.x);
    jg0 = std::clamp(jg0, 0, dst_shape.y);
    jg1 = std::clamp(jg1, 0, dst_shape.y);

    if (rx > 0.f && x1 == vt.shape.x) ig1 = dst_shape.x;
    if (ry > 0.f && y1 == vt.shape.y) jg1 = dst_shape.y;

    if (ig1 <= ig0 || jg1 <= jg0) return;

    const size_t       wn = static_cast<size_t>(ig1 - ig0);
    std::vector<int>   i_lo(wn);
    std::vector<int>   i_hi(wn);
    std::vector<float> tx(wn);

    for (int ig = ig0; ig < ig1; ++ig)
    {
      const size_t k = static_cast<size_t>(ig - ig0);
      const float  xs = std::clamp(float(ig) * rx - float(ij0.x),
                                   0.f,
                                   float(region.shape.x - 1));
      const int    lo = int(std::floor(xs));
      i_lo[k] = lo;
      i_hi[k] = std::min(lo + 1, region.shape.x - 1);
      tx[k] = xs - float(lo);
    }

    std::vector<const float *> row_lo(nch_u);
    std::vector<const float *> row_hi(nch_u);

    for (int jg = jg0; jg < jg1; ++jg)
    {
      const float ys = std::clamp(float(jg) * ry - float(ij0.y),
                                  0.f,
                                  float(region.shape.y - 1));
      const int   j_lo = int(std::floor(ys));
      const int   j_hi = std::min(j_lo + 1, region.shape.y - 1);
      const float ty = ys - float(j_lo);

      for (int c = 0; c < nch; ++c)
      {
        const Array &tile = *tiles[ch_map[c]];
        row_lo[static_cast<size_t>(c)] = &tile(0, j_lo);
        row_hi[static_cast<size_t>(c)] = &tile(0, j_hi);
      }

      const int dst_y = flip_y ? (dst_shape.y - 1 - jg) : jg;
      DstT     *dst = out_data +
                  (static_cast<size_t>(dst_y) * dst_nx +
                   static_cast<size_t>(ig0)) *
                      nch_u;

      for (size_t k = 0; k < wn; ++k)
      {
        const int   lo = i_lo[k];
        const int   hi = i_hi[k];
        const float u = tx[k];

        for (int c = 0; c < nch; ++c)
        {
          const float *rlo = row_lo[static_cast<size_t>(c)];
          const float *rhi = row_hi[static_cast<size_t>(c)];
          const float  v0 = rlo[lo] + u * (rlo[hi] - rlo[lo]);
          const float  v1 = rhi[lo] + u * (rhi[hi] - rhi[lo]);
          dst[k * nch_u + static_cast<size_t>(c)] = quantize(v0 + ty * (v1 - v0));
        }
      }
    }
  };

  for_each_tile(vt, lambda, cm);
}

} // namespace

VirtualTexture::VirtualTexture(glm::ivec2                   shape,
                               glm::ivec2                   tile_shape,
                               int                          halo,
                               int                          channels,
                               std::unique_ptr<TileStorage> storage_proto)
    : shape(shape), tile_shape(tile_shape), halo(halo)
{
  if (channels <= 0) return;

  arrays.reserve(static_cast<size_t>(channels));

  for (int c = 0; c < channels; ++c)
  {
    if (storage_proto)
    {
      arrays.emplace_back(shape,
                          tile_shape,
                          halo,
                          storage_proto->clone_empty());
    }
    else
    {
      arrays.emplace_back(shape, tile_shape, halo, StorageMode::VA_RAM);
    }
  }
}

VirtualTexture::VirtualTexture(glm::ivec2  shape,
                               glm::ivec2  tile_shape,
                               int         halo,
                               int         channels,
                               StorageMode storage_mode)
    : shape(shape), tile_shape(tile_shape), halo(halo)
{
  if (channels <= 0) return;

  arrays.reserve(static_cast<size_t>(channels));

  for (int c = 0; c < channels; ++c)
  {
    arrays.emplace_back(shape, tile_shape, halo, storage_mode);
  }
}

int VirtualTexture::channels() const
{
  return int(arrays.size());
}

VirtualArray &VirtualTexture::channel(int c)
{
  return arrays[c];
}

const VirtualArray &VirtualTexture::channel(int c) const
{
  return arrays[c];
}

std::vector<VirtualArray *> VirtualTexture::channels_ptr()
{
  std::vector<VirtualArray *> out;
  out.reserve(arrays.size());

  for (auto &a : arrays)
    out.push_back(&a);

  return out;
}

std::vector<const VirtualArray *> VirtualTexture::channels_ptr() const
{
  std::vector<const VirtualArray *> out;
  out.reserve(arrays.size());

  for (const auto &a : arrays)
    out.push_back(&a);

  return out;
}

void VirtualTexture::copy_from(const VirtualTexture &src,
                               const ComputeMode    &cm,
                               bool                  copy_src_data)
{
  if (this == &src) return;

  shape = src.shape;
  tile_shape = src.tile_shape;
  halo = src.halo;

  this->arrays.resize(static_cast<size_t>(src.channels()));

  for (int c = 0; c < this->channels(); ++c)
    this->channel(c).copy_from(src.channel(c), cm, copy_src_data);
}

bool VirtualTexture::empty() const
{
  return this->arrays.empty() || this->shape.x <= 0 || this->shape.y <= 0;
}

void VirtualTexture::fill(float value, const ComputeMode &cm)
{
  for (auto &va : this->get_arrays())
    va.fill(value, cm);
}

void VirtualTexture::fill(int c, float value, const ComputeMode &cm)
{
  if (c < 0 || c >= this->channels()) return;

  this->channel(c).fill(value, cm);
}

void VirtualTexture::sync_overlap_buffers(SyncOperation op)
{
  for (auto &va : this->get_arrays())
  {
    va.sync_overlap_buffers(op);
  }
}

void VirtualTexture::from_arrays(const std::vector<const Array *> &p_arrays,
                                 const ComputeMode                &cm)
{
  HMAP_PROFILE_ZONE("HighMap::VirtualTexture::from_arrays");
  if (this->empty()) return;
  if (!validate_non_empty(p_arrays, "Array pointer list")) return;

  const int nch = this->channels();

  if (nch != int(p_arrays.size()))
  {
    hmap::log::error("size mismatch between arrays and channels nb ({} != {})",
                     nch,
                     p_arrays.size());
    return;
  }

  for (int c = 0; c < nch; ++c)
    if (p_arrays[c]) this->channel(c).from_array(*p_arrays[c], cm);
}

std::vector<VirtualArray> &VirtualTexture::get_arrays()
{
  return this->arrays;
}

const std::vector<VirtualArray> &VirtualTexture::get_arrays() const
{
  return this->arrays;
}

size_t VirtualTexture::live_memory_bytes() const
{
  size_t bytes = 0;
  for (const auto &va : this->arrays)
    bytes += va.live_memory_bytes();
  return bytes;
}

size_t VirtualTexture::live_tile_count() const
{
  size_t count = 0;
  for (const auto &va : this->arrays)
    count += va.live_tile_count();
  return count;
}

std::vector<uint8_t> VirtualTexture::to_img_8bit(const glm::ivec2  &img_shape,
                                                 const ComputeMode &cm,
                                                 bool               flip_y) const
{
  HMAP_PROFILE_ZONE("HighMap::VirtualTexture::to_img_8bit");
  if (!validate_shape(img_shape) || this->empty()) return {};

  const int nch = this->channels();

  if (nch != 3 && nch != 4)
  {
    hmap::log::error("to_img_8bit supports only RGB or RGBA (got {})", nch);
    return {};
  }

  const size_t dst_nx = static_cast<size_t>(img_shape.x);
  const size_t dst_ny = static_cast<size_t>(img_shape.y);
  const size_t nch_u = static_cast<size_t>(nch);

  std::vector<uint8_t> out(dst_nx * dst_ny * nch_u);
  const ComputeMode    cm_tiled = texture_tiled_compute_mode(*this, cm);

  const std::array<int, 4> ch_map = {0, 1, 2, 3};
  rasterize_tiles_interleaved(
      *this,
      img_shape,
      cm_tiled,
      flip_y,
      ch_map,
      out.data(),
      [](float v) -> uint8_t
      { return static_cast<uint8_t>(std::clamp(255.f * v, 0.f, 255.f)); });

  return out;
}

void VirtualTexture::to_png(const glm::ivec2  &img_shape,
                            const std::string &fname,
                            const ComputeMode &cm,
                            int                depth) const
{
  HMAP_PROFILE_ZONE("HighMap::VirtualTexture::to_png");
  if (!validate_shape(img_shape) || this->empty()) return;

  const int nch = this->channels();

  if (nch != 3 && nch != 4)
  {
    hmap::log::error("PNG supports only RGB or RGBA (got {})", nch);
    return;
  }

  if (depth != CV_8U && depth != CV_16U)
  {
    hmap::log::error("PNG supports only CV_8U or CV_16U depth (got {})", depth);
    return;
  }

  const ComputeMode cm_tiled = texture_tiled_compute_mode(*this, cm);
  const int         mat_type = (depth == CV_8U) ? CV_MAKETYPE(CV_8U, nch)
                                                : CV_MAKETYPE(CV_16U, nch);
  cv::Mat           mat(img_shape.y, img_shape.x, mat_type);

  // OpenCV expects BGR / BGRA channel order and top-down rows
  const std::array<int, 4> bgr_map = {2, 1, 0, 3};

  if (depth == CV_8U)
  {
    rasterize_tiles_interleaved(
        *this,
        img_shape,
        cm_tiled,
        true,
        bgr_map,
        mat.ptr<uint8_t>(0),
        [](float v) -> uint8_t { return cv::saturate_cast<uint8_t>(v * 255.f); });
  }
  else
  {
    rasterize_tiles_interleaved(
        *this,
        img_shape,
        cm_tiled,
        true,
        bgr_map,
        mat.ptr<uint16_t>(0),
        [](float v) -> uint16_t
        { return cv::saturate_cast<uint16_t>(v * 65535.f); });
  }

  cv::imwrite(fname, mat);
}

void VirtualTexture::to_png(const std::string &fname,
                            const ComputeMode &cm,
                            int                depth) const
{
  this->to_png(this->shape, fname, cm, depth);
}

std::vector<float> VirtualTexture::to_raw(const ComputeMode &cm,
                                          bool               flip_y) const
{
  HMAP_PROFILE_ZONE("HighMap::VirtualTexture::to_raw");
  if (this->empty()) return {};

  const int    nch = this->channels();
  const size_t nx = static_cast<size_t>(this->shape.x);
  const size_t ny = static_cast<size_t>(this->shape.y);
  const size_t nch_u = static_cast<size_t>(nch);

  std::vector<float> raw(nx * ny * nch_u);
  const ComputeMode  cm_tiled = texture_tiled_compute_mode(*this, cm);

  auto lambda = [&](const std::vector<const Array *> &tiles,
                    const UvTile                     &region)
  {
    const glm::ivec2  ij0 = region.global_offset();
    const glm::ivec4 &b = region.halo;
    const int         ni = region.shape.x - b.x - b.y;
    const int         j_start = b.z;
    const int         j_end = region.shape.y - b.w;

    if (ni <= 0 || j_end <= j_start) return;

    const int gx0 = ij0.x + b.x;

    for (int j = j_start; j < j_end; ++j)
    {
      const int    gy = ij0.y + j;
      const int    dst_y = flip_y ? (this->shape.y - 1 - gy) : gy;
      float       *dst = &raw[(static_cast<size_t>(dst_y) * nx +
                         static_cast<size_t>(gx0)) *
                        nch_u];

      if (nch == 4)
      {
        const float *c0 = &(*tiles[0])(b.x, j);
        const float *c1 = &(*tiles[1])(b.x, j);
        const float *c2 = &(*tiles[2])(b.x, j);
        const float *c3 = &(*tiles[3])(b.x, j);

        for (int i = 0; i < ni; ++i)
        {
          dst[4 * i + 0] = c0[i];
          dst[4 * i + 1] = c1[i];
          dst[4 * i + 2] = c2[i];
          dst[4 * i + 3] = c3[i];
        }
      }
      else if (nch == 3)
      {
        const float *c0 = &(*tiles[0])(b.x, j);
        const float *c1 = &(*tiles[1])(b.x, j);
        const float *c2 = &(*tiles[2])(b.x, j);

        for (int i = 0; i < ni; ++i)
        {
          dst[3 * i + 0] = c0[i];
          dst[3 * i + 1] = c1[i];
          dst[3 * i + 2] = c2[i];
        }
      }
      else
      {
        std::vector<const float *> rows(nch_u);
        for (int c = 0; c < nch; ++c)
          rows[static_cast<size_t>(c)] = &(*tiles[c])(b.x, j);

        for (int i = 0; i < ni; ++i)
          for (int c = 0; c < nch; ++c)
            dst[static_cast<size_t>(i) * nch_u + static_cast<size_t>(c)] =
                rows[static_cast<size_t>(c)][i];
      }
    }
  };

  for_each_tile(*this, lambda, cm_tiled);
  return raw;
}

Texture VirtualTexture::to_texture(const glm::ivec2  &img_shape,
                                   const ComputeMode &cm) const
{
  HMAP_PROFILE_ZONE("HighMap::VirtualTexture::to_texture");
  if (!validate_shape(img_shape)) return Texture();

  const int nch = this->channels();
  if (nch < 1) throw std::runtime_error("VirtualTexture has no channels");
  if (this->shape.x <= 0 || this->shape.y <= 0) return Texture(img_shape, nch);

  const ComputeMode cm_tiled = texture_tiled_compute_mode(*this, cm);

  Texture t;
  t.shape = img_shape;
  t.channels.reserve(static_cast<size_t>(nch));

  for (int c = 0; c < nch; ++c)
    t.channels.push_back(this->channel(c).to_array(img_shape, cm_tiled));

  return t;
}

void VirtualTexture::trim_storage() const
{
  for (const auto &va : this->arrays)
    va.trim_storage();
}

} // namespace hmap
