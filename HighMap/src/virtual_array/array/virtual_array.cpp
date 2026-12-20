/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/interpolate/interpolate2d.hpp"
#include "highmap/math/core.hpp"
#include "highmap/profiling.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

#include <format>

namespace hmap
{

VirtualArray::VirtualArray(glm::ivec2                   shape,
                           glm::ivec2                   tile_shape,
                           int                          halo,
                           std::unique_ptr<TileStorage> storage)
    : shape(shape),
      tile_shape(tile_shape),
      halo(halo),
      storage(std::move(storage))
{
}

VirtualArray::VirtualArray(glm::ivec2  shape,
                           glm::ivec2  tile_shape,
                           int         halo,
                           StorageMode storage_mode)
    : shape(shape), tile_shape(tile_shape), halo(halo)
{
  this->storage = make_storage(this->shape, this->tile_shape, storage_mode);
}

void VirtualArray::copy_from(const VirtualArray &src,
                             const ComputeMode  &cm,
                             bool                copy_src_data)
{
  if (this == &src) return;

  shape = src.shape;
  tile_shape = src.tile_shape;
  halo = src.halo;

  if (!src.storage)
  {
    storage.reset();
    return;
  }

  if (!copy_src_data)
  {
    storage = src.storage->clone_empty();
    return;
  }

  // clone() deep-copies existing tiles without materializing untouched tiles
  storage = src.storage->clone();

  if (cm.trim_storage) this->trim_storage();
}

std::unique_ptr<VirtualArray> VirtualArray::clone(const ComputeMode &cm,
                                                  bool deep_copy) const
{
  std::unique_ptr<TileStorage> new_storage;

  if (this->storage)
  {
    new_storage = deep_copy ? this->storage->clone()
                            : this->storage->clone_empty();
  }

  auto va = std::make_unique<VirtualArray>(this->shape,
                                           this->tile_shape,
                                           this->halo,
                                           std::move(new_storage));

  if (deep_copy && cm.trim_storage) va->trim_storage();

  return va;
}

bool VirtualArray::empty() const
{
  return this->shape.x * this->shape.y == 0;
}

void VirtualArray::fill(float value, const ComputeMode &cm)
{
  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);

  for_each_tile(
      *this,
      [value](Array &tile, const UvTile &) { tile = value; },
      cm_tiled);

  if (this->storage) this->storage->overlaps_synced = true;
}

void VirtualArray::from_array(const Array &array, const ComputeMode &cm)
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::from_array");
  if (!validate_non_empty(array)) return;

  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);

  auto lambda = [&array, this](Array &tile, const UvTile &region)
  {
    const float rx = (this->shape.x > 1)
                         ? float(array.shape.x - 1) / float(this->shape.x - 1)
                         : 0.f;
    const float ry = (this->shape.y > 1)
                         ? float(array.shape.y - 1) / float(this->shape.y - 1)
                         : 0.f;

    glm::ivec2 ij0 = this->tile_region_global_indices(region);

    // same shape: the source pixel of (i, j) is (ij0.x + i, ij0.y + j), the
    // rows of the tile are plain copies
    if (array.shape == this->shape && ij0.x >= 0 && ij0.y >= 0 &&
        ij0.x + region.shape.x <= array.shape.x &&
        ij0.y + region.shape.y <= array.shape.y)
    {
      for (int j = 0; j < region.shape.y; ++j)
        std::copy_n(&array(ij0.x, ij0.y + j), region.shape.x, &tile(0, j));
      return;
    }

    for (int j = 0; j < region.shape.y; ++j)
      for (int i = 0; i < region.shape.x; ++i)
      {
        // destination pixel center
        float xd = float(ij0.x + i) + 0.5f;
        float yd = float(ij0.y + j) + 0.5f;

        // source pixel center
        int ig = int(std::floor(xd * rx));
        int jg = int(std::floor(yd * ry));

        // clamp
        ig = std::clamp(ig, 0, array.shape.x - 1);
        jg = std::clamp(jg, 0, array.shape.y - 1);

        tile(i, j) = array(ig, jg);
      }
  };

  for_each_tile(*this, lambda, cm_tiled);

  // a cell shared by two tiles got the same value in both
  if (this->storage) this->storage->overlaps_synced = true;
}

void VirtualArray::from_array_bilinear(const Array       &array,
                                       const ComputeMode &cm)
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::from_array_bilinear");
  if (!validate_non_empty(array)) return;

  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);

  auto lambda = [&array, this](Array &tile, const UvTile &region)
  {
    const int nx = array.shape.x;
    const int ny = array.shape.y;

    const float rx = (this->shape.x > 1)
                         ? float(nx - 1) / float(this->shape.x - 1)
                         : 0.f;
    const float ry = (this->shape.y > 1)
                         ? float(ny - 1) / float(this->shape.y - 1)
                         : 0.f;

    const glm::ivec2 ij0 = this->tile_region_global_indices(region);

    for (int j = 0; j < region.shape.y; ++j)
    {
      const float ys = std::clamp((float(ij0.y + j) + 0.5f) * ry,
                                  0.f,
                                  float(ny - 1));
      const int   j0 = std::min(int(std::floor(ys)), ny - 1);
      const int   j1 = std::min(j0 + 1, ny - 1);
      const float v = ys - float(j0);

      for (int i = 0; i < region.shape.x; ++i)
      {
        const float xs = std::clamp((float(ij0.x + i) + 0.5f) * rx,
                                    0.f,
                                    float(nx - 1));
        const int   i0 = std::min(int(std::floor(xs)), nx - 1);
        const int   i1 = std::min(i0 + 1, nx - 1);
        const float u = xs - float(i0);

        const float v00 = array(i0, j0);
        const float v10 = array(i1, j0);
        const float v01 = array(i0, j1);
        const float v11 = array(i1, j1);

        const float v0 = v00 + u * (v10 - v00);
        const float v1 = v01 + u * (v11 - v01);
        tile(i, j) = v0 + v * (v1 - v0);
      }
    }
  };

  for_each_tile(*this, lambda, cm_tiled);

  if (this->storage) this->storage->overlaps_synced = true;
}

void VirtualArray::from_array_bicubic(const Array &array, const ComputeMode &cm)
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::from_array_bicubic");
  if (!validate_non_empty(array)) return;

  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);

  auto lambda = [&array, this](Array &tile, const UvTile &region)
  {
    if (region.shape.x <= 0 || region.shape.y <= 0) return;

    const int nx = array.shape.x;
    const int ny = array.shape.y;

    const float rx = (this->shape.x > 1)
                         ? float(nx - 1) / float(this->shape.x - 1)
                         : 0.f;
    const float ry = (this->shape.y > 1)
                         ? float(ny - 1) / float(this->shape.y - 1)
                         : 0.f;

    const glm::ivec2 ij0 = this->tile_region_global_indices(region);

    // source column and fractional part of the cells of a row
    std::vector<int>   ig0(region.shape.x);
    std::vector<float> u(region.shape.x);

    for (int i = 0; i < region.shape.x; ++i)
    {
      const float xs = std::clamp((float(ij0.x + i) + 0.5f) * rx,
                                  0.f,
                                  float(nx - 1));
      const int   ig = int(std::floor(xs));

      u[i] = xs - float(ig);
      ig0[i] = ig;
    }

    // same as Array::get_value_bicubic_at, but along a row of the tile the
    // source rows and v do not change: the source columns are interpolated
    // in y once per row, each cell then only interpolates them in x
    const int          cmin = std::max(ig0.front() - 1, 0);
    const int          cmax = std::min(ig0.back() + 2, nx - 1);
    std::vector<float> col(nx);

    for (int j = 0; j < region.shape.y; ++j)
    {
      const float ys = std::clamp((float(ij0.y + j) + 0.5f) * ry,
                                  0.f,
                                  float(ny - 1));
      const int   jg = int(std::floor(ys));
      const float v = ys - float(jg);
      const int   jg0 = jg;

      for (int c = cmin; c <= cmax; ++c)
      {
        const float p[4] = {array(c, std::max(jg0 - 1, 0)),
                            array(c, jg0),
                            array(c, std::min(jg0 + 1, ny - 1)),
                            array(c, std::min(jg0 + 2, ny - 1))};
        col[c] = cubic_interpolate(p, v);
      }

      for (int i = 0; i < region.shape.x; ++i)
      {
        const int   k = ig0[i];
        const float p[4] = {col[std::max(k - 1, 0)],
                            col[k],
                            col[std::min(k + 1, nx - 1)],
                            col[std::min(k + 2, nx - 1)]};
        tile(i, j) = cubic_interpolate(p, u[i]);
      }
    }
  };

  for_each_tile(*this, lambda, cm_tiled);

  if (this->storage) this->storage->overlaps_synced = true;
}

// Access individual cells (slower)
float VirtualArray::get(int global_i, int global_j) const
{
  if (!this->storage || this->empty()) return 0.f;
  if (global_i < 0 || global_i >= this->shape.x || global_j < 0 ||
      global_j >= this->shape.y)
    return 0.f;

  UvTile       region = tile_region_from_global_index(global_i, global_j);
  const Array &tile = this->storage->get_tile_readonly(region);
  glm::ivec2   local = local_indices(region, global_i, global_j);

  float value = tile(local);
  this->storage->release_tile(region);
  return value;
}

glm::ivec2 VirtualArray::get_max_tiles() const
{
  if (this->tile_shape.x <= 0 || this->tile_shape.y <= 0 ||
      this->shape.x <= 0 || this->shape.y <= 0)
  {
    return {0, 0};
  }

  int nx = ceil_div(this->shape.x, this->tile_shape.x);
  int ny = ceil_div(this->shape.y, this->tile_shape.y);

  return {nx, ny};
}

float VirtualArray::get_bilinear(float x, float y) const
{
  if (this->empty() || !this->storage) return 0.f;

  float xr = std::clamp(x, 0.f, 1.f);
  float yr = std::clamp(y, 0.f, 1.f);

  float xi = xr * (this->shape.x - 1.f);
  float yi = yr * (this->shape.y - 1.f);

  const int   global_i0 = std::clamp(int(xi), 0, this->shape.x - 1);
  const int   global_j0 = std::clamp(int(yi), 0, this->shape.y - 1);
  const int   global_i1 = std::min(global_i0 + 1, this->shape.x - 1);
  const int   global_j1 = std::min(global_j0 + 1, this->shape.y - 1);
  const float u = (global_i1 != global_i0) ? (xi - float(global_i0)) : 0.f;
  const float v = (global_j1 != global_j0) ? (yi - float(global_j0)) : 0.f;

  float v00 = this->get(global_i0, global_j0);
  float v10 = this->get(global_i1, global_j0);
  float v01 = this->get(global_i0, global_j1);
  float v11 = this->get(global_i1, global_j1);

  float a10 = v10 - v00;
  float a01 = v01 - v00;
  float a11 = v11 - v10 - v01 + v00;

  return v00 + a10 * u + a01 * v + a11 * u * v;
}

float VirtualArray::get_nearest(float x, float y) const
{
  float xr = std::clamp(x, 0.f, 1.f);
  float yr = std::clamp(y, 0.f, 1.f);

  int global_i = int(xr * (this->shape.x - 1.f));
  int global_j = int(yr * (this->shape.y - 1.f));

  return this->get(global_i, global_j);
}

int VirtualArray::get_ntiles() const
{
  glm::ivec2 m = this->get_max_tiles();
  return m.x * m.y;
}

std::string VirtualArray::info_string(const ComputeMode &cm, int indent) const
{
  std::ostringstream oss;
  const std::string  pad = std::string(indent, ' ');

  const glm::ivec2 grid = this->get_max_tiles();

  oss << pad << "VirtualArray @" << static_cast<const void *>(this) << "\n";
  oss << pad << "  shape        : " << shape.x << " x " << shape.y << "\n";
  oss << pad << "  tile_size    : " << tile_shape.x << " x " << tile_shape.y
      << "\n";
  oss << pad << "  tile_grid    : " << grid.x << " x " << grid.y << " ("
      << grid.x * grid.y << " tiles)\n";

  oss << pad << "  halo         : " << halo << "\n";

  oss << pad
      << "  storage      : " << (storage ? storage->info_string() : "<none>")
      << "\n";

  oss << pad << "  value_range  : [" << this->min(cm) << ", " << this->max(cm)
      << "]\n";

  return oss.str();
}

glm::ivec2 VirtualArray::local_indices(const UvTile &region,
                                       int           global_i,
                                       int           global_j) const
{
  return region.global_to_local(global_i, global_j);
}

void VirtualArray::set(int global_i, int global_j, float v)
{
  if (!this->storage || this->empty()) return;
  if (global_i < 0 || global_i >= this->shape.x || global_j < 0 ||
      global_j >= this->shape.y)
    return;

  UvTile     region = tile_region_from_global_index(global_i, global_j);
  Array     &tile = this->storage->get_tile(region);
  glm::ivec2 local = local_indices(region, global_i, global_j);
  tile(local) = v;
  this->storage->release_tile(region);
}

UvTile VirtualArray::tile_region_from_global_index(int global_i,
                                                   int global_j) const
{
  // belonging tile indices
  int tx = int(global_i / this->tile_shape.x);
  int ty = int(global_j / this->tile_shape.y);

  return this->tile_region_from_tile_coords(tx, ty);
}

UvTile VirtualArray::tile_region_from_tile_coords(int tile_x, int tile_y) const
{
  // actual tile shape
  int w = std::min(this->tile_shape.x,
                   this->shape.x - tile_x * this->tile_shape.x);
  int h = std::min(this->tile_shape.y,
                   this->shape.y - tile_y * this->tile_shape.y);

  // add halo
  glm::ivec4 halo4;

  int nx = ceil_div(this->shape.x, this->tile_shape.x);
  int ny = ceil_div(this->shape.y, this->tile_shape.y);

  int tx_max = nx - 1;
  int ty_max = ny - 1;

  halo4 = {(tile_x == 0) ? 0 : this->halo,
           (tile_x == tx_max) ? 0 : this->halo,
           (tile_y == 0) ? 0 : this->halo,
           (tile_y == ty_max) ? 0 : this->halo};

  float fx1 = (tile_x * this->tile_shape.x - halo4.x) / float(this->shape.x);
  float fx2 = (tile_x * this->tile_shape.x + w + halo4.y) /
              float(this->shape.x);
  float fy1 = (tile_y * this->tile_shape.y - halo4.z) / float(this->shape.y);
  float fy2 = (tile_y * this->tile_shape.y + h + halo4.w) /
              float(this->shape.y);

  TileKey key = {.tx = tile_x, .ty = tile_y};

  return UvTile(key,
                UvRect{fx1, fx2, fy1, fy2},
                glm::ivec2(w + halo4.x + halo4.y, h + halo4.z + halo4.w),
                halo4,
                this->shape,
                this->tile_shape,
                glm::ivec2(nx, ny));
}

glm::vec2 VirtualArray::tile_region_global_position(const UvTile &region) const
{
  return {region.uv_rect.u_min, region.uv_rect.v_min};
}

glm::ivec2 VirtualArray::tile_region_global_indices(const UvTile &region) const
{
  return region.global_offset();
}

Array VirtualArray::to_array(const glm::ivec2  &array_shape,
                             const ComputeMode &cm) const
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::to_array");
  if (!validate_shape(array_shape)) return Array();

  Array array(array_shape);
  if (this->empty() || !this->storage) return array;

  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);

  if (array_shape == this->shape)
  {
    auto lambda = [&array, this](const Array &tile, const UvTile &region)
    {
      const glm::ivec2  ij0 = this->tile_region_global_indices(region);
      const glm::ivec4 &b = region.halo;

      // copy only the inner tile cells, row by row
      const int ni = region.shape.x - b.y - b.x;

      if (ni <= 0) return;

      for (int j = b.z; j < region.shape.y - b.w; ++j)
        std::copy_n(&tile(b.x, j), ni, &array(ij0.x + b.x, ij0.y + j));
    };

    for_each_tile(*this, lambda, cm_tiled);
    return array;
  }

  auto lambda = [&array, this](const Array &tile, const UvTile &region)
  {
    const glm::ivec2  ij0 = this->tile_region_global_indices(region);
    const glm::ivec4 &b = region.halo;

    // global inner-tile bounds in source space
    const int x0 = ij0.x + b.x;
    const int x1 = ij0.x + region.shape.x - b.y;
    const int y0 = ij0.y + b.z;
    const int y1 = ij0.y + region.shape.y - b.w;

    const float rx = (array.shape.x > 1)
                         ? float(this->shape.x - 1) / float(array.shape.x - 1)
                         : 0.f;
    const float ry = (array.shape.y > 1)
                         ? float(this->shape.y - 1) / float(array.shape.y - 1)
                         : 0.f;

    // destination index range whose source coordinates fall in [x0, x1) x [y0,
    // y1)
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
      ig1 = array.shape.x;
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
      jg1 = array.shape.y;
    }

    ig0 = std::clamp(ig0, 0, array.shape.x);
    ig1 = std::clamp(ig1, 0, array.shape.x);
    jg0 = std::clamp(jg0, 0, array.shape.y);
    jg1 = std::clamp(jg1, 0, array.shape.y);

    // include the last source pixel in the last tile
    if (rx > 0.f && x1 == this->shape.x) ig1 = array.shape.x;
    if (ry > 0.f && y1 == this->shape.y) jg1 = array.shape.y;

    for (int jg = jg0; jg < jg1; ++jg)
    {
      const float ys = std::clamp(float(jg) * ry - float(ij0.y),
                                  0.f,
                                  float(region.shape.y - 1));
      const int   j_lo = int(std::floor(ys));
      const int   j_hi = std::min(j_lo + 1, region.shape.y - 1);
      const float ty = ys - float(j_lo);

      for (int ig = ig0; ig < ig1; ++ig)
      {
        const float xs = std::clamp(float(ig) * rx - float(ij0.x),
                                    0.f,
                                    float(region.shape.x - 1));
        const int   i_lo = int(std::floor(xs));
        const int   i_hi = std::min(i_lo + 1, region.shape.x - 1);
        const float tx = xs - float(i_lo);

        const float v00 = tile(i_lo, j_lo);
        const float v10 = tile(i_hi, j_lo);
        const float v01 = tile(i_lo, j_hi);
        const float v11 = tile(i_hi, j_hi);

        const float v0 = v00 + tx * (v10 - v00);
        const float v1 = v01 + tx * (v11 - v01);
        array(ig, jg) = v0 + ty * (v1 - v0);
      }
    }
  };

  for_each_tile(*this, lambda, cm_tiled);
  return array;
}

Array VirtualArray::to_array(const ComputeMode &cm) const
{
  return this->to_array(this->shape, cm);
}

Array VirtualArray::to_array_dbg() const
{
  Array array(this->shape);

  for (int j = 0; j < shape.y; ++j)
    for (int i = 0; i < shape.x; ++i)
      array(i, j) = this->get(i, j);

  return array;
}

Array VirtualArray::to_array_mean(const glm::ivec2  &array_shape,
                                  const ComputeMode &cm) const
{
  HMAP_PROFILE_ZONE("HighMap::VirtualArray::to_array_mean");
  if (this->empty() || !validate_shape(array_shape)) return Array();
  if (array_shape == this->shape) return this->to_array(cm);

  const double rx = double(this->shape.x) / double(array_shape.x);
  const double ry = double(this->shape.y) / double(array_shape.y);

  // share of the destination cell `k` covered by the source cell `s`
  auto weight = [](int k, int s, double r)
  {
    const double w = std::min(double(k + 1) * r, double(s + 1)) -
                     std::max(double(k) * r, double(s));
    return float(std::max(w, 0.0) / r);
  };

  // what the inner cells of every tile bring to the destination cells they
  // cover, added up afterwards in the order of the tiles since a destination
  // cell can be shared by several of them
  std::vector<Array>      blocks(this->get_ntiles());
  std::vector<glm::ivec2> origins(this->get_ntiles());

  auto lambda = [&](const Array &tile, const UvTile &region)
  {
    const glm::ivec2  ij0 = this->tile_region_global_indices(region);
    const glm::ivec4 &b = region.halo;

    const int x0 = ij0.x + b.x;
    const int x1 = ij0.x + region.shape.x - b.y;
    const int y0 = ij0.y + b.z;
    const int y1 = ij0.y + region.shape.y - b.w;

    const int i0 = int(double(x0) / rx);
    const int i1 = std::min(int(std::ceil(double(x1) / rx)), array_shape.x);
    const int j0 = int(double(y0) / ry);
    const int j1 = std::min(int(std::ceil(double(y1) / ry)), array_shape.y);

    if (i1 <= i0 || j1 <= j0) return;

    Array block(glm::ivec2(i1 - i0, j1 - j0));

    for (int j = j0; j < j1; ++j)
    {
      const int s0 = std::max(int(double(j) * ry), y0);
      const int s1 = std::min(int(std::ceil(double(j + 1) * ry)), y1);

      for (int i = i0; i < i1; ++i)
      {
        const int r0 = std::max(int(double(i) * rx), x0);
        const int r1 = std::min(int(std::ceil(double(i + 1) * rx)), x1);
        float     sum = 0.f;

        for (int s = s0; s < s1; ++s)
        {
          float row = 0.f;
          for (int r = r0; r < r1; ++r)
            row += weight(i, r, rx) * tile(r - ij0.x, s - ij0.y);
          sum += weight(j, s, ry) * row;
        }

        block(i - i0, j - j0) = sum;
      }
    }

    const int k = region.linear_index();
    blocks[k] = std::move(block);
    origins[k] = {i0, j0};
  };

  const ComputeMode cm_tiled = tiled_compute_mode(*this, cm);
  for_each_tile(*this, lambda, cm_tiled);

  Array array(array_shape);

  for (size_t k = 0; k < blocks.size(); ++k)
    for (int j = 0; j < blocks[k].shape.y; ++j)
      for (int i = 0; i < blocks[k].shape.x; ++i)
        array(origins[k].x + i, origins[k].y + j) += blocks[k](i, j);

  return array;
}

void VirtualArray::trim_storage() const
{
  if (this->storage) this->storage->trim();
}

size_t VirtualArray::live_tile_count() const
{
  return this->storage ? this->storage->live_tile_count() : 0;
}

size_t VirtualArray::live_memory_bytes() const
{
  return this->storage ? this->storage->live_memory_bytes() : 0;
}

// --- FUNCTIONS

void copy_data(const VirtualArray &src,
               VirtualArray       &dst,
               const ComputeMode  &cm)
{
  ComputeMode cm_tiled = cm;
  if (cm_tiled.mode == ForEachMode::VA_SINGLE_ARRAY)
  {
    const size_t n_tiles = static_cast<size_t>(src.get_ntiles());
    const bool   low_mem = (src.storage &&
                          src.storage->max_live_tiles() < n_tiles) ||
                         (dst.storage &&
                          dst.storage->max_live_tiles() < n_tiles);
    cm_tiled.mode = low_mem ? ForEachMode::VA_SEQUENTIAL
                            : ForEachMode::VA_DISTRIBUTED;
    cm_tiled.stride = 1;
  }

  for_each_tile(
      {&src},
      {&dst},
      [](const std::vector<const Array *> &p_arrays_in,
         std::vector<Array *>             &p_arrays_out,
         const UvTile &) { *p_arrays_out[0] = *p_arrays_in[0]; },
      cm_tiled);

  if (src.storage && dst.storage)
  {
    dst.storage->overlaps_synced.store(
        src.storage->overlaps_synced.load(std::memory_order_acquire),
        std::memory_order_release);
  }
}

void sum_per_tile(const VirtualArray &va,
                  std::vector<float> &tile_sums,
                  float              *p_total_inner_sum,
                  const VirtualArray *p_exclusion_mask,
                  float               exclusion_threshold,
                  const ComputeMode  &cm)
{
  // --- Check valid input

  glm::ivec2 num_tiles = va.get_max_tiles();
  int        total_tiles = num_tiles.x * num_tiles.y;

  tile_sums.assign(total_tiles, 0.f);

  if (p_total_inner_sum)
  {
    *p_total_inner_sum = 0.f;
  }

  if (va.empty() || total_tiles == 0)
  {
    return;
  }

  // --- Validate exclusion mask if present

  bool has_exclusion = (p_exclusion_mask != nullptr) &&
                       (p_exclusion_mask->storage != nullptr) &&
                       (p_exclusion_mask->shape.x > 0 &&
                        p_exclusion_mask->shape.y > 0);

  if (has_exclusion)
  {
    if (p_exclusion_mask->shape != va.shape ||
        p_exclusion_mask->tile_shape != va.tile_shape ||
        p_exclusion_mask->halo != va.halo)
    {
      hmap::log::warn(
          "Exclusion VirtualArray shape mismatch with VirtualArray");
      return;
    }
  }

  const VirtualArray *p_excl_va = has_exclusion ? p_exclusion_mask : nullptr;

  ComputeMode cm_tiled = cm;
  if (cm_tiled.mode == ForEachMode::VA_SINGLE_ARRAY)
  {
    const size_t n_tiles = static_cast<size_t>(total_tiles);
    const bool   low_mem = (va.storage &&
                          va.storage->max_live_tiles() < n_tiles) ||
                         (p_excl_va && p_excl_va->storage &&
                          p_excl_va->storage->max_live_tiles() < n_tiles);
    cm_tiled.mode = low_mem ? ForEachMode::VA_SEQUENTIAL
                            : ForEachMode::VA_DISTRIBUTED;
    cm_tiled.stride = 1;
  }

  std::vector<double> inner_sums(total_tiles, 0.0);

  // --- Compute sums per tile

  hmap::for_each_tile(
      {&va, p_excl_va},
      {},
      [&](const std::vector<const Array *> &p_arrays_in,
          std::vector<Array *> &,
          const UvTile &region)
      {
        const auto [p_tile, p_excl_tile] = unpack<2>(p_arrays_in);

        int tile_index = region.key.ty * num_tiles.x + region.key.tx;

        double tile_full_sum = 0.0;
        double tile_inner_sum = 0.0;

        const glm::ivec4 &halo = region.halo;
        int               shape_x = region.shape.x;
        int               shape_y = region.shape.y;

        for (int j = 0; j < shape_y; ++j)
        {
          bool is_inner_y = (j >= halo.z && j < shape_y - halo.w);

          for (int i = 0; i < shape_x; ++i)
          {
            float val = (*p_tile)(i, j);

            if (p_excl_tile && (*p_excl_tile)(i, j) > exclusion_threshold)
            {
              val = 0.0f;
            }

            if (val > 0.0f)
            {
              tile_full_sum += static_cast<double>(val);

              if (is_inner_y && i >= halo.x && i < shape_x - halo.y)
              {
                tile_inner_sum += static_cast<double>(val);
              }
            }
          }
        }

        tile_sums[tile_index] = static_cast<float>(tile_full_sum);
        inner_sums[tile_index] = tile_inner_sum;
      },
      cm_tiled);

  if (p_total_inner_sum)
  {
    double total = 0.0;
    for (double v : inner_sums)
      total += v;
    *p_total_inner_sum = static_cast<float>(total);
  }
}

} // namespace hmap
