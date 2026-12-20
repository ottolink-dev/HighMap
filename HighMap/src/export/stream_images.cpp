#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "highmap/colorize.hpp"
#include "highmap/export/stream_asset.hpp"
#include "highmap/virtual_array/virtual_array.hpp"
#include "highmap/virtual_array/virtual_texture.hpp"

#include "streaming/workspace.hpp"

#include <png.h>

namespace hmap
{
namespace
{
constexpr int strip_rows = 128;
void          validate(const hmap::VirtualArray &s)
{
  if (!s.storage || s.shape.x < 1 || s.shape.y < 1 || s.tile_shape.x < 1 ||
      s.tile_shape.y < 1 || s.halo < 0)
    throw std::invalid_argument(
        "initialized source with positive shape required");
}
void read_strip(const hmap::VirtualArray &s,
                int                       y0,
                int                       rows,
                std::vector<float>       &data,
                StreamImageStats         &stats,
                bool                      normalized = false,
                bool                      flip_x = false,
                bool                      flip_y = false)
{
  data.resize(std::size_t(s.shape.x) * rows);
  const int output_y0 = y0;
  if (flip_y) y0 = s.shape.y - y0 - rows;
  for (int ty = y0 / s.tile_shape.y; ty <= (y0 + rows - 1) / s.tile_shape.y;
       ++ty)
    for (int tx = 0; tx <= (s.shape.x - 1) / s.tile_shape.x; ++tx)
    {
      auto        region = s.tile_region_from_tile_coords(tx, ty);
      const auto &tile = s.storage->get_tile_readonly(region);
      struct Pin
      {
        const hmap::VirtualArray &s;
        hmap::UvTile              r;
        bool                      active = true;
        void                      release()
        {
          active = false;
          s.storage->release_tile(r);
        }
        ~Pin() noexcept
        {
          if (active) try
            {
              s.storage->release_tile(r);
            }
            catch (...)
            {
            }
        }
      } pin{s, region};
      ++stats.source_tile_acquisitions;
      stats.peak_pinned_source_tiles = 1;
      stats.peak_source_storage_bytes = std::max(
          stats.peak_source_storage_bytes,
          s.live_memory_bytes());
      const int xa = tx * s.tile_shape.x,
                xb = std::min(s.shape.x, xa + s.tile_shape.x);
      const int ya = std::max(y0, ty * s.tile_shape.y),
                yb = std::min(y0 + rows, (ty + 1) * s.tile_shape.y);
      for (int y = ya; y < yb; ++y)
        for (int x = xa; x < xb; ++x)
        {
          auto        local = s.local_indices(region, x, y);
          const float value = tile(local);
          if (!std::isfinite(value) ||
              (normalized && (value < -1.f || value > 1.f)))
            throw std::invalid_argument("image source must be finite; normal "
                                        "heights must be in [-1,1]");
          data[std::size_t((flip_y ? s.shape.y - 1 - y : y) - output_y0) *
                   s.shape.x +
               (flip_x ? s.shape.x - 1 - x : x)] = value;
        }
      pin.release();
    }
}
class PngWriter
{
  streaming_detail::Workspace workspace;
  std::filesystem::path       output, temp;
  FILE                       *file = nullptr;
  png_structp                 png = nullptr;
  png_infop                   info = nullptr;
  char                        error[256]{};
  static void                 on_error(png_structp p, png_const_charp message)
  {
    auto *self = static_cast<PngWriter *>(png_get_error_ptr(p));
    std::strncpy(self->error, message, sizeof(self->error) - 1);
    png_longjmp(p, 1);
  }
  static void on_warning(png_structp, png_const_charp)
  {
  }
  void cleanup() noexcept
  {
    if (png) png_destroy_write_struct(&png, &info);
    if (file)
    {
      std::fclose(file);
      file = nullptr;
    }
    std::error_code ec;
    if (!temp.empty()) std::filesystem::remove(temp, ec);
  }

public:
  PngWriter(const std::filesystem::path &out, int w, int h)
      : workspace(std::filesystem::absolute(out).parent_path()), output(out)
  {
    try
    {
      if (out.empty()) throw std::invalid_argument("output filename required");
      temp = workspace.path / "image.png";
#ifdef _WIN32
      file = _wfopen(temp.c_str(), L"wb");
#else
      file = std::fopen(temp.c_str(), "wb");
#endif
      if (!file) throw std::runtime_error("cannot open PNG output stream");
      png = png_create_write_struct(PNG_LIBPNG_VER_STRING,
                                    this,
                                    on_error,
                                    on_warning);
      if (!png) throw std::runtime_error("cannot allocate PNG writer");
      info = png_create_info_struct(png);
      if (!info) throw std::runtime_error("cannot allocate PNG info");
      if (setjmp(png_jmpbuf(png)))
        throw std::runtime_error(std::string("PNG header: ") + error);
      png_init_io(png, file);
      png_set_IHDR(png,
                   info,
                   w,
                   h,
                   16,
                   PNG_COLOR_TYPE_RGBA,
                   PNG_INTERLACE_NONE,
                   PNG_COMPRESSION_TYPE_DEFAULT,
                   PNG_FILTER_TYPE_DEFAULT);
      png_set_compression_level(png, 1);
      png_write_info(png, info);
    }
    catch (...)
    {
      cleanup();
      throw;
    }
  }
  ~PngWriter()
  {
    cleanup();
  }
  void row(png_bytep bytes)
  {
    if (setjmp(png_jmpbuf(png)))
      throw std::runtime_error(std::string("PNG row: ") + error);
    png_write_row(png, bytes);
  }
  void finish()
  {
    if (setjmp(png_jmpbuf(png)))
      throw std::runtime_error(std::string("PNG end: ") + error);
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    auto *closing = file;
    file = nullptr;
    if (std::fclose(closing) != 0)
      throw std::runtime_error("cannot flush PNG output");
    streaming_detail::publish(temp, output);
    temp.clear();
  }
};
class Row
{
  cv::Mat               floats, quantized;
  std::vector<png_byte> bytes;

public:
  explicit Row(int width)
      : floats(1, width, CV_32FC4),
        quantized(1, width, CV_16UC4),
        bytes(std::size_t(width) * 8)
  {
  }
  float *values()
  {
    return floats.ptr<float>();
  }
  std::size_t buffer_bytes() const
  {
    return floats.total() * floats.elemSize() +
           quantized.total() * quantized.elemSize() + bytes.size();
  }
  void write(PngWriter &png)
  {
    // Keep OpenCV's saturating round-to-integer conversion identical to native.
    floats.convertTo(quantized, CV_16U, 65535);
    const auto *values = quantized.ptr<std::uint16_t>();
    for (std::size_t i = 0; i < quantized.total() * 4; ++i)
    {
      bytes[2 * i] = values[i] >> 8;
      bytes[2 * i + 1] = values[i] & 255;
    }
    png.row(bytes.data());
  }
};
} // namespace
StreamImageStats write_stream_color_png(const hmap::VirtualTexture  &source,
                                        const std::filesystem::path &out,
                                        bool                         flip_x,
                                        bool                         flip_y)
{
  if (source.channels() != 4)
    throw std::invalid_argument("RGBA color requires exactly four channels");
  for (int c = 0; c < 4; ++c)
  {
    validate(source.channel(c));
    if (source.channel(c).shape != source.shape)
      throw std::invalid_argument("channel shape mismatch");
  }
  StreamImageStats                  stats;
  PngWriter                         png(out, source.shape.x, source.shape.y);
  Row                               row(source.shape.x);
  std::array<std::vector<float>, 4> strip;
  for (int high = source.shape.y - 1; high >= 0; high -= strip_rows)
  {
    const int low = std::max(0, high - strip_rows + 1), rows = high - low + 1;
    for (int c = 0; c < 4; ++c)
      read_strip(source.channel(c),
                 low,
                 rows,
                 strip[c],
                 stats,
                 false,
                 flip_x,
                 flip_y);
    std::size_t bytes = row.buffer_bytes();
    for (const auto &s : strip)
      bytes += s.capacity() * sizeof(float);
    stats.peak_buffer_bytes = std::max(stats.peak_buffer_bytes, bytes);
    // Total source storage across all RGBA channels, including RAM-resident
    // input.
    stats.peak_source_storage_bytes = std::max(stats.peak_source_storage_bytes,
                                               source.live_memory_bytes());
    for (int y = high; y >= low; --y)
    {
      auto *values = row.values();
      for (int x = 0; x < source.shape.x; ++x)
        for (int c = 0; c < 4; ++c)
          values[4 * x + c] = strip[c]
                                   [std::size_t(y - low) * source.shape.x + x];
      row.write(png);
      ++stats.rows;
    }
  }
  png.finish();
  return stats;
}
StreamImageStats write_stream_normal_png(const hmap::VirtualArray    &source,
                                         const std::filesystem::path &out,
                                         bool                         flip_x,
                                         bool                         flip_y,
                                         const VirtualTexture        *detail,
                                         float                   detail_scale,
                                         NormalMapBlendingMethod blend)
{
  validate(source);
  if (source.shape.x < 2 || source.shape.y < 2)
    throw std::invalid_argument("normal source dimensions must be >=2");
  const int w = source.shape.x, h = source.shape.y;
  if (detail && (detail->shape != source.shape || detail->channels() < 3))
    throw std::invalid_argument("detail normals must have the elevation shape "
                                "and at least three channels");
  if (!std::isfinite(detail_scale))
    throw std::invalid_argument("detail scale must be finite");
  if (detail)
    for (int c = 0; c < 3; ++c)
      validate(detail->channel(c));
  std::array<std::vector<float>, 3> detail_strip;
  Texture                           base_row, detail_row;
  if (detail)
  {
    base_row = Texture({w, 1}, 4);
    detail_row = Texture({w, 1}, 3);
  }
  StreamImageStats   stats;
  PngWriter          png(out, w, h);
  Row                row(w);
  std::vector<float> strip;
  strip.reserve(std::size_t(w) * std::min(h, strip_rows + 2));
  for (int high = h - 1; high >= 0; high -= strip_rows)
  {
    const int low = std::max(0, high - strip_rows + 1),
              first = std::max(0, low - 1), last = std::min(h - 1, high + 1);
    read_strip(source,
               first,
               last - first + 1,
               strip,
               stats,
               true,
               flip_x,
               flip_y);
    stats.peak_buffer_bytes = std::max(stats.peak_buffer_bytes,
                                       strip.capacity() * sizeof(float) +
                                           row.buffer_bytes());
    if (detail)
      for (int c = 0; c < 3; ++c)
        read_strip(detail->channel(c),
                   low,
                   high - low + 1,
                   detail_strip[c],
                   stats,
                   false,
                   flip_x,
                   flip_y);
    auto sample = [&](int x, int y)
    { return strip[std::size_t(y - first) * w + x]; };
    for (int y = high; y >= low; --y)
    {
      auto *values = row.values();
      for (int x = 0; x < w; ++x)
      {
        float dx = x == 0       ? sample(1, y) - sample(0, y)
                   : x == w - 1 ? sample(w - 1, y) - sample(w - 2, y)
                                : .5f * (sample(x + 1, y) - sample(x - 1, y));
        float dy = y == 0       ? sample(x, 1) - sample(x, 0)
                   : y == h - 1 ? sample(x, h - 1) - sample(x, h - 2)
                                : .5f * (sample(x, y + 1) - sample(x, y - 1));
        dx *= w;
        dy *= h;
        const float length = std::hypot(-dx, -dy, 1.f);
        values[4 * x] = .5f * (-dx / length + 1.f);
        values[4 * x + 1] = .5f * (-dy / length + 1.f);
        values[4 * x + 2] = .5f * (1.f / length + 1.f);
        values[4 * x + 3] = 1.f;
      }
      if (detail)
      {
        for (int x = 0; x < w; ++x)
        {
          for (int c = 0; c < 4; ++c)
            base_row(x, 0, c) = values[4 * x + c];
          for (int c = 0; c < 3; ++c)
            detail_row(x, 0, c) = detail_strip[c][std::size_t(y - low) * w + x];
        }
        const auto mixed = mix_normal_map(base_row,
                                          detail_row,
                                          detail_scale,
                                          blend);
        for (int x = 0; x < w; ++x)
          for (int c = 0; c < 4; ++c)
          {
            const float value = mixed(x, 0, c);
            if (!std::isfinite(value))
              throw std::runtime_error(
                  "detail normal blending produced nonfinite values");
            values[4 * x + c] = value;
          }
      }
      row.write(png);
      ++stats.rows;
    }
  }
  if (detail)
  {
    std::size_t bytes = std::size_t(w) * 11 *
                        sizeof(float); // base, detail and mixed rows
    for (const auto &channel : detail_strip)
      bytes += channel.capacity() * sizeof(float);
    stats.peak_buffer_bytes += bytes;
  }
  png.finish();
  return stats;
}
} // namespace hmap
