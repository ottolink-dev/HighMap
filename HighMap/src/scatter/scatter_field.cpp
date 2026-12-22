/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cl_wrapper/device_manager.hpp"
#include "cl_wrapper/run.hpp"
#include "delaunator-cpp.hpp"
#include "point_sampler/metrics.hpp"
#include "point_sampler/point.hpp"
#include "point_sampler/relaxation.hpp"

#include "highmap/array.hpp"
#include "highmap/export/asset.hpp"
#include "highmap/geometry/cloud.hpp"
#include "highmap/geometry/inverse_sampler_2d.hpp"
#include "highmap/geometry/point.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/range.hpp"
#include "highmap/scatter/scatter_field.hpp"
#include "highmap/scatter/scatter_item.hpp"

#include <numbers>
#include <unordered_map>

namespace hmap
{

namespace
{

// --- Spatial hash grid helper

class SpatialHashGrid2D
{
public:
  explicit SpatialHashGrid2D(float cell_size) : cell_size_(cell_size)
  {
  }

  void insert(float x, float y, size_t index)
  {
    int gx = 0;
    int gy = 0;

    if (!try_compute_cell(x, y, gx, gy))
    {
      overflow_.push_back(index);
      return;
    }

    cells_[make_key(gx, gy)].push_back(index);
  }

  void reserve(size_t count)
  {
    cells_.reserve(count);
  }

  template <typename Fn> void for_each_neighbor(float x, float y, Fn &&fn) const
  {
    for (size_t idx : overflow_)
    {
      if (!fn(idx)) return;
    }

    int gx = 0;
    int gy = 0;

    if (!try_compute_cell(x, y, gx, gy)) return;

    for (int dy = -1; dy <= 1; ++dy)
    {
      for (int dx = -1; dx <= 1; ++dx)
      {
        const auto it = cells_.find(make_key(gx + dx, gy + dy));
        if (it == cells_.end()) continue;

        for (size_t idx : it->second)
        {
          if (!fn(idx)) return;
        }
      }
    }
  }

private:
  float                                             cell_size_ = 1.0f;
  std::unordered_map<uint64_t, std::vector<size_t>> cells_;
  std::vector<size_t>                               overflow_;

  static uint64_t make_key(int gx, int gy)
  {
    const uint64_t ux = static_cast<uint32_t>(gx);
    const uint64_t uy = static_cast<uint32_t>(gy);

    return (ux << 32) | uy;
  }

  bool try_compute_cell(float x, float y, int &gx, int &gy) const
  {
    if (cell_size_ <= 1e-7f || !std::isfinite(x) || !std::isfinite(y))
    {
      return false;
    }

    const double fx = std::floor(static_cast<double>(x) /
                                 static_cast<double>(cell_size_));
    const double fy = std::floor(static_cast<double>(y) /
                                 static_cast<double>(cell_size_));

    constexpr double k_min = static_cast<double>(
        std::numeric_limits<int>::min() + 1);
    constexpr double k_max = static_cast<double>(
        std::numeric_limits<int>::max() - 1);

    if (!std::isfinite(fx) || !std::isfinite(fy) || fx < k_min || fx > k_max ||
        fy < k_min || fy > k_max)
    {
      return false;
    }

    gx = static_cast<int>(fx);
    gy = static_cast<int>(fy);

    return true;
  }
};

// --- File-local helpers

static void append_scatter_item(ScatterField      &result,
                                const ScatterItem &item,
                                size_t             field_idx,
                                bool               merge_by_class)
{
  if (merge_by_class)
  {
    result.push_back(item);
    return;
  }

  ScatterItem remapped_item = item;
  remapped_item.class_id = static_cast<uint32_t>(field_idx);
  result.push_back(std::move(remapped_item));
}

static bool items_overlap(float ax,
                          float ay,
                          float ar,
                          float bx,
                          float by,
                          float br,
                          float overlap_factor = 1.0f)
{
  const float min_dist = (ar + br) * overlap_factor;
  if (min_dist <= 0.0f) return false;

  const float dx = ax - bx;
  const float dy = ay - by;

  return (dx * dx + dy * dy) < (min_dist * min_dist);
}

static void collect_self_collision_edges(
    const std::vector<ScatterItem>         &items,
    float                                   overlap_factor,
    std::vector<std::pair<size_t, size_t>> &edges)
{
  edges.clear();

  float max_r = 0.0f;
  for (const auto &item : items)
  {
    max_r = std::max(max_r, item.radius);
  }

  const float cell_size = 2.0f * max_r * overlap_factor;
  if (cell_size <= 1e-7f) return;

  SpatialHashGrid2D grid(cell_size);
  grid.reserve(items.size());

  for (size_t i = 0; i < items.size(); ++i)
  {
    grid.insert(items[i].position.x, items[i].position.y, i);
  }

  for (size_t i = 0; i < items.size(); ++i)
  {
    const auto &a = items[i];

    grid.for_each_neighbor(a.position.x,
                           a.position.y,
                           [&](size_t j) -> bool
                           {
                             if (j > i && items_overlap(a.position.x,
                                                        a.position.y,
                                                        a.radius,
                                                        items[j].position.x,
                                                        items[j].position.y,
                                                        items[j].radius,
                                                        overlap_factor))
                             {
                               edges.emplace_back(i, j);
                             }

                             return true;
                           });
  }
}

static void collect_cross_collision_edges(
    const std::vector<ScatterItem>         &self_items,
    const ScatterField                     &other,
    float                                   overlap_factor,
    std::vector<std::pair<size_t, size_t>> &edges)
{
  edges.clear();

  float max_r_self = 0.0f;
  for (const auto &item : self_items)
  {
    max_r_self = std::max(max_r_self, item.radius);
  }

  float max_r_other = 0.0f;
  for (const auto &item : other)
  {
    max_r_other = std::max(max_r_other, item.radius);
  }

  const float cell_size = (max_r_self + max_r_other) * overlap_factor;
  if (cell_size <= 1e-7f) return;

  SpatialHashGrid2D grid(cell_size);
  grid.reserve(other.size());

  for (size_t i = 0; i < other.size(); ++i)
  {
    grid.insert(other[i].position.x, other[i].position.y, i);
  }

  for (size_t i = 0; i < self_items.size(); ++i)
  {
    const auto &a = self_items[i];

    grid.for_each_neighbor(a.position.x,
                           a.position.y,
                           [&](size_t j) -> bool
                           {
                             if (items_overlap(a.position.x,
                                               a.position.y,
                                               a.radius,
                                               other[j].position.x,
                                               other[j].position.y,
                                               other[j].radius,
                                               overlap_factor))
                             {
                               edges.emplace_back(i, j);
                             }

                             return true;
                           });
  }
}

static cv::Scalar get_scatter_class_color(uint32_t class_id)
{
  static const std::vector<cv::Scalar> palette = {
      cv::Scalar(60, 200, 60),   // vibrant green
      cv::Scalar(40, 140, 245),  // warm orange
      cv::Scalar(235, 205, 50),  // cyan / teal
      cv::Scalar(210, 60, 200),  // magenta
      cv::Scalar(50, 230, 255),  // yellow
      cv::Scalar(240, 90, 70),   // blue
      cv::Scalar(90, 80, 240),   // coral / red
      cv::Scalar(180, 230, 100), // lime
      cv::Scalar(200, 130, 250), // pink / lilac
  };

  if (class_id < palette.size()) return palette[class_id];

  // golden ratio hue rotation for arbitrary class counts
  const float hue = std::fmod(static_cast<float>(class_id) * 137.508f, 180.0f);
  cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(static_cast<uint8_t>(hue), 220, 240));
  cv::Mat bgr;
  cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);

  const cv::Vec3b vec = bgr.at<cv::Vec3b>(0, 0);
  return cv::Scalar(vec[0], vec[1], vec[2]);
}

static bool is_valid_pixel_coord(float value, int &out)
{
  if (!std::isfinite(value)) return false;

  const float     rounded = std::round(value);
  constexpr float k_min = static_cast<float>(std::numeric_limits<int>::min() /
                                             2);
  constexpr float k_max = static_cast<float>(std::numeric_limits<int>::max() /
                                             2);

  if (rounded < k_min || rounded > k_max) return false;

  out = static_cast<int>(rounded);
  return true;
}

static cv::Mat render_scatter_field_mat(const std::vector<ScatterItem> &items,
                                        glm::ivec2                      shape,
                                        const Array  &background,
                                        const UvRect &uv_rect)
{
  if (!validate_shape(shape)) return {};

  const float width = uv_rect.u_max - uv_rect.u_min;
  const float height = uv_rect.v_max - uv_rect.v_min;

  if (width <= 1e-7f || height <= 1e-7f)
  {
    hmap::log::warn("Invalid uv_rect for scatter rendering ({}, {}, {}, {})",
                    uv_rect.u_min,
                    uv_rect.u_max,
                    uv_rect.v_min,
                    uv_rect.v_max);
    return {};
  }

  cv::Mat img;

  if (!background.vector.empty() && validate_non_empty(background))
  {
    const float vmin = background.min();
    const float vmax = background.max();
    const float range = (std::abs(vmax - vmin) > 1e-6f) ? (vmax - vmin) : 1.0f;

    cv::Mat bg_float(background.shape.y,
                     background.shape.x,
                     CV_32FC1,
                     const_cast<float *>(background.vector.data()));

    cv::Mat bg_resized;
    if (background.shape.x != shape.x || background.shape.y != shape.y)
    {
      cv::resize(bg_float,
                 bg_resized,
                 cv::Size(shape.x, shape.y),
                 0,
                 0,
                 cv::INTER_LINEAR);
    }
    else
    {
      bg_resized = bg_float.clone();
    }

    cv::Mat bg_8u;
    bg_resized.convertTo(bg_8u, CV_8UC1, 255.0 / range, -vmin * 255.0 / range);

    // flip vertically so row 0 is top
    cv::flip(bg_8u, bg_8u, 0);

    cv::cvtColor(bg_8u, img, cv::COLOR_GRAY2BGR);
  }
  else
  {
    img = cv::Mat(shape.y, shape.x, CV_8UC3, cv::Scalar(35, 35, 35));
  }

  // --- Draw scatter items

  const float scale_x = static_cast<float>(shape.x) / width;
  const float scale_y = static_cast<float>(shape.y) / height;

  for (const auto &item : items)
  {
    if (!std::isfinite(item.position.x) || !std::isfinite(item.position.y) ||
        !std::isfinite(item.radius))
    {
      continue;
    }

    const float u = (item.position.x - uv_rect.u_min) / width;
    const float v = (item.position.y - uv_rect.v_min) / height;

    int px = 0;
    int py = 0;
    if (!is_valid_pixel_coord(u * static_cast<float>(shape.x - 1), px) ||
        !is_valid_pixel_coord((1.0f - v) * static_cast<float>(shape.y - 1), py))
    {
      continue;
    }

    const float safe_radius = std::max(0.0f, item.radius);
    const int   rx_px = std::max(
        1,
        static_cast<int>(std::round(safe_radius * scale_x)));
    const int ry_px = std::max(
        1,
        static_cast<int>(std::round(safe_radius * scale_y)));

    const cv::Scalar fill_color = get_scatter_class_color(item.class_id);
    const cv::Scalar edge_color(fill_color[0] * 0.5,
                                fill_color[1] * 0.5,
                                fill_color[2] * 0.5);

    cv::ellipse(img,
                cv::Point(px, py),
                cv::Size(rx_px, ry_px),
                0.0,
                0.0,
                360.0,
                fill_color,
                cv::FILLED,
                cv::LINE_AA);

    if (rx_px > 1 || ry_px > 1)
    {
      cv::ellipse(img,
                  cv::Point(px, py),
                  cv::Size(rx_px, ry_px),
                  0.0,
                  0.0,
                  360.0,
                  edge_color,
                  1,
                  cv::LINE_AA);
    }
  }

  return img;
}

static uint32_t scatter_wang_hash(uint32_t seed)
{
  seed = (seed ^ 61u) ^ (seed >> 16);
  seed *= 9u;
  seed = seed ^ (seed >> 4);
  seed *= 0x27d4eb2du;
  seed = seed ^ (seed >> 15);

  return seed;
}

static float scatter_rand(uint32_t &rng_state)
{
  rng_state ^= (rng_state << 13);
  rng_state ^= (rng_state >> 17);
  rng_state ^= (rng_state << 5);

  return static_cast<float>(rng_state) * (1.f / 4294967296.f);
}

static glm::vec2 separation_direction(float  dx,
                                      float  dy,
                                      float  dist,
                                      size_t idx_a,
                                      size_t idx_b,
                                      size_t iter)
{
  if (dist > 1e-6f)
  {
    return {dx / dist, dy / dist};
  }

  // break symmetry deterministically when items are coincident
  const float angle = static_cast<float>((idx_a + idx_b + iter) % 360) *
                      (std::numbers::pi_v<float> / 180.0f);

  return {std::cos(angle), std::sin(angle)};
}

static std::vector<ps::Point<float, 2>> to_ps_points_2d(
    const std::vector<ScatterItem> &items)
{
  std::vector<ps::Point<float, 2>> points;
  points.reserve(items.size());

  for (const auto &item : items)
  {
    points.push_back({item.position.x, item.position.y});
  }

  return points;
}

} // namespace

// --- Constructors

ScatterField::ScatterField(const std::vector<ScatterItem> &items_in)
    : items(items_in)
{
}

ScatterField::ScatterField(std::vector<ScatterItem> &&items_in) noexcept
    : items(std::move(items_in))
{
}

ScatterField::ScatterField(const Cloud &cloud,
                           uint32_t     class_id,
                           float        default_radius)
{
  items.reserve(cloud.size());

  for (const auto &p : cloud)
  {
    const float r = (p.v > 1e-6f) ? p.v : default_radius;
    items.emplace_back(p.x, p.y, 0.0f, class_id, r);
  }
}

// --- Container accessors

ScatterItem &ScatterField::at(size_t index)
{
  return items.at(index);
}

const ScatterItem &ScatterField::at(size_t index) const
{
  return items.at(index);
}

ScatterItem &ScatterField::back()
{
  return items.back();
}

const ScatterItem &ScatterField::back() const
{
  return items.back();
}

ScatterItem &ScatterField::front()
{
  return items.front();
}

const ScatterItem &ScatterField::front() const
{
  return items.front();
}

// --- Protected helpers

std::string ScatterField::format_summary(const std::string &title,
                                         const std::string &item_label,
                                         const std::string &class_label) const
{
  std::ostringstream ss;
  ss.imbue(std::locale("C"));

  std::map<uint32_t, size_t> class_counts;
  std::map<uint32_t, float>  class_radii_sum;

  for (const auto &item : items)
  {
    class_counts[item.class_id]++;
    class_radii_sum[item.class_id] += item.radius;
  }

  ss << title << " Infos\n";
  ss << "--------------------------------\n";
  ss << " total " << item_label << " : " << items.size() << "\n";
  ss << " " << class_label << " count : " << class_counts.size() << "\n";

  if (items.empty())
  {
    ss << " bbox : (empty)\n";
  }
  else
  {
    const BBox2D bbox = get_bbox();
    ss << " bbox : {" << bbox.min.x << ", " << bbox.max.x << ", " << bbox.min.y
       << ", " << bbox.max.y << "}\n";
  }

  if (!class_counts.empty())
  {
    ss << " " << class_label << " breakdown :\n";

    for (const auto &[c_id, count] : class_counts)
    {
      const float avg_r = class_radii_sum[c_id] / static_cast<float>(count);
      const float pct = 100.0f * static_cast<float>(count) /
                        static_cast<float>(items.size());

      ss << "   - " << class_label << " " << c_id << ": " << count << " "
         << item_label << " (" << std::fixed << std::setprecision(1) << pct
         << "%, avg radius " << std::setprecision(4) << avg_r << ")\n";
    }
  }

  ss << "--------------------------------";

  return ss.str();
}

// --- Operations

void ScatterField::densify(float default_radius)
{
  if (items.size() < 3) return;

  // --- Prepare 2D coordinates for Delaunay triangulation

  const BBox2D bbox = get_bbox();
  const float span = std::max(bbox.max.x - bbox.min.x, bbox.max.y - bbox.min.y);
  const double margin = std::max(1.0, static_cast<double>(span));
  const double min_x = static_cast<double>(bbox.min.x) - margin;
  const double max_x = static_cast<double>(bbox.max.x) + margin;
  const double min_y = static_cast<double>(bbox.min.y) - margin;
  const double max_y = static_cast<double>(bbox.max.y) + margin;

  std::vector<double> coords;
  coords.reserve(2 * items.size());

  const double jitter_scale = std::max(1e-12, static_cast<double>(span) * 1e-7);
  constexpr double k_golden_angle = 2.399963229728653;

  for (size_t k = 0; k < items.size(); ++k)
  {
    double px = static_cast<double>(items[k].position.x);
    double py = static_cast<double>(items[k].position.y);

    if (!std::isfinite(px) || !std::isfinite(py)) return;

    // add a tiny deterministic jitter so coincident points do not degenerate
    // Delaunator's hull
    const double jitter_angle = static_cast<double>(k) * k_golden_angle;
    px += jitter_scale * std::cos(jitter_angle);
    py += jitter_scale * std::sin(jitter_angle);

    coords.push_back(px);
    coords.push_back(py);
  }

  std::vector<size_t> tri;

  try
  {
    delaunator::Delaunator d(coords);
    tri = d.triangles;
  }
  catch (const std::exception &)
  {
    // Delaunator failed (e.g. collinear points); exit gracefully
    return;
  }

  if (tri.empty()) return;

  // --- Compute circumcenters and assign majority class

  std::vector<ScatterItem> new_items;
  new_items.reserve(tri.size() / 3);

  for (size_t k = 0; k < tri.size(); k += 3)
  {
    const size_t i0 = tri[k];
    const size_t i1 = tri[k + 1];
    const size_t i2 = tri[k + 2];

    const double ax = coords[2 * i0];
    const double ay = coords[2 * i0 + 1];
    const double bx = coords[2 * i1];
    const double by = coords[2 * i1 + 1];
    const double cx = coords[2 * i2];
    const double cy = coords[2 * i2 + 1];

    auto [cx_center,
          cy_center] = delaunator::circumcenter(ax, ay, bx, by, cx, cy);

    if (!std::isfinite(cx_center) || !std::isfinite(cy_center)) continue;

    // discard far-flung circumcenters produced by skinny hull triangles
    if (cx_center < min_x || cx_center > max_x || cy_center < min_y ||
        cy_center > max_y)
    {
      continue;
    }

    const uint32_t s0 = items[i0].class_id;
    const uint32_t s1 = items[i1].class_id;
    const uint32_t s2 = items[i2].class_id;
    const uint32_t majority_class = (s1 == s2) ? s1 : s0;

    new_items.emplace_back(static_cast<float>(cx_center),
                           static_cast<float>(cy_center),
                           0.0f,
                           majority_class,
                           default_radius);
  }

  // --- Append new items to ScatterField

  items.insert(items.end(),
               std::make_move_iterator(new_items.begin()),
               std::make_move_iterator(new_items.end()));
}

ScatterField ScatterField::filter_by_class(uint32_t class_id) const
{
  ScatterField filtered;

  for (const auto &item : items)
  {
    if (item.class_id == class_id) filtered.push_back(item);
  }

  return filtered;
}

BBox2D ScatterField::get_bbox() const
{
  if (items.empty()) return BBox2D::unit();

  float xmin = items[0].position.x;
  float xmax = items[0].position.x;
  float ymin = items[0].position.y;
  float ymax = items[0].position.y;

  for (size_t i = 1; i < items.size(); ++i)
  {
    const auto &pos = items[i].position;
    xmin = std::min(xmin, pos.x);
    xmax = std::max(xmax, pos.x);
    ymin = std::min(ymin, pos.y);
    ymax = std::max(ymax, pos.y);
  }

  return BBox2D(xmin, xmax, ymin, ymax);
}

std::vector<uint32_t> ScatterField::get_class_ids() const
{
  std::vector<uint32_t> class_ids;
  class_ids.reserve(items.size());

  for (const auto &item : items)
  {
    class_ids.push_back(item.class_id);
  }

  std::sort(class_ids.begin(), class_ids.end());
  class_ids.erase(std::unique(class_ids.begin(), class_ids.end()),
                  class_ids.end());

  return class_ids;
}

std::vector<float> ScatterField::get_radius() const
{
  std::vector<float> r;
  r.reserve(items.size());

  for (const auto &item : items)
  {
    r.push_back(item.radius);
  }

  return r;
}

std::vector<float> ScatterField::get_x() const
{
  std::vector<float> x;
  x.reserve(items.size());

  for (const auto &item : items)
  {
    x.push_back(item.position.x);
  }

  return x;
}

std::vector<float> ScatterField::get_y() const
{
  std::vector<float> y;
  y.reserve(items.size());

  for (const auto &item : items)
  {
    y.push_back(item.position.y);
  }

  return y;
}

std::vector<float> ScatterField::get_z() const
{
  std::vector<float> z;
  z.reserve(items.size());

  for (const auto &item : items)
  {
    z.push_back(item.position.z);
  }

  return z;
}

void ScatterField::pack_interstitial(size_t        count,
                                     const Array  &density,
                                     float         r_min,
                                     float         r_max,
                                     uint32_t      class_id,
                                     uint32_t      seed,
                                     const UvRect &uv_rect)
{
  if (count == 0) return;

  if (!std::isfinite(r_min) || !std::isfinite(r_max)) return;

  if (r_min > r_max) std::swap(r_min, r_max);

  if (r_max <= 0.0f) return;

  r_min = std::max(r_min, 0.0f);

  BBox2D effective_bbox = uv_rect.to_bbox2d();

  if (std::abs(effective_bbox.max.x - effective_bbox.min.x) < 1e-6f ||
      std::abs(effective_bbox.max.y - effective_bbox.min.y) < 1e-6f)
  {
    effective_bbox = get_bbox();
  }

  const float width = effective_bbox.max.x - effective_bbox.min.x;
  const float height = effective_bbox.max.y - effective_bbox.min.y;
  if (width <= 1e-6f || height <= 1e-6f) return;

  // --- Build two-tier spatial hash grids from existing items

  const float large_threshold = 4.0f * r_max;
  float       max_small_r = r_max;
  float       max_large_r = 0.0f;

  for (const auto &item : items)
  {
    if (item.radius > large_threshold)
    {
      max_large_r = std::max(max_large_r, item.radius);
    }
    else
    {
      max_small_r = std::max(max_small_r, item.radius);
    }
  }

  SpatialHashGrid2D small_grid(2.0f * max_small_r);
  SpatialHashGrid2D large_grid(max_large_r + r_max);
  small_grid.reserve(items.size());

  for (size_t i = 0; i < items.size(); ++i)
  {
    const auto &item = items[i];

    if (item.radius > large_threshold)
    {
      large_grid.insert(item.position.x, item.position.y, i);
    }
    else
    {
      small_grid.insert(item.position.x, item.position.y, i);
    }
  }

  // --- Sample interstitial candidates

  std::mt19937                          gen(seed);
  std::uniform_real_distribution<float> dis_x(effective_bbox.min.x,
                                              effective_bbox.max.x);
  std::uniform_real_distribution<float> dis_y(effective_bbox.min.y,
                                              effective_bbox.max.y);
  std::uniform_real_distribution<float> dis_r(r_min, r_max);

  const bool has_density_input = !density.vector.empty() &&
                                 validate_non_empty(density);
  std::optional<InverseSampler2D> sampler;

  if (has_density_input)
  {
    sampler.emplace(density, seed, effective_bbox);

    if (sampler->get_total_weight() <= 1e-7f)
    {
      sampler.reset();
    }
  }

  constexpr size_t k_attempts_per_item = 20;
  const size_t     max_attempts = (count > std::numeric_limits<size_t>::max() /
                                           k_attempts_per_item)
                                      ? std::numeric_limits<size_t>::max()
                                      : count * k_attempts_per_item;

  size_t accepted = 0;

  for (size_t attempt = 0; attempt < max_attempts && accepted < count;
       ++attempt)
  {
    float cx = 0.0f;
    float cy = 0.0f;

    if (sampler.has_value())
    {
      const glm::vec2 pt = sampler->sample();
      cx = pt.x;
      cy = pt.y;
    }
    else
    {
      cx = dis_x(gen);
      cy = dis_y(gen);
    }

    const float cr = dis_r(gen);
    bool        collides = false;

    auto check_collision = [&](size_t other_idx) -> bool
    {
      const auto &other = items[other_idx];

      if (items_overlap(cx,
                        cy,
                        cr,
                        other.position.x,
                        other.position.y,
                        other.radius))
      {
        collides = true;
        return false;
      }

      return true;
    };

    small_grid.for_each_neighbor(cx, cy, check_collision);

    if (!collides && max_large_r > 0.0f)
    {
      large_grid.for_each_neighbor(cx, cy, check_collision);
    }

    if (!collides)
    {
      items.emplace_back(cx, cy, 0.0f, class_id, cr);
      small_grid.insert(cx, cy, items.size() - 1);
      accepted++;
    }
  }
}

void ScatterField::perturb_positions(float dx, float dy, uint32_t seed)
{
  std::mt19937                          gen(seed);
  std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

  for (auto &item : items)
  {
    item.position.x += dx * dis(gen);
    item.position.y += dy * dis(gen);
  }
}

void ScatterField::prune_by_field_value(const Array  &field_values,
                                        glm::vec2     value_range,
                                        const UvRect &uv_rect)
{
  if (items.empty() || !validate_non_empty(field_values)) return;

  const float dx = uv_rect.u_max - uv_rect.u_min;
  const float dy = uv_rect.v_max - uv_rect.v_min;

  if (std::abs(dx) < 1e-7f || std::abs(dy) < 1e-7f) return;

  std::erase_if(items,
                [&](const ScatterItem &item)
                {
                  if (!uv_rect.contains(item.position.x, item.position.y))
                  {
                    return false;
                  }

                  const float val = field_values.get_value_bilinear(
                      item.position.x,
                      item.position.y,
                      uv_rect);

                  return val < value_range.x || val > value_range.y;
                });
}

void ScatterField::prune_collisions()
{
  if (items.size() < 2) return;

  // sort candidates by radius descending so larger items win collisions
  std::vector<size_t> order(items.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(),
                   order.end(),
                   [&](size_t a, size_t b)
                   { return items[a].radius > items[b].radius; });

  float max_r = 0.0f;
  for (const auto &item : items)
  {
    max_r = std::max(max_r, item.radius);
  }

  const float cell_size = 2.0f * max_r;
  if (cell_size <= 1e-7f) return;

  SpatialHashGrid2D grid(cell_size);
  grid.reserve(items.size());

  std::vector<ScatterItem> retained;
  retained.reserve(items.size());

  for (size_t idx : order)
  {
    const ScatterItem &cand = items[idx];
    bool               collides = false;

    grid.for_each_neighbor(cand.position.x,
                           cand.position.y,
                           [&](size_t ret_idx) -> bool
                           {
                             const ScatterItem &other = retained[ret_idx];

                             if (items_overlap(cand.position.x,
                                               cand.position.y,
                                               cand.radius,
                                               other.position.x,
                                               other.position.y,
                                               other.radius))
                             {
                               collides = true;
                               return false;
                             }

                             return true;
                           });

    if (!collides)
    {
      retained.push_back(cand);
      grid.insert(cand.position.x, cand.position.y, retained.size() - 1);
    }
  }

  items = std::move(retained);
}

void ScatterField::prune_collisions(const ScatterField &other)
{
  if (&other == this)
  {
    prune_collisions();
    return;
  }

  if (items.empty() || other.empty()) return;

  float max_r_other = 0.0f;
  for (const auto &item : other)
  {
    max_r_other = std::max(max_r_other, item.radius);
  }

  float max_r_self = 0.0f;
  for (const auto &item : items)
  {
    max_r_self = std::max(max_r_self, item.radius);
  }

  const float cell_size = max_r_other + max_r_self;
  if (cell_size <= 1e-7f) return;

  SpatialHashGrid2D grid(cell_size);
  grid.reserve(other.size());

  for (size_t i = 0; i < other.size(); ++i)
  {
    grid.insert(other[i].position.x, other[i].position.y, i);
  }

  std::vector<ScatterItem> retained;
  retained.reserve(items.size());

  for (const auto &item : items)
  {
    bool collides = false;

    grid.for_each_neighbor(item.position.x,
                           item.position.y,
                           [&](size_t other_idx) -> bool
                           {
                             const ScatterItem &ref_item = other[other_idx];

                             if (items_overlap(item.position.x,
                                               item.position.y,
                                               item.radius,
                                               ref_item.position.x,
                                               ref_item.position.y,
                                               ref_item.radius))
                             {
                               collides = true;
                               return false;
                             }

                             return true;
                           });

    if (!collides)
    {
      retained.push_back(item);
    }
  }

  items = std::move(retained);
}

void ScatterField::prune_density(const Array  &density_mask,
                                 float         target_ratio,
                                 uint32_t      seed,
                                 const UvRect &uv_rect)
{
  if (!validate_non_empty(density_mask) || items.empty()) return;

  const float dx = uv_rect.u_max - uv_rect.u_min;
  const float dy = uv_rect.v_max - uv_rect.v_min;
  if (std::abs(dx) < 1e-7f || std::abs(dy) < 1e-7f) return;

  // --- Identify items inside the bounding box

  std::vector<size_t> inside_indices;
  inside_indices.reserve(items.size());

  for (size_t i = 0; i < items.size(); ++i)
  {
    if (uv_rect.contains(items[i].position.x, items[i].position.y))
    {
      inside_indices.push_back(i);
    }
  }

  if (inside_indices.empty()) return;

  const float r_target = std::clamp(target_ratio, 0.0f, 1.0f);

  if (r_target <= 1e-6f)
  {
    std::erase_if(
        items,
        [&](const ScatterItem &item)
        { return uv_rect.contains(item.position.x, item.position.y); });
    return;
  }

  if (r_target >= 1.0f - 1e-6f) return;

  // --- Sample local density for items inside bounding box

  const size_t       nb_inside = inside_indices.size();
  std::vector<float> sampled_densities(nb_inside);

  float min_d = std::numeric_limits<float>::infinity();
  float max_d = -std::numeric_limits<float>::infinity();

  for (size_t k = 0; k < nb_inside; ++k)
  {
    const auto &pos = items[inside_indices[k]].position;
    const float d = std::max(
        0.0f,
        density_mask.get_value_bilinear(pos.x, pos.y, uv_rect));

    sampled_densities[k] = d;
    min_d = std::min(min_d, d);
    max_d = std::max(max_d, d);
  }

  // --- Remap acceptance probabilities to match target keep ratio inside bbox

  float low = -max_d;
  float high = 1.0f - min_d;
  float c_best = 0.0f;

  for (int iter = 0; iter < 40; ++iter)
  {
    const float mid = 0.5f * (low + high);
    float       sum_p = 0.0f;

    for (float d : sampled_densities)
    {
      sum_p += std::clamp(d + mid, 0.0f, 1.0f);
    }

    const float expected_ratio = sum_p / static_cast<float>(nb_inside);

    if (expected_ratio < r_target)
    {
      low = mid;
    }
    else
    {
      high = mid;
    }

    c_best = mid;
  }

  // --- Perform density-modulated pruning for items inside bbox

  std::mt19937                          gen(seed);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);

  std::vector<ScatterItem> retained;
  retained.reserve(
      items.size() - nb_inside +
      static_cast<size_t>(std::ceil(r_target * static_cast<float>(nb_inside))));

  size_t k = 0;

  for (size_t i = 0; i < items.size(); ++i)
  {
    if (k < nb_inside && inside_indices[k] == i)
    {
      const float p_accept = std::clamp(sampled_densities[k] + c_best,
                                        0.0f,
                                        1.0f);
      if (dis(gen) < p_accept)
      {
        retained.push_back(items[i]);
      }

      ++k;
    }
    else
    {
      retained.push_back(items[i]);
    }
  }

  items = std::move(retained);
}

void ScatterField::regularize_positions(size_t k_neighbors,
                                        float  step_size,
                                        size_t iterations)
{
  if (items.size() < 2 || k_neighbors == 0 || iterations == 0) return;

  std::vector<ps::Point<float, 2>> points = to_ps_points_2d(items);

  ps::relaxation_ktree<float, 2>(points, k_neighbors, step_size, iterations);

  for (size_t i = 0; i < items.size(); ++i)
  {
    items[i].position.x = points[i][0];
    items[i].position.y = points[i][1];
  }
}

void ScatterField::reinforce_class_clusters(size_t iterations,
                                            size_t k_neighbors,
                                            bool   include_self)
{
  if (items.size() < 2 || k_neighbors == 0 || iterations == 0) return;

  // --- Query nearest neighbors graph once (static positions)

  const std::vector<ps::Point<float, 2>> points = to_ps_points_2d(items);
  const size_t safe_k = std::min(k_neighbors, items.size() - 1);
  const auto   neighbors_idx = ps::nearest_neighbors_indices(points, safe_k);

  // --- Iterative majority class assignment

  std::vector<uint32_t>                next_classes(items.size());
  std::unordered_map<uint32_t, size_t> counts;

  for (size_t iter = 0; iter < iterations; ++iter)
  {
    for (size_t i = 0; i < items.size(); ++i)
    {
      counts.clear();

      if (include_self)
      {
        counts[items[i].class_id]++;
      }

      for (size_t neighbor_idx : neighbors_idx[i])
      {
        counts[items[neighbor_idx].class_id]++;
      }

      uint32_t best_class = items[i].class_id;
      size_t   max_count = 0;

      // check current item class first to favor status quo on ties
      const auto self_it = counts.find(items[i].class_id);
      if (self_it != counts.end())
      {
        best_class = self_it->first;
        max_count = self_it->second;
      }

      for (const auto &[cls_id, count] : counts)
      {
        if (count > max_count || (count == max_count && cls_id < best_class))
        {
          max_count = count;
          best_class = cls_id;
        }
      }

      next_classes[i] = best_class;
    }

    for (size_t i = 0; i < items.size(); ++i)
    {
      items[i].class_id = next_classes[i];
    }
  }
}

void ScatterField::resolve_collisions(size_t iterations,
                                      float  tolerance,
                                      float  step_size,
                                      size_t triangulation_substep)
{
  if (items.size() < 2 || iterations == 0) return;

  const float overlap_factor = 1.0f - std::clamp(tolerance, 0.0f, 1.0f);
  if (overlap_factor <= 0.0f) return;

  const size_t step_freq = std::max<size_t>(1, triangulation_substep);

  std::vector<std::pair<size_t, size_t>> edges;

  for (size_t iter = 0; iter < iterations; ++iter)
  {
    bool rebuilt = false;

    if (iter % step_freq == 0 || edges.empty())
    {
      collect_self_collision_edges(items, overlap_factor, edges);
      rebuilt = true;

      if (edges.empty()) break;
    }

    bool had_collision = false;

    for (const auto &[i, j] : edges)
    {
      const float min_dist = (items[i].radius + items[j].radius) *
                             overlap_factor;
      if (min_dist <= 0.0f) continue;

      const float dx = items[j].position.x - items[i].position.x;
      const float dy = items[j].position.y - items[i].position.y;
      const float dist_sq = dx * dx + dy * dy;

      if (dist_sq < min_dist * min_dist)
      {
        had_collision = true;

        float           dist = std::sqrt(dist_sq);
        const glm::vec2 dir = separation_direction(dx, dy, dist, i, j, iter);
        if (dist <= 1e-6f) dist = 0.0f;

        const float     penetration = min_dist - dist;
        const glm::vec2 delta = 0.5f * step_size * penetration * dir;

        items[i].position.x -= delta.x;
        items[i].position.y -= delta.y;
        items[j].position.x += delta.x;
        items[j].position.y += delta.y;
      }
    }

    if (!had_collision)
    {
      if (rebuilt) break;
      edges.clear();
    }
  }
}

void ScatterField::resolve_collisions(const ScatterField &other,
                                      size_t              iterations,
                                      float               tolerance,
                                      float               step_size,
                                      size_t              triangulation_substep)
{
  if (&other == this)
  {
    resolve_collisions(iterations, tolerance, step_size, triangulation_substep);
    return;
  }

  if (items.empty() || other.empty() || iterations == 0) return;

  const float overlap_factor = 1.0f - std::clamp(tolerance, 0.0f, 1.0f);
  if (overlap_factor <= 0.0f) return;

  const size_t step_freq = std::max<size_t>(1, triangulation_substep);

  std::vector<std::pair<size_t, size_t>> cross_edges;

  for (size_t iter = 0; iter < iterations; ++iter)
  {
    bool rebuilt = false;

    if (iter % step_freq == 0 || cross_edges.empty())
    {
      collect_cross_collision_edges(items, other, overlap_factor, cross_edges);
      rebuilt = true;

      if (cross_edges.empty()) break;
    }

    bool had_collision = false;

    for (const auto &[self_idx, other_idx] : cross_edges)
    {
      const auto &self_item = items[self_idx];
      const auto &other_item = other[other_idx];

      const float min_dist = (self_item.radius + other_item.radius) *
                             overlap_factor;
      if (min_dist <= 0.0f) continue;

      const float dx = self_item.position.x - other_item.position.x;
      const float dy = self_item.position.y - other_item.position.y;
      const float dist_sq = dx * dx + dy * dy;

      if (dist_sq < min_dist * min_dist)
      {
        had_collision = true;

        float           dist = std::sqrt(dist_sq);
        const glm::vec2 dir = separation_direction(dx,
                                                   dy,
                                                   dist,
                                                   self_idx,
                                                   other_idx,
                                                   iter);
        if (dist <= 1e-6f) dist = 0.0f;

        const float     penetration = min_dist - dist;
        const glm::vec2 delta = step_size * penetration * dir;

        items[self_idx].position.x += delta.x;
        items[self_idx].position.y += delta.y;
      }
    }

    if (!had_collision)
    {
      if (rebuilt) break;
      cross_edges.clear();
    }
  }
}

void ScatterField::set_elevation_from_terrain(const Array  &elevation,
                                              const UvRect &uv_rect)
{
  if (!validate_non_empty(elevation)) return;

  const float dx = uv_rect.u_max - uv_rect.u_min;
  const float dy = uv_rect.v_max - uv_rect.v_min;
  if (std::abs(dx) < 1e-7f || std::abs(dy) < 1e-7f) return;

  for (auto &item : items)
  {
    if (!uv_rect.contains(item.position.x, item.position.y)) continue;

    item.position.z = elevation.get_value_bilinear(item.position.x,
                                                   item.position.y,
                                                   uv_rect);
  }
}

void ScatterField::shuffle_classes(float    ratio,
                                   size_t   k_neighbors,
                                   uint32_t seed)
{
  if (items.size() < 2 || ratio <= 0.0f || k_neighbors == 0) return;

  // --- Build 2D point list and query nearest neighbors

  const std::vector<ps::Point<float, 2>> points = to_ps_points_2d(items);
  const size_t safe_k = std::min(k_neighbors, items.size() - 1);
  const auto   neighbors_idx = ps::nearest_neighbors_indices(points, safe_k);

  // --- Select candidate items to shuffle

  std::mt19937 gen(seed);

  std::vector<size_t> perm(items.size());
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), gen);

  const size_t target_count = std::min(
      items.size(),
      static_cast<size_t>(
          std::round(ratio * static_cast<float>(items.size()))));

  // --- Perform neighbor class swaps

  std::vector<size_t> valid_neighbors;

  for (size_t c = 0; c < target_count; ++c)
  {
    const size_t i = perm[c];
    valid_neighbors.clear();

    for (size_t neighbor_idx : neighbors_idx[i])
    {
      if (items[neighbor_idx].class_id != items[i].class_id)
      {
        valid_neighbors.push_back(neighbor_idx);
      }
    }

    if (valid_neighbors.empty()) continue;

    std::uniform_int_distribution<size_t> dis(0, valid_neighbors.size() - 1);
    const size_t chosen_neighbor = valid_neighbors[dis(gen)];

    std::swap(items[i].class_id, items[chosen_neighbor].class_id);
    std::swap(items[i].radius, items[chosen_neighbor].radius);
  }
}

Cloud ScatterField::to_cloud() const
{
  std::vector<Point> pts;
  pts.reserve(items.size());

  for (const auto &item : items)
  {
    pts.push_back(item.to_point());
  }

  return Cloud(std::move(pts));
}

void ScatterField::to_csv(const std::string &fname) const
{
  std::ofstream f(fname, std::ios::out);
  if (!f.is_open())
  {
    hmap::log::warn("ScatterField::to_csv: failed to open file {}", fname);
    return;
  }

  f.imbue(std::locale("C"));
  f << std::fixed << std::setprecision(9);

  for (const auto &item : items)
  {
    f << item.position.x << ',' << item.position.y << ',' << item.position.z
      << ',' << item.class_id << ',' << item.radius << '\n';
  }

  if (!f.good())
  {
    hmap::log::warn("ScatterField::to_csv: write error on file {}", fname);
  }
}

Array ScatterField::to_density_map(glm::ivec2              shape,
                                   float                   sigma,
                                   std::optional<uint32_t> class_id,
                                   bool                    weighted_by_area,
                                   const UvTile           &region,
                                   ICommunicator          &comm) const
{
  if (!validate_shape(shape)) return Array();

  const UvRect uv_rect = region.uv_rect;
  const float  dx = uv_rect.u_max - uv_rect.u_min;
  const float  dy = uv_rect.v_max - uv_rect.v_min;

  if (dx <= 1e-9f || dy <= 1e-9f)
  {
    hmap::log::warn("Invalid uv_rect for to_density_map ({}, {}, {}, {})",
                    uv_rect.u_min,
                    uv_rect.u_max,
                    uv_rect.v_min,
                    uv_rect.v_max);
    return Array(shape, 0.0f);
  }

  // --- Determine effective Gaussian sigma in world coordinates

  const float pixel_size_x = dx / static_cast<float>(shape.x);
  const float pixel_size_y = dy / static_cast<float>(shape.y);
  const float mean_pixel_size = 0.5f * (pixel_size_x + pixel_size_y);

  float effective_sigma = sigma;
  if (effective_sigma <= 0.0f)
  {
    effective_sigma = std::max(2.5f * mean_pixel_size,
                               0.03f * std::min(dx, dy));
  }

  const float sigma_sq = effective_sigma * effective_sigma;
  const float inv_2sigma_sq = 1.0f / (2.0f * sigma_sq);

  // splat footprint radius (3 sigma in pixels)
  const int radius_px_x = static_cast<int>(
      std::ceil(3.0f * effective_sigma / pixel_size_x));
  const int radius_px_y = static_cast<int>(
      std::ceil(3.0f * effective_sigma / pixel_size_y));

  Array density(shape, 0.0f);

  for (const auto &item : items)
  {
    if (class_id.has_value() && item.class_id != class_id.value())
    {
      continue;
    }

    if (!std::isfinite(item.position.x) || !std::isfinite(item.position.y))
    {
      continue;
    }

    float weight = 1.0f;
    if (weighted_by_area)
    {
      weight = std::numbers::pi_v<float> * item.radius * item.radius;
    }

    // item center in cell-centered pixel coordinates
    const float u = (item.position.x - uv_rect.u_min) / dx;
    const float v = (item.position.y - uv_rect.v_min) / dy;

    const float center_px_x = u * static_cast<float>(shape.x) - 0.5f;
    const float center_px_y = v * static_cast<float>(shape.y) - 0.5f;

    const float min_f_i = std::floor(center_px_x -
                                     static_cast<float>(radius_px_x));
    const float max_f_i = std::ceil(center_px_x +
                                    static_cast<float>(radius_px_x));
    const float min_f_j = std::floor(center_px_y -
                                     static_cast<float>(radius_px_y));
    const float max_f_j = std::ceil(center_px_y +
                                    static_cast<float>(radius_px_y));

    if (max_f_i < 0.0f || min_f_i > static_cast<float>(shape.x - 1) ||
        max_f_j < 0.0f || min_f_j > static_cast<float>(shape.y - 1))
    {
      continue;
    }

    const int min_i = static_cast<int>(
        std::clamp(min_f_i, 0.0f, static_cast<float>(shape.x - 1)));
    const int max_i = static_cast<int>(
        std::clamp(max_f_i, 0.0f, static_cast<float>(shape.x - 1)));
    const int min_j = static_cast<int>(
        std::clamp(min_f_j, 0.0f, static_cast<float>(shape.y - 1)));
    const int max_j = static_cast<int>(
        std::clamp(max_f_j, 0.0f, static_cast<float>(shape.y - 1)));

    for (int j = min_j; j <= max_j; ++j)
    {
      const float y_world = uv_rect.v_min +
                            (static_cast<float>(j) + 0.5f) * pixel_size_y;
      const float diff_y = y_world - item.position.y;
      const float diff_y_sq = diff_y * diff_y;

      for (int i = min_i; i <= max_i; ++i)
      {
        const float x_world = uv_rect.u_min +
                              (static_cast<float>(i) + 0.5f) * pixel_size_x;
        const float diff_x = x_world - item.position.x;
        const float dist_sq = diff_x * diff_x + diff_y_sq;

        density(i, j) += weight * std::exp(-dist_sq * inv_2sigma_sq);
      }
    }
  }

  comm.sync_overlap_buffers(density, region, SyncOperation::SmoothBlend);
  remap(density, 0.f, 1.f, comm);

  return density;
}

Array ScatterField::to_heightmap(glm::ivec2              shape,
                                 ScatterShape            shape_type,
                                 float                   height_radius_ratio,
                                 std::optional<uint32_t> class_id,
                                 Array                  *p_rock_map,
                                 uint32_t                seed,
                                 const UvRect           &uv_rect) const
{
  static_assert(sizeof(UvRect) == 4 * sizeof(float) &&
                    std::is_trivially_copyable_v<UvRect>,
                "UvRect must match OpenCL float4 layout");

  if (!validate_shape(shape))
  {
    if (p_rock_map) *p_rock_map = Array();
    return Array();
  }

  if (p_rock_map) *p_rock_map = Array(shape, 0.0f);

  if (items.empty() || height_radius_ratio < 0.0f) return Array(shape, 0.0f);

  const int      num_items = static_cast<int>(items.size());
  Array          heightmap(shape, 0.0f);
  const int      has_filter = class_id.has_value() ? 1 : 0;
  const uint32_t filter_class = class_id.value_or(0u);

  std::vector<float>    pos_rad(num_items * 4, 0.0f);
  std::vector<uint32_t> class_ids(num_items);

  for (int i = 0; i < num_items; ++i)
  {
    pos_rad[i * 4 + 0] = items[i].position.x;
    pos_rad[i * 4 + 1] = items[i].position.y;
    pos_rad[i * 4 + 3] = items[i].radius;
    class_ids[i] = items[i].class_id;
  }

  if (clwrapper::DeviceManager::get_instance().is_ready())
  {
    auto run = clwrapper::Run("scatter_to_heightmap");
    run.bind_buffer<float>("heightmap", heightmap.vector);
    gpu::helper_bind_optional_buffer(run, "rock_map", p_rock_map);
    run.bind_buffer<float>("items_pos_rad", pos_rad);
    run.bind_buffer<uint32_t>("items_class", class_ids);

    run.bind_arguments(num_items,
                       shape.x,
                       shape.y,
                       uv_rect,
                       static_cast<int>(shape_type),
                       height_radius_ratio,
                       seed,
                       has_filter,
                       filter_class,
                       p_rock_map ? 1 : 0);

    run.write_buffer("heightmap");
    run.write_buffer("items_pos_rad");
    run.write_buffer("items_class");

    run.execute(num_items);

    run.read_buffer("heightmap");

    if (p_rock_map)
    {
      run.read_buffer("rock_map");
      clamp(*p_rock_map, 0.0f, 1.0f);
    }
  }
  else
  {
    // fallback CPU implementation
    const float xmin = uv_rect.u_min;
    const float xmax = uv_rect.u_max;
    const float ymin = uv_rect.v_min;
    const float ymax = uv_rect.v_max;
    const float dx_dom = xmax - xmin;
    const float dy_dom = ymax - ymin;

    if (dx_dom <= 0.0f || dy_dom <= 0.0f) return heightmap;

    const float     px = dx_dom / static_cast<float>(shape.x);
    const float     py = dy_dom / static_cast<float>(shape.y);
    constexpr float k_pi = std::numbers::pi_v<float>;
    constexpr float k_two_pi = 2.0f * k_pi;

    for (int i = 0; i < num_items; ++i)
    {
      if (has_filter && class_ids[i] != filter_class) continue;

      const float cx = pos_rad[i * 4 + 0];
      const float cy = pos_rad[i * 4 + 1];
      const float radius = pos_rad[i * 4 + 3];
      if (radius <= 0.0f) continue;

      const int ix_min = std::clamp(
          static_cast<int>(std::floor((cx - radius - xmin) / px)),
          0,
          shape.x - 1);
      const int ix_max = std::clamp(
          static_cast<int>(std::ceil((cx + radius - xmin) / px)),
          0,
          shape.x - 1);
      const int iy_min = std::clamp(
          static_cast<int>(std::floor((cy - radius - ymin) / py)),
          0,
          shape.y - 1);
      const int iy_max = std::clamp(
          static_cast<int>(std::ceil((cy + radius - ymin) / py)),
          0,
          shape.y - 1);

      const float h_max = radius * height_radius_ratio;

      constexpr int max_verts = 8;
      int           n_verts = 6;
      float         thetas[max_verts];
      float         r_verts[max_verts];

      if (shape_type == SCATTER_SHAPE_POLYGON ||
          shape_type == SCATTER_SHAPE_PYRAMID)
      {
        uint32_t rng = scatter_wang_hash(
            seed ^ (static_cast<uint32_t>(i) * 1999u + 17u));
        n_verts = 5 + static_cast<int>(scatter_rand(rng) * 3.99f);
        if (n_verts > max_verts) n_verts = max_verts;

        const float base_rot = scatter_rand(rng) * k_two_pi;

        for (int k = 0; k < n_verts; ++k)
        {
          float angle = base_rot + (k_two_pi * static_cast<float>(k)) /
                                       static_cast<float>(n_verts);
          while (angle < 0.0f)
            angle += k_two_pi;
          while (angle >= k_two_pi)
            angle -= k_two_pi;

          thetas[k] = angle;
          r_verts[k] = radius * (0.65f + 0.35f * scatter_rand(rng));
        }
      }

      for (int iy = iy_min; iy <= iy_max; ++iy)
      {
        const float wy = ymin + (static_cast<float>(iy) + 0.5f) * py;
        const float dy = wy - cy;

        for (int ix = ix_min; ix <= ix_max; ++ix)
        {
          const float wx = xmin + (static_cast<float>(ix) + 0.5f) * px;
          const float dx = wx - cx;
          const float dist = std::sqrt(dx * dx + dy * dy);
          float       shape_val = 0.0f;

          if (shape_type == SCATTER_SHAPE_DISK)
          {
            if (dist < radius)
            {
              const float u = dist / radius;
              shape_val = std::sqrt(std::max(0.0f, 1.0f - u * u));
            }
          }
          else if (shape_type == SCATTER_SHAPE_CONE)
          {
            if (dist < radius)
            {
              const float u = dist / radius;
              shape_val = 1.0f - u;
            }
          }
          else if (shape_type == SCATTER_SHAPE_SMOOTH_DOME)
          {
            if (dist < radius)
            {
              const float u = dist / radius;
              shape_val = 0.5f * (1.0f + std::cos(u * k_pi));
            }
          }
          else if (shape_type == SCATTER_SHAPE_POLYGON ||
                   shape_type == SCATTER_SHAPE_PYRAMID)
          {
            if (dist < 1e-7f)
            {
              shape_val = 1.0f;
            }
            else
            {
              float phi = std::atan2(dy, dx);
              if (phi < 0.0f) phi += k_two_pi;

              float r_poly = radius;

              for (int k = 0; k < n_verts; ++k)
              {
                const int   next_k = (k + 1) % n_verts;
                const float t1 = thetas[k];
                const float t2 = thetas[next_k];

                const bool in_sector = (t1 < t2) ? (phi >= t1 && phi <= t2)
                                                 : (phi >= t1 || phi <= t2);
                if (in_sector)
                {
                  float d_theta = t2 - t1;
                  if (d_theta < 0.0f) d_theta += k_two_pi;

                  float d_phi1 = phi - t1;
                  if (d_phi1 < 0.0f) d_phi1 += k_two_pi;

                  float d_phi2 = t2 - phi;
                  if (d_phi2 < 0.0f) d_phi2 += k_two_pi;

                  const float r1 = r_verts[k];
                  const float r2 = r_verts[next_k];
                  const float denom = r2 * std::sin(d_phi2) +
                                      r1 * std::sin(d_phi1);

                  if (denom > 1e-6f)
                  {
                    r_poly = (r1 * r2 * std::sin(d_theta)) / denom;
                  }

                  break;
                }
              }

              if (dist < r_poly)
              {
                const float u = dist / r_poly;
                shape_val = (shape_type == SCATTER_SHAPE_POLYGON)
                                ? std::sqrt(std::max(0.0f, 1.0f - u * u))
                                : (1.0f - u);
              }
            }
          }

          if (shape_val > 0.0f)
          {
            const float dz = h_max * shape_val;

            if (dz > 0.0f)
            {
              heightmap(ix, iy) += dz;
            }

            if (p_rock_map)
            {
              (*p_rock_map)(ix, iy) += shape_val;
            }
          }
        }
      }
    }

    if (p_rock_map)
    {
      clamp(*p_rock_map, 0.0f, 1.0f);
    }
  }

  return heightmap;
}

std::vector<uint8_t> ScatterField::to_img_8bit(glm::ivec2    shape,
                                               const Array  &background,
                                               const UvRect &uv_rect,
                                               bool          flip_y) const
{
  cv::Mat img = render_scatter_field_mat(items, shape, background, uv_rect);
  if (img.empty()) return {};

  if (!flip_y)
  {
    cv::flip(img, img, 0);
  }

  cv::Mat rgb;
  cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

  if (!rgb.isContinuous()) rgb = rgb.clone();

  std::vector<uint8_t> buffer(rgb.total() * rgb.elemSize());
  std::memcpy(buffer.data(), rgb.data, buffer.size());

  return buffer;
}

void ScatterField::to_ply(const std::string &fname) const
{
  if (items.empty()) return;

  std::vector<float> x;
  std::vector<float> y;
  std::vector<float> z;
  std::vector<float> radius;
  std::vector<float> class_id;

  x.reserve(items.size());
  y.reserve(items.size());
  z.reserve(items.size());
  radius.reserve(items.size());
  class_id.reserve(items.size());

  for (const auto &item : items)
  {
    x.push_back(item.position.x);
    y.push_back(item.position.y);
    z.push_back(item.position.z);
    radius.push_back(item.radius);
    class_id.push_back(static_cast<float>(item.class_id));
  }

  std::map<std::string, std::vector<float>> custom_fields = {
      {"radius", std::move(radius)},
      {"class", std::move(class_id)},
  };

  export_points_to_ply(fname, x, y, z, custom_fields);
}

void ScatterField::to_png(const std::string &fname,
                          glm::ivec2         shape,
                          const Array       &background,
                          const UvRect      &uv_rect) const
{
  cv::Mat img = render_scatter_field_mat(items, shape, background, uv_rect);
  if (img.empty()) return;

  if (!cv::imwrite(fname, img))
  {
    hmap::log::warn("ScatterField::to_png: failed to write file {}", fname);
  }
}

std::string ScatterField::to_string() const
{
  return format_summary("ScatterField", "items", "class");
}

// --- Functions

ScatterField merge_scatter_fields(const std::vector<ScatterField> &fields,
                                  bool merge_by_class)
{
  ScatterField result;
  size_t       total_size = 0;

  for (const auto &f : fields)
  {
    total_size += f.size();
  }

  result.reserve(total_size);

  for (size_t field_idx = 0; field_idx < fields.size(); ++field_idx)
  {
    for (const auto &item : fields[field_idx])
    {
      append_scatter_item(result, item, field_idx, merge_by_class);
    }
  }

  return result;
}

ScatterField merge_scatter_fields(const std::vector<ScatterField> &fields,
                                  const std::vector<BBox2D>       &bboxes,
                                  bool merge_by_class)
{
  if (fields.size() != bboxes.size())
  {
    hmap::log::warn("Field count ({}) does not match bounding box count ({})",
                    fields.size(),
                    bboxes.size());
    return {};
  }

  ScatterField result;
  size_t       total_size = 0;

  for (const auto &f : fields)
  {
    total_size += f.size();
  }

  result.reserve(total_size);

  for (size_t field_idx = 0; field_idx < fields.size(); ++field_idx)
  {
    const auto &field_bbox = bboxes[field_idx];

    for (const auto &item : fields[field_idx])
    {
      const glm::vec2 p2d(item.position.x, item.position.y);

      if (!field_bbox.contains(p2d)) continue;

      bool inside_earlier_bbox = false;

      for (size_t prev_idx = 0; prev_idx < field_idx; ++prev_idx)
      {
        if (bboxes[prev_idx].contains(p2d))
        {
          inside_earlier_bbox = true;
          break;
        }
      }

      if (inside_earlier_bbox) continue;

      append_scatter_item(result, item, field_idx, merge_by_class);
    }
  }

  return result;
}

Array scatter_field_to_heightmap(const ScatterField     &field,
                                 glm::ivec2              shape,
                                 ScatterShape            shape_type,
                                 float                   height_radius_ratio,
                                 std::optional<uint32_t> class_id,
                                 Array                  *p_rock_map,
                                 uint32_t                seed,
                                 const UvRect           &uv_rect)
{
  return field.to_heightmap(shape,
                            shape_type,
                            height_radius_ratio,
                            class_id,
                            p_rock_map,
                            seed,
                            uv_rect);
}

} // namespace hmap
