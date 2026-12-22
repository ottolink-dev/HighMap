/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

#include <algorithm>
#include <cmath>

#include "highmap/climate/moisture.hpp"
#include "highmap/climate/wind.hpp"
#include "highmap/range.hpp"

namespace hmap
{

namespace
{

inline float sample_bilinear(const Array &a, float x, float y)
{
  x = std::clamp(x, 0.f, static_cast<float>(a.shape.x - 1));
  y = std::clamp(y, 0.f, static_cast<float>(a.shape.y - 1));

  int i0 = static_cast<int>(std::floor(x));
  int j0 = static_cast<int>(std::floor(y));
  int i1 = std::min(i0 + 1, a.shape.x - 1);
  int j1 = std::min(j0 + 1, a.shape.y - 1);

  float fx = x - static_cast<float>(i0);
  float fy = y - static_cast<float>(j0);

  float v00 = a(i0, j0);
  float v10 = a(i1, j0);
  float v01 = a(i0, j1);
  float v11 = a(i1, j1);

  float v0 = v00 + fx * (v10 - v00);
  float v1 = v01 + fx * (v11 - v01);

  return v0 + fy * (v1 - v0);
}

} // namespace

Array moisture(const Array &t,
               const Array &u,
               const Array &v,
               float        sat_scale,
               float        evap_rate,
               float        precip_rate,
               int          n_iter,
               float        dt,
               const Array *p_water_mask,
               const Array *p_w,
               float        uplift_scale,
               Array       *p_precip,
               bool         normalize)
{
  const glm::ivec2 shape = t.shape;

  sat_scale = std::max(0.f, sat_scale);
  evap_rate = std::clamp(evap_rate, 0.f, 1.f);
  precip_rate = std::clamp(precip_rate, 0.f, 1.f);
  uplift_scale = std::max(0.f, uplift_scale);

  Array q_sat(shape);
  Array q(shape);
  Array q_next(shape);

  for (int j = 0; j < shape.y; ++j)
  {
    for (int i = 0; i < shape.x; ++i)
    {
      float t_clamped = std::clamp(t(i, j), 0.f, 1.f);
      float qs = std::exp(sat_scale * (t_clamped - 1.f));
      q_sat(i, j) = qs;
      q(i, j) = 0.5f * qs;
    }
  }

  if (p_precip)
  {
    *p_precip = Array(shape);
    *p_precip = 0.f;
  }

  for (int it = 0; it < n_iter; ++it)
  {
    for (int j = 0; j < shape.y; ++j)
    {
      for (int i = 0; i < shape.x; ++i)
      {
        float x_src = static_cast<float>(i) - dt * u(i, j);
        float y_src = static_cast<float>(j) - dt * v(i, j);

        float q_val = sample_bilinear(q, x_src, y_src);
        float qs = q_sat(i, j);

        if (p_w && (*p_w)(i, j) > 0.f)
          qs *= std::exp(-uplift_scale * (*p_w)(i, j));

        bool is_water = p_water_mask && (*p_water_mask)(i, j) > 0.f;
        if (is_water)
        {
          q_val += evap_rate * (qs - q_val);
        }
        else if (q_val < qs)
        {
          q_val += 0.1f * evap_rate * (qs - q_val);
        }

        if (q_val > qs)
        {
          float dp = precip_rate * (q_val - qs);
          q_val -= dp;
          if (p_precip) (*p_precip)(i, j) += dp;
        }

        q_next(i, j) = std::clamp(q_val, 0.f, 1.f);
      }
    }

    std::swap(q, q_next);
  }

  if (normalize)
  {
    remap(q, 0.f, 1.f);
    if (p_precip) remap(*p_precip, 0.f, 1.f);
  }

  return q;
}

} // namespace hmap

namespace hmap::gpu
{

Array moisture(const Array   &z,
               const Array   &t,
               float          angle,
               float          speed,
               float          sat_scale,
               float          evap_rate,
               float          precip_rate,
               int            n_iter,
               float          dt,
               const Array   *p_water_mask,
               float          uplift_scale,
               Array         *p_precip,
               bool           normalize,
               float          channeling,
               const UvTile  &region,
               ICommunicator &comm)
{
  Array u;
  Array v;
  Array w;

  wind_simulation_3d(z,
                     angle,
                     speed,
                     6,          // nz
                     0.25f,      // layer_depth
                     0.05f,      // stability
                     0.f,        // blocking
                     channeling, // channeling
                     3,          // v_cycles
                     nullptr,
                     &u,
                     &v,
                     &w);

  Array q = hmap::moisture(t,
                           u,
                           v,
                           sat_scale,
                           evap_rate,
                           precip_rate,
                           n_iter,
                           dt,
                           p_water_mask,
                           &w,
                           uplift_scale,
                           p_precip,
                           false);

  comm.sync_overlap_buffers(q, region, SyncOperation::SmoothBlend);

  if (p_precip)
    comm.sync_overlap_buffers(*p_precip, region, SyncOperation::SmoothBlend);

  if (normalize)
  {
    remap(q, 0.f, 1.f, comm);
    if (p_precip) remap(*p_precip, 0.f, 1.f, comm);
  }

  return q;
}

} // namespace hmap::gpu
