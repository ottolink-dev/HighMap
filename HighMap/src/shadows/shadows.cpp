/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/math/constants.hpp"

namespace hmap
{

Array hillshade(const Array &z, float azimuth, float zenith, float talus_ref)
{
  if (!validate_non_empty(z)) return Array();

  float azimuth_rad = M_PI * azimuth / 180.f;
  float zenith_rad = M_PI * zenith / 180.f;

  Array aspect = gradient_angle(z, true);
  Array dn = gradient_norm(z) / talus_ref;
  Array slope = atan(dn);

  Array sh = std::cos(zenith_rad) * cos(slope) +
             std::sin(zenith_rad) * sin(slope) * cos(azimuth_rad - aspect);

  return sh;
}

Array topographic_shading(const Array &z,
                          float        azimuth,
                          float        zenith,
                          float        talus_ref)
{
  if (!validate_non_empty(z)) return Array();

  const float azimuth_rad = M_PI * azimuth / 180.f;
  const float zenith_rad = M_PI * zenith / 180.f;

  Array aspect = gradient_angle(z, true);
  Array dn = gradient_norm(z) / talus_ref;
  Array slope = atan(dn);

  Array sh = cos(slope - zenith_rad) * cos(azimuth_rad - aspect);

  return sh;
}

Array shadow_grid(const Array &z, float shadow_talus)
{
  if (!validate_non_empty(z)) return Array();

  Array sh = Array(z.shape);

  for (int j = 0; j < z.shape.y; j++)
    sh(0, j) = z(0, j);

  for (int j = 0; j < z.shape.y; j++)
    for (int i = 1; i < z.shape.x; i++)
      sh(i, j) = std::max(z(i, j), sh(i - 1, j) - shadow_talus);

  sh -= z;
  sh *= -1.f;

  return sh;
}

Array shadow_grid(const Array &z, float shadow_talus, float azimuth)
{
  if (!validate_non_empty(z)) return Array();

  // direction the light travels
  const float alpha = azimuth * cte::deg_to_rad;
  const float lx = -std::cos(alpha);
  const float ly = -std::sin(alpha);

  // Lines are visited from the lit side, along the dominant axis of the
  // light. The shadow line entering the cell c of a line comes from the
  // cells c and c + o of the previous one, with the weights b and a.
  const bool           along_i = std::fabs(lx) > std::fabs(ly);
  const int            n_march = along_i ? z.shape.x : z.shape.y;
  const int            n_cross = along_i ? z.shape.y : z.shape.x;
  const float          d_march = along_i ? lx : ly;
  const float          d_cross = along_i ? ly : lx;
  const std::ptrdiff_t s_march = along_i ? (lx >= 0.f ? 1 : -1)
                                         : (ly >= 0.f ? z.shape.x : -z.shape.x);
  const std::ptrdiff_t s_cross = along_i ? z.shape.x : 1;
  const std::ptrdiff_t start = s_march > 0
                                   ? 0
                                   : std::ptrdiff_t(n_march - 1) * (-s_march);

  const float t = d_cross / std::max(std::fabs(d_march), 1e-6f);
  const int   o = t >= 0.f ? -1 : 1;
  const float a = std::fabs(t);
  const float b = 1.f - a;
  const float drop = shadow_talus * std::sqrt(1.f + t * t);

  Array        sh(z.shape);
  const float *pz = z.vector.data();
  float       *ps = sh.vector.data();

  std::vector<float> line0(n_cross), line1(n_cross);

  for (int c = 0; c < n_cross; ++c)
  {
    const std::ptrdiff_t k = start + c * s_cross;
    line0[c] = pz[k];
    ps[k] = 0.f;
  }

  for (int m = 1; m < n_march; ++m)
  {
    const std::ptrdiff_t base = start + m * s_march;

    for (int c = 0; c < n_cross; ++c)
    {
      const int            cn = std::clamp(c + o, 0, n_cross - 1);
      const std::ptrdiff_t k = base + c * s_cross;
      const float h = std::max(pz[k], a * line0[cn] + b * line0[c] - drop);

      line1[c] = h;
      ps[k] = pz[k] - h;
    }

    line0.swap(line1);
  }

  return sh;
}

Array shadow_heightmap(const Array &z,
                       float        azimuth,
                       float        zenith,
                       float        distance)
{
  if (!validate_non_empty(z)) return Array();

  // https://www.shadertoy.com/view/Xlsfzl
  Array sh = Array(z.shape);
  float azimuth_rad = -M_PI * azimuth / 180.f;
  float zenith_rad = M_PI * zenith / 180.f;
  float vx = distance * std::cos(azimuth_rad) * (float)(z.shape.x - 1);
  float vy = distance * std::sin(azimuth_rad) * (float)(z.shape.y - 1);

  glm::vec3 light_vector = glm::vec3(vx, vy, std::sin(zenith_rad));

  for (int j = 1; j < z.shape.y - 1; j++)
    for (int i = 1; i < z.shape.x - 1; i++)
    {
      glm::vec3 normal = z.get_normal_at(i, j);
      glm::vec3 pos;

      float ndl = -normal.x * light_vector.x - normal.y * light_vector.y +
                  normal.z * light_vector.z;

      sh(i, j) = 1.f;

      if (ndl > 0.f)
      {
        sh(i, j) = std::max(0.f, sh(i, j) - ndl * 0.6f); // diffuse light

        for (float r = 0.f; r <= 1.f; r += 0.01f)
        {
          pos = {r * light_vector.x + (float)i,
                 r * light_vector.y + (float)j,
                 r * light_vector.z + z(i, j)};

          int ip = (int)pos.x;
          int jp = (int)pos.y;

          if ((ip > 0) and (jp > 0) and (ip < z.shape.x) and (jp < z.shape.y))
          {
            if (pos.z < z(ip, jp) - 0.01f)
            {
              // sh(i, j) = 0.f;
              break;
            }
          }
          else
            break;
        }
      }

      // ambient
      sh(i, j) += std::max(0.f, 0.3f * normal.z);
    }

  fill_borders(sh);

  return sh;
}

} // namespace hmap
