/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <functional>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/colorize.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/array.hpp"
#include "highmap/range.hpp"
#include "highmap/texture.hpp"

#include "mixbox.h"

namespace hmap
{

Texture mix(const Texture &tex1, const Texture &tex2, MixMethod method)
{
  if (!validate_non_empty(tex1, 4) || !validate_channels(tex1, 4))
    return Texture();
  if (!validate_non_empty(tex2, 4) || !validate_channels(tex2, 4))
    return Texture();
  if (!validate_same_shape(tex1, tex2)) return Texture();

  Texture out(tex1.shape, 4);

  const Array &a1 = tex1[3];
  const Array &a2 = tex2[3];

  Array t = a2 / (a2 + a1 * (1.f - a2));

  if (method == MM_MIXBOX)
  {
    for (int nch = 0; nch < 3; ++nch)
    {
      out[nch] = Array(tex1.shape, 0.f);
    }

    int size = tex1.shape.x * tex1.shape.y;
    for (int idx = 0; idx < size; ++idx)
    {
      float r1 = tex1[0].vector[idx];
      float g1 = tex1[1].vector[idx];
      float b1 = tex1[2].vector[idx];

      float r2 = tex2[0].vector[idx];
      float g2 = tex2[1].vector[idx];
      float b2 = tex2[2].vector[idx];

      float ratio = t.vector[idx];

      float r, g, b;
      mixbox_lerp_float(r1, g1, b1, r2, g2, b2, ratio, &r, &g, &b);

      out[0].vector[idx] = r;
      out[1].vector[idx] = g;
      out[2].vector[idx] = b;
    }
  }
  else
  {
    for (int nch = 0; nch < 3; ++nch)
    {
      if (method == MM_SQRT_AVG)
      {
        out[nch] = pow((1.f - t) * tex1[nch] * tex1[nch] +
                           t * tex2[nch] * tex2[nch],
                       0.5f);
      }
      else
      {
        out[nch] = lerp(tex1[nch], tex2[nch], t);
      }
    }
  }

  out[3] = a1 + a2 * (1.f - a1);
  return out;
}

Texture mix(const Texture &tex1,
            const Texture &tex2,
            const Array   &mask,
            MixMethod      method,
            float          gain_factor)
{
  if (!validate_non_empty(tex1, 3)) return Texture();
  if (!validate_non_empty(tex2, 3)) return Texture();
  if (!validate_same_shape(tex1, tex2)) return Texture();
  if (!validate_non_empty(mask)) return Texture();
  if (!validate_same_shape(tex1, mask)) return Texture();

  int     num_channels = std::min(tex1.num_channels(), tex2.num_channels());
  Texture out(tex1.shape, num_channels);

  Array t = mask;
  if (gain_factor != 1.f)
  {
    gain(t, gain_factor);
  }

  if (method == MM_MIXBOX)
  {
    for (int nch = 0; nch < 3; ++nch)
    {
      out[nch] = Array(tex1.shape, 0.f);
    }

    int size = tex1.shape.x * tex1.shape.y;
    for (int idx = 0; idx < size; ++idx)
    {
      float r1 = tex1[0].vector[idx];
      float g1 = tex1[1].vector[idx];
      float b1 = tex1[2].vector[idx];

      float r2 = tex2[0].vector[idx];
      float g2 = tex2[1].vector[idx];
      float b2 = tex2[2].vector[idx];

      float ratio = t.vector[idx];

      float r, g, b;
      mixbox_lerp_float(r1, g1, b1, r2, g2, b2, ratio, &r, &g, &b);

      out[0].vector[idx] = r;
      out[1].vector[idx] = g;
      out[2].vector[idx] = b;
    }
  }
  else
  {
    for (int nch = 0; nch < 3; ++nch)
    {
      if (method == MM_SQRT_AVG)
      {
        out[nch] = pow((1.f - t) * tex1[nch] * tex1[nch] +
                           t * tex2[nch] * tex2[nch],
                       0.5f);
      }
      else
      {
        out[nch] = lerp(tex1[nch], tex2[nch], t);
      }
    }
  }

  for (int nch = 3; nch < num_channels; ++nch)
  {
    out[nch] = lerp(tex1[nch], tex2[nch], t);
  }

  return out;
}

Texture mix(const std::vector<const Texture *> &texs, MixMethod method)
{
  if (!validate_non_empty(texs, "Texture list")) return Texture();

  for (const auto *t : texs)
  {
    if (!t)
    {
      hmap::log::warn("Null texture pointer encountered in mix");
      return Texture();
    }
    if (!validate_non_empty(*t, 4) || !validate_channels(*t, 4) ||
        !validate_same_shape(*texs.front(), *t))
    {
      return Texture();
    }
  }

  Texture out = *texs.front();

  for (size_t k = 1; k < texs.size(); ++k)
  {
    out = mix(out, *(texs[k]), method);
  }

  return out;
}

Texture mix_normal_map(const Texture          &nmap_base,
                       const Texture          &nmap_detail,
                       float                   detail_scaling,
                       NormalMapBlendingMethod blending_method)
{
  if (!validate_non_empty(nmap_base, 3)) return Texture();
  if (!validate_non_empty(nmap_detail, 3)) return Texture();
  if (!validate_same_shape(nmap_base, nmap_detail)) return Texture();

  Texture out(nmap_base.shape, 4);
  // Copy alpha from base (or detail)
  if (nmap_base.num_channels() == 4)
    out[3] = nmap_base[3];
  else
    out[3] = Array(nmap_base.shape, 1.f);

  std::function<glm::vec3(glm::vec3 &, glm::vec3 &)> blending_fct;

  switch (blending_method)
  {
  case NormalMapBlendingMethod::NMAP_LINEAR:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2) { return n1 + n2; };
  }
  break;
  case NormalMapBlendingMethod::NMAP_DERIVATIVE:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      return glm::vec3(n1.x * n2.z + n2.x * n1.z,
                       n1.y * n2.z + n2.y * n1.z,
                       n1.z * n2.z);
    };
  }
  break;
  case NormalMapBlendingMethod::NMAP_UDN:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    { return glm::vec3(n1.x + n2.x, n1.y + n2.y, n1.z); };
  }
  break;
  case NormalMapBlendingMethod::NMAP_UNITY:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      glm::vec3 m0 = glm::vec3(n1.z, n1.x, -n1.x);
      glm::vec3 m1 = glm::vec3(n1.x, n1.z, -n1.y);
      glm::vec3 m2 = glm::vec3(n1.x, n1.y, n1.z);

      return glm::vec3(n2.x * m0.x + n2.y * m1.x + n2.z * m2.x,
                       n2.x * m0.y + n2.y * m1.y + n2.z * m2.y,
                       n2.x * m0.z + n2.y * m1.z + n2.z * m2.z);
    };
  }
  break;
  case NormalMapBlendingMethod::NMAP_WHITEOUT:
  default:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    { return glm::vec3(n1.x + n2.x, n1.y + n2.y, n1.z * n2.z); };
  }
  }

  for (int j = 0; j < nmap_base.shape.y; j++)
  {
    for (int i = 0; i < nmap_base.shape.x; i++)
    {
      glm::vec3 v111 = glm::vec3(1.f, 1.f, 1.f);
      glm::vec3 n1 = 2.f * glm::vec3(nmap_base(i, j, 0),
                                     nmap_base(i, j, 1),
                                     nmap_base(i, j, 2)) -
                     v111;
      glm::vec3 n2 = 2.f * glm::vec3(nmap_detail(i, j, 0),
                                     nmap_detail(i, j, 1),
                                     nmap_detail(i, j, 2)) -
                     v111;

      n2.x *= detail_scaling;
      n2.y *= detail_scaling;
      n2.z *= detail_scaling;

      glm::vec3 vn = blending_fct(n1, n2);
      vn = glm::normalize(vn);

      out(i, j, 0) = 0.5f * vn.x + 0.5f;
      out(i, j, 1) = 0.5f * vn.y + 0.5f;
      out(i, j, 2) = 0.5f * vn.z + 0.5f;
    }
  }

  return out;
}

} // namespace hmap
