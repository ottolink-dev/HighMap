/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <functional>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/array/execution.hpp"
#include "highmap/colorize.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/array.hpp"
#include "highmap/range.hpp"
#include "highmap/texture.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

#include "mixbox.h"

namespace hmap
{

namespace
{

// colors c1 and c2 (channels 0 to 2) mixed with the ratio t, out may be c1
void mix_rgb(const float *c1,
             const float *c2,
             float        t,
             MixMethod    method,
             float       *out)
{
  if (method == MM_MIXBOX)
  {
    mixbox_lerp_float(c1[0],
                      c1[1],
                      c1[2],
                      c2[0],
                      c2[1],
                      c2[2],
                      t,
                      &out[0],
                      &out[1],
                      &out[2]);
    return;
  }

  for (int ch = 0; ch < 3; ++ch)
    out[ch] = method == MM_SQRT_AVG
                  ? std::sqrt((1.f - t) * c1[ch] * c1[ch] + t * c2[ch] * c2[ch])
                  : c1[ch] * (1.f - t) + c2[ch] * t;
}

// mix of two textures given by their channels (at least 3, of the shape of
// the mixing ratio t), the channels after the third one mixed linearly
Texture mix_masked_channels(const std::vector<const Array *> &tex1,
                            const std::vector<const Array *> &tex2,
                            const Array                      &t,
                            MixMethod                         method)
{
  const int            nch = (int)std::min(tex1.size(), tex2.size());
  const std::ptrdiff_t n = t.vector.size();
  Texture              out(t.shape, nch);

#pragma omp parallel for if (transform_use_threads(n))
  for (std::ptrdiff_t k = 0; k < n; ++k)
  {
    const float tk = t.vector[k];
    float       c1[3], c2[3], c[3];

    for (int ch = 0; ch < 3; ++ch)
    {
      c1[ch] = tex1[ch]->vector[k];
      c2[ch] = tex2[ch]->vector[k];
    }

    mix_rgb(c1, c2, tk, method, c);

    for (int ch = 0; ch < 3; ++ch)
      out[ch].vector[k] = c[ch];

    for (int ch = 3; ch < nch; ++ch)
      out[ch].vector[k] = tex1[ch]->vector[k] * (1.f - tk) +
                          tex2[ch]->vector[k] * tk;
  }

  return out;
}

} // namespace

Texture mix(const Texture &tex1, const Texture &tex2, MixMethod method)
{
  return mix(std::vector<const Texture *>{&tex1, &tex2}, method);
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

  const int                  num_channels = std::min(tex1.num_channels(),
                                    tex2.num_channels());
  std::vector<const Array *> c1, c2;
  for (int ch = 0; ch < num_channels; ++ch)
  {
    c1.push_back(&tex1[ch]);
    c2.push_back(&tex2[ch]);
  }

  if (gain_factor != 1.f)
  {
    Array t = mask;
    gain(t, gain_factor);
    return mix_masked_channels(c1, c2, t, method);
  }

  return mix_masked_channels(c1, c2, mask, method);
}

Texture mix(const std::array<const Array *, 4> &tex1,
            const std::array<const Array *, 4> &tex2,
            const Array                        &mask,
            MixMethod                           method,
            float                               gain_factor)
{
  if (!validate_non_empty(mask)) return Texture();
  for (const auto *channels : {&tex1, &tex2})
    for (const Array *a : *channels)
      if (!a || !validate_non_empty(*a) || !validate_same_shape(mask, *a))
        return Texture();

  std::vector<const Array *> c1(tex1.begin(), tex1.end());
  std::vector<const Array *> c2(tex2.begin(), tex2.end());

  if (gain_factor != 1.f)
  {
    Array t = mask;
    gain(t, gain_factor);
    return mix_masked_channels(c1, c2, t, method);
  }

  return mix_masked_channels(c1, c2, mask, method);
}

Texture mix(const std::vector<const Texture *> &texs, MixMethod method)
{
  if (texs.empty()) return Texture();

  // validate all textures
  for (const auto *p : texs)
  {
    if (!p || !validate_non_empty(*p, 4) || !validate_channels(*p, 4))
      return Texture();
    if (!validate_same_shape(*texs[0], *p)) return Texture();
  }

  std::vector<std::array<const Array *, 4>> channels;
  channels.reserve(texs.size());
  for (const auto *p : texs)
    channels.push_back({&(*p)[0], &(*p)[1], &(*p)[2], &(*p)[3]});

  return mix(channels, method);
}

Texture mix(const std::vector<std::array<const Array *, 4>> &texs,
            MixMethod                                        method)
{
  if (texs.empty()) return Texture();

  const glm::ivec2 shape = texs[0][0]->shape;
  for (const auto &channels : texs)
  {
    if (channels.size() != 4) return Texture();
    for (const Array *a : channels)
      if (!a || !validate_non_empty(*a) || !validate_same_shape(*texs[0][0], *a))
        return Texture();
  }

  if (texs.size() == 1)
  {
    Texture out(shape, 4);
    for (int ch = 0; ch < 4; ++ch)
      out[ch] = *texs[0][ch];
    return out;
  }

  const std::ptrdiff_t n = shape.x * shape.y;
  Texture              out(shape, 4);

#pragma omp parallel for if (transform_use_threads(n))
  for (std::ptrdiff_t k = 0; k < n; ++k)
  {
    float c[4];
    for (int ch = 0; ch < 4; ++ch)
      c[ch] = texs.front()[ch]->vector[k];

    for (size_t r = 1; r < texs.size(); ++r)
    {
      float c2[4];
      for (int ch = 0; ch < 4; ++ch)
        c2[ch] = texs[r][ch]->vector[k];

      const float a1 = c[3];
      const float a2 = c2[3];

      mix_rgb(c, c2, a2 / (a2 + a1 * (1.f - a2)), method, c);
      c[3] = a1 + a2 * (1.f - a1);
    }

    for (int ch = 0; ch < 4; ++ch)
      out[ch].vector[k] = c[ch];
  }

  return out;
}

namespace
{

// mix_normal_map() on the channels of the base (3, or 4 with the alpha) and
// of the detail (3), checked to be of the same shape
Texture mix_normal_map_channels(const std::vector<const Array *> &base,
                                const std::vector<const Array *> &detail,
                                float                   detail_scaling,
                                NormalMapBlendingMethod blending_method)
{
  const glm::ivec2 shape = base[0]->shape;

  Texture out(shape, 4);
  // Copy alpha from base (or detail)
  if (base.size() == 4)
    out[3] = *base[3];
  else
    out[3] = Array(shape, 1.f);

  std::function<glm::vec3(glm::vec3 &, glm::vec3 &)> blending_fct;

  switch (blending_method)
  {
  case NormalMapBlendingMethod::NMAP_LINEAR:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    { return glm::normalize(n1 + n2); };
    break;
  }
  case NormalMapBlendingMethod::NMAP_DERIVATIVE:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      return glm::normalize(
          glm::vec3(n1.x * n2.z + n2.x * n1.z, n1.y * n2.z + n2.y * n1.z, 1.f));
    };
    break;
  }
  case NormalMapBlendingMethod::NMAP_UDN:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    { return glm::normalize(glm::vec3(n1.x + n2.x, n1.y + n2.y, n1.z)); };
    break;
  }
  case NormalMapBlendingMethod::NMAP_UNITY:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      glm::mat3 nBasis = glm::mat3(glm::vec3(n1.z, n1.y, -n1.x),
                                   glm::vec3(n1.x, n1.z, -n1.y),
                                   glm::vec3(n1.x, n1.y, n1.z));
      return glm::normalize(n2.x * nBasis[0] + n2.y * nBasis[1] +
                            n2.z * nBasis[2]);
    };
    break;
  }
  case NormalMapBlendingMethod::NMAP_WHITEOUT:
  {
    blending_fct = [](glm::vec3 &n1, glm::vec3 &n2)
    {
      return glm::normalize(
          glm::vec3(n1.x + n2.x, n1.y + n2.y, n1.z * n2.z));
    };
    break;
  }
  }

  // rows on several threads, the blending function being only read
#pragma omp parallel for if (!in_concurrent_tile_worker())
  for (int j = 0; j < shape.y; j++)
  {
    for (int i = 0; i < shape.x; i++)
    {
      glm::vec3 v111 = glm::vec3(1.f, 1.f, 1.f);
      glm::vec3 n1 = 2.f * glm::vec3((*base[0])(i, j),
                                     (*base[1])(i, j),
                                     (*base[2])(i, j)) -
                     v111;
      glm::vec3 n2 = 2.f * glm::vec3((*detail[0])(i, j),
                                     (*detail[1])(i, j),
                                     (*detail[2])(i, j)) -
                     v111;

      n2.x *= detail_scaling;
      n2.y *= detail_scaling;

      glm::vec3 n = blending_fct(n1, n2);
      n = 0.5f * (n + v111);

      out(i, j, 0) = n.x;
      out(i, j, 1) = n.y;
      out(i, j, 2) = n.z;
    }
  }

  return out;
}

} // namespace

Texture mix_normal_map(const Texture          &nmap_base,
                       const Texture          &nmap_detail,
                       float                   detail_scaling,
                       NormalMapBlendingMethod blending_method)
{
  if (!validate_non_empty(nmap_base, 3)) return Texture();
  if (!validate_non_empty(nmap_detail, 3)) return Texture();
  if (!validate_same_shape(nmap_base, nmap_detail)) return Texture();

  std::vector<const Array *> base, detail;
  for (int ch = 0; ch < std::min(nmap_base.num_channels(), 4); ++ch)
    base.push_back(&nmap_base[ch]);
  for (int ch = 0; ch < 3; ++ch)
    detail.push_back(&nmap_detail[ch]);

  return mix_normal_map_channels(base, detail, detail_scaling, blending_method);
}

Texture mix_normal_map(const std::vector<const Array *> &nmap_base,
                       const std::vector<const Array *> &nmap_detail,
                       float                             detail_scaling,
                       NormalMapBlendingMethod           blending_method)
{
  if (nmap_base.size() < 3 || nmap_detail.size() < 3) return Texture();
  for (const auto *channels : {&nmap_base, &nmap_detail})
    for (const Array *a : *channels)
      if (!a || !validate_non_empty(*a) ||
          !validate_same_shape(*nmap_base[0], *a))
        return Texture();

  return mix_normal_map_channels(
      {nmap_base.begin(),
       nmap_base.begin() + std::min<size_t>(nmap_base.size(), 4)},
      {nmap_detail.begin(), nmap_detail.begin() + 3},
      detail_scaling,
      blending_method);
}

} // namespace hmap
