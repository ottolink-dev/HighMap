/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/opencl/gpu_opencl.hpp"

namespace hmap::gpu
{

Array jagged(const Array  &array,
             glm::vec2     kw,
             float         amp,
             std::uint32_t seed,
             glm::vec2     jitter,
             float         gamma,
             float         angle,
             float         stretch,
             const Array  *p_mask,
             const Array  *p_noise_x,
             const Array  *p_noise_y,
             const UvRect &uv_rect)
{
  if (!validate_non_empty(array)) return Array();
  if (p_mask && !validate_same_shape(array, *p_mask)) return Array(array.shape);
  if (p_noise_x && !validate_same_shape(array, *p_noise_x))
    return Array(array.shape);
  if (p_noise_y && !validate_same_shape(array, *p_noise_y))
    return Array(array.shape);

  const glm::ivec2 shape = array.shape;
  Array            out(shape);

  auto run = clwrapper::Run("jagged");

  run.bind_imagef("in", array.vector, shape.x, shape.y);
  run.bind_imagef("out", out.vector, shape.x, shape.y, true);

  helper_bind_optional_buffer(run, "mask", p_mask);
  helper_bind_optional_buffer(run, "noise_x", p_noise_x);
  helper_bind_optional_buffer(run, "noise_y", p_noise_y);

  run.bind_arguments(shape.x,
                     shape.y,
                     kw.x,
                     kw.y,
                     seed,
                     jitter,
                     amp,
                     gamma,
                     angle,
                     stretch,
                     p_mask ? 1 : 0,
                     p_noise_x ? 1 : 0,
                     p_noise_y ? 1 : 0,
                     uv_rect);

  run.write_imagef("in");
  run.execute({shape.x, shape.y});
  run.read_imagef("out");

  return out;
}

Array jagged(const Array  &array,
             float         kw,
             float         amp,
             std::uint32_t seed,
             glm::vec2     jitter,
             float         gamma,
             float         angle,
             float         stretch,
             const Array  *p_mask,
             const Array  *p_noise_x,
             const Array  *p_noise_y,
             const UvRect &uv_rect)
{
  return jagged(array,
                {kw, kw},
                amp,
                seed,
                jitter,
                gamma,
                angle,
                stretch,
                p_mask,
                p_noise_x,
                p_noise_y,
                uv_rect);
}

Array jagged_fbm(const Array  &array,
                 glm::vec2     kw,
                 float         amp,
                 std::uint32_t seed,
                 int           octaves,
                 float         persistence,
                 float         lacunarity,
                 bool          switch_kx_ky,
                 glm::vec2     jitter,
                 float         gamma,
                 float         angle,
                 float         stretch,
                 float         stretch_decay,
                 const Array  *p_mask,
                 const Array  *p_noise_x,
                 const Array  *p_noise_y,
                 const UvRect &uv_rect)
{
  if (!validate_non_empty(array)) return Array();
  if (p_mask && !validate_same_shape(array, *p_mask)) return Array(array.shape);
  if (p_noise_x && !validate_same_shape(array, *p_noise_x))
    return Array(array.shape);
  if (p_noise_y && !validate_same_shape(array, *p_noise_y))
    return Array(array.shape);

  if (octaves <= 0) return array;

  // same passes as jagged(), each octave reading the output of the previous
  // one on the device
  const glm::ivec2 shape = array.shape;
  Array            out(shape);
  glm::vec2        current_kw = kw;
  float            current_amp = amp;
  std::uint32_t    current_seed = seed;
  const float      decay_base = 1.f - std::clamp(stretch_decay, 0.f, 1.f);

  auto run = clwrapper::Run("jagged");

  run.bind_imagef("in", array.vector, shape.x, shape.y);
  run.bind_imagef("out", out.vector, shape.x, shape.y, true);

  helper_bind_optional_buffer(run, "mask", p_mask);
  helper_bind_optional_buffer(run, "noise_x", p_noise_x);
  helper_bind_optional_buffer(run, "noise_y", p_noise_y);

  run.bind_arguments(shape.x,
                     shape.y,
                     current_kw.x,
                     current_kw.y,
                     current_seed,
                     jitter,
                     current_amp,
                     gamma,
                     angle,
                     stretch,
                     p_mask ? 1 : 0,
                     p_noise_x ? 1 : 0,
                     p_noise_y ? 1 : 0,
                     uv_rect);

  run.write_imagef("in");

  for (int k = 0; k < octaves; ++k)
  {
    if (k > 0)
    {
      float stretch_k = 1.f + (stretch - 1.f) *
                                  std::pow(decay_base, static_cast<float>(k));

      run.copy_imagef("out", "in");
      run.set_argument(7, current_kw.x);
      run.set_argument(8, current_kw.y);
      run.set_argument(9, current_seed);
      run.set_argument(11, current_amp);
      run.set_argument(14, stretch_k);
    }

    run.execute({shape.x, shape.y});

    current_kw *= lacunarity;
    if (switch_kx_ky) std::swap(current_kw.x, current_kw.y);

    current_amp *= persistence;
    current_seed++;
  }

  run.read_imagef("out");

  return out;
}

Array jagged_fbm(const Array  &array,
                 float         kw,
                 float         amp,
                 std::uint32_t seed,
                 int           octaves,
                 float         persistence,
                 float         lacunarity,
                 bool          switch_kx_ky,
                 glm::vec2     jitter,
                 float         gamma,
                 float         angle,
                 float         stretch,
                 float         stretch_decay,
                 const Array  *p_mask,
                 const Array  *p_noise_x,
                 const Array  *p_noise_y,
                 const UvRect &uv_rect)
{
  return jagged_fbm(array,
                    {kw, kw},
                    amp,
                    seed,
                    octaves,
                    persistence,
                    lacunarity,
                    switch_kx_ky,
                    jitter,
                    gamma,
                    angle,
                    stretch,
                    stretch_decay,
                    p_mask,
                    p_noise_x,
                    p_noise_y,
                    uv_rect);
}

} // namespace hmap::gpu
