/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/operator.hpp"
#include "highmap/virtual_array/tile_worker.hpp"

namespace hmap::gpu
{

Array spectral_equalizer(const Array              &array,
                         const std::vector<float> &weights,
                         int                       ir_min,
                         int                       ir_max)
{
  if (!validate_non_empty(array)) return Array();
  if (!validate_non_empty(weights, "weights")) return array;

  const glm::ivec2 &shape = array.shape;
  const size_t      nbands = weights.size();

  if (nbands < 1) return array;

  // --- Define Gaussian half-width

  std::vector<float> tmp = logspace(float(ir_min),
                                    float(ir_max),
                                    static_cast<int>(nbands - 1),
                                    true);

  std::vector<int> irs;
  irs.reserve(tmp.size());

  int prev = 0;
  for (float v : tmp)
  {
    int r = std::max(1, (int)(v + 0.5f));

    // ensure monotonic increase for stability
    if (r <= prev) r = prev + 1;

    prev = r;
    irs.push_back(r);
  }

  // --- Blur pyramid

  std::vector<Array> blurred;
  blurred.reserve(irs.size() + 1);

  blurred.push_back(array); // level 0 = original

  for (int ir : irs)
  {
    Array wrk = array;
    gpu::smooth_cpulse(wrk, ir);
    blurred.push_back(std::move(wrk));
  }

  // --- Weighted rebuild, cell by cell rather than with two temporary arrays
  // --- per band

  Array      out(shape);
  const int  n = (int)out.vector.size();
  const bool use_threads = !in_concurrent_tile_worker();

  for (size_t k = 0; k < nbands; ++k)
  {
    // weights are from low to high wavenumbers
    const float  w = weights[nbands - 1 - k];
    const Array &bk = blurred[k];

    if (k < nbands - 1)
    {
      // band-pass: Bk - Bk+1
      const Array &bk1 = blurred[k + 1];

#pragma omp parallel for schedule(static) if (use_threads)
      for (int q = 0; q < n; q++)
        out.vector[q] += w * (bk.vector[q] - bk1.vector[q]);
    }
    else
    {
      // last band = residual low frequencies
#pragma omp parallel for schedule(static) if (use_threads)
      for (int q = 0; q < n; q++)
        out.vector[q] += w * bk.vector[q];
    }
  }

  return out;
}

Array spectral_equalizer(const Array              &array,
                         const std::vector<float> &weights,
                         int                       ir_min,
                         int                       ir_max,
                         const Array              *p_mask)
{
  if (!validate_non_empty(array)) return Array();
  if (p_mask && !validate_same_shape(array, *p_mask)) return Array(array.shape);
  if (!validate_non_empty(weights, "weights")) return array;

  if (!p_mask)
  {
    return spectral_equalizer(array, weights, ir_min, ir_max);
  }
  else
  {
    Array array_f = array;
    array_f = spectral_equalizer(array_f, weights, ir_min, ir_max);
    return lerp(array, array_f, *(p_mask));
  }
}

} // namespace hmap::gpu
