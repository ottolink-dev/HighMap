/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <cmath>

#include "highmap/array.hpp"
#include "highmap/erosion/aeolian_erosion.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/multiscale/pyramid.hpp"
#include "highmap/operator.hpp"
#include "highmap/range.hpp"

namespace hmap
{

void aeolian_erosion_multiscale(Array        &z,
                                int           steps,
                                std::uint32_t seed,
                                glm::vec2     wind,
                                const Array  *p_bedrock,
                                const Array  *p_vegetation,
                                const Array  *p_abrasion_mask,
                                Array        *p_sediment_map,
                                Array        *p_bedrock_map,
                                float         cell_size,
                                float         matter_to_move,
                                float         sand_repose_angle,
                                float         shadow_angle_min,
                                float         shadow_angle_max,
                                float         max_shadow_dist,
                                float         abrasion_rate,
                                float         repose_rate,
                                int           levels,
                                float         coarse_fraction,
                                int           min_level_size,
                                int           shadow_map_interval,
                                int           repose_interval,
                                float         max_abrasion_depth)
{
  if (!validate_non_empty(z)) return;
  if (p_bedrock && !validate_same_shape(z, *p_bedrock)) return;
  if (p_vegetation && !validate_same_shape(z, *p_vegetation)) return;
  if (p_abrasion_mask && !validate_same_shape(z, *p_abrasion_mask)) return;

  const glm::ivec2 shape = z.shape;

  if (cell_size <= 0.f) cell_size = 1.f / static_cast<float>(shape.x);

  // --- Full-resolution layers

  Array bed(shape, 0.f);
  if (p_bedrock) bed = *p_bedrock;

  Array bed_init = bed;

  Array sed = z - bed;
  clamp_min(sed, 0.f);

  // --- Number of usable levels (level 0 is the full resolution)

  int n_levels = std::max(1, levels);

  while (n_levels > 1)
  {
    const int factor = 1 << (n_levels - 1);

    if (std::min(shape.x, shape.y) / factor >= min_level_size) break;

    n_levels--;
  }

  // --- Steps distribution

  coarse_fraction = std::clamp(coarse_fraction, 0.f, 0.95f);

  const int n_coarse = n_levels - 1;
  const int steps_coarse_total = (n_coarse > 0) ? static_cast<int>(
                                                      coarse_fraction *
                                                      static_cast<float>(steps))
                                                : 0;
  const int steps_per_coarse = (n_coarse > 0) ? steps_coarse_total / n_coarse
                                              : 0;

  int steps_used = 0;

  // --- Loop from the coarsest level to the full resolution

  for (int level = n_levels - 1; level >= 0; --level)
  {
    const bool is_finest = (level == 0);
    const int  factor = 1 << level;

    const int level_steps = is_finest ? std::max(0, steps - steps_used)
                                      : steps_per_coarse;

    steps_used += is_finest ? 0 : level_steps;

    if (level_steps <= 0) continue;

    // seed offset so that levels do not reuse the same random sequence
    const std::uint32_t level_seed = seed +
                                     7919u * static_cast<std::uint32_t>(level);

    if (is_finest)
    {
      Array z_fine = bed + sed;

      aeolian_erosion(z_fine,
                      level_steps,
                      level_seed,
                      wind,
                      &bed,
                      p_vegetation,
                      p_abrasion_mask,
                      &sed,
                      &bed,
                      cell_size,
                      matter_to_move,
                      0,
                      sand_repose_angle,
                      shadow_angle_min,
                      shadow_angle_max,
                      max_shadow_dist,
                      abrasion_rate,
                      repose_rate,
                      0,
                      UvTile::dummy(),
                      SingleArrayComm::instance(),
                      shadow_map_interval,
                      repose_interval,
                      max_abrasion_depth);

      laplace(sed, /* sigma */ 0.125f, /* iterations */ 1);
      if (abrasion_rate > 0.f)
      {
        laplace(bed, /* sigma */ 0.125f, /* iterations */ 1);
        if (max_abrasion_depth > 0.f)
          bed = maximum(bed, bed_init - max_abrasion_depth);
      }

      continue;
    }

    // --- Coarse level: downsample the layers

    const glm::ivec2 shape_l = {std::max(1, shape.x / factor),
                                std::max(1, shape.y / factor)};

    Array bed_l = bed.resample_to_shape(shape_l);
    Array sed_l = sed.resample_to_shape(shape_l);
    clamp_min(sed_l, 0.f);

    Array bed_l0 = bed_l;
    Array sed_l0 = sed_l;

    Array        veg_l, mask_l;
    const Array *p_veg_l = downsample_optional(p_vegetation, shape_l, veg_l);
    const Array *p_mask_l = downsample_optional(p_abrasion_mask,
                                                shape_l,
                                                mask_l);

    Array z_l = bed_l + sed_l;

    aeolian_erosion(z_l,
                    level_steps,
                    level_seed,
                    wind,
                    &bed_l,
                    p_veg_l,
                    p_mask_l,
                    &sed_l,
                    &bed_l,
                    cell_size * static_cast<float>(factor),
                    matter_to_move,
                    0,
                    sand_repose_angle,
                    shadow_angle_min,
                    shadow_angle_max,
                    max_shadow_dist,
                    abrasion_rate,
                    repose_rate,
                    0,
                    UvTile::dummy(),
                    SingleArrayComm::instance(),
                    shadow_map_interval,
                    repose_interval,
                    max_abrasion_depth);

    laplace(sed_l, /* sigma */ 0.125f, /* iterations */ 1);
    if (abrasion_rate > 0.f)
      laplace(bed_l, /* sigma */ 0.125f, /* iterations */ 1);

    // --- Upsample only the changes and apply them to the full resolution

    Array d_sed = (sed_l - sed_l0).resample_to_shape(shape);
    sed += d_sed;
    clamp_min(sed, 0.f);

    if (abrasion_rate > 0.f)
    {
      Array d_bed = (bed_l - bed_l0).resample_to_shape(shape);
      bed += d_bed;
      if (max_abrasion_depth > 0.f)
        bed = maximum(bed, bed_init - max_abrasion_depth);
    }
  }

  // --- Outputs

  z = bed + sed;

  if (p_sediment_map) *p_sediment_map = sed;
  if (p_bedrock_map) *p_bedrock_map = bed;
}

} // namespace hmap

namespace hmap::va
{

void aeolian_erosion(const ComputeMode  &cm,
                     VirtualArray       &z,
                     int                 steps,
                     int                 cutoff_resolution,
                     std::uint32_t       seed,
                     glm::vec2           wind,
                     const VirtualArray *p_bedrock,
                     const VirtualArray *p_vegetation,
                     const VirtualArray *p_abrasion_mask,
                     VirtualArray       *p_sediment_map,
                     VirtualArray       *p_bedrock_map,
                     float               cell_size,
                     float               matter_to_move,
                     float               sand_repose_angle,
                     float               shadow_angle_min,
                     float               shadow_angle_max,
                     float               max_shadow_dist,
                     float               abrasion_rate,
                     float               repose_rate,
                     int                 levels,
                     float               coarse_fraction,
                     int                 min_level_size,
                     int                 shadow_map_interval,
                     int                 repose_interval,
                     float               max_abrasion_depth)
{
  const glm::ivec2 shape = z.shape;
  const int        max_dim = std::max(shape.x, shape.y);

  if (cell_size <= 0.f) cell_size = 1.f / static_cast<float>(shape.x);

  // if the domain already fits inside cutoff_resolution, solve globally
  if (max_dim <= cutoff_resolution)
  {
    Array z_full = z.to_array(cm);
    Array bed_full, veg_full, abr_full;
    Array sed_out, bed_out;

    if (p_bedrock) bed_full = p_bedrock->to_array(cm);
    if (p_vegetation) veg_full = p_vegetation->to_array(cm);
    if (p_abrasion_mask) abr_full = p_abrasion_mask->to_array(cm);

    hmap::aeolian_erosion_multiscale(z_full,
                                     steps,
                                     seed,
                                     wind,
                                     p_bedrock ? &bed_full : nullptr,
                                     p_vegetation ? &veg_full : nullptr,
                                     p_abrasion_mask ? &abr_full : nullptr,
                                     p_sediment_map ? &sed_out : nullptr,
                                     p_bedrock_map ? &bed_out : nullptr,
                                     cell_size,
                                     matter_to_move,
                                     sand_repose_angle,
                                     shadow_angle_min,
                                     shadow_angle_max,
                                     max_shadow_dist,
                                     abrasion_rate,
                                     repose_rate,
                                     levels,
                                     coarse_fraction,
                                     min_level_size,
                                     shadow_map_interval,
                                     repose_interval,
                                     max_abrasion_depth);

    z.from_array(z_full, cm);
    if (p_sediment_map) p_sediment_map->from_array(sed_out, cm);
    if (p_bedrock_map) p_bedrock_map->from_array(bed_out, cm);
    return;
  }

  // global coarse-to-fine solve at cutoff_resolution
  const int coarse_dim = std::max(16, std::min(cutoff_resolution, max_dim));
  const glm::ivec2 coarse_shape = {
      std::max(16, int(std::round(float(shape.x) * coarse_dim / max_dim))),
      std::max(16, int(std::round(float(shape.y) * coarse_dim / max_dim)))};

  Array z_full = z.to_array(cm);
  Array bed_full(shape, 0.f);
  if (p_bedrock) bed_full = p_bedrock->to_array(cm);
  Array bed_init = bed_full;

  Array sed_full = z_full - bed_full;
  clamp_min(sed_full, 0.f);

  Array z_coarse = z_full.resample_to_shape_mean(coarse_shape);
  Array bed_coarse = bed_full.resample_to_shape_mean(coarse_shape);
  Array sed_coarse0 = z_coarse - bed_coarse;
  clamp_min(sed_coarse0, 0.f);
  Array bed_coarse0 = bed_coarse;

  Array veg_coarse, abr_coarse;
  if (p_vegetation)
    veg_coarse = p_vegetation->to_array(cm).resample_to_shape_mean(
        coarse_shape);
  if (p_abrasion_mask)
    abr_coarse = p_abrasion_mask->to_array(cm).resample_to_shape_mean(
        coarse_shape);

  const int fine_steps = std::min(16, std::max(4, steps / 16));
  const int coarse_steps = std::max(1, steps - fine_steps);

  Array sed_coarse_out, bed_coarse_out;
  hmap::aeolian_erosion_multiscale(
      z_coarse,
      coarse_steps,
      seed,
      wind,
      p_bedrock ? &bed_coarse : nullptr,
      p_vegetation ? &veg_coarse : nullptr,
      p_abrasion_mask ? &abr_coarse : nullptr,
      &sed_coarse_out,
      &bed_coarse_out,
      cell_size *
          (static_cast<float>(shape.x) / static_cast<float>(coarse_shape.x)),
      matter_to_move,
      sand_repose_angle,
      shadow_angle_min,
      shadow_angle_max,
      max_shadow_dist,
      abrasion_rate,
      repose_rate,
      levels,
      coarse_fraction,
      min_level_size,
      shadow_map_interval,
      repose_interval,
      max_abrasion_depth);

  // upsample coarse deltas onto the finest level
  Array d_sed = (sed_coarse_out - sed_coarse0).resample_to_shape(shape);
  sed_full += d_sed;
  clamp_min(sed_full, 0.f);

  if (abrasion_rate > 0.f)
  {
    Array d_bed = (bed_coarse_out - bed_coarse0).resample_to_shape(shape);
    bed_full += d_bed;
    if (max_abrasion_depth > 0.f)
      bed_full = maximum(bed_full, bed_init - max_abrasion_depth);
  }

  z_full = bed_full + sed_full;
  z.from_array(z_full, cm);

  VirtualArray bed_va(shape, z.tile_shape, z.halo);
  bed_va.from_array(bed_full, cm);

  if (p_sediment_map)
    *p_sediment_map = VirtualArray(shape, z.tile_shape, z.halo);
  if (p_bedrock_map) *p_bedrock_map = VirtualArray(shape, z.tile_shape, z.halo);

  // tile-by-tile fine refinement (contained within tile halo)
  for_each_tile(
      {&z, &bed_va},
      {&z},
      [&](std::vector<const Array *> p_arrays_in,
          std::vector<Array *>       p_arrays_out,
          const UvTile              &region,
          ICommunicator             &comm)
      {
        const Array *pa_bed = p_arrays_in[1];
        Array       *pa_z = p_arrays_out[0];

        hmap::aeolian_erosion(*pa_z,
                              fine_steps,
                              seed + 1u,
                              wind,
                              pa_bed,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr,
                              cell_size,
                              matter_to_move,
                              0,
                              sand_repose_angle,
                              shadow_angle_min,
                              shadow_angle_max,
                              max_shadow_dist,
                              abrasion_rate,
                              repose_rate,
                              0,
                              region,
                              comm,
                              shadow_map_interval,
                              repose_interval,
                              max_abrasion_depth);
      },
      cm);

  if (p_sediment_map || p_bedrock_map)
  {
    Array z_final = z.to_array(cm);
    if (p_bedrock_map) p_bedrock_map->from_array(bed_full, cm);
    if (p_sediment_map)
    {
      Array sed_final = z_final - bed_full;
      clamp_min(sed_final, 0.f);
      p_sediment_map->from_array(sed_final, cm);
    }
  }
}

} // namespace hmap::va
