/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/erosion/hydraulic_erosion.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/interpolate/interpolate_array.hpp"
#include "highmap/multiscale/pyramid.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/operator.hpp"
#include "highmap/range.hpp"

namespace hmap::gpu
{

void hydraulic_particle(Array        &z,
                        int           nparticles,
                        std::uint32_t seed,
                        const Array  *p_bedrock,
                        const Array  *p_erodibility,
                        const Array  *p_moisture_map,
                        const Array  *p_elevation_shift,
                        Array        *p_erosion_map,
                        Array        *p_deposition_map,
                        float         c_capacity,
                        float         c_erosion,
                        float         c_deposition,
                        float         c_inertia,
                        float         c_gravity,
                        float         drag_rate,
                        float         evap_rate,
                        float         talus_slope,
                        float         collapse_rate,
                        int           iterations,
                        float         ridge_sharpening,
                        float         flow_noise)
{
  if (!validate_non_empty(z)) return;
  if (p_bedrock && !validate_same_shape(z, *p_bedrock)) return;
  if (p_erodibility && !validate_same_shape(z, *p_erodibility)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;
  if (p_elevation_shift && !validate_same_shape(z, *p_elevation_shift)) return;

  const glm::ivec2 shape = z.shape;
  ridge_sharpening = std::clamp(ridge_sharpening, 0.f, 1.f);
  flow_noise = std::clamp(flow_noise, 0.f, 1.f);

  Array z_bckp = Array();
  if ((p_erosion_map != nullptr) || (p_deposition_map != nullptr)) z_bckp = z;

  const float zfloor = z.min();

  // B1: multi-pass — split particles across iterations so each pass
  // sees the terrain modifications of the previous one, allowing
  // later particles to follow channels carved by earlier ones
  iterations = std::max(1, iterations);
  int particles_per_pass = std::max(1, nparticles / iterations);

  const float cell_talus = talus_slope / static_cast<float>(shape.x);
  const float talus_retreat_rate = std::clamp(collapse_rate, 0.f, 0.5f) *
                                   (0.5f + 0.5f * ridge_sharpening);
  const float shock_strength = 0.12f * ridge_sharpening /
                               std::sqrt(static_cast<float>(iterations));

  // even number of ping-pong sub-steps so output always lands back in z
  const int sub_pairs = (ridge_sharpening > 0.f) ? (iterations == 1 ? 2 : 1)
                                                 : 0;
  const int sub_iters = 2 * sub_pairs;

  // keep z and auxiliary buffers resident on the GPU across all passes
  auto run = clwrapper::Run("hydraulic_particle");

  run.bind_buffer<float>("z", z.vector);
  helper_bind_optional_buffer(run, "bedrock", p_bedrock);
  helper_bind_optional_buffer(run, "moisture_map", p_moisture_map);
  helper_bind_optional_buffer(run, "elevation_shift", p_elevation_shift);
  helper_bind_optional_buffer(run, "erodibility", p_erodibility);

  run.bind_arguments(shape.x,
                     shape.y,
                     particles_per_pass,
                     seed,
                     c_capacity,
                     c_erosion,
                     c_deposition,
                     c_inertia,
                     c_gravity,
                     drag_rate,
                     evap_rate,
                     cell_talus,
                     collapse_rate,
                     p_bedrock ? 1 : 0,
                     p_moisture_map ? 1 : 0,
                     p_elevation_shift ? 1 : 0,
                     p_erodibility ? 1 : 0,
                     ridge_sharpening,
                     flow_noise);

  run.write_buffer("z");

  std::vector<float> z_tmp;
  const bool use_talus = (ridge_sharpening > 0.f && talus_retreat_rate > 0.f &&
                          sub_iters > 0);
  const bool use_shock = (ridge_sharpening > 0.f && shock_strength > 0.f &&
                          sub_iters > 0);

  if (use_talus || use_shock) z_tmp.resize(z.vector.size());

  auto run_talus_ab = clwrapper::Run("hydraulic_particle_talus_retreat",
                                     run.get_queue());
  auto run_talus_ba = clwrapper::Run("hydraulic_particle_talus_retreat",
                                     run.get_queue());

  if (use_talus)
  {
    run_talus_ab.bind_buffer("z_in", run.get_buffer("z"));
    run_talus_ab.bind_buffer<float>("z_out", z_tmp);
    run_talus_ab.bind_buffer("bedrock", run.get_buffer("bedrock"));
    run_talus_ab.bind_buffer("erodibility", run.get_buffer("erodibility"));
    run_talus_ab.bind_arguments(shape.x,
                                shape.y,
                                seed,
                                cell_talus,
                                talus_retreat_rate,
                                flow_noise,
                                p_bedrock ? 1 : 0,
                                p_erodibility ? 1 : 0);

    run_talus_ba.bind_buffer("z_in", run_talus_ab.get_buffer("z_out"));
    run_talus_ba.bind_buffer("z_out", run.get_buffer("z"));
    run_talus_ba.bind_buffer("bedrock", run.get_buffer("bedrock"));
    run_talus_ba.bind_buffer("erodibility", run.get_buffer("erodibility"));
    run_talus_ba.bind_arguments(shape.x,
                                shape.y,
                                seed,
                                cell_talus,
                                talus_retreat_rate,
                                flow_noise,
                                p_bedrock ? 1 : 0,
                                p_erodibility ? 1 : 0);
  }

  auto run_shock_ab = clwrapper::Run("hydraulic_particle_ridge_sharpen",
                                     run.get_queue());
  auto run_shock_ba = clwrapper::Run("hydraulic_particle_ridge_sharpen",
                                     run.get_queue());

  if (use_shock)
  {
    run_shock_ab.bind_buffer("z_in", run.get_buffer("z"));
    if (use_talus)
      run_shock_ab.bind_buffer("z_out", run_talus_ab.get_buffer("z_out"));
    else
      run_shock_ab.bind_buffer<float>("z_out", z_tmp);
    run_shock_ab.bind_buffer("bedrock", run.get_buffer("bedrock"));
    run_shock_ab.bind_buffer("erodibility", run.get_buffer("erodibility"));
    run_shock_ab.bind_arguments(shape.x,
                                shape.y,
                                shock_strength,
                                p_bedrock ? 1 : 0,
                                p_erodibility ? 1 : 0);

    run_shock_ba.bind_buffer("z_in", run_shock_ab.get_buffer("z_out"));
    run_shock_ba.bind_buffer("z_out", run.get_buffer("z"));
    run_shock_ba.bind_buffer("bedrock", run.get_buffer("bedrock"));
    run_shock_ba.bind_buffer("erodibility", run.get_buffer("erodibility"));
    run_shock_ba.bind_arguments(shape.x,
                                shape.y,
                                shock_strength,
                                p_bedrock ? 1 : 0,
                                p_erodibility ? 1 : 0);
  }

  for (int iter = 0; iter < iterations; ++iter)
  {
    // last pass gets the remainder so total == nparticles
    int pass_particles = (iter == iterations - 1)
                             ? nparticles - iter * particles_per_pass
                             : particles_per_pass;
    if (pass_particles <= 0) break;

    // vary seed per pass to avoid repeating the same particle paths
    std::uint32_t pass_seed = seed +
                              static_cast<std::uint32_t>(iter) *
                                  static_cast<std::uint32_t>(pass_particles) *
                                  2u;

    run.set_argument(7, pass_particles);
    run.set_argument(8, pass_seed);
    run.execute_async(pass_particles);

    if (use_talus)
    {
      run_talus_ab.set_argument(6, pass_seed);
      run_talus_ba.set_argument(6, pass_seed);

      for (int s = 0; s < sub_pairs; ++s)
      {
        run_talus_ab.execute_async({shape.x, shape.y});
        run_talus_ba.execute_async({shape.x, shape.y});
      }
    }

    if (use_shock)
    {
      for (int s = 0; s < sub_pairs; ++s)
      {
        run_shock_ab.execute_async({shape.x, shape.y});
        run_shock_ba.execute_async({shape.x, shape.y});
      }
    }
  }

  run.read_buffer("z");

  extrapolate_borders(z);
  clamp_min(z, zfloor);
  if (p_bedrock) z = maximum(*p_bedrock, z);

  // splatmaps
  if (p_erosion_map)
  {
    *p_erosion_map = z_bckp - z;
    clamp_min(*p_erosion_map, 0.f);
  }

  if (p_deposition_map)
  {
    *p_deposition_map = z - z_bckp;
    clamp_min(*p_deposition_map, 0.f);
  }
}

void hydraulic_particle(Array        &z,
                        const Array  *p_mask,
                        int           nparticles,
                        std::uint32_t seed,
                        const Array  *p_bedrock,
                        const Array  *p_erodibility,
                        const Array  *p_moisture_map,
                        const Array  *p_elevation_shift,
                        Array        *p_erosion_map,
                        Array        *p_deposition_map,
                        float         c_capacity,
                        float         c_erosion,
                        float         c_deposition,
                        float         c_inertia,
                        float         c_gravity,
                        float         drag_rate,
                        float         evap_rate,
                        float         talus_slope,
                        float         collapse_rate,
                        int           iterations,
                        float         ridge_sharpening,
                        float         flow_noise)
{
  apply_with_mask(z,
                  p_mask,
                  [&](Array &a)
                  {
                    gpu::hydraulic_particle(a,
                                            nparticles,
                                            seed,
                                            p_bedrock,
                                            p_erodibility,
                                            p_moisture_map,
                                            p_elevation_shift,
                                            p_erosion_map,
                                            p_deposition_map,
                                            c_capacity,
                                            c_erosion,
                                            c_deposition,
                                            c_inertia,
                                            c_gravity,
                                            drag_rate,
                                            evap_rate,
                                            talus_slope,
                                            collapse_rate,
                                            iterations,
                                            ridge_sharpening,
                                            flow_noise);
                  });
}

void hydraulic_particle_multiscale(Array                  &z,
                                   std::uint32_t           seed,
                                   const std::vector<int> &steps_per_level,
                                   const Array            *p_bedrock,
                                   const Array            *p_erodibility,
                                   const Array            *p_moisture_map,
                                   const Array            *p_elevation_shift,
                                   Array                  *p_erosion_map,
                                   Array                  *p_deposition_map,
                                   float                   particles_ratio,
                                   float                   c_capacity,
                                   float                   c_erosion,
                                   float                   c_deposition,
                                   float                   c_inertia,
                                   float                   c_gravity,
                                   float                   drag_rate,
                                   float                   evap_rate,
                                   float                   talus_slope,
                                   float                   collapse_rate,
                                   float                   mix,
                                   float                   warp,
                                   float                   ridge_sharpening,
                                   float                   flow_noise)
{
  if (!validate_non_empty(z)) return;
  if (p_bedrock && !validate_same_shape(z, *p_bedrock)) return;
  if (p_erodibility && !validate_same_shape(z, *p_erodibility)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;
  if (p_elevation_shift && !validate_same_shape(z, *p_elevation_shift)) return;

  int nlevels = static_cast<int>(steps_per_level.size());
  if (nlevels == 0) return;

  Array z_bckp = Array();
  if ((p_erosion_map != nullptr) || (p_deposition_map != nullptr)) z_bckp = z;

  const float zfloor = z.min();

  std::vector<glm::ivec2> ladder = halving_shapes_n(z.shape, nlevels, 2, true);
  nlevels = static_cast<int>(ladder.size());

  for (int i = 0; i < nlevels; ++i)
  {
    const int level_particles = static_cast<int>(particles_ratio * ladder[i].x *
                                                 ladder[i].y);
    const int level_iterations = std::max(1, steps_per_level[i]);

    Array        lvl_bedrock, lvl_erodibility, lvl_moisture, lvl_shift;
    const Array *p_lvl_bedrock = downsample_optional(p_bedrock,
                                                     ladder[i],
                                                     lvl_bedrock);
    const Array *p_lvl_erodibility = downsample_optional(p_erodibility,
                                                         ladder[i],
                                                         lvl_erodibility);
    const Array *p_lvl_moisture = downsample_optional(p_moisture_map,
                                                      ladder[i],
                                                      lvl_moisture);
    const Array *p_lvl_shift = downsample_optional(p_elevation_shift,
                                                   ladder[i],
                                                   lvl_shift);

    if (i < nlevels - 1)
    {
      Array z_coarse = z.resample_to_shape(ladder[i]);
      Array z_coarse_before = z_coarse;

      gpu::hydraulic_particle(z_coarse,
                              level_particles,
                              seed + static_cast<std::uint32_t>(i * 1000),
                              p_lvl_bedrock,
                              p_lvl_erodibility,
                              p_lvl_moisture,
                              p_lvl_shift,
                              /* p_erosion_map */ nullptr,
                              /* p_deposition_map */ nullptr,
                              c_capacity,
                              c_erosion,
                              c_deposition,
                              c_inertia,
                              c_gravity,
                              drag_rate,
                              evap_rate,
                              talus_slope,
                              collapse_rate,
                              level_iterations,
                              ridge_sharpening,
                              flow_noise);

      // preserve both erosion and deposition with MISE-style
      // detail-attenuated blending
      const Array delta_l = z_coarse - z_coarse_before;
      const Array delta_full = resample_bicubic_warp(
          delta_l,
          z.shape,
          warp,
          seed + static_cast<std::uint32_t>(i * 37));
      const Array z_up = resample_bicubic_warp(
          z_coarse,
          z.shape,
          warp,
          seed + static_cast<std::uint32_t>(i * 37));
      const float mix_c = std::clamp(mix, 0.f, 1.f);

#pragma omp parallel for if (z.shape.y >= 64)
      for (int y = 0; y < z.shape.y; ++y)
      {
        for (size_t k = static_cast<size_t>(y) * z.shape.x;
             k < static_cast<size_t>(y + 1) * z.shape.x;
             ++k)
        {
          const float d_val = delta_full.vector[k];
          const float detail = z.vector[k] - (z_up.vector[k] - d_val);
          const float ad = std::fabs(detail);
          const float cut = std::fabs(d_val);
          const float z_blend = z_up.vector[k] +
                                (ad > 0.f ? detail * ad / (ad + cut) : 0.f);
          z.vector[k] = z.vector[k] + mix_c * (z_blend - z.vector[k]);
        }
      }

      clamp_min(z, zfloor);
      if (p_bedrock) z = maximum(*p_bedrock, z);
    }
    else
    {
      gpu::hydraulic_particle(z,
                              level_particles,
                              seed + static_cast<std::uint32_t>(i * 1000),
                              p_lvl_bedrock,
                              p_lvl_erodibility,
                              p_lvl_moisture,
                              p_lvl_shift,
                              /* p_erosion_map */ nullptr,
                              /* p_deposition_map */ nullptr,
                              c_capacity,
                              c_erosion,
                              c_deposition,
                              c_inertia,
                              c_gravity,
                              drag_rate,
                              evap_rate,
                              talus_slope,
                              collapse_rate,
                              level_iterations,
                              ridge_sharpening,
                              flow_noise);
    }
  }

  // Splatmaps at final full resolution
  if (p_erosion_map)
  {
    *p_erosion_map = z_bckp - z;
    clamp_min(*p_erosion_map, 0.f);
  }

  if (p_deposition_map)
  {
    *p_deposition_map = z - z_bckp;
    clamp_min(*p_deposition_map, 0.f);
  }
}

void hydraulic_particle_multiscale(Array                  &z,
                                   const Array            *p_mask,
                                   std::uint32_t           seed,
                                   const std::vector<int> &steps_per_level,
                                   const Array            *p_bedrock,
                                   const Array            *p_erodibility,
                                   const Array            *p_moisture_map,
                                   const Array            *p_elevation_shift,
                                   Array                  *p_erosion_map,
                                   Array                  *p_deposition_map,
                                   float                   particles_ratio,
                                   float                   c_capacity,
                                   float                   c_erosion,
                                   float                   c_deposition,
                                   float                   c_inertia,
                                   float                   c_gravity,
                                   float                   drag_rate,
                                   float                   evap_rate,
                                   float                   talus_slope,
                                   float                   collapse_rate,
                                   float                   mix,
                                   float                   warp,
                                   float                   ridge_sharpening,
                                   float                   flow_noise)
{
  apply_with_mask(z,
                  p_mask,
                  [&](Array &a)
                  {
                    gpu::hydraulic_particle_multiscale(a,
                                                       seed,
                                                       steps_per_level,
                                                       p_bedrock,
                                                       p_erodibility,
                                                       p_moisture_map,
                                                       p_elevation_shift,
                                                       p_erosion_map,
                                                       p_deposition_map,
                                                       particles_ratio,
                                                       c_capacity,
                                                       c_erosion,
                                                       c_deposition,
                                                       c_inertia,
                                                       c_gravity,
                                                       drag_rate,
                                                       evap_rate,
                                                       talus_slope,
                                                       collapse_rate,
                                                       mix,
                                                       warp,
                                                       ridge_sharpening,
                                                       flow_noise);
                  });
}

} // namespace hmap::gpu
