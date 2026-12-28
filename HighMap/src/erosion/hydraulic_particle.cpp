/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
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

namespace
{

void compute_erosion_splatmaps(const Array &z_before,
                               const Array &z_after,
                               Array       *p_erosion_map,
                               Array       *p_deposition_map)
{
  if (p_erosion_map)
  {
    *p_erosion_map = z_before - z_after;
    clamp_min(*p_erosion_map, 0.f);
  }

  if (p_deposition_map)
  {
    *p_deposition_map = z_after - z_before;
    clamp_min(*p_deposition_map, 0.f);
  }
}

} // namespace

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
                        float         flow_noise,
                        bool          ridge_reverse)
{
  if (!validate_non_empty(z)) return;
  if (p_bedrock && !validate_same_shape(z, *p_bedrock)) return;
  if (p_erodibility && !validate_same_shape(z, *p_erodibility)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;
  if (p_elevation_shift && !validate_same_shape(z, *p_elevation_shift)) return;

  const glm::ivec2 shape = z.shape;
  if (shape.x < 3 || shape.y < 3 || nparticles <= 0)
  {
    compute_erosion_splatmaps(z, z, p_erosion_map, p_deposition_map);
    return;
  }

  ridge_sharpening = std::clamp(ridge_sharpening, 0.f, 1.f);
  flow_noise = std::clamp(flow_noise, 0.f, 1.f);

  Array z_bckp = Array();
  if ((p_erosion_map != nullptr) || (p_deposition_map != nullptr)) z_bckp = z;

  const float zfloor = z.min();

  // multi-pass: split particles across iterations so each pass sees the
  // terrain modifications of the previous one. When sharpening or flow noise
  // is active, ensure at least 4 interleaved passes (for sufficient particle
  // count) so channels and planar flanks feed back on each other.
  iterations = std::max(1, iterations);
  const int eff_iterations = ((ridge_sharpening > 0.f || flow_noise > 0.f) &&
                              nparticles >= 4096)
                                 ? std::max(iterations, 4)
                                 : iterations;
  int       particles_per_pass = std::max(1, nparticles / eff_iterations);

  const float cell_talus = talus_slope / static_cast<float>(shape.x);

  // resolution-aware total inward normal ridge-pinching displacement budget
  // distributed across passes (preserves peaks, zero thermal flattening)
  const int target_total_steps = (ridge_sharpening > 0.f)
                                     ? std::clamp(
                                           static_cast<int>(std::round(
                                               ridge_sharpening *
                                               static_cast<float>(
                                                   std::max(shape.x, shape.y)) /
                                               16.f)),
                                           6,
                                           64)
                                     : 0;
  const int total_pairs = (target_total_steps + 1) / 2;
  const int sub_pairs = (ridge_sharpening > 0.f)
                            ? std::max(1,
                                       (total_pairs + eff_iterations - 1) /
                                           eff_iterations)
                            : 0;
  const int sub_iters = 2 * sub_pairs;

  const float actual_total_steps = static_cast<float>(eff_iterations *
                                                      sub_iters);
  const float ridge_step_px =
      (ridge_sharpening > 0.f && actual_total_steps > 0.f)
          ? std::min(0.65f,
                     0.55f * ridge_sharpening *
                         std::min(1.f,
                                  static_cast<float>(target_total_steps) /
                                      actual_total_steps))
          : 0.f;

  // --- Setup GPU kernels (buffers remain resident on device across passes)

  // kernel parameter indices matching hydraulic_particle.cl (buffers 0..4)
  constexpr int ARG_IDX_NPARTICLES = 7;
  constexpr int ARG_IDX_PASS_ID = 24;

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
                     flow_noise,
                     static_cast<std::uint32_t>(0));

  run.write_buffer("z");

  const bool use_ridge = (ridge_sharpening > 0.f && ridge_step_px > 0.f &&
                          sub_iters > 0);
  std::vector<float>            z_tmp;
  std::optional<clwrapper::Run> run_ridge_ab;
  std::optional<clwrapper::Run> run_ridge_ba;

  if (use_ridge)
  {
    z_tmp.resize(z.vector.size());
    run_ridge_ab.emplace("hydraulic_particle_ridge_sharpen", run.get_queue());
    run_ridge_ba.emplace("hydraulic_particle_ridge_sharpen", run.get_queue());

    auto bind_ridge_args = [&](clwrapper::Run &r)
    {
      r.bind_buffer("bedrock", run.get_buffer("bedrock"));
      r.bind_buffer("erodibility", run.get_buffer("erodibility"));
      r.bind_arguments(shape.x,
                       shape.y,
                       seed,
                       ridge_step_px,
                       flow_noise,
                       p_bedrock ? 1 : 0,
                       p_erodibility ? 1 : 0,
                       ridge_reverse ? 1 : 0);
    };

    run_ridge_ab->bind_buffer("z_in", run.get_buffer("z"));
    run_ridge_ab->bind_buffer<float>("z_out", z_tmp);
    bind_ridge_args(*run_ridge_ab);

    run_ridge_ba->bind_buffer("z_in", run_ridge_ab->get_buffer("z_out"));
    run_ridge_ba->bind_buffer("z_out", run.get_buffer("z"));
    bind_ridge_args(*run_ridge_ba);
  }

  // --- Execute interleaved erosion and ridge-pinching passes

  for (int iter = 0; iter < eff_iterations; ++iter)
  {
    // last pass gets the remainder so total == nparticles
    int pass_particles = (iter == eff_iterations - 1)
                             ? nparticles - iter * particles_per_pass
                             : particles_per_pass;
    if (pass_particles <= 0) break;

    // vary particle spawn stream per pass while keeping `seed` fixed so
    // rock hardness and flow deflections persist coherently across passes
    run.set_argument(ARG_IDX_NPARTICLES, pass_particles);
    run.set_argument(ARG_IDX_PASS_ID, static_cast<std::uint32_t>(iter));
    run.execute_async(pass_particles);

    if (use_ridge)
    {
      for (int s = 0; s < sub_pairs; ++s)
      {
        run_ridge_ab->execute_async({shape.x, shape.y});
        run_ridge_ba->execute_async({shape.x, shape.y});
      }
    }
  }

  run.read_buffer("z");

  extrapolate_borders(z);
  clamp_min(z, zfloor);
  if (p_bedrock) z = maximum(*p_bedrock, z);

  compute_erosion_splatmaps(z_bckp, z, p_erosion_map, p_deposition_map);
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
                        float         flow_noise,
                        bool          ridge_reverse)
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
                                            flow_noise,
                                            ridge_reverse);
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
                                   float                   flow_noise,
                                   bool                    ridge_reverse)
{
  if (!validate_non_empty(z)) return;
  if (p_bedrock && !validate_same_shape(z, *p_bedrock)) return;
  if (p_erodibility && !validate_same_shape(z, *p_erodibility)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;
  if (p_elevation_shift && !validate_same_shape(z, *p_elevation_shift)) return;

  int nlevels = static_cast<int>(steps_per_level.size());
  if (nlevels == 0 || z.shape.x < 3 || z.shape.y < 3 || particles_ratio <= 0.f)
  {
    compute_erosion_splatmaps(z, z, p_erosion_map, p_deposition_map);
    return;
  }

  Array z_bckp = Array();
  if ((p_erosion_map != nullptr) || (p_deposition_map != nullptr)) z_bckp = z;

  const float zfloor = z.min();

  std::vector<glm::ivec2> ladder = halving_shapes_n(z.shape, nlevels, 3, true);
  nlevels = static_cast<int>(ladder.size());
  const int step_offset = static_cast<int>(steps_per_level.size()) - nlevels;

  for (int i = 0; i < nlevels; ++i)
  {
    const int level_particles = std::max(
        1,
        static_cast<int>(particles_ratio * ladder[i].x * ladder[i].y));
    const int level_iterations = std::max(1, steps_per_level[step_offset + i]);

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
                              flow_noise,
                              ridge_reverse);

      // preserve both erosion and deposition with MISE-style
      // detail-attenuated blending
      const float eff_warp = warp * (1.f + std::clamp(flow_noise, 0.f, 1.f));
      const Array delta_l = z_coarse - z_coarse_before;
      const Array delta_full = resample_bicubic_warp(
          delta_l,
          z.shape,
          eff_warp,
          seed + static_cast<std::uint32_t>(i * 37));
      const Array z_up = resample_bicubic_warp(
          z_coarse,
          z.shape,
          eff_warp,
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
          const float cut = 0.35f * std::fabs(d_val);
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
                              flow_noise,
                              ridge_reverse);
    }
  }

  // splatmaps at final full resolution
  compute_erosion_splatmaps(z_bckp, z, p_erosion_map, p_deposition_map);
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
                                   float                   flow_noise,
                                   bool                    ridge_reverse)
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
                                                       flow_noise,
                                                       ridge_reverse);
                  });
}

} // namespace hmap::gpu
