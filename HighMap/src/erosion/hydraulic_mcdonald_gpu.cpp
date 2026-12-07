/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

/* Clean-room port of the flow-coupled particle erosion model from
 * erosiv/soillib (LGPL-3, Nicholas McDonald): persistent discharge/momentum
 * fields couple particles through the mean flow; a bank-stability debris
 * flow runs in the same solver loop against a separate sediment layer. */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/erosion/erosion_parameters.hpp"
#include "highmap/erosion/hydraulic_erosion.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/opencl/gpu_opencl.hpp"

namespace hmap::gpu
{

namespace detail
{

// Runs `steps` erosion iterations on the given model state (all arrays same
// shape).
void mcdonald_run_steps(Array        &bed,
                        Array        &sed,
                        Array        &dis,
                        Array        &mx,
                        Array        &my,
                        const Array  *p_moisture_map,
                        int           steps,
                        std::uint32_t seed,
                        float         world_extent_km,
                        float         z_scale_km,
                        int           samples,
                        int           maxage,
                        float         lrate,
                        float         time_step,
                        float         rainfall,
                        float         evap_rate,
                        float         gravity,
                        float         viscosity,
                        float         bed_shear,
                        float         crit_slope,
                        float         settle_rate,
                        float         thermal_rate,
                        float         deposition_rate,
                        float         suspension_rate,
                        float         exit_slope)
{
  int nx = bed.shape.x;
  int ny = bed.shape.y;

  const float cell_m = world_extent_km * 1e3f / (float)nx;
  const float z_m = z_scale_km * 1e3f;

  // the tracks stay zero on the host, they are uploaded to reset them
  Array tr_d(bed.shape), tr_mx(bed.shape), tr_my(bed.shape);

  // the model state stays on the device for all the steps, the three kernels
  // sharing their buffers and the queue
  auto run_solve = clwrapper::Run("mcdonald_solve");
  run_solve.bind_buffer<float>("bed", bed.vector);
  run_solve.bind_buffer<float>("sed", sed.vector);
  run_solve.bind_buffer<float>("dis", dis.vector);
  run_solve.bind_buffer<float>("mx", mx.vector);
  run_solve.bind_buffer<float>("my", my.vector);
  run_solve.bind_buffer<float>("tr_d", tr_d.vector);
  run_solve.bind_buffer<float>("tr_mx", tr_mx.vector);
  run_solve.bind_buffer<float>("tr_my", tr_my.vector);
  helper_bind_optional_buffer(run_solve, "moisture_map", p_moisture_map);
  run_solve.bind_arguments(nx,
                           ny,
                           samples,
                           seed,
                           (std::uint32_t)0, // step
                           cell_m,
                           z_m,
                           time_step,
                           rainfall,
                           evap_rate,
                           gravity,
                           viscosity,
                           bed_shear,
                           deposition_rate,
                           suspension_rate,
                           exit_slope,
                           maxage,
                           p_moisture_map ? 1 : 0);

  // filter (exponential mix of tracks into flow fields)
  auto run_filter = clwrapper::Run("mcdonald_filter", run_solve.get_queue());
  run_filter.bind_buffer("dis", run_solve.get_buffer("dis"));
  run_filter.bind_buffer("mx", run_solve.get_buffer("mx"));
  run_filter.bind_buffer("my", run_solve.get_buffer("my"));
  run_filter.bind_buffer("tr_d", run_solve.get_buffer("tr_d"));
  run_filter.bind_buffer("tr_mx", run_solve.get_buffer("tr_mx"));
  run_filter.bind_buffer("tr_my", run_solve.get_buffer("tr_my"));
  run_filter.bind_arguments(nx, ny, lrate);

  // debris flow
  auto run_debris = clwrapper::Run("mcdonald_debris", run_solve.get_queue());
  run_debris.bind_buffer("bed", run_solve.get_buffer("bed"));
  run_debris.bind_buffer("sed", run_solve.get_buffer("sed"));
  run_debris.bind_arguments(nx,
                            ny,
                            samples,
                            seed,
                            (std::uint32_t)0, // step
                            cell_m,
                            z_m,
                            time_step,
                            gravity,
                            crit_slope,
                            settle_rate,
                            thermal_rate);

  run_solve.write_buffer("bed");
  run_solve.write_buffer("sed");
  run_solve.write_buffer("dis");
  run_solve.write_buffer("mx");
  run_solve.write_buffer("my");

  for (int step = 0; step < steps; ++step)
  {
    // reset (replaces soillib's reset kernel)
    run_solve.write_buffer("tr_d");
    run_solve.write_buffer("tr_mx");
    run_solve.write_buffer("tr_my");

    run_solve.set_argument(13, (std::uint32_t)step);
    run_solve.execute_async(samples);

    run_filter.execute_async({nx, ny});

    run_debris.set_argument(6, (std::uint32_t)step);
    run_debris.execute_async(samples);
  }

  run_solve.read_buffer("bed");
  run_solve.read_buffer("sed");
  run_solve.read_buffer("dis");
  run_solve.read_buffer("mx");
  run_solve.read_buffer("my");
}

} // namespace detail

void hydraulic_mcdonald(Array                &z,
                        int                   steps,
                        std::uint32_t         seed,
                        const McDonaldParams &params,
                        const Array          *p_moisture_map,
                        Array                *p_sediment_map,
                        Array                *p_discharge_map)
{
  auto p = params.to_physical();
  hydraulic_mcdonald(z,
                     steps,
                     seed,
                     p_moisture_map,
                     p_sediment_map,
                     p_discharge_map,
                     p.world_extent_km,
                     p.z_scale_km,
                     p.samples,
                     p.maxage,
                     p.lrate,
                     p.time_step,
                     p.rainfall,
                     p.evap_rate,
                     p.gravity,
                     p.viscosity,
                     p.bed_shear,
                     p.crit_slope,
                     p.settle_rate,
                     p.thermal_rate,
                     p.deposition_rate,
                     p.suspension_rate,
                     p.exit_slope);
}

void hydraulic_mcdonald(Array        &z,
                        int           steps,
                        std::uint32_t seed,
                        const Array  *p_moisture_map,
                        Array        *p_sediment_map,
                        Array        *p_discharge_map,
                        float         world_extent_km,
                        float         z_scale_km,
                        int           samples,
                        int           maxage,
                        float         lrate,
                        float         time_step,
                        float         rainfall,
                        float         evap_rate,
                        float         gravity,
                        float         viscosity,
                        float         bed_shear,
                        float         crit_slope,
                        float         settle_rate,
                        float         thermal_rate,
                        float         deposition_rate,
                        float         suspension_rate,
                        float         exit_slope)
{
  if (!validate_non_empty(z)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;

  Array sed(z.shape), dis(z.shape), mx(z.shape), my(z.shape);

  detail::mcdonald_run_steps(z,
                             sed,
                             dis,
                             mx,
                             my,
                             p_moisture_map,
                             steps,
                             seed,
                             world_extent_km,
                             z_scale_km,
                             samples,
                             maxage,
                             lrate,
                             time_step,
                             rainfall,
                             evap_rate,
                             gravity,
                             viscosity,
                             bed_shear,
                             crit_slope,
                             settle_rate,
                             thermal_rate,
                             deposition_rate,
                             suspension_rate,
                             exit_slope);

  if (p_sediment_map) *p_sediment_map = sed;
  if (p_discharge_map) *p_discharge_map = dis;

  // total surface = bedrock + sediment
  for (size_t k = 0; k < z.vector.size(); ++k)
    z.vector[k] += sed.vector[k];
}

void hydraulic_mcdonald_multiscale(Array                  &z,
                                   std::uint32_t           seed,
                                   const std::vector<int> &steps_per_level,
                                   const McDonaldParams   &params,
                                   const Array            *p_moisture_map,
                                   Array                  *p_sediment_map,
                                   Array                  *p_discharge_map)
{
  auto p = params.to_physical();
  hydraulic_mcdonald_multiscale(z,
                                seed,
                                steps_per_level,
                                p_moisture_map,
                                p_sediment_map,
                                p_discharge_map,
                                p.world_extent_km,
                                p.z_scale_km,
                                p.samples,
                                p.maxage,
                                p.lrate,
                                p.time_step,
                                p.rainfall,
                                p.evap_rate,
                                p.gravity,
                                p.viscosity,
                                p.bed_shear,
                                p.crit_slope,
                                p.settle_rate,
                                p.thermal_rate,
                                p.deposition_rate,
                                p.suspension_rate,
                                p.exit_slope);
}

void hydraulic_mcdonald_multiscale(Array                  &z,
                                   std::uint32_t           seed,
                                   const std::vector<int> &steps_per_level,
                                   const Array            *p_moisture_map,
                                   Array                  *p_sediment_map,
                                   Array                  *p_discharge_map,
                                   float                   world_extent_km,
                                   float                   z_scale_km,
                                   int                     samples,
                                   int                     maxage,
                                   float                   lrate,
                                   float                   time_step,
                                   float                   rainfall,
                                   float                   evap_rate,
                                   float                   gravity,
                                   float                   viscosity,
                                   float                   bed_shear,
                                   float                   crit_slope,
                                   float                   settle_rate,
                                   float                   thermal_rate,
                                   float                   deposition_rate,
                                   float                   suspension_rate,
                                   float                   exit_slope)
{
  if (!validate_non_empty(z)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;

  int nlevels = (int)steps_per_level.size();
  if (nlevels == 0) return;

  // halving ladder, coarsest first; final level == z.shape
  std::vector<glm::ivec2> ladder(nlevels);
  for (int i = 0; i < nlevels; ++i)
  {
    int shift = nlevels - 1 - i;
    ladder[i] = {std::max(2, z.shape.x >> shift),
                 std::max(2, z.shape.y >> shift)};
  }

  Array bed = z.resample_to_shape(ladder[0]);
  Array sed(ladder[0]), dis(ladder[0]), mx(ladder[0]), my(ladder[0]);

  Array moist;
  if (p_moisture_map) moist = p_moisture_map->resample_to_shape(ladder[0]);

  for (int i = 0; i < nlevels; ++i)
  {
    if (i > 0)
    {
      bed = bed.resample_to_shape(ladder[i]);
      sed = sed.resample_to_shape(ladder[i]);
      dis = dis.resample_to_shape(ladder[i]);
      mx = mx.resample_to_shape(ladder[i]);
      my = my.resample_to_shape(ladder[i]);
      if (p_moisture_map) moist = p_moisture_map->resample_to_shape(ladder[i]);
    }

    detail::mcdonald_run_steps(bed,
                               sed,
                               dis,
                               mx,
                               my,
                               p_moisture_map ? &moist : nullptr,
                               steps_per_level[i],
                               seed + (std::uint32_t)i,
                               world_extent_km,
                               z_scale_km,
                               samples,
                               maxage,
                               lrate,
                               time_step,
                               rainfall,
                               evap_rate,
                               gravity,
                               viscosity,
                               bed_shear,
                               crit_slope,
                               settle_rate,
                               thermal_rate,
                               deposition_rate,
                               suspension_rate,
                               exit_slope);
  }

  if (p_sediment_map) *p_sediment_map = sed;
  if (p_discharge_map) *p_discharge_map = dis;

  z = bed;
  for (size_t k = 0; k < z.vector.size(); ++k)
    z.vector[k] += sed.vector[k];
}

} // namespace hmap::gpu
