/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/multiscale/pyramid.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/communicator.hpp"

#include <CL/opencl.hpp>

namespace hmap::gpu
{

float helper_vflow_compute_adaptive_dt(const Array &h,
                                       float        viscosity,
                                       float        power)
{
  float hmax = h.max();
  float href = std::max(hmax, 0.1f);
  float mobility = std::pow(href, power) / viscosity;
  float c = 0.2f; // safety factor
  return c / fmax(mobility, 1e-6f);
}

Array flow_simulation(const Array   &z,
                      float          water_height,
                      const Array   &depth_map,
                      int            iterations,
                      float          dt,
                      bool           flux_diffusion,
                      float          flux_diffusion_strength,
                      float          dry_out_ratio,
                      const Array   *p_rain_map,
                      float          rain_rate,
                      float          evap_rate,
                      bool           outflow_boundaries,
                      Array         *p_vel_u,
                      Array         *p_vel_v,
                      int            sync_interval,
                      const UvTile  &region,
                      ICommunicator &comm)
{
  if (!validate_non_empty(z)) return Array();
  if (!validate_same_shape(z, depth_map)) return Array();
  if (p_rain_map && !validate_same_shape(z, *p_rain_map)) return Array();

  const glm::ivec2 shape = z.shape;

  Array d = water_height * depth_map;
  Array u(shape);
  Array v(shape);

  auto finalize = [&]()
  {
    if (p_vel_u) *p_vel_u = u;
    if (p_vel_v) *p_vel_v = v;

    // remove thin layer of remaining water
    if (dry_out_ratio != 0.f)
    {
      float dmax = d.max();
      water_depth_dry_out(d, dry_out_ratio, nullptr, dmax);
    }
    return d; // water depth
  };

  if (iterations <= 0) return finalize();

  // --- Device state: depth and the four fluxes are ping-pong pairs (A/B).
  // When comm.size() > 1 and sync_interval > 0, simulation runs in batches
  // with boundary synchronization so GPU buffers and host tile memory are
  // released while other tiles execute.

  Array zeros(shape);

  const bool use_rain = rain_rate > 0.f;
  const bool use_map = use_rain && p_rain_map;

  using clwrapper::Direction;

  const int batch_size = (comm.size() > 1 && sync_interval > 0) ? sync_interval
                                                                : iterations;

  for (int it_start = 0; it_start < iterations; it_start += batch_size)
  {
    const int it_end = std::min(iterations, it_start + batch_size);

    {
      // flux pass: (z, fl, fr, ft, fb, d1, fl_out, fr_out, ft_out, fb_out, ...)
      auto run_fp = clwrapper::Run("hydraulic_vpipes_flow_pass");

      run_fp.bind_imagef("z",
                         const_cast<std::vector<float> &>(z.vector),
                         shape.x,
                         shape.y);
      run_fp.bind_imagef("fl_a",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("fr_a",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("ft_a",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("fb_a",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("d_a", d.vector, shape.x, shape.y, Direction::INOUT);
      run_fp.bind_imagef("fl_b",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("fr_b",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("ft_b",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);
      run_fp.bind_imagef("fb_b",
                         zeros.vector,
                         shape.x,
                         shape.y,
                         Direction::INOUT);

      run_fp.bind_arguments(shape.x,
                            shape.y,
                            dt,
                            flux_diffusion ? 1 : 0,
                            flux_diffusion_strength,
                            outflow_boundaries ? 1 : 0);

      // water pass: (z, fl, fr, ft, fb, d1, d2_out, u_out, v_out, ...)
      auto run_wa = clwrapper::Run("hydraulic_vpipes_water_pass",
                                   run_fp.get_queue());

      run_wa.bind_image2d("z", run_fp.get_image2d("z"));
      run_wa.bind_image2d("fl_b", run_fp.get_image2d("fl_b"));
      run_wa.bind_image2d("fr_b", run_fp.get_image2d("fr_b"));
      run_wa.bind_image2d("ft_b", run_fp.get_image2d("ft_b"));
      run_wa.bind_image2d("fb_b", run_fp.get_image2d("fb_b"));
      run_wa.bind_image2d("d_a", run_fp.get_image2d("d_a"));
      run_wa.bind_imagef("d_b", d.vector, shape.x, shape.y, Direction::INOUT);
      run_wa.bind_imagef("u", u.vector, shape.x, shape.y, Direction::OUT);
      run_wa.bind_imagef("v", v.vector, shape.x, shape.y, Direction::OUT);

      run_wa.bind_arguments(shape.x,
                            shape.y,
                            dt,
                            water_height,
                            evap_rate,
                            outflow_boundaries ? 1 : 0);

      // rain pass: (d_in, rain_map, d_out, nx, ny, amount, use_map)
      std::unique_ptr<clwrapper::Run> run_rain;

      if (use_rain)
      {
        run_rain = std::make_unique<clwrapper::Run>(
            "hydraulic_vpipes_rain_pass",
            run_fp.get_queue());

        run_rain->bind_image2d("d_a", run_fp.get_image2d("d_a"));
        run_rain->bind_imagef(
            "rain",
            use_map ? const_cast<std::vector<float> &>(p_rain_map->vector)
                    : zeros.vector,
            shape.x,
            shape.y);
        run_rain->bind_image2d("d_b", run_wa.get_image2d("d_b"));
        run_rain->bind_arguments(shape.x,
                                 shape.y,
                                 rain_rate * dt,
                                 use_map ? 1 : 0);
      }

      // ping-pong handles
      const std::array<cl::Image2D, 2> img_d = {
          run_fp.get_image2d("d_a").cl_image,
          run_wa.get_image2d("d_b").cl_image};

      const std::array<std::array<cl::Image2D, 4>, 2> img_f = {
          {{run_fp.get_image2d("fl_a").cl_image,
            run_fp.get_image2d("fr_a").cl_image,
            run_fp.get_image2d("ft_a").cl_image,
            run_fp.get_image2d("fb_a").cl_image},
           {run_fp.get_image2d("fl_b").cl_image,
            run_fp.get_image2d("fr_b").cl_image,
            run_fp.get_image2d("ft_b").cl_image,
            run_fp.get_image2d("fb_b").cl_image}}};

      int dc = 0; // index of the current depth image
      int fc = 0; // index of the current flux images

      for (int it = it_start; it < it_end; ++it)
      {
        // continuous rainfall: d[dc] + rain -> d[1 - dc]
        if (use_rain)
        {
          run_rain->set_argument(0, img_d[dc]);
          run_rain->set_argument(2, img_d[1 - dc]);
          run_rain->execute_async({shape.x, shape.y});
          dc = 1 - dc;
        }

        // flux update: reads f[fc], d[dc]; writes f[1 - fc]
        for (int k = 0; k < 4; ++k)
          run_fp.set_argument(1 + k, img_f[fc][k]);
        run_fp.set_argument(5, img_d[dc]);
        for (int k = 0; k < 4; ++k)
          run_fp.set_argument(6 + k, img_f[1 - fc][k]);

        run_fp.execute_async({shape.x, shape.y});

        // water transport: reads f[1 - fc], d[dc]; writes d[1 - dc], u, v
        for (int k = 0; k < 4; ++k)
          run_wa.set_argument(1 + k, img_f[1 - fc][k]);
        run_wa.set_argument(5, img_d[dc]);
        run_wa.set_argument(6, img_d[1 - dc]);

        run_wa.execute_async({shape.x, shape.y});

        fc = 1 - fc;
        dc = 1 - dc;
      }

      run_wa.finish();

      // retrieve results (both depth images map to the host array `d`)
      run_wa.read_imagef(dc == 0 ? "d_a" : "d_b");

      if (it_end >= iterations)
      {
        if (p_vel_u) run_wa.read_imagef("u");
        if (p_vel_v) run_wa.read_imagef("v");
      }
    }

    if (it_end < iterations)
    {
      comm.sync_overlap_buffers(d, region, SyncOperation::SmoothBlend);
    }
  }

  comm.sync_overlap_buffers(d, region, SyncOperation::SmoothBlend);

  return finalize();
}

Array flow_simulation_viscous(const Array   &z,
                              float          water_height,
                              const Array   &depth_map,
                              int            iterations,
                              float          dt,
                              float          dry_out_ratio,
                              float          viscosity,
                              float          power,
                              float          evap_rate,
                              bool           outflow_boundaries,
                              float          yield_stress,
                              float          friction_slope,
                              float          solidification_rate,
                              float          inflow_ratio,
                              int            sync_interval,
                              const UvTile  &region,
                              ICommunicator &comm)
{
  if (!validate_non_empty(z)) return Array();
  if (!validate_same_shape(z, depth_map)) return Array();

  const glm::ivec2 shape = z.shape;

  const bool use_inflow = inflow_ratio > 0.f;
  const int  inflow_iters = use_inflow
                                ? std::max(
                                     1,
                                     int(std::clamp(inflow_ratio, 0.f, 1.f) *
                                         float(iterations)))
                                : 0;
  const bool use_solid = solidification_rate > 0.f;

  // mobile depth `d` and frozen/solidified bed layer `s`
  Array d = use_inflow ? Array(shape, 0.f) : (water_height * depth_map);
  Array s(shape, 0.f);
  Array z_eff = z;

  auto finalize = [&]()
  {
    Array total = use_solid ? (d + s) : d;

    // remove thin layer of remaining material
    if (dry_out_ratio != 0.f)
    {
      float dmax = total.max();
      water_depth_dry_out(total, dry_out_ratio, nullptr, dmax);
    }

    return total;
  };

  if (iterations <= 0) return finalize();

  // --- Device state: depth is processed in batches between boundary
  // synchronizations so GPU buffers and host tile memory are released while
  // other tiles execute

  using clwrapper::Direction;

  // normalized grid spacing (domain width = 1.0)
  const float dx = 1.f / float(std::max(1, shape.x));

  // with the rational flux limiter phi(r) = r / (1 + r), the solver is
  // unconditionally stable for any positive dt; default scales safely with grid
  // spacing
  if (dt <= 0.f) dt = 0.05f;

  const float h_ref = std::max(water_height * 0.25f, 1e-3f);
  const float inflow_amount = use_inflow ? (water_height / float(inflow_iters))
                                         : 0.f;

  Array coeff(shape, 0.f);

  const int batch_size = (comm.size() > 1 && sync_interval > 0) ? sync_interval
                                                                : iterations;

  for (int it_start = 0; it_start < iterations; it_start += batch_size)
  {
    const int it_end = std::min(iterations, it_start + batch_size);

    {
      // pass 1: outgoing limited mobility coefficient `c`
      auto run_coeff = clwrapper::Run("shallow_viscous_flow_coeff");

      run_coeff.bind_imagef("z_a",
                            const_cast<std::vector<float> &>(z_eff.vector),
                            shape.x,
                            shape.y,
                            use_solid ? Direction::INOUT : Direction::IN);
      run_coeff.bind_imagef("d_a",
                            d.vector,
                            shape.x,
                            shape.y,
                            Direction::INOUT);
      run_coeff.bind_imagef("c",
                            coeff.vector,
                            shape.x,
                            shape.y,
                            Direction::INOUT);

      run_coeff.bind_arguments(shape.x,
                               shape.y,
                               dt,
                               dx,
                               viscosity,
                               power,
                               yield_stress,
                               friction_slope,
                               outflow_boundaries ? 1 : 0);

      // pass 2: exact conservative gather
      auto run_upd = clwrapper::Run("shallow_viscous_flow_update",
                                    run_coeff.get_queue());

      run_upd.bind_image2d("z_a", run_coeff.get_image2d("z_a"));
      run_upd.bind_image2d("d_a", run_coeff.get_image2d("d_a"));
      run_upd.bind_image2d("c", run_coeff.get_image2d("c"));
      run_upd.bind_imagef("d_b", d.vector, shape.x, shape.y, Direction::INOUT);

      run_upd.bind_arguments(shape.x,
                             shape.y,
                             dt,
                             dx,
                             yield_stress,
                             friction_slope,
                             evap_rate,
                             outflow_boundaries ? 1 : 0);

      // optional inflow pass (reuses hydraulic_vpipes_rain_pass)
      std::unique_ptr<clwrapper::Run> run_inflow;
      if (use_inflow)
      {
        run_inflow = std::make_unique<clwrapper::Run>(
            "hydraulic_vpipes_rain_pass",
            run_coeff.get_queue());

        run_inflow->bind_image2d("d_a", run_coeff.get_image2d("d_a"));
        run_inflow->bind_imagef(
            "dmap",
            const_cast<std::vector<float> &>(depth_map.vector),
            shape.x,
            shape.y);
        run_inflow->bind_image2d("d_b", run_upd.get_image2d("d_b"));
        run_inflow->bind_arguments(shape.x, shape.y, inflow_amount, 1);
      }

      // optional solidification pass
      std::unique_ptr<clwrapper::Run> run_solid;
      cl::Image2D                     img_z_base;
      std::array<cl::Image2D, 2>      img_s;
      std::array<cl::Image2D, 2>      img_z_eff = {
          run_coeff.get_image2d("z_a").cl_image,
          run_coeff.get_image2d("z_a").cl_image};

      if (use_solid)
      {
        run_solid = std::make_unique<clwrapper::Run>(
            "shallow_viscous_flow_solidify",
            run_coeff.get_queue());

        run_solid->bind_imagef("z_base",
                               const_cast<std::vector<float> &>(z.vector),
                               shape.x,
                               shape.y);
        run_solid->bind_image2d("d_a", run_coeff.get_image2d("d_a"));
        run_solid->bind_imagef("s_a",
                               s.vector,
                               shape.x,
                               shape.y,
                               Direction::INOUT);
        run_solid->bind_imagef("z_b",
                               z_eff.vector,
                               shape.x,
                               shape.y,
                               Direction::INOUT);
        run_solid->bind_image2d("d_b", run_upd.get_image2d("d_b"));
        run_solid->bind_imagef("s_b",
                               s.vector,
                               shape.x,
                               shape.y,
                               Direction::INOUT);

        run_solid->bind_arguments(shape.x,
                                  shape.y,
                                  dt,
                                  solidification_rate,
                                  h_ref);

        img_z_base = run_solid->get_image2d("z_base").cl_image;
        img_s = {run_solid->get_image2d("s_a").cl_image,
                 run_solid->get_image2d("s_b").cl_image};
        img_z_eff[1] = run_solid->get_image2d("z_b").cl_image;
      }

      // ping-pong handles
      const std::array<cl::Image2D, 2> img_d = {
          run_coeff.get_image2d("d_a").cl_image,
          run_upd.get_image2d("d_b").cl_image};

      int dc = 0;
      int sc = 0;
      int zc = 0;

      for (int it = it_start; it < it_end; ++it)
      {
        if (use_inflow && it < inflow_iters)
        {
          run_inflow->set_argument(0, img_d[dc]);
          run_inflow->set_argument(2, img_d[1 - dc]);
          run_inflow->execute_async({shape.x, shape.y});
          dc = 1 - dc;
        }

        run_coeff.set_argument(0, img_z_eff[zc]);
        run_coeff.set_argument(1, img_d[dc]);
        run_coeff.execute_async({shape.x, shape.y});

        run_upd.set_argument(0, img_z_eff[zc]);
        run_upd.set_argument(1, img_d[dc]);
        run_upd.set_argument(3, img_d[1 - dc]);
        run_upd.execute_async({shape.x, shape.y});

        dc = 1 - dc;

        if (use_solid)
        {
          run_solid->set_argument(0, img_z_base);
          run_solid->set_argument(1, img_d[dc]);
          run_solid->set_argument(2, img_s[sc]);
          run_solid->set_argument(3, img_z_eff[1 - zc]);
          run_solid->set_argument(4, img_d[1 - dc]);
          run_solid->set_argument(5, img_s[1 - sc]);
          run_solid->execute_async({shape.x, shape.y});

          dc = 1 - dc;
          sc = 1 - sc;
          zc = 1 - zc;
        }
      }

      run_upd.finish();

      // retrieve results
      run_upd.read_imagef(dc == 0 ? "d_a" : "d_b");

      if (use_solid)
      {
        run_solid->read_imagef(sc == 0 ? "s_a" : "s_b");
        run_solid->read_imagef(zc == 0 ? "z_a" : "z_b");
      }
    }

    if (it_end < iterations)
    {
      comm.sync_overlap_buffers(d, region, SyncOperation::SmoothBlend);

      if (use_solid)
      {
        comm.sync_overlap_buffers(s, region, SyncOperation::SmoothBlend);
        comm.sync_overlap_buffers(z_eff, region, SyncOperation::SmoothBlend);
      }
    }
  }

  comm.sync_overlap_buffers(d, region, SyncOperation::SmoothBlend);

  if (use_solid)
  {
    comm.sync_overlap_buffers(s, region, SyncOperation::SmoothBlend);
  }

  return finalize();
}

} // namespace hmap::gpu

namespace hmap::va
{

namespace
{

// mass-conserving, surface-conforming upsampling from coarse depth to fine grid
Array upsample_depth_surface_conforming(const Array &z_coarse,
                                        const Array &d_coarse,
                                        const Array &z_fine)
{
  const glm::ivec2 shape_c = z_coarse.shape;
  const glm::ivec2 shape_f = z_fine.shape;

  Array H_coarse = z_coarse + d_coarse;
  Array H_target = H_coarse.resample_to_shape_bilinear(shape_f);
  Array d_fine(shape_f, 0.f);

  const float sx = float(shape_f.x) / float(shape_c.x);
  const float sy = float(shape_f.y) / float(shape_c.y);

  for (int jc = 0; jc < shape_c.y; ++jc)
  {
    const int j0 = std::clamp(int(std::floor(jc * sy)), 0, shape_f.y);
    const int j1 = std::clamp(int(std::floor((jc + 1) * sy)), 0, shape_f.y);

    for (int ic = 0; ic < shape_c.x; ++ic)
    {
      const float dc = d_coarse(ic, jc);
      if (dc <= 0.f) continue;

      const int i0 = std::clamp(int(std::floor(ic * sx)), 0, shape_f.x);
      const int i1 = std::clamp(int(std::floor((ic + 1) * sx)), 0, shape_f.x);

      int   count = 0;
      float sum_prop = 0.f;

      for (int jf = j0; jf < j1; ++jf)
        for (int if_ = i0; if_ < i1; ++if_)
        {
          const float h_prop = std::max(0.f,
                                        H_target(if_, jf) - z_fine(if_, jf));
          d_fine(if_, jf) = h_prop;
          sum_prop += h_prop;
          ++count;
        }

      if (count == 0) continue;

      const float target_sum = dc * float(count);

      if (sum_prop > 1e-8f)
      {
        const float scale = target_sum / sum_prop;
        for (int jf = j0; jf < j1; ++jf)
          for (int if_ = i0; if_ < i1; ++if_)
            d_fine(if_, jf) *= scale;
      }
      else
      {
        for (int jf = j0; jf < j1; ++jf)
          for (int if_ = i0; if_ < i1; ++if_)
            d_fine(if_, jf) = dc;
      }
    }
  }

  return d_fine;
}

} // namespace

VirtualArray flow_simulation(const ComputeMode  &cm,
                             const VirtualArray &z,
                             float               water_depth,
                             const VirtualArray &depth_map,
                             int                 iterations,
                             int                 cutoff_resolution,
                             float               dt,
                             bool                flux_diffusion,
                             float               flux_diffusion_strength,
                             float               dry_out_ratio,
                             const VirtualArray *p_rain_map,
                             float               rain_rate,
                             float               evap_rate,
                             bool                outflow_boundaries,
                             VirtualArray       *p_vel_u,
                             VirtualArray       *p_vel_v)
{
  const glm::ivec2 shape = z.shape;
  const int        max_dim = std::max(shape.x, shape.y);

  // if the domain already fits inside cutoff_resolution, solve globally
  if (max_dim <= cutoff_resolution)
  {
    Array z_full = z.to_array(cm);
    Array dmap_full = depth_map.to_array(cm);
    Array rain_full;
    if (p_rain_map) rain_full = p_rain_map->to_array(cm);

    Array u, v;
    Array res = gpu::flow_simulation(z_full,
                                     water_depth,
                                     dmap_full,
                                     iterations,
                                     dt,
                                     flux_diffusion,
                                     flux_diffusion_strength,
                                     dry_out_ratio,
                                     p_rain_map ? &rain_full : nullptr,
                                     rain_rate,
                                     evap_rate,
                                     outflow_boundaries,
                                     p_vel_u ? &u : nullptr,
                                     p_vel_v ? &v : nullptr);

    VirtualArray out(shape, z.tile_shape, z.halo);
    out.from_array(res, cm);

    if (p_vel_u)
    {
      *p_vel_u = VirtualArray(shape, z.tile_shape, z.halo);
      p_vel_u->from_array(u, cm);
    }
    if (p_vel_v)
    {
      *p_vel_v = VirtualArray(shape, z.tile_shape, z.halo);
      p_vel_v->from_array(v, cm);
    }

    return out;
  }

  // global coarse-to-fine pyramid solve via ArrayPyramid
  Array z_fine_full = z.to_array(cm);
  Array dmap_fine_full = depth_map.to_array(cm);

  ArrayPyramid z_pyr = ArrayPyramid::build(std::move(z_fine_full),
                                           cutoff_resolution,
                                           PyramidMode::MEAN);
  ArrayPyramid dmap_pyr = ArrayPyramid::build_matching(
      std::move(dmap_fine_full),
      z_pyr.shapes(),
      PyramidMode::MEAN);

  ArrayPyramid rain_pyr;
  if (p_rain_map)
  {
    Array rain_fine_full = p_rain_map->to_array(cm);
    rain_pyr = ArrayPyramid::build_matching(std::move(rain_fine_full),
                                            z_pyr.shapes(),
                                            PyramidMode::MEAN);
  }

  const int n_levels = z_pyr.size();
  const int fine_iters = std::min(24, std::max(8, iterations / (2 * n_levels)));
  const int total_refine_iters = fine_iters * (n_levels - 1);
  const int coarse_iters = std::max(1, iterations - total_refine_iters);

  // coarsest level: bulk of iterations (including rainfall)
  const int coarsest = n_levels - 1;
  Array     d_level = gpu::flow_simulation(z_pyr[coarsest],
                                       water_depth,
                                       dmap_pyr[coarsest],
                                       coarse_iters,
                                       dt,
                                       flux_diffusion,
                                       flux_diffusion_strength,
                                       0.f,
                                       p_rain_map ? &rain_pyr[coarsest]
                                                      : nullptr,
                                       rain_rate,
                                       evap_rate,
                                       outflow_boundaries);

  // intermediate levels: step-by-step 2x surface-conforming upsampling +
  // short refinement pass
  for (int l = coarsest - 1; l >= 1; --l)
  {
    Array d_up = upsample_depth_surface_conforming(z_pyr[l + 1],
                                                   d_level,
                                                   z_pyr[l]);

    d_level = gpu::flow_simulation(z_pyr[l],
                                   1.f,
                                   d_up,
                                   fine_iters,
                                   dt,
                                   flux_diffusion,
                                   flux_diffusion_strength,
                                   0.f,
                                   nullptr,
                                   0.f,
                                   evap_rate,
                                   outflow_boundaries);
  }

  Array d_fine_init = upsample_depth_surface_conforming(z_pyr[1],
                                                        d_level,
                                                        z_pyr.finest());

  VirtualArray d_init_va(shape, z.tile_shape, z.halo);
  d_init_va.from_array(d_fine_init, cm);

  VirtualArray out(shape, z.tile_shape, z.halo);
  if (p_vel_u) *p_vel_u = VirtualArray(shape, z.tile_shape, z.halo);
  if (p_vel_v) *p_vel_v = VirtualArray(shape, z.tile_shape, z.halo);

  std::vector<const VirtualArray *> in_vas = {&z, &d_init_va};
  std::vector<VirtualArray *>       out_vas = {&out};
  if (p_vel_u) out_vas.push_back(p_vel_u);
  if (p_vel_v) out_vas.push_back(p_vel_v);

  // tile-by-tile fine refinement
  for_each_tile(
      in_vas,
      out_vas,
      [&](std::vector<const Array *> p_arrays_in,
          std::vector<Array *>       p_arrays_out,
          const UvTile              &region,
          ICommunicator             &comm)
      {
        const Array *pa_z = p_arrays_in[0];
        const Array *pa_d_init = p_arrays_in[1];
        Array       *pa_out = p_arrays_out[0];
        Array       *pa_u = p_vel_u ? p_arrays_out[1] : nullptr;
        Array       *pa_v = p_vel_v ? p_arrays_out[p_vel_u ? 2 : 1] : nullptr;

        *pa_out = gpu::flow_simulation(*pa_z,
                                       1.f,
                                       *pa_d_init,
                                       fine_iters,
                                       dt,
                                       flux_diffusion,
                                       flux_diffusion_strength,
                                       dry_out_ratio,
                                       nullptr,
                                       0.f,
                                       evap_rate,
                                       outflow_boundaries,
                                       pa_u,
                                       pa_v,
                                       0,
                                       region,
                                       comm);
      },
      cm);

  return out;
}

VirtualArray flow_simulation_viscous(const ComputeMode  &cm,
                                     const VirtualArray &z,
                                     float               water_depth,
                                     const VirtualArray &depth_map,
                                     int                 iterations,
                                     int                 cutoff_resolution,
                                     float               dt,
                                     float               dry_out_ratio,
                                     float               viscosity,
                                     float               power,
                                     float               evap_rate,
                                     bool                outflow_boundaries,
                                     float               yield_stress,
                                     float               friction_slope,
                                     float               solidification_rate,
                                     float               inflow_ratio)
{
  const glm::ivec2 shape = z.shape;
  const int        max_dim = std::max(shape.x, shape.y);

  // if the domain already fits inside cutoff_resolution, solve globally
  if (max_dim <= cutoff_resolution)
  {
    Array z_full = z.to_array(cm);
    Array dmap_full = depth_map.to_array(cm);

    Array res = gpu::flow_simulation_viscous(z_full,
                                             water_depth,
                                             dmap_full,
                                             iterations,
                                             dt,
                                             dry_out_ratio,
                                             viscosity,
                                             power,
                                             evap_rate,
                                             outflow_boundaries,
                                             yield_stress,
                                             friction_slope,
                                             solidification_rate,
                                             inflow_ratio);

    VirtualArray out(shape, z.tile_shape, z.halo);
    out.from_array(res, cm);
    return out;
  }

  // global coarse-to-fine pyramid solve via ArrayPyramid
  Array z_fine_full = z.to_array(cm);
  Array dmap_fine_full = depth_map.to_array(cm);

  ArrayPyramid z_pyr = ArrayPyramid::build(std::move(z_fine_full),
                                           cutoff_resolution,
                                           PyramidMode::MEAN);
  ArrayPyramid dmap_pyr = ArrayPyramid::build_matching(
      std::move(dmap_fine_full),
      z_pyr.shapes(),
      PyramidMode::MEAN);

  const int   n_levels = z_pyr.size();
  const float base_dt = dt > 0.f ? dt : 0.05f;
  const int fine_iters = std::min(24, std::max(8, iterations / (2 * n_levels)));
  const int total_refine_iters = fine_iters * (n_levels - 1);
  const int coarse_iters = std::max(1, iterations - total_refine_iters);

  // coarsest level: bulk of iterations for macro-scale runout
  const int coarsest = n_levels - 1;
  Array     d_level = gpu::flow_simulation_viscous(z_pyr[coarsest],
                                               water_depth,
                                               dmap_pyr[coarsest],
                                               coarse_iters,
                                               base_dt,
                                               0.f,
                                               viscosity,
                                               power,
                                               evap_rate,
                                               outflow_boundaries,
                                               yield_stress,
                                               friction_slope,
                                               solidification_rate,
                                               inflow_ratio);

  // intermediate levels: step-by-step 2x surface-conforming upsampling +
  // short refinement pass
  for (int l = coarsest - 1; l >= 1; --l)
  {
    Array d_up = upsample_depth_surface_conforming(z_pyr[l + 1],
                                                   d_level,
                                                   z_pyr[l]);

    d_level = gpu::flow_simulation_viscous(z_pyr[l],
                                           1.f,
                                           d_up,
                                           fine_iters,
                                           base_dt,
                                           0.f,
                                           viscosity,
                                           power,
                                           evap_rate,
                                           outflow_boundaries,
                                           yield_stress,
                                           friction_slope,
                                           solidification_rate,
                                           0.f);
  }

  Array d_fine_init = upsample_depth_surface_conforming(z_pyr[1],
                                                        d_level,
                                                        z_pyr.finest());

  VirtualArray d_init_va(shape, z.tile_shape, z.halo);
  d_init_va.from_array(d_fine_init, cm);

  VirtualArray out(shape, z.tile_shape, z.halo);

  // tile-by-tile fine refinement
  for_each_tile(
      {&z, &d_init_va},
      {&out},
      [&](std::vector<const Array *> p_arrays_in,
          std::vector<Array *>       p_arrays_out,
          const UvTile              &region,
          ICommunicator             &comm)
      {
        auto [pa_z, pa_d_init] = unpack<2>(p_arrays_in);
        auto [pa_out] = unpack<1>(p_arrays_out);

        *pa_out = gpu::flow_simulation_viscous(*pa_z,
                                               1.f,
                                               *pa_d_init,
                                               fine_iters,
                                               base_dt,
                                               dry_out_ratio,
                                               viscosity,
                                               power,
                                               evap_rate,
                                               outflow_boundaries,
                                               yield_stress,
                                               friction_slope,
                                               solidification_rate,
                                               0.f,
                                               0,
                                               region,
                                               comm);
      },
      cm);

  return out;
}

} // namespace hmap::va
