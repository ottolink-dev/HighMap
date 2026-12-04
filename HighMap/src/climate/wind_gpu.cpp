/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/climate/wind.hpp"
#include "highmap/filters.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/opencl/gpu_opencl.hpp"

namespace hmap::gpu
{

Array wind_simulation(const Array &z,
                      float        angle,
                      float        speed,
                      float        layer_depth,
                      float        min_depth_ratio,
                      float        lid_following,
                      int          lid_smoothing_ir,
                      bool         enable_lee_separation,
                      float        separation_talus,
                      float        max_separation_dist,
                      int          separation_smooth_ir,
                      float        wake_decay,
                      float        talus_deflection,
                      float        talus_deflection_ref,
                      float        thermal_slope_wind,
                      int          v_cycles,
                      const Array *p_roughness,
                      Array       *p_u,
                      Array       *p_v,
                      Array       *p_shelter)
{
  if (!validate_non_empty(z)) return Array();
  if (p_roughness && !validate_same_shape(z, *p_roughness)) return Array();

  const int nx = z.shape.x;
  const int ny = z.shape.y;

  const float rad = angle * static_cast<float>(M_PI) / 180.f;
  const float dir_x = std::cos(rad);
  const float dir_y = std::sin(rad);

  const float base_u = speed * dir_x;
  const float base_v = speed * dir_y;

  // Spatial scaling on domain [0, 1] x [0, ny / nx]
  const float inv_dx = static_cast<float>(nx);
  const float inv_dy = static_cast<float>(nx);

  constexpr float ref_nx = 256.f;
  const float     res_scale = static_cast<float>(nx) / ref_nx;

  // --- 1. Aerodynamic leeward separation envelope z_eff >= z

  Array z_eff = z;

  const bool use_separation = enable_lee_separation &&
                              max_separation_dist > 0.f &&
                              std::abs(speed) > 1e-7f;

  if (use_separation)
  {
    const float talus_sep = std::max(1e-6f, separation_talus);
    const float max_dist_cells = std::max(1.f, max_separation_dist * res_scale);

    auto run_sep = clwrapper::Run("wind_separation_envelope");
    run_sep.bind_buffer<float>("z", z.vector);
    run_sep.bind_buffer<float>("z_eff", z_eff.vector);
    run_sep.bind_arguments(nx, ny, dir_x, dir_y, talus_sep, max_dist_cells);

    run_sep.write_buffer("z");
    run_sep.execute({nx, ny});
    run_sep.read_buffer("z_eff");

    if (separation_smooth_ir > 0)
    {
      int eff_ir = std::max(
          1,
          static_cast<int>(std::round(separation_smooth_ir * res_scale)));
      gpu::smooth_cpulse(z_eff, eff_ir);

      // Keep z_eff strictly at or above terrain z after smoothing
      const int n_cells = nx * ny;
      for (int k = 0; k < n_cells; ++k)
      {
        z_eff.vector[k] = std::max(z.vector[k], z_eff.vector[k]);
      }
    }
  }

  // --- 2. Atmospheric boundary layer lid & initial wind field u0

  const float lid_following_clamped = std::clamp(lid_following, 0.f, 1.f);
  const float layer_depth_clamped = std::max(1e-4f, layer_depth);
  const float h_min = std::max(1e-5f,
                               std::clamp(min_depth_ratio, 1e-3f, 1.f) *
                                   layer_depth_clamped);

  Array z_lid_smooth = z_eff;

  if (lid_following_clamped > 0.f && lid_smoothing_ir > 0)
  {
    int lid_ir = std::max(
        1,
        static_cast<int>(std::round(lid_smoothing_ir * res_scale)));
    gpu::smooth_cpulse(z_lid_smooth, lid_ir);
  }

  const float z_max = z_eff.max();

  Array layer_h(z.shape);
  Array u0(z.shape);
  Array v0(z.shape);
  Array rhs(z.shape);

  {
    auto run_prep = clwrapper::Run("wind_prepare_fields");
    auto queue = run_prep.get_queue();

    run_prep.bind_buffer<float>("z", z.vector);
    run_prep.bind_buffer<float>("z_eff", z_eff.vector);
    run_prep.bind_buffer<float>("z_lid_smooth", z_lid_smooth.vector);
    helper_bind_optional_buffer(run_prep, "roughness", p_roughness);
    run_prep.bind_buffer<float>("layer_h", layer_h.vector);
    run_prep.bind_buffer<float>("u0", u0.vector);
    run_prep.bind_buffer<float>("v0", v0.vector);

    run_prep.bind_arguments(nx,
                            ny,
                            base_u,
                            base_v,
                            z_max,
                            layer_depth_clamped,
                            h_min,
                            lid_following_clamped,
                            talus_deflection,
                            talus_deflection_ref,
                            thermal_slope_wind,
                            inv_dx,
                            inv_dy,
                            p_roughness ? 1 : 0);

    run_prep.write_buffer("z");
    run_prep.write_buffer("z_eff");
    run_prep.write_buffer("z_lid_smooth");
    run_prep.execute_async({nx, ny});

    auto run_rhs = clwrapper::Run("wind_compute_rhs", queue);
    run_rhs.bind_buffer("z_eff", run_prep.get_buffer("z_eff"));
    run_rhs.bind_buffer("z_lid_smooth", run_prep.get_buffer("z_lid_smooth"));
    run_rhs.bind_buffer("u0", run_prep.get_buffer("u0"));
    run_rhs.bind_buffer("v0", run_prep.get_buffer("v0"));
    run_rhs.bind_buffer<float>("rhs", rhs.vector);
    run_rhs.bind_arguments(nx,
                           ny,
                           z_max,
                           layer_depth_clamped,
                           h_min,
                           lid_following_clamped,
                           inv_dx,
                           inv_dy);

    run_rhs.execute_async({nx, ny});
    run_rhs.finish();

    run_prep.read_buffer("layer_h");
    run_prep.read_buffer("u0");
    run_prep.read_buffer("v0");
    run_rhs.read_buffer("rhs");
  }

  // --- 3. Solve div(H * grad(phi)) = div(H * u0) with GPU Multigrid

  Array phi(z.shape, 0.f);
  solve_poisson_variable(rhs, layer_h, phi, v_cycles, 2, 2, 1.2f);

  // --- 4. Velocity projection u = u0 - grad(phi) & wake shelter attenuation

  Array u_out(z.shape);
  Array v_out(z.shape);
  Array speed_out(z.shape);
  Array shelter_out(z.shape);

  {
    auto run_proj = clwrapper::Run("wind_project_velocity");
    run_proj.bind_buffer<float>("z", z.vector);
    run_proj.bind_buffer<float>("z_eff", z_eff.vector);
    run_proj.bind_buffer<float>("u0", u0.vector);
    run_proj.bind_buffer<float>("v0", v0.vector);
    run_proj.bind_buffer<float>("phi", phi.vector);
    helper_bind_optional_buffer(run_proj, "roughness", p_roughness);
    run_proj.bind_buffer<float>("u_out", u_out.vector);
    run_proj.bind_buffer<float>("v_out", v_out.vector);
    run_proj.bind_buffer<float>("speed_out", speed_out.vector);
    run_proj.bind_buffer<float>("shelter_out", shelter_out.vector);

    run_proj.bind_arguments(nx,
                            ny,
                            inv_dx,
                            inv_dy,
                            wake_decay,
                            use_separation ? 1 : 0,
                            p_roughness ? 1 : 0);

    run_proj.write_buffer("z");
    run_proj.write_buffer("z_eff");
    run_proj.write_buffer("u0");
    run_proj.write_buffer("v0");
    run_proj.write_buffer("phi");

    run_proj.execute({nx, ny});

    if (p_u) run_proj.read_buffer("u_out");
    if (p_v) run_proj.read_buffer("v_out");
    run_proj.read_buffer("speed_out");
    if (p_shelter) run_proj.read_buffer("shelter_out");
  }

  if (p_u) *p_u = std::move(u_out);
  if (p_v) *p_v = std::move(v_out);
  if (p_shelter) *p_shelter = std::move(shelter_out);

  return speed_out;
}

} // namespace hmap::gpu
