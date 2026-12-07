/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/climate/wind.hpp"
#include "highmap/filters.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/opencl/gpu_opencl.hpp"

namespace hmap::gpu
{

namespace
{

struct Mg3DLevel
{
  int                nx = 0;
  int                ny = 0;
  float              inv_dx2 = 1.f;
  float              inv_dy2 = 1.f;
  std::vector<float> phi;
  std::vector<float> rhs;
  std::vector<float> res;
  clwrapper::Buffer  buf_phi;
  clwrapper::Buffer  buf_rhs;
  clwrapper::Buffer  buf_res;
};

} // namespace

Array wind_simulation_3d(const Array   &z,
                         float          angle,
                         float          speed,
                         int            nz,
                         float          layer_depth,
                         float          stability,
                         float          blocking,
                         float          channeling,
                         int            v_cycles,
                         const Array   *p_roughness,
                         Array         *p_u,
                         Array         *p_v,
                         Array         *p_w,
                         const UvTile  &region,
                         ICommunicator &comm)
{
  (void)region;
  (void)comm;

  if (!validate_non_empty(z)) return Array();
  if (p_roughness && !validate_same_shape(z, *p_roughness)) return Array();

  const int nx0 = z.shape.x;
  const int ny0 = z.shape.y;

  nz = std::clamp(nz, 2, 16);
  v_cycles = std::max(1, v_cycles);
  layer_depth = std::max(1e-3f, layer_depth);
  stability = std::max(1e-3f, stability);

  const float rad = angle * static_cast<float>(M_PI) / 180.f;
  const float base_u = speed * std::cos(rad);
  const float base_v = speed * std::sin(rad);

  const float domain_x = 1.f;
  const float domain_y = static_cast<float>(ny0) / static_cast<float>(nx0);
  const float inv_dx = static_cast<float>(nx0);
  const float inv_dy = static_cast<float>(nx0);

  const float dz = layer_depth / static_cast<float>(nz);
  const float az2 = (stability * stability) / (dz * dz);
  const float alpha2_inv_dz = (stability * stability) / dz;

  // --- 1. Build XY semi-coarsened multigrid hierarchy (nz fixed)

  std::vector<Mg3DLevel> levels;
  int                    cur_nx = nx0;
  int                    cur_ny = ny0;

  while (true)
  {
    Mg3DLevel lvl;
    lvl.nx = cur_nx;
    lvl.ny = cur_ny;

    float dx = domain_x / static_cast<float>(cur_nx);
    float dy = domain_y / static_cast<float>(cur_ny);
    lvl.inv_dx2 = 1.f / (dx * dx);
    lvl.inv_dy2 = 1.f / (dy * dy);

    int n_cells = cur_nx * cur_ny * nz;
    lvl.phi.assign(n_cells, 0.f);
    lvl.rhs.assign(n_cells, 0.f);
    lvl.res.assign(n_cells, 0.f);

    levels.push_back(std::move(lvl));

    if (cur_nx <= 8 && cur_ny <= 8) break;

    int next_nx = std::max(2, cur_nx / 2);
    int next_ny = std::max(2, cur_ny / 2);
    if (next_nx == cur_nx && next_ny == cur_ny) break;

    cur_nx = next_nx;
    cur_ny = next_ny;
  }

  const int n_levels = static_cast<int>(levels.size());

  // --- 2. Allocate resident 3D GPU buffers & prepare initial fields

  std::vector<float> u0_vec(nx0 * ny0 * nz, 0.f);
  std::vector<float> v0_vec(nx0 * ny0 * nz, 0.f);

  auto run_zero = clwrapper::Run("wind_3d_zero");
  auto queue = run_zero.get_queue();

  for (int l = 0; l < n_levels; ++l)
  {
    std::string prefix = "l" + std::to_string(l) + "_";

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "phi", levels[l].phi);
    levels[l].buf_phi = run_zero.get_buffer(prefix + "phi");

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "rhs", levels[l].rhs);
    levels[l].buf_rhs = run_zero.get_buffer(prefix + "rhs");

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "res", levels[l].res);
    levels[l].buf_res = run_zero.get_buffer(prefix + "res");
  }

  run_zero.reset_argcount();
  run_zero.bind_buffer("buf", levels[0].buf_phi);
  run_zero.bind_arguments(nx0 * ny0 * nz);

  // Keep terrain unsmoothed to preserve fine-scale gullies and ridges
  Array z_smooth = z;

  const float z_min = z.min();
  const float z_max = z.max();
  const float blocking_clamped = std::clamp(blocking, 0.f, 1.f);
  const float channeling_clamped = std::clamp(channeling, 0.f, 1.f);

  auto run_prep = clwrapper::Run("wind_3d_prepare", queue);
  run_prep.bind_buffer<float>("z", z_smooth.vector);
  helper_bind_optional_buffer(run_prep, "roughness", p_roughness);
  run_prep.bind_buffer<float>("u0", u0_vec);
  run_prep.bind_buffer<float>("v0", v0_vec);
  run_prep.bind_arguments(nx0,
                          ny0,
                          nz,
                          base_u,
                          base_v,
                          inv_dx,
                          inv_dy,
                          z_min,
                          z_max,
                          blocking_clamped,
                          p_roughness ? 1 : 0);

  run_prep.write_buffer("z");
  run_prep.execute_async({nx0, ny0});

  auto run_rhs = clwrapper::Run("wind_3d_compute_rhs", queue);
  run_rhs.bind_buffer("z", run_prep.get_buffer("z"));
  run_rhs.bind_buffer("u0", run_prep.get_buffer("u0"));
  run_rhs.bind_buffer("v0", run_prep.get_buffer("v0"));
  run_rhs.bind_buffer("rhs", levels[0].buf_rhs);
  run_rhs
      .bind_arguments(nx0, ny0, nz, inv_dx, inv_dy, 1.f / dz, blocking_clamped);
  run_rhs.execute_async({nx0, ny0});

  // --- 3. Semi-coarsened Multigrid V-cycle with vertical Thomas line solver

  auto run_rb = clwrapper::Run("wind_3d_rb_line", queue);
  run_rb.bind_buffer("phi", levels[0].buf_phi);
  run_rb.bind_buffer("rhs", levels[0].buf_rhs);
  run_rb.bind_arguments(nx0,
                        ny0,
                        nz,
                        levels[0].inv_dx2,
                        levels[0].inv_dy2,
                        az2,
                        0,
                        1.0f);

  auto run_res = clwrapper::Run("wind_3d_residual", queue);
  run_res.bind_buffer("phi", levels[0].buf_phi);
  run_res.bind_buffer("rhs", levels[0].buf_rhs);
  run_res.bind_buffer("res", levels[0].buf_res);
  run_res
      .bind_arguments(nx0, ny0, nz, levels[0].inv_dx2, levels[0].inv_dy2, az2);

  auto run_rest = clwrapper::Run("wind_3d_restrict_xy", queue);
  run_rest.bind_buffer("fine", levels[0].buf_res);
  run_rest.bind_buffer("coarse", levels[0].buf_rhs);
  run_rest.bind_arguments(nx0, ny0, nx0, ny0, nz);

  auto run_prol = clwrapper::Run("wind_3d_prolongate_add_xy", queue);
  run_prol.bind_buffer("coarse", levels[0].buf_phi);
  run_prol.bind_buffer("fine", levels[0].buf_phi);
  run_prol.bind_arguments(nx0, ny0, nx0, ny0, nz);

  auto zero_buf = [&](const clwrapper::Buffer &buf, int n)
  {
    run_zero.set_argument(0, buf.cl_buffer);
    run_zero.set_argument(1, n);
    run_zero.execute_async(n);
  };

  auto relax = [&](int l, int sweeps, float omega)
  {
    const auto &lvl = levels[l];
    run_rb.set_argument(0, lvl.buf_phi.cl_buffer);
    run_rb.set_argument(1, lvl.buf_rhs.cl_buffer);
    run_rb.set_argument(2, lvl.nx);
    run_rb.set_argument(3, lvl.ny);
    run_rb.set_argument(4, nz);
    run_rb.set_argument(5, lvl.inv_dx2);
    run_rb.set_argument(6, lvl.inv_dy2);
    run_rb.set_argument(7, az2);
    run_rb.set_argument(9, omega);

    for (int s = 0; s < sweeps; ++s)
    {
      run_rb.set_argument(8, 0);
      run_rb.execute_async({lvl.nx, lvl.ny});
      run_rb.set_argument(8, 1);
      run_rb.execute_async({lvl.nx, lvl.ny});
    }
  };

  auto v_cycle = [&](auto &self, int l) -> void
  {
    if (l == n_levels - 1)
    {
      relax(l, 30, 1.0f);
      return;
    }

    relax(l, 4, 1.0f);

    const auto &lf = levels[l];
    const auto &lc = levels[l + 1];

    run_res.set_argument(0, lf.buf_phi.cl_buffer);
    run_res.set_argument(1, lf.buf_rhs.cl_buffer);
    run_res.set_argument(2, lf.buf_res.cl_buffer);
    run_res.set_argument(3, lf.nx);
    run_res.set_argument(4, lf.ny);
    run_res.set_argument(5, nz);
    run_res.set_argument(6, lf.inv_dx2);
    run_res.set_argument(7, lf.inv_dy2);
    run_res.set_argument(8, az2);
    run_res.execute_async({lf.nx, lf.ny});

    run_rest.set_argument(0, lf.buf_res.cl_buffer);
    run_rest.set_argument(1, lc.buf_rhs.cl_buffer);
    run_rest.set_argument(2, lf.nx);
    run_rest.set_argument(3, lf.ny);
    run_rest.set_argument(4, lc.nx);
    run_rest.set_argument(5, lc.ny);
    run_rest.set_argument(6, nz);
    run_rest.execute_async({lc.nx, lc.ny});

    zero_buf(lc.buf_phi, lc.nx * lc.ny * nz);

    self(self, l + 1);

    run_prol.set_argument(0, lc.buf_phi.cl_buffer);
    run_prol.set_argument(1, lf.buf_phi.cl_buffer);
    run_prol.set_argument(2, lc.nx);
    run_prol.set_argument(3, lc.ny);
    run_prol.set_argument(4, lf.nx);
    run_prol.set_argument(5, lf.ny);
    run_prol.set_argument(6, nz);
    run_prol.execute_async({lf.nx, lf.ny});

    relax(l, 4, 1.0f);
  };

  zero_buf(levels[0].buf_phi, nx0 * ny0 * nz);

  for (int c = 0; c < v_cycles; ++c)
    v_cycle(v_cycle, 0);

  // --- 4. Project surface velocity (k = 0) & vertical uplift w

  Array u_out(z.shape);
  Array v_out(z.shape);
  Array w_out(z.shape);
  Array speed_out(z.shape);

  auto run_proj = clwrapper::Run("wind_3d_project", queue);
  run_proj.bind_buffer("z", run_prep.get_buffer("z"));
  run_proj.bind_buffer("u0", run_prep.get_buffer("u0"));
  run_proj.bind_buffer("v0", run_prep.get_buffer("v0"));
  run_proj.bind_buffer("phi", levels[0].buf_phi);
  run_proj.bind_buffer<float>("u_out", u_out.vector);
  run_proj.bind_buffer<float>("v_out", v_out.vector);
  run_proj.bind_buffer<float>("w_out", w_out.vector);
  run_proj.bind_buffer<float>("speed_out", speed_out.vector);
  run_proj.bind_arguments(nx0,
                          ny0,
                          nz,
                          inv_dx,
                          inv_dy,
                          alpha2_inv_dz,
                          channeling_clamped);

  run_proj.execute_async({nx0, ny0});
  run_proj.finish();

  if (p_u) run_proj.read_buffer("u_out");
  if (p_v) run_proj.read_buffer("v_out");
  if (p_w) run_proj.read_buffer("w_out");
  run_proj.read_buffer("speed_out");

  if (p_u) *p_u = std::move(u_out);
  if (p_v) *p_v = std::move(v_out);
  if (p_w) *p_w = std::move(w_out);

  return speed_out;
}

} // namespace hmap::gpu
