/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/gradient.hpp"
#include "highmap/internal/validation.hpp"

namespace hmap::gpu
{

namespace
{

struct MgLevelData
{
  int                nx = 0;
  int                ny = 0;
  float              inv_dx2 = 1.f;
  float              inv_dy2 = 1.f;
  std::vector<float> phi;
  std::vector<float> rhs;
  std::vector<float> weight;
  std::vector<float> res;
  clwrapper::Buffer  buf_phi;
  clwrapper::Buffer  buf_rhs;
  clwrapper::Buffer  buf_weight;
  clwrapper::Buffer  buf_res;
};

} // namespace

void solve_poisson_variable(const Array &rhs,
                            const Array &weight,
                            Array       &phi,
                            int          v_cycles,
                            int          pre_sweeps,
                            int          post_sweeps,
                            float        omega)
{
  if (!validate_non_empty(rhs)) return;
  if (!validate_same_shape(rhs, weight)) return;

  if (!validate_same_shape(rhs, phi)) phi = Array(rhs.shape, 0.f);

  const int nx0 = rhs.shape.x;
  const int ny0 = rhs.shape.y;

  if (nx0 < 2 && ny0 < 2)
  {
    phi = Array(rhs.shape, 0.f);
    return;
  }

  v_cycles = std::max(0, v_cycles);
  pre_sweeps = std::max(1, pre_sweeps);
  post_sweeps = std::max(1, post_sweeps);
  omega = std::clamp(omega, 0.1f, 1.95f);

  // Enforce pure-Neumann solvability condition: zero-mean RHS
  Array rhs_compat = rhs;
  float rhs_mean = rhs_compat.mean();
  rhs_compat -= rhs_mean;

  // Physical domain extent: [0, 1] x [0, ny0 / nx0] so cells are square when
  // nx0 == ny0 and scale consistently across multigrid levels
  const float domain_x = 1.f;
  const float domain_y = static_cast<float>(ny0) / static_cast<float>(nx0);

  // --- Build multigrid hierarchy dimensions

  std::vector<MgLevelData> levels;

  int cur_nx = nx0;
  int cur_ny = ny0;

  while (true)
  {
    MgLevelData lvl;
    lvl.nx = cur_nx;
    lvl.ny = cur_ny;

    float dx = domain_x / static_cast<float>(cur_nx);
    float dy = domain_y / static_cast<float>(cur_ny);

    lvl.inv_dx2 = 1.f / (dx * dx);
    lvl.inv_dy2 = 1.f / (dy * dy);

    int n_cells = cur_nx * cur_ny;
    lvl.phi.assign(n_cells, 0.f);
    lvl.rhs.assign(n_cells, 0.f);
    lvl.weight.assign(n_cells, 1.f);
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

  // Copy finest inputs into level 0 host storage before upload
  levels[0].phi = phi.vector;
  levels[0].rhs = rhs_compat.vector;
  levels[0].weight = weight.vector;

  // --- Allocate resident GPU buffers on a shared command queue

  auto run_zero = clwrapper::Run("poisson_var_zero");
  auto queue = run_zero.get_queue();

  // Register every level's buffers on run_zero so we can retrieve cl::Buffers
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
    run_zero.bind_buffer<float>(prefix + "weight", levels[l].weight);
    levels[l].buf_weight = run_zero.get_buffer(prefix + "weight");

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "res", levels[l].res);
    levels[l].buf_res = run_zero.get_buffer(prefix + "res");
  }

  // Upload finest level initial guess, RHS, and weights
  run_zero.write_buffer("l0_phi");
  run_zero.write_buffer("l0_rhs");
  run_zero.write_buffer("l0_weight");

  // Bind dummy initial signature for run_zero: (buf, n)
  run_zero.reset_argcount();
  run_zero.bind_buffer("buf", levels[0].buf_phi);
  run_zero.bind_arguments(levels[0].nx * levels[0].ny);

  auto run_rb = clwrapper::Run("poisson_var_red_black", queue);
  run_rb.bind_buffer("phi", levels[0].buf_phi);
  run_rb.bind_buffer("rhs", levels[0].buf_rhs);
  run_rb.bind_buffer("weight", levels[0].buf_weight);
  run_rb.bind_arguments(levels[0].nx,
                        levels[0].ny,
                        levels[0].inv_dx2,
                        levels[0].inv_dy2,
                        0,
                        omega);

  auto run_res = clwrapper::Run("poisson_var_residual", queue);
  run_res.bind_buffer("phi", levels[0].buf_phi);
  run_res.bind_buffer("rhs", levels[0].buf_rhs);
  run_res.bind_buffer("weight", levels[0].buf_weight);
  run_res.bind_buffer("res", levels[0].buf_res);
  run_res.bind_arguments(levels[0].nx,
                         levels[0].ny,
                         levels[0].inv_dx2,
                         levels[0].inv_dy2);

  auto run_rest = clwrapper::Run("poisson_var_restrict", queue);
  run_rest.bind_buffer("fine", levels[0].buf_res);
  run_rest.bind_buffer("coarse", levels[0].buf_rhs);
  run_rest.bind_arguments(levels[0].nx,
                          levels[0].ny,
                          levels[0].nx,
                          levels[0].ny);

  auto run_prol = clwrapper::Run("poisson_var_prolongate_add", queue);
  run_prol.bind_buffer("coarse", levels[0].buf_phi);
  run_prol.bind_buffer("fine", levels[0].buf_phi);
  run_prol.bind_arguments(levels[0].nx,
                          levels[0].ny,
                          levels[0].nx,
                          levels[0].ny);

  // --- Helper lambdas dispatching asynchronously on the shared queue

  auto zero_buffer = [&](const clwrapper::Buffer &buf, int n)
  {
    run_zero.set_argument(0, buf.cl_buffer);
    run_zero.set_argument(1, n);
    run_zero.execute_async(n);
  };

  auto relax_level = [&](int l, int sweeps, float level_omega)
  {
    const auto &lvl = levels[l];

    run_rb.set_argument(0, lvl.buf_phi.cl_buffer);
    run_rb.set_argument(1, lvl.buf_rhs.cl_buffer);
    run_rb.set_argument(2, lvl.buf_weight.cl_buffer);
    run_rb.set_argument(3, lvl.nx);
    run_rb.set_argument(4, lvl.ny);
    run_rb.set_argument(5, lvl.inv_dx2);
    run_rb.set_argument(6, lvl.inv_dy2);
    run_rb.set_argument(8, level_omega);

    for (int s = 0; s < sweeps; ++s)
    {
      run_rb.set_argument(7, 0);
      run_rb.execute_async({lvl.nx, lvl.ny});

      run_rb.set_argument(7, 1);
      run_rb.execute_async({lvl.nx, lvl.ny});
    }
  };

  auto compute_residual = [&](int l)
  {
    const auto &lvl = levels[l];

    run_res.set_argument(0, lvl.buf_phi.cl_buffer);
    run_res.set_argument(1, lvl.buf_rhs.cl_buffer);
    run_res.set_argument(2, lvl.buf_weight.cl_buffer);
    run_res.set_argument(3, lvl.buf_res.cl_buffer);
    run_res.set_argument(4, lvl.nx);
    run_res.set_argument(5, lvl.ny);
    run_res.set_argument(6, lvl.inv_dx2);
    run_res.set_argument(7, lvl.inv_dy2);

    run_res.execute_async({lvl.nx, lvl.ny});
  };

  auto restrict_field = [&](const clwrapper::Buffer &fine_buf,
                            int                      nx_f,
                            int                      ny_f,
                            const clwrapper::Buffer &coarse_buf,
                            int                      nx_c,
                            int                      ny_c)
  {
    run_rest.set_argument(0, fine_buf.cl_buffer);
    run_rest.set_argument(1, coarse_buf.cl_buffer);
    run_rest.set_argument(2, nx_f);
    run_rest.set_argument(3, ny_f);
    run_rest.set_argument(4, nx_c);
    run_rest.set_argument(5, ny_c);

    run_rest.execute_async({nx_c, ny_c});
  };

  auto prolongate_add = [&](const clwrapper::Buffer &coarse_buf,
                            int                      nx_c,
                            int                      ny_c,
                            const clwrapper::Buffer &fine_buf,
                            int                      nx_f,
                            int                      ny_f)
  {
    run_prol.set_argument(0, coarse_buf.cl_buffer);
    run_prol.set_argument(1, fine_buf.cl_buffer);
    run_prol.set_argument(2, nx_c);
    run_prol.set_argument(3, ny_c);
    run_prol.set_argument(4, nx_f);
    run_prol.set_argument(5, ny_f);

    run_prol.execute_async({nx_f, ny_f});
  };

  // --- Restrict conductivity weights down the entire hierarchy once

  for (int l = 0; l < n_levels - 1; ++l)
  {
    restrict_field(levels[l].buf_weight,
                   levels[l].nx,
                   levels[l].ny,
                   levels[l + 1].buf_weight,
                   levels[l + 1].nx,
                   levels[l + 1].ny);
  }

  // Recursive V-cycle starting from level start_l
  auto run_v_cycle = [&](auto &self, int l) -> void
  {
    if (l == n_levels - 1)
    {
      // Coarsest grid (~8x8): relax thoroughly with mildly over-relaxed GS
      relax_level(l, 40, 1.4f);
      return;
    }

    // Pre-smoothing (damped / Gauss-Seidel keeps high-freq error smooth)
    relax_level(l, pre_sweeps, omega);

    // Compute residual and restrict to coarse RHS
    compute_residual(l);

    restrict_field(levels[l].buf_res,
                   levels[l].nx,
                   levels[l].ny,
                   levels[l + 1].buf_rhs,
                   levels[l + 1].nx,
                   levels[l + 1].ny);

    // Initialize coarse error correction to zero
    zero_buffer(levels[l + 1].buf_phi, levels[l + 1].nx * levels[l + 1].ny);

    // Recurse to coarser level
    self(self, l + 1);

    // Prolongate coarse error correction onto fine solution
    prolongate_add(levels[l + 1].buf_phi,
                   levels[l + 1].nx,
                   levels[l + 1].ny,
                   levels[l].buf_phi,
                   levels[l].nx,
                   levels[l].ny);

    // Post-smoothing
    relax_level(l, post_sweeps, omega);
  };

  // --- Full Multigrid (FMG) initialization when starting from zero

  bool is_zero_init = true;
  for (float v : phi.vector)
  {
    if (std::abs(v) > 1e-12f)
    {
      is_zero_init = false;
      break;
    }
  }

  if (is_zero_init && n_levels > 1)
  {
    // Restrict original RHS all the way down to coarsest grid
    for (int l = 0; l < n_levels - 1; ++l)
    {
      restrict_field(levels[l].buf_rhs,
                     levels[l].nx,
                     levels[l].ny,
                     levels[l + 1].buf_rhs,
                     levels[l + 1].nx,
                     levels[l + 1].ny);
    }

    // Solve on coarsest grid
    zero_buffer(levels[n_levels - 1].buf_phi,
                levels[n_levels - 1].nx * levels[n_levels - 1].ny);
    relax_level(n_levels - 1, 50, 1.4f);

    // Walk up from coarse to fine, prolongating solution and running 1 V-cycle
    for (int l = n_levels - 2; l >= 0; --l)
    {
      zero_buffer(levels[l].buf_phi, levels[l].nx * levels[l].ny);

      prolongate_add(levels[l + 1].buf_phi,
                     levels[l + 1].nx,
                     levels[l + 1].ny,
                     levels[l].buf_phi,
                     levels[l].nx,
                     levels[l].ny);

      run_v_cycle(run_v_cycle, l);
    }
  }

  // --- Additional finest-level V-cycles

  for (int cycle = 0; cycle < v_cycles; ++cycle)
  {
    run_v_cycle(run_v_cycle, 0);
  }

  run_zero.finish();
  run_zero.read_buffer("l0_phi");

  phi.vector = std::move(levels[0].phi);

  // Remove arbitrary additive constant of pure-Neumann potential
  phi -= phi.mean();
}

} // namespace hmap::gpu
