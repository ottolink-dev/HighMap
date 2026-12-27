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
#include "highmap/opencl/gpu_opencl.hpp"

namespace hmap::gpu
{

namespace
{

constexpr float kHardDirichletThreshold = 1.f - 1e-4f;

struct PoissonMgLevel
{
  int                nx = 0;
  int                ny = 0;
  float              inv_dx2 = 1.f;
  float              inv_dy2 = 1.f;
  std::vector<float> h;
  std::vector<float> rhs;
  std::vector<float> elev;
  std::vector<float> sigma;
  std::vector<float> weight;
  std::vector<float> res;
  clwrapper::Buffer  buf_h;
  clwrapper::Buffer  buf_rhs;
  clwrapper::Buffer  buf_elev;
  clwrapper::Buffer  buf_sigma;
  clwrapper::Buffer  buf_weight;
  clwrapper::Buffer  buf_res;
};

bool build_level0_constraints(int                 nx,
                              int                 ny,
                              const Array        *p_elevation,
                              const Array        *p_elevation_mask,
                              float               elevation_stiffness,
                              bool                fix_domain_borders,
                              std::vector<float> &elev_out,
                              std::vector<float> &sigma_out)
{
  const int n = nx * ny;
  elev_out.assign(n, 0.f);
  sigma_out.assign(n, 0.f);

  const float stiffness = std::max(0.f, elevation_stiffness);
  bool        has_any_constraint = false;

  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
    {
      const int   k = j * nx + i;
      const float e_val = p_elevation ? p_elevation->vector[k] : 0.f;

      const bool is_border = fix_domain_borders &&
                             (i == 0 || i == nx - 1 || j == 0 || j == ny - 1);

      if (is_border)
      {
        elev_out[k] = e_val;
        sigma_out[k] = -1.f;
        has_any_constraint = true;
        continue;
      }

      if (p_elevation_mask)
      {
        const float m = std::clamp(p_elevation_mask->vector[k], 0.f, 1.f);

        if (m >= kHardDirichletThreshold)
        {
          elev_out[k] = e_val;
          sigma_out[k] = -1.f;
          has_any_constraint = true;
        }
        else if (m > 0.f && stiffness > 0.f)
        {
          elev_out[k] = e_val;
          sigma_out[k] = stiffness * (m / (1.f - m));
          has_any_constraint = true;
        }
      }
    }

  return has_any_constraint;
}

void solve_poisson_multigrid_impl(const Array &rhs,
                                  Array       &h,
                                  const Array *p_weight,
                                  const Array *p_elevation,
                                  const Array *p_elevation_mask,
                                  float        elevation_stiffness,
                                  bool         fix_domain_borders,
                                  float        domain_x,
                                  float        domain_y,
                                  int          v_cycles,
                                  int          pre_sweeps,
                                  int          post_sweeps,
                                  float        omega)
{
  if (!validate_non_empty(rhs)) return;
  if (p_weight && !validate_same_shape(rhs, *p_weight)) return;
  if (p_elevation && !validate_same_shape(rhs, *p_elevation)) return;
  if (p_elevation_mask && !validate_same_shape(rhs, *p_elevation_mask)) return;

  if (h.shape != rhs.shape) h = Array(rhs.shape, 0.f);

  const int nx0 = rhs.shape.x;
  const int ny0 = rhs.shape.y;

  if (nx0 < 2 && ny0 < 2)
  {
    const bool has_pin = fix_domain_borders ||
                         (p_elevation_mask &&
                          p_elevation_mask->vector[0] > 0.f);
    h = Array(rhs.shape,
              (has_pin && p_elevation) ? p_elevation->vector[0] : 0.f);
    return;
  }

  v_cycles = std::max(0, v_cycles);
  pre_sweeps = std::max(1, pre_sweeps);
  post_sweeps = std::max(1, post_sweeps);
  omega = std::clamp(omega, 0.1f, 1.95f);

  const bool has_weight = (p_weight != nullptr);

  // --- Prepare level-0 constraints and RHS

  std::vector<float> elev0;
  std::vector<float> sigma0;
  bool               has_any_constraint = false;

  if (p_elevation_mask || fix_domain_borders)
  {
    has_any_constraint = build_level0_constraints(nx0,
                                                  ny0,
                                                  p_elevation,
                                                  p_elevation_mask,
                                                  elevation_stiffness,
                                                  fix_domain_borders,
                                                  elev0,
                                                  sigma0);
  }

  std::vector<float> rhs0 = rhs.vector;

  if (!has_any_constraint)
  {
    // enforce pure-Neumann solvability condition: zero-mean RHS
    const float rhs_mean = rhs.mean();
    for (float &v : rhs0)
      v -= rhs_mean;
  }
  else
  {
    // clear RHS on hard-Dirichlet cells so coarse FMG restriction is clean
    for (size_t k = 0; k < rhs0.size(); ++k)
      if (sigma0[k] < 0.f) rhs0[k] = 0.f;
  }

  // --- Build multigrid hierarchy dimensions

  std::vector<PoissonMgLevel> levels;

  int cur_nx = nx0;
  int cur_ny = ny0;

  while (true)
  {
    PoissonMgLevel lvl;
    lvl.nx = cur_nx;
    lvl.ny = cur_ny;

    const float dx = domain_x / static_cast<float>(cur_nx);
    const float dy = domain_y / static_cast<float>(cur_ny);

    lvl.inv_dx2 = 1.f / (dx * dx);
    lvl.inv_dy2 = 1.f / (dy * dy);

    const int n_cells = cur_nx * cur_ny;
    lvl.h.assign(n_cells, 0.f);
    lvl.rhs.assign(n_cells, 0.f);
    lvl.res.assign(n_cells, 0.f);

    if (has_any_constraint)
    {
      lvl.elev.assign(n_cells, 0.f);
      lvl.sigma.assign(n_cells, 0.f);
    }

    if (has_weight) lvl.weight.assign(n_cells, 1.f);

    levels.push_back(std::move(lvl));

    if (cur_nx <= 8 && cur_ny <= 8) break;

    const int next_nx = (cur_nx > 2) ? std::max(2, cur_nx / 2) : cur_nx;
    const int next_ny = (cur_ny > 2) ? std::max(2, cur_ny / 2) : cur_ny;

    if (next_nx == cur_nx && next_ny == cur_ny) break;

    cur_nx = next_nx;
    cur_ny = next_ny;
  }

  const int n_levels = static_cast<int>(levels.size());

  // populate finest level host buffers before upload
  levels[0].h = h.vector;
  levels[0].rhs = std::move(rhs0);

  if (has_any_constraint)
  {
    levels[0].elev = std::move(elev0);
    levels[0].sigma = std::move(sigma0);
  }

  if (has_weight) levels[0].weight = p_weight->vector;

  // --- Allocate resident GPU buffers on a shared command queue

  auto run_zero = clwrapper::Run("poisson_mg_zero");
  auto queue = run_zero.get_queue();

  // single-element dummy buffer used when optional fields are inactive
  std::vector<float> dummy_vec(1, 0.f);
  run_zero.reset_argcount();
  run_zero.bind_buffer<float>("dummy", dummy_vec);
  clwrapper::Buffer buf_dummy = run_zero.get_buffer("dummy");

  for (int l = 0; l < n_levels; ++l)
  {
    const std::string prefix = "l" + std::to_string(l) + "_";

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "h", levels[l].h);
    levels[l].buf_h = run_zero.get_buffer(prefix + "h");

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "rhs", levels[l].rhs);
    levels[l].buf_rhs = run_zero.get_buffer(prefix + "rhs");

    run_zero.reset_argcount();
    run_zero.bind_buffer<float>(prefix + "res", levels[l].res);
    levels[l].buf_res = run_zero.get_buffer(prefix + "res");

    if (has_any_constraint)
    {
      run_zero.reset_argcount();
      run_zero.bind_buffer<float>(prefix + "elev", levels[l].elev);
      levels[l].buf_elev = run_zero.get_buffer(prefix + "elev");

      run_zero.reset_argcount();
      run_zero.bind_buffer<float>(prefix + "sigma", levels[l].sigma);
      levels[l].buf_sigma = run_zero.get_buffer(prefix + "sigma");
    }
    else
    {
      levels[l].buf_elev = buf_dummy;
      levels[l].buf_sigma = buf_dummy;
    }

    if (has_weight)
    {
      run_zero.reset_argcount();
      run_zero.bind_buffer<float>(prefix + "weight", levels[l].weight);
      levels[l].buf_weight = run_zero.get_buffer(prefix + "weight");
    }
    else
    {
      levels[l].buf_weight = buf_dummy;
    }
  }

  // upload finest level inputs
  run_zero.write_buffer("l0_h");
  run_zero.write_buffer("l0_rhs");
  if (has_any_constraint)
  {
    run_zero.write_buffer("l0_elev");
    run_zero.write_buffer("l0_sigma");
  }
  if (has_weight) run_zero.write_buffer("l0_weight");

  const int has_sigma_flag = has_any_constraint ? 1 : 0;
  const int has_weight_flag = has_weight ? 1 : 0;

  // bind initial signatures for all multigrid kernels
  run_zero.reset_argcount();
  run_zero.bind_buffer("buf", levels[0].buf_h);
  run_zero.bind_arguments(levels[0].nx * levels[0].ny);

  auto run_init_h = clwrapper::Run("poisson_mg_init_level_h", queue);
  run_init_h.bind_buffer("h", levels[0].buf_h);
  run_init_h.bind_buffer("elev", levels[0].buf_elev);
  run_init_h.bind_buffer("sigma", levels[0].buf_sigma);
  run_init_h.bind_arguments(levels[0].nx * levels[0].ny);

  auto run_pin = clwrapper::Run("poisson_mg_apply_dirichlet", queue);
  run_pin.bind_buffer("h", levels[0].buf_h);
  run_pin.bind_buffer("elev", levels[0].buf_elev);
  run_pin.bind_buffer("sigma", levels[0].buf_sigma);
  run_pin.bind_arguments(levels[0].nx * levels[0].ny);

  auto run_coarsen = clwrapper::Run("poisson_mg_coarsen_constraints", queue);
  run_coarsen.bind_buffer("fine_elev", levels[0].buf_elev);
  run_coarsen.bind_buffer("fine_sigma", levels[0].buf_sigma);
  run_coarsen.bind_buffer("coarse_elev", levels[0].buf_elev);
  run_coarsen.bind_buffer("coarse_sigma", levels[0].buf_sigma);
  run_coarsen.bind_arguments(levels[0].nx,
                             levels[0].ny,
                             levels[0].nx,
                             levels[0].ny,
                             levels[0].inv_dx2,
                             levels[0].inv_dy2);

  auto run_rb = clwrapper::Run("poisson_mg_red_black", queue);
  run_rb.bind_buffer("h", levels[0].buf_h);
  run_rb.bind_buffer("rhs", levels[0].buf_rhs);
  run_rb.bind_buffer("elev", levels[0].buf_elev);
  run_rb.bind_buffer("sigma", levels[0].buf_sigma);
  run_rb.bind_buffer("weight", levels[0].buf_weight);
  run_rb.bind_arguments(levels[0].nx,
                        levels[0].ny,
                        levels[0].inv_dx2,
                        levels[0].inv_dy2,
                        0,
                        omega,
                        has_sigma_flag,
                        has_sigma_flag,
                        has_weight_flag);

  auto run_res = clwrapper::Run("poisson_mg_residual", queue);
  run_res.bind_buffer("h", levels[0].buf_h);
  run_res.bind_buffer("rhs", levels[0].buf_rhs);
  run_res.bind_buffer("elev", levels[0].buf_elev);
  run_res.bind_buffer("sigma", levels[0].buf_sigma);
  run_res.bind_buffer("weight", levels[0].buf_weight);
  run_res.bind_buffer("res", levels[0].buf_res);
  run_res.bind_arguments(levels[0].nx,
                         levels[0].ny,
                         levels[0].inv_dx2,
                         levels[0].inv_dy2,
                         has_sigma_flag,
                         has_sigma_flag,
                         has_weight_flag);

  auto run_rest = clwrapper::Run("poisson_mg_restrict", queue);
  run_rest.bind_buffer("fine", levels[0].buf_res);
  run_rest.bind_buffer("coarse", levels[0].buf_rhs);
  run_rest.bind_arguments(levels[0].nx,
                          levels[0].ny,
                          levels[0].nx,
                          levels[0].ny);

  auto run_prol = clwrapper::Run("poisson_mg_prolongate_add", queue);
  run_prol.bind_buffer("coarse", levels[0].buf_h);
  run_prol.bind_buffer("fine", levels[0].buf_h);
  run_prol.bind_buffer("fine_sigma", levels[0].buf_sigma);
  run_prol.bind_arguments(levels[0].nx,
                          levels[0].ny,
                          levels[0].nx,
                          levels[0].ny,
                          has_sigma_flag);

  // --- Helper lambdas dispatching asynchronously on the shared queue

  auto zero_buffer = [&](const clwrapper::Buffer &buf, int n)
  {
    run_zero.set_argument(0, buf.cl_buffer);
    run_zero.set_argument(1, n);
    run_zero.execute_async(n);
  };

  auto init_level_h = [&](int l)
  {
    const auto &lvl = levels[l];
    const int   n = lvl.nx * lvl.ny;

    if (!has_any_constraint)
    {
      zero_buffer(lvl.buf_h, n);
      return;
    }

    run_init_h.set_argument(0, lvl.buf_h.cl_buffer);
    run_init_h.set_argument(1, lvl.buf_elev.cl_buffer);
    run_init_h.set_argument(2, lvl.buf_sigma.cl_buffer);
    run_init_h.set_argument(3, n);
    run_init_h.execute_async(n);
  };

  auto pin_level_dirichlet = [&](int l)
  {
    if (!has_any_constraint) return;

    const auto &lvl = levels[l];
    const int   n = lvl.nx * lvl.ny;

    run_pin.set_argument(0, lvl.buf_h.cl_buffer);
    run_pin.set_argument(1, lvl.buf_elev.cl_buffer);
    run_pin.set_argument(2, lvl.buf_sigma.cl_buffer);
    run_pin.set_argument(3, n);
    run_pin.execute_async(n);
  };

  auto relax_level = [&](int l, int sweeps, float level_omega, int use_elev)
  {
    const auto &lvl = levels[l];

    run_rb.set_argument(0, lvl.buf_h.cl_buffer);
    run_rb.set_argument(1, lvl.buf_rhs.cl_buffer);
    run_rb.set_argument(2, lvl.buf_elev.cl_buffer);
    run_rb.set_argument(3, lvl.buf_sigma.cl_buffer);
    run_rb.set_argument(4, lvl.buf_weight.cl_buffer);
    run_rb.set_argument(5, lvl.nx);
    run_rb.set_argument(6, lvl.ny);
    run_rb.set_argument(7, lvl.inv_dx2);
    run_rb.set_argument(8, lvl.inv_dy2);
    run_rb.set_argument(10, level_omega);
    run_rb.set_argument(11, use_elev);
    run_rb.set_argument(12, has_sigma_flag);
    run_rb.set_argument(13, has_weight_flag);

    for (int s = 0; s < sweeps; ++s)
    {
      run_rb.set_argument(9, 0);
      run_rb.execute_async({lvl.nx, lvl.ny});

      run_rb.set_argument(9, 1);
      run_rb.execute_async({lvl.nx, lvl.ny});
    }
  };

  auto compute_residual = [&](int l, int use_elev)
  {
    const auto &lvl = levels[l];

    run_res.set_argument(0, lvl.buf_h.cl_buffer);
    run_res.set_argument(1, lvl.buf_rhs.cl_buffer);
    run_res.set_argument(2, lvl.buf_elev.cl_buffer);
    run_res.set_argument(3, lvl.buf_sigma.cl_buffer);
    run_res.set_argument(4, lvl.buf_weight.cl_buffer);
    run_res.set_argument(5, lvl.buf_res.cl_buffer);
    run_res.set_argument(6, lvl.nx);
    run_res.set_argument(7, lvl.ny);
    run_res.set_argument(8, lvl.inv_dx2);
    run_res.set_argument(9, lvl.inv_dy2);
    run_res.set_argument(10, use_elev);
    run_res.set_argument(11, has_sigma_flag);
    run_res.set_argument(12, has_weight_flag);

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

  auto prolongate_add = [&](int coarse_l, int fine_l)
  {
    const auto &coarse = levels[coarse_l];
    const auto &fine = levels[fine_l];

    run_prol.set_argument(0, coarse.buf_h.cl_buffer);
    run_prol.set_argument(1, fine.buf_h.cl_buffer);
    run_prol.set_argument(2, fine.buf_sigma.cl_buffer);
    run_prol.set_argument(3, coarse.nx);
    run_prol.set_argument(4, coarse.ny);
    run_prol.set_argument(5, fine.nx);
    run_prol.set_argument(6, fine.ny);
    run_prol.set_argument(7, has_sigma_flag);

    run_prol.execute_async({fine.nx, fine.ny});
  };

  // --- Restrict variable conductivity weights and constraints down hierarchy

  if (has_weight)
  {
    for (int l = 0; l < n_levels - 1; ++l)
    {
      restrict_field(levels[l].buf_weight,
                     levels[l].nx,
                     levels[l].ny,
                     levels[l + 1].buf_weight,
                     levels[l + 1].nx,
                     levels[l + 1].ny);
    }
  }

  if (has_any_constraint)
  {
    for (int l = 0; l < n_levels - 1; ++l)
    {
      const auto &fine = levels[l];
      const auto &coarse = levels[l + 1];

      run_coarsen.set_argument(0, fine.buf_elev.cl_buffer);
      run_coarsen.set_argument(1, fine.buf_sigma.cl_buffer);
      run_coarsen.set_argument(2, coarse.buf_elev.cl_buffer);
      run_coarsen.set_argument(3, coarse.buf_sigma.cl_buffer);
      run_coarsen.set_argument(4, fine.nx);
      run_coarsen.set_argument(5, fine.ny);
      run_coarsen.set_argument(6, coarse.nx);
      run_coarsen.set_argument(7, coarse.ny);
      run_coarsen.set_argument(8, fine.inv_dx2);
      run_coarsen.set_argument(9, fine.inv_dy2);

      run_coarsen.execute_async({coarse.nx, coarse.ny});
    }
  }

  // Recursive V-cycle: top_l solves the full problem (use_elev = has_sigma);
  // all coarser levels > top_l solve the residual error equation (use_elev = 0)
  auto run_v_cycle = [&](auto &self, int top_l, int l) -> void
  {
    const int use_elev = (has_any_constraint && l == top_l) ? 1 : 0;

    if (l == n_levels - 1)
    {
      relax_level(l, 40, 1.4f, use_elev);
      return;
    }

    relax_level(l, pre_sweeps, omega, use_elev);

    compute_residual(l, use_elev);

    restrict_field(levels[l].buf_res,
                   levels[l].nx,
                   levels[l].ny,
                   levels[l + 1].buf_rhs,
                   levels[l + 1].nx,
                   levels[l + 1].ny);

    zero_buffer(levels[l + 1].buf_h, levels[l + 1].nx * levels[l + 1].ny);

    self(self, top_l, l + 1);

    prolongate_add(l + 1, l);

    relax_level(l, post_sweeps, omega, use_elev);
  };

  // --- Full Multigrid (FMG) initialization when starting from zero

  bool is_zero_init = true;
  for (float v : h.vector)
  {
    if (std::abs(v) > 1e-12f)
    {
      is_zero_init = false;
      break;
    }
  }

  if (is_zero_init && n_levels > 1)
  {
    for (int l = 0; l < n_levels - 1; ++l)
    {
      restrict_field(levels[l].buf_rhs,
                     levels[l].nx,
                     levels[l].ny,
                     levels[l + 1].buf_rhs,
                     levels[l + 1].nx,
                     levels[l + 1].ny);
    }

    init_level_h(n_levels - 1);
    relax_level(n_levels - 1, 50, 1.4f, has_sigma_flag);

    for (int l = n_levels - 2; l >= 0; --l)
    {
      init_level_h(l);
      prolongate_add(l + 1, l);
      run_v_cycle(run_v_cycle, l, l);
    }
  }
  else
  {
    pin_level_dirichlet(0);
  }

  // --- Additional finest-level V-cycles

  for (int cycle = 0; cycle < v_cycles; ++cycle)
  {
    run_v_cycle(run_v_cycle, 0, 0);
  }

  pin_level_dirichlet(0);

  run_zero.finish();
  run_zero.read_buffer("l0_h");

  h.vector = std::move(levels[0].h);

  // remove arbitrary additive constant for pure-Neumann problems
  if (!has_any_constraint)
  {
    const float target_mean = p_elevation ? p_elevation->mean() : 0.f;
    h += (target_mean - h.mean());
  }
}

} // namespace

Array reconstruct_from_gradients(const Array *p_gx,
                                 const Array *p_gy,
                                 const Array *p_elevation,
                                 const Array *p_elevation_mask,
                                 const Array *p_gradient_mask,
                                 float        gradient_scale,
                                 float        elevation_stiffness,
                                 bool         fix_domain_borders,
                                 int          v_cycles,
                                 int          pre_sweeps,
                                 int          post_sweeps,
                                 float        omega)
{
  const Array *p_ref = p_gx               ? p_gx
                       : p_gy             ? p_gy
                       : p_elevation      ? p_elevation
                       : p_elevation_mask ? p_elevation_mask
                                          : p_gradient_mask;

  if (!p_ref || !validate_non_empty(*p_ref)) return Array();

  const glm::ivec2 shape = p_ref->shape;

  if (p_gx && !validate_same_shape(*p_ref, *p_gx)) return Array();
  if (p_gy && !validate_same_shape(*p_ref, *p_gy)) return Array();
  if (p_elevation && !validate_same_shape(*p_ref, *p_elevation)) return Array();
  if (p_elevation_mask && !validate_same_shape(*p_ref, *p_elevation_mask))
    return Array();
  if (p_gradient_mask && !validate_same_shape(*p_ref, *p_gradient_mask))
    return Array();

  Array rhs(shape, 0.f);

  if ((p_gx || p_gy) && gradient_scale != 0.f)
  {
    auto run_div = clwrapper::Run("poisson_mg_divergence_fv");

    helper_bind_optional_buffer(run_div, "gx", p_gx);
    helper_bind_optional_buffer(run_div, "gy", p_gy);
    helper_bind_optional_buffer(run_div, "gmask", p_gradient_mask);
    run_div.bind_buffer<float>("rhs", rhs.vector);
    run_div.bind_arguments(shape.x,
                           shape.y,
                           p_gx ? 1 : 0,
                           p_gy ? 1 : 0,
                           p_gradient_mask ? 1 : 0,
                           gradient_scale);

    run_div.execute({shape.x, shape.y});
    run_div.read_buffer("rhs");
  }

  Array h(shape, 0.f);

  solve_poisson_multigrid(rhs,
                          h,
                          p_elevation,
                          p_elevation_mask,
                          elevation_stiffness,
                          fix_domain_borders,
                          v_cycles,
                          pre_sweeps,
                          post_sweeps,
                          omega);

  return h;
}

Array reconstruct_from_gradients(const Array &gx,
                                 const Array &gy,
                                 const Array *p_elevation,
                                 const Array *p_elevation_mask,
                                 const Array *p_gradient_mask,
                                 float        gradient_scale,
                                 float        elevation_stiffness,
                                 bool         fix_domain_borders,
                                 int          v_cycles,
                                 int          pre_sweeps,
                                 int          post_sweeps,
                                 float        omega)
{
  return reconstruct_from_gradients(&gx,
                                    &gy,
                                    p_elevation,
                                    p_elevation_mask,
                                    p_gradient_mask,
                                    gradient_scale,
                                    elevation_stiffness,
                                    fix_domain_borders,
                                    v_cycles,
                                    pre_sweeps,
                                    post_sweeps,
                                    omega);
}

void solve_poisson_multigrid(const Array &rhs,
                             Array       &h,
                             const Array *p_elevation,
                             const Array *p_elevation_mask,
                             float        elevation_stiffness,
                             bool         fix_domain_borders,
                             int          v_cycles,
                             int          pre_sweeps,
                             int          post_sweeps,
                             float        omega)
{
  if (!validate_non_empty(rhs)) return;

  solve_poisson_multigrid_impl(rhs,
                               h,
                               nullptr,
                               p_elevation,
                               p_elevation_mask,
                               elevation_stiffness,
                               fix_domain_borders,
                               static_cast<float>(rhs.shape.x),
                               static_cast<float>(rhs.shape.y),
                               v_cycles,
                               pre_sweeps,
                               post_sweeps,
                               omega);
}

void solve_poisson_variable(const Array &rhs,
                            const Array &weight,
                            Array       &phi,
                            int          v_cycles,
                            int          pre_sweeps,
                            int          post_sweeps,
                            float        omega)
{
  if (!validate_non_empty(rhs)) return;

  const float domain_x = 1.f;
  const float domain_y = static_cast<float>(rhs.shape.y) /
                         static_cast<float>(rhs.shape.x);

  solve_poisson_multigrid_impl(rhs,
                               phi,
                               &weight,
                               nullptr,
                               nullptr,
                               0.f,
                               false,
                               domain_x,
                               domain_y,
                               v_cycles,
                               pre_sweeps,
                               post_sweeps,
                               omega);
}

} // namespace hmap::gpu
