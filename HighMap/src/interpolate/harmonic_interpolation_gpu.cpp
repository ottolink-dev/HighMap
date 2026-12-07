/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/operator.hpp"
#include "highmap/spatial/uv_tile.hpp"

namespace hmap::gpu
{

namespace
{

float compute_optimal_omega(const glm::ivec2 &shape, const UvTile &region)
{
  const int gx = (region.is_valid() && region.global_shape.x > 0)
                     ? region.global_shape.x
                     : shape.x;
  const int gy = (region.is_valid() && region.global_shape.y > 0)
                     ? region.global_shape.y
                     : shape.y;

  float pi = static_cast<float>(M_PI);
  float rho = 0.5f * (std::cos(pi / static_cast<float>(gx)) +
                      std::cos(pi / static_cast<float>(gy)));
  return 2.f / (1.f + std::sqrt(std::max(0.f, 1.f - rho * rho)));
}

int compute_batch_size(int            iterations_max,
                       int            sync_interval,
                       ICommunicator &comm)
{
  if (comm.size() <= 1) return iterations_max;
  if (sync_interval > 0) return sync_interval;
  return std::min(16, iterations_max);
}

} // namespace

Array harmonic_interpolation(const Array   &array,
                             const Array   &mask_fixed_values,
                             int            iterations_max,
                             float          tolerance,
                             float          omega,
                             int            sync_interval,
                             const UvTile  &region,
                             ICommunicator &comm,
                             const Array   *p_rhs,
                             bool           fix_domain_borders)
{
  if (!validate_non_empty(array)) return Array();
  if (!validate_same_shape(array, mask_fixed_values)) return Array();
  if (p_rhs && !validate_same_shape(array, *p_rhs)) return Array();

  Array u = array;

  if (omega <= 0.f) omega = compute_optimal_omega(u.shape, region);

  const int has_rhs = p_rhs ? 1 : 0;
  Array     dummy_rhs;
  if (!p_rhs) dummy_rhs = Array({1, 1}, 0.f);
  const std::vector<float> &rhs_vec = p_rhs ? p_rhs->vector : dummy_rhs.vector;

  int border_mask = 0;
  if (fix_domain_borders)
  {
    if (comm.size() <= 1 || !region.is_valid())
    {
      border_mask = 1 | 2 | 4 | 8;
    }
    else
    {
      if (region.is_left_border()) border_mask |= 1;
      if (region.is_right_border()) border_mask |= 2;
      if (region.is_bottom_border()) border_mask |= 4;
      if (region.is_top_border()) border_mask |= 8;
    }
  }

  const glm::ivec2 offset = region.is_valid() ? region.global_offset()
                                              : glm::ivec2{0, 0};

  auto run = clwrapper::Run("harmonic_interpolation_red_black_diff_rhs");
  std::vector<float> max_diff_buf(1, 0.f);

  run.bind_buffer<float>("u", u.vector);
  run.bind_buffer<float>("mask_fixed_values", mask_fixed_values.vector);
  run.bind_buffer<float>("rhs", rhs_vec);
  run.bind_buffer<float>("max_diff", max_diff_buf);
  run.bind_arguments(u.shape.x,
                     u.shape.y,
                     0,
                     omega,
                     0,
                     has_rhs,
                     border_mask,
                     offset.x,
                     offset.y);

  run.write_buffer("u");
  run.write_buffer("mask_fixed_values");
  run.write_buffer("rhs");

  const int check_interval = 16;
  const int batch_size = compute_batch_size(iterations_max,
                                            sync_interval,
                                            comm);

  for (int it_start = 0; it_start < iterations_max; it_start += batch_size)
  {
    const int it_end = std::min(iterations_max, it_start + batch_size);
    bool      converged = false;

    for (int it = it_start; it < it_end; ++it)
    {
      int track_diff = (tolerance > 0.f) &&
                               ((it % check_interval == check_interval - 1) ||
                                (it == it_end - 1) ||
                                (it == iterations_max - 1))
                           ? 1
                           : 0;

      if (track_diff)
      {
        max_diff_buf[0] = 0.f;
        run.write_buffer("max_diff");
      }

      // Pass 0: Red cells ((i + offset.x + j + offset.y) % 2 == 0)
      run.set_argument(6, 0);
      run.set_argument(8, track_diff);
      run.execute_async({u.shape.x, u.shape.y});

      // Pass 1: Black cells ((i + offset.x + j + offset.y) % 2 == 1)
      run.set_argument(6, 1);
      run.set_argument(8, track_diff);
      run.execute_async({u.shape.x, u.shape.y});

      if (track_diff)
      {
        run.read_buffer("max_diff");
        if (comm.size() <= 1 && max_diff_buf[0] < tolerance)
        {
          converged = true;
          break;
        }
      }
    }

    if (comm.size() > 1)
    {
      run.read_buffer("u");
      comm.sync_overlap_buffers(u, region, SyncOperation::Average);
      max_diff_buf[0] = comm.all_reduce(max_diff_buf[0], ReduceOp::Max);
      if (tolerance > 0.f && max_diff_buf[0] < tolerance) converged = true;
      if (!converged && it_end < iterations_max) run.write_buffer("u");
    }

    if (converged) break;
  }

  if (comm.size() <= 1) run.read_buffer("u");
  if (comm.size() > 1)
    comm.sync_overlap_buffers(u, region, SyncOperation::SmoothBlend);

  return u;
}

Array harmonic_interpolation(const Array   &array,
                             const Array   &mask_fixed_values,
                             const Array   &dx,
                             const Array   &dy,
                             int            iterations_max,
                             float          tolerance,
                             float          omega,
                             int            sync_interval,
                             const UvTile  &region,
                             ICommunicator &comm)
{
  if (!validate_non_empty(array)) return Array();
  if (!validate_same_shape(array, mask_fixed_values)) return Array();
  if (!validate_same_shape(array, dx)) return Array();
  if (!validate_same_shape(array, dy)) return Array();

  Array u = array;

  if (omega <= 0.f) omega = compute_optimal_omega(u.shape, region);

  auto run = clwrapper::Run("harmonic_interpolation_red_black_diff_aniso");
  std::vector<float> max_diff_buf(1, 0.f);

  run.bind_buffer<float>("u", u.vector);
  run.bind_buffer<float>("mask_fixed_values", mask_fixed_values.vector);
  run.bind_buffer<float>("dx", dx.vector);
  run.bind_buffer<float>("dy", dy.vector);
  run.bind_buffer<float>("max_diff", max_diff_buf);
  run.bind_arguments(u.shape.x, u.shape.y, 0, omega, 0);

  run.write_buffer("u");
  run.write_buffer("mask_fixed_values");
  run.write_buffer("dx");
  run.write_buffer("dy");

  const int check_interval = 16;
  const int batch_size = compute_batch_size(iterations_max,
                                            sync_interval,
                                            comm);

  for (int it_start = 0; it_start < iterations_max; it_start += batch_size)
  {
    const int it_end = std::min(iterations_max, it_start + batch_size);
    bool      converged = false;

    for (int it = it_start; it < it_end; ++it)
    {
      int track_diff = (tolerance > 0.f) &&
                               ((it % check_interval == check_interval - 1) ||
                                (it == it_end - 1) ||
                                (it == iterations_max - 1))
                           ? 1
                           : 0;

      if (track_diff)
      {
        max_diff_buf[0] = 0.f;
        run.write_buffer("max_diff");
      }

      // Pass 0: Red cells ((i + j) % 2 == 0)
      run.set_argument(7, 0);
      run.set_argument(9, track_diff);
      run.execute_async({u.shape.x, u.shape.y});

      // Pass 1: Black cells ((i + j) % 2 == 1)
      run.set_argument(7, 1);
      run.set_argument(9, track_diff);
      run.execute_async({u.shape.x, u.shape.y});

      if (track_diff)
      {
        run.read_buffer("max_diff");
        if (comm.size() <= 1 && max_diff_buf[0] < tolerance)
        {
          converged = true;
          break;
        }
      }
    }

    if (comm.size() > 1)
    {
      run.read_buffer("u");
      comm.sync_overlap_buffers(u, region, SyncOperation::Average);
      max_diff_buf[0] = comm.all_reduce(max_diff_buf[0], ReduceOp::Max);
      if (tolerance > 0.f && max_diff_buf[0] < tolerance) converged = true;
      if (!converged && it_end < iterations_max) run.write_buffer("u");
    }

    if (converged) break;
  }

  if (comm.size() <= 1) run.read_buffer("u");
  if (comm.size() > 1)
    comm.sync_overlap_buffers(u, region, SyncOperation::SmoothBlend);

  return u;
}

Array biharmonic_interpolation(const Array   &array,
                               const Array   &mask_fixed_values,
                               int            iterations_max,
                               float          tolerance,
                               float          omega,
                               int            sync_interval,
                               const UvTile  &region,
                               ICommunicator &comm)
{
  if (!validate_non_empty(array)) return Array();
  if (!validate_same_shape(array, mask_fixed_values)) return Array();

  Array u_a = array;
  Array u_b = array;

  if (omega <= 0.f) omega = 0.5f;

  auto               run = clwrapper::Run("biharmonic_interpolation_step");
  std::vector<float> max_diff_buf(1, 0.f);

  run.bind_buffer<float>("u_in", u_a.vector);
  run.bind_buffer<float>("u_out", u_b.vector);
  run.bind_buffer<float>("mask_fixed_values", mask_fixed_values.vector);
  run.bind_buffer<float>("max_diff", max_diff_buf);
  run.bind_arguments(u_a.shape.x, u_a.shape.y, omega, 0);

  run.write_buffer("u_in");
  run.write_buffer("mask_fixed_values");

  const int check_interval = 16;
  const int batch_size = compute_batch_size(iterations_max,
                                            sync_interval,
                                            comm);

  for (int it_start = 0; it_start < iterations_max; it_start += batch_size)
  {
    const int it_end = std::min(iterations_max, it_start + batch_size);
    bool      converged = false;

    for (int it = it_start; it < it_end; ++it)
    {
      int track_diff = (tolerance > 0.f) &&
                               ((it % check_interval == check_interval - 1) ||
                                (it == it_end - 1) ||
                                (it == iterations_max - 1))
                           ? 1
                           : 0;

      if (track_diff)
      {
        max_diff_buf[0] = 0.f;
        run.write_buffer("max_diff");
      }

      run.set_argument(7, track_diff);
      run.execute({u_a.shape.x, u_a.shape.y});

      run.read_buffer("u_out");
      u_a = u_b;
      run.write_buffer("u_in");

      if (track_diff)
      {
        run.read_buffer("max_diff");
        if (comm.size() <= 1 && max_diff_buf[0] < tolerance)
        {
          converged = true;
          break;
        }
      }
    }

    if (comm.size() > 1)
    {
      comm.sync_overlap_buffers(u_a, region, SyncOperation::Average);
      max_diff_buf[0] = comm.all_reduce(max_diff_buf[0], ReduceOp::Max);
      if (tolerance > 0.f && max_diff_buf[0] < tolerance) converged = true;
      if (!converged && it_end < iterations_max) run.write_buffer("u_in");
    }

    if (converged) break;
  }

  if (comm.size() > 1)
    comm.sync_overlap_buffers(u_a, region, SyncOperation::SmoothBlend);

  return u_a;
}

} // namespace hmap::gpu
