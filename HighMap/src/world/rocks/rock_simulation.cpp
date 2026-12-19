/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "cl_wrapper/device_manager.hpp"
#include "cl_wrapper/run.hpp"

#include "highmap/array.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/logger.hpp"
#include "highmap/opencl/gpu_opencl.hpp"
#include "highmap/spatial/uv_rect.hpp"
#include "highmap/world/rocks/rock.hpp"
#include "highmap/world/rocks/rock_distribution.hpp"
#include "highmap/world/rocks/rock_field.hpp"
#include "highmap/world/rocks/rock_seeding.hpp"
#include "highmap/world/rocks/rock_simulation.hpp"

#include <numbers>

namespace hmap
{

// --- Rock simulation functions

RockField simulate_rock_emission(size_t                       rock_count,
                                 const Array                 &emission_density,
                                 const Array                 &elevation,
                                 const Array                 *p_friction_map,
                                 const RockDistribution      &dist,
                                 const RockSimulationOptions &options)
{
  if (rock_count == 0 || !validate_non_empty(emission_density) ||
      !validate_non_empty(elevation))
  {
    return RockField();
  }

  RockSeedingOptions seed_opts;
  seed_opts.bbox = options.bbox;
  seed_opts.distribution = dist;
  seed_opts.seed = options.seed;

  // seed initial rocks at emission sources
  RockField initial_rocks = seed_rock_field(rock_count,
                                            emission_density,
                                            {},
                                            seed_opts);

  return simulate_rock_trajectories(initial_rocks,
                                    elevation,
                                    p_friction_map,
                                    options);
}

RockField simulate_rock_trajectories(const RockField &rocks,
                                     const Array     &elevation,
                                     const Array     *p_friction_map,
                                     const RockSimulationOptions &options)
{
  static_assert(sizeof(glm::vec4) == 4 * sizeof(float) &&
                    std::is_trivially_copyable_v<glm::vec4>,
                "glm::vec4 must match OpenCL float4 layout");

  if (rocks.empty() || !validate_non_empty(elevation)) return rocks;

  if (p_friction_map && !validate_same_shape(elevation, *p_friction_map))
  {
    return rocks;
  }

  if (options.max_steps <= 0) return rocks;

  const BBox2D &bbox = options.bbox;
  const float   dom_w = bbox.max.x - bbox.min.x;
  const float   dom_h = bbox.max.y - bbox.min.y;

  if (dom_w <= 1e-7f || dom_h <= 1e-7f)
  {
    hmap::log::warn("simulate_rock_trajectories: invalid bbox ({}, {}, {}, {})",
                    bbox.min.x,
                    bbox.max.x,
                    bbox.min.y,
                    bbox.max.y);
    return rocks;
  }

  if (options.time_step <= 0.0f)
  {
    hmap::log::warn("simulate_rock_trajectories: time_step must be positive");
    return rocks;
  }

  if (!clwrapper::DeviceManager::get_instance().is_ready())
  {
    hmap::log::warn(
        "simulate_rock_trajectories: OpenCL device is not ready; returning "
        "unchanged rocks");
    return rocks;
  }

  const int        num_rocks = static_cast<int>(rocks.size());
  const glm::ivec2 shape = elevation.shape;
  const UvRect     uv_rect = UvRect::from_bbox2d(bbox);

  // --- Prepare GPU rock buffers

  std::vector<float>    pos_rad(num_rocks * 4);
  std::vector<float>    vel_mass(num_rocks * 4);
  std::vector<uint32_t> status_class(num_rocks * 2);

  float max_radius = 1e-4f;

  for (int i = 0; i < num_rocks; ++i)
  {
    const auto &item = rocks[i];
    const float r = std::max(1e-5f, item.radius);
    max_radius = std::max(max_radius, r);

    // snap rocks with z == 0 onto the terrain surface
    float z_pos = item.position.z;

    if (std::abs(z_pos) < 1e-5f)
    {
      const float h = elevation.get_value_bilinear(item.position.x,
                                                   item.position.y,
                                                   uv_rect);
      z_pos = h + r;
    }

    pos_rad[i * 4 + 0] = item.position.x;
    pos_rad[i * 4 + 1] = item.position.y;
    pos_rad[i * 4 + 2] = z_pos;
    pos_rad[i * 4 + 3] = r;

    // mass proportional to volume (4/3 * pi * r^3, rho ~ 2500 kg/m^3)
    const float mass = (4.0f / 3.0f) * std::numbers::pi_v<float> * r * r * r *
                       2500.0f;

    vel_mass[i * 4 + 0] = 0.0f;
    vel_mass[i * 4 + 1] = 0.0f;
    vel_mass[i * 4 + 2] = 0.0f;
    vel_mass[i * 4 + 3] = mass;

    status_class[i * 2 + 0] = 0; // ROCK_STATUS_ACTIVE
    status_class[i * 2 + 1] = item.class_id;
  }

  std::vector<float> init_pos_rad = pos_rad;

  // --- Progressive spawning step calculation

  const int total_steps = options.max_steps;

  std::vector<int> spawn_step(num_rocks, 0);
  const float      spawn_frac = std::clamp(options.spawn_fraction, 0.0f, 1.0f);
  const int        max_spawn_step = std::min(
      total_steps - 1,
      static_cast<int>(spawn_frac * static_cast<float>(total_steps)));

  if (max_spawn_step > 0 && num_rocks > 1)
  {
    for (int i = 0; i < num_rocks; ++i)
    {
      // distribute spawn step linearly across rock indices
      spawn_step[i] = static_cast<int>(
          (static_cast<float>(i) / static_cast<float>(num_rocks - 1)) *
          static_cast<float>(max_spawn_step));

      if (spawn_step[i] > 0)
      {
        status_class[i * 2 + 0] = 3; // ROCK_STATUS_UNSPAWNED
      }
    }
  }

  // --- OpenCL simulation run dispatch

  // ensure cell_size_x/y >= 2 * max_radius whenever the domain allows it
  const float cell_size = std::max(2.0f * max_radius, 1e-4f);
  const int   grid_cells_x = std::clamp(
      static_cast<int>(std::floor(dom_w / cell_size)),
      1,
      512);
  const int grid_cells_y = std::clamp(
      static_cast<int>(std::floor(dom_h / cell_size)),
      1,
      512);
  const float cell_size_x = dom_w / static_cast<float>(grid_cells_x);
  const float cell_size_y = dom_h / static_cast<float>(grid_cells_y);

  const int        total_cells = grid_cells_x * grid_cells_y;
  std::vector<int> grid_heads(total_cells, -1);
  std::vector<int> grid_next(num_rocks, -1);
  std::vector<int> grid_step_tag(total_cells, 0);

  auto run_sim = clwrapper::Run("rock_simulate_physics");
  run_sim.bind_buffer<float>("pos_rad", pos_rad);
  run_sim.bind_buffer<float>("vel_mass", vel_mass);
  run_sim.bind_buffer<uint32_t>("status_class", status_class);
  run_sim.bind_buffer<float>("init_pos_rad", init_pos_rad);
  run_sim.bind_buffer<int>("spawn_step", spawn_step);
  run_sim.bind_buffer<float>("z", elevation.vector);
  gpu::helper_bind_optional_buffer(run_sim, "friction_map", p_friction_map);
  run_sim.bind_buffer<int>("grid_heads", grid_heads);
  run_sim.bind_buffer<int>("grid_next", grid_next);
  run_sim.bind_buffer<int>("grid_step_tag", grid_step_tag);

  const glm::vec4 bbox_vec4 = bbox.to_vec4();

  run_sim.bind_arguments(num_rocks,
                         shape.x,
                         shape.y,
                         bbox_vec4,
                         options.time_step,
                         options.gravity,
                         options.soil_friction,
                         options.rolling_resistance,
                         options.inter_rock_restitution,
                         options.min_velocity,
                         p_friction_map ? 1 : 0,
                         options.respawn_out_of_bounds ? 1 : 0,
                         options.seed,
                         total_steps,
                         grid_cells_x,
                         grid_cells_y,
                         cell_size_x,
                         cell_size_y);

  run_sim.write_buffer("pos_rad");
  run_sim.write_buffer("vel_mass");
  run_sim.write_buffer("status_class");
  run_sim.write_buffer("init_pos_rad");
  run_sim.write_buffer("spawn_step");
  run_sim.write_buffer("z");
  run_sim.write_buffer("grid_heads");
  run_sim.write_buffer("grid_next");
  run_sim.write_buffer("grid_step_tag");

  run_sim.execute(num_rocks);

  run_sim.read_buffer("pos_rad");
  run_sim.read_buffer("status_class");

  std::vector<Rock> final_rocks;
  final_rocks.reserve(num_rocks);

  for (int i = 0; i < num_rocks; ++i)
  {
    const uint32_t status = status_class[i * 2 + 0];

    if (status == 2) // ROCK_STATUS_OUT_OF_BOUNDS
    {
      if (options.respawn_out_of_bounds)
      {
        final_rocks.emplace_back(rocks[i]);
      }

      continue;
    }

    const glm::vec3 pos(pos_rad[i * 4 + 0],
                        pos_rad[i * 4 + 1],
                        pos_rad[i * 4 + 2]);
    const float     r = pos_rad[i * 4 + 3];
    const uint32_t  cid = status_class[i * 2 + 1];

    if (!std::isfinite(pos.x) || !std::isfinite(pos.y) ||
        !std::isfinite(pos.z) || !std::isfinite(r) || r <= 0.0f)
    {
      if (options.respawn_out_of_bounds)
      {
        final_rocks.emplace_back(rocks[i]);
      }

      continue;
    }

    final_rocks.emplace_back(pos, cid, r);
  }

  return RockField(std::move(final_rocks));
}

} // namespace hmap
