/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#include <cstddef>
#include <utility>

#include "highmap/array.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/scatter/scatter_field.hpp"
#include "highmap/scatter/scatter_seeding.hpp"
#include "highmap/world/rocks/rock_distribution.hpp"
#include "highmap/world/rocks/rock_field.hpp"
#include "highmap/world/rocks/rock_seeding.hpp"

#include "rock_internal.hpp"

namespace hmap
{

// --- Rock seeding functions

RockField seed_rock_field(size_t                    rock_count,
                          const Array              &density,
                          const Array              &exclusion,
                          const RockSeedingOptions &options,
                          const UvTile             &region,
                          ICommunicator            &comm)
{
  const auto ctx = rocks_internal::prepare_rock_seeding(rock_count,
                                                        density,
                                                        exclusion,
                                                        options,
                                                        region,
                                                        comm);
  if (!ctx.valid) return RockField();

  ScatterSeedingOptions scatter_opts;
  scatter_opts.bbox = ctx.local_bbox;
  scatter_opts.seed = ctx.local_seed;
  scatter_opts.exclusion_threshold = options.exclusion_threshold;
  scatter_opts.default_radius = options.distribution.radius_min;

  // effective_density is already exclusion-masked, so pass an empty exclusion
  ScatterField field = seed_scatter_clusters(1,
                                             ctx.local_rock_count,
                                             ctx.effective_density,
                                             {},
                                             0.05f,
                                             8,
                                             scatter_opts);

  rocks_internal::filter_excluded_rocks(field,
                                        exclusion,
                                        options.exclusion_threshold,
                                        ctx.local_bbox);

  RockField rock_field(std::move(field));

  for (auto &rock : rock_field)
  {
    rock.class_id = options.distribution.class_id;
  }

  rock_field.apply_power_law_distribution(options.distribution, ctx.local_seed);
  rock_field.prune_collisions();

  return rock_field;
}

} // namespace hmap
