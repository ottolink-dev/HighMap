/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file biome_lut.hpp
 * @brief N-dimensional lookup table mapping normalized input fields to biomes.
 * @copyright Copyright (c) 2026 Otto Link.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/world/biome/biome.hpp"
#include "highmap/world/biome/biome_field.hpp"

namespace hmap
{

class ICommunicator;

/**
 * @struct BiomeLUTEntry
 * @brief Associates a Biome with a normalized centroid in the LUT space.
 */
struct BiomeLUTEntry
{
  Biome              biome;
  std::vector<float> centroid;      ///< Normalized coordinates in [0, 1]^dim.
  float              weight = 1.0f; ///< Influence weight (> 0, distorts nearest search).
};

/**
 * @class BiomeLUT
 * @brief Lookup table mapping normalized input coordinates/fields to the
 * nearest biome ID.
 */
class BiomeLUT
{
public:
  /**
   * @brief Constructs a BiomeLUT with the given input dimensionality.
   * @param dim Number of input dimensions (default 2).
   */
  explicit BiomeLUT(size_t dim = 2);

  /**
   * @brief Adds a biome with an N-dimensional centroid (clamped to [0, 1]).
   * @param biome    Biome descriptor.
   * @param centroid Centroid coordinates (size must match dim()).
   * @param weight   Optional influence weight (> 0, default 1.0f).
   */
  void add(const Biome              &biome,
           const std::vector<float> &centroid,
           float                     weight = 1.0f);

  /**
   * @brief Convenience overload for adding a biome in a 2D LUT.
   * @param biome  Biome descriptor.
   * @param x      First normalized coordinate (clamped to [0, 1]).
   * @param y      Second normalized coordinate (clamped to [0, 1]).
   * @param weight Optional influence weight (> 0, default 1.0f).
   */
  void add(const Biome &biome, float x, float y, float weight = 1.0f);

  /**
   * @brief Bakes all named biome colors and scalars into a BiomeField.
   * @param  fields      Input arrays (size must match dim(), all same shape).
   * @param  temperature Softmax temperature (> 0, smaller = sharper).
   * @return             Baked BiomeField with blended Textures and Arrays.
   */
  BiomeField bake(const std::vector<const Array *> &fields,
                  float                             temperature = 0.1f) const;

  /**
   * @brief Convenience overload for baking a 2D BiomeLUT into a BiomeField.
   * @param  field_x     First normalized input field.
   * @param  field_y     Second normalized input field.
   * @param  temperature Softmax temperature (> 0, smaller = sharper).
   * @return             Baked BiomeField with blended Textures and Arrays.
   */
  BiomeField bake(const Array &field_x,
                  const Array &field_y,
                  float        temperature = 0.1f) const;

  /**
   * @brief Bakes all named biome colors and scalars into a BiomeField using
   * Delaunay triangulation, partial seeding, and neighbor propagation.
   * @param  fields                 Input arrays (size must match dim(), all
   *                                same shape).
   * @param  control_points_count   Number of Delaunay control points.
   * @param  seed                   Random seed for control points and seeding.
   * @param  seed_ratio             Fraction of control points initially seeded
   *                                (default 0.1f).
   * @param  max_iterations         Maximum propagation iterations (0 = until
   *                                convergence).
   * @param  seed_random_proba      Probability in [0, 1] of picking a random
   *                                biome during seeding (default 0.0f).
   * @param  propagate_random_proba Probability in [0, 1] of picking a random
   *                                biome during neighbor propagation (default
   *                                0.0f).
   * @param  region                 UV tile region for tiled/distributed
   *                                execution.
   * @param  p_comm                 Optional communicator for distributed
   *                                execution.
   * @return                        Baked BiomeField with spatially propagated
   *                                Textures and Arrays.
   */
  BiomeField bake_delaunay(const std::vector<const Array *> &fields,
                           int            control_points_count,
                           std::uint32_t  seed,
                           float          seed_ratio = 0.1f,
                           int            max_iterations = 0,
                           float          seed_random_proba = 0.0f,
                           float          propagate_random_proba = 0.0f,
                           float          temperature = 0.1f,
                           const UvTile  &region = UvTile::unit(),
                           ICommunicator *p_comm = nullptr) const;

  /**
   * @brief Convenience overload for baking a 2D BiomeLUT with Delaunay seeding
   * and propagation.
   */
  BiomeField bake_delaunay(const Array   &field_x,
                           const Array   &field_y,
                           int            control_points_count,
                           std::uint32_t  seed,
                           float          seed_ratio = 0.1f,
                           int            max_iterations = 0,
                           float          seed_random_proba = 0.0f,
                           float          propagate_random_proba = 0.0f,
                           float          temperature = 0.1f,
                           const UvTile  &region = UvTile::unit(),
                           ICommunicator *p_comm = nullptr) const;

  /**
   * @brief Returns the number of input dimensions.
   */
  size_t dim() const
  {
    return this->dim_;
  }

  /**
   * @brief Returns the registered biome entries.
   */
  const std::vector<BiomeLUTEntry> &entries() const
  {
    return this->entries_;
  }

  /**
   * @brief Evaluates the nearest biome ID for each cell of the input fields.
   * @param  fields Input arrays (size must match dim(), all same shape).
   * @return        Array of nearest biome IDs (as floats), or -1 if empty.
   */
  Array eval(const std::vector<const Array *> &fields) const;

  /**
   * @brief Convenience overload for evaluating a 2D LUT.
   * @param  field_x First normalized input field.
   * @param  field_y Second normalized input field.
   * @return         Array of nearest biome IDs (as floats), or -1 if empty.
   */
  Array eval(const Array &field_x, const Array &field_y) const;

  /**
   * @brief Evaluates softmax biome weights for each cell of the input fields.
   * @param  fields      Input arrays (size must match dim(), all same shape).
   * @param  temperature Softmax temperature (> 0, smaller = sharper).
   * @return             One weight Array per biome in entries(), or empty if no
   *                     biomes are registered.
   */
  std::vector<Array> eval_weights(const std::vector<const Array *> &fields,
                                  float temperature = 0.1f) const;

  /**
   * @brief Convenience overload for evaluating 2D softmax biome weights.
   * @param  field_x     First normalized input field.
   * @param  field_y     Second normalized input field.
   * @param  temperature Softmax temperature (> 0, smaller = sharper).
   * @return             One weight Array per biome in entries(), or empty if no
   *                     biomes are registered.
   */
  std::vector<Array> eval_weights(const Array &field_x,
                                  const Array &field_y,
                                  float        temperature = 0.1f) const;

  /**
   * @brief Evaluates spatially propagated biome weights using Delaunay
   * triangulation, partial seeding, and neighbor propagation.
   * @param  fields                 Input arrays (size must match dim(), all
   *                                same shape).
   * @param  control_points_count   Number of Delaunay control points.
   * @param  seed                   Random seed for control points and seeding.
   * @param  seed_ratio             Fraction of control points initially seeded
   *                                (default 0.1f).
   * @param  max_iterations         Maximum propagation iterations (0 = until
   *                                convergence).
   * @param  seed_random_proba      Probability in [0, 1] of picking a random
   *                                biome during seeding (default 0.0f).
   * @param  propagate_random_proba Probability in [0, 1] of picking a random
   *                                biome during neighbor propagation (default
   *                                0.0f).
   * @param  temperature            Softmax temperature (> 0, smaller = sharper).
   * @param  region                 UV tile region for tiled/distributed
   *                                execution.
   * @param  p_comm                 Optional communicator for distributed
   *                                execution.
   * @return                        One weight Array per biome in entries(), or
   *                                empty if no biomes are registered.
   */
  std::vector<Array> eval_weights_delaunay(
      const std::vector<const Array *> &fields,
      int                               control_points_count,
      std::uint32_t                     seed,
      float                             seed_ratio = 0.1f,
      int                               max_iterations = 0,
      float                             seed_random_proba = 0.0f,
      float                             propagate_random_proba = 0.0f,
      float                             temperature = 0.1f,
      const UvTile                     &region = UvTile::unit(),
      ICommunicator                    *p_comm = nullptr) const;

  /**
   * @brief Convenience overload for evaluating 2D Delaunay-propagated biome
   * weights.
   */
  std::vector<Array> eval_weights_delaunay(
      const Array   &field_x,
      const Array   &field_y,
      int            control_points_count,
      std::uint32_t  seed,
      float          seed_ratio = 0.1f,
      int            max_iterations = 0,
      float          seed_random_proba = 0.0f,
      float          propagate_random_proba = 0.0f,
      float          temperature = 0.1f,
      const UvTile  &region = UvTile::unit(),
      ICommunicator *p_comm = nullptr) const;

  /**
   * @brief Returns the nearest biome ID for a single N-dimensional point.
   * @param  coords Input coordinates (clamped to [0, 1]).
   * @return        Index of the nearest biome in entries(), or -1 if empty.
   */
  int nearest_id(const std::vector<float> &coords) const;

  /**
   * @brief Convenience overload for querying a single 2D point.
   * @param  x First normalized coordinate (clamped to [0, 1]).
   * @param  y Second normalized coordinate (clamped to [0, 1]).
   * @return   Index of the nearest biome in entries(), or -1 if empty.
   */
  int nearest_id(float x, float y) const;

  /**
   * @brief Computes softmax biome weights for a single N-dimensional point.
   * @param  coords      Input coordinates (clamped to [0, 1]).
   * @param  temperature Softmax temperature (> 0, smaller = sharper).
   * @return             Normalized weight for each biome in entries().
   */
  std::vector<float> weights(const std::vector<float> &coords,
                             float temperature = 0.1f) const;

  /**
   * @brief Convenience overload for computing softmax biome weights at a 2D
   * point.
   * @param  x           First normalized coordinate (clamped to [0, 1]).
   * @param  y           Second normalized coordinate (clamped to [0, 1]).
   * @param  temperature Softmax temperature (> 0, smaller = sharper).
   * @return             Normalized weight for each biome in entries().
   */
  std::vector<float> weights(float x, float y, float temperature = 0.1f) const;

private:
  size_t                     dim_;
  std::vector<BiomeLUTEntry> entries_;
};

} // namespace hmap
