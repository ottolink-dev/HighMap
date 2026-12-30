/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/math/profiles.hpp"

namespace hmap
{

class TerrainTriMesh;

/**
 * @brief Resolves flow sinks and unwanted upslopes using Dijkstra pathfinding
 * and a Minimum Spanning Tree (MST) over sinks and boundary outlets.
 *
 * This function identifies all flow sinks and boundary outlets, computes
 * candidate optimal path connections via multi-source Dijkstra search,
 * constructs a Minimum Spanning Forest (Kruskal's algorithm) guaranteeing that
 * each sink connects to an outlet through the lowest-effort saddle pass, and
 * carves monotonic riverbeds along the MST paths using continuous trench
 * profiles.
 *
 * @param  z                   Input elevation array.
 * @param  riverbed_talus      Minimum talus (slope) along carved riverbeds.
 * @param  elevation_ratio     Balance factor between elevation level and slope
 *                             in Dijkstra cost.
 * @param  distance_exponent   Exponent applied to elevation differences in
 *                             Dijkstra cost.
 * @param  upward_penalization Penalty factor for uphill moves in Dijkstra
 *                             search.
 * @param  valley_affinity     Weight for valley/concavity affinity in cost.
 * @param  prefilter_ir        Radius of Gaussian/cpulse prefilter applied
 *                             before sink detection.
 * @param  minimum_depth       Minimum incision depth below initial terrain
 *                             elevation.
 * @param  carve_riverbed      Whether to apply riverbank carving and smoothing
 *                             along altered paths.
 * @param  merging_distance    Distance (in pixels) for blending modified flow
 *                             paths.
 * @param  radial_profile      Radial profile cross-section for trench carving.
 * @param  use_midpoint        Whether to use midpoint displacement pathfinding
 *                             instead of classical Dijkstra.
 * @param  offset_ratio        Midpoint displacement amplitude ratio.
 * @return                     Array with unbroken flow paths.
 */
Array flow_fixing_mst(
    const Array  &z,
    float         riverbed_talus = 0.f,
    float         elevation_ratio = 0.95f,
    float         distance_exponent = 2.f,
    float         upward_penalization = 0.1f,
    float         valley_affinity = 0.5f,
    int           prefilter_ir = 8,
    float         minimum_depth = 1e-4f,
    bool          carve_riverbed = true,
    float         merging_distance = 8.f,
    RadialProfile radial_profile = RadialProfile::RP_SMOOTHSTEP_UPPER,
    float         radial_profile_parameter = 2.f,
    const Array  *p_noise_r = nullptr,
    bool          use_midpoint = false,
    float         offset_ratio = 0.2f);

/**
 * @brief Computes river flow paths resolving depressions via Minimum Spanning
 * Tree (MST) on a triangular terrain mesh.
 *
 * Sinks are identified as local minima on the mesh (excluding boundary
 * vertices). Multi-source Dijkstra expansion computes saddle passes between
 * sinks and the boundary outlet, Kruskal's MST establishes optimal
 * connectivity, and directed paths are reconstructed with monotonic downstream
 * elevation profiles.
 *
 * @param  mesh                Input triangular terrain mesh.
 * @param  riverbed_talus      Minimum talus (slope) along resolved paths.
 * @param  elevation_ratio     Weight for absolute elevation in Dijkstra step
 *                             cost.
 * @param  distance_exponent   Exponent applied to upward elevation changes.
 * @param  upward_penalization Penalty factor for uphill moves.
 * @param  minimum_depth       Minimum incision depth below mesh vertex
 *                             elevations.
 * @return                     Vector of resolved flow paths (trenchable Path
 *                             objects).
 */
std::vector<Path> flow_fixing_mst_paths(const TerrainTriMesh &mesh,
                                        float riverbed_talus = 0.f,
                                        float elevation_ratio = 0.95f,
                                        float distance_exponent = 2.f,
                                        float upward_penalization = 0.1f,
                                        float minimum_depth = 1e-4f);

/**
 * @brief Computes river flow paths resolving depressions via Minimum Spanning
 * Tree (MST) on a triangular mesh generated from a heightmap.
 *
 * Generates a jittered triangular mesh from the heightmap, solves the MST flow
 * graph, and extracts a set of trenchable Path objects.
 *
 * @param  z                    Input elevation array.
 * @param  control_points_count Number of mesh control vertices sampled.
 * @param  seed                 Random seed for vertex distribution.
 * @param  riverbed_talus       Minimum talus (slope) along resolved paths.
 * @param  elevation_ratio      Weight for absolute elevation in Dijkstra step
 *                              cost.
 * @param  distance_exponent    Exponent applied to upward elevation changes.
 * @param  upward_penalization  Penalty factor for uphill moves.
 * @param  minimum_depth        Minimum incision depth below terrain elevation.
 * @return                      Vector of resolved flow paths (trenchable Path
 *                              objects).
 */
std::vector<Path> flow_fixing_mst_paths(const Array &z,
                                        size_t control_points_count = 2048,
                                        std::uint32_t seed = 0,
                                        float         riverbed_talus = 0.f,
                                        float         elevation_ratio = 0.95f,
                                        float         distance_exponent = 2.f,
                                        float upward_penalization = 0.1f,
                                        float minimum_depth = 1e-4f);

/**
 * @brief Resolves flow sinks on a heightmap by computing an MST on a triangular
 * mesh and carving the resulting river paths with trenching.
 *
 * @param  z                        Input elevation array.
 * @param  control_points_count     Number of mesh control vertices sampled.
 * @param  seed                     Random seed for vertex distribution.
 * @param  riverbed_talus           Minimum talus (slope) along carved
 *                                  riverbeds.
 * @param  elevation_ratio          Weight for absolute elevation in Dijkstra
 *                                  step cost.
 * @param  distance_exponent        Exponent applied to upward elevation
 *                                  changes.
 * @param  upward_penalization      Penalty factor for uphill moves.
 * @param  minimum_depth            Minimum incision depth below terrain
 *                                  elevation.
 * @param  merging_distance         Trench width in pixels.
 * @param  radial_profile           Radial profile cross-section for trench
 *                                  carving.
 * @param  radial_profile_parameter Parameter for radial profile shaping.
 * @param  p_noise_r                Optional noise array for radial trench
 *                                  perturbation.
 * @return                          Carved elevation array with unbroken flow
 *                                  paths.
 */
Array flow_fixing_mst_triangulated(
    const Array  &z,
    size_t        control_points_count = 2048,
    std::uint32_t seed = 0,
    float         riverbed_talus = 0.f,
    float         elevation_ratio = 0.95f,
    float         distance_exponent = 2.f,
    float         upward_penalization = 0.1f,
    float         minimum_depth = 1e-4f,
    float         merging_distance = 8.f,
    RadialProfile radial_profile = RadialProfile::RP_SMOOTHSTEP_UPPER,
    float         radial_profile_parameter = 2.f,
    const Array  *p_noise_r = nullptr);

/**
 * @brief Ensures every non-outlet cell has a strictly descending 8-neighbor
 * flow path to a domain boundary (or custom outlet mask).
 *
 * Uses a single-pass exact Priority-Flood with a monotone radix heap to build a
 * spanning forest rooted at the outlets, enforces strict monotonicity by
 * carving (`carve_ratio = 1`), filling (`carve_ratio = 0`), or blending both
 * solutions, and optionally widens carved channels with a strictly-increasing
 * bank relaxation that preserves the drainage guarantee.
 *
 * @param  z                 Input elevation array.
 * @param  riverbed_talus    Minimum slope enforced along flow-tree edges.
 * @param  carve_ratio       Blend between pure fill (`0.f`) and pure breach
 *                           carving (`1.f`).
 * @param  order_depressions Use a min-heap inside depressions instead of a FIFO
 *                           queue so internal paths follow low valley floors.
 * @param  carve_riverbed    Whether to widen carved channels with a monotonic
 *                           bank-relaxation pass.
 * @param  talus_riverbank   Target riverbank slope for channel widening.
 * @param  shoulder_height   Vertical height scale over which riverbank slope
 *                           tapers smoothly toward untouched terrain (`0.f` for
 *                           constant linear talus walls).
 * @param  p_noise_r         Optional noise array modulating riverbank slope.
 * @param  p_outlets         Optional binary outlet mask (row-major `nx * ny`,
 *                           x-fastest). When `nullptr`, all border cells act as
 *                           outlets.
 * @param  outlet_width      Maximum riverbed half-width in pixels at the
 *                           highest flow-accumulation outlet (`0.f` disables
 *                           downstream channel widening).
 * @param  width_exponent    Scaling exponent controlling how channel half-width
 *                           grows with flow accumulation.
 * @return                   Array with guaranteed unbroken flow paths.
 */
Array flow_fixing_priority_flood(const Array        &z,
                                 float               riverbed_talus = 1e-4f,
                                 float               carve_ratio = 1.f,
                                 bool                order_depressions = false,
                                 bool                carve_riverbed = false,
                                 float               talus_riverbank = 0.05f,
                                 float               shoulder_height = 0.02f,
                                 const Array        *p_noise_r = nullptr,
                                 const std::uint8_t *p_outlets = nullptr,
                                 float               outlet_width = 0.f,
                                 float               width_exponent = 0.5f);

} // namespace hmap
