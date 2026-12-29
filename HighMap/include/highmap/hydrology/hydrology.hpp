/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file hydrology.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Header file for hydrological modeling functions and utilities.
 *
 * This header file declares functions and utilities for hydrological modeling,
 * including tools for computing flow directions, flow accumulation, and
 * identifying flow sinks within heightmaps. It supports multiple flow direction
 * models and the D8 model for flow direction and accumulation calculations.
 *
 * Key functionalities include:
 * - Computation of flow directions and flow accumulations using various models.
 * - Identification of flow sinks in heightmaps.
 * - Support for multiple flow direction models with customizable flow-partition
 * exponents.
 *
 * @copyright Copyright (c) 2023 Otto Link
 */
#pragma once
#include <cstdint>
#include <functional>
#include <limits>

#include "highmap/array.hpp"
#include "highmap/colorize.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/hydrology/flow_graph.hpp"
#include "highmap/hydrology/snowpack_parameters.hpp"
#include "highmap/math/profiles.hpp"
#include "highmap/texture.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

class Graph;
class TerrainTriMesh;

/**
 * @brief Label drainage basins using a priority-flood algorithm.
 *
 * Starting from boundary cells, this function floods a 2D scalar field inward
 * using a height-ordered priority queue and assigns each cell to a basin. Each
 * boundary cell initializes a unique basin.
 *
 * Connectivity is 8-neighbor. Spill elevations between basins are detected but
 * not yet recorded.
 *
 * @param  z Input 2D elevation array.
 * @return   Array of basin identifiers with the same shape as @p z.
 *
 * **Example**
 * @include ex_basin_id.cpp
 *
 * **Result**
 * @image html ex_basin_id.png
 */
Array basin_id(const Array &z,
               bool         fast_approx = false,
               bool         remove_lakes = true);

/**
 * @brief Blends and carves smooth riverbanks around modified riverbed profiles.
 *
 * Compares an initial elevation terrain @p z with an updated/carved riverbed @p
 * z_river, identifies modified cells, expands riverbanks using talus slopes,
 * smooths the channel bottom, and blends the carved river with the original
 * terrain using distance-transform based exponential falloff and optional
 * domain warping.
 *
 * @param  z                     Original terrain elevation array.
 * @param  z_river               Carved riverbed elevation array (or stream
 *                               bottom).
 * @param  talus_riverbank       Talus slope angle/ratio for riverbank
 *                               expansion.
 * @param  smooth_river_bottom   Whether to apply Laplace smoothing along the
 *                               river bottom.
 * @param  merging_distance      Transition distance (in pixels) for blending
 *                               riverbanks into terrain.
 * @param  seed                  Random seed for riverbank noise.
 * @param  riverbank_noise_ratio Noise ratio for talus expansion roughness.
 * @param  p_noise_x             Optional noise array for domain warping in X.
 * @param  p_noise_y             Optional noise array for domain warping in Y.
 * @return                       Merged terrain array with smoothly carved river
 *                               channels.
 */
Array carve_riverbed(const Array  &z,
                     const Array  &z_river,
                     float         talus_riverbank = 0.01f,
                     bool          smooth_river_bottom = true,
                     float         merging_distance = 8.f,
                     std::uint32_t seed = 0,
                     float         riverbank_noise_ratio = 0.f,
                     const Array  *p_noise_x = nullptr,
                     const Array  *p_noise_y = nullptr);

/**
 * @brief Computes the number of drainage paths for each cell based on the D8
 * flow direction model.
 *
 * This function calculates the number of neighboring cells that have flow
 * directions pointing to the current cell according to the D8 model. The result
 * is an array where each cell contains the count of its incoming flow
 * directions.
 *
 * @param  d8 Input array representing the flow directions according to the D8
 *            model. Each cell value indicates the direction of flow according
 *            to the D8 convention.
 * @return    Array An array where each cell contains the number of incoming
 *            flow directions pointing to it.
 */
Array d8_compute_ndip(const Array &d8);

/**
 * @brief Identifies flow apex (source) cells using D8 flow routing.
 *
 * A flow apex is defined as a cell with zero inflow neighbors (no upstream
 * contributors) in the D8 flow graph. These cells correspond to drainage
 * sources, ridge heads, or local flow origins.
 *
 * @param z  Input elevation field.
 * @param is Output x-coordinates of flow apex cells.
 * @param js Output y-coordinates of flow apex cells.
 */
void find_flow_apex(const Array &z, std::vector<int> &is, std::vector<int> &js);

/**
 * @brief Identifies the indices of flow sinks within the heightmap.
 *
 * This function locates the cells in the heightmap that are flow sinks (cells
 * with no outflow) and returns their indices. Flow sinks are cells that do not
 * direct flow to any other cell.
 *
 * @param z  Input array representing the heightmap values.
 * @param is Output vector containing the row indices `i` of the flow sinks.
 * @param js Output vector containing the column indices `j` of the flow sinks.
 *
 * **Example**
 * @include ex_find_flow_sinks.cpp
 */
void find_flow_sinks(const Array      &z,
                     std::vector<int> &is,
                     std::vector<int> &js);

/**
 * @brief Find interior flow sinks in a height field.
 *
 * A sink is a cell whose 8 neighbors all have strictly higher elevation. Border
 * cells are excluded.
 *
 * @param  z Input elevation grid.
 * @return   List of sink cell coordinates (i, j).
 */
std::vector<glm::ivec2> find_flow_sinks(const Array &z);

/**
 * @brief Find flow sinks located on the domain border.
 *
 * A border cell is considered a sink if all its valid neighbors (within bounds)
 * have strictly higher elevation.
 *
 * @param  z Input elevation grid.
 * @return   List of border sink cell coordinates (i, j).
 */
std::vector<glm::ivec2> find_flow_sinks_border(const Array &z);

/**
 * @brief Compute water depth for a uniform flooding level.
 *
 * Subtracts terrain elevation from a reference water level and clamps negative
 * values to zero.
 *
 * @param  z    Input elevation array.
 * @param  zref Reference water level.
 * @return      Water depth array (0 where terrain is above zref).
 *
 * **Example**
 * @include ex_flooding_from_point.cpp
 *
 * **Result**
 * @image html ex_flooding_from_point.png
 */
Array flooding_uniform_level(const Array &z, float zref);

/**
 * @brief Compute flooding starting from the lowest boundary points.
 *
 * Finds the lowest elevation on the selected boundaries and simulates flooding
 * from those points up to a reference water level.
 *
 * @param  z          Input elevation array.
 * @param  zref       Reference water level.
 * @param  from_east  Include east boundary.
 * @param  from_west  Include west boundary.
 * @param  from_north Include north boundary.
 * @param  from_south Include south boundary.
 * @param  region     Tile region metadata.
 * @param  comm       Communicator for tiled / distributed execution.
 * @return            Water depth array.
 *
 * **Example**
 * @include ex_flooding_from_point.cpp
 *
 * **Result**
 * @image html ex_flooding_from_point.png
 */
Array flooding_from_boundaries(
    const Array   &z,
    float          zref,
    bool           from_east = true,
    bool           from_west = true,
    bool           from_north = true,
    bool           from_south = true,
    const UvTile  &region = UvTile::dummy(),
    ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Flood terrain starting from a single seed point.
 *
 * Fills areas below a reference level by propagating from the given cell until
 * higher ground is reached.
 *
 * @param  z         Input elevation array.
 * @param  i         Seed point X index.
 * @param  j         Seed point Y index.
 * @param  depth_min Water depth at the source point (if max, uses 0).
 * @return           Water depth array.
 *
 * **Example**
 * @include ex_flooding_from_point.cpp
 *
 * **Result**
 * @image html ex_flooding_from_point.png
 */
Array flooding_from_point(const Array &z,
                          int          i,
                          int          j,
                          float depth_min = std::numeric_limits<float>::max(),
                          const UvTile  &region = UvTile::dummy(),
                          ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Flood terrain starting from multiple seed points.
 *
 * Merges flooding results from each point below the reference level.
 *
 * @param  z         Input elevation array.
 * @param  i         List of X indices for seeds.
 * @param  j         List of Y indices for seeds.
 * @param  depth_min Water depth at the source point (if max, uses 0).
 * @param  region    Tile region metadata.
 * @param  comm      Communicator for tiled / distributed execution.
 * @return           Water depth array.
 *
 * **Example**
 * @include ex_flooding_from_point.cpp
 *
 * **Result**
 * @image html ex_flooding_from_point.png
 */
Array flooding_from_point(const Array            &z,
                          const std::vector<int> &i,
                          const std::vector<int> &j,
                          float depth_min = std::numeric_limits<float>::max(),
                          const UvTile  &region = UvTile::dummy(),
                          ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Estimate lake water depths on a terrain by filling depressions.
 *
 * This function identifies depressions in a terrain elevation model and
 * simulates the flooding of these areas to produce a lake system. It uses a
 * rough depression-filling algorithm to compute the water surface, then
 * subtracts the original elevations to obtain the water depth at each cell.
 *
 * @param  z                 Input 2D array representing terrain elevations
 *                           (height field).
 * @param  surface_threshold The minimum number of pixels a component must have
 *                           to be retained. Components smaller than this
 *                           threshold will be removed. The default value is 0
 *                           (no filtering).
 * @param  region            Tile region metadata (for tiled execution).
 * @param  comm              Communicator for multi-tile synchronization.
 *
 * @return                   A 2D array representing the water depth for each
 *                           cell. Values are zero where no lake is present and
 *                           positive where water accumulates in depressions.
 *
 * @see                      depression_filling
 *
 * **Example**
 * @include ex_flooding_lake_system.cpp
 *
 * **Result**
 * @image html ex_flooding_lake_system.png
 */
Array flooding_lake_system(const Array   &z,
                           float          surface_threshold = 0.f,
                           const UvTile  &region = UvTile::dummy(),
                           ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Computes the flow accumulation for each cell using the D8 flow
 * direction model.
 *
 * This function calculates the flow accumulation for each cell in the heightmap
 * based on the D8 flow direction model \cite Zhou2019. Flow accumulation
 * represents the total amount of flow that accumulates at each cell from
 * upstream cells.
 *
 * @param  z Input array representing the heightmap values.
 * @return   Array An array where each cell contains the computed flow
 *           accumulation.
 *
 * **Example**
 * @include ex_flow_accumulation_d8.cpp
 *
 * **Result**
 * @image html ex_flow_accumulation_d80.png
 * @image html ex_flow_accumulation_d81.png
 *
 * @see      flow_direction_d8
 */
Array flow_accumulation_d8(const Array &z);

/**
 * @brief Computes flow accumulation using a stochastic (Monte-Carlo) transport
 * estimator.
 *
 * Particles are spawned uniformly, advected along the downhill gradient field
 * with exact voxel traversal, attenuated by an optional decay term, and deposit
 * flux into every cell they exit. A final analytic normalization yields the
 * steady-state flux, including for cells no particle visited. Compared to
 * flow_accumulation_d8, the result is smooth and free of axis-aligned
 * artifacts.
 *
 * Port of the reference implementation of "Stochastic Geomorphological
 * Transport for Terrain Erosion Simulation" (N. McDonald, G. Cordonnier),
 * https://github.com/erosiv/geotransport (MIT).
 *
 * Results are reproducible up to floating-point summation order (deposits
 * accumulate via unordered atomic adds).
 *
 * @param  z         Input array representing the heightmap values.
 * @param  n_samples Number of Monte-Carlo samples (particles).
 * @param  seed      Random seed number (deterministic for fixed inputs).
 * @param  p_source  Optional per-cell source term (default: uniform 1).
 * @param  p_decay   Optional per-cell decay rate (default: 0, pure
 *                   accumulation).
 * @return           Array Per-cell steady-state flux.
 *
 * **Example**
 * @include ex_flow_accumulation_stochastic.cpp
 *
 * **Result**
 * @image html ex_flow_accumulation_stochastic0.png
 * @image html ex_flow_accumulation_stochastic1.png
 * @image html ex_flow_accumulation_stochastic2.png
 *
 * @see              flow_accumulation_d8
 */
Array flow_accumulation_stochastic(const Array  &z,
                                   int           n_samples = 1 << 19,
                                   std::uint32_t seed = 0,
                                   const Array  *p_source = nullptr,
                                   const Array  *p_decay = nullptr);

/**
 * @brief Computes the flow accumulation for each cell using the Multiple Flow
 * Direction (MFD) model.
 *
 * This function calculates the flow accumulation for each cell based on the MFD
 * model \cite Qin2007. Flow accumulation represents the total amount of flow
 * that accumulates at each cell from upstream cells. The flow-partition
 * exponent is locally defined using a reference talus value, where smaller
 * values of `talus_ref` will lead to narrower flow streams. The maximum talus
 * value of the heightmap can be used as a reference.
 *
 * @param  z          Input array representing the heightmap values.
 * @param  talus_ref  Reference talus used to locally define the flow-partition
 *                    exponent. Small values will result in thinner flow
 *                    streams.
 * @param  iterations Maximum number of boundary exchange iterations across
 *                    tiles (0 defaults to auto: grid diameter).
 * @param  region     UvTile descriptor for tiled domain positioning.
 * @param  comm       Communicator for multi-tile synchronization.
 * @return            Array An array where each cell contains the computed flow
 *                    accumulation.
 *
 * **Example**
 * @include ex_flow_accumulation_dinf.cpp
 *
 * **Result**
 * @image html ex_flow_accumulation_dinf0.png
 * @image html ex_flow_accumulation_dinf1.png
 * @image html ex_flow_accumulation_dinf2.png
 *
 * @see               flow_direction_dinf, flow_accumulation_d8
 */
Array flow_accumulation_dinf(const Array   &z,
                             float          talus_ref = 0.1f,
                             int            iterations = 0,
                             const UvTile  &region = {},
                             ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Computes averaged D-infinity flow accumulation with terrain
 * perturbations.
 *
 * This function estimates flow accumulation using the D∞ (D-infinity) method by
 * perturbing the input elevation map multiple times with Perlin noise. For each
 * sample, a noise field is added to the terrain, the flow accumulation is
 * computed, and results are accumulated and averaged.
 *
 * The perturbation introduces stochastic variability, which can help reduce
 * numerical artifacts and improve robustness in flat or ambiguous flow regions.
 *
 * @param  z          Input elevation array.
 * @param  talus_ref  Reference talus angle (or slope threshold) used by the D∞
 *                    algorithm.
 * @param  nsamples   Number of noise-perturbed samples to average.
 * @param  kw         Noise frequency scaling factor.
 * @param  seed       Base random seed (incremented for each sample).
 * @param  amp        Amplitude of the noise perturbation.
 * @param  bbox       Bounding box used for noise generation.
 * @param  iterations Maximum number of boundary exchange iterations across
 *                    tiles (0 defaults to auto).
 * @param  region     UvTile descriptor for tiled domain positioning.
 * @param  comm       Communicator for multi-tile synchronization.
 *
 * @return            Averaged flow accumulation array.
 *
 * **Example**
 * @include ex_flow_accumulation_dinf.cpp
 *
 * **Result**
 * @image html ex_flow_accumulation_dinf0.png
 * @image html ex_flow_accumulation_dinf1.png
 * @image html ex_flow_accumulation_dinf2.png
 */

Array flow_accumulation_dinf_perturbed(
    const Array   &z,
    float          talus_ref,
    int            nsamples,
    glm::vec2      kw,
    std::uint32_t  seed,
    float          amp,
    const Array   *p_perturb_scaling = nullptr,
    const UvRect  &uv_rect = UvRect::unit(),
    int            iterations = 0,
    const UvTile  &region = {},
    ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Computes the flow direction from each cell to its downslope neighbor
 * using the D8 model.
 *
 * This function calculates the direction of flow for each cell in the heightmap
 * using the D8 flow direction model @cite Greenlee1987. The D8 model defines
 * eight possible flow directions as follows:
 * @verbatim 5 6 7 4 . 0 3 2 1
 * @endverbatim
 *
 * @param  z Input array representing the heightmap values.
 * @return   Array An array where each cell contains the flow direction
 *           according to the D8 nomenclature.
 *
 * @see      flow_accumulation_d8
 */
Array flow_direction_d8(const Array &z);

/**
 * @brief Computes the flow direction and weights for each direction using the
 * Multiple Flow Direction (MFD) model.
 *
 * This function calculates the flow direction for each cell and provides the
 * weight for each possible flow direction using the MFD model \cite Qin2007.
 * The flow-partition exponent is determined using a reference talus value.
 * Smaller values of `talus_ref` will lead to thinner flow streams. The maximum
 * talus value of the heightmap can be used as a reference.
 *
 * @param  z         Input array representing the heightmap values.
 * @param  talus_ref Reference talus used to locally define the flow-partition
 *                   exponent. Smaller values will result in thinner flow
 *                   streams.
 * @return           std::vector<Array> A vector of arrays, each containing the
 *                   weights for flow directions at every cell.
 */
std::vector<Array> flow_direction_dinf(const Array &z, float talus_ref);

std::vector<float> flow_direction_dinf_flat(const Array &z, float talus_ref);

/**
 * @brief Computes the flow direction using the Multiple Flow Direction (MFD)
 * model.
 */
Array flow_direction_dinf_angle(const Array &z, float talus_ref);

Array flow_fixing(const Array &z,
                  float        riverbed_talus = 0.f,
                  int          iterations = 5,
                  int          prefilter_ir = 8,
                  bool         carve_riverbed = true,
                  float        merging_distance = 8.f, // pixels
                  const Array *p_noise_r = nullptr);

/**
 * @brief Fixes flow paths and unwanted upslopes using a cell-based drainage
 * basin tree network and elevation updates.
 *
 * This function constructs a stream tree network on the heightmap, resolves
 * internal depressions/lakes towards boundary outlets, and iteratively adjusts
 * terrain elevations along upstream-downstream paths to guarantee unbroken flow
 * while preserving realistic terrain slope gradients.
 *
 * @param  z                Input elevation array.
 * @param  iterations       Number of iterative tree-building and elevation
 *                          update passes.
 * @param  min_slope        Minimum allowed downslope gradient along flow paths.
 * @param  max_slope        Maximum allowed slope gradient.
 * @param  uplift_rate      Rate of elevation adjustment / uplift per unit
 *                          response time.
 * @param  m_exp            Drainage area exponent for response time
 *                          calculations.
 * @param  seed             Random seed for stochastic receiver variations.
 * @param  noise_strength   Strength of random perturbation during receiver
 *                          computation.
 * @param  carve_riverbed   Whether to apply riverbank carving and smoothing
 *                          along altered paths.
 * @param  talus_riverbank  Talus value used when expanding and carving the
 *                          riverbed.
 * @param  merging_distance Distance (in pixels) for blending modified flow
 *                          paths.
 * @param  p_noise_x        Optional noise array for riverbank domain warping in
 *                          X.
 * @param  p_noise_y        Optional noise array for riverbank domain warping in
 *                          Y.
 * @return                  Array with unbroken flow paths.
 */
Array flow_fixing_drainage_basin(const Array  &z,
                                 bool          fast_approx = false,
                                 float         riverbed_talus = 1e-4f,
                                 int           iterations = 3,
                                 bool          carve_riverbed = false,
                                 float         talus_riverbank = 0.01f,
                                 float         merging_distance = 8.f,
                                 std::uint32_t seed = 0,
                                 float         noise_strength = 0.f,
                                 const Array  *p_noise_x = nullptr,
                                 const Array  *p_noise_y = nullptr);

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
 *                           farthest downstream outlet (`0.f` disables
 *                           downstream channel widening).
 * @param  width_exponent    Scaling exponent controlling how channel half-width
 *                           grows with distance from headwater sources.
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

/**
 * @brief Computes the optimal flow path from a starting point to the boundary
 * of a given elevation array.
 *
 * This function finds the flow path on a grid represented by the input array
 * `z`, starting from the given point `ij_start`. It identifies the best path to
 * the boundary, minimizing upward elevation penalties while accounting for
 * distance and elevation factors.
 *
 * @param  z                        The input 2D array representing elevation
 *                                  values.
 * @param  ij_start                 The starting point as a 2D vector of indices
 *                                  (i, j) within the array.
 * @param  elevation_ratio          Weight for elevation difference in the cost
 *                                  function (default: 0.5).
 * @param  distance_exponent        Exponent for the distance term in the cost
 *                                  function (default: 2.0).
 * @param  upward_penalization      Penalty factor for upward elevation changes
 *                                  (default: 100.0).
 * @param  existing_streams         Existing flow streams to favor merging with
 *                                  (default: {}).
 * @param  valley_radius            Radius around existing stream cells to apply
 *                                  depression (default: 2).
 * @param  valley_factor            Attenuation factor per distance unit in
 *                                  valley depression (default: 0.35).
 * @param  truncate_at_intersection Truncate path at first intersection with an
 *                                  existing stream (default: false).
 * @return                          A Path object representing the optimal flow
 *                                  path with normalized x and y coordinates and
 *                                  corresponding elevations.
 *
 * The output path consists of:
 * - Normalized x-coordinates along the path.
 * - Normalized y-coordinates along the path.
 * - Elevation values corresponding to each point on the path.
 *
 * **Example**
 * @include ex_flow_stream.cpp
 *
 * **Result**
 * @image html ex_flow_stream.png
 */
Path flow_stream(const Array             &z,
                 const glm::ivec2         ij_start,
                 const float              elevation_ratio = 0.5f,
                 const float              distance_exponent = 2.f,
                 const float              upward_penalization = 100.f,
                 const std::vector<Path> &existing_streams = {},
                 const int                valley_radius = 2,
                 const float              valley_factor = 0.35f,
                 const bool               truncate_at_intersection = false);

/**
 * @brief Computes the optimal flow path from a starting vertex to the boundary
 * of a terrain triangular mesh.
 *
 * @param  mesh                     Input triangular terrain mesh.
 * @param  start_vertex_index       Index of the starting vertex.
 * @param  elevation_ratio          Weight for elevation difference in the cost
 *                                  function (default: 0.5).
 * @param  distance_exponent        Exponent for the distance/elevation term
 *                                  (default: 2.0).
 * @param  upward_penalization      Penalty factor for upward elevation changes
 *                                  (default: 100.0).
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain (default: false).
 * @param  existing_streams         Existing flow streams to favor merging with
 *                                  (default: {}).
 * @param  valley_radius            Radius around existing stream cells to apply
 *                                  attraction (default: 0.02).
 * @param  valley_factor            Attenuation factor per distance unit in
 *                                  valley attraction (default: 0.35).
 * @param  truncate_at_intersection Truncate path at first intersection with an
 *                                  existing stream (default: false).
 * @return                          A Path object representing the optimal flow
 *                                  path.
 */
Path flow_stream(const TerrainTriMesh    &mesh,
                 size_t                   start_vertex_index,
                 float                    elevation_ratio = 0.5f,
                 float                    distance_exponent = 2.f,
                 float                    upward_penalization = 100.f,
                 bool                     favor_domain_center = false,
                 const std::vector<Path> &existing_streams = {},
                 float                    valley_radius = 0.02f,
                 float                    valley_factor = 0.35f,
                 bool                     truncate_at_intersection = false);

/**
 * @brief Computes the optimal flow path from starting 2D coordinates to the
 * boundary of a terrain triangular mesh.
 *
 * @param  mesh                     Input triangular terrain mesh.
 * @param  xy_start                 Starting coordinates (x, y) in [0, 1].
 * @param  elevation_ratio          Weight for elevation difference in the cost
 *                                  function (default: 0.5).
 * @param  distance_exponent        Exponent for the distance/elevation term
 *                                  (default: 2.0).
 * @param  upward_penalization      Penalty factor for upward elevation changes
 *                                  (default: 100.0).
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain (default: false).
 * @param  existing_streams         Existing flow streams to favor merging with
 *                                  (default: {}).
 * @param  valley_radius            Radius around existing stream cells to apply
 *                                  attraction (default: 0.02).
 * @param  valley_factor            Attenuation factor per distance unit in
 *                                  valley attraction (default: 0.35).
 * @param  truncate_at_intersection Truncate path at first intersection with an
 *                                  existing stream (default: false).
 * @return                          A Path object representing the optimal flow
 *                                  path.
 */
Path flow_stream(const TerrainTriMesh    &mesh,
                 glm::vec2                xy_start,
                 float                    elevation_ratio = 0.5f,
                 float                    distance_exponent = 2.f,
                 float                    upward_penalization = 100.f,
                 bool                     favor_domain_center = false,
                 const std::vector<Path> &existing_streams = {},
                 float                    valley_radius = 0.02f,
                 float                    valley_factor = 0.35f,
                 bool                     truncate_at_intersection = false);

/**
 * @brief Computes the flow paths of a list of sources on a terrain triangular
 * mesh, one source after the other.
 *
 * Same result as calling flow_stream() for each source with the streams found
 * so far as `existing_streams` (when `favor_stream_merging` is set). Streams
 * with less than two points are discarded.
 *
 * @param  mesh                     Input triangular terrain mesh.
 * @param  xy_starts                Starting coordinates (x, y) in [0, 1].
 * @param  elevation_ratio          Weight for elevation difference in the cost
 *                                  function (default: 0.5).
 * @param  distance_exponent        Exponent for the distance/elevation term
 *                                  (default: 2.0).
 * @param  upward_penalization      Penalty factor for upward elevation changes
 *                                  (default: 100.0).
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain (default: false).
 * @param  favor_stream_merging     Attract each stream to the streams of the
 *                                  previous sources (default: true).
 * @param  valley_radius            Radius around existing stream cells to apply
 *                                  attraction (default: 0.02).
 * @param  valley_factor            Attenuation factor per distance unit in
 *                                  valley attraction (default: 0.35).
 * @param  truncate_at_intersection Truncate path at first intersection with an
 *                                  existing stream (default: false).
 * @return                          The flow paths, in the order of the sources.
 */
std::vector<Path> flow_streams(const TerrainTriMesh         &mesh,
                               const std::vector<glm::vec2> &xy_starts,
                               float elevation_ratio = 0.5f,
                               float distance_exponent = 2.f,
                               float upward_penalization = 100.f,
                               bool  favor_domain_center = false,
                               bool  favor_stream_merging = true,
                               float valley_radius = 0.02f,
                               float valley_factor = 0.35f,
                               bool  truncate_at_intersection = false);

/**
 * @brief Generates a 2D array representing a riverbed based on a specified
 * path.
 *
 * This function calculates a scalar depth field (`dz`) for a riverbed shape
 * using a path, which can optionally be smoothed with Bezier curves. It
 * supports noise perturbation and post-filtering to adjust the riverbed's
 * features.
 *
 * @param  path                 The input path defining the riverbed's
 *                              trajectory.
 * @param  shape                The dimensions of the output array (width,
 *                              height).
 * @param  bbox                 The bounding box for the output grid in world
 *                              coordinates.
 * @param  bezier_smoothing     Flag to enable or disable Bezier smoothing of
 *                              the path.
 * @param  depth_start          The depth at the start of the riverbed.
 * @param  depth_end            The depth at the end of the riverbed.
 * @param  slope_start          The slope multiplier at the start of the
 *                              riverbed.
 * @param  slope_end            The slope multiplier at the end of the riverbed.
 * @param  shape_exponent_start The shape exponent at the start of the riverbed.
 * @param  shape_exponent_end   The shape exponent at the end of the riverbed.
 * @param  k_smoothing          The smoothing factor for the riverbed shape
 *                              adjustments.
 * @param  post_filter_ir       The radius of the post-filtering operation for
 *                              smoothing the output.
 * @param  p_noise_x            Optional pointer to a noise array for perturbing
 *                              the x-coordinates.
 * @param  p_noise_y            Optional pointer to a noise array for perturbing
 *                              the y-coordinates.
 * @param  p_noise_r            Optional pointer to a noise array for perturbing
 *                              the radial function.
 * @return                      A 2D array representing the calculated riverbed
 *                              depth field.
 *
 * @note The function requires the path to have at least two points. If the path
 * has fewer points, an empty array is returned with the given shape.
 *
 * **Example**
 * @include ex_generate_riverbed.cpp
 *
 * **Result**
 * @image html ex_generate_riverbed.png
 */
Array generate_riverbed(const Path   &path,
                        glm::ivec2    shape,
                        const UvRect &uv_rect = UvRect::unit(),
                        bool          bezier_smoothing = false,
                        float         depth_start = 0.01f,
                        float         depth_end = 1.f,
                        float         slope_start = 64.f,
                        float         slope_end = 32.f,
                        float         shape_exponent_start = 1.f,
                        float         shape_exponent_end = 10.f,
                        float         k_smoothing = 0.5f,
                        int           post_filter_ir = 0,
                        Array        *p_noise_x = nullptr,
                        Array        *p_noise_y = nullptr,
                        Array        *p_noise_r = nullptr);

/**
 * @brief Convert a collection of hydrology flow paths into a connected Graph.
 *
 * Path points within `snap_tolerance` Euclidean distance are welded into shared
 * nodes, connecting tributaries and main river channels while preserving only
 * the active river network (avoiding dense background meshes).
 *
 * @param  paths          Vector of flow paths.
 * @param  snap_tolerance Spatial distance tolerance for snapping vertices.
 * @return                Connected Graph containing only the river network.
 */
Graph hydrology_paths_to_graph(const std::vector<Path> &paths,
                               float                    snap_tolerance = 1e-4f);

/**
 * @brief Merge two water depth fields.
 *
 * Computes the maximum (or smoothed maximum) of two depth arrays.
 *
 * @param  depth1   First water depth array.
 * @param  depth2   Second water depth array.
 * @param  k_smooth Smoothing parameter (0 = sharp max).
 * @return          Combined water depth array.
 */
Array merge_water_depths(const Array &depth1,
                         const Array &depth2,
                         float        k_smooth = 0.f);

/**
 * @brief Generate a spatial snow melting map from terrain features.
 *
 * Computes a melting factor in [0,1] from elevation, slope, and sun exposure.
 * Low elevations, steep slopes, and sun-facing orientations increase melting.
 *
 * @param  z                    Input terrain elevation.
 * @param  melt_start_elevation Elevation where melting starts (no melt below).
 * @param  melt_end_elevation   Elevation where melting reaches full effect.
 * @param  elevation_exp        Exponent controlling elevation melt falloff.
 * @param  sun_azimuth          Sun azimuth angle in degrees.
 * @param  sun_zenith           Sun zenith angle in degrees.
 * @param  aspect_strength      Weight of sun exposure contribution.
 * @param  slope_exp            Exponent controlling slope sensitivity.
 * @param  slope_strength       Weight of slope contribution.
 *
 * @return                      Melting map with values in [0,1], where higher
 *                              values indicate stronger melting.
 *
 * **Example**
 * @include ex_snow_simulation.cpp
 *
 * **Result**
 * @image html ex_snow_simulation.png
 */
Array snow_melting_map(const Array &z,
                       float        melt_start_elevation = 0.f,
                       float        melt_end_elevation = 0.5f,
                       float        elevation_strength = 1.f,
                       float        elevation_exp = 1.f,
                       float        sun_azimuth = 0.f,
                       float        sun_zenith = 60.f,
                       float        aspect_strength = 0.f,
                       float        slope_exp = 1.f,
                       float        slope_strength = 0.f);

/**
 * @brief Compute the snowpack resting on a terrain.
 *
 * Snowfall, wind drift, avalanches, settling and melt are solved from a coarse
 * grid up to the resolution of the input, each level starting from the solution
 * of the coarser one. The long range transport is thus paid on small grids and
 * the whole solve costs a few tens of sweeps over the input: about two seconds
 * for a 4096 x 4096 heightmap on a desktop processor.
 *
 * The result shows what a snow simulation is expected to show: bowls, gullies
 * and the foot of steep slopes collect deep snow, cliffs keep next to none,
 * windward slopes and crests are scoured while the lee side is loaded, the snow
 * surface buries the relief smaller than the snow is deep, and below the
 * snowline the regular cover is gone while the deep deposits remain.
 *
 * The results are consistent across resolutions: the same terrain computed at
 * 1024 and at 4096 carries the same snow, the finer one with more detail.
 *
 * @param  z              Terrain elevation.
 * @param  params         Solver parameters.
 * @param  p_depth_map    Optional snowfall multiplier.
 * @param  p_melting_map  Optional melt factor in [0, 1] (1 clears everything),
 *                        replacing the altitude and sun based melt.
 * @param  p_coverage     Optional ground cover in [0, 1], patchy where thin.
 * @param  p_wind         Optional depth moved by the wind, deposit positive.
 * @param  p_avalanche    Optional depth moved by gravity, deposit positive.
 * @param  p_melt         Optional depth removed by melt.
 * @param  p_repose_slope Optional repose slope used, rise over run.
 * @return                Snow depth, in the unit of the elevation.
 *
 * **Example**
 * @include ex_snowpack.cpp
 *
 * **Result**
 * @image html ex_snowpack.png
 */
Array snowpack(const Array          &z,
               const SnowpackParams &params = {},
               const Array          *p_depth_map = nullptr,
               const Array          *p_melting_map = nullptr,
               Array                *p_coverage = nullptr,
               Array                *p_wind = nullptr,
               Array                *p_avalanche = nullptr,
               Array                *p_melt = nullptr,
               float                *p_repose_slope = nullptr);

/**
 * @brief Compute water depth over a masked terrain using harmonic
 * interpolation.
 *
 * This function estimates the water depth above a terrain surface by solving a
 * Laplace equation on the domain defined by @p mask. The solution is obtained
 * using the harmonic interpolation method with Successive Over-Relaxation
 * (SOR). The resulting water depth is given by the difference between the
 * interpolated surface and the original terrain elevation.
 *
 * @param  z              Input 2D array representing the terrain elevations
 *                        (height field).
 * @param  mask           Mask array of the same shape as @p z. Values greater
 *                        than @p mask_threshold define regions where water can
 *                        accumulate, while lower values represent boundaries or
 *                        fixed terrain.
 * @param  mask_threshold Threshold used to convert @p mask into a binary field
 *                        (0 or 1) for identifying water/terrain boundaries.
 * @param  iterations_max Maximum number of SOR iterations used in the harmonic
 *                        interpolation.
 * @param  tolerance      Convergence criterion: the algorithm stops if the
 *                        maximum absolute update between iterations is less
 *                        than this value.
 *
 * @return                A 2D array containing the computed water depth at each
 *                        grid cell. Depth values are non-negative where water
 *                        is present and zero where the mask indicates no water.
 *
 * @see                   harmonic_interpolation
 *
 * **Example**
 * @include ex_water_depth_from_mask.cpp
 *
 * **Result**
 * @image html ex_water_depth_from_mask.png
 */
Array water_depth_from_mask(const Array &z,
                            const Array &mask,
                            float        mask_threshold = 0.f,
                            int          iterations_max = 10000,
                            float        tolerance = 1e-2f);

/**
 * @brief Apply a drying factor to a water depth field.
 *
 * This function reduces the water depth values in-place by multiplying them by
 * a given @p dry_out_ratio. If a mask is provided, the drying is applied only
 * where the mask is non-zero, allowing selective drying of specific regions.
 *
 * @param water_depth   Reference to the 2D array containing water depth values.
 *                      The array is modified in-place.
 * @param dry_out_ratio Multiplicative factor (typically between 0 and 1) used
 *                      to scale down the water depth. A value of 1 leaves the
 *                      depth unchanged, while 0 removes all water.
 * @param p_mask        Optional pointer to a mask array of the same shape as @p
 *                      water_depth. Drying is applied only where the mask has
 *                      non-zero values. If `nullptr`, the factor is applied
 *                      uniformly to all cells.
 * @param depth_max     Maximum water depth, computed automatically by default.
 *
 * **Example**
 * @include ex_water_depth_dry_out.cpp
 *
 * **Result**
 * @image html ex_water_depth_dry_out.png
 */
void water_depth_dry_out(Array       &water_depth,
                         float        dry_out_ratio = 0.5f,
                         const Array *p_mask = nullptr,
                         float depth_max = std::numeric_limits<float>::max());

/**
 * @brief Simulates a local increase in water depth without global reflooding.
 *
 * This function propagates an additional water depth over a terrain elevation
 * map (`z`), starting only from cells that already contain water in the input
 * `water_depth` array. The propagation is restricted to neighboring cells of
 * higher elevation (8-connectivity), preventing the formation of entirely new
 * flooded basins disconnected from the original water region.
 *
 * Unlike water_depth_increase_with_flooding(), this function does not perform a
 * full flooding simulation of the domain. It is primarily intended for
 * expanding or softening an existing water mask slightly beyond the current
 * shoreline.
 *
 * @param  water_depth      Input array representing the initial water depth.
 * @param  z                Elevation array corresponding to the same grid as
 *                          `water_depth`.
 * @param  additional_depth Additional water depth to propagate from the
 *                          existing water region.
 * @return                  An Array containing the updated water depth after
 *                          local propagation.
 *
 * @note Water spreads only upward toward neighboring cells with higher
 * elevation. Existing disconnected dry basins are not flooded.
 *
 * @note This function is useful for generating extended shoreline masks,
 * erosion influence regions, or visually expanding water boundaries without
 * performing a physically complete flooding simulation.
 *
 * **Example**
 * @include ex_water_depth_increase.cpp
 *
 * **Result**
 * @image html ex_water_depth_increase.png
 */
Array water_depth_increase(const Array &water_depth,
                           const Array &z,
                           float        additional_depth);

/**
 * @brief Simulates a physical rise in water level with full domain flooding.
 *
 * This function increases the water level by `additional_depth` and recomputes
 * flooding over the terrain elevation map (`z`). Unlike water_depth_increase(),
 * the propagation is not restricted to the vicinity of the original water
 * region: water may spread through connected terrain and flood previously dry
 * areas if they become reachable under the new water level.
 *
 * The simulation behaves more like a physical flooding process where rising
 * water can overflow barriers, connect basins, and eventually inundate large
 * portions of the domain depending on terrain topology.
 *
 * @param  water_depth      Input array representing the initial water depth.
 * @param  z                Elevation array corresponding to the same grid as
 *                          `water_depth`.
 * @param  additional_depth Additional water depth used to raise the global
 *                          water level.
 * @return                  An Array containing the updated flooded state after
 *                          recomputing water propagation.
 *
 * @note Flood propagation may extend far beyond the original water mask and can
 * potentially inundate the entire connected terrain domain.
 *
 * @note This function is more physically plausible than water_depth_increase(),
 * and is suitable for terrain flooding simulations, overflow analysis, or
 * hydrological studies.
 *
 * **Example**
 * @include ex_water_depth_increase.cpp
 *
 * **Result**
 * @image html ex_water_depth_increase.png
 */
Array water_depth_increase_with_flooding(const Array &water_depth,
                                         const Array &z,
                                         float        additional_depth);

/**
 * @brief Compute the curvature of the water interface from a signed distance
 * field.
 *
 * The interface curvature is evaluated from the level set built from the water
 * depth mask. Optionally, curvature values can be extended away from the
 * interface using closest-point propagation.
 *
 * @param  water_depth                  Water depth field.
 * @param  prefilter_ir                 Prefilter radius used for curvature
 *                                      evaluation.
 * @param  extend_values_from_interface Extend interface curvature values to the
 *                                      full domain using closest boundary
 *                                      points.
 * @return                              Curvature field.
 *
 * **Example**
 * @include ex_water_frontier_curvature.cpp
 *
 * **Result**
 * @image html ex_water_frontier_curvature.png
 */
Array water_frontier_curvature(const Array &water_depth,
                               int          prefilter_ir,
                               bool extend_values_from_interface = false);

/**
 * @brief Generates a binary mask representing water presence.
 *
 * This version of the function converts the given water depth array into a
 * binary mask where non-zero values indicate the presence of water.
 *
 * @param  water_depth Input array representing water depth values.
 * @return             A binary Array where each cell is 1 if water is present,
 *                     0 otherwise.
 *
 * **Example**
 * @include ex_water_mask.cpp
 *
 * **Result**
 * @image html ex_water_mask.png
 */
Array water_mask(const Array &water_depth);

/**
 * @brief Computes a gradient-based water mask using an extended water depth
 * model.
 *
 * This function computes a smooth mask indicating regions that would be newly
 * flooded when the water depth is artificially increased by a specified
 * additional amount. It uses `water_depth_increase()` to simulate the spread of
 * water over the terrain.
 *
 * @param  water_depth      Input array representing the current water depth.
 * @param  z                Elevation array corresponding to the same grid as
 *                          `water_depth`.
 * @param  additional_depth The amount of additional water depth to simulate.
 * @return                  An Array representing the normalized water extension
 *                          mask, where values range from 0 to 1.
 *
 * **Example**
 * @include ex_water_mask.cpp
 *
 * **Result**
 * @image html ex_water_mask.png
 */
Array water_mask(const Array &water_depth,
                 const Array &z,
                 float        additional_depth);

} // namespace hmap

namespace hmap::gpu
{

/**
 * @brief Computes the omnidirectional coastal fetch for each cell.
 *
 * Casts @p ndirections evenly-spaced rays from each cell and averages the
 * distance to the first land obstacle (or domain boundary) across all
 * directions. High values indicate open, wave-exposed coastline;
 * low values indicate sheltered or enclosed areas such as harbors.
 *
 * @param  z              Input elevation array.
 * @param  ndirections    Number of ray directions (uniformly distributed over
 *                        2π). Higher values improve accuracy at the cost of
 *                        performance.
 * @param  p_compute_mask Optional boolean mask; fetch is only evaluated where
 *                        the mask is true. Pass nullptr to process the entire
 *                        domain.
 * @return                Array of mean fetch values (in grid cells).
 *
 * **Example**
 * @include ex_coastal_fetch.cpp
 *
 * **Result**
 * @image html ex_coastal_fetch.png
 */
Array coastal_fetch(const Array &z,
                    int          ndirections,
                    const Array *p_compute_mask = nullptr);

/**
 * @brief Computes directional coastal fetch weighted by alignment with a
 * prevailing wind or wave direction.
 *
 * Each ray's fetch contribution is weighted by
 * @f$ \max(0,\, \cos(\theta - \alpha))^e @f$, where @f$\theta@f$ is the ray
 * azimuth, @f$\alpha@f$ is @p angle, and
 * @f$e@f$ is @p directional_exp. Rays in the back hemisphere are discarded.
 * Increasing @p directional_exp narrows the effective lobe around the
 * prevailing direction.
 *
 * @param  z               Input elevation array.
 * @param  angle           Prevailing direction (radians, trigonometric
 *                         convention: 0 = East, π/2 = North).
 * @param  directional_exp Exponent applied to the cosine weight. Use 1 for a
 *                         full cosine lobe, 2 to approximate wind-energy
 *                         weighting, or higher values for a narrower
 *                         directional response.
 * @param  ndirections     Number of ray directions sampled over 2π.
 * @param  p_compute_mask  Optional boolean mask. Pass nullptr to process the
 *                         entire domain.
 * @return                 Array of directionally-weighted fetch values (in grid
 *                         cells).
 *
 * **Example**
 * @include ex_coastal_fetch.cpp
 *
 * **Result**
 * @image html ex_coastal_fetch.png
 */
Array coastal_fetch_directional(const Array &z,
                                float        angle,
                                float        directional_exp,
                                int          ndirections,
                                const Array *p_compute_mask = nullptr);

/**
 * @brief Approximates flow accumulation from a 2D velocity field.
 *
 * Advects a scalar accumulation field using an Eulerian transport scheme driven
 * by the velocity components (u, v). Repeated iterations approximate upstream
 * contributing area and highlight flow convergence (thalwegs).
 *
 * @param  u          X-component of the flow velocity field.
 * @param  v          Y-component of the flow velocity field.
 * @param  iterations Number of transport iterations to perform.
 *
 * @return            Flow accumulation field.
 */
Array flow_accumulation_from_velocity_field(const Array &u,
                                            const Array &v,
                                            int          iterations);

/**
 * @brief GPU (OpenCL) variant of hmap::flow_accumulation_stochastic — see the
 * CPU declaration for the algorithm description and parameters.
 */
Array flow_accumulation_stochastic(const Array  &z,
                                   int           n_samples = 1 << 19,
                                   std::uint32_t seed = 0,
                                   const Array  *p_source = nullptr,
                                   const Array  *p_decay = nullptr);

/*! @brief See hmap::flow_direction_d8 */
Array flow_direction_d8(const Array &z);

/**
 * @brief GPU hydraulic flow simulation using a virtual-pipes model; simulates
 * shallow-water transport over a height field using iterative flux computation
 * and water transport passes, with optional flux diffusion and post-simulation
 * dry-out. The whole iteration loop runs on the device: the terrain is uploaded
 * once, depth and fluxes ping-pong between device images, and only the final
 * depth (and velocity, if requested) are read back.
 * @param  z                       Terrain height field.
 * @param  water_height            Global water scaling factor.
 * @param  depth_map               Initial relative water distribution.
 * @param  iterations              Number of simulation steps.
 * @param  dt                      Time step size.
 * @param  flux_diffusion          Enables flux smoothing.
 * @param  flux_diffusion_strength Strength of flux diffusion.
 * @param  dry_out_ratio           Ratio for removing thin remaining water
 *                                 layers.
 * @param  p_rain_map              Optional spatial precipitation map.
 * @param  rain_rate               Continuous precipitation rate added per
 *                                 timestep.
 * @param  evap_rate               Evaporation rate per timestep.
 * @param  outflow_boundaries      Allows water to freely discharge outside the
 *                                 domain at boundaries.
 * @param  p_vel_u                 Optional output array for horizontal velocity
 *                                 field.
 * @param  p_vel_v                 Optional output array for vertical velocity
 *                                 field.
 *
 * @return                         Array Final simulated water depth map.
 */
Array flow_simulation(const Array   &z,
                      float          water_depth,
                      const Array   &depth_map,
                      int            iterations,
                      float          dt = 0.5f,
                      bool           flux_diffusion = true,
                      float          flux_diffusion_strength = 0.01f,
                      float          dry_out_ratio = 0.f,
                      const Array   *p_rain_map = nullptr,
                      float          rain_rate = 0.f,
                      float          evap_rate = 0.f,
                      bool           outflow_boundaries = false,
                      Array         *p_vel_u = nullptr,
                      Array         *p_vel_v = nullptr,
                      int            sync_interval = 0,
                      const UvTile  &region = UvTile::dummy(),
                      ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief GPU viscoplastic shallow-flow simulation using an unconditionally
 * stable, exact-conservation 2-pass isotropic 8-neighbor flux-limited solver.
 *
 * Models viscous and viscoplastic flows such as lava, landslides, mudslides,
 * and glaciers. Supports Bingham yield stress, Coulomb basal friction,
 * thin-edge solidification/crusting (forming levees and stacked lobes), and
 * progressive inflow from the source map.
 *
 * @param  z                   Terrain height field.
 * @param  water_depth         Global initial/total material scaling factor.
 * @param  depth_map           Relative material distribution (or source map
 *                             when `inflow_ratio > 0`).
 * @param  iterations          Number of simulation steps.
 * @param  dt                  Time step size (-1 for automatic step sizing).
 * @param  dry_out_ratio       Ratio for removing thin remaining layers.
 * @param  viscosity           Fluid dynamic viscosity.
 * @param  power               Non-linear mobility depth exponent.
 * @param  evap_rate           Evaporation/ablation rate per timestep.
 * @param  outflow_boundaries  Allows fluid to freely discharge outside domain
 *                             at boundaries.
 * @param  yield_stress        Bingham yield stress / cohesion (stops thin
 *                             margins, creating bulbous fronts and levees).
 * @param  friction_slope      Basal Coulomb friction slope (arrests flow on
 *                             gentle terrain).
 * @param  solidification_rate Rate at which mobile fluid freezes onto the bed
 *                             (thin edges freeze faster than deep cores).
 * @param  inflow_ratio        Fraction of iterations over which material is
 *                             progressively fed from `depth_map` (0 = instant
 *                             release, 1 = continuous feed).
 * @param  sync_interval       Number of iterations between communicator tile
 *                             syncs.
 * @param  region              Tile region geometry metadata.
 * @param  comm                Tiled communicator instance.
 *
 * @return                     Array Final simulated total material depth map.
 */
Array flow_simulation_viscous(
    const Array   &z,
    float          water_depth,
    const Array   &depth_map,
    int            iterations,
    float          dt = -1.f,
    float          dry_out_ratio = 0.f,
    float          viscosity = 1.f,
    float          power = 2.5f,
    float          evap_rate = 0.f,
    bool           outflow_boundaries = false,
    float          yield_stress = 0.f,
    float          friction_slope = 0.f,
    float          solidification_rate = 0.f,
    float          inflow_ratio = 0.f,
    int            sync_interval = 0,
    const UvTile  &region = UvTile::dummy(),
    ICommunicator &comm = SingleArrayComm::instance());

/*! @brief See hmap::generate_riverbed */
Array generate_riverbed(const Path   &path,
                        glm::ivec2    shape,
                        const UvRect &uv_rect = UvRect::unit(),
                        bool          bezier_smoothing = false,
                        float         depth_start = 0.01f,
                        float         depth_end = 1.f,
                        float         slope_start = 64.f,
                        float         slope_end = 32.f,
                        float         shape_exponent_start = 1.f,
                        float         shape_exponent_end = 10.f,
                        float         k_smoothing = 0.5f,
                        int           post_filter_ir = 0,
                        Array        *p_noise_x = nullptr,
                        Array        *p_noise_y = nullptr,
                        Array        *p_noise_r = nullptr);

/**
 * @brief Generates fine-scale snow mantle accumulation over terrain.
 *
 * Distinct from hydrodynamic snow simulation, this function computes a
 * lightweight, natural surface snow coating influenced by altitude, slope, wind
 * exposure, ridge accumulation, solar melting, micro-texture, and downhill
 * redistribution via mass-preserving GPU thermal transport.
 *
 * @param  z                  Underlying terrain heightmap.
 * @param  strength           Overall snow depth/thickness scaling.
 * @param  snowline           Altitude above which snow begins to accumulate.
 * @param  falloff            Transition width around the snowline.
 * @param  talus_coverage     Exclusion factor for steep slopes (0 = sticks to
 *                            all slopes, 1 = excluded).
 * @param  talus_threshold    Talus slope threshold above which snow begins
 *                            shedding.
 * @param  directional        Wind exposure accumulation factor (leeward gain,
 *                            windward loss).
 * @param  wind_direction     Wind azimuth in degrees.
 * @param  peaks              Extra accumulation factor on ridges and convex
 *                            peaks.
 * @param  melt               Solar melting factor.
 * @param  sun_azimuth        Sun azimuth in degrees for melting.
 * @param  sun_zenith         Sun zenith in degrees for melting.
 * @param  thermal_iterations Iterations of GPU mass-preserving thermal
 *                            transport (0 disables flow).
 * @param  thermal_talus      Repose talus for snow downhill flow.
 * @param  coverage           Coverage expansion/contraction via thresholding.
 * @param  p_existing_snow    Optional existing snow layer to accumulate upon.
 * @param  p_mask             Optional spatial accumulation mask.
 * @param  p_noise            Optional external noise array to modulate snow
 *                            accumulation.
 *
 * @return                    Snow depth field.
 *
 * **Example**
 * @include ex_snow_mantle.cpp
 *
 * **Result**
 * @image html ex_snow_mantle.png
 */
Array snow_mantle(const Array &z,
                  float        strength = 0.1f,
                  float        snowline = 0.5f,
                  float        falloff = 0.1f,
                  int          prefilter_ir = 8,
                  float        talus_coverage = 0.8f,
                  float        talus_threshold = 0.001f,
                  float        directional = 0.f,
                  float        wind_direction = 0.f,
                  float        peaks = 0.2f,
                  float        melt = 0.f,
                  float        sun_azimuth = 180.f,
                  float        sun_zenith = 45.f,
                  int          thermal_iterations = 15,
                  float        thermal_talus = 0.15f,
                  float        coverage = 0.5f,
                  const Array *p_existing_snow = nullptr,
                  const Array *p_mask = nullptr,
                  const Array *p_noise = nullptr);

/**
 * @brief Simulate snow accumulation and redistribution over a terrain.
 *
 * Models snow fall, depth-dependent avalanching (above repose angle) and
 * thermal creep smoothing (below repose angle), with optional melting and
 * post-filtering. Snow progressively stabilizes into smooth, rounded forms.
 *
 * @param  z                     Heightfield of the underlying terrain.
 * @param  snow_depth            Total amount of snow to deposit.
 * @param  fall_map              Spatial modulation of snow deposition.
 * @param  melting_map           Spatial melting factor in [0,1].
 * @param  talus                 Local repose angle (talus slope).
 * @param  iterations            Number of simulation steps.
 * @param  dt                    Time step.
 * @param  fall_iterations_ratio Fraction of iterations used for snowfall.
 * @param  k_snow                Avalanche transport coefficient.
 * @param  k_visc                Thermal creep (sub-repose smoothing)
 *                               coefficient.
 * @param  k_melt_factor         Global melting strength.
 * @param  k_depth_ratio         Controls snow stiffening with depth.
 * @param  k_depth_slope_ratio   Depth influence on repose angle.
 * @param  post_filter           Apply final smoothing pass if true.
 * @param  thermal_talus_ratio   Controls creep strength relative to talus.
 * @param  outflow_boundaries    Allows snow to freely discharge outside the
 *                               domain at boundaries.
 *
 * @return                       Final snow depth field.
 *
 * **Example**
 * @include ex_snow_simulation.cpp
 *
 * **Result**
 * @image html ex_snow_simulation.png
 */
Array snow_simulation(const Array   &z,
                      float          snow_depth,
                      const Array   &fall_map,
                      const Array   &melting_map,
                      const Array   &talus,
                      int            iterations,
                      float          dt = 0.5f,
                      float          fall_iterations_ratio = 1.f,
                      float          k_snow = 0.5f,
                      float          k_visc = 0.1f,
                      float          k_melt_factor = 0.8f,
                      float          k_depth_ratio = 1.f,
                      float          k_depth_slope_ratio = 1.f,
                      float          k_creep = 0.1f,
                      bool           post_filter = true,
                      float          thermal_talus_ratio = 0.2f,
                      bool           outflow_boundaries = true,
                      float          clamp_smin = 0.f,
                      bool           rebase_snow_depth_to_zero = true,
                      int            sync_interval = 0,
                      const UvTile  &region = UvTile::dummy(),
                      ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Filters water depth values using elevation data and a given radius.
 *
 * @param depth Water depth array to filter (in/out).
 * @param z     Elevation array used for filtering.
 * @param ir    Filter radius.
 *
 * **Example**
 * @include ex_water_depth_filter.cpp
 *
 * **Result**
 * @image html ex_water_depth_filter.png
 */
void water_depth_filter(Array       &depth,
                        const Array &z,
                        int          ir,
                        const Array *p_water_mask = nullptr,
                        bool         smooth_contour = false,
                        float        transition_ratio = 0.1f);

/*! @brief See hmap::water_frontier_curvature */
Array water_frontier_curvature(const Array &water_depth,
                               int          prefilter_ir,
                               bool extend_values_from_interface = false);

/*! @brief See hmap::water_depth_from_mask */
Array water_depth_from_mask(const Array &z,
                            const Array &mask,
                            float        mask_threshold = 0.f,
                            int          iterations_max = 10000,
                            float        tolerance = 1e-2f);

} // namespace hmap::gpu

namespace hmap::va
{

/**
 * @brief Resolves flow sinks on a VirtualArray by computing an MST on a
 * triangular mesh and distributing river path carving with trenching across
 * tiles.
 *
 * @param  cm                       Compute mode configuration.
 * @param  z                        Input elevation VirtualArray.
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
 * @param  p_noise_r                Optional noise VirtualArray for radial
 *                                  trench perturbation.
 * @return                          Carved elevation VirtualArray with unbroken
 *                                  flow paths.
 */
std::vector<Path> flow_fixing_mst_paths(const ComputeMode  &cm,
                                        const VirtualArray &z,
                                        size_t control_points_count = 2048,
                                        std::uint32_t seed = 0,
                                        float         riverbed_talus = 0.f,
                                        float         elevation_ratio = 0.95f,
                                        float         distance_exponent = 2.f,
                                        float upward_penalization = 0.1f,
                                        float minimum_depth = 1e-4f);

VirtualArray flow_fixing_mst_triangulated(
    const ComputeMode  &cm,
    const VirtualArray &z,
    size_t              control_points_count = 2048,
    std::uint32_t       seed = 0,
    float               riverbed_talus = 0.f,
    float               elevation_ratio = 0.95f,
    float               distance_exponent = 2.f,
    float               upward_penalization = 0.1f,
    float               minimum_depth = 1e-4f,
    float               merging_distance = 8.f,
    RadialProfile       radial_profile = RadialProfile::RP_SMOOTHSTEP_UPPER,
    float               radial_profile_parameter = 2.f,
    const VirtualArray *p_noise_r = nullptr);

/**
 * @brief Computes the optimal flow path from starting 2D coordinates across a
 * VirtualArray using an intermediate random terrain triangular mesh.
 *
 * @param  cm                       Compute mode configuration.
 * @param  z                        Heightmap VirtualArray.
 * @param  start                    Start coordinates (x, y) in [0, 1].
 * @param  seed                     Random seed for mesh point generation.
 * @param  control_points_count     Number of control points sampled for the
 *                                  mesh.
 * @param  elevation_ratio          Weight for elevation difference in the cost
 *                                  function (default: 0.5).
 * @param  distance_exponent        Exponent for the distance/elevation term
 *                                  (default: 2.0).
 * @param  upward_penalization      Penalty factor for upward elevation changes
 *                                  (default: 100.0).
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain (default: false).
 * @param  existing_streams         Existing flow streams to favor merging with
 *                                  (default: {}).
 * @param  valley_radius            Radius around existing stream cells to apply
 *                                  attraction (default: 0.02).
 * @param  valley_factor            Attenuation factor per distance unit in
 *                                  valley attraction (default: 0.35).
 * @param  truncate_at_intersection Truncate path at first intersection with an
 *                                  existing stream (default: false).
 * @return                          A Path object representing the optimal flow
 *                                  path.
 */
Path flow_stream(const ComputeMode       &cm,
                 const VirtualArray      &z,
                 glm::vec2                start,
                 std::uint32_t            seed = 0,
                 size_t                   control_points_count = 2048,
                 float                    elevation_ratio = 0.5f,
                 float                    distance_exponent = 2.f,
                 float                    upward_penalization = 100.f,
                 bool                     favor_domain_center = false,
                 const std::vector<Path> &existing_streams = {},
                 float                    valley_radius = 0.02f,
                 float                    valley_factor = 0.35f,
                 bool                     truncate_at_intersection = false);

/**
 * @brief Computes non-viscous shallow-water flow on a tiled terrain using a
 * coarse-to-fine multiscale pyramid.
 *
 * Up to `cutoff_resolution` the flow is solved globally over the whole domain.
 * Above it, intermediate levels step up 2x at a time using mass-conserving
 * surface-conforming upsampling, and the finest level is refined tile by tile.
 */
VirtualArray flow_simulation(const ComputeMode  &cm,
                             const VirtualArray &z,
                             float               water_depth,
                             const VirtualArray &depth_map,
                             int                 iterations,
                             int                 cutoff_resolution = 512,
                             float               dt = 0.5f,
                             bool                flux_diffusion = true,
                             float               flux_diffusion_strength = 0.01f,
                             float               dry_out_ratio = 0.f,
                             const VirtualArray *p_rain_map = nullptr,
                             float               rain_rate = 0.f,
                             float               evap_rate = 0.f,
                             bool                outflow_boundaries = false,
                             VirtualArray       *p_vel_u = nullptr,
                             VirtualArray       *p_vel_v = nullptr);

/**
 * @brief Computes viscous/viscoplastic flow on a tiled terrain using a
 * coarse-to-fine multiscale pyramid.
 *
 * Up to `cutoff_resolution` the flow is solved globally over the whole domain.
 * Above it, finer levels are refined tile by tile from the upsampled coarse
 * solution with mass-conserving, surface-conforming interpolation.
 */
VirtualArray flow_simulation_viscous(const ComputeMode  &cm,
                                     const VirtualArray &z,
                                     float               water_depth,
                                     const VirtualArray &depth_map,
                                     int                 iterations,
                                     int                 cutoff_resolution = 512,
                                     float               dt = -1.f,
                                     float               dry_out_ratio = 0.f,
                                     float               viscosity = 1.f,
                                     float               power = 2.5f,
                                     float               evap_rate = 0.f,
                                     bool                outflow_boundaries = false,
                                     float               yield_stress = 0.f,
                                     float               friction_slope = 0.f,
                                     float solidification_rate = 0.f,
                                     float inflow_ratio = 0.f);

/**
 * @brief Computes the snowpack resting on a tiled terrain, see hmap::snowpack.
 *
 * Up to the cut-off resolution the snowpack is solved at once over the whole
 * domain. Above it, the coarse levels are solved over the whole domain, the
 * finer ones tile by tile from that solution.
 *
 * @param  cm                Compute mode configuration.
 * @param  z                 Terrain elevation.
 * @param  cutoff_resolution Largest resolution solved over the whole domain.
 * @param  params            Solver parameters.
 * @param  p_depth_map       Optional snowfall multiplier.
 * @param  p_melting_map     Optional melt factor in [0, 1], replacing the
 *                           altitude and sun based melt.
 * @param  p_coverage        Optional ground cover in [0, 1].
 * @param  p_wind            Optional depth moved by the wind.
 * @param  p_avalanche       Optional depth moved by gravity.
 * @param  p_melt            Optional depth removed by melt.
 * @param  p_repose_slope    Optional repose slope used, rise over run.
 * @return                   Snow depth, in the unit of the elevation.
 */
VirtualArray snowpack(const ComputeMode    &cm,
                      const VirtualArray   &z,
                      int                   cutoff_resolution = 1024,
                      const SnowpackParams &params = {},
                      const VirtualArray   *p_depth_map = nullptr,
                      const VirtualArray   *p_melting_map = nullptr,
                      VirtualArray         *p_coverage = nullptr,
                      VirtualArray         *p_wind = nullptr,
                      VirtualArray         *p_avalanche = nullptr,
                      VirtualArray         *p_melt = nullptr,
                      float                *p_repose_slope = nullptr);

} // namespace hmap::va
