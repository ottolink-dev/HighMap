/* Copyright (c) 2023 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file shortest_path.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief Implements shortest path algorithms including Dijkstra's method for 2D
 * array data representation.
 *
 * @copyright Copyright (c) 2023
 */
#pragma once

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/core/communicator_interface.hpp"
#include "highmap/geometry/grids.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/spatial/uv_tile.hpp"

namespace hmap
{

struct ComputeMode;
struct VirtualArray;

/**
 * @brief Divide the path by adding points based on the lowest elevation
 * difference between each pair of edge endpoints.
 *
 * This method uses the elevation map to subdivide the path by adding
 * intermediate points where the elevation difference between edges is minimal.
 * The `elevation_ratio` parameter balances the influence of absolute elevation
 * versus elevation difference in the cost function used for path finding. The
 * `distance_exponent` affects the weight function used in Dijkstra's algorithm.
 * Areas defined by the `p_mask_nogo` mask are avoided.
 *
 * **Example**
 * @include ex_path_dijkstra.cpp
 *
 * **Result**
 * @image html ex_path_dijkstra.png
 *
 * @param array             Elevation map used to determine elevation
 *                          differences along the path.
 * @param bbox              Bounding box of the domain, defining the area where
 *                          elevation data is valid.
 * @param edge_divisions    Number of subdivisions per edge; set to 0 for
 *                          automatic division based on array shape.
 * @param elevation_ratio   Ratio used to balance absolute elevation and
 *                          elevation difference in the cost function.
 * @param distance_exponent Exponent used in the Dijkstra weight function to
 *                          adjust the influence of distance.
 * @param p_mask_nogo       Optional mask array defining areas to avoid;
 *                          points in these areas will not be considered.
 *
 * @see                     Array::find_path_dijkstra
 */
Path dijkstra(const Path   &path,
              const Array  &array,
              const UvRect &uv_rect,
              float         elevation_ratio = 0.f,
              float         distance_exponent = 0.5f,
              float         upward_penalization = 0.1f,
              Array        *p_mask_nogo = nullptr);

/**
 * @brief Find a Dijkstra-based cut path between two domain boundaries.
 *
 * Uses multi-source boundary-to-boundary Dijkstra search across heightmap @p z
 * to jointly find the optimal pair of endpoints on @p start and @p end and the
 * lowest-cost cut path connecting them. The path cost combines normalized
 * elevation, elevation differences, uphill penalization, and optional domain
 * center bias.
 *
 * @param  z                        Heightmap array.
 * @param  start                    Boundary where the path begins.
 * @param  end                      Boundary where the path ends.
 * @param  dijk_elevation_ratio     Weight of elevation in the cost.
 * @param  dijk_distance_exponent   Exponent applied to elevation difference.
 * @param  dijk_upward_penalization Extra penalty for uphill moves.
 * @param  favor_boundary_center    Bias endpoints toward the boundary center.
 * @param  favor_lower_elevation    Bias endpoints toward lower elevations.
 * @param  favor_sinks              Bias endpoints toward local boundary minima.
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain.
 * @param  detrend_weight           Blend weight in [0, 1] toward detrended TPI
 *                                  valleyness (0 = raw elevation, 1 = pure
 *                                  TPI).
 *
 * @return                          Path containing normalized (x, y) points and
 *                                  elevations.
 *
 * **Example**
 * @include ex_find_cut_path.cpp
 *
 * **Result**
 * @image html ex_find_cut_path.png
 */
Path find_cut_path_dijkstra(const Array   &z,
                            DomainBoundary start,
                            DomainBoundary end,
                            float          dijk_elevation_ratio = 0.9f,
                            float          dijk_distance_exponent = 2.f,
                            float          dijk_upward_penalization = 100.f,
                            bool           favor_boundary_center = true,
                            bool           favor_lower_elevation = true,
                            bool           favor_sinks = true,
                            bool           favor_domain_center = false,
                            float          detrend_weight = 0.f);

/**
 * @brief Generate a cut path across a heightmap using a random triangular mesh
 * and multi-source boundary-to-boundary Dijkstra search (tileable).
 *
 * @param  z                     Heightmap array (or tile).
 * @param  start                 Start boundary.
 * @param  end                   End boundary.
 * @param  seed                  Random seed for mesh point generation.
 * @param  control_points_count  Number of control points sampled for the mesh.
 * @param  favor_boundary_center Favor points near the center of the boundary.
 * @param  favor_lower_elevation Favor lower elevation points on the boundary.
 * @param  favor_sinks           Favor local depressions along the boundary.
 * @param  favor_domain_center   Favor passing through the center of the domain.
 * @param  region                Tile region metadata.
 * @param  comm                  Tiled communicator instance.
 *
 * @return                       Path containing normalized 3D coordinates and
 *                               elevations (empty on non-root ranks).
 */
Path find_cut_path_dijkstra(const Array   &z,
                            DomainBoundary start,
                            DomainBoundary end,
                            std::uint32_t  seed,
                            size_t         control_points_count = 2048,
                            bool           favor_boundary_center = true,
                            bool           favor_lower_elevation = true,
                            bool           favor_sinks = true,
                            bool           favor_domain_center = false,
                            const UvTile  &region = UvTile::unit(),
                            ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Generate a cut path using scale-matched midpoint subdivision and
 * elastic relaxation.
 *
 * Creates a path between the @p start and @p end boundaries of heightmap @p z
 * by recursively subdividing and relaxing segments using pyramid-smoothed
 * segment-integrated scoring.
 *
 * @param  z                     Heightmap array.
 * @param  start                 Start boundary.
 * @param  end                   End boundary.
 * @param  seed                  Unused (kept for API compatibility).
 * @param  offset_ratio          Relative transverse displacement ratio.
 * @param  steps                 Number of samples for transverse search.
 * @param  favor_boundary_center Favor points near the center of the boundary.
 * @param  favor_lower_elevation Favor lower elevation points on the boundary.
 * @param  favor_sinks           Favor local depressions.
 * @param  region                Tile region metadata.
 * @param  comm                  Tiled communicator instance.
 * @param  detrend_weight        Blend weight in [0, 1] toward detrended TPI
 *                               valleyness (0 = raw elevation, 1 = pure TPI).
 *
 * @return                       Path with normalized coordinates and
 *                               elevations.
 *
 * **Example**
 * @include ex_find_cut_path.cpp
 *
 * **Result**
 * @image html ex_find_cut_path.png
 */
Path find_cut_path_midpoint(const Array   &z,
                            DomainBoundary start,
                            DomainBoundary end,
                            std::uint32_t  seed,
                            float          offset_ratio = 0.2f,
                            int            steps = 16,
                            bool           favor_boundary_center = true,
                            bool           favor_lower_elevation = true,
                            bool           favor_sinks = true,
                            const UvTile  &region = UvTile::unit(),
                            ICommunicator &comm = SingleArrayComm::instance(),
                            float          detrend_weight = 0.f);

/**
 * @brief Find a fast coarse-to-fine multiscale cut path between two domain
 * boundaries.
 *
 * Uses a min-biased elevation pyramid and multi-source boundary-to-boundary
 * Dijkstra search at the coarsest level to jointly locate the optimal natural
 * cut and endpoints, then refines both the path and its boundary endpoints
 * coarse-to-fine inside a narrow corridor.
 *
 * @param  z                        Heightmap array.
 * @param  start                    Boundary where the path begins.
 * @param  end                      Boundary where the path ends.
 * @param  n_levels                 Number of multiscale pyramid levels.
 * @param  corridor_radius          Corridor radius in grid cells at level 0.
 * @param  corridor_decay           Corridor radius scaling factor per coarser
 *                                  level.
 * @param  dijk_elevation_ratio     Weight of elevation in the cost.
 * @param  dijk_distance_exponent   Exponent applied to elevation difference.
 * @param  dijk_upward_penalization Extra penalty for uphill moves.
 * @param  favor_boundary_center    Bias endpoints toward boundary center.
 * @param  favor_lower_elevation    Bias endpoints toward lower elevation.
 * @param  favor_sinks              Bias endpoints toward local boundary minima.
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain.
 * @param  smooth_path              Smooth the resulting path.
 * @param  detrend_weight           Blend weight in [0, 1] toward detrended TPI
 *                                  valleyness (0 = raw elevation, 1 = pure
 *                                  TPI).
 *
 * @return                          Path containing normalized coordinates and
 *                                  sampled elevations.
 */
Path find_cut_path_multiscale(const Array   &z,
                              DomainBoundary start,
                              DomainBoundary end,
                              int            n_levels = 3,
                              int            corridor_radius = 4,
                              float          corridor_decay = 1.5f,
                              float          dijk_elevation_ratio = 0.9f,
                              float          dijk_distance_exponent = 2.f,
                              float          dijk_upward_penalization = 100.f,
                              bool           favor_boundary_center = true,
                              bool           favor_lower_elevation = true,
                              bool           favor_sinks = true,
                              bool           favor_domain_center = false,
                              bool           smooth_path = false,
                              float          detrend_weight = 0.f);

/**
 * @brief Find a globally optimal monotonic cut path between opposite domain
 * boundaries using O(N) dynamic programming seam carving.
 *
 * Ideal for fast, sweeping cuts such as rifts and faults. Jointly optimizes
 * start/end boundary points and the interior seam in a single linear pass.
 * Falls back to @ref find_cut_path_multiscale if @p start and @p end are not
 * opposite boundaries.
 *
 * @param  z                        Heightmap array.
 * @param  start                    Boundary where the path begins.
 * @param  end                      Boundary where the path ends.
 * @param  max_step                 Maximum transverse step in cells per sweep
 *                                  column/row (>= 1).
 * @param  elevation_ratio          Weight of elevation vs slope in cost.
 * @param  distance_exponent        Exponent applied to slope.
 * @param  upward_penalization      Extra penalty for uphill moves.
 * @param  favor_boundary_center    Bias endpoints toward boundary center.
 * @param  favor_lower_elevation    Bias endpoints toward lower elevation.
 * @param  favor_sinks              Bias endpoints toward local boundary minima.
 * @param  favor_domain_center      Favor passing through the center of the
 *                                  domain.
 * @param  smooth_path              Smooth the resulting path.
 * @param  detrend_weight           Blend weight in [0, 1] toward detrended TPI
 *                                  valleyness (0 = raw elevation, 1 = pure
 *                                  TPI).
 *
 * @return                          Path containing normalized coordinates and
 *                                  sampled elevations.
 */
Path find_cut_path_seam(const Array   &z,
                        DomainBoundary start,
                        DomainBoundary end,
                        int            max_step = 1,
                        float          elevation_ratio = 0.9f,
                        float          distance_exponent = 2.f,
                        float          upward_penalization = 100.f,
                        bool           favor_boundary_center = true,
                        bool           favor_lower_elevation = true,
                        bool           favor_sinks = true,
                        bool           favor_domain_center = false,
                        bool           smooth_path = false,
                        float          detrend_weight = 0.f);

/**
 * @brief Finds the path with the lowest elevation and elevation difference
 * between two points in a 2D array using Dijkstra's algorithm.
 *
 * This function calculates the shortest path considering both elevation and
 * elevation differences. It uses a cost function that balances between absolute
 * elevation and elevation change. The path is determined by minimizing the
 * combined cost function.
 *
 * @see                       @cite Dijkstra1971 and
 *                            https://math.stackexchange.com/questions/3088292
 *
 * @warning The `elevation_ratio` parameter must be less than 1 for the
 * algorithm to converge properly.
 *
 * @param ij_start            Starting coordinates (i, j) for the pathfinding.
 * @param ij_end              Ending coordinates (i, j) for the pathfinding.
 * @param i_path[out]         Vector to store the resulting shortest path
 *                            indices in the i direction.
 * @param j_path[out]         Vector to store the resulting shortest path
 *                            indices in the j direction.
 * @param elevation_ratio     Balance factor between absolute elevation and
 *                            elevation difference in the cost function. Should
 *                            be in the range [0, 1[.
 * @param distance_exponent   Exponent used in the distance calculation between
 *                            points. A higher exponent increases the cost of
 *                            elevation gaps, encouraging the path to minimize
 *                            elevation changes and reduce overall cumulative
 *                            elevation gain.
 * @param upward_penalization Penalize upstream slopes.
 * @param p_mask_nogo         Optional pointer to an array mask that defines
 *                            areas to avoid during pathfinding.
 *
 * **Example**
 * @include ex_find_path_dijkstra.cpp
 *
 * **Result**
 * @image html ex_find_path_dijkstra0.png
 * @image html ex_find_path_dijkstra1.png
 * @image html ex_find_path_dijkstra2.png
 */
void find_path_dijkstra(const Array      &z,
                        glm::ivec2        ij_start,
                        glm::ivec2        ij_end,
                        std::vector<int> &i_path,
                        std::vector<int> &j_path,
                        float             elevation_ratio = 0.1f,
                        float             distance_exponent = 2.f,
                        float             upward_penalization = 0.1f,
                        const Array      *p_mask_nogo = nullptr,
                        const Array      *p_node_weights = nullptr);

void find_path_dijkstra(const Array                   &z,
                        glm::ivec2                     ij_start,
                        std::vector<glm::ivec2>        ij_end_list,
                        std::vector<std::vector<int>> &i_path_list,
                        std::vector<std::vector<int>> &j_path_list,
                        float                          elevation_ratio = 0.1f,
                        float                          distance_exponent = 2.f,
                        float        upward_penalization = 0.1f,
                        const Array *p_mask_nogo = nullptr,
                        const Array *p_node_weights = nullptr);

/**
 * @brief Generate a path between two points across a heightmap using a random
 * triangular mesh and Dijkstra shortest path search (tileable).
 *
 * @param  z                    Heightmap array (or tile).
 * @param  start                Start coordinates (x, y) in [0, 1].
 * @param  end                  End coordinates (x, y) in [0, 1].
 * @param  seed                 Random seed for mesh point generation.
 * @param  control_points_count Number of control points sampled for the mesh.
 * @param  favor_domain_center  Favor passing through the center of the domain.
 * @param  region               Tile region metadata.
 * @param  comm                 Tiled communicator instance.
 *
 * @return                      Path containing 3D coordinates and elevations
 *                              (empty on non-root ranks).
 */
Path find_path_dijkstra(const Array   &z,
                        glm::vec2      start,
                        glm::vec2      end,
                        std::uint32_t  seed,
                        size_t         control_points_count = 2048,
                        bool           favor_domain_center = false,
                        const UvTile  &region = UvTile::unit(),
                        ICommunicator &comm = SingleArrayComm::instance());

/**
 * @brief Generate several paths across a heightmap at once, each one using a
 * random triangular mesh and Dijkstra shortest path search (tileable).
 *
 * Same paths as the mesh-based find_path_dijkstra called for each (start, end,
 * seed) triplet.
 *
 * @param  z                    Heightmap array (or tile).
 * @param  starts               Start coordinates (x, y) in [0, 1].
 * @param  ends                 End coordinates (x, y) in [0, 1].
 * @param  seeds                Random seed of the mesh of each path.
 * @param  control_points_count Number of control points sampled for a mesh.
 * @param  favor_domain_center  Favor passing through the center of the domain.
 * @param  region               Tile region metadata.
 * @param  comm                 Tiled communicator instance.
 *
 * @return                      One path per (start, end) pair (empty paths on
 *                              non-root ranks).
 */
std::vector<Path> find_paths_dijkstra(
    const Array                      &z,
    const std::vector<glm::vec2>     &starts,
    const std::vector<glm::vec2>     &ends,
    const std::vector<std::uint32_t> &seeds,
    size_t                            control_points_count = 2048,
    bool                              favor_domain_center = false,
    const UvTile                     &region = UvTile::unit(),
    ICommunicator                    &comm = SingleArrayComm::instance());

/**
 * @brief Overload of find_path_dijkstra returning a vector of grid indices.
 *
 * @param  z                   Heightmap array.
 * @param  ij_start            Start grid index (i, j).
 * @param  ij_end              End grid index (i, j).
 * @param  elevation_ratio     Weight of absolute elevation in cost.
 * @param  distance_exponent   Exponent applied to distance cost.
 * @param  upward_penalization Penalty factor for uphill moves.
 * @param  p_mask_nogo         Optional obstacle mask.
 * @param  p_node_weights      Optional node/cell cost multiplier weights.
 *
 * @return                     Vector of 2D grid indices forming the path.
 */
std::vector<glm::ivec2> find_path_dijkstra(
    const Array &z,
    glm::ivec2   ij_start,
    glm::ivec2   ij_end,
    float        elevation_ratio = 0.1f,
    float        distance_exponent = 2.f,
    float        upward_penalization = 0.1f,
    const Array *p_mask_nogo = nullptr,
    const Array *p_node_weights = nullptr);

/**
 * @brief Overload of find_path_dijkstra returning a Path mapped to a bounding
 * box with point values holding sampled terrain elevations.
 *
 * @param  z                   Heightmap array.
 * @param  ij_start            Start grid index (i, j).
 * @param  ij_end              End grid index (i, j).
 * @param  bbox                Bounding box for coordinate remapping.
 * @param  elevation_ratio     Weight of absolute elevation in cost.
 * @param  distance_exponent   Exponent applied to distance cost.
 * @param  upward_penalization Penalty factor for uphill moves.
 * @param  p_mask_nogo         Optional obstacle mask.
 * @param  p_node_weights      Optional node/cell cost multiplier weights.
 *
 * @return                     Path with coordinates and sampled elevation
 *                             values.
 */
Path find_path_dijkstra(const Array  &z,
                        glm::ivec2    ij_start,
                        glm::ivec2    ij_end,
                        const UvRect &uv_rect,
                        float         elevation_ratio = 0.1f,
                        float         distance_exponent = 2.f,
                        float         upward_penalization = 0.1f,
                        const Array  *p_mask_nogo = nullptr,
                        const Array  *p_node_weights = nullptr);

/**
 * @brief Compute a path between two points using iterative midpoint refinement.
 *
 * The algorithm subdivides segments and shifts midpoints along the
 * perpendicular direction to locally minimize the scalar field `z`. This is a
 * fast heuristic alternative to graph-based methods (not guaranteed optimal).
 *
 * @param  z            2D scalar field (weights).
 * @param  ij_start     Start index.
 * @param  ij_end       End index.
 * @param  offset_ratio Relative transverse displacement (per segment length).
 * @param  max_it       Max iterations (0 = automatic based on distance).
 * @param  steps        Number of samples for transverse search.
 *
 * @return              Vector of grid indices forming the path.
 *
 * **Example**
 * @include ex_find_path_midpoint.cpp
 *
 * **Result**
 * @image html ex_find_path_midpoint.png
 */
std::vector<glm::ivec2> find_path_midpoint(const Array &z,
                                           glm::ivec2   ij_start,
                                           glm::ivec2   ij_end,
                                           float        offset_ratio = 0.2f,
                                           int          max_it = 0,
                                           int          steps = 16);

/**
 * @brief Overload of find_path_midpoint returning path indices in i and j
 * vectors.
 *
 * @param z            2D scalar field (weights).
 * @param ij_start     Start index.
 * @param ij_end       End index.
 * @param i_path[out]  Vector storing path i indices.
 * @param j_path[out]  Vector storing path j indices.
 * @param offset_ratio Relative transverse displacement (per segment length).
 * @param max_it       Max iterations (0 = automatic based on distance).
 * @param steps        Number of samples for transverse search.
 */
void find_path_midpoint(const Array      &z,
                        glm::ivec2        ij_start,
                        glm::ivec2        ij_end,
                        std::vector<int> &i_path,
                        std::vector<int> &j_path,
                        float             offset_ratio = 0.2f,
                        int               max_it = 0,
                        int               steps = 16);

/**
 * @brief Overload of find_path_midpoint returning a Path mapped to a bounding
 * box with point values holding sampled terrain elevations.
 *
 * @param  z            2D scalar field (weights).
 * @param  ij_start     Start index.
 * @param  ij_end       End index.
 * @param  bbox         Bounding box for coordinate remapping.
 * @param  offset_ratio Relative transverse displacement (per segment length).
 * @param  max_it       Max iterations (0 = automatic based on distance).
 * @param  steps        Number of samples for transverse search.
 *
 * @return              Path with coordinates and sampled elevation values.
 */
Path find_path_midpoint(const Array  &z,
                        glm::ivec2    ij_start,
                        glm::ivec2    ij_end,
                        const UvRect &uv_rect,
                        float         offset_ratio = 0.2f,
                        int           max_it = 0,
                        int           steps = 16);

/**
 * @brief Finds a shortest path on a 2D grid using a fast coarse-to-fine
 * multiscale approach.
 *
 * This function solves pathfinding across multiple grid resolutions to
 * drastically reduce the number of explored cells on large grids while
 * maintaining high path quality. A coarse path is found on downsampled cost
 * maps, upsampled to the next finer resolution, and restricted to a narrow
 * search corridor at each stage.
 *
 * @param z                   Heightmap or cost array.
 * @param ij_start            Starting grid index (i, j).
 * @param ij_end              Target grid index (i, j).
 * @param i_path[out]         Vector storing resulting path i indices.
 * @param j_path[out]         Vector storing resulting path j indices.
 * @param n_levels            Number of multiscale pyramid levels (>= 1).
 * @param corridor_radius     Radius of search corridor in grid cells.
 * @param corridor_decay      Decay factor applied to corridor radius per level.
 * @param elevation_ratio     Weight factor for absolute elevation vs gradient.
 * @param distance_exponent   Exponent applied to elevation differences.
 * @param upward_penalization Penalty factor for moving uphill.
 * @param p_mask_nogo         Optional pointer to mask of impassable regions.
 * @param use_astar           Use A* heuristic instead of Dijkstra.
 * @param smooth_path         Apply smoothing to the resulting path.
 *
 * **Example**
 * @include ex_find_path_multiscale.cpp
 *
 * **Result**
 * @image html ex_find_path_multiscale.png
 */
void find_path_multiscale(const Array      &z,
                          glm::ivec2        ij_start,
                          glm::ivec2        ij_end,
                          std::vector<int> &i_path,
                          std::vector<int> &j_path,
                          int               n_levels = 3,
                          int               corridor_radius = 4,
                          float             corridor_decay = 1.f,
                          float             elevation_ratio = 0.1f,
                          float             distance_exponent = 2.f,
                          float             upward_penalization = 0.1f,
                          const Array      *p_mask_nogo = nullptr,
                          bool              use_astar = false,
                          bool              smooth_path = false);

/**
 * @brief Overload of find_path_multiscale returning a vector of grid indices.
 *
 * @param  z                   Heightmap or cost array.
 * @param  ij_start            Starting grid index (i, j).
 * @param  ij_end              Target grid index (i, j).
 * @param  n_levels            Number of multiscale pyramid levels (>= 1).
 * @param  corridor_radius     Radius of search corridor in grid cells.
 * @param  corridor_decay      Decay factor applied to corridor radius per
 *                             level.
 * @param  elevation_ratio     Weight factor for absolute elevation vs gradient.
 * @param  distance_exponent   Exponent applied to elevation differences.
 * @param  upward_penalization Penalty factor for moving uphill.
 * @param  p_mask_nogo         Optional pointer to mask of impassable regions.
 * @param  use_astar           Use A* heuristic instead of Dijkstra.
 * @param  smooth_path         Apply smoothing to the resulting path.
 *
 * @return                     Vector of 2D grid indices forming the path.
 */
std::vector<glm::ivec2> find_path_multiscale(const Array &z,
                                             glm::ivec2   ij_start,
                                             glm::ivec2   ij_end,
                                             int          n_levels = 3,
                                             int          corridor_radius = 4,
                                             float        corridor_decay = 1.f,
                                             float elevation_ratio = 0.1f,
                                             float distance_exponent = 2.f,
                                             float upward_penalization = 0.1f,
                                             const Array *p_mask_nogo = nullptr,
                                             bool         use_astar = false,
                                             bool         smooth_path = false);

/**
 * @brief Overload of find_path_multiscale returning a Path object mapped to a
 * bounding box, with point values containing the elevation sampled from the
 * heightmap.
 *
 * @param  z                   Heightmap or cost array.
 * @param  ij_start            Starting grid index (i, j).
 * @param  ij_end              Target grid index (i, j).
 * @param  bbox                Bounding box domain for coordinate remapping.
 * @param  n_levels            Number of multiscale pyramid levels (>= 1).
 * @param  corridor_radius     Radius of search corridor in grid cells.
 * @param  corridor_decay      Decay factor applied to corridor radius per
 *                             level.
 * @param  elevation_ratio     Weight factor for absolute elevation vs gradient.
 * @param  distance_exponent   Exponent applied to elevation differences.
 * @param  upward_penalization Penalty factor for moving uphill.
 * @param  p_mask_nogo         Optional pointer to mask of impassable regions.
 * @param  use_astar           Use A* heuristic instead of Dijkstra.
 * @param  smooth_path         Apply smoothing to the resulting path.
 *
 * @return                     Path containing coordinates and sampled elevation
 *                             values.
 */
Path find_path_multiscale(const Array  &z,
                          glm::ivec2    ij_start,
                          glm::ivec2    ij_end,
                          const UvRect &uv_rect,
                          int           n_levels = 3,
                          int           corridor_radius = 4,
                          float         corridor_decay = 1.f,
                          float         elevation_ratio = 0.1f,
                          float         distance_exponent = 2.f,
                          float         upward_penalization = 0.1f,
                          const Array  *p_mask_nogo = nullptr,
                          bool          use_astar = false,
                          bool          smooth_path = false);

} // namespace hmap
