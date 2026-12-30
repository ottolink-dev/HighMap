/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file river_network.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @brief FlowGraph-driven river network extraction and geometry refinement.
 * @copyright Copyright (c) 2026 Otto Link
 */
#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "highmap/array.hpp"
#include "highmap/geometry/graph.hpp"
#include "highmap/geometry/path.hpp"
#include "highmap/hydrology/flow_graph.hpp"

namespace hmap
{

/**
 * @brief Topological role of a node within an extracted river network.
 */
enum class RiverNodeKind : std::uint8_t
{
  HEADWATER = 0,  //!< Upstream river source (in-degree 0).
  INTERIOR = 1,   //!< Regular interior channel vertex.
  CONFLUENCE = 2, //!< Junction where two or more streams merge (in-degree >= 2).
  OUTLET = 3,     //!< Terminal river mouth at domain border or sea level.
  LAKE_INLET = 4  //!< Terminal point where a river enters a closed lake.
};

/**
 * @brief Policy for handling closed depressions (lakes) during river extraction.
 */
enum class LakeHandling : std::uint8_t
{
  STOP_AT_LAKE = 0,  //!< Stop river reaches upon entering a significant lake.
  BREACH_THROUGH = 1 //!< Route continuously across depressions to their spill outlet.
};

/**
 * @brief Configuration parameters for FlowGraph-driven river network extraction.
 */
struct RiverNetworkConfig
{
  // --- Hydrology & outlets

  bool          use_sea_level = false;      //!< Treat cells with z <= sea_level as outlets.
  float         sea_level = 0.f;            //!< Sea-level elevation threshold.
  bool          seed_borders = true;        //!< Domain borders act as outlets.
  bool          order_depressions = true;   //!< Min-heap inside depressions for valley-floor paths.
  bool          fast_flood = false;         //!< Use bucket queue instead of exact RadixHeap.
  float         stochastic_exponent = 0.f;  //!< 0 = steepest descent; > 0 = FlowGraph::receivers(p, seed).
  std::uint32_t seed = 0;                   //!< Random seed when stochastic_exponent > 0.

  // --- Lake handling

  LakeHandling lake_handling = LakeHandling::STOP_AT_LAKE; //!< Stop at lakes (default) or breach through.
  float        min_lake_depth = 1e-4f;                     //!< Minimum depression depth (zf - z) for lake cells.
  int          min_lake_cells = 16;                        //!< Minimum cell count to treat a depression as a lake.

  // --- Automatic channel initiation & pruning

  bool  auto_extract = true;      //!< Extract channels automatically from FlowGraph.
  float area_threshold = 0.005f;  //!< Drainage area threshold (fraction of cells if <= 1, else cell count).
  float slope_exponent = 0.f;     //!< Slope weighting exponent beta in A * (S / S_ref)^beta.
  int   min_strahler_order = 1;   //!< Prune automatic channels below this Strahler order.
  float min_reach_length = 0.01f; //!< Prune automatic headwater stubs shorter than this (UV units).
  int   max_basins = 0;           //!< 0 = keep all basins; > 0 = keep top-K basins by outlet drainage area.

  // --- Optional user-provided sources

  std::vector<glm::vec2> sources = {};        //!< Optional source coordinates in uv_rect.
  float                  source_snap_radius = 0.02f; //!< Snap radius to local max drainage area (UV units; 0 = off).

  // --- Path geometry refinement

  float simplify_tolerance = 0.002f; //!< Douglas-Peucker tolerance in UV units (0 = disabled).
  int   smooth_iterations = 3;       //!< Junction-preserving smoothing passes per reach.
  float smooth_strength = 0.5f;      //!< Blend factor in [0, 1] per smoothing pass.
  float slope_pin_factor = 0.f;      //!< > 0 pins vertices more strongly on steep slopes.
  float min_downhill_slope = 1e-4f;  //!< Enforced monotonic downhill slope along graph edges.
  int   elevation_sample_radius = 1; //!< Local min-z window radius (pixels) when resampling elevations.

  // --- Coordinate mapping

  UvRect uv_rect = UvRect::unit();
};

/**
 * @brief A single unbranched river reach between two topological nodes.
 */
struct RiverReach
{
  int              start_node = -1; //!< Upstream topological node index in RiverNetwork::graph.
  int              end_node = -1;   //!< Downstream topological node index in RiverNetwork::graph.
  std::vector<int> node_indices;    //!< Ordered node indices in graph (upstream -> downstream).
  Path             path;            //!< Geometric polyline (x, y in uv_rect, v = elevation).
  int              strahler_order = 1;
  float            drainage_area_start = 0.f;
  float            drainage_area_end = 0.f;
  float            length = 0.f;
  int              outlet_id = -1;  //!< Basin / outlet group index.
  int              lake_id = -1;    //!< Lake index if reach terminates at a lake, else -1.
};

/**
 * @brief Topologically consistent river network extracted from a FlowGraph.
 */
struct RiverNetwork
{
  Graph                      graph;         //!< Connected river graph (directly usable by carve_river).
  std::vector<RiverReach>    reaches;       //!< Unbranched reaches between topological nodes.
  std::vector<RiverNodeKind> node_kind;     //!< Per-node topological role (size == graph.size()).
  std::vector<float>         drainage_area; //!< Per-node FlowGraph drainage area (size == graph.size()).
  std::vector<int>           strahler;      //!< Per-node Strahler order (size == graph.size()).
  std::vector<int>           outlet_id;     //!< Per-node basin/outlet group id (size == graph.size()).
  std::vector<int>           lake_id;       //!< Per-node FlowGraph lake index, or -1 (size == graph.size()).

  bool              empty() const noexcept;
  std::vector<int>  get_confluences() const;
  std::vector<int>  get_headwaters() const;
  std::vector<int>  get_lake_inlets() const;
  std::vector<int>  get_outlets() const;
  std::vector<Path> get_paths() const;
};

/**
 * @brief Extract a topologically consistent river network from a heightmap.
 *
 * Builds a global FlowGraph (Priority-Flood + single-receiver drainage tree +
 * drainage area accumulation), selects active channels automatically and/or
 * from optional user-supplied sources, decomposes the active forest into
 * unbranched reaches between headwaters, confluences, outlets, and lake inlets,
 * and refines reach geometry with pinned junctions.
 *
 * @param  z         Input elevation array.
 * @param  config    River network extraction and refinement configuration.
 * @param  p_rain    Optional per-cell precipitation/runoff weight array.
 * @param  p_outlets Optional binary outlet mask (row-major nx * ny, x-fastest).
 * @return           Extracted RiverNetwork.
 *
 * **Example**
 * @include ex_river_network.cpp
 *
 * **Result**
 * @image html ex_river_network.png
 */
RiverNetwork extract_river_network(const Array              &z,
                                   const RiverNetworkConfig &config = {},
                                   const Array              *p_rain = nullptr,
                                   const std::uint8_t       *p_outlets = nullptr);

/**
 * @brief Extract a topologically consistent river network from a precomputed
 * FlowGraph.
 *
 * The FlowGraph must already have had `flood()`, `receivers()` /
 * `receivers_steepest()`, and `accumulate()` called on `z`.
 *
 * @param  z      Input elevation array matching `fg` dimensions.
 * @param  fg     Precomputed FlowGraph.
 * @param  config River network extraction and refinement configuration.
 * @return        Extracted RiverNetwork.
 */
RiverNetwork extract_river_network(const Array              &z,
                                   const FlowGraph          &fg,
                                   const RiverNetworkConfig &config = {});

} // namespace hmap
