/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file gpu_flow_routing.hpp
 * @brief Drainage of a heightmap through its closed depressions, on the GPU.
 *
 * Counterpart of FlowGraph: the priority queue of the flood, sequential by
 * nature, is replaced by the search of the lowest passes between the basins
 * (see flow_routing.cl).
 */
#pragma once
#include "highmap/internal/gpu_kernels.hpp"

#include <CL/opencl.hpp>

namespace hmap::gpu
{

struct FlowRouter
{
  /// Allocates the buffers for grids up to n cells.
  FlowRouter(Kernels &kernels, int n);

  /**
   * @brief Finds the pits, the lakes and the filled surface.
   * @param z      Elevation (float).
   * @param outlet Outlet flags (uchar).
   */
  void route(const cl::Buffer &z, const cl::Buffer &outlet, int nx, int ny);

  /// Donors of each cell, from the receivers in rcv.
  void find_donors(int nx, int ny);

  Kernels &k;

  cl::Buffer rcv;   ///< int, receiver of each cell
  cl::Buffer root;  ///< int, outlet or pit each cell drains to
  cl::Buffer jump;  ///< int, cell beyond the spill point of a pit, or -1
  cl::Buffer zf;    ///< float, elevation with the depressions filled
  cl::Buffer wet;   ///< uchar, 1 for a cell below the level of its lake
  cl::Buffer lake;  ///< int, last pit of the lake of a pit
  cl::Buffer pits;  ///< int, list of the pits
  cl::Buffer chain; ///< int2, see fr_chain_init
  int        npits = 0;

  cl::Buffer mask;       ///< uchar, neighbors draining to the cell
  cl::Buffer ndon;       ///< int, number of donors
  cl::Buffer arrived;    ///< int, number of donors done
  cl::Buffer spill_head; ///< int, list of the lakes spilling to the cell
  cl::Buffer spill_next; ///< int

private:
  void jump_pointers(const cl::Buffer &ptr, int n);
  void jump_pointers_list(const cl::Buffer &ptr);

  cl::Buffer comp, next, best_w, best_e, pass_key, chain_tmp;
  cl::Buffer flag, count;
};

} // namespace hmap::gpu
