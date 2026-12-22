/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software.
 *
 * Adapted from MISE (Multiscale Implicit Stream-power Erosion) by Leonhard
 * https://github.com/Leonhardmaster2 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "highmap/array.hpp"
#include "highmap/boundary.hpp"
#include "highmap/erosion/hydraulic_erosion.hpp"
#include "highmap/internal/gpu_flow_routing.hpp"
#include "highmap/internal/gpu_kernels.hpp"
#include "highmap/internal/validation.hpp"
#include "highmap/math/array.hpp"
#include "highmap/range.hpp"

namespace hmap::gpu
{

namespace
{

// Doublings of the chains of implicit equations: 2^12 cells downstream, beyond
// which the previous estimate is used. The equations are evaluated again after
// each solve, with the elevations found: with 5 solves the result does not move
// any more (difference with the CPU version 0.45% of the change made by the
// erosion on a 1024x1024 map, 1.2% with 3 solves).
constexpr int incision_doublings = 12;
constexpr int incision_solves = 5;

struct LevelMaps
{
  cl::Buffer outlet, erodibility, rain, bedrock;
  bool       has_erodibility = false;
  bool       has_rain = false;
  bool       has_bedrock = false;
};

struct MiseSolver
{
  Kernels   &k;
  FlowRouter flow;

  cl::Buffer z, sed; // current level
  cl::Buffer z_tmp, sed_tmp;
  cl::Buffer area, steep, volume, ero, target;
  cl::Buffer eq, eq_tmp, ptr, ptr_tmp;
  cl::Buffer count;

  MiseSolver(Kernels &kernels, int n) : k(kernels), flow(kernels, n)
  {
    for (auto *p : {&this->z,
                    &this->sed,
                    &this->z_tmp,
                    &this->sed_tmp,
                    &this->area,
                    &this->steep,
                    &this->volume,
                    &this->ero,
                    &this->target})
      *p = this->k.buffer<cl_float>(n);

    this->eq = this->k.buffer<cl_float2>(n);
    this->eq_tmp = this->k.buffer<cl_float2>(n);
    this->ptr = this->k.buffer<cl_int>(n);
    this->ptr_tmp = this->k.buffer<cl_int>(n);
    this->count = this->k.buffer<cl_int>(1);
  }

  // drainage network and area of the current elevation
  void drain(const LevelMaps &maps,
             int              nx,
             int              ny,
             float            receiver_exp,
             uint32_t         seed,
             float            talus_cell)
  {
    const int n = nx * ny;

    this->flow.route(this->z, maps.outlet, nx, ny);
    this->k.run_2d("mise_receivers",
                   nx,
                   ny,
                   this->flow.zf,
                   maps.outlet,
                   this->flow.wet,
                   this->flow.root,
                   this->flow.jump,
                   this->flow.lake,
                   this->flow.rcv,
                   nx,
                   ny,
                   receiver_exp,
                   cl_uint(seed));
    this->flow.find_donors(nx, ny);

    this->k.run("fr_accumulate",
                n,
                this->z,
                this->flow.zf,
                this->flow.wet,
                this->flow.rcv,
                this->flow.mask,
                this->flow.ndon,
                this->flow.arrived,
                this->flow.spill_head,
                this->flow.spill_next,
                maps.rain,
                this->area,
                this->steep,
                this->volume,
                nx,
                n,
                int(maps.has_rain),
                talus_cell);
  }

  void incise(const LevelMaps  &maps,
              const MiseParams &P,
              int               nx,
              int               ny,
              float             dt)
  {
    const int n = nx * ny;

    // z_tmp: estimate of the new elevation, sed_tmp: next estimate
    this->k.copy(this->z, this->z_tmp, sizeof(float) * n);

    // no chain is longer than the grid
    int doublings = 0;
    while (doublings < incision_doublings && (1 << doublings) < n)
      ++doublings;

    for (int s = 0; s < incision_solves; ++s)
    {
      this->k.run("mise_incision_equations",
                  n,
                  this->z,
                  this->z_tmp,
                  this->sed,
                  this->flow.wet,
                  this->flow.rcv,
                  this->area,
                  this->steep,
                  maps.erodibility,
                  maps.bedrock,
                  this->eq,
                  this->ptr,
                  nx,
                  n,
                  int(maps.has_erodibility),
                  int(maps.has_bedrock),
                  P.strength * dt,
                  P.thermal * dt,
                  P.debris * dt,
                  P.area_exp,
                  P.downcutting,
                  P.sediment_erodibility,
                  P.slope_correction_max,
                  P.talus,
                  P.cliff);

      for (int d = 0; d < doublings; ++d)
      {
        this->k.run("mise_incision_double",
                    n,
                    this->eq,
                    this->ptr,
                    this->eq_tmp,
                    this->ptr_tmp,
                    n);
        std::swap(this->eq, this->eq_tmp);
        std::swap(this->ptr, this->ptr_tmp);
      }

      this->k.run("mise_incision_solve",
                  n,
                  this->z,
                  this->eq,
                  this->ptr,
                  this->z_tmp,
                  this->sed_tmp,
                  n);
      std::swap(this->z_tmp, this->sed_tmp);
    }

    this->k.run("mise_incision_apply",
                n,
                this->z,
                this->sed,
                this->ero,
                this->z_tmp,
                maps.bedrock,
                n,
                int(maps.has_bedrock));
  }
};

} // namespace

} // namespace hmap::gpu
