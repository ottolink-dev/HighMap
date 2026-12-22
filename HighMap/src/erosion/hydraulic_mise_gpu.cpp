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

// bisections of the level of the sediment in the partly filled lakes
constexpr int lake_bisections = 22;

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

  void deposit(const MiseParams &P, int nx, int ny, float zmin)
  {
    const int n = nx * ny;

    this->k.run("fr_reset_arrived", n, this->flow.arrived, n);
    this->k.run("mise_sediment",
                n,
                this->z,
                this->sed,
                this->ero,
                this->flow.zf,
                this->flow.wet,
                this->flow.rcv,
                this->flow.mask,
                this->flow.ndon,
                this->flow.arrived,
                this->flow.spill_head,
                this->flow.spill_next,
                this->flow.root,
                this->area,
                this->volume,
                this->z_tmp, // load leaving each cell
                this->target,
                nx,
                n,
                P.deposition_slope,
                P.deposition_exp,
                std::max(P.deposition_area, 1e-12f),
                P.deposition_rate,
                P.lake_fill);

    if (this->flow.npits == 0) return;

    // --- lakes

    const int   np = this->flow.npits;
    cl::Buffer &lo = this->steep; // not used any more in this step
    cl::Buffer &hi = this->ero;
    cl::Buffer &acc_lo = this->ptr;
    cl::Buffer &acc_hi = this->ptr_tmp;
    cl::Buffer &cells = this->sed_tmp;

    this->k.run("mise_lake_init",
                np,
                this->flow.pits,
                this->flow.lake,
                this->flow.zf,
                this->volume,
                this->target,
                lo,
                hi,
                acc_lo,
                acc_hi,
                np,
                zmin);

    this->k.set_int(this->count, 0);
    this->k.run("mise_lake_list",
                n,
                this->flow.wet,
                this->flow.root,
                this->flow.lake,
                this->target,
                this->volume,
                cells,
                this->count,
                n);
    const int ncells = this->k.read_int(this->count);

    for (int it = 0; it < lake_bisections && ncells > 0; ++it)
    {
      this->k.run("mise_lake_volume",
                  ncells,
                  cells,
                  this->flow.root,
                  this->flow.lake,
                  this->z,
                  lo,
                  hi,
                  acc_lo,
                  acc_hi,
                  ncells);
      this->k.run("mise_lake_bisect",
                  np,
                  this->flow.pits,
                  this->target,
                  lo,
                  hi,
                  acc_lo,
                  acc_hi,
                  np);
    }

    this->k.run("mise_lake_fill",
                n,
                this->flow.wet,
                this->flow.root,
                this->flow.lake,
                this->flow.zf,
                this->target,
                lo,
                this->z,
                this->sed,
                n);
  }

  void relax(int nx, int ny, float talus_cell, int iterations)
  {
    cl::Buffer &amount = this->area; // not used any more in this step
    cl::Buffer &share = this->steep;

    for (int it = 0; it < iterations; ++it)
    {
      this->k.run_2d("mise_relax_share",
                     nx,
                     ny,
                     this->z,
                     this->sed,
                     amount,
                     share,
                     nx,
                     ny,
                     talus_cell);
      this->k.run_2d("mise_relax_apply",
                     nx,
                     ny,
                     this->z,
                     this->sed,
                     amount,
                     share,
                     this->z_tmp,
                     this->sed_tmp,
                     nx,
                     ny,
                     talus_cell);
      std::swap(this->z, this->z_tmp);
      std::swap(this->sed, this->sed_tmp);
    }
  }

  void erode_level(const LevelMaps  &maps,
                   const MiseParams &P,
                   int               nx,
                   int               ny,
                   float             share,
                   int               iterations,
                   uint32_t          seed,
                   float             zmin)
  {
    if (iterations <= 0 || share <= 0.f) return;

    const float dt = share / float(iterations);

    for (int it = 0; it < iterations; ++it)
    {
      this->drain(maps, nx, ny, P.receiver_exp, seed, P.talus / float(nx));
      this->incise(maps, P, nx, ny, dt);
      this->deposit(P, nx, ny, zmin);
      this->relax(nx, ny, P.sediment_talus / float(nx), P.sediment_relax_iters);
    }
  }
};

// outlet flags of a level: the borders and the optional outlet map
std::vector<uint8_t> outlet_flags(int nx, int ny, const Array *p_outlet)
{
  std::vector<uint8_t> flags(size_t(nx) * ny, 0);

  for (int x = 0; x < nx; ++x)
  {
    flags[x] = 1;
    flags[size_t(ny - 1) * nx + x] = 1;
  }
  for (int y = 0; y < ny; ++y)
  {
    flags[size_t(y) * nx] = 1;
    flags[size_t(y) * nx + nx - 1] = 1;
  }

  if (p_outlet)
    for (size_t i = 0; i < flags.size(); ++i)
      if (p_outlet->vector[i] > 0.5f) flags[i] = 1;

  return flags;
}

} // namespace

void hydraulic_mise(Array            &z,
                    const MiseParams &params,
                    const Array      *p_bedrock,
                    const Array      *p_erodibility,
                    const Array      *p_moisture_map,
                    const Array      *p_outlet,
                    Array            *p_sediment,
                    Array            *p_flow,
                    Array            *p_erosion_map,
                    Array            *p_deposition_map)
{
  if (!validate_non_empty(z)) return;
  if (!validate_finite(z)) return;
  if (p_bedrock && !validate_same_shape(z, *p_bedrock)) return;
  if (p_erodibility && !validate_same_shape(z, *p_erodibility)) return;
  if (p_moisture_map && !validate_same_shape(z, *p_moisture_map)) return;
  if (p_outlet && !validate_same_shape(z, *p_outlet)) return;

  const int nx = z.shape.x;
  const int ny = z.shape.y;
  const int n = nx * ny;

  if (nx < 3 || ny < 3) return;

  const Array z0 = z;
  const float zfloor = z0.min();

  // --- Same schedule of levels as the CPU version

  const float ratio = float(std::min(nx, ny)) /
                      float(std::max(params.base_res, 8));
  const int levels = 1 + std::clamp(
                             int(std::lround(std::log2(std::max(ratio, 1.f)))),
                             0,
                             9);
  const int run_levels = levels -
                         std::min(std::max(params.skip_finest, 0), levels - 1);

  // --- Data on the device

  Kernels    k;
  MiseSolver solver(k, n);

  cl::Buffer z_full = k.buffer<cl_float>(n);
  cl::Buffer sed_full = k.buffer<cl_float>(n);
  cl::Buffer z0_full = k.buffer<cl_float>(n);
  cl::Buffer level_before = k.buffer<cl_float>(n);

  Array sediment(z.shape);
  k.write(z_full, z.vector);
  k.write(z0_full, z.vector);
  k.write(sed_full, sediment.vector);

  LevelMaps  full;
  cl::Buffer none = k.buffer<cl_float>(1);

  auto upload_map = [&](const Array *p_map, cl::Buffer &b, bool &has_map)
  {
    has_map = p_map != nullptr;
    b = has_map ? k.buffer<cl_float>(n) : none;
    if (has_map) k.write(b, p_map->vector);
  };

  upload_map(p_erodibility, full.erodibility, full.has_erodibility);
  upload_map(p_moisture_map, full.rain, full.has_rain);
  upload_map(p_bedrock, full.bedrock, full.has_bedrock);
  full.outlet = k.buffer<cl_uchar>(n);
  k.write(full.outlet, outlet_flags(nx, ny, p_outlet));

  // --- Coarse to fine

  float share = 1.f - params.share_ratio;
  float iters = float(params.iters0);

  for (int l = 0; l < run_levels; ++l)
  {
    const int      f = 1 << (levels - 1 - l);
    const int      it = std::max(params.iters_min, int(std::lround(iters)));
    const int      lx = (nx + f - 1) / f;
    const int      ly = (ny + f - 1) / f;
    const uint32_t seed = params.seed * 7919u + 104729u * uint32_t(lx);
    const size_t   bytes = sizeof(float) * size_t(lx) * ly;

    if (f == 1)
    {
      k.copy(z_full, solver.z, bytes);
      k.copy(sed_full, solver.sed, bytes);

      solver.erode_level(full, params, nx, ny, share, it, seed, zfloor);

      if (params.antialias > 0.f)
        k.run_2d("mise_antialias",
                 nx,
                 ny,
                 z_full,
                 solver.z,
                 solver.z_tmp,
                 nx,
                 ny,
                 params.antialias,
                 zfloor);

      k.copy(params.antialias > 0.f ? solver.z_tmp : solver.z, z_full, bytes);
      k.copy(solver.sed, sed_full, bytes);
    }
    else
    {
      auto downsample = [&](const cl::Buffer &src, const cl::Buffer &dst)
      { k.run_2d("mise_downsample", lx, ly, src, dst, nx, ny, lx, ly); };

      auto downsample_map =
          [&](bool has_map, const cl::Buffer &src, cl::Buffer &dst)
      {
        dst = has_map ? k.buffer<cl_float>(size_t(lx) * ly) : none;
        if (has_map) downsample(src, dst);
      };

      LevelMaps maps = full;
      downsample_map(full.has_erodibility, full.erodibility, maps.erodibility);
      downsample_map(full.has_rain, full.rain, maps.rain);
      downsample_map(full.has_bedrock, full.bedrock, maps.bedrock);

      Array        outlet_l;
      const Array *p_outlet_l = nullptr;
      if (p_outlet)
      {
        outlet_l = p_outlet->resample_to_shape({lx, ly});
        p_outlet_l = &outlet_l;
      }
      maps.outlet = k.buffer<cl_uchar>(size_t(lx) * ly);
      k.write(maps.outlet, outlet_flags(lx, ly, p_outlet_l));

      downsample(z_full, solver.z);
      downsample(sed_full, solver.sed);
      k.run("fr_sub", lx * ly, solver.z, solver.sed, level_before, lx * ly);

      solver.erode_level(maps, params, lx, ly, share, it, seed, zfloor);

      k.run_2d("mise_upsample",
               nx,
               ny,
               solver.z,
               solver.sed,
               level_before,
               z_full,
               sed_full,
               z0_full,
               full.bedrock,
               lx,
               ly,
               nx,
               ny,
               int(full.has_bedrock),
               params.warp,
               cl_uint(seed),
               zfloor);
    }

    share *= params.share_ratio;
    iters *= params.iters_decay;
  }

  k.read(z_full, z.vector);
  k.read(sed_full, sediment.vector);

  // --- Fixed cells

  auto restore = [&](size_t i)
  {
    z.vector[i] = z0.vector[i];
    sediment.vector[i] = 0.f;
  };

  for (int x = 0; x < nx; ++x)
  {
    restore(size_t(x));
    restore(size_t(ny - 1) * nx + x);
  }
  for (int y = 0; y < ny; ++y)
  {
    restore(size_t(y) * nx);
    restore(size_t(y) * nx + nx - 1);
  }

  if (p_outlet)
    for (size_t i = 0; i < z.vector.size(); ++i)
      if (p_outlet->vector[i] > 0.5f) restore(i);

  if (p_bedrock) clamp_min(z, minimum(z0, *p_bedrock));

  if (params.extrapolate_border)
  {
    extrapolate_borders(z, 1, 0.9f);
    if (p_bedrock) z = maximum(z, *p_bedrock);
  }

  // --- Outputs

  if (p_flow)
  {
    // same network as the flow map of the CPU version: straighter than the one
    // used for the erosion (exponent 4)
    k.write(solver.z, z.vector);
    solver.drain(full, nx, ny, 4.f, params.seed, 1.f);

    p_flow->set_shape(z.shape);
    k.read(solver.area, p_flow->vector);
    *p_flow *= 1.f / float(n);
  }

  if (p_sediment) *p_sediment = sediment;

  if (p_erosion_map)
  {
    *p_erosion_map = z0 - z;
    clamp_min(*p_erosion_map, 0.f);
  }

  if (p_deposition_map)
  {
    *p_deposition_map = z - z0;
    clamp_min(*p_deposition_map, 0.f);
  }
}

void hydraulic_mise(Array            &z,
                    const Array      *p_mask,
                    const MiseParams &params,
                    const Array      *p_bedrock,
                    const Array      *p_erodibility,
                    const Array      *p_moisture_map,
                    const Array      *p_outlet,
                    Array            *p_sediment,
                    Array            *p_flow,
                    Array            *p_erosion_map,
                    Array            *p_deposition_map)
{
  if (!validate_non_empty(z)) return;
  if (p_mask && !validate_same_shape(z, *p_mask)) return;

  Array z_f = z;
  gpu::hydraulic_mise(z_f,
                      params,
                      p_bedrock,
                      p_erodibility,
                      p_moisture_map,
                      p_outlet,
                      p_sediment,
                      p_flow,
                      p_erosion_map,
                      p_deposition_map);

  if (!p_mask)
  {
    z = z_f;
    return;
  }

  z = lerp(z, z_f, *p_mask);

  if (p_sediment) *p_sediment *= (*p_mask);
  if (p_erosion_map) *p_erosion_map *= (*p_mask);
  if (p_deposition_map) *p_deposition_map *= (*p_mask);
}

} // namespace hmap::gpu
