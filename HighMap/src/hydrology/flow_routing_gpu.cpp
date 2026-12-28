/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
 * Public License. The full license is in the file LICENSE, distributed with
 * this software. */
#include <utility>

#include "highmap/internal/gpu_flow_routing.hpp"

namespace hmap::gpu
{

FlowRouter::FlowRouter(Kernels &kernels, int n) : k(kernels)
{
  this->rcv = this->k.buffer<cl_int>(n);
  this->root = this->k.buffer<cl_int>(n);
  this->jump = this->k.buffer<cl_int>(n);
  this->zf = this->k.buffer<cl_float>(n);
  this->wet = this->k.buffer<cl_uchar>(n);
  this->lake = this->k.buffer<cl_int>(n);
  this->pits = this->k.buffer<cl_int>(n);
  this->chain = this->k.buffer<cl_int2>(n);

  this->mask = this->k.buffer<cl_uchar>(n);
  this->ndon = this->k.buffer<cl_int>(n);
  this->arrived = this->k.buffer<cl_int>(n);
  this->spill_head = this->k.buffer<cl_int>(n);

  // used by the pits only, not at the same time
  this->comp = this->k.buffer<cl_int>(n);
  this->next = this->k.buffer<cl_int>(n);
  this->best_w = this->k.buffer<cl_uint>(n);
  this->best_e = this->k.buffer<cl_uint>(n);
  this->pass_key = this->k.buffer<cl_uint>(n);
  this->chain_tmp = this->k.buffer<cl_int2>(n);
  this->spill_next = this->next;

  this->flag = this->k.buffer<cl_int>(1);
  this->count = this->k.buffer<cl_int>(1);
}

// The pointers move by up to 16 links per pass: 3 passes are enough for most
// grids, the flag is then read after each pass.
void FlowRouter::jump_pointers(const cl::Buffer &ptr, int n)
{
  for (int it = 0; it < 32; ++it)
  {
    if (it >= 2) this->k.set_int(this->flag, 0);
    this->k.run("fr_jump", n, ptr, this->flag, n);
    if (it >= 2 && this->k.read_int(this->flag) == 0) return;
  }
}

void FlowRouter::jump_pointers_list(const cl::Buffer &ptr)
{
  for (int it = 0; it < 32; ++it)
  {
    this->k.set_int(this->flag, 0);
    this->k.run("fr_jump_list",
                this->npits,
                this->pits,
                ptr,
                this->flag,
                this->npits);
    if (this->k.read_int(this->flag) == 0) return;
  }
}

void FlowRouter::route(const cl::Buffer &z,
                       const cl::Buffer &outlet,
                       int               nx,
                       int               ny)
{
  const int n = nx * ny;

  // --- basins

  this->k.run_2d("fr_receivers_steepest",
                 nx,
                 ny,
                 z,
                 outlet,
                 this->rcv,
                 this->root,
                 nx,
                 ny);
  this->jump_pointers(this->root, n);

  this->k.set_int(this->count, 0);
  this->k.run("fr_list_pits",
              n,
              this->root,
              outlet,
              this->comp,
              this->jump,
              this->pits,
              this->count,
              n);
  this->npits = this->k.read_int(this->count);

  // --- lowest passes: the number of components is at least halved each time

  int remaining = this->npits;

  for (int it = 0; it < 40 && remaining > 0; ++it)
  {
    this->k.run("fr_pass_reset",
                this->npits,
                this->pits,
                this->best_w,
                this->best_e,
                this->npits);

    for (int mode = 0; mode < 2; ++mode)
      this->k.run_2d("fr_pass_find",
                     nx,
                     ny,
                     z,
                     this->root,
                     this->comp,
                     this->best_w,
                     this->best_e,
                     nx,
                     ny,
                     mode);

    this->k.run("fr_pass_link",
                this->npits,
                this->pits,
                this->root,
                this->comp,
                this->best_w,
                this->best_e,
                this->next,
                this->jump,
                this->pass_key,
                this->npits,
                nx);
    this->jump_pointers_list(this->next);

    this->k.set_int(this->count, 0);
    this->k.run("fr_pass_merge",
                this->npits,
                this->pits,
                this->next,
                this->comp,
                this->count,
                this->npits);

    const int previous = remaining;
    remaining = this->k.read_int(this->count);

    // grid without outlet: the last component has nowhere to drain
    if (remaining == previous) break;
  }

  // --- level of the lakes

  this->k.run("fr_chain_init",
              this->npits,
              this->pits,
              this->root,
              this->jump,
              outlet,
              this->pass_key,
              this->chain,
              this->npits);

  for (int it = 0; it < 32 && this->npits > 0; ++it)
  {
    this->k.set_int(this->flag, 0);
    this->k.run("fr_chain_double",
                this->npits,
                this->pits,
                this->chain,
                this->chain_tmp,
                this->flag,
                this->npits);
    std::swap(this->chain, this->chain_tmp);
    if (this->k.read_int(this->flag) == 0) break;
  }

  this->k.run("fr_fill",
              n,
              z,
              outlet,
              this->root,
              this->chain,
              this->zf,
              this->wet,
              n);

  this->k.run("fr_lake_init",
              this->npits,
              this->pits,
              this->root,
              this->jump,
              this->zf,
              this->wet,
              this->lake,
              this->npits);
  if (this->npits > 0) this->jump_pointers_list(this->lake);
}

void FlowRouter::find_donors(int nx, int ny)
{
  this->k.run_2d("fr_donors",
                 nx,
                 ny,
                 this->rcv,
                 this->mask,
                 this->ndon,
                 this->arrived,
                 this->spill_head,
                 nx,
                 ny);
  this->k.run("fr_donors_spill",
              this->npits,
              this->pits,
              this->rcv,
              this->ndon,
              this->spill_head,
              this->spill_next,
              this->npits,
              nx);
}

} // namespace hmap::gpu
