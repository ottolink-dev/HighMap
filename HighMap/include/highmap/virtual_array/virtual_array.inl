/* Copyright (c) 2025 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */
#pragma once

struct TileAccess
{
  std::vector<const VirtualArray *> inputs;
  std::vector<VirtualArray *>       outputs;

  // reference virtual array used to get shape, tiling, etc. for all other VAs
  const VirtualArray *ref_va() const
  {
    for (const auto *va : this->outputs)
      if (va) return va;

    for (const auto *va : this->inputs)
      if (va) return va;

    return nullptr;
  }
};

struct TilePinGuard
{
  std::vector<std::pair<TileStorage *, UvTile>> pinned;

  void add(TileStorage *storage, const UvTile &region)
  {
    this->pinned.emplace_back(storage, region);
  }

  ~TilePinGuard()
  {
    for (auto it = this->pinned.rbegin(); it != this->pinned.rend(); ++it)
    {
      if (it->first) it->first->release_tile(it->second);
    }
  }

  TilePinGuard() = default;
  TilePinGuard(const TilePinGuard &) = delete;
  TilePinGuard &operator=(const TilePinGuard &) = delete;
};

template <typename Func>
void for_each_tile(const TileAccess &access, Func &&func, const ComputeMode &cm)
{
  HMAP_PROFILE_ZONE("HighMap::for_each_tile");
  if (access.outputs.empty() && access.inputs.empty())
  {
    hmap::log::error("no input or output VirtualArray");
    return;
  }

  const VirtualArray *ref_va = access.ref_va();
  if (!ref_va || ref_va->empty() || !ref_va->storage) return;
  if (ref_va->tile_shape.x <= 0 || ref_va->tile_shape.y <= 0) return;

  HMAP_PROFILE_TEXT(to_string(cm.mode) +
                    " shape=" + std::to_string(ref_va->shape.x) + "x" +
                    std::to_string(ref_va->shape.y) +
                    " tile=" + std::to_string(ref_va->tile_shape.x) + "x" +
                    std::to_string(ref_va->tile_shape.y));

  // --- validate compatibility

  auto check = [&](const VirtualArray *va)
  {
    if (!va) return true;
    return va->storage != nullptr && va->shape == ref_va->shape &&
           va->tile_shape == ref_va->tile_shape && va->halo == ref_va->halo;
  };

  for (auto *va : access.inputs)
    if (!check(va))
    {
      hmap::log::error("Incompatible input VirtualArray");
      return;
    }

  for (auto *va : access.outputs)
    if (!check(va))
    {
      hmap::log::error("Incompatible output VirtualArray");
      return;
    }

  const size_t n_tiles = static_cast<size_t>(ref_va->get_ntiles());
  bool         low_mem_storage = false;

  for (auto *va : access.inputs)
    if (va && va->storage && va->storage->max_live_tiles() < n_tiles)
      low_mem_storage = true;

  for (auto *va : access.outputs)
    if (va && va->storage && va->storage->max_live_tiles() < n_tiles)
      low_mem_storage = true;

  ForEachMode effective_mode = cm.mode;
  if (effective_mode == ForEachMode::VA_DISTRIBUTED && low_mem_storage)
  {
    effective_mode = ForEachMode::VA_SEQUENTIAL;
  }

  constexpr bool uses_comm =
      std::is_invocable_v<Func,
                          const std::vector<const Array *> &,
                          std::vector<Array *> &,
                          const UvTile &,
                          ICommunicator &>;

  if (effective_mode == ForEachMode::VA_SEQUENTIAL && uses_comm && n_tiles > 1)
  {
    if (!low_mem_storage)
    {
      // RAM / FULL storage: keep tiles pinned in place with no copies or disk
      // staging
      SequentialTileComm comm(*ref_va, nullptr, nullptr, false);

      comm.run_cooperative_tiles(
          [&](const UvTile &region, ICommunicator &c)
          {
            HMAP_PROFILE_ZONE("HighMap::tile");
            std::vector<const Array *> in_tiles;
            std::vector<Array *>       out_tiles;
            in_tiles.reserve(access.inputs.size());
            out_tiles.reserve(access.outputs.size());

            TilePinGuard pin_guard;
            pin_guard.pinned.reserve(access.inputs.size() +
                                     access.outputs.size());

            for (auto *va : access.inputs)
            {
              if (va)
              {
                const Array &tile = va->storage->get_tile_readonly(region);
                pin_guard.add(va->storage.get(), region);
                in_tiles.push_back(&tile);
              }
              else
              {
                in_tiles.push_back(nullptr);
              }
            }

            for (auto *va : access.outputs)
            {
              if (va)
              {
                Array &tile = va->storage->get_tile(region);
                pin_guard.add(va->storage.get(), region);
                out_tiles.push_back(&tile);
              }
              else
              {
                out_tiles.push_back(nullptr);
              }
            }

            if constexpr (uses_comm)
            {
              func(in_tiles, out_tiles, region, c);
            }
          });
    }
    else
    {
      std::vector<std::vector<Array>> in_tiles_val(
          n_tiles,
          std::vector<Array>(access.inputs.size()));
      std::vector<std::vector<Array>> out_tiles_val(
          n_tiles,
          std::vector<Array>(access.outputs.size()));

      std::vector<std::vector<const Array *>> in_tiles_per_rank(
          n_tiles,
          std::vector<const Array *>(access.inputs.size(), nullptr));
      std::vector<std::vector<Array *>> out_tiles_per_rank(
          n_tiles,
          std::vector<Array *>(access.outputs.size(), nullptr));
      std::vector<UvTile> regions_per_rank(n_tiles);

      for (size_t r = 0; r < n_tiles; ++r)
      {
        for (size_t i = 0; i < access.inputs.size(); ++i)
          if (access.inputs[i]) in_tiles_per_rank[r][i] = &in_tiles_val[r][i];

        for (size_t i = 0; i < access.outputs.size(); ++i)
          if (access.outputs[i])
            out_tiles_per_rank[r][i] = &out_tiles_val[r][i];
      }

      auto acquire_rank = [&](int rank, const UvTile &region)
      {
        HMAP_PROFILE_ZONE("HighMap::tile.acquire");
        regions_per_rank[rank] = region;

        for (size_t i = 0; i < access.inputs.size(); ++i)
        {
          if (auto *va = access.inputs[i])
          {
            in_tiles_val[rank][i] = va->storage->get_tile_readonly(region);
            va->storage->release_tile(region);
          }
        }

        for (size_t i = 0; i < access.outputs.size(); ++i)
        {
          if (auto *va = access.outputs[i])
          {
            out_tiles_val[rank][i] = va->storage->get_tile(region);
            va->storage->release_tile(region);
          }
        }
      };

      auto release_rank = [&](int rank)
      {
        HMAP_PROFILE_ZONE("HighMap::tile.release");
        const UvTile &region = regions_per_rank[rank];

        for (size_t i = 0; i < access.inputs.size(); ++i)
        {
          if (access.inputs[i])
            std::vector<float>().swap(in_tiles_val[rank][i].vector);
        }

        for (size_t i = 0; i < access.outputs.size(); ++i)
        {
          if (auto *va = access.outputs[i])
          {
            if (!out_tiles_val[rank][i].vector.empty())
            {
              va->storage->put_tile(region, std::move(out_tiles_val[rank][i]));
            }
            std::vector<float>().swap(out_tiles_val[rank][i].vector);
          }
        }
      };

      auto on_suspend = [&](int rank) { release_rank(rank); };

      auto on_resume = [&](int rank)
      { acquire_rank(rank, regions_per_rank[rank]); };

      SequentialTileComm comm(*ref_va, on_suspend, on_resume, true);

      comm.run_cooperative_tiles(
          [&](const UvTile &region, ICommunicator &c)
          {
            HMAP_PROFILE_ZONE("HighMap::tile");
            const int rank = c.rank();
            acquire_rank(rank, region);

            if constexpr (uses_comm)
            {
              func(in_tiles_per_rank[rank],
                   out_tiles_per_rank[rank],
                   region,
                   c);
            }

            release_rank(rank);
          });
    }
  }
  else
  {
    // --- region dispatcher for tiled computations

    auto region_dispatcher = [&](const UvTile &region, ICommunicator &comm)
    {
      HMAP_PROFILE_ZONE("HighMap::tile");
      std::vector<const Array *> in_tiles;
      std::vector<Array *>       out_tiles;

      in_tiles.reserve(access.inputs.size());
      out_tiles.reserve(access.outputs.size());

      TilePinGuard pin_guard;
      pin_guard.pinned.reserve(access.inputs.size() + access.outputs.size());

      {
        HMAP_PROFILE_ZONE("HighMap::tile.acquire");
        for (auto *va : access.inputs)
        {
          if (va)
          {
            const Array &tile = va->storage->get_tile_readonly(region);
            pin_guard.add(va->storage.get(), region);
            in_tiles.push_back(&tile);
          }
          else
          {
            in_tiles.push_back(nullptr);
          }
        }

        for (auto *va : access.outputs)
        {
          if (va)
          {
            Array &tile = va->storage->get_tile(region);
            pin_guard.add(va->storage.get(), region);
            out_tiles.push_back(&tile);
          }
          else
          {
            out_tiles.push_back(nullptr);
          }
        }
      }
      {
        HMAP_PROFILE_ZONE("HighMap::tile.algorithm");
        if constexpr (uses_comm)
        {
          func(in_tiles, out_tiles, region, comm);
        }
        else
        {
          func(in_tiles, out_tiles, region);
        }
      }
      // pin_guard releases all acquired tiles on exit
    };

    // reuse existing modes
    if (effective_mode != ForEachMode::VA_SINGLE_ARRAY && n_tiles == 1)
    {
      UvTile region = ref_va->tile_region_from_tile_coords(0, 0);
      region_dispatcher(region, SingleArrayComm::instance());
    }
    else
    {
      switch (effective_mode)
      {
      case ForEachMode::VA_SEQUENTIAL:
        sequential_tile_loop(*ref_va, region_dispatcher);
        break;
      case ForEachMode::VA_DISTRIBUTED:
        if constexpr (uses_comm)
          distributed_tile_loop(*ref_va, region_dispatcher);
        else
          distributed_tile_loop_no_comm(*ref_va, region_dispatcher);
        break;
      case ForEachMode::VA_SINGLE_ARRAY:
        single_array_compute(access, func, cm.stride);
        break;
      }
    }
  }

  if (cm.trim_storage)
  {
    HMAP_PROFILE_ZONE("HighMap::trim_storage");
    for (auto *va : access.inputs)
      if (va) va->trim_storage();
    for (auto *va : access.outputs)
      if (va) va->trim_storage();
  }
}

// const
template <typename Func>
void for_each_tile(const VirtualArray &va, Func &&func, const ComputeMode &cm)
{
  TileAccess acc;
  acc.inputs = {&va};

  constexpr bool uses_comm =
      std::is_invocable_v<Func,
                          const Array &,
                          const UvTile &,
                          ICommunicator &> ||
      std::is_invocable_v<Func, const Array &, ICommunicator &>;

  if constexpr (uses_comm)
  {
    for_each_tile(
        acc,
        [&](const std::vector<const Array *> &in,
            std::vector<Array *> &,
            const UvTile  &region,
            ICommunicator &comm)
        {
          if constexpr (std::is_invocable_v<Func,
                                            const Array &,
                                            const UvTile &,
                                            ICommunicator &>)
          {
            func(*in[0], region, comm);
          }
          else
          {
            func(*in[0], comm);
          }
        },
        cm);
  }
  else
  {
    for_each_tile(
        acc,
        [&](const std::vector<const Array *> &in,
            std::vector<Array *> &,
            const UvTile &region) { func(*in[0], region); },
        cm);
  }
}

// no-const
template <typename Func>
void for_each_tile(VirtualArray &va, Func &&func, const ComputeMode &cm)
{
  TileAccess acc;
  acc.outputs = {&va};

  constexpr bool uses_comm =
      std::is_invocable_v<Func, Array &, const UvTile &, ICommunicator &> ||
      std::is_invocable_v<Func, Array &, ICommunicator &>;

  if constexpr (uses_comm)
  {
    for_each_tile(
        acc,
        [&](const std::vector<const Array *> &,
            std::vector<Array *> &out,
            const UvTile         &region,
            ICommunicator        &comm)
        {
          if constexpr (std::is_invocable_v<Func,
                                            Array &,
                                            const UvTile &,
                                            ICommunicator &>)
          {
            func(*out[0], region, comm);
          }
          else
          {
            func(*out[0], comm);
          }
        },
        cm);
  }
  else
  {
    for_each_tile(
        acc,
        [&](const std::vector<const Array *> &,
            std::vector<Array *> &out,
            const UvTile         &region) { func(*out[0], region); },
        cm);
  }
}

template <typename Func>
void for_each_tile(const std::vector<const VirtualArray *> &inputs,
                   const std::vector<VirtualArray *>       &outputs,
                   Func                                   &&func,
                   const ComputeMode                       &cm)
{
  TileAccess acc;
  acc.inputs = inputs;
  acc.outputs = outputs;

  constexpr bool uses_comm =
      std::is_invocable_v<Func,
                          const std::vector<const Array *> &,
                          std::vector<Array *> &,
                          const UvTile &,
                          ICommunicator &>;

  if constexpr (uses_comm)
  {
    for_each_tile(
        acc,
        [&](const std::vector<const Array *> &in,
            std::vector<Array *>             &out,
            const UvTile                     &region,
            ICommunicator &comm) { func(in, out, region, comm); },
        cm);
  }
  else
  {
    for_each_tile(
        acc,
        [&](const std::vector<const Array *> &in,
            std::vector<Array *>             &out,
            const UvTile &region) { func(in, out, region); },
        cm);
  }
}

// --- COMPUTE

template <typename RegionDispatcher>
void sequential_tile_loop(const VirtualArray &ref_va,
                          RegionDispatcher  &&dispatcher)
{
  const int nx = ceil_div(ref_va.shape.x, ref_va.tile_shape.x);
  const int ny = ceil_div(ref_va.shape.y, ref_va.tile_shape.y);
  const int n_tiles = nx * ny;

  SequentialTileComm comm(n_tiles, ref_va.halo);

  int tile_idx = 0;
  for (int ty = 0; ty < ny; ++ty)
    for (int tx = 0; tx < nx; ++tx)
    {
      comm.next_tile(tile_idx++);
      UvTile region = ref_va.tile_region_from_tile_coords(tx, ty);
      dispatcher(region, comm);
    }
}

template <typename RegionDispatcher>
void distributed_tile_loop_no_comm(const VirtualArray &ref_va,
                                   RegionDispatcher  &&dispatcher)
{
  HMAP_PROFILE_ZONE("HighMap::distributed_tile_loop_no_comm");
  const int nx = ceil_div(ref_va.shape.x, ref_va.tile_shape.x);
  const int ny = ceil_div(ref_va.shape.y, ref_va.tile_shape.y);
  const int ntasks = nx * ny;

  if (ntasks <= 0) return;

  if (ntasks == 1)
  {
    UvTile region = ref_va.tile_region_from_tile_coords(0, 0);
    dispatcher(region, SingleArrayComm::instance());
    return;
  }

  std::mutex         exc_mtx;
  std::exception_ptr first_exc = nullptr;

#pragma omp parallel for schedule(dynamic)
  for (int t = 0; t < ntasks; ++t)
  {
    try
    {
      ConcurrentTileScope tile_scope;

      const int ty = t / nx;
      const int tx = t % nx;

      UvTile region = ref_va.tile_region_from_tile_coords(tx, ty);
      dispatcher(region, SingleArrayComm::instance());
    }
    catch (...)
    {
      std::lock_guard<std::mutex> lock(exc_mtx);
      if (!first_exc) first_exc = std::current_exception();
    }
  }

  if (first_exc) std::rethrow_exception(first_exc);
}

template <typename RegionDispatcher>
void distributed_tile_loop(const VirtualArray &ref_va,
                           RegionDispatcher  &&dispatcher,
                           int /*nthreads*/ = 0)
{
  HMAP_PROFILE_ZONE("HighMap::distributed_tile_loop");
  const int nx = ceil_div(ref_va.shape.x, ref_va.tile_shape.x);
  const int ny = ceil_div(ref_va.shape.y, ref_va.tile_shape.y);
  const int ntasks = nx * ny;

  if (ntasks <= 0) return;

  if (ntasks == 1)
  {
    UvTile region = ref_va.tile_region_from_tile_coords(0, 0);
    dispatcher(region, SingleArrayComm::instance());
    return;
  }

  // Enforce ntasks == nthreads (1-to-1 mapping like MPI ranks) to avoid
  // deadlocks across unequal task assignment during collective synchronization
  const int nthreads = ntasks;

  auto collective_state = std::make_shared<ThreadedCollectiveState>(nthreads);

  std::vector<std::thread> threads;
  threads.reserve(nthreads);

  auto worker = [&](int thread_id)
  {
    try
    {
      // the tiles are computed side by side: the algorithms should not start
      // their own teams of threads from here
      ConcurrentTileScope tile_scope;

      ThreadedTileComm comm(collective_state, thread_id, ntasks, nx);

      const int ty = thread_id / nx;
      const int tx = thread_id % nx;

      UvTile region = ref_va.tile_region_from_tile_coords(tx, ty);
      dispatcher(region, comm);
    }
    catch (...)
    {
      collective_state->abort(std::current_exception());
    }
  };

  struct ThreadJoinGuard
  {
    std::vector<std::thread>                 &threads;
    std::shared_ptr<ThreadedCollectiveState> &state;
    bool                                      aborted_launch = true;

    ~ThreadJoinGuard()
    {
      if (this->aborted_launch) this->state->abort(std::current_exception());

      for (auto &t : this->threads)
      {
        if (t.joinable()) t.join();
      }
    }
  };

  // one thread per tile rather than std::async: the tiles waiting for each
  // other at a collective operation must all be running, and the thread pool
  // behind std::async on Windows is slow to grow once its threads are all
  // waiting
  {
    ThreadJoinGuard join_guard{threads, collective_state, true};

    for (int t = 0; t < nthreads; ++t)
      threads.emplace_back(worker, t);

    join_guard.aborted_launch = false;
  }

  if (auto exp = collective_state->get_exception()) std::rethrow_exception(exp);
}

template <typename Func>
void single_array_compute(const TileAccess &access, Func &&func, int stride = 1)
{
  HMAP_PROFILE_ZONE("HighMap::single_array");
  const VirtualArray *ref_va = access.ref_va();
  if (!ref_va || ref_va->empty() || !ref_va->storage) return;

  // create temporary arrays
  std::vector<Array> arrays_in;
  std::vector<Array> arrays_out;
  arrays_in.reserve(access.inputs.size());
  arrays_out.reserve(access.outputs.size());

  // force a CPU mode for data gathering operations
  const size_t n_tiles = static_cast<size_t>(ref_va->get_ntiles());
  bool         low_mem_storage = false;

  for (auto *va : access.inputs)
    if (va && va->storage && va->storage->max_live_tiles() < n_tiles)
      low_mem_storage = true;

  for (auto *va : access.outputs)
    if (va && va->storage && va->storage->max_live_tiles() < n_tiles)
      low_mem_storage = true;

  const ComputeMode cm_local = {.mode = low_mem_storage
                                            ? ForEachMode::VA_SEQUENTIAL
                                            : ForEachMode::VA_DISTRIBUTED,
                                .trim_storage = false};

  glm::ivec2 shape_wrk = ref_va->shape;

  if (stride > 1)
  {
    int nx = std::max(2, int(ref_va->shape.x / float(stride)));
    int ny = std::max(2, int(ref_va->shape.y / float(stride)));
    shape_wrk = glm::ivec2(nx, ny);
  }

  {
    HMAP_PROFILE_ZONE("HighMap::single_array.gather");
    auto gather = [&](const VirtualArray *va)
    {
      if (!va) return Array();

      // to_array already owns its snapshot. Same-shape resampling would only
      // copy that entire buffer before the temporary is discarded.
      if (va->shape == shape_wrk) return va->to_array(cm_local);

      // Keep Array's pixel-centered interpolation for reduced/mixed shapes:
      // to_array(shape_wrk) uses different sampling coordinates and tile halos.
      return va->to_array(cm_local).resample_to_shape(shape_wrk);
    };

    struct GatheredRef
    {
      const VirtualArray *va;
      bool                is_input;
      size_t              index;
    };
    std::vector<GatheredRef> gathered;
    gathered.reserve(access.inputs.size() + access.outputs.size());

    auto gather_dedup = [&](const VirtualArray *va, bool is_input, size_t idx)
    {
      if (!va) return Array();

      for (const auto &ref : gathered)
      {
        if (ref.va == va)
        {
          // Preserve independent snapshots without re-reading/resampling
          return ref.is_input ? arrays_in[ref.index] : arrays_out[ref.index];
        }
      }

      gathered.push_back({va, is_input, idx});
      return gather(va);
    };

    for (size_t i = 0; i < access.inputs.size(); ++i)
      arrays_in.push_back(gather_dedup(access.inputs[i], true, i));

    // Outputs are independent snapshots too: callbacks may read their existing
    // values, and an output may alias an input or another output slot.
    for (size_t i = 0; i < access.outputs.size(); ++i)
      arrays_out.push_back(gather_dedup(access.outputs[i], false, i));
  }
  // create pointer vector for user func
  std::vector<const Array *> in_tiles;
  std::vector<Array *>       out_tiles;
  in_tiles.reserve(access.inputs.size());
  out_tiles.reserve(access.outputs.size());

  for (size_t i = 0; i < access.inputs.size(); ++i)
    in_tiles.push_back(access.inputs[i] ? &arrays_in[i] : nullptr);

  for (size_t i = 0; i < access.outputs.size(); ++i)
    out_tiles.push_back(access.outputs[i] ? &arrays_out[i] : nullptr);

  // call user operation
  const UvTile va_region = UvTile(TileKey(),
                                  UvRect::unit(),
                                  shape_wrk,
                                  {0, 0, 0, 0},
                                  ref_va->shape,
                                  ref_va->shape,
                                  {1, 1});

  {
    HMAP_PROFILE_ZONE("HighMap::single_array.algorithm");
    if constexpr (std::is_invocable_v<Func,
                                      const std::vector<const Array *> &,
                                      std::vector<Array *> &,
                                      const UvTile &,
                                      ICommunicator &>)
    {
      func(in_tiles, out_tiles, va_region, SingleArrayComm::instance());
    }
    else
    {
      func(in_tiles, out_tiles, va_region);
    }
  }

  {
    HMAP_PROFILE_ZONE("HighMap::single_array.scatter");
    // copy back to VirtualArrays (only outputs; last occurrence wins)
    for (size_t i = 0; i < access.outputs.size(); ++i)
    {
      if (!access.outputs[i]) continue;

      bool overwritten_later = false;
      for (size_t k = i + 1; k < access.outputs.size(); ++k)
      {
        if (access.outputs[k] == access.outputs[i])
        {
          overwritten_later = true;
          break;
        }
      }

      if (overwritten_later) continue;

      if (shape_wrk != ref_va->shape)
        access.outputs[i]->from_array_bicubic(arrays_out[i], cm_local);
      else
        access.outputs[i]->from_array(arrays_out[i], cm_local);
    }
  }
}

template <typename Func>
void for_each_cell(VirtualArray &va, Func &&func, const ComputeMode &cm)
{
  for_each_tile(
      va,
      [&](Array &tile, const UvTile &region)
      {
        for (int j = 0; j < region.shape.y; ++j)
          for (int i = 0; i < region.shape.x; ++i)
            func(tile(i, j), i, j, region);
      },
      cm);
}
