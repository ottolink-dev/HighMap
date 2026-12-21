/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file communicator.hpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @copyright Copyright (c) 2026
 */
#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "highmap/core/communicator_interface.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/tile_storage.hpp"

namespace hmap
{

struct VirtualArray;

// =====================================
// Sequential Tile Communicator
// =====================================

/**
 * @brief Communicator for single-threaded sequential tile traversal. Supports
 * cooperative execution so iterative collective calls (sync_overlap_buffers,
 * all_reduce, all_union, barrier) synchronize across all tiles.
 */
class SequentialTileComm final : public ICommunicator
{
public:
  explicit SequentialTileComm(int total_tiles, int halo = 0);
  SequentialTileComm(const VirtualArray             &ref_va,
                     const std::function<void(int)> &on_suspend_rank = nullptr,
                     const std::function<void(int)> &on_resume_rank = nullptr,
                     bool                            use_disk_sync = true);

  float              all_reduce(float local_val, ReduceOp op) override;
  std::vector<float> all_union(const std::vector<float> &local_vals) override;
  void               barrier() override;
  int                rank() const override;
  int                size() const override;
  void               sync_overlap_buffers(
                    Array        &local_tile,
                    const UvTile &region,
                    SyncOperation op = SyncOperation::SmoothBlend) override;

  float get_accumulated_value(size_t seq = 0) const;
  void  next_tile(int tile_idx);
  void  run_cooperative_tiles(
       const std::function<void(const UvTile &, ICommunicator &)> &dispatcher);

  // Per-thread communicator proxy used when running in threaded cooperative
  // mode
  class TileProxyComm final : public ICommunicator
  {
  public:
    TileProxyComm(SequentialTileComm &parent, int rank);

    float              all_reduce(float local_val, ReduceOp op) override;
    std::vector<float> all_union(const std::vector<float> &local_vals) override;
    void               barrier() override;
    int                rank() const override;
    int                size() const override;
    void               sync_overlap_buffers(
                      Array        &local_tile,
                      const UvTile &region,
                      SyncOperation op = SyncOperation::SmoothBlend) override;

  private:
    SequentialTileComm &parent;
    int                 my_rank;
    size_t              reduce_seq = 0;
    size_t              union_seq = 0;
    size_t              barrier_seq = 0;
    size_t              sync_seq = 0;
  };

private:
  int                             total_tiles = 1;
  int                             current_tile_idx = 0;
  int                             halo = 0;
  int                             grid_nx = 1;
  size_t                          call_sequence = 0;
  size_t                          sync_sequence = 0;
  size_t                          union_sequence = 0;
  std::vector<float>              accumulators;
  std::vector<bool>               initialized;
  std::vector<ReduceOp>           reduce_ops;
  std::vector<std::vector<float>> union_accumulators;

  const VirtualArray           *p_ref_va = nullptr;
  std::function<void(int)>      on_suspend_rank;
  std::function<void(int)>      on_resume_rank;
  bool                          use_disk_sync = true;
  std::unique_ptr<VirtualArray> sync_va;
  std::vector<Array *>          registered_tiles;
  bool                          sync_shape_mismatch = false;
  SyncOperation                 pending_sync_op = SyncOperation::SmoothBlend;
  void                         *p_thread_scheduler = nullptr;

  // Boundary edge buffers for non-cooperative fallback
  std::vector<std::unordered_map<TileKey, std::vector<float>, TileKeyHash>>
      east_edges;
  std::vector<std::unordered_map<TileKey, std::vector<float>, TileKeyHash>>
      south_edges;
};

// =====================================
// Threaded Collective State & Communicator
// =====================================

/**
 * @brief Shared synchronization state for multi-threaded tile communication.
 */
class ThreadedCollectiveState
{
public:
  explicit ThreadedCollectiveState(int num_threads);

  void               abort(std::exception_ptr exp);
  float              all_reduce(size_t seq, float val, ReduceOp op);
  std::vector<float> all_union(size_t seq, const std::vector<float> &vals);
  void               barrier(size_t seq);
  std::exception_ptr get_exception() const;
  int                get_total_threads() const;

  void          register_tile(int tile_idx, Array *tile, const UvTile &region);
  Array        *get_registered_tile(int tile_idx) const;
  const UvTile *get_registered_region(int tile_idx) const;

private:
  struct ReduceSlot
  {
    float  value = 0.f;
    int    remaining = 0;
    size_t ready_seq = std::numeric_limits<size_t>::max();
  };

  struct UnionSlot
  {
    std::vector<float> values;
    int                remaining = 0;
    size_t             ready_seq = std::numeric_limits<size_t>::max();
  };

  struct BarrierSlot
  {
    int    remaining = 0;
    size_t ready_seq = std::numeric_limits<size_t>::max();
  };

  mutable std::mutex           mtx;
  std::condition_variable      cv;
  int                          total_threads;
  bool                         aborted = false;
  std::exception_ptr           first_exception = nullptr;
  std::array<ReduceSlot, 2>    reduce_slots;
  std::array<UnionSlot, 2>     union_slots;
  std::array<BarrierSlot, 2>   barrier_slots;
  std::vector<Array *>         registered_tiles;
  std::vector<UvTile>          registered_regions;
};

/**
 * @brief Thread-local communicator proxy connected to a
 * ThreadedCollectiveState.
 */
class ThreadedTileComm final : public ICommunicator
{
public:
  ThreadedTileComm(std::shared_ptr<ThreadedCollectiveState> state,
                   int                                      thread_rank,
                   int                                      total_size,
                   int                                      grid_nx = 1);

  float              all_reduce(float local_val, ReduceOp op) override;
  std::vector<float> all_union(const std::vector<float> &local_vals) override;
  void               barrier() override;
  int                rank() const override;
  int                size() const override;
  void               sync_overlap_buffers(
                    Array        &local_tile,
                    const UvTile &region,
                    SyncOperation op = SyncOperation::SmoothBlend) override;

private:
  std::shared_ptr<ThreadedCollectiveState> state;
  int                                      thread_rank;
  int                                      total_size;
  int                                      grid_nx;
  size_t                                   reduce_sequence = 0;
  size_t                                   union_sequence = 0;
  size_t                                   barrier_sequence = 0;
};

} // namespace hmap
