/* Copyright (c) 2026 Otto Link. Distributed under the terms of the GNU General
   Public License. The full license is in the file LICENSE, distributed with
   this software. */

/**
 * @file communicator.cpp
 * @author Otto Link (otto.link.bv@gmail.com)
 * @copyright Copyright (c) 2026
 */

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "highmap/array.hpp"
#include "highmap/internal/overlap_sync.hpp"
#include "highmap/logger.hpp"
#include "highmap/math/core.hpp"
#include "highmap/spatial/uv_tile.hpp"
#include "highmap/virtual_array/communicator.hpp"
#include "highmap/virtual_array/virtual_array.hpp"

namespace hmap
{

namespace
{

void sort_unique_floats(std::vector<float> &values)
{
  std::sort(values.begin(),
            values.end(),
            [](float a, float b)
            {
              if (std::isnan(a)) return false;
              if (std::isnan(b)) return true;
              return a < b;
            });

  auto last = std::unique(values.begin(),
                          values.end(),
                          [](float a, float b)
                          {
                            if (std::isnan(a) && std::isnan(b)) return true;
                            return a == b;
                          });
  values.erase(last, values.end());
}

/**
 * @brief Thread-safe sequential barrier that guarantees at most one tile thread
 * executes at any given instant, allowing tiles to cooperatively synchronize
 * collective operations (all_reduce, all_union, barrier, sync_overlap_buffers)
 * and optionally evict to disk without stack-swapping coroutines.
 */
class SequentialThreadScheduler
{
public:
  explicit SequentialThreadScheduler(int total_threads)
      : total(total_threads),
        active(total_threads),
        waiting(0),
        turn(0),
        phase(0)
  {
    this->finished.assign(static_cast<size_t>(total_threads), false);
    this->rank_cvs = std::make_unique<std::condition_variable[]>(
        static_cast<size_t>(total_threads));
  }

  void abort(std::exception_ptr exp)
  {
    std::unique_lock<std::mutex> lock(this->mtx);
    if (!this->first_exception)
    {
      this->first_exception = exp;
    }
    this->aborted = true;
    this->notify_all_ranks();
  }

  void acquire_turn(int rank)
  {
    std::unique_lock<std::mutex> lock(this->mtx);
    this->rank_cvs[static_cast<size_t>(rank)].wait(
        lock,
        [&]() { return this->aborted || this->turn == rank; });
    if (this->aborted)
    {
      throw std::runtime_error("SequentialThreadScheduler: execution aborted");
    }
  }

  void arrive_and_wait(int                          rank,
                       const std::function<void()> &on_all_arrived = nullptr)
  {
    std::unique_lock<std::mutex> lock(this->mtx);
    if (this->aborted)
    {
      throw std::runtime_error("SequentialThreadScheduler: execution aborted");
    }

    int my_phase = this->phase;
    if (this->waiting == 0)
    {
      this->pending_on_all_arrived = on_all_arrived;
    }
    else if (!this->pending_on_all_arrived && on_all_arrived)
    {
      this->pending_on_all_arrived = on_all_arrived;
    }

    this->waiting++;

    if (this->waiting < this->active)
    {
      this->turn = this->next_active_rank(rank);
      if (this->turn >= 0)
        this->rank_cvs[static_cast<size_t>(this->turn)].notify_one();

      this->rank_cvs[static_cast<size_t>(rank)].wait(
          lock,
          [&]()
          {
            return this->aborted ||
                   (this->phase > my_phase && this->turn == rank);
          });
      if (this->aborted)
      {
        throw std::runtime_error(
            "SequentialThreadScheduler: execution aborted");
      }
    }
    else
    {
      auto callback = std::move(this->pending_on_all_arrived);
      if (callback)
      {
        try
        {
          callback();
        }
        catch (...)
        {
          if (!this->first_exception)
          {
            this->first_exception = std::current_exception();
          }
          this->aborted = true;
          this->notify_all_ranks();
          throw;
        }
      }

      this->waiting = 0;
      this->phase++;
      this->turn = this->first_active_rank();
      if (this->turn >= 0 && this->turn != rank)
        this->rank_cvs[static_cast<size_t>(this->turn)].notify_one();

      if (rank != this->turn)
      {
        this->rank_cvs[static_cast<size_t>(rank)].wait(
            lock,
            [&]()
            {
              return this->aborted ||
                     (this->phase > my_phase && this->turn == rank);
            });
        if (this->aborted)
        {
          throw std::runtime_error(
              "SequentialThreadScheduler: execution aborted");
        }
      }
    }
  }

  void thread_finishing(int rank)
  {
    std::unique_lock<std::mutex> lock(this->mtx);
    this->finished[static_cast<size_t>(rank)] = true;
    this->active--;

    if (this->active > 0)
    {
      if (this->waiting == this->active)
      {
        auto callback = std::move(this->pending_on_all_arrived);
        if (callback)
        {
          try
          {
            callback();
          }
          catch (...)
          {
            if (!this->first_exception)
            {
              this->first_exception = std::current_exception();
            }
            this->aborted = true;
            this->notify_all_ranks();
            return;
          }
        }

        this->waiting = 0;
        this->phase++;
        this->turn = this->first_active_rank();
        if (this->turn >= 0)
          this->rank_cvs[static_cast<size_t>(this->turn)].notify_one();
      }
      else
      {
        this->turn = this->next_active_rank(rank);
        if (this->turn >= 0)
          this->rank_cvs[static_cast<size_t>(this->turn)].notify_one();
      }
    }
  }

  std::exception_ptr get_exception() const
  {
    std::unique_lock<std::mutex> lock(this->mtx);
    return this->first_exception;
  }

private:
  int                                        total;
  int                                        active;
  int                                        waiting;
  int                                        turn;
  int                                        phase;
  bool                                       aborted = false;
  std::exception_ptr                         first_exception = nullptr;
  std::function<void()>                      pending_on_all_arrived;
  std::vector<bool>                          finished;
  std::unique_ptr<std::condition_variable[]> rank_cvs;
  mutable std::mutex                         mtx;

  void notify_all_ranks()
  {
    for (int r = 0; r < this->total; ++r)
      this->rank_cvs[static_cast<size_t>(r)].notify_one();
  }

  int first_active_rank() const
  {
    for (int i = 0; i < this->total; ++i)
    {
      if (!this->finished[static_cast<size_t>(i)]) return i;
    }
    return -1;
  }

  int next_active_rank(int from) const
  {
    for (int i = 1; i <= this->total; ++i)
    {
      int r = (from + i) % this->total;
      if (!this->finished[static_cast<size_t>(r)]) return r;
    }
    return -1;
  }
};

struct WorkerJoinGuard
{
  std::vector<std::thread> &threads;
  std::function<void()>     on_abort;
  bool                      active = true;

  ~WorkerJoinGuard()
  {
    if (this->active && this->on_abort) this->on_abort();

    for (auto &t : this->threads)
    {
      if (t.joinable()) t.join();
    }
  }
};

} // namespace

// =====================================
// Free Functions
// =====================================

std::string to_string(ReduceOp op)
{
  switch (op)
  {
  case ReduceOp::Min: return "Min";
  case ReduceOp::Max: return "Max";
  case ReduceOp::Sum: return "Sum";
  }
  return "Unknown";
}

// =====================================
// SingleArrayComm Implementation
// =====================================

float SingleArrayComm::all_reduce(float local_val, ReduceOp /*op*/)
{
  return local_val;
}

std::vector<float> SingleArrayComm::all_union(
    const std::vector<float> &local_vals)
{
  return local_vals;
}

void SingleArrayComm::barrier()
{
}

int SingleArrayComm::rank() const
{
  return 0;
}

int SingleArrayComm::size() const
{
  return 1;
}

void SingleArrayComm::sync_overlap_buffers(Array & /*local_tile*/,
                                           const UvTile & /*region*/,
                                           SyncOperation /*op*/)
{
  // Standalone single array has no neighboring tiles or overlap seams
}

SingleArrayComm &SingleArrayComm::instance()
{
  static SingleArrayComm inst;
  return inst;
}

// =====================================
// SequentialTileComm Implementation
// =====================================

SequentialTileComm::SequentialTileComm(int total_tiles, int halo)
    : total_tiles(total_tiles), halo(halo)
{
}

SequentialTileComm::SequentialTileComm(
    const VirtualArray             &ref_va,
    const std::function<void(int)> &on_suspend_rank,
    const std::function<void(int)> &on_resume_rank,
    bool                            use_disk_sync)
    : total_tiles(ref_va.get_ntiles()),
      halo(ref_va.halo),
      grid_nx(std::max(1, ceil_div(ref_va.shape.x, ref_va.tile_shape.x))),
      p_ref_va(&ref_va),
      on_suspend_rank(on_suspend_rank),
      on_resume_rank(on_resume_rank),
      use_disk_sync(use_disk_sync)
{
}

float SequentialTileComm::all_reduce(float local_val, ReduceOp op)
{
  size_t seq = this->call_sequence++;

  if (seq >= this->accumulators.size())
  {
    this->accumulators.resize(seq + 1);
    this->initialized.resize(seq + 1, false);
    this->reduce_ops.resize(seq + 1, op);
  }

  if (!this->initialized[seq])
  {
    this->accumulators[seq] = local_val;
    this->initialized[seq] = true;
    this->reduce_ops[seq] = op;
  }
  else
  {
    switch (op)
    {
    case ReduceOp::Min:
      this->accumulators[seq] = std::min(this->accumulators[seq], local_val);
      break;
    case ReduceOp::Max:
      this->accumulators[seq] = std::max(this->accumulators[seq], local_val);
      break;
    case ReduceOp::Sum: this->accumulators[seq] += local_val; break;
    }
  }

  return this->accumulators[seq];
}

std::vector<float> SequentialTileComm::all_union(
    const std::vector<float> &local_vals)
{
  size_t seq = this->union_sequence++;

  if (seq >= this->union_accumulators.size())
  {
    this->union_accumulators.resize(seq + 1);
  }

  auto &acc = this->union_accumulators[seq];
  acc.insert(acc.end(), local_vals.begin(), local_vals.end());
  sort_unique_floats(acc);

  return acc;
}

void SequentialTileComm::barrier()
{
}

float SequentialTileComm::get_accumulated_value(size_t seq) const
{
  if (seq < this->accumulators.size()) return this->accumulators[seq];
  return 0.f;
}

void SequentialTileComm::next_tile(int tile_idx)
{
  this->current_tile_idx = tile_idx;
  this->call_sequence = 0;
  this->sync_sequence = 0;
  this->union_sequence = 0;
}

int SequentialTileComm::rank() const
{
  return this->current_tile_idx;
}

int SequentialTileComm::size() const
{
  return this->total_tiles;
}

void SequentialTileComm::sync_overlap_buffers(Array        &local_tile,
                                              const UvTile &region,
                                              SyncOperation op)
{
  if (this->total_tiles <= 1 || this->halo <= 0) return;

  if (region.is_valid() && local_tile.shape != region.shape)
  {
    hmap::log::error(
        "sync_overlap_buffers: buffer shape ({}, {}) does not match region "
        "shape ({}, {}). Skipping synchronization to prevent memory "
        "corruption.",
        local_tile.shape.x,
        local_tile.shape.y,
        region.shape.x,
        region.shape.y);
    return;
  }

  // --- Non-cooperative fallback
  const size_t seq = this->sync_sequence++;

  if (seq >= this->east_edges.size()) this->east_edges.resize(seq + 1);
  if (seq >= this->south_edges.size()) this->south_edges.resize(seq + 1);

  auto &seq_east_edges = this->east_edges[seq];
  auto &seq_south_edges = this->south_edges[seq];

  const int tx = region.key.tx;
  const int ty = region.key.ty;

  auto apply_elem = [this](float v_prev, float v_curr, int idx, SyncOperation o)
  {
    switch (o)
    {
    case SyncOperation::Average:
    case SyncOperation::Mean: return 0.5f * (v_prev + v_curr);
    case SyncOperation::CopyFirst: return v_prev;
    case SyncOperation::CopySecond: return v_curr;
    case SyncOperation::Min: return std::min(v_prev, v_curr);
    case SyncOperation::Max: return std::max(v_prev, v_curr);
    case SyncOperation::Sum: return v_prev + v_curr;
    case SyncOperation::SmoothBlend:
    {
      const float r = (this->halo > 1) ? float(idx) / float(this->halo - 1)
                                       : 0.5f;
      return lerp(v_prev, v_curr, smoothstep5(r));
    }
    }
    return v_curr;
  };

  // 1. Ingest Western overlap from (tx - 1, ty) if present
  if (tx > 0)
  {
    auto it = seq_east_edges.find(TileKey{tx - 1, ty});
    if (it != seq_east_edges.end())
    {
      const auto &src_col = it->second;
      for (int q = 0; q < local_tile.shape.y; ++q)
      {
        for (int p = 0; p < this->halo; ++p)
        {
          const size_t src_idx = static_cast<size_t>(q) * this->halo +
                                 static_cast<size_t>(p);
          if (src_idx < src_col.size())
          {
            float &dst = local_tile(p, q);
            dst = apply_elem(src_col[src_idx], dst, p, op);
          }
        }
      }
    }
  }

  // 2. Ingest Northern overlap from (tx, ty - 1) if present
  if (ty > 0)
  {
    auto it = seq_south_edges.find(TileKey{tx, ty - 1});
    if (it != seq_south_edges.end())
    {
      const auto &src_row = it->second;
      for (int q = 0; q < this->halo; ++q)
      {
        for (int p = 0; p < local_tile.shape.x; ++p)
        {
          const size_t src_idx = static_cast<size_t>(q) * local_tile.shape.x +
                                 static_cast<size_t>(p);
          if (src_idx < src_row.size())
          {
            float &dst = local_tile(p, q);
            dst = apply_elem(src_row[src_idx], dst, q, op);
          }
        }
      }
    }
  }

  // 3. Stash Eastern boundary cells to pass to (tx + 1, ty)
  if (local_tile.shape.x >= 2 * this->halo)
  {
    auto &east_buf = seq_east_edges[TileKey{tx, ty}];
    east_buf.resize(static_cast<size_t>(this->halo) *
                    static_cast<size_t>(local_tile.shape.y));

    const int pbuf_base = local_tile.shape.x - 2 * this->halo;
    for (int q = 0; q < local_tile.shape.y; ++q)
    {
      for (int p = 0; p < this->halo; ++p)
      {
        east_buf[static_cast<size_t>(q) * this->halo + static_cast<size_t>(p)] =
            local_tile(pbuf_base + p, q);
      }
    }
  }

  // 4. Stash Southern boundary cells to pass to (tx, ty + 1)
  if (local_tile.shape.y >= 2 * this->halo)
  {
    auto &south_buf = seq_south_edges[TileKey{tx, ty}];
    south_buf.resize(static_cast<size_t>(this->halo) *
                     static_cast<size_t>(local_tile.shape.x));

    const int qbuf_base = local_tile.shape.y - 2 * this->halo;
    for (int q = 0; q < this->halo; ++q)
    {
      for (int p = 0; p < local_tile.shape.x; ++p)
      {
        south_buf[static_cast<size_t>(q) * local_tile.shape.x +
                  static_cast<size_t>(p)] = local_tile(p, qbuf_base + q);
      }
    }
  }
}

void SequentialTileComm::run_cooperative_tiles(
    const std::function<void(const UvTile &, ICommunicator &)> &dispatcher)
{
  if (!this->p_ref_va) return;

  const VirtualArray &ref_va = *this->p_ref_va;
  const int           nx = ceil_div(ref_va.shape.x, ref_va.tile_shape.x);
  const int           ny = ceil_div(ref_va.shape.y, ref_va.tile_shape.y);
  const int           n_tiles = nx * ny;

  if (n_tiles <= 0) return;

  if (n_tiles == 1)
  {
    this->next_tile(0);
    UvTile region = ref_va.tile_region_from_tile_coords(0, 0);
    dispatcher(region, *this);
    return;
  }

  this->grid_nx = nx;
  this->accumulators.clear();
  this->initialized.clear();
  this->reduce_ops.clear();
  this->union_accumulators.clear();
  this->registered_tiles.assign(static_cast<size_t>(n_tiles), nullptr);
  this->sync_shape_mismatch = false;

  // --- Threaded cooperative execution (1 OS thread per tile, turn-taking
  // barrier)
  SequentialThreadScheduler sched(n_tiles);
  this->p_thread_scheduler = &sched;

  std::vector<UvTile> regions(static_cast<size_t>(n_tiles));
  int                 idx = 0;
  for (int ty = 0; ty < ny; ++ty)
    for (int tx = 0; tx < nx; ++tx)
    {
      regions[static_cast<size_t>(idx)] = ref_va.tile_region_from_tile_coords(
          tx,
          ty);
      ++idx;
    }

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(n_tiles));

  {
    WorkerJoinGuard join_guard{workers,
                               [&]() { sched.abort(std::current_exception()); },
                               true};

    for (int rank = 0; rank < n_tiles; ++rank)
    {
      workers.emplace_back(
          [&, rank]()
          {
            try
            {
              sched.acquire_turn(rank);

              TileProxyComm proxy(*this, rank);
              dispatcher(regions[static_cast<size_t>(rank)], proxy);

              sched.thread_finishing(rank);
            }
            catch (...)
            {
              sched.abort(std::current_exception());
              sched.thread_finishing(rank);
            }
          });
    }

    join_guard.active = false;
  }

  this->p_thread_scheduler = nullptr;
  this->sync_va.reset();
  this->registered_tiles.clear();

  auto exp = sched.get_exception();
  if (exp)
  {
    std::rethrow_exception(exp);
  }
}

// =====================================
// ThreadedCollectiveState Implementation
// =====================================

ThreadedCollectiveState::ThreadedCollectiveState(int num_threads)
    : total_threads(num_threads)
{
  if (num_threads > 0)
  {
    this->registered_tiles.assign(static_cast<size_t>(num_threads), nullptr);
    this->registered_regions.resize(static_cast<size_t>(num_threads));
  }
}

void ThreadedCollectiveState::abort(std::exception_ptr exp)
{
  std::lock_guard<std::mutex> lock(this->mtx);
  if (!this->first_exception)
  {
    this->first_exception = exp;
  }
  this->aborted = true;
  this->cv.notify_all();
}

float ThreadedCollectiveState::all_reduce(size_t seq, float val, ReduceOp op)
{
  std::unique_lock<std::mutex> lock(this->mtx);
  if (this->aborted)
    throw std::runtime_error("ThreadedCollectiveState: execution aborted");

  auto &slot = this->reduce_slots[seq & 1];
  if (slot.remaining == 0)
  {
    slot.remaining = this->total_threads;
    slot.ready_seq = std::numeric_limits<size_t>::max();
    slot.value = val;
  }
  else
  {
    switch (op)
    {
    case ReduceOp::Min: slot.value = std::min(slot.value, val); break;
    case ReduceOp::Max: slot.value = std::max(slot.value, val); break;
    case ReduceOp::Sum: slot.value += val; break;
    }
  }

  if (--slot.remaining == 0)
  {
    slot.ready_seq = seq;
    this->cv.notify_all();
  }
  else
  {
    this->cv.wait(lock,
                  [&]() { return this->aborted || slot.ready_seq == seq; });
    if (this->aborted)
      throw std::runtime_error("ThreadedCollectiveState: execution aborted");
  }

  return slot.value;
}

std::vector<float> ThreadedCollectiveState::all_union(
    size_t                    seq,
    const std::vector<float> &vals)
{
  std::unique_lock<std::mutex> lock(this->mtx);
  if (this->aborted)
    throw std::runtime_error("ThreadedCollectiveState: execution aborted");

  auto &slot = this->union_slots[seq & 1];
  if (slot.remaining == 0)
  {
    slot.remaining = this->total_threads;
    slot.ready_seq = std::numeric_limits<size_t>::max();
    slot.values.clear();
  }

  slot.values.insert(slot.values.end(), vals.begin(), vals.end());

  if (--slot.remaining == 0)
  {
    sort_unique_floats(slot.values);
    slot.ready_seq = seq;
    this->cv.notify_all();
  }
  else
  {
    this->cv.wait(lock,
                  [&]() { return this->aborted || slot.ready_seq == seq; });
    if (this->aborted)
      throw std::runtime_error("ThreadedCollectiveState: execution aborted");
  }

  return slot.values;
}

void ThreadedCollectiveState::barrier(size_t seq)
{
  std::unique_lock<std::mutex> lock(this->mtx);
  if (this->aborted)
    throw std::runtime_error("ThreadedCollectiveState: execution aborted");

  auto &slot = this->barrier_slots[seq & 1];
  if (slot.remaining == 0)
  {
    slot.remaining = this->total_threads;
    slot.ready_seq = std::numeric_limits<size_t>::max();
  }

  if (--slot.remaining == 0)
  {
    slot.ready_seq = seq;
    this->cv.notify_all();
  }
  else
  {
    this->cv.wait(lock,
                  [&]() { return this->aborted || slot.ready_seq == seq; });
    if (this->aborted)
      throw std::runtime_error("ThreadedCollectiveState: execution aborted");
  }
}

std::exception_ptr ThreadedCollectiveState::get_exception() const
{
  std::lock_guard<std::mutex> lock(this->mtx);
  return this->first_exception;
}

int ThreadedCollectiveState::get_total_threads() const
{
  return this->total_threads;
}

void ThreadedCollectiveState::register_tile(int           tile_idx,
                                            Array        *tile,
                                            const UvTile &region)
{
  std::lock_guard<std::mutex> lock(this->mtx);
  if (tile_idx >= 0 && tile_idx < this->total_threads)
  {
    this->registered_tiles[static_cast<size_t>(tile_idx)] = tile;
    this->registered_regions[static_cast<size_t>(tile_idx)] = region;
  }
}

Array *ThreadedCollectiveState::get_registered_tile(int tile_idx) const
{
  if (tile_idx >= 0 && tile_idx < this->total_threads)
    return this->registered_tiles[static_cast<size_t>(tile_idx)];
  return nullptr;
}

const UvTile *ThreadedCollectiveState::get_registered_region(int tile_idx) const
{
  if (tile_idx >= 0 && tile_idx < this->total_threads)
    return &this->registered_regions[static_cast<size_t>(tile_idx)];
  return nullptr;
}

// =====================================
// ThreadedTileComm Implementation
// =====================================

ThreadedTileComm::ThreadedTileComm(
    std::shared_ptr<ThreadedCollectiveState> state,
    int                                      thread_rank,
    int                                      total_size,
    int                                      grid_nx)
    : state(std::move(state)),
      thread_rank(thread_rank),
      total_size(total_size),
      grid_nx(grid_nx)
{
}

float ThreadedTileComm::all_reduce(float local_val, ReduceOp op)
{
  if (this->state)
  {
    return this->state->all_reduce(this->reduce_sequence++, local_val, op);
  }
  return local_val;
}

std::vector<float> ThreadedTileComm::all_union(
    const std::vector<float> &local_vals)
{
  if (this->state)
  {
    return this->state->all_union(this->union_sequence++, local_vals);
  }
  return local_vals;
}

void ThreadedTileComm::barrier()
{
  if (this->state)
  {
    this->state->barrier(this->barrier_sequence++);
  }
}

int ThreadedTileComm::rank() const
{
  return this->thread_rank;
}

int ThreadedTileComm::size() const
{
  return this->total_size;
}

void ThreadedTileComm::sync_overlap_buffers(Array        &local_tile,
                                            const UvTile &region,
                                            SyncOperation op)
{
  if (!this->state) return;

  const int halo = std::max(
      {region.halo.x, region.halo.y, region.halo.z, region.halo.w});
  if (halo <= 0) return;

  const float local_bad = (region.is_valid() &&
                           local_tile.shape != region.shape)
                              ? 1.f
                              : 0.f;
  if (local_bad > 0.f)
  {
    hmap::log::error(
        "sync_overlap_buffers: buffer shape ({}, {}) does not match region "
        "shape ({}, {}). Skipping synchronization to prevent memory "
        "corruption.",
        local_tile.shape.x,
        local_tile.shape.y,
        region.shape.x,
        region.shape.y);
  }

  // Collective check so all ranks return together without deadlocking
  if (this->all_reduce(local_bad, ReduceOp::Max) > 0.f) return;

  // Step 1: Every rank registers its local tile and region
  this->state->register_tile(this->thread_rank, &local_tile, region);

  // Step 2: Synchronize so all tiles are registered and ready
  this->barrier();

  const int nx = std::max(1, this->grid_nx);
  const int ny = ceil_div(this->total_size, nx);
  const int tx = this->thread_rank % nx;
  const int ty = this->thread_rank / nx;

  std::vector<float> blend;
  if (op == SyncOperation::SmoothBlend)
    blend = detail::make_smooth_blend_weights(halo);

  auto stitch_x = [&]()
  {
    if (tx >= nx - 1) return;
    Array *t0 = this->state->get_registered_tile(ty * nx + tx);
    Array *t1 = this->state->get_registered_tile(ty * nx + (tx + 1));
    if (!t0 || !t1) return;

    detail::apply_sync_op(*t0,
                          *t1,
                          halo,
                          false,
                          op,
                          blend,
                          [](Array &a, Array &b, int h, int w, bool ut, auto fn)
                          { detail::sync_x_overlap(a, b, h, w, ut, fn); });
  };

  auto stitch_y = [&]()
  {
    if (ty >= ny - 1) return;
    Array *t0 = this->state->get_registered_tile(ty * nx + tx);
    Array *t1 = this->state->get_registered_tile((ty + 1) * nx + tx);
    if (!t0 || !t1) return;

    detail::apply_sync_op(*t0,
                          *t1,
                          halo,
                          false,
                          op,
                          blend,
                          [](Array &a, Array &b, int h, int w, bool ut, auto fn)
                          { detail::sync_y_overlap(a, b, h, w, ut, fn); });
  };

  // Pass 1: X-direction stitching in parallel
  if (region.tile_shape.x >= 2 * halo)
  {
    stitch_x();
    this->barrier();
  }
  else
  {
    if ((tx & 1) == 0) stitch_x();
    this->barrier();
    if ((tx & 1) == 1) stitch_x();
    this->barrier();
  }

  // Pass 2: Y-direction stitching in parallel (operates on x-updated corners)
  if (region.tile_shape.y >= 2 * halo)
  {
    stitch_y();
    this->barrier();
  }
  else
  {
    if ((ty & 1) == 0) stitch_y();
    this->barrier();
    if ((ty & 1) == 1) stitch_y();
    this->barrier();
  }
}

// =====================================
// SequentialTileComm::TileProxyComm Implementation
// =====================================

SequentialTileComm::TileProxyComm::TileProxyComm(SequentialTileComm &parent,
                                                 int                 rank)
    : parent(parent), my_rank(rank)
{
}

int SequentialTileComm::TileProxyComm::rank() const
{
  return this->my_rank;
}

int SequentialTileComm::TileProxyComm::size() const
{
  return this->parent.size();
}

float SequentialTileComm::TileProxyComm::all_reduce(float    local_val,
                                                    ReduceOp op)
{
  auto *sched = static_cast<SequentialThreadScheduler *>(
      this->parent.p_thread_scheduler);
  if (!sched || this->parent.size() <= 1)
  {
    return local_val;
  }

  const size_t seq = this->reduce_seq++;

  if (seq >= this->parent.accumulators.size())
  {
    this->parent.accumulators.resize(seq + 1);
    this->parent.initialized.resize(seq + 1, false);
    this->parent.reduce_ops.resize(seq + 1, op);
  }

  if (!this->parent.initialized[seq])
  {
    this->parent.accumulators[seq] = local_val;
    this->parent.initialized[seq] = true;
    this->parent.reduce_ops[seq] = op;
  }
  else
  {
    switch (op)
    {
    case ReduceOp::Min:
      this->parent.accumulators[seq] = std::min(this->parent.accumulators[seq],
                                                local_val);
      break;
    case ReduceOp::Max:
      this->parent.accumulators[seq] = std::max(this->parent.accumulators[seq],
                                                local_val);
      break;
    case ReduceOp::Sum: this->parent.accumulators[seq] += local_val; break;
    }
  }

  if (this->parent.on_suspend_rank) this->parent.on_suspend_rank(this->my_rank);

  sched->arrive_and_wait(this->my_rank);

  if (this->parent.on_resume_rank) this->parent.on_resume_rank(this->my_rank);

  return this->parent.accumulators[seq];
}

std::vector<float> SequentialTileComm::TileProxyComm::all_union(
    const std::vector<float> &local_vals)
{
  auto *sched = static_cast<SequentialThreadScheduler *>(
      this->parent.p_thread_scheduler);
  if (!sched || this->parent.size() <= 1)
  {
    return local_vals;
  }

  const size_t seq = this->union_seq++;

  if (seq >= this->parent.union_accumulators.size())
  {
    this->parent.union_accumulators.resize(seq + 1);
  }

  auto &acc = this->parent.union_accumulators[seq];
  acc.insert(acc.end(), local_vals.begin(), local_vals.end());

  if (this->parent.on_suspend_rank) this->parent.on_suspend_rank(this->my_rank);

  sched->arrive_and_wait(
      this->my_rank,
      [&]() { sort_unique_floats(this->parent.union_accumulators[seq]); });

  if (this->parent.on_resume_rank) this->parent.on_resume_rank(this->my_rank);

  return this->parent.union_accumulators[seq];
}

void SequentialTileComm::TileProxyComm::barrier()
{
  auto *sched = static_cast<SequentialThreadScheduler *>(
      this->parent.p_thread_scheduler);
  if (!sched || this->parent.size() <= 1)
  {
    return;
  }

  if (this->parent.on_suspend_rank) this->parent.on_suspend_rank(this->my_rank);

  sched->arrive_and_wait(this->my_rank);

  if (this->parent.on_resume_rank) this->parent.on_resume_rank(this->my_rank);
}

void SequentialTileComm::TileProxyComm::sync_overlap_buffers(
    Array        &local_tile,
    const UvTile &region,
    SyncOperation op)
{
  if (this->parent.halo <= 0) return;

  auto *sched = static_cast<SequentialThreadScheduler *>(
      this->parent.p_thread_scheduler);
  if (!sched || !this->parent.p_ref_va || this->parent.size() <= 1)
  {
    this->parent.sync_overlap_buffers(local_tile, region, op);
    return;
  }

  if (region.is_valid() && local_tile.shape != region.shape)
  {
    hmap::log::error(
        "sync_overlap_buffers: buffer shape ({}, {}) does not match region "
        "shape ({}, {}). Skipping synchronization to prevent memory "
        "corruption.",
        local_tile.shape.x,
        local_tile.shape.y,
        region.shape.x,
        region.shape.y);
    this->parent.sync_shape_mismatch = true;
  }

  // --- Fast path: RAM / FULL storage (no disk staging, no tile copies)
  if (!this->parent.use_disk_sync)
  {
    this->parent
        .registered_tiles[static_cast<size_t>(this->my_rank)] = &local_tile;
    this->parent.pending_sync_op = op;

    sched->arrive_and_wait(
        this->my_rank,
        [&]()
        {
          if (this->parent.sync_shape_mismatch)
          {
            this->parent.sync_shape_mismatch = false;
            return;
          }

          const int           nx = std::max(1, this->parent.grid_nx);
          const int           ny = ceil_div(this->parent.total_tiles, nx);
          const int           h = this->parent.halo;
          const SyncOperation sync_op = this->parent.pending_sync_op;

          std::vector<float> blend;
          if (sync_op == SyncOperation::SmoothBlend)
            blend = detail::make_smooth_blend_weights(h);

          for (int ty = 0; ty < ny; ++ty)
            for (int tx = 0; tx < nx - 1; ++tx)
            {
              Array *t0 = this->parent.registered_tiles[static_cast<size_t>(
                  ty * nx + tx)];
              Array *t1 = this->parent.registered_tiles[static_cast<size_t>(
                  ty * nx + tx + 1)];
              if (!t0 || !t1) continue;

              detail::apply_sync_op(
                  *t0,
                  *t1,
                  h,
                  false,
                  sync_op,
                  blend,
                  [](Array &a, Array &b, int hh, int w, bool ut, auto fn)
                  { detail::sync_x_overlap(a, b, hh, w, ut, fn); });
            }

          for (int ty = 0; ty < ny - 1; ++ty)
            for (int tx = 0; tx < nx; ++tx)
            {
              Array *t0 = this->parent.registered_tiles[static_cast<size_t>(
                  ty * nx + tx)];
              Array *t1 = this->parent.registered_tiles[static_cast<size_t>(
                  (ty + 1) * nx + tx)];
              if (!t0 || !t1) continue;

              detail::apply_sync_op(
                  *t0,
                  *t1,
                  h,
                  false,
                  sync_op,
                  blend,
                  [](Array &a, Array &b, int hh, int w, bool ut, auto fn)
                  { detail::sync_y_overlap(a, b, hh, w, ut, fn); });
            }
        });

    return;
  }

  // --- Low-memory path: disk-backed staging (VA_DISK_LRU_STREAM)
  if (!this->parent.sync_va)
  {
    this->parent.sync_va = std::make_unique<VirtualArray>(
        this->parent.p_ref_va->shape,
        this->parent.p_ref_va->tile_shape,
        this->parent.p_ref_va->halo,
        StorageMode::VA_DISK_LRU_STREAM);
  }

  // 1. Stage tile directly to disk-backed sync_va without reading stale copy
  const glm::ivec2 saved_shape = local_tile.shape;
  if (!this->parent.sync_shape_mismatch)
  {
    this->parent.sync_va->storage->put_tile(region, std::move(local_tile));
    std::vector<float>().swap(local_tile.vector);
  }

  this->parent.pending_sync_op = op;

  if (this->parent.on_suspend_rank) this->parent.on_suspend_rank(this->my_rank);

  // 2. Barrier: when all tiles arrive, execute sync_overlap_buffers on sync_va
  sched->arrive_and_wait(this->my_rank,
                         [&]()
                         {
                           if (this->parent.sync_shape_mismatch)
                           {
                             this->parent.sync_shape_mismatch = false;
                             return;
                           }
                           this->parent.sync_va->sync_overlap_buffers(
                               this->parent.pending_sync_op);
                           this->parent.sync_va->trim_storage();
                         });

  // 3. Re-acquire tiles
  if (this->parent.on_resume_rank) this->parent.on_resume_rank(this->my_rank);

  if (saved_shape.x > 0 && saved_shape.y > 0)
  {
    const Array &staging = this->parent.sync_va->storage->get_tile_readonly(
        region);
    local_tile.shape = saved_shape;
    local_tile = staging;
    this->parent.sync_va->storage->release_tile(region);
  }
}

} // namespace hmap
