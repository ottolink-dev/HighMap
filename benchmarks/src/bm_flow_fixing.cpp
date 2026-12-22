#include "highmap/array.hpp"
#include "highmap/hydrology/hydrology.hpp"
#include "highmap/primitives.hpp"
#include "highmap/range.hpp"

#include <benchmark/benchmark.h>

using namespace hmap;

static Array make_fbm_terrain(int size)
{
  Array z = noise_fbm(NoiseType::PERLIN, {size, size}, {4.f, 4.f}, 42);
  remap(z);
  return z;
}

static void BM_flow_fixing_drainage_basin_1it(benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out = flow_fixing_drainage_basin(z, false, 1e-4f, 1, false);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

static void BM_flow_fixing_priority_flood_fill(benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out = flow_fixing_priority_flood(z, 1e-4f, 0.f, false, false);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

static void BM_flow_fixing_priority_flood_carve_fifo(benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out = flow_fixing_priority_flood(z, 1e-4f, 1.f, false, false);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

static void BM_flow_fixing_priority_flood_carve_minheap(benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out = flow_fixing_priority_flood(z, 1e-4f, 1.f, true, false);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

static void BM_flow_fixing_priority_flood_carve_banks_fifo(
    benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out =
        flow_fixing_priority_flood(z, 1e-4f, 1.f, false, true, 0.05f, 0.02f);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

static void BM_flow_fixing_priority_flood_carve_banks_minheap(
    benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out =
        flow_fixing_priority_flood(z, 1e-4f, 1.f, true, true, 0.05f, 0.02f);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

static void BM_flow_fixing_priority_flood_hybrid_banks(benchmark::State &state)
{
  const int   n = state.range(0);
  const Array z = make_fbm_terrain(n);

  for (auto _ : state)
  {
    Array out =
        flow_fixing_priority_flood(z, 1e-4f, 0.5f, true, true, 0.05f, 0.02f);
    benchmark::DoNotOptimize(out);
  }

  state.SetItemsProcessed(int64_t(state.iterations()) * n * n);
}

BENCHMARK(BM_flow_fixing_drainage_basin_1it)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_flow_fixing_priority_flood_fill)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_flow_fixing_priority_flood_carve_fifo)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_flow_fixing_priority_flood_carve_minheap)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_flow_fixing_priority_flood_carve_banks_fifo)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_flow_fixing_priority_flood_carve_banks_minheap)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_flow_fixing_priority_flood_hybrid_banks)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond);
