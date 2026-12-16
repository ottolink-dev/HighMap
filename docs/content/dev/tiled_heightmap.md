# Tiled heightmap triangulation

`hmap::triangulate_tiled` produces an error-driven triangle mesh one tile at a
time. It accepts an `Array`, a `VirtualArray`, or a deterministic height-sampling
callback. Include `highmap/geometry/tiled_heightmap.hpp` or `highmap.hpp`.

```cpp
hmap::TiledMeshOptions options;
options.tile_cells = 128;
options.max_error = 0.0005f;
options.workers = 4;

hmap::triangulate_tiled(source, [&](const hmap::HeightmapTileMesh &tile) {
  // Consume or write this tile before returning. The reference expires here.
  // Triangle indices address tile.vertices. vertex.id identifies a sample
  // globally and is identical on both sides of a shared tile border.
}, options);
```

For procedural or custom storage, use the overload taking a sample-grid shape,
`float sample(int x, int y)`, a sink, and options. The complete example is in
`examples/ex_triangulate_tiled`.

## Coordinates and numerical contract

Inputs have at least two samples per axis and finite normalized heights in
`[-1,1]`. `max_error` is nonnegative and expressed in these source-height units.
Invalid options or samples throw `std::invalid_argument`.

Vertices retain integer source indices `(x,y)` and their original height `z`.
Their sparse 64-bit identifier is `y * width + x`. This avoids losing source
locations when a large domain cannot be represented accurately using normalized
float coordinates. A gatherer can map these identifiers to contiguous indices;
it does not need floating-point coordinate matching. Triangles use local vertex
indices and have the same winding as the original hmm source-grid triangulation.

Error is checked at source-grid samples, allowing `1e-6` floating-point roundoff.
This does not establish a bound between samples or after a consumer converts
coordinates, scales heights, or writes an asset format. Normalizing world-space
heights and converting their error budget remains the caller's responsibility.

## Shared edges and scheduling

Tiles overlap by one sample. Each edge profile is simplified using its vertical
height residual, with tolerance equal to `max_error`; corners are always kept.
Adjacent tiles evaluate that edge in the same canonical direction, producing
identical border samples and IDs. Recomputing the edge avoids retaining a global
edge registry. The fixed hull is seeded before interior greedy refinement, and
border pixels are excluded from the interior candidate search.

A single tile calls the original hmm triangulator, preserving its full vertex
and triangle sequence. Multiple tiles introduce fixed constraints, so their
interior triangulation and triangle count can differ from whole-map meshing.

`tile_cells` is in `[1,4096]`; the upper bound protects the inherited integer
geometric predicates. `workers` is in `[1,256]`. Parallel sources must support
concurrent reads and return the same height on repeated reads. Sink callbacks
are serialized. One worker delivers tiles in row-major order on the calling
thread; parallel delivery order is unspecified.

Source or sink exceptions stop delivery and are rethrown after all workers join.
Previously delivered tiles are not rolled back. The consumer is responsible for
cleaning up partial output or publishing it transactionally.

## Memory and storage

With a sink that releases each tile, mesher working memory is bounded by
`O(workers * tile_cells²)`. There is no full-heightmap allocation, per-image edge
registry, tile task list, or queue of completed meshes. Each worker holds only
its current tile, and a slow sink applies backpressure to the workers.

The VirtualArray overload copies intersections from its storage tiles, accounting
for halos and partial boundary tiles. It pins at most one storage tile per worker
and releases all pins before meshing or delivery. The source's RAM/disk/cache
policy still controls source residency. Retained sink output, full images,
renderer buffers, and asset-writer allocations are additional memory.

On Linux, enable `HIGHMAP_ENABLE_BENCHMARKS` and build `highmap_tiled_memory` to
measure the mesher in fresh processes:

```sh
build/bin/highmap_tiled_memory stream noise 257 257 128 0.0005 1
build/bin/highmap_tiled_memory stream noise 2049 2049 128 0.0005 1
build/bin/highmap_tiled_memory gather noise 1025 1025 128 0.0005 1
```

The JSON output includes peak RSS, tile/geometry counts, and order-independent
checksums. `stream` immediately consumes each tile; `gather` retains a deduplicated
mesh as a comparison. These measurements describe meshing, not complete asset
export. Tests independently reconstruct every source-grid sample, check edge
incidence and coverage, compare single-tile output with hmm, and exercise RAM and
disk-backed sources and exception cleanup.

### Validation on Linux (GCC 16.2, Release)

All 123 focused tests pass natively, with AddressSanitizer/UndefinedBehaviorSanitizer,
and with ThreadSanitizer. The sanitizer runs instrument the new mesher, the
original hmm heightmap/triangulator, and the tests; other HighMap and third-party
objects remain uninstrumented. The 18 single-tile cases compare complete vertex
and triangle sequences with the original hmm implementation.

Fresh-process peak RSS below includes the linked HighMap dependencies and a
procedural source, with 128-cell tiles and error tolerance 0.0005. Each streaming
value is the median of three runs. Geometry checksums match across repetitions,
worker counts, and streaming/gathered sinks.

| Source size | Hill, 1 worker | Hill, 4 workers | Noise, 1 worker | Noise, 4 workers |
| --- | ---: | ---: | ---: | ---: |
| 257² | 56.38 MiB | 57.60 MiB | 58.40 MiB | 65.53 MiB |
| 513² | 56.12 MiB | 57.29 MiB | 58.39 MiB | 65.70 MiB |
| 1025² | 56.16 MiB | 57.34 MiB | 58.33 MiB | 65.44 MiB |
| 2049² | 56.09 MiB | 57.29 MiB | 58.47 MiB | 65.58 MiB |

As a retained-output comparison, gathered noise meshes with one worker measured
65.86, 92.20, and 196.03 MiB at 257², 513², and 1025² respectively (one run each).
These results demonstrate bounded mesher working memory over the measured sizes;
they do not measure asset writers, images, or full application export.
