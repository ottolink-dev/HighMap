#pragma once
#include "highmap/colorize.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
namespace hmap
{
struct VirtualArray;
class VirtualTexture;
struct StreamAssetOptions
{
  int         tile_cells = 128;
  float       epsilon = 0.0005f;
  unsigned    workers = 1;
  float       elevation_scale = 0.2f;
  bool        fit_boundaries = false;
  bool        flip_x = false, flip_y = false;
  unsigned    source_cache_tiles_per_worker = 4;
  std::string texture_filename;
  std::string normal_filename;
};
struct StreamExportStats
{
  std::uint64_t vertices = 0, triangles = 0, tiles = 0, source_reads = 0;
  std::uint64_t source_tile_acquisitions = 0, spool_bytes = 0, output_bytes = 0;
  std::size_t   peak_pinned_source_tiles = 0, peak_source_storage_bytes = 0;
  std::size_t   peak_tile_vertices = 0, peak_tile_triangles = 0;
  std::size_t   copy_buffer_bytes = 1024 * 1024;
  double        mesh_seconds = 0, write_seconds = 0;
  double        max_surface_error = 0;
  std::uint64_t samples_checked = 0;
  long          mesh_peak_rss_kib = 0, export_peak_rss_kib = 0;
};
struct StreamImageStats
{
  std::uint64_t rows = 0, source_tile_acquisitions = 0;
  std::size_t   peak_buffer_bytes = 0, peak_pinned_source_tiles = 0;
  std::size_t   peak_source_storage_bytes = 0;
};

// Sequential GLB export with tile-bounded RAM and disk spools. Welds shared
// borders by source sample identity. Does not emit vertex normals/tangents.
// Epsilon bounds source-grid heights reconstructed using serialized float
// positions, in normalized source units, plus 2e-6 arithmetic allowance.
// Throws before replacing the destination if the bound is not achievable.
// Heights must be finite in [-1,1]. Masks are not supported. A zero elevation
// scale produces a flat mesh. GLB's 32-bit length limit is enforced.
// Source storage keeps its existing policy; use disk-backed inputs to bound RAM.
// Disk spools, a sparse 4*width*height border table, and output coexist until
// publication. Texture references must be readable relative paths.
StreamExportStats export_asset_streamed(const VirtualArray &,
                                        const std::filesystem::path &,
                                        const StreamAssetOptions & = {});
StreamImageStats  write_stream_color_png(const VirtualTexture &,
                                         const std::filesystem::path &,
                                         bool flip_x = false,
                                         bool flip_y = false);
StreamImageStats  write_stream_normal_png(const VirtualArray &,
                                          const std::filesystem::path &,
                                          bool                    flip_x = false,
                                          bool                    flip_y = false,
                                          const VirtualTexture   *detail = nullptr,
                                          float                   detail_scale = 1.f,
                                          NormalMapBlendingMethod blend = NMAP_LINEAR);
// Stages the mesh and its PNG sidecars before publishing any output. Roll back
// ordinary publication errors; not a crash-durable multi-file transaction.
StreamExportStats export_asset_streamed_bundle(
    const VirtualArray &,
    const std::filesystem::path &output_glb,
    const VirtualTexture        *color,
    const VirtualTexture        *detail,
    const StreamAssetOptions & = {},
    float                   detail_scale = 1.f,
    NormalMapBlendingMethod blend = NMAP_LINEAR);
} // namespace hmap
