#include <cmath>
#include <cstdint>
#include <iostream>

#include "highmap/geometry/tiled_heightmap.hpp"

int main()
{
  const glm::ivec2       shape{1025, 769};
  hmap::TiledMeshOptions options;
  options.tile_cells = 128;
  options.max_error = 0.0005f;
  options.workers = 4;

  std::uint64_t tiles = 0, triangles = 0;
  hmap::triangulate_tiled(
      shape,
      [&](int x, int y)
      {
        const double u = double(x) / (shape.x - 1) - 0.5;
        const double v = double(y) / (shape.y - 1) - 0.5;
        return float(0.9 * std::exp(-12.0 * (u * u + v * v)));
      },
      [&](const hmap::HeightmapTileMesh &tile)
      {
        // This callback is serialized even with multiple workers. Consume or
        // write each tile here, then release it by returning. Triangle indices
        // refer to tile.vertices; each vertex.id identifies its source sample
        // globally, including identical vertices shared with adjacent tiles.
        ++tiles;
        triangles += tile.triangles.size();
      },
      options);

  std::cout << tiles << " tiles, " << triangles << " triangles\n";
}
