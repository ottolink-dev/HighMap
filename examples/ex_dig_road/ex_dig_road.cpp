#include "highmap.hpp"

int main(void)
{
  hmap::init_openmp();

  const glm::ivec2 shape = {512, 512};
  const glm::vec2  kw = {2.f, 2.f};
  int              seed = 1;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  hmap::remap(z);

  // --- 1. Path road (constant width)

  hmap::Path path;
  path.emplace_back(0.10f, 0.20f, 0.f);
  path.emplace_back(0.35f, 0.35f, 0.f);
  path.emplace_back(0.60f, 0.65f, 0.f);
  path.emplace_back(0.90f, 0.80f, 0.f);

  path = hmap::bspline(path, 20);
  path.set_values_from_array(z);

  hmap::Array z_path = z;
  hmap::dig_road(z_path, path, 0.03f, 0.04f);

  // --- 2. Graph road network (constant vs edge-weight scaled width)

  hmap::Graph graph;
  graph.emplace_back(0.10f, 0.50f, 0.f); // 0: west highway start
  graph.emplace_back(0.50f, 0.50f, 0.f); // 1: central junction
  graph.emplace_back(0.90f, 0.50f, 0.f); // 2: east highway end
  graph.emplace_back(0.50f, 0.85f, 0.f); // 3: north minor branch
  graph.emplace_back(0.50f, 0.15f, 0.f); // 4: south medium branch

  graph.add_edge(0, 1, 4.f);
  graph.add_edge(1, 2, 4.f);
  graph.add_edge(1, 3, 1.f);
  graph.add_edge(1, 4, 2.f);

  graph.set_values_from_array(z);

  hmap::Array z_graph_const = z;
  hmap::dig_road(z_graph_const,
                 graph,
                 0.04f,
                 0.04f,
                 /* scale_width_with_edge_weight */ false);

  hmap::Array z_graph_weighted = z;
  hmap::dig_road(z_graph_weighted,
                 graph,
                 0.05f,
                 0.04f,
                 /* scale_width_with_edge_weight */ true,
                 /* min_width_ratio */ 0.1f);

  hmap::export_banner_png("ex_dig_road.png",
                          {z, z_path, z_graph_const, z_graph_weighted},
                          hmap::Cmap::TERRAIN,
                          true);
}
