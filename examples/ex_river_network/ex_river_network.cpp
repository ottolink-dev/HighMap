#include <random>

#include "highmap.hpp"

int main(void)
{
  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 1;

  // base terrain with Perlin noise + circus basin
  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  z += hmap::circus(shape);
  hmap::remap(z);

  hmap::BBox2D bbox(0.f, 1.f, 0.f, 1.f);

  // --- 1. Automatic river network (default: stop at lakes)

  hmap::RiverNetworkConfig cfg_stop;
  cfg_stop.area_threshold = 0.005f;
  cfg_stop.lake_handling = hmap::LakeHandling::STOP_AT_LAKE;
  cfg_stop.min_lake_cells = 16;

  hmap::RiverNetwork net_stop = hmap::extract_river_network(z, cfg_stop);

  hmap::Array z_graph_stop(shape, 0.f);
  net_stop.graph.to_array(z_graph_stop, bbox, false);

  // --- 2. Automatic river network (breach through lakes) + carving

  hmap::RiverNetworkConfig cfg_breach = cfg_stop;
  cfg_breach.lake_handling = hmap::LakeHandling::BREACH_THROUGH;

  hmap::RiverNetwork net_breach = hmap::extract_river_network(z, cfg_breach);

  hmap::Array z_graph_breach(shape, 0.f);
  net_breach.graph.to_array(z_graph_breach, bbox, false);

  // --- 3. Manual river network (3 random sources)

  std::mt19937                          rng(seed);
  std::uniform_real_distribution<float> dist(0.15f, 0.85f);

  hmap::RiverNetworkConfig cfg_manual;
  cfg_manual.auto_extract = false;
  cfg_manual.lake_handling = hmap::LakeHandling::BREACH_THROUGH;
  cfg_manual.source_snap_radius = 0.02f;

  for (int k = 0; k < 3; ++k)
    cfg_manual.sources.emplace_back(dist(rng), dist(rng));

  hmap::RiverNetwork net_manual = hmap::extract_river_network(z, cfg_manual);

  hmap::Array z_graph_manual(shape, 0.f);
  net_manual.graph.to_array(z_graph_manual, bbox, false);

  // --- Carve meandered breached river network into terrain

  hmap::Graph graph_meandered = hmap::meanderize(net_breach.graph,
                                                 /* ratio */ 0.3f,
                                                 /* noise_ratio */ 0.1f,
                                                 seed,
                                                 /* iterations */ 1,
                                                 /* edge_divisions */ 4);

  hmap::Array z_carved = z;
  hmap::Array river_mask;

  hmap::carve_river(z_carved,
                    graph_meandered,
                    /* talus */ 0.05f,
                    /* outlet_width */ 0.01f,
                    /* headwater_width */ 0.002f,
                    /* width_exponent */ 0.5f,
                    /* depth */ 0.08f,
                    /* depth_exponent */ 0.3f,
                    /* shoulder_height */ 0.02f,
                    /* p_noise_r */ nullptr,
                    &river_mask);

  // --- Carve manual river network into terrain

  hmap::Array z_carved_manual = z;
  hmap::Array river_mask_manual;

  hmap::carve_river(z_carved_manual,
                    net_manual.graph,
                    /* talus */ 0.05f,
                    /* outlet_width */ 0.01f,
                    /* headwater_width */ 0.002f,
                    /* width_exponent */ 0.5f,
                    /* depth */ 0.08f,
                    /* depth_exponent */ 0.3f,
                    /* shoulder_height */ 0.02f,
                    /* p_noise_r */ nullptr,
                    &river_mask_manual);

  hmap::export_banner_png("ex_river_network.png",
                          {z,
                           z_graph_stop,
                           z_graph_breach,
                           z_graph_manual,
                           z_carved,
                           z_carved_manual},
                          hmap::Cmap::JET,
                          true);

  return 0;
}
