#include <iostream>

#include "highmap.hpp"

int main(void)
{
  glm::ivec2 shape = {512, 512};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 42;

  // --- Initial heightmap generation

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  hmap::remap(z);
  z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CONE_SMOOTH, 1.f);
  hmap::Array z0 = z;

  // --- MISE deposition-only solver configuration

  hmap::MiseParams params;
  params.strength = 0.5f;
  params.deposition_slope = 2.5f;
  params.deposition_exp = 0.1f;
  params.deposition_area = 1e-4f;
  params.deposition_rate = 1.f;
  params.lake_fill = 0.f;
  params.sediment_talus = 1.f;
  params.sediment_relax_iters = 2;
  params.base_res = 128;
  params.seed = seed;

  hmap::Array sediment;
  hmap::Array flow;

  // run multiscale sediment deposition using uniform supply (params.strength)
  hmap::sediment_deposition_mise(z,
                                 params,
                                 nullptr,
                                 nullptr,
                                 nullptr,
                                 &sediment,
                                 &flow);

  // --- Output and visualization

  std::cout << "original z range:  [" << z0.min() << ", " << z0.max() << "]\n";
  std::cout << "deposited z range: [" << z.min() << ", " << z.max() << "]\n";
  std::cout << "sediment max:      " << sediment.max() << "\n";

  hmap::export_banner_png("ex_sediment_deposition_mise.png",
                          {z0, z, sediment, flow},
                          hmap::Cmap::TERRAIN,
                          true);

  return 0;
}
