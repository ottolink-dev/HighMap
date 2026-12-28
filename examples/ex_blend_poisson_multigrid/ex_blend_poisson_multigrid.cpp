#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {3.f, 3.f};
  int        seed = 1;

  hmap::Array z_base = hmap::noise_fbm(hmap::NoiseType::PERLIN,
                                       shape,
                                       kw,
                                       ++seed);
  hmap::remap(z_base);

  hmap::Array z_detail = 0.5f * hmap::noise_fbm(hmap::NoiseType::WORLEY,
                                                shape,
                                                2.f * kw,
                                                ++seed);

  hmap::Array z_blend = hmap::gpu::blend_poisson_multigrid(z_base, z_detail);

  hmap::remap(z_detail);
  hmap::remap(z_blend);

  hmap::export_banner_png("ex_blend_poisson_multigrid.png",
                          {z_base, z_detail, z_blend},
                          hmap::Cmap::TERRAIN,
                          true);
}
