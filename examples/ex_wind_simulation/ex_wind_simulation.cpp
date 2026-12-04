#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 2;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  // z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CUBIC_PULSE, 1.f);
  hmap::remap(z);

  hmap::gpu::WindParams params;
  params.angle = 25.f;
  params.speed = 1.f;
  params.layer_depth = 0.25f;
  params.lid_following = 0.3f;
  params.enable_lee_separation = true;
  params.separation_angle = 12.f;
  params.wake_decay = 0.06f;

  hmap::Array u;
  hmap::Array v;
  hmap::Array shelter;

  hmap::Array speed = hmap::gpu::wind_simulation(z,
                                                 params,
                                                 nullptr,
                                                 &u,
                                                 &v,
                                                 &shelter);

  // Line Integral Convolution (LIC) visualization of wind streamlines & speed
  hmap::Texture wind_lic = hmap::colorize_lic(u,
                                              v,
                                              16.f,
                                              0.5f,
                                              0.65f,
                                              hmap::Cmap::NIPY_SPECTRAL);
  wind_lic.to_png("ex_wind_simulation_lic.png");

  // Flow accumulation along wind velocity field (log scale for visualization)
  hmap::Array facc = hmap::gpu::flow_accumulation_from_velocity_field(u,
                                                                      v,
                                                                      200);
  facc = hmap::log10(facc + 1e-6f);
  hmap::remap(facc);

  hmap::Array speed_vis = speed;
  hmap::remap(speed_vis);

  hmap::export_banner_png("ex_wind_simulation.png",
                          {z, speed_vis, shelter, facc},
                          hmap::Cmap::JET);
}
