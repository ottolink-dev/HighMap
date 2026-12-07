#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  shape = {1024, 1024};
  glm::vec2 kw = {4.f, 4.f};
  int       seed = 2;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CUBIC_PULSE, 1.f);
  hmap::hydraulic_mise(z);
  hmap::remap(z);

  hmap::Array u;
  hmap::Array v;
  hmap::Array w;

  hmap::Array speed = hmap::gpu::wind_simulation_3d(z,
                                                    30.f,  // angle
                                                    1.f,   // speed
                                                    6,     // nz layers
                                                    0.25f, // layer_depth
                                                    0.05f, // stability
                                                    0.f,   // blocking
                                                    0.75f, // channeling
                                                    3,     // v_cycles
                                                    nullptr,
                                                    &u,
                                                    &v,
                                                    &w);

  // Line Integral Convolution (LIC) visualization of surface wind streamlines
  hmap::Texture wind_lic = hmap::colorize_lic(u,
                                              v,
                                              16.f,
                                              0.5f,
                                              0.65f,
                                              hmap::Cmap::JET);
  wind_lic.to_png("ex_wind_simulation_3d_lic.png");

  hmap::Array speed_vis = speed;
  hmap::remap(speed_vis);

  hmap::Array uplift_vis = w;
  hmap::remap(uplift_vis);

  hmap::export_banner_png("ex_wind_simulation_3d.png",
                          {z, speed_vis, uplift_vis},
                          hmap::Cmap::JET);

  z.to_numpy("z.npy");
  u.to_numpy("u.npy");
  v.to_numpy("v.npy");
  w.to_numpy("w.npy");
}
