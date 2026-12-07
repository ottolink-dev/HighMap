#include "highmap.hpp"

int main(void)
{
  hmap::gpu::init_opencl();

  glm::ivec2 shape = {256, 256};
  glm::vec2  kw = {4.f, 4.f};
  int        seed = 2;

  hmap::Array z = hmap::noise_fbm(hmap::NoiseType::PERLIN, shape, kw, seed);
  z = hmap::bulkify(z, hmap::PrimitiveType::PRIM_CUBIC_PULSE, 1.f);
  hmap::remap(z);

  hmap::Array u;
  hmap::Array v;
  hmap::Array w;
  hmap::gpu::wind_simulation_3d(z,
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

  hmap::Array t = hmap::temperature(z);
  hmap::Array precip;
  hmap::Array q = hmap::moisture(t,
                                 u,
                                 v,
                                 2.f,   // sat_scale
                                 0.05f, // evap_rate
                                 0.2f,  // precip_rate
                                 64,    // n_iter
                                 1.f,   // dt
                                 nullptr,
                                 &w,   // optional
                                 0.3f, // uplift_scale
                                 &precip);

  hmap::remap(precip);
  hmap::export_banner_png("ex_moisture.png",
                          {z, t, q, precip},
                          hmap::Cmap::JET);
}
